"""Offline scheduling only. Run from the prepared checkout with scripts/local and -B."""
import csv
import hashlib
import os
import re
import sys
from collections import Counter, OrderedDict
from itertools import chain, islice
from pathlib import Path
from statistics import mean

ROOT = Path(os.environ.get("EXPERT_CACHE_LAB_DATA", Path(__file__).resolve().parents[2] / "data"))
OUT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import routing  # shared trace validation and (layer, expert) identities

EXPERT = 3 * 5120 * 2304 * 17 // 32  # MXFP4, one scale byte per 32 weights
LAYERS, TOP = 40, 6
DRAFT_PER_POSITION, DRAFT_BLOCK = 3 * 3, 5
PREDICTORS = (("prior", 6), ("prior", 2), ("hot", 1), ("hot", 2), ("hot", 6), ("refill", 2))
CACHES = [("none", 0)] + [(kind, n) for n in (128, 240, 256, 512) for kind in ("pin", "lru")]


def load_trace(path):
    rows = routing.load(path)
    log = path.read_text()
    prompt = re.search(r" prompt=([0-9,]+) greedy", log)[1].rstrip(",").split(",")
    outputs = re.findall(r"^output \d+ id=(\d+).*?cumulative_expert_bytes=(\d+)", log, re.M)
    if len(rows) != len(prompt) + len(outputs) - 1 or any(
        int(total) != (len(prompt) + i) * TOP * LAYERS * EXPERT
        for i, (_, total) in enumerate(outputs)
    ):
        raise ValueError(f"pass count or routed bytes differ from {path}")
    print(path.name, hashlib.sha256(path.read_bytes()).hexdigest(), "prompt", prompt,
          "outputs", [x for x, _ in outputs], "positions", len(rows),
          "distinct", len(set(chain.from_iterable(rows))))
    return [[row[i:i+TOP] for i in range(0, len(row), TOP)] for row in rows], len(prompt)


def forecasts(trace, method, budget):
    """Yield all layer forecasts before observing even layer zero of that position."""
    counts = [Counter() for _ in range(LAYERS)]
    last = {}
    previous = [()] * LAYERS
    for t, token in enumerate(trace):
        if method == "prior":
            yield [layer[:budget] for layer in previous]
        else:
            limit = None if method == "refill" else budget
            yield [sorted(c, key=lambda k: (-c[k], -last[k], k))[:limit] for c in counts]
        previous = token
        for c, layer in zip(counts, token):
            c.update(layer)
            last.update(dict.fromkeys(layer, t))


class Cache(OrderedDict):
    """One layer is a batch. Secure all existing hits before admitting misses."""
    def __init__(self, kind, slots, entries=()):
        super().__init__(entries)
        self.kind, self.slots = kind, slots

    def serve(self, keys):
        missing = [k for k in keys if k not in self]
        if self.kind == "lru":
            for k in keys:
                if k in self:
                    self.move_to_end(k)
        for k in missing:
            if len(self) == self.slots:
                if self.kind != "lru":
                    continue  # pin first demand fills, bypass once full
                self.popitem(last=False)
            self[k] = None
        return set(missing)


def baseline(trace, kind, slots):
    """Demand-only misses by layer and cache contents just before each position."""
    cache = Cache(kind, slots)
    snapshots, misses = [], []
    for token in trace:
        snapshots.append(tuple(cache.items()))
        misses.append([cache.serve(layer) for layer in token])
    return snapshots, misses


def simulate(trace, method, budget, shadow, kind, slots, evict, first):
    guesses = forecasts(trace, method, budget)
    cache = Cache(kind, slots)
    for t, (token, plan, base) in enumerate(zip(trace, guesses, shadow, strict=True)):
        m = Counter()
        for predicted, actual, would_miss in zip(plan, token, base, strict=True):
            # Issue before consulting the current route. Never fetch a resident key.
            issued = [k for k in predicted if k not in cache][:budget] if t >= first else []
            if evict:
                cache.serve(issued)
            # Reveal the exact route. Staging leaves demand-cache order unchanged.
            demand = cache.serve(actual)
            if not evict:
                demand.difference_update(issued)
            useful = set(issued).intersection(actual) - demand
            loaded = demand | useful
            m.update(requests=len(actual), base=len(would_miss), issued=len(issued),
                     useful=len(useful), covered=len(useful & would_miss), demand=len(demand),
                     lost=len(loaded - would_miss), saved=len(would_miss - loaded))
        yield m


def ratio(n, d):
    return round(n / d, 6) if d else ""


def prediction_rows(trace, prompt, kind, slots, shadow):
    for method, b in PREDICTORS:
        for evict in ([False, True] if kind == "lru" else [False]):
            for scope, first in (("next", 1), ("decode", prompt)):
                if first >= len(trace):
                    continue
                steps = simulate(trace, method, b, shadow, kind, slots, evict, first)
                m = sum(islice(steps, first, None), Counter())
                wasted = m["issued"] - m["useful"]
                extra = m["issued"] + m["demand"] - m["base"]
                assert extra == wasted + m["lost"] - m["saved"]
                yield dict(scope=scope, cache=kind, slots=slots,
                           admission="evict" if evict else "stage", predictor=method+str(b),
                           requests=m["requests"], baseline_reads=m["base"], issued=m["issued"],
                           useful=m["useful"], wasted=wasted, covered=m["covered"],
                           precision=ratio(m["useful"], m["issued"]),
                           miss_precision=ratio(m["covered"], m["issued"]),
                           recall=ratio(m["covered"], m["base"]), demand_reads=m["demand"],
                           lost_hits=m["lost"], gained_hits=m["saved"], extra_reads=extra,
                           extra_bytes=extra * EXPERT, extra_fraction=ratio(extra, m["base"]))


def break_even(serial, cost):
    """Constant conditional acceptance p. Compare with the same committed prefix."""
    if cost >= sum(serial):
        return "no_win"  # equality at perfect acceptance is still not a saving
    lo, hi = 0.0, 1.0
    for _ in range(50):
        p = (lo + hi) / 2
        if sum(miss * p**j for j, miss in enumerate(serial)) > cost:
            hi = p
        else:
            lo = p
    return round(hi, 6)


def verification_rows(trace, prompt, kind, slots, snapshots, misses, freeze=False):
    serial = [sum(map(len, step)) for step in misses]
    for scope, first in (("all", 0), ("decode", prompt)):
        for width in range(2, min(DRAFT_BLOCK + 1, len(trace) - first) + 1):
            starts = range(first, len(trace) - width + 1)
            unions, reads = [], []
            for start in starts:
                # Counterfactual verification. Warm only with the serial prefix.
                # Freezing the warm set avoids evicting later layers. Each
                # cold key is consumed just once regardless of admission.
                cache = Cache("pin" if freeze else kind, slots, snapshots[start])
                unique = fetched = 0
                for layer in zip(*trace[start:start+width], strict=True):
                    keys = dict.fromkeys(chain.from_iterable(layer))
                    unique += len(keys)
                    fetched += len(cache.serve(keys))
                unions.append(unique)
                reads.append(fetched)
            by_offset = [mean(serial[i+j] for i in starts) for j in range(width)]
            verify = mean(reads)
            row = dict(scope=scope, cache=kind, slots=slots,
                       verify_cache="freeze" if freeze else kind, width=width, windows=len(starts),
                       mean_union=round(mean(unions), 4), mean_verified_reads=round(verify, 4),
                       serial_by_offset=" ".join(f"{v:.4f}" for v in by_offset),
                       full_accept_margin=round(sum(by_offset) - verify, 4))
            for label, draft in (("ideal", 0), ("short", DRAFT_PER_POSITION * (width - 1)),
                                 ("full", DRAFT_PER_POSITION * DRAFT_BLOCK)):
                cost = verify + draft
                row["flat_outputs_" + label] = ratio(cost * width, sum(by_offset))
                row["p_" + label] = break_even(by_offset, cost)
            yield row


def results():
    for name in ("hello-reference", "paris-cache"):
        trace, prompt = load_trace(ROOT / "logs" / (name + ".log"))
        for kind, slots in CACHES:
            snapshots, misses = baseline(trace, kind, slots)
            for row in prediction_rows(trace, prompt, kind, slots, misses):
                yield "prediction", {"trace": name, **row}
            for freeze in ([False, True] if kind == "lru" else [False]):
                for row in verification_rows(trace, prompt, kind, slots, snapshots, misses, freeze):
                    yield "verification", {"trace": name, **row}


def main():
    tables = {"prediction": [], "verification": []}
    for table, row in results():
        tables[table].append(row)
    for name, rows in tables.items():
        with (OUT / (name + ".csv")).open("w", newline="") as file:
            writer = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
