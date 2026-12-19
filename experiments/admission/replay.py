"""Replay exact 1214 routed reads over the Paris-filled SSD and a new tier."""
from __future__ import annotations
import os

import argparse
import csv
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from pathlib import Path
import re

ROOT = Path(os.environ.get("EXPERT_CACHE_LAB_DATA", Path(__file__).resolve().parents[2] / "data"))
GIB = 1 << 30
GB = 10**9
EXPERT = 18_800_640
# w1, w3, w2. The last matrix has 4096-row and 1024-row blocks.
SLICES = (5_898_240, 368_640, 5_898_240, 368_640, 4_718_592, 294_912, 1_179_648, 73_728)
BASE_HEADER = 64
RECORD = EXPERT + 4096
LAYERS, TOP, EXPERTS = 40, 6, 384
REQUESTS = LAYERS * TOP
ROW_BYTES = 10_240 + 2 * 24 * (256 + 8)
Expert = tuple[int, int]
POLICIES = ("lru", "layer_lru", "aged_lfu", "repeat_lru", "repeat_decode", "third_touch")


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass
class Trace:
    prompt: tuple[int, ...]
    routes: list[list[tuple[Expert, ...]]]
    route_lines: list[str]
    layer_source: list[int]
    outputs: list[dict[str, int]]
    digest: str


def load(path: Path) -> Trace:
    data = path.read_bytes()
    routes: list[list[tuple[Expert, ...]]] = []
    route_lines, layer_source, outputs = [], [], []
    prompt: tuple[int, ...] = ()
    for line in data.decode().splitlines():
        if line.startswith("load_s="):
            match = re.search(r" prompt=([\d,]+), greedy n=", line)
            require(match is not None and not prompt, f"{path.name}: invalid prompt")
            prompt = tuple(map(int, match[1].split(",")))
        elif line.startswith("route "):
            _, position, layer, *pairs = line.split()
            position, layer = int(position), int(layer)
            if position == len(routes):
                routes.append([])
            require(position == len(routes) - 1 and layer == len(routes[-1]),
                    f"{path.name}: out-of-order route")
            parsed = [pair.split("@") for pair in pairs]
            ids = tuple(int(expert) for expert, _ in parsed)
            require(len(ids) == TOP and len(set(ids)) == TOP and
                    all(0 <= i < EXPERTS for i in ids) and
                    abs(sum(float(weight) for _, weight in parsed) - 1.5) < 2e-5,
                    f"{path.name}: invalid top-six {line}")
            routes[-1].append(tuple((layer, i) for i in ids))
            route_lines.append(line)
        elif line.startswith("layer "):
            layer_source.append(int(re.search(r"\bbytes=(\d+)", line)[1]))
        elif line.startswith("output "):
            index = int(line.split()[1])
            require(index == len(outputs), f"{path.name}: out-of-order output")
            outputs.append({k: int(v) for k, v in re.findall(
                r"\b(id|cumulative_expert_bytes)=(\d+)", line)})
        elif line.startswith("cache "):
            require(outputs and "source" not in outputs[-1], f"{path.name}: misplaced cache")
            outputs[-1].update({k: int(v) for k, v in re.findall(
                r"\b(written|source|local_expert_hit_bytes)=(\d+)", line)})

    require(prompt and outputs and len(routes) == len(prompt) + len(outputs) - 1
            and all(len(position) == LAYERS for position in routes)
            and len(layer_source) == len(routes) * LAYERS, f"{path.name}: incomplete trace")
    for i, output in enumerate(outputs):
        require(output["cumulative_expert_bytes"] == (len(prompt) + i) * REQUESTS * EXPERT,
                f"{path.name}: routed byte count mismatch")
    return Trace(prompt, routes, route_lines, layer_source, outputs, sha256(data).hexdigest())


def ordered_keys(routes):
    return list(dict.fromkeys(key for position in routes for group in position for key in group))


@dataclass
class ParisInventory:
    payload: dict[Expert, int]
    slices: dict[Expert, int]
    dense_payload: int
    compatible_dense_headers: tuple[int, int]


def paris_inventory(trace: Trace) -> ParisInventory:
    """Infer all routed payloads from the cold Paris logs and first-fit slice order."""
    require(sum(SLICES) == EXPERT, "native slice geometry changed")
    for i, output in enumerate(trace.outputs):
        count = len(trace.prompt) + i
        requests = REQUESTS * count
        unique = len(ordered_keys(trace.routes[:count]))
        require(output["local_expert_hit_bytes"] == EXPERT * (requests - unique),
                "Paris route reuse differs from first-fill telemetry")
        if i < len(trace.outputs) - 1:
            require(output["source"] - output["written"] == count * ROW_BYTES,
                    "Paris has unexpected misses before the final position")
    earlier = ordered_keys(trace.routes[:-1])
    earlier_written = trace.outputs[-2]["written"]
    dense_payload = earlier_written - len(earlier) * EXPERT
    require(dense_payload > 0, "Paris dense payload invalid")
    previous = trace.layer_source[(len(trace.routes) - 1) * LAYERS - 1]
    seen = set(earlier)
    for layer, keys in enumerate(trace.routes[-1]):
        current = trace.layer_source[(len(trace.routes) - 1) * LAYERS + layer]
        rows = 10_240 if layer == 0 else 6_336 if layer in (1, 14) else 0
        require(current - previous == len(set(keys) - seen) * EXPERT + rows,
                "Paris final-position source differs from routed misses plus bypass rows")
        previous = current
        seen.update(keys)
    require(previous == trace.outputs[-1]["source"], "unexpected final Paris head read")

    written = trace.outputs[-1]["written"]
    complete, residual = divmod(written - dense_payload, EXPERT)
    keys = ordered_keys(trace.routes)
    require(len(earlier) <= complete < len(keys), "Paris did not fill during the final position")
    tail = keys[complete:]
    usable = 24 * GIB - dense_payload - complete * (EXPERT + len(SLICES) * BASE_HEADER)
    # Dense cache entry count is unknown. All payloads and 64-B headers use
    # the same 64-B granularity, so enumerate compatible space for tail slices.
    candidates: dict[tuple[tuple[int, int], ...], list[int]] = {}
    for room in range(residual, usable + 1, BASE_HEADER):
        free = room
        fit = []
        for index, _ in enumerate(tail):
            for part, size in enumerate(SLICES):
                if free >= size + BASE_HEADER:
                    free -= size + BASE_HEADER
                    fit.append((index, part))
        if sum(SLICES[part] for _, part in fit) == residual:
            candidates.setdefault(tuple(fit), []).append((usable - room) // BASE_HEADER)
    require(len(candidates) == 1, f"Paris partial slice inventory ambiguous: {len(candidates)}")
    fit, dense_headers = next(iter(candidates.items()))
    payload = dict.fromkeys(keys[:complete], EXPERT)
    slices = dict.fromkeys(keys[:complete], (1 << len(SLICES)) - 1)
    for index, part in fit:
        key = tail[index]
        payload[key] = payload.get(key, 0) + SLICES[part]
        slices[key] = slices.get(key, 0) | (1 << part)
    require(sum(payload.values()) + dense_payload == written, "Paris write reconciliation failed")
    return ParisInventory(payload, slices, dense_payload, (min(dense_headers), max(dense_headers)))


def check_frozen(trace: Trace, local_bytes: dict[Expert, int]):
    """Compare the reconstructed frozen tier against each Code cache snapshot."""
    for i, output in enumerate(trace.outputs):
        count = len(trace.prompt) + i
        hits = sum(local_bytes.get(key, 0) for pos in trace.routes[:count]
                   for group in pos for key in group)
        require(hits == output["local_expert_hit_bytes"] and output["written"] == 0,
                f"Code frozen cache mismatch at output {i}: {hits}")
        require(count * (REQUESTS * EXPERT + ROW_BYTES) - hits == output["source"],
                f"Code cold source mismatch at output {i}")


class ColdTier:
    """Current-demand admission with hit-first layer batches and fixed-size slots."""

    def __init__(self, policy: str, slots: int, delay: int = 0):
        require(policy in (*POLICIES, "none", "unbounded"), f"unknown policy {policy}")
        self.policy = policy
        self.slots = slots
        self.delay = delay
        self.layer_slots = tuple(slots // LAYERS + (i < slots % LAYERS) for i in range(LAYERS))
        self.entries = [OrderedDict() for _ in range(LAYERS if policy == "layer_lru" else 1)]
        self.scores: Counter[Expert] = Counter()
        self.recent: dict[Expert, tuple[int, int]] = {}
        self.position = -1
        self.occupancy = 0

    def next_position(self):
        self.position += 1
        if self.policy == "aged_lfu" and self.position and self.position % 4 == 0:
            self.scores = Counter({key: count // 2 for key, count in self.scores.items() if count >= 2})

    def pool(self, key):
        if self.policy == "layer_lru":
            return self.entries[key[0]], self.layer_slots[key[0]]
        return self.entries[0], self.slots

    def hit(self, key) -> bool:
        entries, _ = self.pool(key)
        if key in entries and entries[key] <= self.position:
            entries.move_to_end(key)
            return True
        return False

    def demand(self, key, hit: bool, is_prompt: bool) -> tuple[int, int]:
        """Return admissions and evictions after the existing data served the demand."""
        entries, slots = self.pool(key)
        if not slots:
            return 0, 0
        if self.policy == "aged_lfu":
            self.scores[key] += 1
        if self.policy in ("repeat_lru", "repeat_decode", "third_touch"):
            # Carry recent exact demand timestamps (at most two per expert), not
            # the payload, in a small bounded metadata table.
            previous, second = self.recent.get(key, (-100, -100))
            self.recent[key] = self.position, previous
            required = second if self.policy == "third_touch" else previous
            if self.position - required > 8 or (self.policy == "repeat_decode" and is_prompt):
                return 0, 0
        if hit or key in entries:  # still pending, so don't duplicate its write
            return 0, 0
        evicted = int(len(entries) == slots)
        if evicted:
            victim = min(entries, key=self.scores.__getitem__) if self.policy == "aged_lfu" else next(iter(entries))
            del entries[victim]
        entries[key] = self.position + 1 + self.delay
        self.occupancy += 1 - evicted
        return 1, evicted


@dataclass
class Counts:
    requests: int = 0
    base_read_bytes: int = 0
    base_fill_bytes: int = 0
    base_incomplete_requests: int = 0
    new_tier_hits: int = 0
    new_tier_read_bytes: int = 0
    source_bytes: int = 0
    source_avoided_bytes: int = 0
    first_cold_source_bytes: int = 0
    admissions: int = 0
    new_tier_write_bytes: int = 0
    evictions: int = 0
    new_tier_occupied_bytes: int = 0


def replay(trace: Trace, tier: ColdTier, frozen: dict[Expert, int], *, filling=False) -> list[Counts]:
    base = {} if filling else frozen
    cold_seen: set[Expert] = set()
    results = []
    for position, groups in enumerate(trace.routes):
        tier.next_position()
        is_prompt = position < len(trace.prompt)
        counters = Counts()
        for group in groups:
            lookups = []
            for key in group:
                resident = base.get(key, 0)
                admitted_by_base = frozen.get(key, 0) if filling and key not in base else resident
                needs_cold = resident != EXPERT
                eligible = admitted_by_base != EXPERT
                hit = eligible and tier.hit(key)
                lookups.append((key, eligible, hit))
                counters.requests += 1
                counters.base_incomplete_requests += needs_cold
                if hit:
                    counters.new_tier_hits += 1
                    counters.new_tier_read_bytes += RECORD
                    counters.source_avoided_bytes += EXPERT - resident
                else:
                    counters.base_read_bytes += resident
                    counters.source_bytes += EXPERT - resident
                    if needs_cold and key not in cold_seen:
                        counters.first_cold_source_bytes += EXPERT - resident
                if needs_cold:
                    cold_seen.add(key)
                if filling and key not in base:
                    base[key] = admitted_by_base
                    counters.base_fill_bytes += admitted_by_base
            for key, eligible, hit in lookups:
                if eligible:
                    admitted, evicted = tier.demand(key, hit, is_prompt)
                    counters.admissions += admitted
                    counters.evictions += evicted
        counters.new_tier_write_bytes = counters.admissions * RECORD
        counters.new_tier_occupied_bytes = tier.occupancy * RECORD
        require(counters.base_read_bytes + counters.new_tier_hits * EXPERT
                + counters.source_bytes == counters.requests * EXPERT, "routed payload conservation")
        require(tier.occupancy <= tier.slots, "cache capacity exceeded")
        results.append(counters)
    return results


def summarize(rows):
    totals = {field.name: sum(getattr(row, field.name) for row in rows) for field in fields(Counts)}
    totals["new_tier_occupied_bytes"] = rows[-1].new_tier_occupied_bytes if rows else 0
    return totals


SCENARIOS = {
    # Effective rates in decimal GB/s. Writes are assumptions in every row.
    "slow_source": (0.35, 3.34, 1.5, 3.0),
    "probe_source": (0.986, 3.34, 1.5, 3.0),
    "contended_peer": (0.986, 1.7, 1.0, 2.0),
}


def service_cost(totals, rates):
    """Illustrative serial service across source, peer SSD and full payload link."""
    source, read, write, link = rates
    saved = totals["source_avoided_bytes"]
    routed_link = (totals["new_tier_hits"] + totals["admissions"]) * EXPERT
    read_s = totals["new_tier_read_bytes"] / (read * GB)
    write_s = totals["new_tier_write_bytes"] / (write * GB)
    link_s = routed_link / (link * GB)
    saved_s = saved / (source * GB)
    return {
        "avoided_source_service_s": saved_s,
        "peer_read_service_s": read_s,
        "peer_write_service_s": write_s,
        "payload_link_service_s": link_s,
        "serial_service_delta_s": saved_s - read_s - write_s - link_s,
        "break_even_source_GBps": saved / (GB * (read_s + write_s + link_s))
        if read_s + write_s + link_s else 0,
    }


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def experiment(paris, code, hello, inventory):
    summaries, positions, service = [], [], []
    configs = [("none", 0, 0, 0), ("unbounded", 0, EXPERTS * LAYERS, 0)]
    configs += [(policy, gib, gib * GIB // RECORD, 0)
                for gib in (8, 16, 24) for policy in POLICIES]
    configs += [("repeat_lru", 8, 8 * GIB // RECORD, delay) for delay in (1, 2)]
    for policy, gib, slots, delay in configs:
        for case, trace in (("paris_fill", paris), ("code_empty", code),
                            ("hello_empty", hello), ("code_carry", code)):
            tier = ColdTier(policy, slots, delay)
            if case == "code_carry":
                replay(paris, tier, inventory.payload, filling=True)
            initial = tier.occupancy * RECORD
            counts = replay(trace, tier, inventory.payload, filling=case == "paris_fill")
            prompt = len(trace.prompt)
            keys = dict(case=case, policy=policy, capacity_GiB=gib, slots=slots,
                        delay_positions=delay, tier_start_bytes=initial)
            by_phase = (("first_position", counts[:1]), ("prefill", counts[:prompt]),
                        ("decode", counts[prompt:]), ("all", counts))
            for phase, rows in by_phase:
                totals = summarize(rows)
                summary = dict(keys, phase=phase, positions=len(rows), **totals)
                summaries.append(summary)
                if case != "paris_fill":
                    for scenario, rates in SCENARIOS.items():
                        service.append(dict(summary, scenario=scenario,
                                            **service_cost(totals, rates)))
            for i, row in enumerate(counts):
                positions.append(dict(keys, position=i, phase="prefill" if i < prompt else "decode",
                                      **asdict(row)))
    return summaries, positions, service


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="read-only research inputs")
    args = parser.parse_args()
    names = ("paris-cache", "code-overlap", "hello-reference", "code-peer")
    paris, code, hello, duplicate = [load(args.root / "logs" / f"{name}.log") for name in names]
    require(code.prompt == duplicate.prompt and code.route_lines == duplicate.route_lines and
            [o["id"] for o in code.outputs] == [o["id"] for o in duplicate.outputs],
            "code-peer is no longer the same route sample")
    inventory = paris_inventory(paris)
    check_frozen(code, inventory.payload)
    check_frozen(duplicate, inventory.payload)
    for name, trace in zip(names, (paris, code, hello, duplicate)):
        print(f"{name} SHA-256 {trace.digest}, {len(trace.routes)} positions, "
              f"{len(ordered_keys(trace.routes))} distinct ({len(trace.prompt)} prefill)")
    print("code-peer validated as duplicate, excluded from replay")
    print(f"Paris dense payload {inventory.dense_payload}; possible dense entry count range "
          f"{inventory.compatible_dense_headers}")
    print(f"Paris routed payload {sum(inventory.payload.values())}; "
          f"{sum(n == EXPERT for n in inventory.payload.values())} complete experts; "
          f"partials {[(key, n) for key, n in inventory.payload.items() if n != EXPERT]}")
    for filename, rows in zip(("summary.csv", "positions.csv", "service.csv"),
                              experiment(paris, code, hello, inventory)):
        write_csv(Path(__file__).resolve().parent / filename, rows)
    print("Paris fit and all Code source/local expert/write snapshots reconciled")


if __name__ == "__main__":
    main()
