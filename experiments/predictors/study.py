#!/usr/bin/env python3
"""Causal, staging-only replay of the two completed 1214 v4 peer runs."""

import os
from collections import Counter
from contextlib import redirect_stdout
import csv
from datetime import datetime
from hashlib import sha256
from itertools import accumulate
import io
import json
from pathlib import Path
import re
import sys
from typing import NamedTuple

ROOT = Path(os.environ.get("EXPERT_CACHE_LAB_DATA", Path(__file__).resolve().parents[2] / "data"))
HERE = Path(__file__).resolve().parent
# The imported legacy scripts live under the immutable research checkout.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import trace_admit as ref
from check_storage import read as check_storage
from prepare_bank import prepare

EXPERT, LAYERS, TOP, EXPERTS = ref.EXPERT, 40, 6, 384
CAP = (24 * ref.GIB // EXPERT, 1)
BANK_DIGEST = "cd5e013bb700ef4d7b091c6e723dbaf6c8d16fb956263569430b1dd9ac07bcd1"
ARCHIVES = {
    "prose": "ba8768bc4f28e81804ae954b1a52414a9aef61916ad71dee0f58a48387f25fee",
    "extended": "eb983d011e246843640dcdd8a7999e6a71b25bf66adf453db8a7d1b0af3a9f0c",
}
REVISION = "2c18e3c66e63a369c9d73ff2f6079c68a26b9df2"
ROW_BY_LAYER = {0: 10_240, 1: 6_336, 14: 6_336}
POLICIES = (
    "prior",
    "history",
    "cross",
    "neighbors",
    "history-g25",
    "cross-g25",
    "neighbors-g25",
    "history-g50",
    "cross-g50",
    "neighbors-g50",
    "one-miss-oracle",
)
LEARNED = ("history", "cross", "neighbors")
SCORE_BINS = (0.04, 0.08, 0.16, 0.25, 0.40, 0.60)
GATES = (0.25, 0.50)
LOOKAHEADS = (0, 2)
MIN_CALIBRATION = 16
# Native checkpoint read order in 2c18e3c linear.hpp, start_experts: matrix
# order w1/w3/w2, weights before scales, chunks within a tensor.
SLICE_ENDS = tuple(accumulate((
    5_898_240, 368_640, 5_898_240, 368_640,
    4_718_592, 1_179_648, 294_912, 73_728,
)))


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Demand:
    """Read-only issue view, then an exact first-touch demand transaction."""

    def __init__(self, base, pins, config=CAP):
        self.base = base
        self.pins = pins
        self.scratch = ref.Scratch(*config)
        self.cold_seen = set()
        self.counters = Counter()
        self.eviction_order = []

    def eligible(self, key):
        return key not in self.base and key not in self.pins and key not in self.scratch.locations

    def serve(self, group):
        demand_misses, first, admit = set(), set(), []
        partial = 0
        for key, count in group:
            base = self.base.get(key, 0)
            if base:
                self.counters["local_expert_hit_bytes"] += base
                partial += EXPERT - base
            elif key in self.pins:
                self.counters["peer_requests"] += 1
                self.counters["peer_rows"] += count
            else:
                hit, store = self.scratch.touch(key, count)
                if hit:
                    self.counters["hits"] += 1
                    continue
                demand_misses.add(key)
                if key not in self.cold_seen:
                    first.add(key)
                    self.cold_seen.add(key)
                if store:
                    admit.append(key)

        # The live implementation secures every hit before storing any miss.
        for key in admit:
            victim = self.scratch.store(key)
            if victim is not None:
                self.eviction_order.append((key, victim))

        self.counters["evictions"] = len(self.eviction_order)
        self.counters["writes"] += len(admit)
        self.counters["misses"] += len(demand_misses)
        self.counters["partial"] += partial
        self.counters["compulsory"] += len(first) * EXPERT
        self.counters["source"] += len(demand_misses) * EXPERT + partial
        return demand_misses, first, partial


def features(completed):
    """An expert ID is only meaningful with its source layer."""
    if not completed:
        return ()
    immediate = tuple(completed[-1])
    anchor = tuple(completed[0]) if len(completed) > 1 else ()
    return immediate + anchor


class Online:
    """Prefix-learned routing marginals plus shrunk cross-layer associations."""

    def __init__(self, frozen):
        self.routes = [Counter() for _ in range(LAYERS)]
        self.last = [{} for _ in range(LAYERS)]
        self.count = [0] * LAYERS
        self.contexts = [{} for _ in range(LAYERS)]
        self.locations = [{} for _ in range(LAYERS)]
        self.examples = [[] for _ in range(LAYERS)]
        self.prior = []
        self.known = []
        for layer in range(LAYERS):
            counts = [frozen.get((layer, eid), 0) for eid in range(EXPERTS)]
            total = EXPERTS + sum(counts)
            self.prior.append([TOP * (1 + count) / total for count in counts])
            self.known.append({eid for eid, count in enumerate(counts) if count})
        self.calibration = {kind: Counter() for kind in LEARNED}

    def observe(self, layer, completed, actual):
        position = self.count[layer]
        self.count[layer] += 1
        ids = [key[1] for key in actual]
        self.examples[layer].append(ids)
        self.routes[layer].update(ids)
        self.known[layer].update(ids)
        self.last[layer].update(dict.fromkeys(ids, self.count[layer]))
        for feature in features(completed):
            self.locations[layer].setdefault(feature, []).append(position)
            self.contexts[layer].setdefault(feature, Counter()).update(ids)

    def seed_prompt(self, prompt_groups, ahead):
        for groups in prompt_groups:
            completed = []
            for layer, group in enumerate(groups):
                self.observe(layer, completed[:max(0, layer - ahead)], group)
                completed.append(group)

    def best(self, layer, completed, is_cold):
        prior = self.prior[layer]
        count, last, context = self.routes[layer], self.last[layer], self.contexts[layer]
        locations = self.locations[layer]
        evidence = [(context[key], locations[key])
                    for key in features(completed) if key in context]
        active = [(pairs, len(indices) + 8)
                  for pairs, indices in evidence if len(indices) >= 2]
        overlaps, votes = Counter(), Counter()
        for _, indices in evidence:
            overlaps.update(indices)
        total_weight = 0
        for index, overlap in overlaps.items():
            if overlap >= 2:
                weight = overlap * overlap
                total_weight += weight
                for eid in self.examples[layer][index]:
                    votes[eid] += weight
        best = dict.fromkeys(LEARNED)
        denominator = self.count[layer] + 8
        for eid in self.known[layer]:
            key = (layer, eid)
            if not is_cold(key):
                continue
            marginal = (count[eid] + 8 * prior[eid]) / denominator
            conditional = marginal
            for pair_counts, weight in active:
                pair_hits = pair_counts[eid]
                # A nonpositive residual cannot improve on the marginal.
                if pair_hits:
                    conditional = max(conditional, (pair_hits + 8 * marginal) / weight)
            neighborhood = (votes[eid] + 16 * marginal) / (total_weight + 16)
            rank = (last.get(eid, 0), -eid)
            for kind, score in zip(LEARNED, (marginal, conditional, neighborhood)):
                row = (score, *rank, key)
                if best[kind] is None or row > best[kind]:
                    best[kind] = row
        return best

    @staticmethod
    def bin(row):
        return sum(row[0] >= boundary for boundary in SCORE_BINS)

    def confidence(self, kind, row):
        score_bin = self.bin(row)
        seen = self.calibration[kind][(score_bin, "seen")]
        hits = self.calibration[kind][(score_bin, "hits")]
        return (hits + 1) / (seen + 8), seen

    def assess(self, ranked, misses):
        for kind, row in ranked.items():
            if row is not None:
                score_bin = self.bin(row)
                self.calibration[kind][(score_bin, "seen")] += 1
                self.calibration[kind][(score_bin, "hits")] += row[-1] in misses


class Event(NamedTuple):
    choices: dict
    misses: set
    first: set
    partial: int
    prior_overlap: int
    prior_eligible: int
    prior_covers: int
    calibrated: dict


def issue(model, demand, layer, completed, prior):
    # The issue API has no argument for target routes or future telemetry.
    previous = [key for key in prior if demand.eligible(key)]
    ranked = model.best(layer, completed, demand.eligible)
    choices = {"prior": previous[0] if previous else None}
    calibrated = {}
    for kind, row in ranked.items():
        choices[kind] = key = row[-1] if row is not None else None
        probability, seen = model.confidence(kind, row) if row is not None else (0, 0)
        calibrated[kind] = (probability, seen)
        for gate in GATES:
            choices[f"{kind}-g{round(100 * gate)}"] = (
                key if seen >= MIN_CALIBRATION and probability >= gate else None
            )
    return choices, ranked, previous, calibrated


def split(flat):
    return [tuple(flat[layer * TOP:(layer + 1) * TOP]) for layer in range(LAYERS)]


def replay(seq, prompt_n, base, pins, frozen, *, forecast=True, ahead=0):
    """Forecast at layer entry, then reveal/serve the group, then learn."""
    demand = Demand(base, pins)
    prompt, *decode = ref.plan(prompt_n, seq)
    demand.counters["source"] += prompt_n * ref.ROW_BYTES
    for group in prompt:
        demand.serve(group)
    snapshots = [demand.counters.copy()]
    layer_sources, positions = [], []
    layers = [split(row) for row in seq]
    previous = layers[prompt_n - 1]
    model = Online(frozen)
    if forecast:
        model.seed_prompt(layers[:prompt_n], ahead)

    for position, groups in enumerate(decode, start=prompt_n):
        events, completed, sources = [], [], []
        pending, busy_through = {}, {}
        oracle_through = -1
        for layer, group in enumerate(groups):
            target = layer + ahead
            if forecast and target < LAYERS:
                choices, ranked, eligible, calibrated = issue(
                    model, demand, target, completed, previous[target]
                )
                for policy, key in choices.items():
                    if layer <= busy_through.get(policy, -1):
                        choices[policy] = None
                    elif key is not None:
                        busy_through[policy] = target
                resident = {key for key in demand.scratch.locations if key[0] == target} if ahead else set()
                pending[target] = choices, ranked, eligible, calibrated, resident

            demand.counters["source"] += ROW_BY_LAYER.get(layer, 0)
            misses, first, partial = demand.serve(group)
            actual = layers[position][layer]
            if forecast:
                choices, ranked, eligible, calibrated, resident = pending.pop(
                    layer, (dict.fromkeys(POLICIES), {}, [], {}, set()),
                )
                model.assess(ranked, misses)
                model.observe(layer, completed[:max(0, layer - ahead)], actual)
                # The oracle is scored outside the forecast path. It pays
                # the same occupancy constraint and reserves the first
                # available candidate with a confirmed miss.
                launch = layer - ahead
                oracle_pick = min(misses - resident, default=None) if launch > oracle_through else None
                if oracle_pick is not None:
                    oracle_through = layer
                choices["one-miss-oracle"] = oracle_pick
                events.append(Event(
                    choices, misses, first, partial, len(set(previous[layer]).intersection(actual)),
                    len(eligible), len(misses.intersection(eligible)), calibrated,
                ))
            completed.append(actual)
            sources.append(demand.counters["source"])
        previous = completed
        layer_sources.extend(sources)
        positions.append(events)
        snapshots.append(demand.counters.copy())

    return positions, snapshots, layer_sources, demand


def load_placement():
    base = ref.paris_inventory(ref.load(ROOT / "logs/paris-cache.log")).payload
    bank = (ROOT / "logs/profile-v4.txt").read_bytes()
    require(sha256(bank).hexdigest() == BANK_DIGEST, "wrong frozen peer bank")
    require(bank == prepare(str(ROOT/"logs"/"frozen-chat.json"), 24), "frozen bank provenance mismatch")
    frozen = json.loads((ROOT / "logs/frozen-chat.json").read_text())
    rank = {divmod(key, EXPERTS): count for key, count in frozen["rank"]}
    pins = frozenset(divmod(int(key), EXPERTS) for key in bank.splitlines())
    require(len(pins) == CAP[0] and not pins.intersection(base), "wrong bank size or overlap")
    require(sum(ROW_BY_LAYER.values()) == ref.ROW_BYTES, "bad row-byte geometry")
    require(SLICE_ENDS[-1] == EXPERT, "bad native slice geometry")
    return base, pins, rank, frozen["training"]


def reconcile(name, expected_digest, base, pins, frozen, training):
    path = ROOT / "logs" / f"{name}-v4-peer.log"
    data = path.read_bytes()
    raw = data.decode()
    started = datetime.strptime(raw.splitlines()[0], "%a %b %d %H:%M:%S UTC %Y")
    require(sha256(data).hexdigest() == expected_digest, "wrong holdout archive hash")
    require(raw.splitlines()[1] == REVISION, "wrong source revision")
    require(all(datetime.fromisoformat(at) < started and digest != expected_digest
                for at, digest in training.values()), "training overlaps holdout")
    with redirect_stdout(io.StringIO()):
        _, observed = check_storage(path, base)
    n, seq, outputs, cache, scratch, config = ref.parse(path)
    require(config == CAP and str(BANK_DIGEST) in raw, "wrong live configuration")
    events, snapshots, layer_sources, state = replay(seq, n, base, pins, frozen)
    control = ref.replay(ref.plan(n, seq), n, base, *CAP, pins=pins)
    remote_counts = [tuple(map(int, row)) for row in re.findall(
        r"^peer_experts requests=(\d+) rows=(\d+) bytes=(\d+)$", raw, flags=re.M
    )]
    require(len(snapshots) == len(outputs) == len(control) == len(remote_counts),
            "incomplete counters")
    for i, (live, counts, peer) in enumerate(zip(control, snapshots, remote_counts, strict=True)):
        for key in ("misses", "hits", "writes", "evictions", "local_expert_hit_bytes",
                    "source", "compulsory", "partial"):
            require(counts[key] == live[key], (name, i, key, counts[key], live[key]))
        require((counts["peer_requests"], counts["peer_rows"], live["pinned"]) == peer,
                (name, i, "peer counts"))
        require(int(cache[i]["source"]) == counts["source"] and
                int(scratch[i]["misses"]) == counts["misses"], (name, i, "direct counter"))
    measured_layers = re.findall(r"^layer (\d+) .*?bytes=(\d+)$", raw, re.M)
    require(len(measured_layers) == len(layer_sources), "incomplete measured layers")
    for i, ((layer, byte_count), predicted) in enumerate(zip(measured_layers, layer_sources)):
        require(int(layer) == i % LAYERS and int(byte_count) == predicted,
                (name, i, layer, byte_count, predicted))

    # Prove the decision path leaves final scratch contents, every eviction,
    # every layer byte total, and every counter identical to a disabled run.
    _, vanilla_counts, vanilla_layers, vanilla = replay(seq, n, base, pins, frozen, forecast=False)
    variants = {0: events}
    states = [(snapshots, layer_sources, state)]
    for ahead in LOOKAHEADS[1:]:
        alternate, alt_counts, alt_layers, alt_state = replay(seq, n, base, pins, frozen, ahead=ahead)
        variants[ahead] = alternate
        states.append((alt_counts, alt_layers, alt_state))
    for counts, layers, state in states:
        require(counts == vanilla_counts and layers == vanilla_layers and
                state.eviction_order == vanilla.eviction_order and
                state.scratch.keys == vanilla.scratch.keys and
                state.scratch.last == vanilla.scratch.last and
                state.scratch.seen == vanilla.scratch.seen and
                state.scratch.tick == vanilla.scratch.tick, "staging changed demand state")
    visible = observed["visible_intervals"]
    accepted, excluded = events[:visible], events[visible:]
    source = snapshots[visible]["source"] - snapshots[0]["source"]
    require(sum(len(row.misses) * EXPERT + row.partial + ROW_BY_LAYER.get(layer, 0)
                for event in accepted for layer, row in enumerate(event)) == source,
            "visible accepted byte decomposition")
    cold_waits = [float(cache[i]["cold_wait_s"]) - float(cache[i - 1]["cold_wait_s"])
                  for i in range(1, visible + 1)]
    durations = [float(outputs[i]["seconds"]) for i in range(1, visible + 1)]
    require(all(0 <= wait < duration for wait, duration in zip(cold_waits, durations)),
            "invalid per-position exposed wait")
    evidence = {**observed, "archive_sha256": expected_digest, "source_revision": REVISION,
                "prompt_positions": n, "output_snapshots": len(outputs),
                "decode_layer_snapshots": len(layer_sources), "visible_source_B": source,
                "excluded_eos_positions": len(excluded), "eos_misses": sum(
                    len(row.misses) for event in excluded for row in event),
                "visible_partial_B": snapshots[visible]["partial"] - snapshots[0]["partial"],
                "first_use_misses_in_frozen_rank": sum(
                    key in frozen for event in accepted for row in event for key in row.first
                ),
                "decode_gemv_ms_per_layer_equivalent": 1000 * observed["gemv_s"] / (visible * LAYERS),
                "observed_evictions": snapshots[visible]["evictions"] - snapshots[0]["evictions"],
                "all_stage_and_eviction_checks_match": True}
    return variants, cold_waits, durations, evidence


def ratio(n, d):
    return n / d if d else None


def scores(name, events, eos, ahead=0):
    flat = [row for event in events for row in event]
    total = sum(len(row.misses) for row in flat)
    first = sum(len(row.first) for row in flat)
    for policy in POLICIES:
        issued = [row for row in flat if row.choices[policy] is not None]
        right = sum(row.choices[policy] in row.misses for row in issued)
        first_right = sum(row.choices[policy] in row.first for row in issued)
        false = len(issued) - right
        yield {
            "trace": name, "policy": policy, "lookahead_layers": ahead,
            "visible_positions": len(events),
            "layer_opportunities": len(flat), "routed_requests": TOP * len(flat),
            "uncached_misses": total, "first_use_misses": first, "repeat_misses": total - first,
            "prior_raw_route_overlap": sum(row.prior_overlap for row in flat),
            "prior_eligible_candidates": sum(row.prior_eligible for row in flat),
            "prior_eligible_misses": sum(row.prior_covers for row in flat),
            "issued": len(issued), "true_misses_covered": right,
            "first_use_covered": first_right, "repeat_covered": right - first_right,
            "false_positives": false, "fallback_misses_if_fully_staged": total - right,
            "precision": ratio(right, len(issued)), "miss_coverage": ratio(right, total),
            "request_coverage": ratio(right, TOP * len(flat)),
            "full_false_read_B": false * EXPERT, "original_miss_read_B": total * EXPERT,
            "original_miss_plus_false_B": (total + false) * EXPERT,
            "peak_extra_payload_B": EXPERT if issued else 0,
            "excluded_eos_issues": sum(row.choices[policy] is not None for step in eos for row in step),
            "excluded_eos_true": sum(row.choices[policy] in row.misses for step in eos for row in step),
        }


def slice_cancel(lead_s, rate):
    """Bytes and gate-blocking tail after cancel at a native slice boundary."""
    if lead_s <= 0:
        return 0, 0.0
    scanned = min(EXPERT, lead_s * rate)
    end = next(end for end in SLICE_ENDS if end >= scanned)
    return end, (end - scanned) / rate


def latency(name, events, cold_waits, durations, ahead=0):
    """Sensitivity, anchored to measured joins. Every assumption is explicit."""
    for rate in (359_115_000, 985_000_000):
        expert_s = EXPERT / rate
        for lead_ms in (0, 5, 10, 20, 40, 60):
            lead = lead_ms / 1000
            moved_per_hit = min(lead, expert_s)
            cancelled_B, cancel_tail_s = slice_cancel(lead, rate)
            for policy in POLICIES:
                gross = net_cancel = net_full = blanket_full = 0.0
                no_late_cold_wait = covered_token_wait = 0.0
                right_total = wrong = 0
                for event, wait in zip(events, cold_waits, strict=True):
                    source = [len(row.misses) * EXPERT + row.partial for row in event]
                    token_B = sum(source)
                    require(token_B or not wait, "wait without an expert read")
                    token_covered = 0
                    for row, cold_B in zip(event, source):
                        pick = row.choices[policy]
                        if pick is None:
                            continue
                        exposed = wait * cold_B / token_B if token_B else 0.0
                        right = pick in row.misses
                        credit = min(exposed, moved_per_hit) if right else 0.0
                        gross += credit
                        if right:
                            token_covered += 1
                            net_cancel += credit
                            net_full += credit
                        else:
                            wrong += 1
                            if not cold_B:
                                no_late_cold_wait += cancel_tail_s
                            # Stress case: tail blocks even where the
                            # existing target has no cold worker to join.
                            net_cancel -= cancel_tail_s
                            net_full -= max(0.0, expert_s - lead)
                    if token_covered:
                        right_total += token_covered
                        covered_token_wait += wait
                        blanket_full += min(wait, token_covered * moved_per_hit)

                wall = sum(durations)
                mean_credit = gross / right_total if right_total else None
                yield {
                    "trace": name, "policy": policy, "lookahead_layers": ahead,
                    "rate_MBps": rate / 1e6,
                    "exclusive_idle_lead_ms_per_layer": lead_ms, "decode_wall_s": wall,
                    "decode_exposed_cold_s": sum(cold_waits), "covered_tokens_exposed_s": covered_token_wait,
                    "ideal_per_token_bound_s": blanket_full,
                    "allocated_gross_hide_s": gross, "net_slice_cancel_s": net_cancel,
                    "net_full_read_s": net_full, "cancel_tail_on_zero_miss_layer_s": no_late_cold_wait,
                    "full_on_busy_device_net_s": gross - wrong * expert_s,
                    "on_time_true_blocks": right_total if lead >= expert_s else 0,
                    "true_checkpoint_B_remaining_at_gate": (
                        right_total * max(0, EXPERT - lead * rate)
                    ),
                    "break_even_precision_cancel_tail_only": (
                        ratio(cancel_tail_s, cancel_tail_s + mean_credit)
                        if mean_credit is not None else None
                    ),
                    "cancel_false_B": wrong * cancelled_B, "full_false_B": wrong * EXPERT,
                    "cancel_net_ms_per_visible": 1000 * net_cancel / len(events),
                    "cancel_net_pct_decode_wall": 100 * net_cancel / wall,
                    "cancel_budget_ms_per_layer_for_all_CPU": (
                        1000 * net_cancel / (LAYERS * len(events))
                    ),
                }


def write_result(filename, rows):
    with (HERE / filename).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: round(value, 8) if isinstance(value, float) else value
                             for key, value in row.items()})


def main():
    base, pins, frozen, training = load_placement()
    evidence = {
        "frozen_bank_sha256": BANK_DIGEST, "frozen_rank_size": len(frozen),
        "frozen_training": training, "scratch_slots": CAP[0], "first_touch": CAP[1],
        "base_full_experts": sum(size == EXPERT for size in base.values()),
        "base_partial_experts": sum(size < EXPERT for size in base.values()),
        "expert_payload_B": EXPERT, "traces": {},
    }
    score_rows, latency_rows = [], []
    for name, digest in ARCHIVES.items():
        variants, cold_waits, durations, report = reconcile(name, digest, base, pins, frozen, training)
        evidence["traces"][name] = report
        visible = report["visible_intervals"]
        for ahead, positions in variants.items():
            events, eos = positions[:visible], positions[visible:]
            score_rows.extend(scores(name, events, eos, ahead))
            latency_rows.extend(latency(name, events, cold_waits, durations, ahead))
        print(f"{name}: matched {report['output_snapshots']} output and "
              f"{report['decode_layer_snapshots']} decode-layer snapshots")
    write_result("scores.csv", score_rows)
    write_result("latency.csv", latency_rows)
    (HERE / "reconciliation.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
