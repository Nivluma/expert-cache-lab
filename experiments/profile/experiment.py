#!/usr/bin/env python3
"""Replay 29718a9 and test frozen, exact-expert placement from archived routes."""
from __future__ import annotations
import os

import argparse
import csv
from collections import Counter
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from hashlib import sha256
from heapq import heappop, heappush
import importlib.util
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

SOURCE = Path(os.environ.get("EXPERT_CACHE_LAB_DATA", Path(__file__).resolve().parents[2] / "data"))
CODE = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
REVISION = "29718a9adab752679c7f14081d380ff92ccb83ca"
POLICY = "physical-expert-demand-frequency-v1"
CAPACITIES = (8, 24, 40)
# The allowlist binds family and archive order to exact bytes. The completion
# timestamps and Hello provenance are recorded in README.md.
DATASETS = {
    "hello": ("hello-reference", "hello-greeting", 0,
              "9ae355c0f8d41049b22f665a8590fd4d80c1f6871e45ba0e5bc234998f462f96"),
    "code": ("code-admit-v2", "fibonacci-completion", 1,
             "4feeeda53a71395d586926bb1a4088ed2bb89a4db3434203998267a58ff54472"),
    "math": ("math-admit", "17-times-13-chat", 2,
             "dbf3dfeb5f0fe28b1c590755033363f92ecec716663870debd5f5a15d869c5d4"),
}
SPLITS = (("code", "math", True), ("hello", "code", True), ("hello", "math", True),
          ("math", "code", False))
SCENARIOS = {
    # Checkpoint supplier, node 1 SSD reads/writes, node 2 SSD reads/writes, bulk link.
    "slow-source": (0.350, 3.34, 1.50, 3.34, 1.50, 3.00),
    "probe-rate-source": (0.986, 3.34, 1.50, 3.34, 1.50, 3.00),
    "contended-peer": (0.986, 3.34, 1.50, 1.70, 1.00, 2.00),
}


def load_admission(root):
    path = root / "experiments/admission/replay.py"
    spec = importlib.util.spec_from_file_location("archived_admission", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# Import only functions and constants. Calling the prior replay's CLI would
# load older code traces and write under its own directory.
admission = load_admission(CODE)
GB, GIB = admission.GB, admission.GIB
EXPERT, RECORD, LAYERS, TOP, NEXPERTS = (
    admission.EXPERT, admission.RECORD, admission.LAYERS, admission.TOP, admission.EXPERTS
)
ROW_BYTES = admission.ROW_BYTES
LIVE_SLOTS = 8 * GIB // EXPERT
Expert = tuple[int, int]


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class RouteTrace:
    name: str
    prompt: tuple[int, ...]
    routes: list[list[tuple[Expert, ...]]]
    digest: str
    outputs: list[dict[str, int | float]]
    prompt_unions: list[int]
    layer_source: list[int]
    started: datetime | None = None
    loaded_seconds: float = 0


def load_trace(root, name):
    filename, _, _, expected_digest = DATASETS[name]
    path = root / "logs" / f"{filename}.log"
    if name == "hello":
        trace = admission.load(path)
        require(trace.digest == expected_digest, "unregistered Hello trace digest")
        return RouteTrace(name, trace.prompt, trace.routes, trace.digest, [], [], [])
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    require(digest == expected_digest, f"unregistered {name} trace digest")
    lines = data.decode().splitlines()
    started = datetime.strptime(lines[0], "%a %b %d %H:%M:%S UTC %Y").replace(tzinfo=timezone.utc)
    require(lines[1] == REVISION, "unexpected live source revision")
    require("prefill_mode=official" in lines, "expected official grouped prefill")
    require(f"scratch_slots={LIVE_SLOTS} threshold=2" in lines, "unexpected live tier")
    prompt = ()
    loaded_seconds = 0.0
    routes, prompt_unions, outputs, layer_source = [], [], [], []

    for line in lines:
        if line.startswith("load_s="):
            match = re.fullmatch(r"load_s=([0-9.]+) prompt=([\d,]+), greedy n=(\d+)", line)
            require(match and not prompt, "invalid or duplicate prompt")
            loaded_seconds = float(match[1])
            prompt = tuple(map(int, match[2].split(",")))
        elif line.startswith("prompt_layer "):
            _, layer, *_ = line.split()
            require(int(layer) == len(prompt_unions), "unexpected prompt layer order")
            prompt_unions.append(int(re.search(r"\bexpert_loads=(\d+)", line)[1]))
        elif line.startswith("route "):
            _, pos, layer, *pairs = line.split()
            pos, layer = int(pos), int(layer)
            if pos == len(routes):
                routes.append([])
            require(pos == len(routes) - 1 and layer == len(routes[-1]), "bad route order")
            parsed = [pair.split("@") for pair in pairs]
            keys = [int(key) for key, _ in parsed]
            require(len(keys) == TOP and keys == sorted(set(keys))
                    and all(0 <= key < NEXPERTS for key in keys)
                    and abs(sum(float(weight) for _, weight in parsed) - 1.5) < 2e-5,
                    "invalid top-six route")
            routes[-1].append(tuple((layer, key) for key in keys))
        elif line.startswith("layer "):
            _, layer, *_ = line.split()
            require(int(layer) == len(layer_source) % LAYERS, "bad telemetry layer order")
            layer_source.append(int(re.search(r"\bbytes=(\d+)", line)[1]))
        elif line.startswith(("output ", "cache ", "scratch ")):
            label, *parts = line.split()
            if label == "output":
                require(int(parts.pop(0)) == len(outputs), "bad output order")
                outputs.append({})
            seen = outputs[-1]
            telemetry = re.findall(r"\b(\w+)=(\d+(?:\.\d+)?)\b", " ".join(
                part for part in parts if not part.startswith("top=")))
            for key, value in telemetry:
                require(key not in seen, f"repeated telemetry field {key}")
                seen[key] = float(value) if "." in value else int(value)
    require(prompt and outputs and len(prompt_unions) == LAYERS
            and len(routes) == len(prompt) + len(outputs) - 1
            and len(layer_source) == (len(outputs) - 1) * LAYERS
            and all(len(position) == LAYERS for position in routes), "incomplete live trace")
    return RouteTrace(name, prompt, routes, digest, outputs,
                      prompt_unions, layer_source, started, loaded_seconds)


def demand_positions(trace):
    """One row per phase interval, each containing (layer batch, multiplicity)."""
    prompt_n = len(trace.prompt)
    prompt_batches = []
    for layer in range(LAYERS):
        multiplicity = Counter(key for position in trace.routes[:prompt_n] for key in position[layer])
        # Each group is staged and consumed before proceeding to the next ID.
        prompt_batches.extend(((key, count),) for key, count in sorted(multiplicity.items()))
    yield prompt_batches
    for position in trace.routes[prompt_n:]:
        yield [tuple((key, 1) for key in layer) for layer in position]


class Scratch:
    """Live touch/store ordering, including a min-slot-index tie on equal ticks."""
    def __init__(self, slots, threshold):
        self.slots = slots
        self.threshold = threshold
        self.tick = 0
        self.seen = Counter()
        self.keys = [None] * slots
        self.last = [0] * slots
        self.locations = {}
        self.lru = [(0, slot) for slot in range(slots)]

    def touch(self, key, multiplicity):
        if not self.slots:
            return False, False
        self.seen[key] += multiplicity
        self.tick += 1
        slot = self.locations.get(key)
        if slot is None:
            return False, self.seen[key] >= self.threshold
        self.last[slot] = self.tick
        heappush(self.lru, (self.tick, slot))
        return True, False

    def store(self, key):
        require(key not in self.locations, "duplicate store")
        previous, slot = heappop(self.lru)
        while previous != self.last[slot]:
            previous, slot = heappop(self.lru)
        victim = self.keys[slot]
        if victim is not None:
            del self.locations[victim]
        self.keys[slot] = key
        self.locations[key] = slot
        self.last[slot] = self.tick
        heappush(self.lru, (self.tick, slot))
        return victim


@dataclass
class Flow:
    physical_requests: int = 0
    base_bytes: int = 0
    partial_source: int = 0
    row_source: int = 0
    first_source: int = 0
    repeat_below_two_source: int = 0
    repeat_at_least_two_source: int = 0
    local_hits: int = 0
    local_misses: int = 0
    local_writes: int = 0
    local_evictions: int = 0
    local_spill_reads: int = 0
    peer_hits: int = 0
    peer_first_hits: int = 0
    peer_writes: int = 0
    peer_evictions: int = 0

    @property
    def source(self):
        return (self.partial_source + self.row_source + self.first_source
                + self.repeat_below_two_source + self.repeat_at_least_two_source)


def aggregate(rows):
    return Flow(**{field.name: sum(getattr(row, field.name) for row in rows)
                   for field in fields(Flow)})


def replay(trace, base, *, local_slots=LIVE_SLOTS, local_threshold=2,
           pins=frozenset(), peer_slots=0, peer_threshold=1, spill=False):
    require(not spill or peer_slots > 0, "spill needs a peer tier")
    local = Scratch(local_slots, local_threshold)
    peer = Scratch(peer_slots, peer_threshold)
    observed = Counter()
    output_rows, layer_sources = [], []
    cumulative_source = 0
    for index, batches in enumerate(demand_positions(trace)):
        row = Flow()
        if index == 0:
            row.row_source = len(trace.prompt) * ROW_BYTES
        for layer_idx, batch in enumerate(batches):
            if index > 0:
                row.row_source += {0: 10_240, 1: 6_336, 14: 6_336}.get(layer_idx, 0)
            pending_local, pending_peer = [], []
            for key, multiplicity in batch:
                row.physical_requests += 1
                base_bytes = base.get(key, 0)
                row.base_bytes += base_bytes
                if base_bytes:
                    row.partial_source += EXPERT - base_bytes
                    continue
                prior = observed[key]
                observed[key] += multiplicity
                if key in pins:
                    row.peer_hits += 1
                    row.peer_first_hits += prior == 0
                    continue
                local_hit, local_store = local.touch(key, multiplicity)
                if local_hit:
                    row.local_hits += 1
                    continue
                row.local_misses += bool(local_slots)
                if local_store:
                    pending_local.append(key)
                peer_hit, peer_store = peer.touch(key, multiplicity)
                if peer_store and not spill:
                    pending_peer.append(key)
                if peer_hit:
                    row.peer_hits += 1
                elif prior == 0:
                    row.first_source += EXPERT
                elif prior == 1:
                    row.repeat_below_two_source += EXPERT
                else:
                    row.repeat_at_least_two_source += EXPERT
            # All hits are resolved before any writes. Each store gets the
            # final batch tick. Locally a peer hit can supply a second-touch fill.
            for key in pending_local:
                victim = local.store(key)
                row.local_evictions += victim is not None
                row.local_writes += 1
                if spill and victim is not None and victim not in peer.locations:
                    # The victim is copied from its Node 1 slot before overwrite.
                    row.local_spill_reads += 1
                    row.peer_evictions += peer.store(victim) is not None
                    row.peer_writes += 1
            for key in pending_peer:
                row.peer_evictions += peer.store(key) is not None
                row.peer_writes += 1
            if index:
                layer_sources.append(cumulative_source + row.source)
        require(row.source - row.row_source + row.base_bytes
                + (row.local_hits + row.peer_hits) * EXPERT == row.physical_requests * EXPERT,
                "routed payload conservation failed")
        cumulative_source += row.source
        output_rows.append(row)
    return output_rows, layer_sources


def reconcile(trace, rows, layer_sources):
    require(layer_sources == trace.layer_source, f"{trace.name}: layer checkpoint mismatch")
    unions, count = [], 0
    for layer in range(LAYERS):
        count += len({key for pos in trace.routes[:len(trace.prompt)] for key in pos[layer]})
        unions.append(count)
    require(unions == trace.prompt_unions, f"{trace.name}: prompt union mismatch")
    for index, (row, log) in enumerate(zip(rows, trace.outputs, strict=True)):
        curr = aggregate(rows[:index+1])
        checks = {
            "bytes": row.source, "source": curr.source, "written": 0,
            "cumulative_expert_bytes": curr.physical_requests * EXPERT,
            "staged_bytes": curr.physical_requests * EXPERT,
            "local_expert_hit_bytes": curr.base_bytes,
            "hits": curr.local_hits, "misses": curr.local_misses,
            "writes": curr.local_writes, "evictions": curr.local_evictions,
            "hit_bytes": curr.local_hits * EXPERT, "written_bytes": curr.local_writes * EXPERT,
        }
        errors = {key: (sim, log.get(key)) for key, sim in checks.items() if sim != log.get(key)}
        require(not errors, f"{trace.name} output {index}: {errors}")


def split_status(training, holdout, *, historical=True):
    require(training in DATASETS and holdout in DATASETS, "unregistered prompt trace")
    _, train_family, train_order, _ = DATASETS[training]
    _, test_family, test_order, _ = DATASETS[holdout]
    require(train_family != test_family, "shared prompt family")
    chronological = train_order < test_order
    require(chronological or not historical, "training was collected after holdout")
    return "chronological" if chronological else "counterfactual-replay-order"


def tie_break(key):
    return sha256(f"{POLICY}:{key[0]}:{key[1]}".encode()).digest()


def train(trace, base, base_digest):
    """Only the training trace and frozen Paris metadata enter placement."""
    counts = Counter(key for phase in demand_positions(trace) for batch in phase
                     for key, _ in batch if key not in base)
    keys = sorted(counts, key=lambda key: (-counts[key], tie_break(key)))
    return {
        "policy": POLICY, "schema": 1, "model": "DeepSeek-V4.1-Flash-1214",
        "layout": "native-fp4-all-weights-scales", "payload_bytes": EXPERT, "record_bytes": RECORD,
        "base_log_sha256": base_digest, "train": trace.name,
        "training_family": DATASETS[trace.name][1], "training_log_sha256": trace.digest,
        "prompt_tokens": list(trace.prompt), "ranked": [[*key, counts[key]] for key in keys],
    }


def encode(profile):
    return json.dumps(profile, sort_keys=True, separators=(",", ":")).encode() + b"\n"


def get_pins(snapshot, base, base_digest, capacity):
    require(isinstance(capacity, int) and capacity >= 0, "invalid profile capacity")
    payload = json.loads(snapshot)
    require(encode(payload) == snapshot and payload["schema"] == 1
            and payload["policy"] == POLICY and payload["model"] == "DeepSeek-V4.1-Flash-1214"
            and payload["layout"] == "native-fp4-all-weights-scales"
            and payload["payload_bytes"] == EXPERT and payload["record_bytes"] == RECORD
            and payload["base_log_sha256"] == base_digest
            and payload["train"] in DATASETS
            and payload["training_family"] == DATASETS[payload["train"]][1]
            and payload["training_log_sha256"] == DATASETS[payload["train"]][3],
            "incompatible frozen profile")
    scores = {(layer, expert): score for layer, expert, score in payload["ranked"]}
    require(len(scores) == len(payload["ranked"]) and not scores.keys() & base.keys()
            and all(0 <= layer < LAYERS and 0 <= expert < NEXPERTS and score > 0
                    for (layer, expert), score in scores.items())
            and list(scores) == sorted(scores, key=lambda key: (-scores[key], tie_break(key))),
            "invalid ranked expert keys")
    return frozenset(list(scores)[:capacity * GIB // RECORD])


def budget_cost(flow, live, npre, scenario):
    source, n1_read, n1_write, n2_read, n2_write, bulk = SCENARIOS[scenario]
    setup = npre * (
        EXPERT / source + RECORD / n2_write + EXPERT / bulk
    ) / GB
    saved = (live.source - flow.source) / (GB * source)
    saved += (live.local_hits - flow.local_hits - flow.local_spill_reads) * EXPERT / (GB * n1_read)
    saved += (live.local_writes - flow.local_writes) * EXPERT / (GB * n1_write)
    saved -= flow.peer_hits * RECORD / (GB * n2_read)
    saved -= flow.peer_writes * RECORD / (GB * n2_write)
    saved -= (flow.peer_hits + flow.peer_writes) * EXPERT / (GB * bulk)
    return setup, saved


def save_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def describe_split(train_name, holdout, snapshot, *, historical=True):
    label = split_status(train_name, holdout.name, historical=historical)
    profile = json.loads(snapshot)
    require(profile["train"] == train_name and profile["training_log_sha256"] != holdout.digest
            and tuple(profile["prompt_tokens"]) != holdout.prompt, "holdout alias")
    return label


def write_profile(root, name, destination, paris, base):
    path = destination / f"rank-{name}.json"
    snapshot = encode(train(load_trace(root, name), base, paris.digest))
    with NamedTemporaryFile(dir=destination, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(snapshot)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def evaluate(root, destination, *, train_profiles=True):
    paris = admission.load(root / "logs/paris-cache.log")
    inventory = admission.paris_inventory(paris)
    base = inventory.payload
    print(f"Paris base {paris.digest}: {sum(n == EXPERT for n in base.values())} whole, "
          f"{sum(n != EXPERT for n in base.values())} partial; no scored Paris trace")
    snapshots = {}
    # First pass emits only profiles, one independent, whitelisted trace per file.
    # The immutable profile bytes handed to the scorer are read back from disk.
    for name in DATASETS:
        path = destination / f"rank-{name}.json"
        if train_profiles:
            write_profile(root, name, destination, paris, base)
        snapshots[name] = path.read_bytes()
        require(json.loads(snapshots[name])["train"] == name, "profile filename mismatch")
        print(f"{path.name}: {sha256(snapshots[name]).hexdigest()},"
              f" {len(json.loads(snapshots[name])['ranked'])} ranked cold keys")
    summaries, service, observed_rows = [], [], []
    inputs = {"paris-cache.log": paris.digest,
              "experiments/admission/replay.py": sha256(
                  (CODE / "experiments/admission/replay.py").read_bytes()).hexdigest()}
    for name in DATASETS:
        trace = load_trace(root, name)
        inputs[f"{DATASETS[name][0]}.log"] = trace.digest
        if not trace.outputs:
            continue
        live, layers = replay(trace, base)
        reconcile(trace, live, layers)
        print(f"{name}: {len(trace.prompt_unions)} prompt union counters, {len(layers)} layer source "
              f"counters, {len(trace.outputs)} output ledgers reconcile exactly")
        for i, (row, log) in enumerate(zip(live, trace.outputs, strict=True)):
            observed_rows.append(dict(trace=name, output=i, output_id=log["id"],
                                      elapsed_seconds=log["seconds"],
                                      checkpoint_bytes=row.source, **asdict(row)))
        def record(policy, status, cap, rows, pins=frozenset()):
            for phase, selection in (("prompt", slice(0, 1)), ("decode", slice(1, None)),
                                     ("request", slice(None))):
                flow = aggregate(rows[selection])
                baseline = aggregate(live[selection])
                dimensions = dict(holdout=name, policy=policy, validity=status,
                                  node2_budget_gib=cap, phase=phase)
                avoided = baseline.source - flow.source
                summaries.append(dict(dimensions, positions=len(rows[selection]),
                                      preposition_records=len(pins), checkpoint_bytes=flow.source,
                                      checkpoint_saved_vs_live_bytes=avoided, **asdict(flow)))
                for scenario in SCENARIOS:
                    cost, savings = budget_cost(flow, baseline, len(pins), scenario)
                    service.append(dict(dimensions, scenario=scenario, setup_seconds=cost,
                                        steady_savings_seconds=savings,
                                        requests_to_repay=(cost / savings if savings > 0
                                                           and phase == "request" else "")))

        record("live-node1-second", "counter-reconciled", 0, live)
        record("no-scratch", "offline-model", 0, replay(trace, base, local_slots=0)[0])
        unbounded = LAYERS * NEXPERTS
        for touch in (1, 2):
            record(f"unbounded-local-touch{touch}", "capacity-bound", 0,
                   replay(trace, base, local_slots=unbounded, local_threshold=touch)[0])
        for cap in CAPACITIES:
            slots = cap * GIB // RECORD
            for threshold in (1, 2):
                record(f"node1-plus-peer-touch{threshold}", "offline-model", cap,
                       replay(trace, base, peer_slots=slots, peer_threshold=threshold)[0])
            record("node1-plus-peer-spill", "offline-model", cap,
                   replay(trace, base, peer_slots=slots, spill=True)[0])
            for train_name, holdout_name, historical in SPLITS:
                if holdout_name != name:
                    continue
                snapshot = snapshots[train_name]
                status = describe_split(train_name, trace, snapshot, historical=historical)
                pins = get_pins(snapshot, base, paris.digest, cap)
                record(f"node1-plus-frozen-{train_name}", status, cap,
                       replay(trace, base, pins=pins)[0], pins)
    for filename, rows in (("reconciled.csv", observed_rows), ("traffic.csv", summaries),
                           ("service.csv", service)):
        save_csv(destination / filename, rows)
    (destination / "inputs.json").write_bytes(encode(inputs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=SOURCE, help="read-only routing log root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train-only", choices=tuple(DATASETS),
                      help="write one profile using only its training trace and Paris base")
    mode.add_argument("--score-only", action="store_true",
                      help="replay using existing frozen profiles without refitting")
    args = parser.parse_args()
    if args.train_only:
        paris = admission.load(args.root / "logs/paris-cache.log")
        path = write_profile(args.root, args.train_only, HERE, paris,
                             admission.paris_inventory(paris).payload)
        print(f"{path.name}: {sha256(path.read_bytes()).hexdigest()}")
    else:
        evaluate(args.root, HERE, train_profiles=not args.score_only)


if __name__ == "__main__":
    main()
