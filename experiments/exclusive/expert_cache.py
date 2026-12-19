"""Offline replay of exact native expert demand. Python standard library only."""
import os
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(os.environ.get("EXPERT_CACHE_LAB_DATA", Path(__file__).resolve().parents[2] / "data"))
GB = 10**9
GIB = 1 << 30
EXPERT = 18_800_640
LAYERS, EXPERTS, TOP = 40, 384, 6
ROW_READ = {0: 10_240, 1: 6_336, 14: 6_336}
SLICES = (5_898_240, 368_640, 5_898_240, 368_640, 4_718_592, 294_912, 1_179_648, 73_728)
SLOTS = 24 * GIB // EXPERT
BANK_SLOTS = 24 * GIB // (EXPERT + 72)
FRAME = 40_960
BULK = 4_190_208
IN_ROW, OUT_ROW = 20_484, 20_480


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def ceildiv(n, d):
    return (n + d - 1) // d


def fields(line):
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


@dataclass
class Trace:
    name: str
    digest: str
    start: datetime
    prompt: tuple
    load_s: float
    routes: list
    outputs: list
    layers: list
    cache: list
    scratch: list
    slots: int
    threshold: int

    @property
    def visible(self):
        return len(self.outputs) - 1 - (self.outputs[-1]["id"] == "1")

    def schedule(self):
        """First output uses per-layer prompt unions sorted by native expert ID."""
        prefill = []
        for layer in range(LAYERS):
            counts = Counter(key for pos in self.routes[:len(self.prompt)] for key in pos[layer])
            prefill.append([[(key, rows)] for key, rows in sorted(counts.items())])
        yield prefill
        for pos in self.routes[len(self.prompt):]:
            yield [[[(key, 1) for key in group]] for group in pos]


def read_trace(path, *, paris=False):
    data = path.read_bytes()
    raw = data.decode()
    lines = raw.splitlines()
    routes, outputs, layers, cache, scratch, logits = [], [], [], [], [], []
    mode = re.search(r"^scratch_slots=(\d+) threshold=(\d+)", raw, re.M)
    load = re.search(r"^load_s=([.\d]+) prompt=([\d,]+), greedy n=(\d+)$", raw, re.M)
    check(load is not None, f"{path}: missing launch")
    check(raw.count("guard exit=0") == (1 if paris else 2), f"{path}: failed or incomplete guards")
    check(paris or (mode and "prefill_mode=official" in raw), f"{path}: unexpected mode")
    check("peer_experts " not in raw, f"{path}: expected no run-time bank")
    prompt = tuple(map(int, load[2].split(",")))
    for line in lines:
        if line.startswith("route "):
            _, pos, layer, *picks = line.split()
            pos, layer = int(pos), int(layer)
            if pos == len(routes):
                routes.append([])
            check(routes and pos == len(routes) - 1 and layer == len(routes[-1]),
                  f"{path}: route order")
            pairs = [s.split("@") for s in picks]
            ids, weights = [int(k) for k, _ in pairs], [float(w) for _, w in pairs]
            check(len(ids) == len(set(ids)) == TOP and ids == sorted(ids)
                  and all(0 <= k < EXPERTS for k in ids)
                  and all(0 <= w <= 1.50001 for w in weights)
                  and abs(sum(weights) - 1.5) < 2e-5, f"{path}: invalid route")
            routes[-1].append(tuple(layer * EXPERTS + key for key in ids))
        elif line.startswith("output "):
            check(int(line.split()[1]) == len(outputs), f"{path}: output order")
            outputs.append(fields(line))
        elif line.startswith("layer "):
            layers.append(int(fields(line)["bytes"]))
        elif line.startswith("cache "):
            cache.append(fields(line))
        elif line.startswith("scratch "):
            scratch.append(fields(line))
        elif line.startswith("logits_sha256 "):
            _, index, digest = line.split()
            check(int(index) == len(logits) and re.fullmatch("[0-9a-f]{64}", digest),
                  f"{path}: invalid logit sequence")
            logits.append(digest)
    check(outputs and (len(outputs) == int(load[3]) or outputs[-1]["id"] == "1")
          and all(row["id"] != "1" for row in outputs[:-1]), f"{path}: premature exit")
    layer_positions = len(routes) if paris else len(outputs) - 1
    check(len(routes) == len(prompt) + len(outputs) - 1 and all(len(r) == LAYERS for r in routes)
          and len(layers) == layer_positions * LAYERS
          and len(cache) == len(outputs), f"{path}: incomplete telemetry")
    check(paris or len(scratch) == len(logits) == len(outputs), f"{path}: missing snapshots")
    return Trace(path.name, sha256(data).hexdigest(),
                 datetime.strptime(lines[0], "%a %b %d %H:%M:%S UTC %Y"), prompt,
                 float(load[1]), routes, outputs, layers, cache, scratch,
                 *(map(int, mode.groups()) if mode else (0, 0)))


def frozen_inventory(paris):
    # The last Paris token filled the 24 GiB base. Reconstruct its final
    # partial expert records with the observed total and first-fit sizes.
    order = list(dict.fromkeys(key for position in paris.routes for layer in position for key in layer))
    earlier = set(key for position in paris.routes[:-1] for layer in position for key in layer)
    dense = int(paris.cache[-2]["written"]) - len(earlier) * EXPERT
    written = int(paris.cache[-1]["written"])
    count, partial = divmod(written - dense, EXPERT)
    check(sum(SLICES) == EXPERT and 0 < dense and len(earlier) <= count < len(order),
          "invalid Paris fill geometry")
    room = 24 * GIB - dense - count * (EXPERT + len(SLICES) * 64)
    allocations = set()
    for available in range(partial, room + 1, 64):
        fit, remaining = [], available
        for key in order[count:]:
            for size in SLICES:
                if remaining >= size + 64:
                    remaining -= size + 64
                    fit.append((key, size))
        if partial == sum(size for _, size in fit):
            allocations.add(tuple(fit))
    check(len(allocations) == 1, "ambiguous Paris partial inventory")
    base = Counter(dict.fromkeys(order[:count], EXPERT))
    for key, size in allocations.pop():
        base[key] += size
    check(sum(base.values()) + dense == written, "Paris payload mismatch")
    return base, dense


def frozen_rank(path, base, training):
    frozen = json.loads(path.read_text())
    expected = {name: [tr.start.isoformat(), tr.digest] for name, tr in training.items()}
    check(frozen["training"] == expected, "training provenance changed")
    count = Counter(key for tr in training.values() for phase in tr.schedule()
                    for layer in phase for group in layer for key, _ in group if key not in base)
    ranked = sorted(count.items(), key=lambda pair: (-pair[1], pair[0]))
    check(frozen["rank"] == [list(pair) for pair in ranked], "frozen rank does not match training")
    return tuple(key for key, _ in ranked)


class Local:
    """Scratch-equivalent LRU. Equal store ticks break by physical slot ID."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = {}
        self.free = list(reversed(range(capacity)))

    def touch(self, key, tick):
        if key not in self.entries:
            return False
        _, slot = self.entries[key]
        self.entries[key] = tick, slot
        return True

    def oldest(self):
        return min(self.entries, key=self.entries.__getitem__) if self.entries else None

    def put(self, key, tick):
        check(self.capacity and key not in self.entries, "invalid local insert")
        victim = None
        if self.free:
            slot = self.free.pop()
        else:
            victim = self.oldest()
            _, slot = self.entries.pop(victim)
        self.entries[key] = tick, slot
        return victim


class Remote:
    """Exclusive remote storage. Protected entries have at least one SSD hit."""

    def __init__(self, capacity, protected):
        self.capacity = capacity
        self.protected_limit = min(capacity - 1, capacity * 3 // 4) if protected and capacity else 0
        self.probation = OrderedDict()
        self.protected = OrderedDict()
        self.had_hit = set()

    def __len__(self):
        return len(self.probation) + len(self.protected)

    def __contains__(self, key):
        return key in self.probation or key in self.protected

    def touch(self, key, tick):
        if key in self.protected:
            self.protected.move_to_end(key)
            self.protected[key] = tick
        elif key in self.probation:
            self.probation.pop(key)
            if self.protected_limit:
                self.protected[key] = tick
                if len(self.protected) > self.protected_limit:
                    victim, _ = self.protected.popitem(last=False)
                    self.probation[victim] = tick
            else:
                self.probation[key] = tick
        else:
            return False
        self.had_hit.add(key)
        return True

    def victim_tick(self):
        return next(iter(self.probation.values()), float("inf"))

    def put(self, key, tick):
        check(self.capacity and key not in self, "invalid remote insert")
        evicted = unused = False
        if len(self) == self.capacity:
            old, _ = self.probation.popitem(last=False)
            evicted = True
            unused = old not in self.had_hit
            self.had_hit.discard(old)
        self.probation[key] = tick
        return evicted, unused

    def unused(self):
        return len(self) - len(self.had_hit)


@dataclass(frozen=True)
class Policy:
    name: str
    local_slots: int = SLOTS
    remote_slots: int = 0
    threshold: int = 1
    placement: str = "local"
    protect: bool = False
    max_ship: int = BANK_SLOTS
    max_ship_layer: int = 6
    prompt_ship: bool = True
    once_per_request: bool = False
    min_visits: int = 1
    pins: frozenset = frozenset()


@dataclass
class Run:
    steps: list
    layers: list
    remote_unused: int
    remote_live: int
    local_live: int
    same_key_reships: int
    retained_remote: int

    def phase(self, subset):
        return sum((self.steps[i] for i in subset), Counter())


@dataclass
class Replay:
    policy: Policy
    base: dict
    tick: int = 0
    local: Local = field(init=False)
    remote: Remote = field(init=False)
    seen: Counter = field(init=False)
    visits: Counter = field(init=False)
    observed: set = field(init=False)
    shipped: set = field(init=False)

    def __post_init__(self):
        self.local = Local(self.policy.local_slots)
        self.remote = Remote(self.policy.remote_slots, self.policy.protect)

    def run(self, trace, *, retain_remote=False, retain_local=False):
        policy = self.policy
        retained = len(self.remote) if retain_remote else 0
        if not retain_local:
            self.local = Local(policy.local_slots)
        if not retain_remote:
            self.remote = Remote(policy.remote_slots, policy.protect)
        if not retain_remote and not retain_local:
            self.tick = 0
        self.seen, self.visits, self.observed, self.shipped = Counter(), Counter(), set(), set()
        run_ships = reships = source = 0
        steps, layers = [], []
        for step, layer_batches in enumerate(trace.schedule()):
            flow = Counter()
            for layer, groups in enumerate(layer_batches):
                layer_ships = 0
                flow["source_rows"] += ROW_READ.get(layer, 0) * (1 if step else len(trace.prompt))

                def can_ship(key):
                    return (policy.remote_slots and run_ships < policy.max_ship
                            and layer_ships < policy.max_ship_layer and (step or policy.prompt_ship)
                            and self.visits[key] >= policy.min_visits
                            and (not policy.once_per_request or key not in self.shipped))

                def execute_remotely(rows):
                    flow["eval_calls"] += 1
                    flow["eval_rows"] += rows
                    flow["act_frames"] += ceildiv(rows * IN_ROW, FRAME) + ceildiv(rows * OUT_ROW, FRAME)

                def ship(key, origin):
                    nonlocal run_ships, layer_ships, reships
                    evicted, unused = self.remote.put(key, self.tick)
                    flow["remote_evict"] += evicted
                    flow["unused_evicted"] += unused
                    flow[origin] += 1
                    flow["remote_write"] += 1
                    reships += key in self.shipped
                    self.shipped.add(key)
                    run_ships += 1
                    layer_ships += 1

                for group in groups:
                    pending = []
                    for key, rows in group:
                        flow["demand"] += 1
                        if key in self.base:
                            flow["base_bytes"] += self.base[key]
                            flow["source_partial"] += EXPERT - self.base[key]
                            continue
                        self.tick += 1
                        flow["first_demand"] += key not in self.observed
                        if key in policy.pins:
                            flow["remote_read"] += 1
                            flow["static_hit"] += 1
                            execute_remotely(rows)
                        elif self.local.touch(key, self.tick):
                            flow["local_read"] += 1
                        elif self.remote.touch(key, self.tick):
                            flow["remote_read"] += 1
                            execute_remotely(rows)
                        else:
                            flow["misses"] += 1
                            first = key not in self.observed
                            if not first:
                                flow["source_repeat"] += EXPERT
                            else:
                                flow["source_first"] += EXPERT
                            pending.append((key, rows, first))
                        self.observed.add(key)
                        self.seen[key] += rows
                        self.visits[key] += 1

                    # Complete the exact ordered group before recycling any
                    # entry consumed by that group. Every miss already has its bytes.
                    for key, rows, first in pending:
                        full = len(self.local.entries) >= policy.local_slots
                        local_old = self.local.oldest() if full and can_ship(key) else None
                        local_tick = self.local.entries[local_old][0] if local_old is not None else float("inf")
                        pool = (policy.placement == "pool" and full
                                and (len(self.remote) < policy.remote_slots
                                     or self.remote.victim_tick() < local_tick))
                        stripe = policy.placement == "stripe" and (key + key // EXPERTS) % 2 == 0
                        if (pool or stripe) and can_ship(key):
                            ship(key, "direct")
                            flow["direct_first_source"] += first
                            execute_remotely(rows)
                        elif policy.local_slots and self.seen[key] >= policy.threshold:
                            victim = self.local.put(key, self.tick)
                            flow["local_write"] += 1
                            flow["local_evict"] += victim is not None
                            if victim is not None and policy.placement == "spill" and can_ship(victim):
                                ship(victim, "spill")
                                flow["spill_read"] += 1
                if step:
                    layers.append(source + source_bytes(flow))
            check(flow["demand"] * EXPERT ==
                  source_bytes(flow) - flow["source_rows"] + flow["base_bytes"]
                  + (flow["local_read"] + flow["remote_read"]) * EXPERT,
                  f"{policy.name}: payload imbalance")
            check(flow["remote_write"] == flow["direct"] + flow["spill"]
                  and flow["eval_calls"] == flow["direct"] + flow["remote_read"],
                  f"{policy.name}: network accounting imbalance")
            source += source_bytes(flow)
            steps.append(flow)
        check(not (set(self.local.entries) & (set(self.remote.probation) | set(self.remote.protected))),
              "expert has conflicting owners")
        return Run(steps, layers, self.remote.unused(), len(self.remote), len(self.local.entries),
                   reships, retained)


def source_bytes(row):
    return sum(row[key] for key in ("source_first", "source_repeat", "source_partial", "source_rows"))


def reconcile(trace, run):
    check(trace.layers == run.layers,
          f"{trace.name}: per-layer decode checkpoint counters differ")
    cumulative = Counter()
    for i, (row, out, cache, scratch) in enumerate(zip(run.steps, trace.outputs, trace.cache, trace.scratch)):
        cumulative.update(row)
        expected = {
            "bytes": source_bytes(row),
            "source": source_bytes(cumulative),
            "written": 0,
            "staged_bytes": cumulative["demand"] * EXPERT,
            "local_expert_hit_bytes": cumulative["base_bytes"],
            "hits": cumulative["local_read"],
            "misses": cumulative["misses"],
            "writes": cumulative["local_write"],
            "evictions": cumulative["local_evict"],
            "written_bytes": cumulative["local_write"] * EXPERT,
            "hit_bytes": cumulative["local_read"] * EXPERT,
        }
        logged = out | cache | scratch
        check(all(int(logged[k]) == v for k, v in expected.items()),
              f"{trace.name} at output {i}: {[(k, logged[k], v) for k, v in expected.items() if int(logged[k]) != v]}")
    return cumulative
