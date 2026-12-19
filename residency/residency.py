"""Causal offline residency policies for the native expert tier.

The logged first-touch LRU scratch is replayed until its byte counters match
the archived runs. Other policies are counterfactual on the same routes.
Parameters are chosen on the math, json, code, and copy prompts only.

This is a replay with a conditional service model. It is not a timed run.
"""
from __future__ import annotations
import os

import hashlib
import json
import re
from collections import Counter, defaultdict
from heapq import heappop, heappush
from pathlib import Path

ROOT = Path(os.environ.get("EXPERT_CACHE_LAB_DATA", Path(__file__).resolve().parents[1] / "data"))
OUT = Path(__file__).resolve().parent
EXPERT = 18_800_640
GIB = 1 << 30
LAYERS = 40
TOP = 6
EXPERTS = 384
ROW_BYTES = 10_240 + 2 * 24 * (256 + 8)
SLOTS = (32 << 30) // EXPERT  # Admission::capacity_for(32)

# Device clocks. Checkpoint, scratch and write exposure are read from the
# bank56 extended placement (phase2/logs/group56-seed.log) by calibrate().
# The probe figures are the sensitivity clocks from phase2/grok/physics.py.
PROBE_CHECKPOINT_BPS = 359.115e6
PROBE_SSD_N1_BPS = 3.404e9
PROBE_SSD_N2_BPS = 3.411e9
PROBE_GEMV_BPS = 140.1e9
# Peer bank read on that placement: logical expert bytes / bank_read_s.
# Filled by calibrate(); the prime install rate is a different workload.
TRAIN_NAMES = ("math", "json", "code", "copy")
# Declared before looking at held-out deltas.
ACTION_FRACTION = 0.05


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Scratch:
    """Slot-index LRU used by Admission::store. Same heap tie-break as the logs."""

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

    def oldest_tick(self):
        if any(key is None for key in self.keys):
            return 0
        return min(self.last)


class Pool:
    """Frequency / recency / layer residents. Eviction key is supplied by the policy."""

    def __init__(self, clock=None):
        self.clock = clock if clock is not None else [0]
        self.seen = Counter()
        self.freq = Counter()
        self.resident = {}
        self.last_token = {}

    @property
    def tick(self):
        return self.clock[0]

    def touch(self, key, multiplicity, token, decode):
        self.seen[key] += multiplicity
        self.clock[0] += 1
        if decode:
            self.freq[key] += 1
        hit = key in self.resident
        if hit:
            self.resident[key] = self.clock[0]
        return hit

    def store(self, key):
        if key in self.resident:
            return None
        self.resident[key] = self.clock[0]
        return None

    def evict(self, victim):
        del self.resident[victim]


def load_routes(path):
    seq = []
    for line in Path(path).read_text().splitlines():
        if not line.startswith("route "):
            continue
        _, pos, layer, *pairs = line.split()
        pos, layer = int(pos), int(layer)
        if pos == len(seq):
            seq.append([])
        require((pos, layer) == (len(seq) - 1, len(seq[-1])), f"nonsequential {path}")
        ids = [int(pair.split("@")[0]) for pair in pairs]
        weights = [float(pair.split("@")[1]) for pair in pairs]
        require(len(ids) == TOP and len(set(ids)) == TOP, line)
        require(all(0 <= i < EXPERTS for i in ids), line)
        require(abs(sum(weights) - 1.5) < 2e-5, line)
        seq[-1].append([(layer, i) for i in ids])
    require(seq and all(len(row) == LAYERS for row in seq), f"incomplete {path}")
    return [[pair for layer in row for pair in layer] for row in seq]


def parse_log(path):
    raw = Path(path).read_text()
    prompt = re.search(r"prompt=([0-9,]+) greedy n=(\d+)", raw)
    require(raw.count("guard exit=0") == 2 and "failed:" not in raw and prompt, f"incomplete {path}")
    require("prefill_mode=official" in raw, f"not official prefill {path}")

    def rows(tag):
        return [dict(re.findall(r"(\w+)=([^ ]+)", line)) for line in raw.splitlines() if line.startswith(tag + " ")]

    outs, cache, scratch = rows("output"), rows("cache"), rows("scratch")
    mode = re.search(r"^scratch_slots=(\d+) threshold=(\d+)", raw, re.M)
    require(mode and len(outs) == len(cache) == len(scratch), f"bad counters {path}")
    n = prompt[1].count(",")
    seq = load_routes(path)
    require(len(seq) == n + len(outs) - 1, f"route length {path}")
    profiles = re.findall(r"^expert_profile=([a-f0-9]{64}) slots=(\d+)$", raw, re.M)
    digest = None
    if profiles:
        require(len(profiles) == 2 and profiles[0] == profiles[1], f"profile mismatch {path}")
        digest, slots = profiles[0]
        require(int(slots) > 0, "empty profile")
    return {
        "path": str(path),
        "n": n,
        "seq": seq,
        "outs": outs,
        "cache": cache,
        "scratch": scratch,
        "slots": int(mode[1]),
        "threshold": int(mode[2]),
        "profile": digest,
        "visible": len(outs) - 1 - int(outs[-1]["id"] == "1"),
    }


def plan(n, seq):
    """Layer-major prefill, then one six-expert group per decode layer."""
    prompt = Counter(key for row in seq[:n] for key in row)
    passes = [[[(key, count)] for key, count in sorted(prompt.items())]]
    for row in seq[n:]:
        passes.append([[(key, 1) for key in row[i:i + TOP]] for i in range(0, LAYERS * TOP, TOP)])
    return passes


def load_id_file(path):
    pins = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            key = int(line)
            pins.append((key // EXPERTS, key % EXPERTS))
    return pins


def profile_index():
    files = [ROOT / "logs" / "profile-v4.txt", ROOT / "phase2" / "offline" / "bank56.txt"]
    return {hashlib.sha256(path.read_bytes()).hexdigest(): path for path in files}


def pins_for(digest):
    if digest is None:
        return frozenset()
    path = profile_index()[digest]
    return frozenset(load_id_file(path))


def replay(passes, n, inventory, slots, threshold, pins=frozenset(), defer=False):
    """Byte replay of the logged scratch. Pins and partials never enter it."""
    live = Scratch(slots, threshold)
    counters = Counter()
    out = []
    decoding = False
    for step, groups in enumerate(passes):
        if step and not decoding:
            decoding = True
        counters["source"] += ROW_BYTES * (n if step == 0 else 1)
        for group in groups:
            admit = []
            for key, weight in group:
                base = inventory.get(key, 0)
                counters["local_expert_hit_bytes"] += base
                if base:
                    counters["source"] += EXPERT - base
                    continue
                if key in pins:
                    counters["pinned"] += EXPERT
                    continue
                hit, eligible = live.touch(key, weight)
                if hit:
                    counters["hits"] += 1
                    continue
                counters["misses"] += 1
                counters["source"] += EXPERT
                if eligible and not (defer and not decoding):
                    admit.append(key)
            for key in admit:
                if live.store(key) is not None:
                    counters["evictions"] += 1
                counters["writes"] += 1
        out.append(counters.copy())
    return out


def check_log(record, inventory):
    pins = pins_for(record["profile"])
    actual = replay(plan(record["n"], record["seq"]), record["n"], inventory, record["slots"], record["threshold"], pins)
    fields = ("misses", "hits", "writes", "evictions", "local_expert_hit_bytes", "source")
    for index, counters in enumerate(actual):
        for field in fields:
            row = record["cache"][index] if field in record["cache"][index] else record["scratch"][index]
            require(int(row[field]) == counters[field], (record["path"], index, field, counters[field], row[field]))
        require(int(record["scratch"][index]["hit_bytes"]) == counters["hits"] * EXPERT, "hit bytes")
        require(int(record["scratch"][index]["written_bytes"]) == counters["writes"] * EXPERT, "write bytes")
        if pins:
            peer = int(re.search(r"bytes=(\d+)", _peer_line(record, index)).group(1)) if False else None
    if pins:
        peers = [
            int(dict(re.findall(r"(\w+)=([^ ]+)", line))["bytes"])
            for line in Path(record["path"]).read_text().splitlines()
            if line.startswith("peer_experts ")
        ]
        require(len(peers) == len(actual), "peer rows")
        for index, counters in enumerate(actual):
            require(peers[index] == counters["pinned"], (record["path"], index, "pinned", counters["pinned"], peers[index]))
    return {"file": record["path"], "snapshots": len(actual), "slots": record["slots"], "threshold": record["threshold"], "pins": len(pins)}


def _peer_line(record, index):
    return ""


class Transitions:
    """P(expert at a later layer | expert at an earlier layer), frozen on train routes."""

    def __init__(self):
        self.follow = defaultdict(Counter)
        self.src = Counter()

    def observe(self, layers):
        for left in range(LAYERS):
            for right in range(left + 1, LAYERS):
                for expert in layers[left]:
                    self.src[(left, expert, right)] += 1
                    for nxt in layers[right]:
                        self.follow[(left, expert, right)][nxt] += 1

    def rank(self, observed, target, limit):
        best = {}
        for layer, experts in observed:
            for expert in experts:
                total = self.src[(layer, expert, target)]
                if not total:
                    continue
                for nxt, count in self.follow[(layer, expert, target)].items():
                    conf = count / total
                    if conf > best.get(nxt, 0):
                        best[nxt] = conf
        ordered = sorted(best, key=lambda expert: (-best[expert], expert))
        return [(expert, best[expert]) for expert in ordered[:limit]]


class Persistence:
    """Repeat rate of the previous token's layer, updated only after the layer is seen."""

    def __init__(self, min_obs):
        self.min_obs = min_obs
        self.prev = None
        self.tried = 0
        self.correct = 0

    def confidence(self):
        if self.tried < self.min_obs:
            return 0.0
        return self.correct / self.tried

    def observe(self, layer, experts):
        if self.prev is not None:
            predicted = self.prev[layer]
            self.tried += len(predicted)
            self.correct += len(predicted & set(experts))

    def finish(self, layers):
        self.prev = [set(group) for group in layers]


def layer_quotas(mode, train_passes, inventory, pins):
    if mode == "equal":
        base, extra = divmod(SLOTS, LAYERS)
        return [base + (layer < extra) for layer in range(LAYERS)]
    counts = [0] * LAYERS
    seen = set()
    for passes in train_passes:
        for groups in passes:
            for group in groups:
                for key, _weight in group:
                    if key in seen or inventory.get(key, 0) or key in pins:
                        continue
                    seen.add(key)
                    counts[key[0]] += 1
    total = sum(counts)
    if not total:
        return layer_quotas("equal", [], inventory, pins)
    raw = [SLOTS * count / total for count in counts]
    quotas = [int(value) for value in raw]
    remainder = SLOTS - sum(quotas)
    order = sorted(range(LAYERS), key=lambda layer: (-(raw[layer] - quotas[layer]), layer))
    for layer in order[:remainder]:
        quotas[layer] += 1
    return quotas


def _families(seq, n):
    """Split each pass into layer batches: (token, layer, groups). token -1 is prefill."""
    batches = []
    prompt = []
    layer = None
    for group in seq and plan(n, seq)[0]:
        key = group[0][0][0]
        if layer is None:
            layer = key
        if key != layer:
            batches.append((-1, layer, prompt))
            prompt = []
            layer = key
        prompt.append(group)
    if prompt:
        batches.append((-1, layer, prompt))
    for token, groups in enumerate(plan(n, seq)[1:]):
        for layer, group in enumerate(groups):
            batches.append((token, layer, [group]))
    return batches


def variant_seconds(stats, rates):
    return (
        stats["source"] / rates["checkpoint"]
        + stats["scratch_bytes"] / rates["scratch_wall"]
        + stats["writes"] * EXPERT * rates["write_exposed"] / rates["write"]
    )


def simulate(passes, n, inventory, pins, spec, rates, transitions=None, quotas=None):
    """One trace. Demand is served before any prefetch byte moves.

    Prefetch bytes are taken only from USB time that this layer's checkpoint
    demand left idle. A prefetch that is not resident when its layer arrives
    reduces that demand by the bytes already moved and does not count as a hit.
    """
    kind = spec["kind"]
    prefetch = spec.get("prefetch")
    scratch = Scratch(SLOTS, spec.get("threshold", 1)) if kind == "lru" else None
    pool = Pool() if kind != "lru" else None
    layer_clock = [0]
    layers = [Pool(layer_clock) for _ in range(LAYERS)] if kind == "layer" else None
    persistence = Persistence(prefetch["min_obs"]) if prefetch and prefetch["mode"] in ("persistence", "both") else None
    issued = []
    inflight = {}
    ready_credit = {}
    stats = Counter()
    token_layers = []
    current_token = None
    layer_buffer = []

    def resident(key):
        if scratch is not None:
            return key in scratch.locations
        if layers is not None:
            return key in layers[key[0]].resident
        return key in pool.resident

    def note(key, multiplicity, token, decode):
        if scratch is not None:
            return scratch.touch(key, multiplicity)
        return pool.touch(key, multiplicity, token, decode) if layers is None else layers[key[0]].touch(key, multiplicity, token, decode), False

    def oldest(layer_tick):
        if scratch is not None:
            return scratch.oldest_tick() < layer_tick or any(key is None for key in scratch.keys)
        if layers is not None:
            return True
        if len(pool.resident) < SLOTS:
            return True
        return min(pool.resident.values()) < layer_tick

    def protect_ok(layer_tick):
        if scratch is not None:
            if any(key is None for key in scratch.keys):
                return True
            return scratch.oldest_tick() < layer_tick
        if layers is not None:
            return True
        if len(pool.resident) < SLOTS:
            return True
        return min(pool.resident.values()) < layer_tick

    def remember(key):
        if scratch is not None:
            if scratch.store(key) is not None:
                stats["evictions"] += 1
            stats["writes"] += 1
            return
        if layers is not None:
            _layer_store(key)
            return
        if key in pool.resident:
            return
        victim = _pool_victim(key)
        if victim is not None:
            pool.evict(victim)
            stats["evictions"] += 1
        elif len(pool.resident) >= SLOTS:
            return
        pool.store(key)
        stats["writes"] += 1

    def _pool_victim(key):
        if len(pool.resident) < SLOTS:
            return None
        if kind == "freq":
            return min(pool.resident, key=lambda item: (pool.freq[item], pool.resident[item], item))
        if kind == "hybrid":
            weak = [item for item in pool.resident if pool.freq[item] < spec["protect"]]
            choice = weak or list(pool.resident)
            return min(choice, key=lambda item: (pool.resident[item], item))
        if kind == "cost":
            return min(pool.resident, key=lambda item: (pool.freq[item], pool.resident[item], item))
        return min(pool.resident, key=lambda item: (pool.resident[item], item))

    def _layer_store(key):
        layer = key[0]
        own = layers[layer]
        if key in own.resident:
            return
        if len(own.resident) < quotas[layer]:
            own.store(key)
            stats["writes"] += 1
            return
        if spec.get("steal"):
            occupied = [index for index in range(LAYERS) if layers[index].resident]
            if not occupied:
                return
            victim_layer = min(occupied, key=lambda index: (min(layers[index].resident.values()), index))
            victim_pool = layers[victim_layer]
            victim = min(victim_pool.resident, key=lambda item: (victim_pool.resident[item], item))
        else:
            if not own.resident:
                return
            victim_pool = own
            victim = min(own.resident, key=lambda item: (own.resident[item], item))
        victim_pool.evict(victim)
        stats["evictions"] += 1
        own.store(key)
        stats["writes"] += 1

    def eligible(key, token, hit):
        if hit:
            return False
        if kind == "lru":
            if spec.get("defer") and token < 0:
                return False
            return scratch.seen[key] >= scratch.threshold
        if kind == "freq":
            return pool.seen[key] >= spec["admit"]
        if kind == "hybrid":
            previous = pool.last_token.get(key)
            return previous is not None and token >= 0 and 0 < token - previous <= spec["window"]
        if kind == "cost":
            # The current sighting is not evidence of another one.
            if token < 0 or pool.freq[key] < 2:
                return False
            future = (pool.freq[key] - 1) / max(1, token) * spec["horizon"]
            save = EXPERT / rates["checkpoint"] - EXPERT / rates["scratch_wall"]
            write = EXPERT * rates["write_exposed"] / rates["write"]
            return future * save > write
        if kind == "layer":
            return True
        raise ValueError(kind)

    def demand_layer(token, layer, groups, layer_tick):
        admit = []
        usb = 0
        scratch_b = 0
        paris_b = 0
        peer_b = 0
        experts = []
        for group in groups:
            for key, weight in group:
                experts.append(key)
                base = inventory.get(key, 0)
                stats["local_expert_hit_bytes"] += base
                paris_b += base
                if base and base < EXPERT:
                    stats["source"] += EXPERT - base
                    usb += EXPERT - base
                    continue
                if base == EXPERT:
                    continue
                if key in pins:
                    stats["pinned"] += EXPERT
                    peer_b += EXPERT
                    continue
                credit = ready_credit.pop(key, 0)
                hit = resident(key)
                if scratch is not None or pool is not None or layers is not None:
                    if scratch is not None:
                        hit, _eligible = scratch.touch(key, weight)
                    elif layers is not None:
                        hit = layers[key[0]].touch(key, weight, token, token >= 0)
                    else:
                        hit = pool.touch(key, weight, token, token >= 0)
                if hit:
                    stats["hits"] += 1
                    stats["scratch_bytes"] += EXPERT
                    scratch_b += EXPERT
                    continue
                remain = EXPERT - credit
                stats["misses"] += 1
                stats["source"] += remain
                usb += remain
                if credit:
                    stats["prefetch_credit"] += credit
                if eligible(key, token, False):
                    admit.append(key)
            for key in admit:
                if not resident(key) and (scratch is None or key not in scratch.locations):
                    if kind == "lru":
                        if scratch.store(key) is not None:
                            stats["evictions"] += 1
                        stats["writes"] += 1
                    elif kind == "layer":
                        _layer_store(key)
                    else:
                        victim = _pool_victim(key)
                        if victim is not None:
                            pool.evict(victim)
                            stats["evictions"] += 1
                        if len(pool.resident) < SLOTS or victim is not None:
                            if key not in pool.resident:
                                pool.store(key)
                                stats["writes"] += 1
                admit = []
            if pool is not None:
                for key, _weight in group:
                    pool.last_token[key] = token
        return experts, usb, scratch_b, paris_b, peer_b

    def apply_idle(idle_bytes, layer_tick):
        if idle_bytes <= 0 or not inflight:
            return
        budget = idle_bytes
        done = []
        for key in list(inflight):
            meta = inflight[key]
            take = min(EXPERT - meta["bytes"], budget)
            meta["bytes"] += take
            budget -= take
            if meta["bytes"] >= EXPERT:
                done.append(key)
            if budget <= 0:
                break
        for key in done:
            meta = inflight.pop(key)
            if resident(key):
                stats["prefetch_waste"] += EXPERT
                continue
            if not protect_ok(layer_tick):
                stats["prefetch_waste"] += EXPERT
                continue
            remember(key)
            stats["prefetch_stored"] += 1

    def consider(token, layer, observed, layer_tick):
        if not prefetch:
            return
        mode = prefetch["mode"]
        gate = prefetch["confidence"]
        room = prefetch["max_inflight"] - len(inflight)
        if room <= 0:
            return
        proposals = []
        if mode in ("persistence", "both") and persistence and persistence.confidence() >= gate and token >= 0:
            for expert in observed[-1][1]:
                proposals.append((persistence.confidence(), token + 1, layer, expert))
        if mode in ("transition", "both") and transitions is not None:
            observed_ids = [(seen_layer, [key[1] for key in keys]) for seen_layer, keys in observed]
            for ahead in range(1, min(4, LAYERS - layer)):
                for expert, conf in transitions.rank(observed_ids, layer + ahead, room):
                    if conf >= gate:
                        proposals.append((conf, token, layer + ahead, expert))
        proposals.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
        started = 0
        for _conf, target_token, target_layer, expert in proposals:
            if started >= room:
                break
            key = (target_layer, expert) if not isinstance(expert, tuple) else expert
            if isinstance(expert, tuple):
                key = expert
            if key in pins or inventory.get(key, 0) == EXPERT or resident(key) or key in inflight:
                continue
            if not protect_ok(layer_tick):
                continue
            inflight[key] = {"bytes": 0, "token": target_token, "layer": target_layer}
            issued.append((token, layer, target_token, target_layer, key))
            started += 1

    def settle_due(token, layer):
        for key, meta in list(inflight.items()):
            if meta["token"] == token and meta["layer"] == layer:
                ready_credit[key] = meta["bytes"]
                if meta["bytes"] < EXPERT:
                    stats["prefetch_late"] += EXPERT - meta["bytes"]
                del inflight[key]

    # Walk layer by layer. plan() grouping is preserved inside demand_layer.
    grouped = []
    prefill_layer = None
    bucket = []
    for group in passes[0]:
        layer = group[0][0][0]
        if prefill_layer is None:
            prefill_layer = layer
        if layer != prefill_layer:
            grouped.append((-1, prefill_layer, bucket))
            bucket = []
            prefill_layer = layer
        bucket.append(group)
    if bucket:
        grouped.append((-1, prefill_layer, bucket))
    for token, groups in enumerate(passes[1:]):
        for layer, group in enumerate(groups):
            grouped.append((token, layer, [group]))

    observed = []
    stats["source"] += ROW_BYTES * n
    first_usb = ROW_BYTES * n
    for token, layer, groups in grouped:
        if token != current_token:
            if current_token is not None and current_token >= 0 and persistence:
                persistence.finish(token_layers)
            current_token = token
            observed = []
            token_layers = [[] for _ in range(LAYERS)]
            if token >= 0 and kind == "freq" and spec.get("half"):
                factor = 0.5 ** (1 / spec["half"])
                for key in list(pool.freq):
                    pool.freq[key] *= factor
            if token >= 0:
                stats["source"] += ROW_BYTES
        settle_due(token, layer)
        layer_tick = scratch.tick if scratch is not None else (pool.tick if pool is not None else 0)
        experts, usb, scratch_b, paris_b, peer_b = demand_layer(token, layer, groups, layer_tick)
        if persistence and token >= 0:
            persistence.observe(layer, experts)
        token_layers[layer] = experts
        observed.append((layer, experts))
        dense = rates["dense_bytes"] / LAYERS
        if token < 0:
            dense *= max(n, 1)
        internal = scratch_b / rates["scratch_wall"] + (paris_b + dense) / rates["paris"]
        peer_s = peer_b / rates["peer"]
        gemv = rates["gemv_layer"] * (max(n, 1) if token < 0 else 1)
        idle_s = max(0.0, max(internal, peer_s) - usb / rates["checkpoint"]) + gemv
        consider(token, layer, observed, layer_tick)
        apply_idle(idle_s * rates["checkpoint"], layer_tick)
        if token < 0:
            stats["prefill_source"] = stats["source"]
    if persistence and current_token is not None and current_token >= 0:
        persistence.finish(token_layers)
    stats["prefetch_waste"] += sum(meta["bytes"] for meta in inflight.values())
    stats["issued"] = issued
    stats["idle_seed"] = first_usb
    return stats


def oracle_hidden_bytes(passes, n, inventory, pins, rates):
    """Upper bound: assign this trace's idle USB to its own later misses.

    Uses future miss locations. Not a policy and not used to choose one.
    """
    base = dict(kind="lru", threshold=1, defer=False)
    # Reconstruct per-layer miss keys and idle with the logged policy, looking ahead.
    live = Scratch(SLOTS, 1)
    events = []
    grouped = []
    prefill_layer = None
    bucket = []
    for group in passes[0]:
        layer = group[0][0][0]
        if prefill_layer is None:
            prefill_layer = layer
        if layer != prefill_layer:
            grouped.append((-1, prefill_layer, bucket))
            bucket = []
            prefill_layer = layer
        bucket.append(group)
    if bucket:
        grouped.append((-1, prefill_layer, bucket))
    for token, groups in enumerate(passes[1:]):
        for layer, group in enumerate(groups):
            grouped.append((token, layer, [group]))
    for token, layer, groups in grouped:
        misses = []
        usb = paris_b = scratch_b = peer_b = 0
        for group in groups:
            admit = []
            for key, weight in group:
                base_b = inventory.get(key, 0)
                paris_b += base_b
                if base_b and base_b < EXPERT:
                    usb += EXPERT - base_b
                    continue
                if base_b == EXPERT:
                    continue
                if key in pins:
                    peer_b += EXPERT
                    continue
                hit, eligible = live.touch(key, weight)
                if hit:
                    scratch_b += EXPERT
                    continue
                usb += EXPERT
                misses.append(key)
                if eligible:
                    admit.append(key)
            for key in admit:
                live.store(key)
        dense = rates["dense_bytes"] / LAYERS * (max(n, 1) if token < 0 else 1)
        internal = scratch_b / rates["scratch_wall"] + (paris_b + dense) / rates["paris"]
        idle_s = max(0.0, max(internal, peer_b / rates["peer"]) - usb / rates["checkpoint"]) + rates["gemv_layer"] * (max(n, 1) if token < 0 else 1)
        events.append({"token": token, "layer": layer, "idle": idle_s * rates["checkpoint"], "misses": misses})
    # Greedy: earliest idle covers the soonest still-uncovered later miss.
    pending = []
    for index, event in enumerate(events):
        for key in event["misses"]:
            pending.append([index, key, EXPERT, event["token"] >= 0])
    covered = decode_covered = 0
    for index, event in enumerate(events):
        budget = event["idle"]
        for item in pending:
            if item[0] <= index or item[2] <= 0 or budget <= 0:
                continue
            take = min(item[2], budget)
            item[2] -= take
            budget -= take
            covered += take
            if item[3]:
                decode_covered += take
    return {"all": covered, "decode": decode_covered}


def family_passes(name):
    record = parse_log(ROOT / "logs" / f"{name}-m6-r1.log")
    return record


def calibrate():
    record = parse_log(ROOT / "phase2" / "logs" / "group56-seed.log")
    last = record["visible"]
    cache, scratch = record["cache"], record["scratch"]

    def delta(rows, key):
        return float(rows[last][key]) - float(rows[0][key])

    source = delta(cache, "source")
    cold = delta(cache, "cold_wait_s")
    hits = delta(scratch, "hit_bytes")
    read_s = delta(scratch, "read_s")
    written = delta(scratch, "written_bytes")
    write_s = delta(scratch, "write_s")
    write_wait = delta(scratch, "write_wait_s")
    gemv = delta(cache, "gemv_s")
    dense = delta(cache, "local_reads") - delta(cache, "local_expert_hit_bytes")
    text = Path(record["path"]).read_text()
    bank_read = float(re.search(r"bank_read_s=([0-9.]+)", text.split("=== node 2 ===")[1]).group(1))
    logical = float(re.search(r"logical_bytes=(\d+)", text.split("=== node 2 ===")[1]).group(1))
    gap_s = sum(float(row["seconds"]) for row in record["outs"][1:last + 1]) if False else None
    times = [float(row["seconds"]) for row in record["outs"]]
    # Visible gaps are the intervals after the first token and before EOS.
    gap = sum(times[1:last + 1])
    rates = {
        "checkpoint": source / cold,
        "scratch_wall": hits / (read_s / 2),
        "scratch_lane": hits / read_s,
        "write": written / write_s,
        "write_exposed": write_wait / write_s,
        "peer": logical / bank_read,
        "paris": PROBE_SSD_N1_BPS,
        "gemv_layer": (gemv / last) / LAYERS,
        "dense_bytes": dense / last,
        "measured_gap_s": gap / last,
        "source_bytes": source / last,
        "scratch_bytes": hits / last,
        "write_bytes": written / last,
        "cold_wait_s": cold / last,
        "gemv_s": gemv / last,
    }
    require(rates["checkpoint"] > 0 and rates["scratch_wall"] > rates["scratch_lane"], rates)
    return rates


def train_records():
    expected = json.loads((ROOT / "phase2" / "offline" / "bank56.json").read_text())["training"]
    records = []
    for name in TRAIN_NAMES:
        path = ROOT / "logs" / f"{name}-m6-r1.log"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        require(digest == expected[name][1], f"training file drifted: {name}")
        records.append(parse_log(path))
    return records


def nonprefetch_grid():
    specs = []
    for threshold in (1, 2, 3):
        specs.append({"name": f"lru_t{threshold}", "kind": "lru", "threshold": threshold, "defer": False})
    for threshold in (1, 2):
        specs.append({"name": f"defer_lru_t{threshold}", "kind": "lru", "threshold": threshold, "defer": True})
    for admit in (2, 3):
        for half in (0, 8, 32):
            specs.append({"name": f"freq_a{admit}_h{half}", "kind": "freq", "admit": admit, "half": half})
    for window in (1, 4, 16):
        for protect in (2, 3):
            specs.append({"name": f"hybrid_w{window}_p{protect}", "kind": "hybrid", "window": window, "protect": protect})
    for mode in ("equal", "weighted"):
        for steal in (False, True):
            specs.append({"name": f"layer_{mode}_{'steal' if steal else 'strict'}", "kind": "layer", "mode": mode, "steal": steal, "threshold": 1})
    for horizon in (4, 16, 64):
        specs.append({"name": f"cost_h{horizon}", "kind": "cost", "horizon": horizon})
    return specs


def prefetch_options():
    options = []
    for mode in ("persistence", "transition", "both"):
        for confidence in (0.5, 0.75):
            for limit in (1, 2):
                options.append({"mode": mode, "confidence": confidence, "min_obs": 2, "max_inflight": limit})
    return options


def score_trace(record, inventory, pins, spec, rates, transitions, quotas):
    passes = plan(record["n"], record["seq"])
    stats = simulate(passes, record["n"], inventory, pins, spec, rates, transitions, quotas)
    gaps = record["visible"]
    decode_source = stats["source"] - stats["prefill_source"]
    # simulate() accumulates the whole trace. Visible gaps exclude prefill and,
    # when the log ends on EOS, the last route is still inside `passes`. The
    # logged visible window is passes[1:visible+1]. Recompute on that slice
    # when the record came from a log so EOS handling matches the counters.
    if gaps and len(passes) != gaps + 1:
        # Drop the EOS-producing pass if the log has one more route than gaps.
        keep = passes[: gaps + 1]
        stats = simulate(keep, record["n"], inventory, pins, spec, rates, transitions, quotas)
        decode_source = stats["source"] - stats["prefill_source"]
    seconds = variant_seconds(stats, rates) - variant_seconds(
        {"source": stats["prefill_source"], "scratch_bytes": 0, "writes": 0}, rates
    )
    # Prefill writes and prefill scratch hits are inside `stats` and are not
    # separated above. Decode-only variant time is recomputed by a second
    # simulate that starts from the post-prefill cache. See score_decode().
    return stats, seconds, decode_source


def decode_window(record):
    """Prefill plus the logged visible decode steps.

    A one-token trace has no interval after the first token. Its only decode
    route is the following EOS step, and that step is the training observation.
    """
    passes = plan(record["n"], record["seq"])
    gaps = record["visible"]
    if gaps <= 0:
        require(len(passes) >= 2, record["path"])
        gaps = 1
    return passes[: gaps + 1], gaps


def score_decode(record, inventory, pins, spec, rates, transitions, quotas):
    """Fit and test on the visible decode window only, after prefill has filled the cache."""
    window, gaps = decode_window(record)
    # Run prefill and decode together so admission during prefill affects decode,
    # then subtract a prefill-only run. Both runs see only this trace's past.
    full = simulate(window, record["n"], inventory, pins, spec, rates, transitions, quotas)
    pre = simulate(window[:1], record["n"], inventory, pins, spec, rates, transitions, quotas)
    decode = Counter()
    for key in ("source", "scratch_bytes", "writes", "hits", "misses", "evictions", "pinned", "prefetch_credit", "prefetch_waste", "prefetch_stored", "local_expert_hit_bytes"):
        decode[key] = full[key] - pre[key]
    decode["issued"] = [item for item in full["issued"] if item[0] >= 0]
    return {
        "variant_s": variant_seconds(decode, rates),
        "per_gap_s": variant_seconds(decode, rates) / gaps,
        "source_B": decode["source"] / gaps,
        "scratch_B": decode["scratch_bytes"] / gaps,
        "writes": decode["writes"] / gaps,
        "hits": decode["hits"] / gaps,
        "misses": decode["misses"] / gaps,
        "evictions": decode["evictions"] / gaps,
        "prefetch_credit_B": decode["prefetch_credit"] / gaps,
        "prefetch_waste_B": decode["prefetch_waste"] / gaps,
        "prefetch_stored": decode["prefetch_stored"] / gaps,
        "gaps": gaps,
        "issued": decode["issued"],
    }


def build_transitions(records):
    model = Transitions()
    for record in records:
        seq, n = record["seq"], record["n"]
        for row in seq:
            layers = [[] for _ in range(LAYERS)]
            for layer in range(LAYERS):
                layers[layer] = [key[1] for key in row[layer * TOP:(layer + 1) * TOP]]
            model.observe(layers)
    return model


def macro(rows):
    return sum(row["per_gap_s"] for row in rows) / len(rows)


def _score_train(records, inventory, pins, spec, rates, models, quota_sets):
    """Each training trace is scored with models fit on the other three only."""
    rows = []
    for index, record in enumerate(records):
        spec_quotas = None
        if spec["kind"] == "layer":
            spec_quotas = quota_sets[index][spec["mode"]]
        rows.append(score_decode(record, inventory, pins, spec, rates, models[index], spec_quotas))
    return rows


def select(records, inventory, pins, rates):
    # Leave-one-family-out. A transition counted on the trace being scored
    # would see that trace's own later layers.
    models = []
    quota_sets = []
    for index in range(len(records)):
        others = [record for other, record in enumerate(records) if other != index]
        models.append(build_transitions(others))
        quota_sets.append({
            "equal": layer_quotas("equal", [], inventory, pins),
            "weighted": layer_quotas("weighted", [plan(r["n"], r["seq"]) for r in others], inventory, pins),
        })
    held_out_model = build_transitions(records)
    ranked = []
    for spec in nonprefetch_grid():
        spec = dict(spec)
        rows = _score_train(records, inventory, pins, spec, rates, models, quota_sets)
        ranked.append({"name": spec["name"], "spec": spec, "train_s": macro(rows), "rows": _public(rows, records)})
        print(f"train {spec['name']} {ranked[-1]['train_s']:.4f}", flush=True)
    ranked.sort(key=lambda item: (item["train_s"], item["name"]))
    bases = [ranked[0]["spec"], next(item["spec"] for item in ranked if item["name"] == "lru_t1")]
    seen = set()
    for base in bases:
        key = json.dumps(base, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        for option in prefetch_options():
            spec = dict(base)
            spec["prefetch"] = option
            spec["name"] = f"{base['name']}+{option['mode']}_c{option['confidence']}_n{option['max_inflight']}"
            rows = _score_train(records, inventory, pins, spec, rates, models, quota_sets)
            ranked.append({"name": spec["name"], "spec": spec, "train_s": macro(rows), "rows": _public(rows, records)})
            print(f"train {spec['name']} {ranked[-1]['train_s']:.4f}", flush=True)
    ranked.sort(key=lambda item: (item["train_s"], len(item["name"]), item["name"]))
    full_quotas = {
        "equal": layer_quotas("equal", [], inventory, pins),
        "weighted": layer_quotas("weighted", [plan(r["n"], r["seq"]) for r in records], inventory, pins),
    }
    return ranked, held_out_model, full_quotas


def _public(rows, records):
    out = []
    for record, row in zip(records, rows):
        item = dict(row)
        item.pop("issued", None)
        item["family"] = Path(record["path"]).name.split("-m6")[0].split("/")[-1]
        # family name is the training split label, not a model feature
        out.append(item)
    return out


def evaluate(record, inventory, pins, spec, rates, transitions, quotas):
    row = score_decode(record, inventory, pins, spec, rates, transitions, quotas.get(spec.get("mode")) if spec.get("kind") == "layer" else quotas.get(spec.get("mode")))
    row.pop("issued", None)
    row["file"] = str(record["path"])
    return row


def anchor(row, rates, baseline_variant):
    """Shift the conditional model so the logged policy matches the measured gap."""
    delta = row["variant_s"] / row["gaps"] - baseline_variant
    return rates["measured_gap_s"] + delta
