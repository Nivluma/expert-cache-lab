#!/usr/bin/env python3
"""Replay the three archived no-bank traces and compare fixed online policies."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from itertools import accumulate
import os
from pathlib import Path
import re
from statistics import median
import sys

from policies import POLICIES

ROOT = Path(os.environ.get("EXPERT_CACHE_LAB_DATA", Path(__file__).resolve().parents[2] / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from exact_windows import windows
from prepare_bank import prepare
from trace_admit import EXPERT, GIB, ROW_BYTES, load, paris_inventory, parse, plan, replay

LAYERS, EXPERTS, TOP = 40, 384, 6
EMBED_BYTES, ENGRAM_BYTES = 10_240, 24 * (256 + 8)
DENSE_ACTIVATION_PER_PASS = LAYERS * 4 * (1280 + 32768 + 8192 + 5120)
DENSE_FRAMES_PER_PASS = LAYERS * 7
DENSE_PEER_SETUP = LAYERS * 2 * (32768 * 1280) * 1025 // 1024
DENSE_RAM_RESIDENT = 3 * GIB - 64
# Three ratio-two compressor blocks. Their 128x512 BF16 wk and both
# normalization vectors are accessed only at odd position indices.
ODD_ONLY_RAM = 3 * (128 * 512 + 128 + 512) * 2
DENSE_HEAD_BYTES = (129280 + 1) * 5120 * 2
# Each ratio-two indexer skips the first position's FP8 query projection
# (including its scales) and BF16 weights projection.
INDEX_SKIP_FIRST_BYTES = 3 * (4096 * 1280 * 1025 // 1024 + 32 * 5120 * 2)
NAMES = ("copy", "code", "prose")
CORE = ("source", "local_expert_hit_bytes", "hits", "misses", "writes", "evictions")
FLOW = (
    "source", "local_expert_hit_bytes", "partial", "compulsory", "hits", "misses",
    "writes", "evictions", "bypasses", "pinned", "peer_requests", "peer_rows",
)
EXPECTED_PROSE = (53, 108_010_817_408)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


@dataclass
class Trace:
    name: str
    raw: bytes
    n: int
    outputs: list
    cache: list
    scratch: list
    config: tuple
    passes: list
    visible: int

    @property
    def digest(self):
        return sha256(self.raw).hexdigest()

    @property
    def start(self):
        return archive_start(self.raw)


def archive_start(raw):
    return datetime.strptime(raw.splitlines()[0].decode(), "%a %b %d %H:%M:%S %Z %Y")


def read_trace(name):
    path = ROOT / "logs" / f"{name}-m6-r1.log"
    n, routes, outputs, cache, scratch, config = parse(path)
    raw = path.read_bytes()
    require(b"peer_experts " not in raw, (name, "expected no bank"))
    passes = plan(n, routes)
    visible = len(outputs) - 1 - int(outputs[-1]["id"] == "1")
    require(visible > 0, (name, "empty visible decode"))
    require(windows(n, routes, visible, 1) == passes[:visible + 1], (name, "width-one plan"))
    expected_prompt = Counter(key for row in routes[:n] for key in row)
    require(passes[0] == [[item] for item in sorted(expected_prompt.items())],
            (name, "official prefill ordering"))
    return Trace(name, raw, n, outputs, cache, scratch, config, passes, visible)


@dataclass
class Install:
    step: int
    tick: int
    first_step: int | None = None
    first_tick: int | None = None


@dataclass
class Simulation:
    counts: list
    installs: list
    peer_first: dict
    decode_layer_sources: list
    peak_stages: dict
    age_sweeps: int
    slots_used: int


def simulate(passes, n, base, scratch, pins=frozenset()):
    require(not pins.intersection(base), "peer and base placement overlap")
    c = Counter()
    counted_cold = set()
    rows, installs, layer_sources = [], [], []
    live_installs = [None] * scratch.slots
    peer_first = {}
    peak_stages = Counter()
    for step, groups in enumerate(passes):
        c['source'] += ROW_BYTES * (1 if step else n)
        for layer, group in enumerate(groups):
            pending = []
            for key, weight in group:
                base_bytes = base.get(key, 0)
                if base_bytes:
                    cold_bytes = EXPERT - base_bytes
                    c['local_expert_hit_bytes'] += base_bytes
                    c['partial'] += cold_bytes
                    c['source'] += cold_bytes
                    continue
                if key in pins:
                    c['pinned'] += EXPERT
                    c['peer_requests'] += 1
                    c['peer_rows'] += weight
                    peer_first.setdefault(key, step)
                    continue
                slot = scratch.touch(key, weight)
                if slot is not None:
                    c['hits'] += 1
                    record = live_installs[slot]
                    if record.first_step is None:
                        record.first_step, record.first_tick = step, scratch.tick
                    continue
                c['misses'] += 1
                c['source'] += EXPERT
                if key not in counted_cold:
                    c['compulsory'] += EXPERT
                    counted_cold.add(key)
                pending.append((key, weight))

            written = 0
            for key, weight in pending:
                placed = scratch.admit(key, weight)
                if placed is None:
                    c['bypasses'] += 1
                    continue
                slot, victim = placed
                c['writes'] += 1
                c['evictions'] += victim is not None
                written += 1
                record = Install(step, scratch.tick)
                live_installs[slot] = record
                installs.append(record)
            peak_stages['writes'] = max(peak_stages['writes'], written)
            peak_stages['full_misses'] = max(peak_stages['full_misses'], len(pending))
            if step:
                # Charge embedding before layer 0 and each Engram row at its layer.
                future_rows = ENGRAM_BYTES * (int(layer < 1) + int(layer < 14))
                layer_sources.append(c['source'] - future_rows)
        previous = rows[-1] if rows else Counter()
        distinct = sum(map(len, groups))
        price = sum(c[key] - previous[key] for key in ('source', 'local_expert_hit_bytes', 'pinned'))
        price += (c['hits'] - previous['hits']) * EXPERT
        require(price == distinct * EXPERT + ROW_BYTES * (1 if step else n), (step, "payload conservation"))
        require(c['misses'] == c['writes'] + c['bypasses'], (step, "miss conservation"))
        require(c['writes'] - c['evictions'] == len(scratch.keys), (step, "residency conservation"))
        rows.append(c.copy())
    return Simulation(rows, installs, peer_first, layer_sources, peak_stages, scratch.age_sweeps, len(scratch.keys))


def audit(trace, inventory):
    n, passes, cfg = trace.n, trace.passes, trace.config
    require(cfg == (456, 2), (trace.name, "archived scratch configuration", cfg))
    reference = replay(passes, n, inventory.payload, *cfg)
    sim = simulate(passes, n, inventory.payload, POLICIES['lru-2'](cfg[0]))
    local_dense_decode = inventory.dense_payload - DENSE_PEER_SETUP - DENSE_RAM_RESIDENT
    always_reused = local_dense_decode + DENSE_RAM_RESIDENT - DENSE_HEAD_BYTES - ODD_ONLY_RAM
    dense_reused = always_reused * (n - 1) - INDEX_SKIP_FIRST_BYTES + ODD_ONLY_RAM * (n // 2 - 1)
    prompt_reused = dense_reused + (n * LAYERS * TOP - len(passes[0])) * EXPERT
    log_text = trace.raw.decode()
    prompt_sum = re.search(r'^prompt_s_including_head=\S+ prompt_experts_loaded=(\d+) reused_bytes=(\d+)$',
                           log_text, re.M)
    require(prompt_sum is not None and tuple(map(int, prompt_sum.groups())) == (len(passes[0]), prompt_reused),
            (trace.name, "prompt totals", prompt_reused))
    prompt_layers = [tuple(map(int, row)) for row in re.findall(
        r'^prompt_layer (\d+) elapsed_io_s=\S+ expert_loads=(\d+) reused_bytes=(\d+)$', log_text, re.M)]
    require(len(prompt_layers) == LAYERS, (trace.name, "prompt layer coverage"))
    unions = Counter(group[0][0][0] for group in passes[0])
    prompt_dense = []
    for (layer, measured_loads, reused), (index, loads) in zip(
        prompt_layers, enumerate(accumulate(unions[i] for i in range(LAYERS))), strict=True
    ):
        require((layer, measured_loads) == (index, loads), (trace.name, "prompt union", layer))
        prompt_dense.append(reused - ((layer + 1) * n * TOP - loads) * EXPERT)

    prior = mem_hits = physical = 0
    for i, (c, ref, output, cache, native) in enumerate(zip(
        sim.counts, reference, trace.outputs, trace.cache, trace.scratch, strict=True
    )):
        require(all(c[k] == ref[k] for k in (*CORE, 'partial', 'compulsory')), (trace.name, i, "reference replay"))
        physical += len(passes[0]) if i == 0 else LAYERS * TOP
        if i:
            mem_hits += DENSE_RAM_RESIDENT - (ODD_ONLY_RAM if (n + i - 1) % 2 == 0 else 0)
        checks = {
            'bytes': c['source'] - prior,
            'cumulative_expert_bytes': physical * EXPERT,
            'source': c['source'],
            'local_expert_hit_bytes': c['local_expert_hit_bytes'],
            'written': 0,
            'staged_bytes': physical * EXPERT,
            'resident': DENSE_RAM_RESIDENT,
            'local_reads': c['local_expert_hit_bytes'] + inventory.dense_payload + i * local_dense_decode,
            'cumulative_ram_hits_bytes': mem_hits,
            'hit_bytes': c['hits'] * EXPERT,
            'written_bytes': c['writes'] * EXPERT,
            **{k: c[k] for k in ('hits', 'misses', 'writes', 'evictions')},
        }
        logged = output | cache | native
        for k, expected in checks.items():
            require(int(logged[k]) == expected, (trace.name, i, k, int(logged[k]), expected))
        prior = c['source']

    layers = [int(x) for x in re.findall(r'^layer \d+ .*?\bbytes=(\d+)$', log_text, re.M)]
    require(layers == sim.decode_layer_sources, (trace.name, "decode layer source counters"))
    full_positions = n + len(trace.outputs) - 1
    dense_peer = [tuple(map(int, row)) for row in re.findall(
        r'^peer activation_bytes=(\d+) matrix_setup_bytes=(\d+) frames_each_direction=(\d+) frame_bytes=(\d+)$',
        log_text, re.M)]
    one_rank = (full_positions * DENSE_ACTIVATION_PER_PASS, DENSE_PEER_SETUP,
                full_positions * DENSE_FRAMES_PER_PASS, 40_960)
    require(dense_peer == [one_rank] * 2, (trace.name, "dense peer totals"))
    decoded = sim.counts[trace.visible]['source'] - sim.counts[0]['source']
    if trace.name == 'prose':
        require((trace.visible, decoded) == EXPECTED_PROSE, (trace.name, "visible checkpoint total"))
    eos = sim.counts[-1]['source'] - sim.counts[trace.visible]['source']
    load_s = float(re.search(r'^load_s=(\S+)', log_text, re.M)[1])
    first_use = min(record.first_step for record in sim.installs if record.first_step is not None)
    first_use_s = load_s + sum(float(o['seconds']) for o in trace.outputs[:first_use + 1])
    print(f"RECONCILED {trace.name} {trace.digest} prompt={n} outputs={len(sim.counts)} "
          f"visible={trace.visible} visible_checkpoint_B={decoded} prefill_checkpoint_B={sim.counts[0]['source']} "
          f"eos_checkpoint_B={eos} output_counter_rows={len(sim.counts)} layer_counter_rows={len(layers)} "
          f"prompt_union_rows={len(prompt_layers)} startup_s={load_s:.5f} prefill_s={float(trace.outputs[0]['seconds']):.5f} "
          f"first_scratch_hit_output={first_use} first_scratch_hit_output_complete_s={first_use_s:.5f}")
    return prompt_dense


def audit_prompt_layers(traces, audited):
    # Earlier independent even-width prompts determine the fixed dense slope.
    # Each added pair follows the same pair of compressor paths; routed reuse
    # was subtracted using each trace's own distinct experts and multiplicities.
    copy, code, prose = traces
    span = code.n - copy.n
    offset = prose.n - copy.n
    require(span > 0 and span % 2 == offset % 2 == 0, "prompt widths lack parity match")
    for layer, (a, b, c) in enumerate(zip(*audited, strict=True)):
        require((c - a) * span == (b - a) * offset, ("prose prompt reuse", layer, a, b, c))
    print(f"RECONCILED prose prompt reuse counters at all {LAYERS} layers using copy/code dense calibration")


def setup_fields(policy, slots, pins):
    files = (slots + 23) // 24
    # Compact proposed C++ layout, not Python memory or allocator overhead.
    # 48 B per slot: SHA-256, last tick, expert ID, alignment. Int16 lookup.
    resident_meta = 48 * slots + 2 * LAYERS * EXPERTS + 8 * files + 64
    resident_meta += slots if policy.startswith('slru') else 0
    resident_meta += {'lru-2': 4, 'aged-lfu': 2, 'frequency-gate': 2}.get(policy, 0) * LAYERS * EXPERTS
    return {
        'local_payload_capacity_B': slots * EXPERT,
        'local_file_limit': files,
        'local_state_layout_B': resident_meta,
        'scratch_setup_payload_B': 0,
        'dense_peer_matrix_setup_B': DENSE_PEER_SETUP,
        'bank_slots': len(pins),
        'bank_setup_checkpoint_B': len(pins) * EXPERT,
        'bank_setup_peer_payload_B': len(pins) * EXPERT,
        'bank_setup_disk_records_B': len(pins) * (EXPERT + 8),
        'bank_reserved_capacity_B': len(pins) * (EXPERT + 8 + 64),
    }


def flow_fields(prefix, phase):
    row = {f"{prefix}_{key}": phase[key] for key in FLOW}
    row[f'{prefix}_scratch_read_B'] = phase['hits'] * EXPERT
    row[f'{prefix}_scratch_write_B'] = phase['writes'] * EXPERT
    row[f'{prefix}_repeat_cold_B'] = phase['misses'] * EXPERT - phase['compulsory']
    return row


def first_use_fields(sim, visible, pins):
    records = [r for r in sim.installs if r.step <= visible]
    credited = [r for r in records if r.first_step is not None and r.first_step <= visible]
    delays = [r.first_step - r.step for r in credited]
    ticks = [r.first_tick - r.tick for r in credited]
    peer_used = [step for step in sim.peer_first.values() if step <= visible]
    return {
        'first_scratch_hit_step': min((r.first_step for r in credited), default=''),
        'prefill_installs_used_by_visible': sum(r.step == 0 for r in credited),
        'visible_horizon_installs_used': len(credited),
        'visible_horizon_installs_unused': len(records) - len(credited),
        'median_first_use_lag_passes': median(delays) if delays else '',
        'median_first_use_lag_scratch_visits': median(ticks) if ticks else '',
        'first_bank_use_step': min(peer_used, default=''),
        'bank_used_by_prefill': sum(step == 0 for step in peer_used),
        'bank_used_by_visible': len(peer_used),
        'bank_unused_by_visible': len(pins) - len(peer_used),
    }


def candidate_rows(traces, base, pins):
    for trace in traces:
        for bank_gib, bank in ((0, frozenset()), (24, pins)):
            for local_gib in (8, 24):
                slots = local_gib * GIB // EXPERT
                for name, make in POLICIES.items():
                    sim = simulate(trace.passes, trace.n, base, make(slots), bank)
                    if name.startswith('lru-'):
                        expected = replay(trace.passes, trace.n, base, slots, int(name[-1]), bank)
                        for step, (c, ref) in enumerate(zip(sim.counts, expected, strict=True)):
                            require(all(c[k] == ref[k] for k in (*CORE, 'compulsory', 'pinned', 'partial')),
                                    (trace.name, bank_gib, local_gib, name, step, "reference replay"))
                    prefill, visible, eos = sim.counts[0], sim.counts[trace.visible], sim.counts[-1]
                    yield {
                        'trace': trace.name,
                        'local_GiB': local_gib,
                        'slots': slots,
                        'bank_GiB': bank_gib,
                        'policy': name,
                        'visible_intervals': trace.visible,
                        'logged_exact_configuration': int(not bank and name == 'lru-2' and (slots, 2) == trace.config),
                        **setup_fields(name, slots, bank),
                        **flow_fields('prefill', prefill),
                        **flow_fields('decode', visible - prefill),
                        **flow_fields('eos', eos - visible),
                        **flow_fields('request', eos),
                        **first_use_fields(sim, trace.visible, bank),
                        'common_dense_activation_prefill_B': trace.n * DENSE_ACTIVATION_PER_PASS,
                        'common_dense_activation_decode_B': trace.visible * DENSE_ACTIVATION_PER_PASS,
                        'common_dense_activation_eos_B': (len(sim.counts) - trace.visible - 1) * DENSE_ACTIVATION_PER_PASS,
                        'scratch_files_created': (sim.slots_used + 23) // 24,
                        'scratch_occupied_B': sim.slots_used * EXPERT,
                        'peak_per_group_full_scratch_misses': sim.peak_stages['full_misses'],
                        'peak_per_group_scratch_write_payload_B': sim.peak_stages['writes'] * EXPERT,
                        'aging_sweeps': sim.age_sweeps,
                    }


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--csv', action='store_true', help='emit candidate CSV after all archive checks')
    options = args.parse_args()
    os.chdir(ROOT)
    require(ROW_BYTES == EMBED_BYTES + 2 * ENGRAM_BYTES, "unexpected checkpoint row geometry")
    inventory = paris_inventory(load(ROOT / 'logs/paris-cache.log'))
    traces = tuple(map(read_trace, NAMES))
    if options.csv:
        # Keep standard output machine readable while exposing the checks on stderr.
        with redirect_stdout(sys.stderr):
            audit_prompt_layers(traces, [audit(trace, inventory) for trace in traces])
    else:
        audit_prompt_layers(traces, [audit(trace, inventory) for trace in traces])
        return
    trained = prepare(str(ROOT / 'logs/frozen-chat.json'), 24)
    bank = frozenset(divmod(int(line), EXPERTS) for line in trained.splitlines())
    for name in ('math', 'json'):
        date = archive_start((ROOT / 'logs' / f'{name}-m6-r1.log').read_bytes())
        require(all(date < trace.start for trace in traces), (name, 'bank training must precede all cases'))
    print(f'BANK slots={len(bank)} sha256={sha256(trained).hexdigest()} training=math,json', file=sys.stderr)
    rows = iter(candidate_rows(traces, inventory.payload, bank))
    head = next(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=tuple(head), lineterminator='\n')
    writer.writeheader()
    writer.writerow(head)
    writer.writerows(rows)


if __name__ == '__main__':
    main()
