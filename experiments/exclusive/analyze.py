"""Trace reconciliation, storage traffic and bandwidth sensitivity."""
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import chain
import math
import re

from expert_cache import (
    BANK_SLOTS, BULK, EXPERT, EXPERTS, FRAME, GB, GIB, IN_ROW, LAYERS, OUT_ROW,
    ROOT, SLOTS, Policy, Replay, ceildiv, check, fields, frozen_inventory, frozen_rank,
    read_trace, reconcile, source_bytes,
)

HOLDOUTS = {
    "Prose": "prose-v4.log",
    "Copy": "copy-v4-kv.log",
    "Code": "code-m6-r1.log",
}
TRAINING = {"math": "math-m6-r1.log", "json": "json-m6-r1.log"}
LOGS = ROOT / "logs"


@dataclass(frozen=True)
class Rates:
    source: float
    read1: float
    write1: float
    read2: float
    write2: float
    bulk: float
    activations: float
    frame_s: float
    control_s: float
    extra_row_s: float = 0
    bulk_chunk: int = BULK
    symmetric_bulk: bool = False

    def service(self, flow):
        shipping = flow["direct"] + flow["spill"]
        r1 = (flow["local_read"] + flow["spill_read"]) * EXPERT / GB / self.read1
        w1 = flow["local_write"] * EXPERT / GB / self.write1
        r2 = flow["remote_read"] * EXPERT / GB / self.read2
        w2 = flow["remote_write"] * EXPERT / GB / self.write2
        # One control transaction per remote execution and bulk installation.
        # Link latency is a deliberately charged startup penalty per completion.
        chunks = ceildiv(EXPERT + 8, self.bulk_chunk)
        wire = chunks * self.bulk_chunk * 2 if self.symmetric_bulk else EXPERT + 8
        bulk = shipping * wire / GB / self.bulk
        # exchange_slot posts a whole kStride buffer from each side, including
        # an empty reply direction for every unidirectional transfer.
        activation = 2 * FRAME * flow["act_frames"] / GB / self.activations
        count = flow["act_frames"] + shipping * chunks
        messaging = count * self.frame_s + (flow["eval_calls"] + shipping) * self.control_s
        path = source_bytes(flow) / GB / self.source
        moved_compute = flow["eval_rows"] * self.extra_row_s
        services = (path, r1 + w1, r2 + w2, bulk + activation + messaging)
        return (*services, sum(services) + moved_compute, max(*services, moved_compute))


def phase(run, trace, kind):
    if kind == "prefill":
        return run.steps[0]
    if kind == "visible":
        return run.phase(range(1, trace.visible + 1))
    if kind == "eos":
        return run.phase(range(trace.visible + 1, len(run.steps)))
    return run.phase(range(len(run.steps)))


def discovery(log):
    return tuple(float(v) for v in re.findall(r"([.\d]+) Mbit/sec", log.read_text()))


def v4_rates(prose, rank):
    a, b = prose.scratch[prose.visible], prose.scratch[0]
    read1 = (int(a["hit_bytes"]) - int(b["hit_bytes"])) / GB / (float(a["read_s"]) - float(b["read_s"]))
    write1 = (int(a["written_bytes"]) - int(b["written_bytes"])) / GB / (float(a["write_s"]) - float(b["write_s"]))
    bank_stats = []
    for file in ["copy-v3-peer.log", "code-v3-peer.log"]:
        raw = (LOGS / file).read_text()
        rows = [fields(line) for line in raw.splitlines() if line.startswith("bank ")]
        reads = [row for row in rows if float(row["bank_read_s"]) > 0]
        check(raw.count("guard exit=0") == 2 and len(reads) == 1, f"{file}: incomplete peer reads")
        bank_stats.extend(reads)
    bank_bytes = sum(int(row["logical_bytes"]) for row in bank_stats)
    bank_read = sum(float(row["bank_read_s"]) for row in bank_stats)
    bank_compute = sum(float(row["bank_compute_s"]) for row in bank_stats)
    bank_rows = sum(int(row["rows"]) for row in bank_stats)
    source = float(re.search(r"^physical_order 0 readers 4 MBps ([.\d]+)",
                             (LOGS / "io-summary.txt").read_text(), re.M)[1]) / 1000
    bulk = min(discovery(LOGS / "rdma-4190208.log")) / 8000
    activations = min(discovery(LOGS / "rdma-65536.log")) / 8000
    stats = (LOGS / "prime-v3.log").read_text()
    setup_s, setup_n = re.search(r"^primed_seconds=([.\d]+) source_bytes=(\d+)$", stats, re.M).groups()
    profile = (LOGS / "profile-v3.txt").read_bytes()
    fingerprint = sha256(profile).hexdigest()
    keys = tuple(map(int, profile.splitlines()))
    check(stats.count("guard exit=0") == 4 and stats.count(f"expert_profile={fingerprint} slots=456\n") == 2
          and keys == rank[:456] and int(setup_n) == len(keys) * EXPERT,
          "incomplete or unmatched 8 GiB prime")
    frame_s = max(map(float, re.findall(r"([.\d]+) usec/iter",
                                       (LOGS / "rdma-4096.log").read_text()))) * 1e-6
    rates = Rates(source, read1, write1, bank_bytes / GB / bank_read, write1,
                  bulk, activations, frame_s, .00025)
    return rates, float(setup_s) / (int(setup_n) // EXPERT), bank_compute / bank_rows


def policies(rank):
    small = 8 * GIB // (EXPERT + 72)
    return [
        Policy("local24"),
        Policy("local48_limit", local_slots=SLOTS + BANK_SLOTS),
        Policy("static24", pins=frozenset(rank[:BANK_SLOTS])),
        Policy("pool_first", remote_slots=BANK_SLOTS, placement="pool"),
        Policy("pool_protected", remote_slots=BANK_SLOTS, placement="pool",
               protect=True, once_per_request=True),
        Policy("stripe_first", remote_slots=BANK_SLOTS, placement="stripe",
               once_per_request=True),
        Policy("pool_decode_only", remote_slots=BANK_SLOTS, placement="pool",
               protect=True, once_per_request=True, prompt_ship=False),
        Policy("pool_second", remote_slots=BANK_SLOTS, placement="pool", protect=True,
               once_per_request=True, min_visits=2),
        Policy("spill_first", remote_slots=BANK_SLOTS, placement="spill",
               once_per_request=True),
        Policy("spill_second", remote_slots=BANK_SLOTS, placement="spill",
               protect=True, once_per_request=True, min_visits=2),
        Policy("hybrid8_pool", remote_slots=BANK_SLOTS - small, placement="pool",
               protect=True, once_per_request=True, pins=frozenset(rank[:small])),
        Policy("cold_floor", local_slots=LAYERS * EXPERTS),
    ]


def show_flow(name, row, rates):
    nums = [source_bytes(row), row["source_first"], row["source_repeat"], row["source_partial"],
            row["base_bytes"], row["local_read"] * EXPERT, row["spill_read"] * EXPERT,
            row["local_write"] * EXPERT, row["remote_read"] * EXPERT, row["remote_write"] * EXPERT]
    service = rates.service(row)
    print(f"{name:27s}", " ".join(f"{v / GB:7.3f}" for v in nums),
          " ".join(f"{row[k]:5d}" for k in ("direct", "direct_first_source", "spill",
                                           "eval_calls", "eval_rows", "act_frames")),
          f"{service[-2]:8.2f} {service[-1]:7.2f}")


def print_timer(tr):
    totals = [float(o["seconds"]) for o in tr.outputs]
    if tr.visible:
        visible = sum(totals[1:tr.visible + 1])
        metrics = f" decode_s={visible:.6f} visible_tps={tr.visible / visible:.6f}"
    else:
        metrics = ""
    print(f"{tr.name} sha256={tr.digest} start={tr.start.isoformat()}Z prompt={len(tr.prompt)} "
          f"positions={len(tr.routes)} outputs={len(tr.outputs)} visible_gaps={tr.visible} "
          f"slots={tr.slots} threshold={tr.threshold} load_s={tr.load_s} "
          f"prefill_s={totals[0]} all_in_s={tr.load_s + sum(totals):.6f}{metrics}")


def main():
    paris = read_trace(LOGS / "paris-cache.log", paris=True)
    base, dense = frozen_inventory(paris)
    train = {k: read_trace(LOGS / f) for k, f in TRAINING.items()}
    holdouts = {k: read_trace(LOGS / f) for k, f in HOLDOUTS.items()}
    rank = frozen_rank(LOGS / "frozen-chat.json", base, train)
    candidates = policies(rank)
    rate, setup_per_slot, bank_compute = v4_rates(holdouts["Prose"], rank)
    static = next(p for p in candidates if p.name == "static24")
    setup = len(static.pins) * setup_per_slot
    print("TRACE PROVENANCE AND COUNTER RECONCILIATION")
    print(f"paris sha256={paris.digest} exact_routed_entries={sum(s == EXPERT for s in base.values())} "
          f"partial_entries={[(k, s) for k, s in base.items() if s < EXPERT]} dense_bytes={dense}")
    print(f"bank_rank entries={len(rank)} slots={len(static.pins)} payload_GB={len(static.pins)*EXPERT/GB:.9f} "
          f"setup_s={setup:.6f} (projected from measured 8 GiB rate)")
    for tr in chain(holdouts.values(), train.values()):
        check(tr.name in TRAINING.values() or all(t.start < tr.start for t in train.values()),
              f"{tr.name}: nonchronological held-out trace")
        policy = Policy("observed", local_slots=tr.slots, threshold=tr.threshold)
        run = Replay(policy, base).run(tr)
        total = reconcile(tr, run)
        print_timer(tr)
        full_floor = set()
        for kind in ("prefill", "visible", "eos"):
            row = phase(run, tr, kind)
            route_phases = {
                "prefill": tr.routes[:len(tr.prompt)],
                "visible": tr.routes[len(tr.prompt):len(tr.prompt) + tr.visible],
                "eos": tr.routes[len(tr.prompt) + tr.visible:],
            }
            keys = {key for pos in route_phases[kind] for group in pos for key in group}
            no_base = len(keys - full_floor) * EXPERT + row["source_rows"]
            full_floor.update(keys)
            print(f"  {kind} checkpoint_bytes={source_bytes(row)} first={row['source_first']} "
                  f"repeat={row['source_repeat']} partial={row['source_partial']} rows={row['source_rows']} "
                  f"scratch_read={row['local_read']*EXPERT} scratch_write={row['local_write']*EXPERT} "
                  f"evictions={row['local_evict']} base_expert={row['base_bytes']} "
                  f"no_base_cold_floor={no_base}")
        print(f"  matched all {len(tr.outputs)} output snapshots and {len(run.layers)} decode layers "
              f"({source_bytes(total)} cumulative checkpoint bytes)")
    print(f"rates_GB_s source={rate.source:g} N1_read={rate.read1:.6f} N1_write={rate.write1:.6f} "
          f"N2_read={rate.read2:.6f} N2_write_assumed={rate.write2:.6f} RDMA_bulk={rate.bulk:.6f} "
          f"activation={rate.activations:.6f} per_frame_us={rate.frame_s*1e6:g} "
          f"assumed_control_us={rate.control_s*1e6:g} bank_compute_ms_per_row={bank_compute*1000:.4f}")
    header = ("scenario                      CKPT   FIRST  REPEAT PARTIAL    BASE N1-READ   SPILL"
              " N1-WRIT N2-READ N2-WRIT  NEW1 COLD1  MOVE CALLS  ROWS  ACTF  SERIALs    MAXs")
    print("\nCOUNTERFACTUAL ENGINES, GB AND MESSAGE COUNTS")
    results = {}
    for name, tr in chain(holdouts.items(), train.items()):
        results[name] = {}
        for p in candidates:
            results[name][p.name] = Replay(p, base).run(tr)
        for kind in ("prefill", "visible", "eos", "all"):
            print(f"\n{name} {kind}" + (" (training overlap for static models)" if name in train else ""))
            print(header)
            for p in candidates:
                show_flow(p.name, phase(results[name][p.name], tr, kind), rate)
        print("\n" + name + " ending occupancy and installation reuse")
        print("scenario                    local remote unused-resident unused-evicted re-shipped")
        for p in candidates:
            run = results[name][p.name]
            unused_evicted = run.phase(range(len(run.steps)))["unused_evicted"]
            print(f"{p.name:27s} {run.local_live:5d} {run.remote_live:6d} "
                  f"{run.remote_unused:15d} {unused_evicted:14d} {run.same_key_reships:10d}")

    print("\nSENSITIVITY, SERIAL-EQUIVALENT SECONDS PER FULL REQUEST")
    sensitivities = {
        "probe_base": rate,
        "v4_exposed_proxy": replace(rate, source=.713),
        "older_USB_probe": replace(rate, source=.985),
        "slower_remote": replace(rate, write2=.822, bulk=rate.bulk / 2, control_s=.001),
        "slower_remote_and_compute": replace(rate, write2=.822, bulk=rate.bulk / 2,
                                             control_s=.001, extra_row_s=bank_compute),
        "N2_internal_peak": replace(rate, read2=3.34, write2=rate.write1),
        "existing_symmetric_frames_for_bulk": replace(rate, bulk=rate.activations, bulk_chunk=FRAME,
                                                     symmetric_bulk=True),
    }
    for label, rates in sensitivities.items():
        print(f"\n{label}")
        print("case   policy                     serial     max   vs static warm   vs local24   perf ceiling")
        for name, tr in holdouts.items():
            rows = {p.name: phase(results[name][p.name], tr, "all") for p in candidates}
            base_static = rates.service(rows["static24"])[-2]
            base_local = rates.service(rows["local24"])[-2]
            for p in ("static24", "pool_first", "pool_protected", "pool_decode_only", "pool_second",
                      "spill_first", "spill_second", "hybrid8_pool"):
                _, _, _, _, serial, lower = rates.service(rows[p])
                vis = phase(results[name][p], tr, "visible")
                ceiling = tr.visible / rates.service(vis)[-1] if tr.visible else 0
                print(f"{name:5s}  {p:25s} {serial:8.2f} {lower:7.2f} {serial-base_static:15.2f} "
                      f"{serial-base_local:12.2f} {ceiling:12.4f}")

    print("\nBOUNDED DECODE-ONLY FIRST-USE SHIPPING SWEEP")
    print("Rows are sensitivity only. One in-flight proposal, offline counters charge immediate use.")
    print("case   cap_GiB  layer_cap  visible_CKPT_GB    shipped_GB  unused  visible_serial_s  all_serial_s")
    template = next(p for p in candidates if p.name == "pool_decode_only")
    for name, tr in holdouts.items():
        for max_gib, layer_cap in ((4, 1), (8, 1), (8, 2), (16, 2), (24, 6)):
            p = replace(template, max_ship=max_gib * GIB // (EXPERT + 8), max_ship_layer=layer_cap)
            run = Replay(p, base).run(tr)
            visible = phase(run, tr, "visible")
            full = phase(run, tr, "all")
            print(f"{name:6s} {max_gib:7d} {layer_cap:10d} {source_bytes(visible)/GB:16.3f} "
                  f"{full['remote_write']*EXPERT/GB:13.3f} {run.remote_unused:7d} "
                  f"{rate.service(visible)[-2]:17.2f} {rate.service(full)[-2]:13.2f}")

    print("\nBREAK-EVEN AGAINST A PRIMED STATIC BANK, WITH OTHER NOMINAL RATES FIXED")
    print("N2 read or write rates are GB/s. 'never' means the other service alone exceeds static.")
    for name, tr in holdouts.items():
        for kind in ("visible", "all"):
            a = phase(results[name]["static24"], tr, kind)
            b = phase(results[name]["pool_decode_only"], tr, kind)
            margin = rate.service(a)[-2] - rate.service(b)[-2]
            delta_read = (b["remote_read"]-a["remote_read"])*EXPERT/GB
            delta_write = b["remote_write"]*EXPERT/GB
            break_read = margin + delta_read / rate.read2
            break_write = margin + delta_write / rate.write2
            n2_read = f"{delta_read/break_read:.3f}" if delta_read > 0 and break_read > 0 else "n/a"
            n2_write = f"{delta_write/break_write:.3f}" if break_write > 0 else "never"
            print(f"{name:5s} {kind:7s} margin_s={margin:7.3f} "
                  f"N2_min_read={n2_read} N2_min_write={n2_write} "
                  f"extra_calls={b['eval_calls']-a['eval_calls']}")

    print("\nCOST OF REPEATED SERVICE, SERIAL-EQUIVALENT, ALL PHASES")
    print("Cold-reset requests assume the same trace per repetition and pay static priming once.")
    print("Crossing is the first integer N for which static cumulative cost <= comparator.")
    print("case  comparator                    static_s   other_s   static_setup  other_setup  crossing")
    for name, tr in chain(holdouts.items(), train.items()):
        static_s = rate.service(phase(results[name]["static24"], tr, "all"))[-2]
        for p in ("local24", "pool_protected", "pool_decode_only", "pool_second", "spill_second", "hybrid8_pool"):
            other_s = rate.service(phase(results[name][p], tr, "all"))[-2]
            other_setup = len(next(q.pins for q in candidates if q.name == p)) * setup_per_slot
            crossover = (max(1, math.ceil((setup - other_setup) / (other_s - static_s)))
                         if other_s > static_s else "never")
            print(f"{name:5s} {p:27s} {static_s:8.2f} {other_s:9.2f} {setup:14.2f} "
                  f"{other_setup:12.2f} {crossover:>9}")

    print("\nPERSISTENCE, CHRONOLOGICAL HOLDOUTS AND ONE EXACT-REPEAT SENSITIVITY")
    print("Node 1 scratch resets each request. Node 2 keeps prior entries. No lookahead.")
    ordered = sorted(holdouts.items(), key=lambda item: item[1].start)
    print("policy                    request      retained   first_GB    CKPT_GB  shipped_GB    serial_s")
    for p in candidates:
        if p.name not in ("local24", "static24", "pool_protected", "pool_decode_only",
                          "pool_second", "spill_second", "hybrid8_pool"):
            continue
        engine = Replay(p, base)
        all_service = 0.0
        for idx, (name, tr) in enumerate(ordered * 2):
            run = engine.run(tr, retain_remote=bool(idx))
            row = phase(run, tr, "all")
            serial = rate.service(row)[-2]
            all_service += serial
            print(f"{p.name:25s} {name+str(1+idx//3):10s} {run.retained_remote:8d} "
                  f"{row['source_first']/GB:10.3f} {source_bytes(row)/GB:10.3f} "
                  f"{row['remote_write']*EXPERT/GB:11.3f} {serial:11.2f}")
            if idx in (2, 5):
                prime_cost = setup if p == static else len(p.pins) * setup_per_slot
                print(f"{p.name:25s} total after {idx+1} incl setup {all_service+prime_cost:.2f}")

    print("\nSERVICE BREAK-EVEN PER EXPERT (MS, NOMINAL)")
    cold = EXPERT / GB / rate.source
    n1 = EXPERT / GB / rate.read1
    n2 = EXPERT / GB / rate.read2
    write2 = EXPERT / GB / rate.write2
    bulk = (EXPERT + 8) / GB / rate.bulk + ceildiv(EXPERT + 8, BULK)*rate.frame_s + rate.control_s
    act = 4 * FRAME / GB / rate.activations + 2*rate.frame_s + rate.control_s
    print(f"checkpoint={cold*1000:.3f} N1_read={n1*1000:.3f} N2_read={n2*1000:.3f} "
          f"N2_write={write2*1000:.3f} bulk_install={bulk*1000:.3f} single_row_call={act*1000:.3f}")
    for label, install in (("direct", bulk + write2 + act), ("eviction", n1 + bulk + write2)):
        gain = cold - n2 - act
        print(f"{label} marginal_vs_drop_ms={install*1000:.3f} "
              f"later_hit_vs_checkpoint_gain_ms={gain*1000:.3f} "
              f"later_hit_break_even={install/gain:.4f} "
              f"one_reuse_source_rate_limit_GB_s={EXPERT/GB/(n2 + act + install):.4f}")
    print(f"direct_vs_local_first_delta_ms={(bulk + write2 + act - EXPERT / GB / rate.write1)*1000:.3f}")
    print(f"native_payload_bytes={EXPERT} direct_bulk_segments={ceildiv(EXPERT+8,BULK)} "
          f"existing_frame_segments={ceildiv(EXPERT+8,FRAME)} activation_bytes_per_row={IN_ROW+OUT_ROW}")


if __name__ == "__main__":
    main()
