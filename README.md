# expert-cache-lab

Offline simulators and solvers for Mixture-of-Experts (MoE) expert caching,
admission, eviction and residency, developed by Nivluma Research during the
DeepSeek-V4.1-1214 (40 layers × 384 routed experts, 6 active) distributed
inference research program.

Everything in this repository replays **archived routing traces** — no model,
GPU or cluster is required. The bundled `data/` directory contains sanitized
copies of the exact traces the simulators were validated against.

## Components

| Path | Component |
| --- | --- |
| `scripts/trace_admit.py` | Exact LRU admission/eviction replay core (`Scratch`) and trace parser. All other tools build on it. |
| `experiments/admission/replay.py` | Six-policy admission/eviction replay: `lru`, `layer_lru`, `aged_lfu`, `repeat_lru`, `repeat_decode`, `third_touch`. |
| `experiments/exclusive/expert_cache.py` | Offline replay of exact native expert demand under exclusive/placement policies. |
| `experiments/eviction/` | Online replacement-policy comparator over chronological disjoint traces. |
| `experiments/predictors/study.py` | Causal staged-prefetch predictor study with frozen train/holdout split and digest-pinned archives. |
| `experiments/profile/experiment.py` | Scored profile generation + exact replay reconciliation against archived live runs. |
| `experiments/schedule/replay.py` | Scheduling-order replay study. |
| `residency/residency.py` | Causal residency-policy simulator with a calibrated service-time model. |
| `placement/placement.py` | Frozen expert-bank placement solver (SHA-256 provenance pinning). |
| `scripts/placement_study.py` | Placement-policy comparison with enforced train/holdout chronology. |
| `scripts/{pin_transfer,prepare_bank,check_storage,bank_cost,storage_floor,exact_windows}.py` | Transfer accounting, bank preparation, storage floor and cost utilities. |
| `scripts/{routing,prompt_rows,route_metrics,verify_reuse}.py` | Shared trace-parsing primitives. |

## Requirements

- Python ≥ 3.10. **Standard library only** — no pip packages needed.

## Data directory

`data/` holds sanitized trace fixtures (`logs/`, `phase2/logs/`,
`phase2/offline/`). Every tool resolves its inputs through
`EXPERT_CACHE_LAB_DATA` (default: `./data` relative to the repo):

```bash
export EXPERT_CACHE_LAB_DATA=/path/to/expert-cache-lab/data   # optional
```

## Running the tests

All tests are `unittest`-based and self-verifying against the bundled traces:

```bash
python3 experiments/admission/test_replay.py
python3 experiments/eviction/test_study.py
python3 experiments/exclusive/test_expert_cache.py
python3 experiments/predictors/test_study.py
python3 experiments/profile/test_experiment.py
python3 experiments/schedule/test_replay.py
python3 residency/test_residency.py
python3 scripts/test_placement_study.py
python3 scripts/test_trace_admit.py
```

`predictors/test_study.py` enforces digest-pinned archive provenance and
chronological causality (no future information may influence a decision).

## Script usage

Argument-taking tools (all inputs resolve under `EXPERT_CACHE_LAB_DATA`):

```bash
# Trace audits — accept one or more archived run logs
python3 scripts/check_storage.py data/logs/extended-v6-2560.log
python3 scripts/trace_admit.py  data/logs/prose-v4.log
python3 scripts/routing.py      data/logs/extended-v6-2560.log
python3 scripts/storage_floor.py data/logs/extended-v6-2560.log

# Whole-model parity between a reuse=0 control and its reuse=1 run
python3 scripts/verify_reuse.py data/logs/paris-m6-r0.log data/logs/paris-m6-r1.log
python3 scripts/route_metrics.py data/logs/extended-v4-peer.log data/logs/extended-v6-2560.log

# Counterfactual window study over a no-bank archived run
python3 scripts/exact_windows.py data/logs/prose-v4.log

# Frozen-bank tooling
python3 scripts/pin_transfer.py freeze /tmp/frozen.json math json copy code
python3 scripts/pin_transfer.py trial /tmp/frozen.json prose
python3 scripts/prepare_bank.py 16        # writes ./experiments/profile-1214.txt
python3 scripts/bank_cost.py prose-v4 prose-v4-peer v3 v4
python3 placement/placement.py            # verifies/regenerates bank56 fixtures
```

## Sanitization

The traces were produced on Nivluma's two-node Mac mini research cluster.
Before release, infrastructure addresses (link-local RDMA IPs, Tailscale
addresses), absolute machine paths, user names and MAC addresses were
rewritten to documentation-reserved values. Route/cache/output/scratch
telemetry lines are unchanged. `data/` files whose sanitization altered
digest-pinned fixtures had their pinned digests regenerated from the
sanitized bytes.

## Limitations

- These are **simulators**, not an inference engine. Throughput and latency
  numbers are replayed/modelled, not measured end-to-end.
- Residency and predictor studies calibrate service times from the bundled
  traces; applying them to other hardware requires recalibration.
- Traces cover DeepSeek-V4.1-1214's expert geometry (40×384, top-6); the
  parsers reject logs from other models.
- `experiments/profile` and `predictors` verify provenance by SHA-256; the
  pinned values correspond to the sanitized fixtures shipped here.

## License

Apache-2.0. Copyright 2026 Nivluma Research. See `LICENSE`.
