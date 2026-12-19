"""Checks for the offline residency replay. No network and no extra installs."""
import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("EXPERT_CACHE_LAB_DATA", REPO / "data"))
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "experiments" / "admission"), str(REPO / "experiments" / "profile"), str(Path(__file__).resolve().parent)]

import residency as R
from replay import paris_inventory, load


PARIS = paris_inventory(load(ROOT / "logs" / "paris-cache.log")).payload


def rates():
    return R.calibrate()


class ResidencyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rates = rates()
        cls.inventory = PARIS

    def test_slot_and_bank_geometry(self):
        self.assertEqual(R.SLOTS, 1827)
        self.assertEqual(R.SLOTS, (32 << 30) // R.EXPERT)
        pins = load_bank()
        self.assertEqual(len(pins), 3196)
        self.assertEqual(len(set(pins)), 3196)
        self.assertFalse(set(pins) & set(self.inventory))
        self.assertEqual(R.ROW_BYTES, 22912)

    def test_logged_replay_matches_math_and_bank56(self):
        math = R.parse_log(ROOT / "logs" / "math-m6-r1.log")
        R.check_log(math, self.inventory)
        placed = R.parse_log(ROOT / "phase2" / "logs" / "group56-seed.log")
        R.check_log(placed, self.inventory)
        self.assertEqual(placed["slots"], 1827)
        self.assertEqual(placed["threshold"], 1)
        self.assertEqual(len(R.pins_for(placed["profile"])), 3196)

    def test_simulator_lru_matches_replay_bytes(self):
        for path in (ROOT / "logs" / "math-m6-r1.log", ROOT / "logs" / "code-m6-r1.log", ROOT / "phase2" / "logs" / "group56-seed.log"):
            record = R.parse_log(path)
            pins = R.pins_for(record["profile"])
            passes = R.plan(record["n"], record["seq"])
            logged = R.replay(passes, record["n"], self.inventory, record["slots"], record["threshold"], pins)[-1]
            spec = {"name": "lru_t1", "kind": "lru", "threshold": record["threshold"], "defer": False}
            # The logged scratch capacity is the one in the file, not always 1827.
            stats = simulate_slots(passes, record["n"], self.inventory, pins, spec, self.rates, record["slots"])
            self.assertEqual(stats["hits"], logged["hits"], path)
            self.assertEqual(stats["misses"], logged["misses"], path)
            self.assertEqual(stats["writes"], logged["writes"], path)
            self.assertEqual(stats["evictions"], logged["evictions"], path)
            self.assertEqual(stats["source"], logged["source"], path)
            self.assertEqual(stats["pinned"], logged["pinned"], path)

    def test_prefetch_does_not_read_future_routes(self):
        record = R.train_records()[2]  # code, several decode tokens
        transitions = R.build_transitions(R.train_records()[:2])  # math, json only
        pins = load_bank()
        spec = {"kind": "lru", "threshold": 1, "defer": False, "prefetch": {"mode": "both", "confidence": 0.5, "min_obs": 2, "max_inflight": 2}}
        passes = R.plan(record["n"], record["seq"])
        original = R.simulate(passes, record["n"], self.inventory, pins, spec, self.rates, transitions, None)
        cut_token, cut_layer = 1, 10
        mutated = [list(group) for group in passes]
        # Replace a later decode layer's experts. plan groups are lists of pairs.
        later = mutated[1 + cut_token]
        replacement = [((cut_layer, (index + 3) % 384), 1) for index in range(6)]
        later[cut_layer] = replacement
        mutated[1 + cut_token] = later
        changed = R.simulate(mutated, record["n"], self.inventory, pins, spec, self.rates, transitions, None)
        before = [item for item in original["issued"] if (item[0], item[1]) < (cut_token, cut_layer)]
        after = [item for item in changed["issued"] if (item[0], item[1]) < (cut_token, cut_layer)]
        self.assertEqual(before, after)
        self.assertNotEqual(passes[1 + cut_token][cut_layer], mutated[1 + cut_token][cut_layer])

    def test_byte_conservation_on_a_train_trace(self):
        record = R.parse_log(ROOT / "logs" / "copy-m6-r1.log")
        pins = load_bank()
        passes = R.plan(record["n"], record["seq"])
        spec = {"kind": "freq", "admit": 2, "half": 8}
        stats = R.simulate(passes, record["n"], self.inventory, pins, spec, self.rates, None, None)
        demands = sum(weight for groups in passes for group in groups for _key, weight in group)
        # Prefill weight is the prompt multiplicity, and the payload is still one expert.
        demands = sum(1 for groups in passes for group in groups for _key, _weight in group)
        rows = R.ROW_BYTES * record["n"] + R.ROW_BYTES * (len(passes) - 1)
        moved = stats["local_expert_hit_bytes"] + stats["pinned"] + stats["scratch_bytes"] + (stats["source"] - rows) + stats["prefetch_credit"]
        self.assertEqual(moved, demands * R.EXPERT)


def load_bank():
    return frozenset(R.load_id_file(ROOT / "phase2" / "offline" / "bank56.txt"))


def simulate_slots(passes, n, inventory, pins, spec, rates, slots):
    """Replay comparison uses the logged slot count. The experiment itself uses 1827."""
    saved = R.SLOTS
    R.SLOTS = slots
    try:
        # Scratch is constructed with SLOTS inside simulate. Patch the class call via the spec
        # by temporarily shadowing the constant the function closed over. simulate reads R.SLOTS
        # only if it looks up the global at call time.
        return R.simulate(passes, n, inventory, pins, spec, rates, None, None)
    finally:
        R.SLOTS = saved


if __name__ == "__main__":
    unittest.main()
