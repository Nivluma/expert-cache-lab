from dataclasses import replace
from datetime import timedelta
from pathlib import Path
import shutil
import tempfile
import unittest

import experiment as exp


def simple_trace(*groups, prompt_n=2):
    routes = [[tuple((0, key) for key in group)] + [()] * (exp.LAYERS - 1) for group in groups]
    return exp.RouteTrace("code", tuple(range(prompt_n)), routes, "fixture", [], [], [])


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paris = exp.admission.load(exp.SOURCE / "logs/paris-cache.log")
        cls.base = exp.admission.paris_inventory(cls.paris).payload
        cls.code, cls.math = (exp.load_trace(exp.SOURCE, n) for n in ("code", "math"))

    def test_live_per_layer_and_output_reconciliation(self):
        for trace, prompt, decode in ((self.code, 9_945_630_208, 23_143_839_872),
                                      (self.math, 25_588_014_720, 2_124_495_232)):
            with self.subTest(trace=trace.name):
                rows, layers = exp.replay(trace, self.base)
                exp.reconcile(trace, rows, layers)
                self.assertEqual(rows[0].source, prompt)
                self.assertEqual(exp.aggregate(rows[1:]).source, decode)

    def test_detect_changed_layer_telemetry(self):
        rows, layers = exp.replay(self.code, self.base)
        layers[0] += 1
        with self.assertRaisesRegex(ValueError, "layer checkpoint mismatch"):
            exp.reconcile(self.code, rows, layers)

    def test_archived_order_and_reverse_watermark(self):
        end = self.code.started + timedelta(
            seconds=self.code.loaded_seconds + sum(row["seconds"] for row in self.code.outputs))
        self.assertLess(end, self.math.started)
        self.assertEqual(exp.split_status("code", "math"), "chronological")
        with self.assertRaisesRegex(ValueError, "after holdout"):
            exp.split_status("math", "code")
        self.assertEqual(exp.split_status("math", "code", historical=False),
                         "counterfactual-replay-order")
        with self.assertRaisesRegex(ValueError, "shared prompt family"):
            exp.split_status("code", "code", historical=False)
        for blocked in ("code-control-v2", "code-overlap", "paris"):
            with self.assertRaisesRegex(ValueError, "unregistered"):
                exp.split_status(blocked, "code")

    def test_train_in_isolation_from_holdout(self):
        """Train Code with no Math or other routing log available at all."""
        profile = exp.encode(exp.train(self.code, self.base, self.paris.digest))
        with tempfile.TemporaryDirectory(dir=exp.HERE) as directory:
            root = Path(directory)
            (root / "logs").mkdir()
            for name in ("paris-cache.log", "code-admit-v2.log"):
                shutil.copyfile(exp.SOURCE / "logs" / name, root / "logs" / name)
            paris = exp.admission.load(root / "logs/paris-cache.log")
            out = exp.write_profile(root, "code", root, paris, self.base)
            self.assertEqual(out.read_bytes(), profile)
            with self.assertRaises(FileNotFoundError):
                exp.load_trace(root, "math")
        for cap, expected in ((8, 456), (24, 1299), (40, 1299)):
            self.assertEqual(len(exp.get_pins(profile, self.base, self.paris.digest, cap)), expected)
        self.assertEqual(exp.describe_split("code", self.math, profile), "chronological")
        copied_prompt = replace(self.math, prompt=self.code.prompt)
        with self.assertRaisesRegex(ValueError, "holdout alias"):
            exp.describe_split("code", copied_prompt, profile)

    def test_profile_rejects_wrong_base_and_noncanonical_ranking(self):
        profile = exp.train(self.code, self.base, self.paris.digest)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            exp.get_pins(exp.encode(profile), self.base, "different base", 8)
        profile["ranked"][0], profile["ranked"][-1] = profile["ranked"][-1], profile["ranked"][0]
        with self.assertRaisesRegex(ValueError, "invalid ranked"):
            exp.get_pins(exp.encode(profile), self.base, self.paris.digest, 8)


class PolicyTests(unittest.TestCase):
    def test_popularity_training_counts_prompt_union_once(self):
        trace = simple_trace((0, 1, 2), (0, 1), (0, 2))
        profile = exp.train(trace, {(0, 2): 1024}, "base")
        self.assertEqual(profile["ranked"], [[0, 0, 2], [0, 1, 1]])

    def test_prefill_multiplicity_and_batch_ordering(self):
        trace = simple_trace((0, 1), (0, 2), (0, 1, 2), (1, 2))
        rows, _ = exp.replay(trace, {}, local_slots=1)
        self.assertEqual(rows[0].physical_requests, 3)
        self.assertEqual(rows[0].first_source, 3 * exp.EXPERT)
        self.assertEqual(rows[0].local_writes, 1)
        self.assertEqual(rows[1].local_hits, 1)
        self.assertEqual(rows[1].local_writes, 2)
        self.assertEqual(rows[1].local_evictions, 2)
        self.assertEqual(rows[1].repeat_below_two_source, 2 * exp.EXPERT)
        self.assertEqual(rows[2].local_hits, 1)
        self.assertEqual(rows[2].repeat_at_least_two_source, exp.EXPERT)

    def test_slot_index_breaks_same_batch_lru_tie(self):
        tier = exp.Scratch(2, 1)
        keys = [(0, key) for key in range(4)]
        for key in keys[:3]:
            self.assertEqual(tier.touch(key, 1), (False, True))
        self.assertIsNone(tier.store(keys[0]))
        self.assertIsNone(tier.store(keys[1]))
        self.assertEqual(tier.store(keys[2]), keys[0])
        self.assertEqual(tier.touch(keys[1], 1), (True, False))
        self.assertEqual(tier.touch(keys[3], 1), (False, True))
        self.assertEqual(tier.store(keys[3]), keys[2])

    def test_base_partial_and_frozen_peer_do_not_pollute_local(self):
        trace = simple_trace((0, 1, 2), (0, 1, 2), (0, 1, 2))
        rows, _ = exp.replay(trace, {(0, 0): exp.EXPERT, (0, 1): 1024},
                             local_slots=1, pins={(0, 2)})
        self.assertEqual(rows[0].peer_first_hits, 1)
        self.assertEqual(rows[1].peer_first_hits, 0)
        for row in rows:
            self.assertEqual(row.peer_hits, 1)
            self.assertEqual(row.base_bytes, exp.EXPERT + 1024)
            self.assertEqual(row.partial_source, exp.EXPERT - 1024)
            self.assertEqual(row.local_writes, 0)
            self.assertEqual(row.peer_writes, 0)

    def test_peer_spill_requires_an_actual_local_eviction(self):
        trace = simple_trace((0, 1), (0, 1), (0, 1), (0,))
        rows, _ = exp.replay(trace, {}, local_slots=1, peer_slots=3, spill=True)
        self.assertEqual(rows[0].local_writes, 2)
        self.assertEqual(rows[0].local_spill_reads, 1)
        self.assertEqual(rows[0].peer_writes, 1)
        self.assertEqual(rows[0].peer_hits, 0)
        self.assertEqual(rows[1].peer_hits, 1)
        self.assertEqual(rows[1].local_hits, 1)
        self.assertEqual(rows[2].local_hits, 1)

    def test_future_suffix_does_not_change_earlier_cache_state(self):
        longer = simple_trace((0, 1), (1, 2), (0, 1), (0, 2), (1, 2))
        shorter = replace(longer, routes=longer.routes[:-1])
        options = dict(local_slots=1, peer_slots=3, peer_threshold=2, pins={(0, 1)})
        self.assertEqual(exp.replay(shorter, {}, **options)[0],
                         exp.replay(longer, {}, **options)[0][:-1])

    def test_setup_and_online_service_account_for_each_peer_transfer(self):
        baseline = exp.Flow(first_source=exp.EXPERT, local_writes=1)
        flow = exp.Flow(peer_hits=1, peer_writes=1, local_spill_reads=1)
        rate = exp.SCENARIOS["probe-rate-source"]
        copy_one, net = exp.budget_cost(flow, baseline, 1, "probe-rate-source")
        source, r1, w1, r2, w2, link = rate
        self.assertAlmostEqual(copy_one * exp.GB,
                               exp.EXPERT / source + exp.RECORD / w2 + exp.EXPERT / link)
        self.assertAlmostEqual(net * exp.GB, exp.EXPERT * (1/source + 1/w1 - 1/r1 - 2/link)
                               - exp.RECORD * (1/r2 + 1/w2))


if __name__ == "__main__":
    unittest.main()
