"""Run with python3 -B -m unittest discover -s schedule -v under scripts/local."""
import re
import unittest
from itertools import chain

import replay as r


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hello, cls.hp = r.load_trace(r.ROOT / "logs" / "hello-reference.log")
        cls.paris, cls.pp = r.load_trace(r.ROOT / "logs" / "paris-cache.log")

    def test_measured_positions_and_no_cross_trace_state(self):
        self.assertEqual((len(self.hello), self.hp, len(self.paris), self.pp), (3, 1, 7, 5))
        for trace, distinct, repeats in ((self.hello, 528, 188), (self.paris, 956, 563)):
            _, shadow = r.baseline(trace, "none", 0)
            rows = list(r.simulate(trace, "prior", 6, shadow, "none", 0, False, 1))
            self.assertEqual(rows[0]["issued"], 0)
            self.assertEqual(sum(m["useful"] for m in rows), repeats)
            self.assertEqual(len(set(chain.from_iterable(chain.from_iterable(trace)))), distinct)
            self.assertTrue(all(m["requests"] == 240 for m in rows))

    def test_disk_counters_and_decode_boundary(self):
        log = (r.ROOT / "logs" / "paris-cache.log").read_text()
        hits = [int(x) for x in re.findall(r"local_expert_hit_bytes=(\d+)", log)]
        self.assertEqual(hits, [n * r.EXPERT for n in (425, 588, 724)])
        _, shadow = r.baseline(self.paris, "lru", 240)
        steps = list(r.simulate(self.paris, "hot", 2, shadow, "lru", 240, True, self.pp))
        self.assertTrue(all(m["issued"] == 0 for m in steps[:self.pp]))
        self.assertEqual([m["base"] for m in steps[self.pp:]], [128, 145])

    def test_causality(self):
        # Replacing the current position and the entire future cannot change its forecasts.
        for method, b in r.PREDICTORS:
            expected = list(r.forecasts(self.paris, method, b))
            for t in range(len(self.paris)):
                changed = self.paris[:t] + self.hello
                self.assertEqual(list(r.forecasts(changed, method, b))[t], expected[t])

    def test_batch_lru_against_shared_serial_replay(self):
        # Process known layer hits first to reproduce batch protection in the serial simulator.
        _, shadow = r.baseline(self.paris, "lru", 240)
        ordered = []
        for token, base in zip(self.paris, shadow):
            ordered.append([k for layer, miss in zip(token, base)
                            for k in sorted(layer, key=miss.__contains__)])
        req = 240 * len(ordered)
        self.assertEqual(round(r.routing.replay(ordered, 240, "lru") * req),
                         req - sum(map(len, chain.from_iterable(shadow))))

    def test_prefetch_accounting(self):
        for kind, n in r.CACHES:
            _, shadow = r.baseline(self.paris, kind, n)
            for m in r.prediction_rows(self.paris, self.pp, kind, n, shadow):
                self.assertLessEqual(m["issued"], m["requests"] // 6 * int(m["predictor"][-1]))
                self.assertLessEqual(m["covered"], min(m["useful"], m["baseline_reads"]))
                self.assertEqual(m["extra_bytes"], r.EXPERT * (
                    m["issued"] + m["demand_reads"] - m["baseline_reads"]))
                if m["admission"] == "stage":
                    self.assertEqual(m["lost_hits"] + m["gained_hits"], 0)
                    self.assertEqual(m["extra_reads"], m["wasted"])
                if m["scope"] == "decode" and kind == "lru" and n == 240 and m["predictor"] == "hot2":
                    self.assertEqual(m["covered"], 4)
                    self.assertEqual(m["extra_reads"], 11 if m["admission"] == "stage" else 252)

    def test_break_even(self):
        self.assertEqual(r.break_even([240, 240], 385 + 9), round(154 / 240, 6))
        self.assertEqual(r.break_even([128, 145], 254 + 9), round(135 / 145, 6))
        self.assertEqual(r.break_even([240, 240, 240], 420), 0.5)
        self.assertEqual(r.break_even([128, 145], 273), "no_win")
        self.assertEqual(r.break_even([0, 0], 0), "no_win")

    def test_verification_uses_prefix_only_and_all_layers(self):
        snaps, misses = r.baseline(self.paris, "lru", 240)
        for freeze in (False, True):
            rows = list(r.verification_rows(self.paris, self.pp, "lru", 240, snaps, misses, freeze))
            self.assertEqual([m["windows"] for m in rows], [6, 5, 4, 3, 2, 1])
            self.assertEqual(rows[4]["mean_union"], 826)
            pair = rows[-1]
            self.assertEqual(pair["mean_union"], 385)
            self.assertEqual(pair["mean_verified_reads"], 254 if freeze else 384)
            self.assertEqual(pair["p_full"], "no_win")
            if freeze:
                prefix = set(chain.from_iterable(self.paris[self.pp-1]))
                required = set(chain.from_iterable(chain.from_iterable(self.paris[self.pp:])))
                self.assertEqual(pair["mean_verified_reads"], len(required - prefix))


if __name__ == "__main__":
    unittest.main()
