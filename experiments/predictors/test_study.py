"""Causal and accounting checks for the offline replay."""

from collections import Counter
import unittest

import study


def fixture(positions):
    return [
        [(layer, (eid + 7 * (position % 3)) % study.EXPERTS)
         for layer in range(study.LAYERS)
         for eid in range(6 * (layer % 5), 6 * (layer % 5) + study.TOP)]
        for position in range(positions)
    ]


def comparable(event):
    return (
        {name: key for name, key in event.choices.items() if name != "one-miss-oracle"},
        event.calibrated,
    )


class CausalityTests(unittest.TestCase):
    def test_current_target_and_suffix_cannot_change_earlier_issues(self):
        seq = fixture(12)
        mutated = [row.copy() for row in seq]
        position, layer = 8, 14
        for pos in range(position, len(mutated)):
            start = layer if pos == position else 0
            for i in range(start * study.TOP, len(mutated[pos])):
                lay, eid = mutated[pos][i]
                mutated[pos][i] = (lay, eid + 180)
        original = study.replay(seq, 2, {}, frozenset(), {})[0]
        modified = study.replay(mutated, 2, {}, frozenset(), {})[0]
        for pos, (a, b) in enumerate(zip(original, modified)):
            if pos <= position - 2:
                stop = layer + 1 if pos == position - 2 else study.LAYERS
                self.assertEqual(list(map(comparable, a[:stop])), list(map(comparable, b[:stop])))
        self.assertNotEqual(original[position - 2][layer].misses,
                            modified[position - 2][layer].misses)

    def test_truncating_real_trace_keeps_every_prefix_issue(self):
        base, pins, frozen, _ = study.load_placement()
        for name in study.ARCHIVES:
            with self.subTest(trace=name):
                root = study.ROOT / "logs"
                n, seq, *_ = study.ref.parse(root / f"{name}-v4-peer.log")
                for ahead in study.LOOKAHEADS:
                    full = study.replay(seq, n, base, pins, frozen, ahead=ahead)[0]
                    # The latter prefix reaches nonempty gates on Extended.
                    for cut in (3, len(full) - 2):
                        prefix = study.replay(seq[:n + cut], n, base, pins, frozen, ahead=ahead)[0]
                        self.assertEqual(full[:cut], prefix)

    def test_ahead_issues_never_exceed_one_staging_buffer(self):
        ahead = 2
        seq = fixture(8)
        # Add strong frozen-only candidates to force issues while the
        # prompt's most recent gated experts are resident in scratch.
        frozen = {(layer, 200): 3 for layer in range(study.LAYERS)}
        events = study.replay(seq, 2, {}, frozenset(), frozen, ahead=ahead)[0]
        for position in events:
            for policy in study.POLICIES:
                issued = [layer for layer, row in enumerate(position) if row.choices[policy] is not None]
                self.assertTrue(all(layer >= ahead for layer in issued))
                self.assertTrue(all(b - a > ahead for a, b in zip(issued, issued[1:])))

    def test_ahead_predictions_stay_fixed_through_intervening_layers(self):
        ahead = 2
        seq = fixture(10)
        frozen = {(layer, 200): 3 for layer in range(study.LAYERS)}
        changed = [row.copy() for row in seq]
        offset = 3
        for i in range(10 * study.TOP, len(changed[2 + offset])):
            layer, expert = changed[2 + offset][i]
            changed[2 + offset][i] = layer, expert + 150
        full = study.replay(seq, 2, {}, frozenset(), frozen, ahead=ahead)[0][offset]
        mutated = study.replay(changed, 2, {}, frozenset(), frozen, ahead=ahead)[0][offset]
        # Even target layer 12 was booked before altered layer 10 routed.
        self.assertEqual(list(map(comparable, full[:13])), list(map(comparable, mutated[:13])))

    def test_completed_layers_can_change_the_tentative_miss(self):
        model = study.Online({})
        cold_a, cold_b = (2, 43), (2, 44)
        anchor_a, anchor_b = ((0, 10),), ((0, 105),)
        prev_a, prev_b = ((1, 17),), ((1, 117),)
        for _ in range(4):
            model.observe(2, [anchor_a, prev_a], (cold_a,))
        for _ in range(6):
            model.observe(2, [anchor_b, prev_b], (cold_b,))
        demand = study.Demand({}, frozenset())
        rows = [model.best(2, completed, demand.eligible)
                for completed in ([anchor_a, prev_a], [anchor_b, prev_b])]
        self.assertEqual([row["history"][-1] for row in rows], [cold_b, cold_b])
        self.assertEqual([row["cross"][-1] for row in rows], [cold_a, cold_b])
        self.assertEqual([row["neighbors"][-1] for row in rows], [cold_a, cold_b])

    def test_gate_uses_confirmed_past_outcomes_and_can_abstain(self):
        key = (0, 1)
        model = study.Online({key: 3})
        demand = study.Demand({}, frozenset())
        choices, ranked, _, _ = study.issue(model, demand, 0, [], ())
        self.assertEqual(choices["cross"], key)
        self.assertIsNone(choices["cross-g50"])
        for _ in range(study.MIN_CALIBRATION - 1):
            model.assess(ranked, {key})
        choices = study.issue(model, demand, 0, [], ())[0]
        self.assertIsNone(choices["cross-g50"])
        model.assess(ranked, {key})
        choices = study.issue(model, demand, 0, [], ())[0]
        self.assertEqual(choices["cross-g50"], key)
        for _ in range(80):
            model.assess(ranked, set())
        choices = study.issue(model, demand, 0, [], ())[0]
        self.assertIsNone(choices["cross-g25"])


class AccountingTests(unittest.TestCase):
    def test_only_full_checkpoint_misses_are_eligible(self):
        past, hot, partial, pinned, other = [(0, i) for i in range(5)]
        demand = study.Demand({hot: study.EXPERT, partial: 128}, {pinned}, (2, 1))
        self.assertEqual(demand.serve([(past, 1)]), ({past}, {past}, 0))
        before = demand.scratch.tick
        self.assertFalse(any(map(demand.eligible, [past, hot, partial, pinned])))
        self.assertTrue(demand.eligible(other))
        self.assertEqual(demand.scratch.tick, before)
        self.assertEqual(demand.serve([(past, 1), (hot, 1), (partial, 1), (pinned, 3),
                                       (other, 1)]),
                         ({other}, {other}, study.EXPERT - 128))
        self.assertEqual(demand.counters["peer_rows"], 3)
        self.assertEqual(demand.counters["hits"], 1)

    def test_hits_staged_before_replacement_and_no_speculative_touch(self):
        a, b, c = [(0, i) for i in range(3)]
        demand = study.Demand({}, frozenset(), (2, 1))
        demand.serve([(a, 1)])
        demand.serve([(b, 1)])
        model = study.Online({c: 3})
        choose = study.issue(model, demand, 0, [], ())[0]
        self.assertEqual(choose["cross"], c)
        self.assertEqual(demand.scratch.seen, Counter({a: 1, b: 1}))
        self.assertEqual(demand.serve([(c, 1), (a, 1)]), ({c}, {c}, 0))
        self.assertEqual(demand.eviction_order, [(c, b)])
        self.assertEqual(demand.serve([(b, 1)]), ({b}, set(), 0))

    def test_score_counts_false_traffic_and_excludes_eos(self):
        a, b, c = [(0, i) for i in range(3)]
        real = study.Event(dict.fromkeys(study.POLICIES, a), {a, b}, {b}, 0, 0, 0, 0, {})
        false = study.Event(dict.fromkeys(study.POLICIES, c), {b}, set(), 0, 0, 0, 0, {})
        eos = real._replace(first={a})
        scored = next(study.scores("test", [[real, false]], [[eos]]))
        self.assertEqual(scored["true_misses_covered"], 1)
        self.assertEqual(scored["first_use_covered"], 0)
        self.assertEqual(scored["uncached_misses"], 3)
        self.assertEqual(scored["false_positives"], 1)
        self.assertEqual(scored["excluded_eos_true"], 1)
        self.assertEqual(scored["full_false_read_B"], study.EXPERT)
        self.assertEqual(scored["fallback_misses_if_fully_staged"], 2)

    def test_slice_cancellation_and_late_true_reads(self):
        size = study.SLICE_ENDS[0]
        self.assertEqual(study.slice_cancel(0.0, size), (0, 0))
        self.assertEqual(study.slice_cancel(0.5, size), (size, 0.5))
        self.assertEqual(study.slice_cancel(1.0, size), (size, 0))
        self.assertEqual(study.slice_cancel(10.0, size), (study.EXPERT, 0))
        key = (0, 0)
        event = study.Event(dict.fromkeys(study.POLICIES, key), {key}, {key}, 0, 0, 0, 0, {})
        rows = [row for row in study.latency("test", [[event]], [0.04], [0.10])
                if row["policy"] == "prior" and row["rate_MBps"] == 359.115]
        by_lead = {row["exclusive_idle_lead_ms_per_layer"]: row for row in rows}
        self.assertEqual(by_lead[0]["allocated_gross_hide_s"], 0)
        self.assertEqual(by_lead[10]["allocated_gross_hide_s"], 0.01)
        self.assertEqual(by_lead[10]["on_time_true_blocks"], 0)
        self.assertAlmostEqual(by_lead[10]["true_checkpoint_B_remaining_at_gate"],
                               study.EXPERT - 3_591_150)
        self.assertEqual(by_lead[60]["allocated_gross_hide_s"], 0.04)
        self.assertEqual(by_lead[60]["on_time_true_blocks"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
