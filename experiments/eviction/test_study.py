from unittest import TestCase, main

from policies import AgedLFU, FrequencyGate, POLICIES, Scratch, Segmented
from study import EXPERT, ROW_BYTES, first_use_fields, replay, simulate


A, B, C, D, E, F = ((0, i) for i in range(6))


class PolicyTests(TestCase):
    def test_native_equal_tick_tie_uses_lowest_slot(self):
        live = Scratch(2)
        for key in (A, B):
            self.assertIsNone(live.touch(key, 1))
        self.assertEqual(live.admit(A, 1), (0, None))
        self.assertEqual(live.admit(B, 1), (1, None))
        self.assertEqual(live.last, [2, 2])
        self.assertIsNone(live.touch(C, 1))
        self.assertEqual(live.admit(C, 1), (0, A))

    def test_hit_is_safe_before_the_layer_replaces_it(self):
        passes = [[[(A, 1)]], [[(B, 1), (A, 1)]], [[(A, 1)]]]
        live = Scratch(1)
        sim = simulate(passes, 1, {}, live)
        self.assertEqual([r['hits'] for r in sim.counts], [0, 1, 1])
        self.assertEqual([r['evictions'] for r in sim.counts], [0, 1, 2])
        self.assertEqual([r.first_step for r in sim.installs], [1, None, None])
        self.assertEqual(first_use_fields(sim, 1, set())['visible_horizon_installs_unused'], 1)
        self.assertEqual(live.keys, [A])

    def test_prefill_multiplicity_with_base_and_bank_bypass(self):
        live = Scratch(2, threshold=2)
        passes = [[[(A, 5)], [(B, 1)], [(C, 2)], [(D, 3)], [(E, 1)]]]
        c = simulate(passes, 5, {A: EXPERT, C: 100}, live, {D}).counts[0]
        self.assertEqual((live.tick, c['writes'], c['misses'], c['bypasses']), (2, 0, 2, 2))
        self.assertEqual(live.seen, {B: 1, E: 1})
        self.assertEqual(c['source'], 5 * ROW_BYTES + 3 * EXPERT - 100)
        self.assertEqual((c['peer_requests'], c['peer_rows'], c['pinned']), (1, 3, EXPERT))
        warm = simulate([[[(A, 2)]]], 2, {}, Scratch(1, threshold=2))
        self.assertEqual((warm.counts[0]['hits'], warm.counts[0]['writes']), (0, 1))

    def test_slru_prefill_promotion_and_protection_limit(self):
        live = Segmented(3, promote_prompt=True)
        for key, weight in ((A, 3), (B, 1), (C, 1)):
            live.touch(key, weight)
            live.admit(key, weight)
        self.assertEqual(live.protected, {0})
        live.touch(B, 1)
        live.touch(C, 1)
        self.assertEqual(live.protected, {1, 2})
        live.touch(D, 1)
        self.assertEqual(live.admit(D, 1), (0, A))

    def test_slru_demotion_enters_probation_at_mru(self):
        live = Segmented(10)
        keys = [(0, idx) for idx in range(11)]
        for key in keys[:10]:
            live.touch(key, 1)
            live.admit(key, 1)
        for key in keys[:9]:
            live.touch(key, 1)
        self.assertEqual(live.protected, set(range(1, 9)))
        self.assertEqual(live.last[0], live.tick)
        live.touch(keys[10], 1)
        self.assertEqual(live.admit(keys[10], 1), (9, keys[9]))

    def test_lfu_uses_counts_then_recency_and_ages_nonresident_keys(self):
        live = AgedLFU(2)
        for key, weight in ((A, 4), (B, 2), (C, 1)):
            live.touch(key, weight)
            result = live.admit(key, weight)
        self.assertEqual(result, (1, B))
        for key in (C, C, C, C, D):
            live.touch(key, 1)
        self.assertEqual((live.tick, live.age_sweeps, live.seen[B], live.seen[C]), (8, 1, 1, 2))

    def test_gate_denies_equal_frequency_and_accepts_later_revisit(self):
        live = FrequencyGate(2)
        for key in (A, B):
            self.assertIsNone(live.touch(key, 1))
            self.assertIsNotNone(live.admit(key, 1))
        self.assertIsNone(live.touch(C, 1))
        self.assertIsNone(live.admit(C, 1))
        self.assertIsNone(live.touch(C, 1))
        self.assertEqual(live.admit(C, 1), (0, A))

    def test_replay_prefix_invariance(self):
        past = [[[(A, 3)], [(B, 1)], [(C, 2)]], [[(D, 1), (A, 1)]], [[(B, 1), (E, 1)]]]
        for tag, policy in POLICIES.items():
            with self.subTest(policy=tag):
                first = simulate(past, 3, {}, policy(2))
                more = simulate(past + [[[(F, 1), (A, 1)]]], 3, {}, policy(2))
                self.assertEqual(first.counts, more.counts[:len(past)])
                self.assertEqual(first.decode_layer_sources,
                                 more.decode_layer_sources[:len(first.decode_layer_sources)])

    def test_native_replay_parity_with_groups_and_thresholds(self):
        passes = [[[(A, 3)], [(B, 1)], [(C, 2)], [(E, 3)]],
                  [[(D, 1), (A, 1), (B, 1)]],
                  [[(F, 1), (E, 1), (B, 1)]],
                  [[(C, 1), (F, 1), (A, 1)]]]
        for threshold in (1, 2, 3):
            for slots in (1, 2, 4):
                with self.subTest(slots=slots, threshold=threshold):
                    args = (passes, 3, {C: 73})
                    pins = frozenset({E})
                    reference = replay(*args, slots, threshold, pins)
                    copy = simulate(*args, Scratch(slots, threshold), pins).counts
                    for measured, independent in zip(copy, reference, strict=True):
                        self.assertEqual({k: measured[k] for k in independent}, independent)


if __name__ == '__main__':
    main()
