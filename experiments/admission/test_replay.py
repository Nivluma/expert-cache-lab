import unittest

from replay import (
    EXPERT, GIB, POLICIES, RECORD, ROOT, ColdTier, Trace, check_frozen,
    load, ordered_keys, paris_inventory, replay, service_cost, summarize,
)


def synthetic(positions, prompt=1):
    return Trace((0,) * prompt, positions, [], [], [], "")


class InventoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paris = load(ROOT / "logs/paris-cache.log")
        cls.code = load(ROOT / "logs/code-overlap.log")
        cls.inventory = paris_inventory(cls.paris)

    def test_paris_first_fit_and_partial_slices(self):
        base = self.inventory.payload
        partials = {key: value for key, value in base.items() if value != EXPERT}
        self.assertEqual(self.inventory.dense_payload, 8_522_859_968)
        self.assertEqual(len(base) - len(partials), 917)
        self.assertEqual(partials, {(26, 144): 5_971_968, (27, 101): 73_728, (27, 326): 73_728})
        self.assertEqual({key: self.inventory.slices[key] for key in partials},
                         {(26, 144): 0b10000001, (27, 101): 0b10000000, (27, 326): 0b10000000})

    def test_paris_per_output_replay_reconciles_telemetry(self):
        rows = replay(self.paris, ColdTier("none", 0), self.inventory.payload, filling=True)
        for i, output in enumerate(self.paris.outputs):
            end = len(self.paris.prompt) + i
            total = summarize(rows[:end])
            self.assertEqual(total["base_read_bytes"], output["local_expert_hit_bytes"])
            if end >= len(self.paris.routes) - 1:
                self.assertEqual(total["base_fill_bytes"] + self.inventory.dense_payload,
                                 output["written"])
            self.assertEqual(total["source_bytes"],
                             output["cumulative_expert_bytes"] - output["local_expert_hit_bytes"])
        self.assertEqual(sum(row.base_fill_bytes for row in rows), 17_246_306_304)
        self.assertEqual(sum(row.source_bytes for row in rows), 17_973_411_840)

    def test_code_baseline_and_duplicate(self):
        duplicate = load(ROOT / "logs/code-peer.log")
        self.assertEqual(self.code.route_lines, duplicate.route_lines)
        self.assertEqual(self.code.prompt, duplicate.prompt)
        self.assertEqual(len(self.code.routes), 15)
        self.assertEqual(len(ordered_keys(self.code.routes)), 1437)
        check_frozen(self.code, self.inventory.payload)
        check_frozen(duplicate, self.inventory.payload)
        rows = replay(self.code, ColdTier("none", 0), self.inventory.payload)
        self.assertEqual(sum(row.base_read_bytes for row in rows), 12_220_416_000)
        self.assertEqual(sum(row.source_bytes for row in rows), 55_461_888_000)

    def test_code_repeat_policy_regression(self):
        slots = 8 * GIB // RECORD
        rows = replay(self.code, ColdTier("repeat_lru", slots), self.inventory.payload)
        decode = summarize(rows[len(self.code.prompt):])
        self.assertEqual((decode["new_tier_hits"], decode["admissions"], decode["evictions"]),
                         (1054, 399, 81))
        self.assertEqual(decode["source_avoided_bytes"], 1_054 * EXPERT)
        self.assertEqual(decode["new_tier_write_bytes"], 399 * RECORD)
        self.assertEqual(rows[0].source_avoided_bytes, 0)
        self.assertEqual(rows[0].new_tier_write_bytes, 0)

    def test_chronology_does_not_expose_suffix(self):
        trace = self.code
        for policy in POLICIES:
            with self.subTest(policy=policy):
                for delay in (0, 1):
                    prefix = synthetic(trace.routes[:7], prompt=len(trace.prompt))
                    whole = replay(trace, ColdTier(policy, 456, delay), self.inventory.payload)
                    partial = replay(prefix, ColdTier(policy, 456, delay), self.inventory.payload)
                    self.assertEqual(partial, whole[:7])


class PolicyTests(unittest.TestCase):
    def test_partial_hits_charge_full_record_but_save_only_cold_slices(self):
        a, b = (0, 5), (0, 6)
        cached = 73_728
        rows = replay(synthetic([[(a, b)]] * 3), ColdTier("repeat_lru", 1),
                      {a: cached, b: EXPERT})
        self.assertEqual([r.new_tier_write_bytes for r in rows], [0, RECORD, 0])
        self.assertEqual([r.source_bytes for r in rows], [EXPERT - cached, EXPERT - cached, 0])
        self.assertEqual([r.base_read_bytes for r in rows], [EXPERT + cached, EXPERT + cached, EXPERT])
        self.assertEqual(rows[2].new_tier_read_bytes, RECORD)
        self.assertEqual(rows[2].source_avoided_bytes, EXPERT - cached)
        self.assertEqual(rows[2].new_tier_occupied_bytes, RECORD)

    def test_delay_charges_writes_without_early_hits_or_duplicate_write(self):
        a = (0, 0)
        rows = replay(synthetic([[(a,)]] * 4), ColdTier("repeat_lru", 1, delay=1), {})
        self.assertEqual([r.admissions for r in rows], [0, 1, 0, 0])
        self.assertEqual([r.new_tier_hits for r in rows], [0, 0, 0, 1])

    def test_fixed_layer_partition_and_hit_first(self):
        a, b, c, d = (0, 0), (1, 0), (0, 1), (0, 2)
        groups = [[(a,), (b,)], [(c, a), (b,)], [(d,), (b,)]]
        rows = replay(synthetic(groups), ColdTier("layer_lru", 40), {})
        self.assertEqual([row.new_tier_hits for row in rows], [0, 2, 1])
        self.assertEqual([row.evictions for row in rows], [0, 1, 1])
        self.assertEqual([row.new_tier_occupied_bytes for row in rows], [2 * RECORD] * 3)

    def test_earlier_demands_age_out(self):
        a = (0, 0)
        positions = [[(a,)]] + [[] for _ in range(8)] + [[(a,)]] * 3
        rows = replay(synthetic(positions), ColdTier("repeat_lru", 2), {})
        self.assertEqual([r.admissions for r in rows[-3:]], [0, 1, 0])
        self.assertEqual([r.new_tier_hits for r in rows[-3:]], [0, 0, 1])
        tier = ColdTier("aged_lfu", 2)
        for _ in range(3):
            tier.next_position()
            tier.demand(a, tier.hit(a), False)
        tier.next_position()
        self.assertEqual(tier.scores[a], 3)
        tier.next_position()
        self.assertEqual(tier.scores[a], 1)

    def test_prefill_bypass_can_learn_without_writing(self):
        a = (0, 0)
        rows = replay(synthetic([[(a,)]] * 4, prompt=2), ColdTier("repeat_decode", 1), {})
        self.assertEqual([row.admissions for row in rows], [0, 0, 1, 0])
        self.assertEqual([row.new_tier_hits for row in rows], [0, 0, 0, 1])

    def test_service_cost_includes_both_link_directions(self):
        a = (0, 0)
        rows = replay(synthetic([[(a,)]] * 2), ColdTier("lru", 1), {})
        cost = service_cost(summarize(rows), (0.5, 1.0, 1.0, 1.0))
        self.assertAlmostEqual(cost["payload_link_service_s"], 2 * EXPERT / 1e9)
        self.assertAlmostEqual(cost["serial_service_delta_s"], -2 * RECORD / 1e9)


if __name__ == "__main__":
    unittest.main()
