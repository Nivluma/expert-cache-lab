"""Policy tests. A lane is a sequence of exact co-staged demand groups."""
from dataclasses import replace
import unittest

from expert_cache import EXPERT, IN_ROW, OUT_ROW, Local, Policy, Remote, Replay, source_bytes
from analyze import Rates


class Demand:
    prompt = (1, 2, 3)

    def __init__(self, *lanes):
        self.lanes = lanes

    def schedule(self):
        yield from self.lanes


def layer(*groups):
    return [[[(key, 1) for key in keys] for keys in groups]]


class CacheTests(unittest.TestCase):
    def test_equal_tick_ties_match_slots_not_key_order(self):
        local = Local(2)
        local.put(99, 10)
        local.put(10, 10)
        self.assertEqual(local.put(14, 11), 99)
        self.assertEqual(local.put(15, 12), 10)

    def test_load_all_exact_hits_before_writing_a_group(self):
        # The new B appears before resident A. B must not evict A before the
        # second member of this already-routed group is loaded.
        demand = Demand(layer((1,)), layer((2, 1)))
        run = Replay(Policy("local", local_slots=1), {}).run(demand)
        visible = run.steps[1]
        self.assertEqual(visible["source_first"], EXPERT)
        self.assertEqual(visible["local_read"], 1)
        self.assertEqual(visible["local_evict"], 1)

    def test_first_remote_execution_uses_shipment_buffer_then_ssd(self):
        policy = Policy("pool", local_slots=1, remote_slots=2, placement="pool")
        run = Replay(policy, {}).run(Demand(layer((1,)), layer((2,)), layer((2,))))
        first, later = run.steps[1:]
        self.assertEqual((first["direct"], first["remote_write"], first["remote_read"]), (1, 1, 0))
        self.assertEqual((first["direct_first_source"], first["eval_calls"], first["act_frames"]), (1, 1, 2))
        self.assertEqual((later["direct"], later["remote_write"], later["remote_read"]), (0, 0, 1))
        self.assertEqual(source_bytes(later), 10_240)

    def test_eviction_spills_old_native_bytes_then_remote_hit(self):
        policy = Policy("spill", local_slots=1, remote_slots=2, placement="spill")
        run = Replay(policy, {}).run(Demand(layer((1,)), layer((2,)), layer((1,))))
        spill, hit = run.steps[1:]
        self.assertEqual((spill["local_write"], spill["spill_read"], spill["spill"]), (1, 1, 1))
        self.assertEqual((spill["eval_calls"], spill["direct"], spill["remote_read"]), (0, 0, 0))
        self.assertEqual((hit["remote_read"], hit["source_repeat"], hit["local_write"]), (1, 0, 0))

    def test_protected_hot_remote_entry_survives_scan(self):
        remote = Remote(4, protected=True)
        for key in range(4):
            remote.put(key, key)
        self.assertTrue(remote.touch(0, 4))
        self.assertTrue(remote.touch(1, 5))
        for key in range(4, 20):
            self.assertEqual(remote.put(key, key + 4), (True, True))
        self.assertIn(0, remote)
        self.assertIn(1, remote)
        self.assertEqual(remote.unused(), 2)
        self.assertEqual(len(remote), 4)
        remote.touch(19, 30)
        remote.touch(18, 31)
        self.assertNotIn(0, remote.protected)
        self.assertIn(0, remote.probation)

    def test_once_guard_and_request_and_layer_budgets(self):
        stripe = Policy("stripe", local_slots=1, remote_slots=1, placement="stripe",
                        once_per_request=True, max_ship=4, max_ship_layer=1)
        demand = Demand(layer((2,), (4,)), layer((6,)), layer((2,)), layer((8,)), layer((10,)), layer((12,)))
        run = Replay(stripe, {}).run(demand)
        self.assertEqual(run.steps[0]["direct"], 1)  # layer quota sends key 2, not 4
        self.assertEqual(run.steps[2]["direct"], 0)  # once per key
        self.assertEqual(sum(row["direct"] for row in run.steps), 4)
        self.assertEqual(run.steps[-1]["direct"], 0)  # request quota
        self.assertEqual(run.same_key_reships, 0)
        self.assertEqual(run.remote_live, 1)
        without_guard = Replay(replace(stripe, once_per_request=False), {}).run(demand)
        self.assertEqual(without_guard.steps[2]["direct"], 1)
        self.assertEqual(without_guard.same_key_reships, 1)

    def test_seed_and_partial_keep_exact_routing_and_single_owner(self):
        policy = Policy("hybrid", local_slots=1, remote_slots=1, placement="pool", pins=frozenset({2}))
        run = Replay(policy, {1: 1024}).run(Demand(layer((1, 2, 3, 4)), layer((2, 4))))
        prompt = run.steps[0]
        self.assertEqual((prompt["base_bytes"], prompt["source_partial"]), (1024, EXPERT - 1024))
        self.assertEqual((prompt["static_hit"], prompt["remote_write"], prompt["local_write"]), (1, 1, 1))
        self.assertEqual((run.steps[1]["remote_read"], run.steps[1]["misses"]), (2, 0))

    def test_prompt_union_multiplicity_is_one_physical_visit(self):
        prefill = [[[(2, 3)]]]
        stripe = Policy("stripe", local_slots=1, remote_slots=1, placement="stripe")
        eager = Replay(stripe, {}).run(Demand(prefill))
        row = eager.steps[0]
        self.assertEqual((row["direct"], row["eval_calls"], row["eval_rows"], row["act_frames"]), (1, 1, 3, 4))
        self.assertEqual((IN_ROW + OUT_ROW) * row["eval_rows"], 122_892)
        gated = Replay(replace(stripe, min_visits=2), {}).run(Demand(prefill, layer((3,)), layer((2,))))
        self.assertEqual((gated.steps[0]["direct"], gated.steps[2]["direct"]), (0, 1))

    def test_decode_only_preserves_cold_prefill_but_uses_persistent_hit(self):
        policy = Policy("decode-only", local_slots=1, remote_slots=1,
                        placement="pool", prompt_ship=False)
        demand = Demand(layer((1,), (2,)), layer((3,)))
        engine = Replay(policy, {})
        cold = engine.run(demand)
        warm = engine.run(Demand(layer((3,))), retain_remote=True)
        self.assertEqual((cold.steps[0]["direct"], cold.steps[1]["direct"]), (0, 1))
        self.assertEqual(warm.retained_remote, 1)
        self.assertEqual((warm.steps[0]["remote_read"], warm.steps[0]["direct"]), (1, 0))
        self.assertEqual(engine.run(Demand(layer((3,)))).steps[0]["misses"], 1)

    def test_first_demand_only_floor_for_no_eviction(self):
        same = layer((1,))
        run = Replay(Policy("wide", local_slots=3), {}).run(Demand(same, same, same))
        self.assertEqual(sum(r["source_first"] for r in run.steps), EXPERT)
        self.assertEqual(sum(r["source_repeat"] for r in run.steps), 0)
        self.assertEqual(sum(r["local_read"] for r in run.steps), 2)

    def test_service_charges_both_nodes_and_ignores_moved_compute_by_default(self):
        policy = Policy("pool", local_slots=1, remote_slots=1, placement="pool")
        demand = Demand(layer((1,)), layer((2,)), layer((2,)))
        rows = Replay(policy, {}).run(demand).steps
        rates = Rates(.359, 1.5, 2.4, 1.25, 2.4, 4.6, 3.5, 0.0, 0.0)
        _, local, remote, link, serial, max_s = rates.service(rows[1])
        self.assertEqual(local, 0)
        self.assertGreater(remote, 0)
        self.assertGreater(link, 0)
        self.assertGreater(serial, max_s)
        self.assertGreater(rates.service(rows[2])[2], remote)


if __name__ == "__main__":
    unittest.main(verbosity=2)
