import unittest
from fractions import Fraction as F

from voxwm.core import (
    aliasing_pairs, cache_census, delta_breakeven_edits, drift_after_steps,
    dynamic_lag_iou, edit_conflict_census, edit_retention_census, flicker_prob,
    gate_census, gate_rates, independent_match_prob, lru_retention,
    plugin_iou, expected_retention_random_excursion, regen_retention,
    revisit_breakeven, revisit_mismatch, seam_match_prob,
    simulate_cache, sparse_breakeven_density, stateful_drift, storage_bits,
)


class TestExcursion(unittest.TestCase):
    def test_lru_cliff(self):
        self.assertEqual(lru_retention(4, 3), 1)
        self.assertEqual(lru_retention(4, 4), 0)
        self.assertEqual(lru_retention(16, 15), 1)
        self.assertEqual(lru_retention(16, 16), 0)

    def test_regen_loses_edit(self):
        self.assertEqual(regen_retention(False), 0)
        self.assertEqual(regen_retention(True), 1)

    def test_random_excursion_short_always_kept(self):
        # length < capacity => distinct < capacity surely
        self.assertEqual(expected_retention_random_excursion(4, 32, 3), 1)
        self.assertEqual(expected_retention_random_excursion(16, 32, 12), 1)

    def test_random_excursion_cliff(self):
        r20 = expected_retention_random_excursion(16, 32, 20)
        r24 = expected_retention_random_excursion(16, 32, 24)
        self.assertGreater(r20, F(3, 5))
        self.assertLess(r24, F(1, 5))

    def test_retention_census_decays(self):
        c = edit_retention_census()
        self.assertEqual(c[0], 1)
        self.assertEqual(c[1], 1)
        self.assertEqual(c[2], F(1, 3))
        self.assertLess(c[8], F(1, 100))


class TestCaches(unittest.TestCase):
    def test_belady_dominates(self):
        seq = (0, 1, 2, 0, 1, 2, 0, 1)
        self.assertGreaterEqual(simulate_cache(seq, 2, "belady")[0],
                                simulate_cache(seq, 2, "lru")[0])

    def test_census_means_equal_but_belady_ahead(self):
        c = cache_census()
        self.assertEqual(c["count"], 65536)
        self.assertEqual(c["hit_rate"]["lru"], c["hit_rate"]["fifo"])
        self.assertEqual(c["hit_rate"]["lru"], c["hit_rate"]["lfu"])
        self.assertGreater(c["hit_rate"]["belady"], c["hit_rate"]["lru"])
        self.assertGreater(c["lru_below_belady_share"], F(1, 2))

    def test_capacity_one_all_equal(self):
        c = cache_census(4, 6, 1)
        self.assertEqual(c["hit_rate"]["lru"], c["hit_rate"]["belady"])


class TestGate(unittest.TestCase):
    def test_rates(self):
        self.assertEqual(gate_rates(0), (F(1), F(1)))
        self.assertEqual(gate_rates(4), (F(0), F(0)))
        self.assertEqual(gate_rates(2), (F(1, 5), F(4, 5)))

    def test_iou_optimum_interior(self):
        ious = [plugin_iou(t) for t in range(5)]
        self.assertEqual(max(range(5), key=lambda t: ious[t]), 2)
        self.assertEqual(plugin_iou(0), F(1, 5))  # evolve-all = dynamic share

    def test_accuracy_optimum_differs(self):
        accs = {}
        for t in range(5):
            fe, te = gate_rates(t)
            accs[t] = (80 * (1 - fe) + 20 * te) / 100
        self.assertEqual(max(accs, key=accs.get), 3)
        self.assertNotEqual(max(accs, key=accs.get), 2)

    def test_gate_census(self):
        g = gate_census()
        self.assertEqual(g["total"], 225)
        self.assertEqual(g["iou_opt_ne_acc_opt_share"], F(11, 15))
        self.assertEqual(g["no_threshold_beats_trivial_share"], F(7, 15))


class TestDrift(unittest.TestCase):
    def test_drift_limits(self):
        self.assertEqual(drift_after_steps(F(0), 10), 0)
        self.assertEqual(drift_after_steps(F(1, 2), 1), F(1, 2))
        self.assertLess(abs(drift_after_steps(F(1, 100), 200) - F(1, 2)),
                        F(1, 100))

    def test_drift_monotone(self):
        vals = [drift_after_steps(F(1, 20), t) for t in (1, 5, 10, 50)]
        self.assertEqual(vals, sorted(vals))

    def test_dynamic_lag(self):
        self.assertEqual(dynamic_lag_iou(F(4, 5), 1), F(4, 5))
        self.assertEqual(dynamic_lag_iou(F(4, 5), 5), F(1024, 3125))
        self.assertLess(dynamic_lag_iou(F(4, 5), 50), F(1, 1000))

    def test_correct_dynamics_penalised_vs_frozen(self):
        fe, _ = gate_rates(3)
        correct = revisit_mismatch(80, 20, 0, fe, 10, True)
        frozen = revisit_mismatch(80, 20, 0, fe, 10, False)
        self.assertEqual(correct - frozen, F(1, 5))


class TestSeamAliasingRenderer(unittest.TestCase):
    def test_independent_match(self):
        self.assertEqual(
            independent_match_prob([F(1, 2), F(3, 10), F(1, 5)]), F(19, 50))

    def test_seam_decays_with_border(self):
        self.assertGreater(seam_match_prob(4, F(19, 20)),
                           seam_match_prob(32, F(19, 20)))
        self.assertLess(seam_match_prob(16, F(19, 50)), F(1, 10000))

    def test_aliasing(self):
        self.assertEqual(aliasing_pairs(8, 8), 0)
        self.assertGreater(aliasing_pairs(256, 16), aliasing_pairs(256, 64))

    def test_flicker_vs_drift(self):
        self.assertEqual(flicker_prob(F(1, 10)), F(9, 50))
        # stateless flicker is bounded; stateful error tends to 1/2
        self.assertGreater(stateful_drift(F(1, 10), 50), F(49, 100))
        self.assertLess(flicker_prob(F(1, 100)), F(1, 50))


class TestStorageConflicts(unittest.TestCase):
    def test_storage(self):
        s = storage_bits(1000, 4096, 4, 5000, 32, 16)
        self.assertLess(s["edit_delta"], s["cache"])
        self.assertLess(s["cache"], s["dense_map"])
        self.assertEqual(delta_breakeven_edits(1000, 4096, 4, 32), 512000)

    def test_breakevens(self):
        self.assertEqual(sparse_breakeven_density(4, 20), F(1, 5))
        self.assertEqual(revisit_breakeven(1, 100), F(1, 100))

    def test_edit_conflicts(self):
        c = edit_conflict_census()
        self.assertEqual(c["last_writer"], F(1, 3))
        self.assertEqual(c["user_priority"], 1)
        self.assertEqual(c["gate_priority"], F(1, 2))


if __name__ == "__main__":
    unittest.main()
