"""
tests/test_optimize.py — Unit tests for optimize.py
Compatible with both pytest and stdlib unittest.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from optimize import (
    SECTOR_SHARES, SECTOR_PRIORITY,
    compute_sector_demands, optimize_allocation,
)


class TestSectorConfig(unittest.TestCase):
    def test_shares_sum_to_one(self):
        self.assertAlmostEqual(sum(SECTOR_SHARES.values()), 1.0, places=9)

    def test_all_sectors_have_priority(self):
        self.assertEqual(set(SECTOR_PRIORITY.keys()), set(SECTOR_SHARES.keys()))

    def test_priorities_positive(self):
        self.assertTrue(all(v > 0 for v in SECTOR_PRIORITY.values()))

    def test_four_sectors(self):
        self.assertEqual(len(SECTOR_SHARES), 4)


class TestComputeSectorDemands(unittest.TestCase):
    def test_total_matches_input(self):
        d = compute_sector_demands(1000.0)
        self.assertAlmostEqual(sum(d.values()), 1000.0, places=5)

    def test_agriculture_largest(self):
        d = compute_sector_demands(1000.0)
        self.assertEqual(d["Agriculture"], max(d.values()))

    def test_landscaping_smallest(self):
        d = compute_sector_demands(1000.0)
        self.assertEqual(d["Landscaping"], min(d.values()))

    def test_zero_demand(self):
        d = compute_sector_demands(0.0)
        self.assertTrue(all(v == 0.0 for v in d.values()))


class TestOptimizeAllocation(unittest.TestCase):
    def _demands(self, total=1000.0):
        return compute_sector_demands(total)

    def test_total_within_supply(self):
        allocs = optimize_allocation(self._demands(), 0.80)
        self.assertLessEqual(sum(allocs.values()), 1000.0 * 0.80 + 1e-4)

    def test_no_sector_exceeds_demand(self):
        demands = self._demands()
        allocs  = optimize_allocation(demands, 0.80)
        for sector, demand in demands.items():
            self.assertLessEqual(allocs[sector], demand + 1e-4)

    def test_all_sectors_present(self):
        demands = self._demands()
        allocs  = optimize_allocation(demands, 0.80)
        self.assertEqual(set(allocs.keys()), set(demands.keys()))

    def test_high_priority_sectors_fully_met_at_80pct(self):
        """Agri (40%) + Residential (30%) = 70% < 80% supply → both fully met."""
        demands = self._demands()
        allocs  = optimize_allocation(demands, 0.80)
        self.assertAlmostEqual(allocs["Agriculture"], demands["Agriculture"], delta=1.0)
        self.assertAlmostEqual(allocs["Residential"], demands["Residential"], delta=1.0)

    def test_landscaping_cut_before_higher_sectors(self):
        demands  = self._demands()
        allocs   = optimize_allocation(demands, 0.70)
        coverage = {s: allocs[s] / demands[s] for s in demands}
        self.assertLessEqual(coverage["Landscaping"], coverage["Agriculture"])
        self.assertLessEqual(coverage["Landscaping"], coverage["Residential"])

    def test_full_supply_meets_all_demand(self):
        demands = self._demands(500.0)
        allocs  = optimize_allocation(demands, 1.0)
        for sector in demands:
            self.assertAlmostEqual(allocs[sector], demands[sector], delta=1.0)

    def test_allocations_non_negative(self):
        allocs = optimize_allocation(self._demands(), 0.50)
        self.assertTrue(all(v >= 0 for v in allocs.values()))


if __name__ == "__main__":
    unittest.main()
