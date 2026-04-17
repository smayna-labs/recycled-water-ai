"""
tests/test_model.py — Unit tests for train.py and validate_dsrsd.py
Compatible with both pytest and stdlib unittest.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from train import (
    GBM_PARAMS, FEATURES, TARGET,
    engineer_features, split_data, train_model,
    evaluate, climate_scenario,
)
from validate_dsrsd import (
    build_dsrsd_dataframe, DSRSD_ACTUAL, DUBLIN_TEMPS, MONTHS,
)


def _make_sample_df(n=100):
    rng   = np.random.default_rng(42)
    years = ([2022] * 12 + [2023] * 12 + [2024] * 12 + [2025] * 12) * 2 + [2022] * 4
    months = (list(range(1, 13)) * 4) * 2 + [1, 2, 3, 4]
    n2    = len(years)
    return pd.DataFrame({
        "city":               ["CityA"] * (n2 // 2) + ["CityB"] * (n2 - n2 // 2),
        "year":               years[:n2],
        "month":              months[:n2],
        "avg_temp_F":         rng.uniform(45, 90, n2),
        "recycled_demand_MG": rng.uniform(10, 500, n2),
        "lag1_demand":        rng.uniform(10, 500, n2),
        "lag2_demand":        rng.uniform(10, 500, n2),
        "lag12_demand":       rng.uniform(10, 500, n2),
    }).iloc[:n]


class TestEngineerFeatures(unittest.TestCase):
    def setUp(self):
        self.df = _make_sample_df()

    def test_city_enc_added(self):
        df, _ = engineer_features(self.df)
        self.assertIn("city_enc", df.columns)

    def test_city_enc_integer(self):
        df, _ = engineer_features(self.df)
        self.assertTrue(np.issubdtype(df["city_enc"].dtype, np.integer))

    def test_original_columns_unchanged(self):
        orig_cols = set(self.df.columns)
        engineer_features(self.df)
        self.assertEqual(set(self.df.columns), orig_cols)


class TestSplitData(unittest.TestCase):
    def setUp(self):
        self.df, _ = engineer_features(_make_sample_df())

    def test_no_data_leakage(self):
        train, test = split_data(self.df)
        self.assertLess(train["year"].max(), test["year"].min())

    def test_test_is_max_year(self):
        train, test = split_data(self.df)
        self.assertEqual(test["year"].nunique(), 1)
        self.assertEqual(test["year"].iloc[0], self.df["year"].max())

    def test_no_index_overlap(self):
        train, test = split_data(self.df)
        self.assertEqual(len(set(train.index) & set(test.index)), 0)

    def test_train_plus_test_equals_full(self):
        train, test = split_data(self.df)
        self.assertEqual(len(train) + len(test), len(self.df))


class TestTrainModel(unittest.TestCase):
    def setUp(self):
        df, _             = engineer_features(_make_sample_df())
        self.train, self.test = split_data(df)
        self.gbm          = train_model(self.train)

    def test_correct_n_estimators(self):
        self.assertEqual(self.gbm.n_estimators, GBM_PARAMS["n_estimators"])

    def test_correct_random_state(self):
        self.assertEqual(self.gbm.random_state, GBM_PARAMS["random_state"])

    def test_predictions_finite(self):
        preds = self.gbm.predict(self.test[FEATURES])
        self.assertTrue(np.all(np.isfinite(preds)))

    def test_predictions_positive(self):
        preds = self.gbm.predict(self.test[FEATURES])
        # Model trained on positive demand; predictions should generally be > 0
        self.assertGreater(preds.mean(), 0)


class TestClimateScenario(unittest.TestCase):
    def setUp(self):
        df, _             = engineer_features(_make_sample_df())
        train, self.test  = split_data(df)
        self.gbm          = train_model(train)

    def test_original_data_not_mutated(self):
        orig = self.test["avg_temp_F"].copy()
        climate_scenario(self.gbm, self.test)
        pd.testing.assert_series_equal(self.test["avg_temp_F"], orig)

    def test_returns_array_same_length(self):
        warm = climate_scenario(self.gbm, self.test)
        self.assertEqual(len(warm), len(self.test))

    def test_warm_preds_are_finite(self):
        warm = climate_scenario(self.gbm, self.test)
        self.assertTrue(np.all(np.isfinite(warm)))


class TestDSRSDDataframe(unittest.TestCase):
    def setUp(self):
        self.df = build_dsrsd_dataframe()

    def test_twelve_months(self):
        self.assertEqual(len(self.df), 12)

    def test_all_months_present(self):
        self.assertEqual(sorted(self.df["month"].tolist()), list(range(1, 13)))

    def test_no_negative_demand(self):
        self.assertTrue((self.df["actual_MG"] > 0).all())

    def test_annual_total_correct(self):
        expected = sum(DSRSD_ACTUAL.values())
        self.assertAlmostEqual(self.df["actual_MG"].sum(), expected, places=1)

    def test_temps_in_range(self):
        self.assertGreater(self.df["avg_temp_F"].min(), 40)
        self.assertLess(self.df["avg_temp_F"].max(), 80)

    def test_lag_columns_exist(self):
        for col in ["lag1_demand", "lag2_demand", "lag12_demand"]:
            self.assertIn(col, self.df.columns)

    def test_valid_months_after_dropping_nan(self):
        df_valid = self.df.dropna(subset=["lag1_demand", "lag2_demand"])
        self.assertEqual(len(df_valid), 10)

    def test_months_list_length(self):
        self.assertEqual(len(MONTHS), 12)

    def test_all_temps_defined(self):
        for m in range(1, 13):
            self.assertIn(m, DUBLIN_TEMPS)
            self.assertGreater(DUBLIN_TEMPS[m], 40)
            self.assertLess(DUBLIN_TEMPS[m], 80)


if __name__ == "__main__":
    unittest.main()
