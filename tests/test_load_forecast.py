"""Unit and integration tests for Germany electricity load forecasting package."""
import os
import re
import sys
import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from forecast import (
    asymmetric_dispatch_cost,
    diebold_mariano_test,
    engineer_load_features,
    evaluate_load_forecast,
    evaluate_weather_noise_sensitivity,
    pinball_loss,
    rolling_monthly_backtest,
)


def _make_synthetic_load_panel(start: str = "2020-01-01", periods: int = 24 * 152, seed: int = 42) -> pd.DataFrame:
    """Create a realistic hourly load + temperature panel spanning multiple calendar months."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start=start, periods=periods, freq="h", tz="UTC")
    hours = ts.hour.to_numpy(dtype=float)
    doy = ts.dayofyear.to_numpy(dtype=float)
    dow = ts.dayofweek.to_numpy(dtype=float)

    temp = 12.0 + 10.0 * np.sin(2.0 * np.pi * (doy - 110.0) / 365.25) + 3.0 * np.sin(2.0 * np.pi * (hours - 8.0) / 24.0)
    temp += rng.normal(0.0, 0.8, size=periods)

    hdh = np.maximum(0.0, 18.0 - temp)
    cdh = np.maximum(0.0, temp - 22.0)
    weekend_drop = np.where(dow >= 5, -6000.0, 0.0)
    load = (
        52000.0
        + 8000.0 * np.sin(2.0 * np.pi * (hours - 6.0) / 24.0)
        + weekend_drop
        + 350.0 * hdh
        + 250.0 * cdh
        + rng.normal(0.0, 400.0, size=periods)
    )
    return pd.DataFrame(
        {
            "utc_timestamp": ts,
            "load_actual": load,
            "load_tso_forecast": load + rng.normal(0.0, 700.0, size=periods),
            "temp_5city_mean": temp,
        }
    )


class TestLoadForecastMetrics(unittest.TestCase):
    def test_pinball_loss_median_equals_half_mae(self):
        y_t = np.array([100.0, 200.0])
        y_p = np.array([110.0, 190.0])
        self.assertAlmostEqual(pinball_loss(y_t, y_p, 0.5), 5.0, places=5)

    def test_asymmetric_cost_penalizes_underforecast_2x(self):
        c_under = asymmetric_dispatch_cost([100], [90], 60.0, 30.0)
        c_over = asymmetric_dispatch_cost([100], [110], 60.0, 30.0)
        self.assertAlmostEqual(c_under, 2.0 * c_over)

    def test_diebold_mariano_identifies_better_model(self):
        rng = np.random.default_rng(42)
        e_good = rng.normal(0, 100, size=1000)
        e_bad = rng.normal(0, 300, size=1000)
        res = diebold_mariano_test(e_good, e_bad, h=24)
        self.assertLess(res["dm_stat"], -5.0)
        self.assertLess(res["p_value"], 0.001)

    def test_evaluate_load_forecast_metrics(self):
        ts = pd.date_range("2020-05-01", periods=48, freq="h", tz="UTC")
        y_true = np.full(48, 50000.0)
        y_true[12] = 60000.0
        y_true[36] = 60000.0
        y_pred = y_true + 500.0
        df = pd.DataFrame({"utc_timestamp": ts, "load_actual": y_true, "pred": y_pred})
        res = evaluate_load_forecast(df, "pred")
        self.assertEqual(
            set(res.keys()),
            {"mae_mw", "rmse_mw", "mape_pct", "bias_mw", "peak_hour_mae_mw"},
        )
        self.assertAlmostEqual(res["mae_mw"], 500.0, places=1)
        self.assertAlmostEqual(res["rmse_mw"], 500.0, places=1)
        self.assertAlmostEqual(res["bias_mw"], 500.0, places=1)
        self.assertAlmostEqual(res["peak_hour_mae_mw"], 500.0, places=1)

    def test_engineer_load_features_safe_lags_and_horizon_guard(self):
        df = _make_synthetic_load_panel(start="2020-04-15", periods=24 * 50)
        df.loc[0, "temp_5city_mean"] = 10.0
        df.loc[1, "temp_5city_mean"] = 26.0

        with self.assertRaises(ValueError):
            engineer_load_features(df, horizon_hours=24)
        with self.assertRaises(ValueError):
            engineer_load_features(df, horizon_hours=47)

        feat = engineer_load_features(df, horizon_hours=48)

        expected_cols = {
            "hour",
            "dayofweek",
            "month",
            "is_weekend",
            "sin_24_1",
            "cos_24_1",
            "sin_24_2",
            "cos_24_2",
            "sin_168_1",
            "cos_168_1",
            "sin_yr_1",
            "cos_yr_1",
            "is_holiday",
            "is_bridge",
            "lag_48",
            "lag_168",
            "lag_336",
            "roll_4w_same_hr",
            "hdh",
            "cdh",
        }
        self.assertTrue(expected_cols.issubset(feat.columns))

        # Verify zero sub-48h target lag columns exist
        short_lag_cols = [
            c for c in feat.columns if re.match(r"^lag_([1-9]|[1-3]\d|4[0-7])$", c)
        ]
        self.assertEqual(short_lag_cols, [])

        # lag_48 must match load_actual shifted by 48 hours
        self.assertTrue(feat["lag_48"].iloc[:48].isna().all())
        self.assertAlmostEqual(feat["lag_48"].iloc[48], feat["load_actual"].iloc[0], places=6)

        # HDH and CDH checks
        self.assertAlmostEqual(feat["hdh"].iloc[0], 8.0, places=6)
        self.assertAlmostEqual(feat["cdh"].iloc[0], 0.0, places=6)
        self.assertAlmostEqual(feat["hdh"].iloc[1], 0.0, places=6)
        self.assertAlmostEqual(feat["cdh"].iloc[1], 4.0, places=6)

        # German national holiday (May 1) & bridge day (May 22, Friday after Ascension Day May 21, 2020)
        may1_mask = feat["utc_timestamp"].dt.date == pd.Timestamp("2020-05-01").date()
        self.assertTrue((feat.loc[may1_mask, "is_holiday"] == 1).all())
        may22_mask = feat["utc_timestamp"].dt.date == pd.Timestamp("2020-05-22").date()
        self.assertTrue((feat.loc[may22_mask, "is_bridge"] == 1).all())

    def test_rolling_monthly_backtest_temporal_order_and_intervals(self):
        df = _make_synthetic_load_panel(start="2020-01-01", periods=24 * 152, seed=7)
        pred_df, metrics = rolling_monthly_backtest(
            df,
            test_months=2,
            lgb_params={"n_estimators": 20, "num_leaves": 15, "verbose": -1},
        )
        self.assertGreater(len(pred_df), 0)
        self.assertEqual(metrics["n_folds"], 2)
        self.assertTrue(pred_df["utc_timestamp"].is_monotonic_increasing)
        for col in ("pred_stat", "pred_lgb", "pred_blend", "pred_q10", "pred_q90"):
            self.assertIn(col, pred_df.columns)
            self.assertFalse(pred_df[col].isna().any())

        expected_blend = 0.5 * pred_df["pred_stat"] + 0.5 * pred_df["pred_lgb"]
        np.testing.assert_allclose(pred_df["pred_blend"].to_numpy(), expected_blend.to_numpy(), rtol=1e-6)
        self.assertTrue((pred_df["pred_q10"] <= pred_df["pred_q90"]).all())

    def test_evaluate_weather_noise_sensitivity(self):
        rng = np.random.default_rng(123)
        temp = rng.uniform(0.0, 30.0, size=300)
        X_test = pd.DataFrame(
            {
                "temp_5city_mean": temp,
                "hdh": np.maximum(0.0, 18.0 - temp),
                "cdh": np.maximum(0.0, temp - 22.0),
            }
        )
        y_test = 50000.0 + 400.0 * X_test["hdh"].to_numpy() + 300.0 * X_test["cdh"].to_numpy()
        model = Ridge(alpha=1e-3).fit(X_test, y_test)

        res = evaluate_weather_noise_sensitivity(
            model, X_test, y_test, temp_col="temp_5city_mean", sigmas=(0.0, 1.5, 3.0), seed=42
        )
        self.assertEqual(set(res.keys()), {0.0, 1.5, 3.0})
        self.assertGreater(res[1.5], res[0.0])
        self.assertGreater(res[3.0], res[1.5])


if __name__ == "__main__":
    unittest.main()
