"""Leakage-safe feature engineering, rolling monthly backtesting, and weather noise sensitivity."""
from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from forecast.metrics import (
    asymmetric_dispatch_cost,
    diebold_mariano_test,
    evaluate_load_forecast,
    pinball_loss,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
TEST_FORECASTS_PATH = DATA_DIR / "germany_load_test_forecasts.parquet"


def _easter_sunday(year: int) -> date:
    """Anonymous Gregorian Easter algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _german_national_holidays(years: Iterable[int]) -> set[date]:
    """Return German nationwide public holidays using `holidays` if available, else exact calendar rules."""
    year_list = sorted({int(y) for y in years})
    try:
        import holidays  # type: ignore

        de_hols = holidays.country_holidays("DE", years=year_list)
        return set(de_hols.keys())
    except ImportError:
        hols: set[date] = set()
        for yr in year_list:
            easter = _easter_sunday(yr)
            hols.update(
                {
                    date(yr, 1, 1),          # Neujahr
                    easter - timedelta(days=2),   # Karfreitag
                    easter + timedelta(days=1),   # Ostermontag
                    date(yr, 5, 1),          # Tag der Arbeit
                    easter + timedelta(days=39),  # Christi Himmelfahrt
                    easter + timedelta(days=50),  # Pfingstmontag
                    date(yr, 10, 3),         # Tag der Deutschen Einheit
                    date(yr, 12, 25),        # 1. Weihnachtstag
                    date(yr, 12, 26),        # 2. Weihnachtstag
                }
            )
        return hols


def engineer_load_features(df: pd.DataFrame, horizon_hours: int = 48) -> pd.DataFrame:
    """Build leakage-safe day-ahead features respecting the D-1 12:00 UTC gate closure.

    Requires ``horizon_hours >= 48`` so no target lag shorter than 48 hours is ever used.
    """
    if horizon_hours < 48:
        raise ValueError(
            f"horizon_hours={horizon_hours} violates D-1 12:00 UTC cutoff; horizon_hours must be >= 48."
        )
    if "utc_timestamp" not in df.columns:
        raise KeyError("Input DataFrame must contain a 'utc_timestamp' column.")

    out = df.copy()
    out["utc_timestamp"] = pd.to_datetime(out["utc_timestamp"], utc=True)
    out = out.sort_values("utc_timestamp").reset_index(drop=True)

    ts = out["utc_timestamp"]
    out["hour"] = ts.dt.hour.astype(int)
    out["dayofweek"] = ts.dt.dayofweek.astype(int)
    out["month"] = ts.dt.month.astype(int)
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)

    # Fourier harmonics for daily (24h, 12h), weekly (168h), and annual (365.25d) cycles
    hour_of_day = out["hour"].to_numpy(dtype=float)
    week_hour = (out["dayofweek"] * 24 + out["hour"]).to_numpy(dtype=float)
    day_of_year = (ts.dt.dayofyear - 1 + hour_of_day / 24.0).to_numpy(dtype=float)

    out["sin_24_1"] = np.sin(2.0 * np.pi * hour_of_day / 24.0)
    out["cos_24_1"] = np.cos(2.0 * np.pi * hour_of_day / 24.0)
    out["sin_24_2"] = np.sin(4.0 * np.pi * hour_of_day / 24.0)
    out["cos_24_2"] = np.cos(4.0 * np.pi * hour_of_day / 24.0)
    out["sin_168_1"] = np.sin(2.0 * np.pi * week_hour / 168.0)
    out["cos_168_1"] = np.cos(2.0 * np.pi * week_hour / 168.0)
    out["sin_yr_1"] = np.sin(2.0 * np.pi * day_of_year / 365.25)
    out["cos_yr_1"] = np.cos(2.0 * np.pi * day_of_year / 365.25)

    # German national holidays and Brückentage (bridge days)
    years = set(ts.dt.year.unique()) | {int(ts.dt.year.min()) - 1, int(ts.dt.year.max()) + 1}
    de_holidays = _german_national_holidays(years)
    dates = ts.dt.date
    is_hol = dates.isin(de_holidays)
    prev_is_hol = dates.map(lambda d: (d - timedelta(days=1)) in de_holidays)
    next_is_hol = dates.map(lambda d: (d + timedelta(days=1)) in de_holidays)
    is_bridge = (~is_hol) & (out["is_weekend"] == 0) & (
        ((out["dayofweek"] == 4) & prev_is_hol) | ((out["dayofweek"] == 0) & next_is_hol)
    )
    out["is_holiday"] = is_hol.astype(int)
    out["is_bridge"] = is_bridge.astype(int)

    # Safe load lags strictly >= horizon_hours (>= 48h)
    if "load_actual" in out.columns:
        base_lag = max(48, int(horizon_hours))
        out["lag_48"] = out["load_actual"].shift(base_lag)
        out["lag_168"] = out["load_actual"].shift(max(168, base_lag))
        out["lag_336"] = out["load_actual"].shift(max(336, base_lag))
        same_hr_lags = pd.concat(
            [out["load_actual"].shift(max(k * 168, base_lag)) for k in (1, 2, 3, 4)],
            axis=1,
        )
        out["roll_4w_same_hr"] = same_hr_lags.mean(axis=1)

    # Heating / Cooling Degree Hours from 5-city temperature
    if "temp_5city_mean" in out.columns:
        temp = pd.to_numeric(out["temp_5city_mean"], errors="coerce")
        out["temp_5city_mean"] = temp
        out["hdh"] = np.maximum(0.0, 18.0 - temp)
        out["cdh"] = np.maximum(0.0, temp - 22.0)

    return out


def _select_feature_columns(df: pd.DataFrame) -> list[str]:
    candidate_cols = [
        "hour",
        "dayofweek",
        "month",
        "is_weekend",
        "is_holiday",
        "is_bridge",
        "sin_24_1",
        "cos_24_1",
        "sin_24_2",
        "cos_24_2",
        "sin_168_1",
        "cos_168_1",
        "sin_yr_1",
        "cos_yr_1",
        "lag_48",
        "lag_168",
        "lag_336",
        "roll_4w_same_hr",
        "temp_5city_mean",
        "hdh",
        "cdh",
    ]
    return [c for c in candidate_cols if c in df.columns]


def rolling_monthly_backtest(
    df: pd.DataFrame,
    test_months: int = 12,
    lgb_params: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Run expanding chronological monthly rolling-origin backtest with Ridge + LightGBM + q10/q90."""
    required_engineered = {"sin_24_1", "lag_48", "is_holiday", "is_bridge"}
    work = df.copy()
    if not required_engineered.issubset(work.columns):
        work = engineer_load_features(work, horizon_hours=48)
    else:
        work["utc_timestamp"] = pd.to_datetime(work["utc_timestamp"], utc=True)
        work = work.sort_values("utc_timestamp").reset_index(drop=True)

    if "load_actual" not in work.columns:
        raise KeyError("DataFrame must contain 'load_actual' for rolling_monthly_backtest.")

    work = work.dropna(subset=["load_actual", "lag_48"]).reset_index(drop=True)
    feature_cols = _select_feature_columns(work)

    # Period("M") on tz-naive UTC timestamps avoids timezone-drop warnings
    ts_naive = work["utc_timestamp"].dt.tz_convert("UTC").dt.tz_localize(None)
    work["_ym"] = ts_naive.dt.to_period("M")
    unique_months = sorted(work["_ym"].unique())
    if len(unique_months) < 2:
        raise ValueError("Need at least 2 distinct calendar months with valid lag_48 history for backtesting.")

    n_eval_months = min(int(test_months), len(unique_months) - 1)
    eval_months = unique_months[-n_eval_months:]

    default_lgb = {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    if lgb_params:
        default_lgb.update(lgb_params)

    fold_frames: list[pd.DataFrame] = []
    for month_period in eval_months:
        train_df = work[work["_ym"] < month_period]
        test_df = work[work["_ym"] == month_period]
        if train_df.empty or test_df.empty:
            continue
        if train_df["utc_timestamp"].max() >= test_df["utc_timestamp"].min():
            raise AssertionError("Temporal leakage detected: training timestamps overlap test fold.")

        X_train = train_df[feature_cols]
        y_train = train_df["load_actual"].to_numpy(dtype=float)
        X_test = test_df[feature_cols]

        stat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=10.0)),
            ]
        )
        stat_pipe.fit(X_train, y_train)
        pred_stat = stat_pipe.predict(X_test)

        point_model = lgb.LGBMRegressor(**default_lgb)
        point_model.fit(X_train, y_train)
        pred_lgb = point_model.predict(X_test)

        q10_params = {**default_lgb, "objective": "quantile", "alpha": 0.10}
        q90_params = {**default_lgb, "objective": "quantile", "alpha": 0.90}
        q10_model = lgb.LGBMRegressor(**q10_params)
        q90_model = lgb.LGBMRegressor(**q90_params)
        q10_model.fit(X_train, y_train)
        q90_model.fit(X_train, y_train)

        raw_q10 = q10_model.predict(X_test)
        raw_q90 = q90_model.predict(X_test)
        pred_q10 = np.minimum(raw_q10, raw_q90)
        pred_q90 = np.maximum(raw_q10, raw_q90)
        pred_blend = 0.5 * pred_stat + 0.5 * pred_lgb

        keep_cols = ["utc_timestamp", "hour", "month", "load_actual"]
        for opt_col in ("load_tso_forecast", "temp_5city_mean"):
            if opt_col in test_df.columns:
                keep_cols.append(opt_col)
        fold_out = test_df[keep_cols].copy()
        fold_out["pred_stat"] = pred_stat
        fold_out["pred_lgb"] = pred_lgb
        fold_out["pred_blend"] = pred_blend
        fold_out["pred_q10"] = pred_q10
        fold_out["pred_q90"] = pred_q90
        fold_frames.append(fold_out)

    pred_df = pd.concat(fold_frames, ignore_index=True).sort_values("utc_timestamp").reset_index(drop=True)

    y_true = pred_df["load_actual"].to_numpy(dtype=float)
    metrics: dict = {
        "n_test_hours": int(len(pred_df)),
        "n_folds": int(len(fold_frames)),
        "stat": evaluate_load_forecast(pred_df, "pred_stat"),
        "lgb": evaluate_load_forecast(pred_df, "pred_lgb"),
        "blend": evaluate_load_forecast(pred_df, "pred_blend"),
        "coverage_80_pct": round(
            float(np.mean((y_true >= pred_df["pred_q10"]) & (y_true <= pred_df["pred_q90"])) * 100.0), 2
        ),
        "pinball_10": round(pinball_loss(y_true, pred_df["pred_q10"], 0.10), 1),
        "pinball_90": round(pinball_loss(y_true, pred_df["pred_q90"], 0.90), 1),
        "asymmetric_cost_lgb_eur_m": round(asymmetric_dispatch_cost(y_true, pred_df["pred_lgb"]) / 1e6, 2),
        "asymmetric_cost_blend_eur_m": round(asymmetric_dispatch_cost(y_true, pred_df["pred_blend"]) / 1e6, 2),
    }
    if "load_tso_forecast" in pred_df.columns and pred_df["load_tso_forecast"].notna().all():
        metrics["tso"] = evaluate_load_forecast(pred_df, "load_tso_forecast")
        e_lgb = pred_df["pred_lgb"].to_numpy(dtype=float) - y_true
        e_tso = pred_df["load_tso_forecast"].to_numpy(dtype=float) - y_true
        metrics["diebold_mariano_lgb_vs_tso"] = diebold_mariano_test(e_lgb, e_tso, h=24)

    return pred_df, metrics


def evaluate_weather_noise_sensitivity(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    temp_col: str = "temp_5city_mean",
    sigmas: Iterable[float] = (1.5, 3.0),
    seed: int = 42,
) -> dict[float, float]:
    """Perturb temperature by N(0, sigma^2), recompute HDH/CDH if present, and return {sigma: mae_mw}."""
    if temp_col not in X_test.columns:
        raise KeyError(f"Temperature column '{temp_col}' not found in X_test.")

    y_arr = np.asarray(y_test, dtype=float)
    rng = np.random.default_rng(seed)
    results: dict[float, float] = {}
    for sigma in sigmas:
        sigma_f = float(sigma)
        X_noisy = X_test.copy()
        if sigma_f > 0.0:
            X_noisy[temp_col] = X_noisy[temp_col].to_numpy(dtype=float) + rng.normal(
                0.0, sigma_f, size=len(X_noisy)
            )
            if "hdh" in X_noisy.columns:
                X_noisy["hdh"] = np.maximum(0.0, 18.0 - X_noisy[temp_col].to_numpy(dtype=float))
            if "cdh" in X_noisy.columns:
                X_noisy["cdh"] = np.maximum(0.0, X_noisy[temp_col].to_numpy(dtype=float) - 22.0)
        preds = np.asarray(model.predict(X_noisy), dtype=float)
        results[sigma_f] = round(float(np.mean(np.abs(y_arr - preds))), 2)
    return results


def evaluate_saved_test_forecasts(parquet_path: Path = TEST_FORECASTS_PATH) -> dict:
    """Evaluate existing test forecast parquet without mutating any saved artifacts."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Saved test forecasts parquet not found at {parquet_path}")
    df = pd.read_parquet(parquet_path)
    df["utc_timestamp"] = pd.to_datetime(df["utc_timestamp"], utc=True)
    y_true = df["load_actual"].to_numpy(dtype=float)
    e_lgb = df["pred_lgb"].to_numpy(dtype=float) - y_true
    e_tso = df["load_tso_forecast"].to_numpy(dtype=float) - y_true
    return {
        "n_hours": int(len(df)),
        "lgb": evaluate_load_forecast(df, "pred_lgb"),
        "blend": evaluate_load_forecast(df, "pred_blend"),
        "tso": evaluate_load_forecast(df, "load_tso_forecast"),
        "coverage_80_pct": round(
            float(np.mean((y_true >= df["pred_q10"]) & (y_true <= df["pred_q90"])) * 100.0), 2
        ),
        "pinball_10": round(pinball_loss(y_true, df["pred_q10"], 0.10), 1),
        "pinball_90": round(pinball_loss(y_true, df["pred_q90"], 0.90), 1),
        "diebold_mariano_lgb_vs_tso": diebold_mariano_test(e_lgb, e_tso, h=24),
        "asymmetric_cost_eur_m": {
            "tso": round(asymmetric_dispatch_cost(y_true, df["load_tso_forecast"]) / 1e6, 2),
            "lgb": round(asymmetric_dispatch_cost(y_true, df["pred_lgb"]) / 1e6, 2),
            "blend": round(asymmetric_dispatch_cost(y_true, df["pred_blend"]) / 1e6, 2),
        },
    }


def run_load_pipeline(eval_only: bool = False, raw_dir: Path = RAW_DIR) -> dict:
    """Run full load forecasting pipeline from raw files, or evaluate saved forecasts when eval_only=True."""
    if eval_only:
        return evaluate_saved_test_forecasts(TEST_FORECASTS_PATH)

    opsd_path = raw_dir / "time_series_60min_singleindex.csv"
    weather_path = raw_dir / "open_meteo_5city_temp.parquet"
    if not opsd_path.exists():
        raise FileNotFoundError(
            f"Raw OPSD file not found at {opsd_path}. Run `python data/download_data.py` first, "
            "or pass `eval_only=True` (`--eval-only`) to evaluate the precomputed test forecasts."
        )

    raw_df = pd.read_csv(
        opsd_path,
        usecols=[
            "utc_timestamp",
            "DE_load_actual_entsoe_transparency",
            "DE_load_forecast_entsoe_transparency",
        ],
    )
    raw_df = raw_df.rename(
        columns={
            "DE_load_actual_entsoe_transparency": "load_actual",
            "DE_load_forecast_entsoe_transparency": "load_tso_forecast",
        }
    )
    raw_df["utc_timestamp"] = pd.to_datetime(raw_df["utc_timestamp"], utc=True)
    raw_df = raw_df[
        (raw_df["utc_timestamp"] >= "2015-01-01T00:00:00Z")
        & (raw_df["utc_timestamp"] <= "2020-09-30T23:00:00Z")
    ].copy()

    if weather_path.exists():
        weather_df = pd.read_parquet(weather_path)[["utc_timestamp", "temp_5city_mean"]]
        weather_df["utc_timestamp"] = pd.to_datetime(weather_df["utc_timestamp"], utc=True)
        raw_df = raw_df.merge(weather_df, on="utc_timestamp", how="left")

    feat_df = engineer_load_features(raw_df, horizon_hours=48)
    pred_df, metrics = rolling_monthly_backtest(feat_df, test_months=12)
    return metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Germany day-ahead electricity load forecasting pipeline.")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Evaluate saved data/germany_load_test_forecasts.parquet without requiring raw downloads.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    summary = run_load_pipeline(eval_only=args.eval_only)
    print(summary)
