"""Evaluation metrics, pinball loss, asymmetric cost, and Diebold-Mariano test."""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Quantile (pinball) loss for a given quantile q in (0, 1)."""
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def asymmetric_dispatch_cost(
    y_true: np.ndarray, y_pred: np.ndarray, under_cost_per_mwh: float = 60.0, over_cost_per_mwh: float = 30.0
) -> float:
    """Total asymmetric balancing cost (default 2:1 under- vs over-forecasting)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    under = np.maximum(y_t - y_p, 0.0)
    over = np.maximum(y_p - y_t, 0.0)
    return float(np.sum(under * under_cost_per_mwh + over * over_cost_per_mwh))


def diebold_mariano_test(e1: np.ndarray, e2: np.ndarray, h: int = 24) -> dict:
    """Diebold-Mariano test on absolute error loss differential d = |e1| - |e2| with Newey-West HAC."""
    d = np.abs(np.asarray(e1, dtype=float)) - np.abs(np.asarray(e2, dtype=float))
    n = len(d)
    d_bar = float(np.mean(d))
    gamma0 = np.var(d, ddof=1)
    var_d = gamma0
    for k in range(1, min(h, n // 4)):
        cov_k = np.mean((d[k:] - d_bar) * (d[:-k] - d_bar))
        var_d += 2.0 * (1.0 - k / h) * cov_k
    se = np.sqrt(max(var_d, 1e-12) / n)
    dm_stat = d_bar / se
    p_val = 2.0 * (1.0 - stats.norm.cdf(abs(dm_stat)))
    return {"dm_stat": round(float(dm_stat), 3), "p_value": round(float(p_val), 5), "mean_loss_diff_mw": round(d_bar, 2)}


def evaluate_load_forecast(df_eval: pd.DataFrame, pred_col: str, actual_col: str = "load_actual") -> dict:
    """Compute MAE, RMSE, MAPE, Bias, and Daily Peak-Hour MAE."""
    y_t = df_eval[actual_col].values
    y_p = df_eval[pred_col].values
    err = y_p - y_t
    idx_peak = df_eval.groupby(df_eval["utc_timestamp"].dt.date)[actual_col].idxmax()
    peak_mae = float(np.mean(np.abs(df_eval.loc[idx_peak, pred_col] - df_eval.loc[idx_peak, actual_col])))
    return {
        "mae_mw": round(float(np.mean(np.abs(err))), 1),
        "rmse_mw": round(float(np.sqrt(np.mean(err ** 2))), 1),
        "mape_pct": round(float(np.mean(np.abs(err) / y_t) * 100.0), 2),
        "bias_mw": round(float(np.mean(err)), 1),
        "peak_hour_mae_mw": round(peak_mae, 1),
    }
