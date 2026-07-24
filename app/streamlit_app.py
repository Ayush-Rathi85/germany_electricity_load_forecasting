"""Germany Day-Ahead Electricity Load Forecasting Dashboard."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from forecast.metrics import asymmetric_dispatch_cost  # noqa: E402

st.set_page_config(page_title="Germany Electricity Load Forecasting", layout="wide")


@st.cache_data
def load_data():
    df_loaded = pd.read_parquet(ROOT / "data" / "germany_load_test_forecasts.parquet")
    df_loaded["utc_timestamp"] = pd.to_datetime(df_loaded["utc_timestamp"], utc=True)
    bench_loaded = pd.read_csv(ROOT / "outputs" / "02_model_benchmarks_vs_tso.csv")
    cost_loaded = pd.read_csv(ROOT / "outputs" / "03_asymmetric_cost_comparison.csv")
    return df_loaded, bench_loaded, cost_loaded


df_cached, bench, cost = load_data()
df = df_cached.copy()

st.title("Germany Day-Ahead Electricity Load Forecasting vs. Official ENTSO-E Benchmark")
st.info(
    "Forecast Timeline: At D-1 12:00 UTC (EPEX Gate Closure) -> Predict D 00:00–23:00 UTC "
    "using lags >= 48h, calendar/holidays, and 5-city temperature."
)

t1, t2, t3 = st.tabs(
    ["Forecast & 80% Interval", "Hour x Month Error Heatmap", "Official TSO Benchmark & Cost"]
)

with t1:
    months = sorted(df["month"].unique().tolist())
    col_m, col_w = st.columns(2)
    with col_m:
        m_sel = st.selectbox("Select Month", months)
    month_df = df[df["month"] == m_sel].sort_values("utc_timestamp").reset_index(drop=True)
    n_weeks = max(1, (len(month_df) + 167) // 168)
    week_options = list(range(n_weeks))

    def _week_label(w_idx: int) -> str:
        start_i = w_idx * 168
        end_i = min(len(month_df), start_i + 168)
        t_start = month_df.loc[start_i, "utc_timestamp"].strftime("%Y-%m-%d")
        t_end = month_df.loc[end_i - 1, "utc_timestamp"].strftime("%Y-%m-%d")
        return f"Week {w_idx + 1}: {t_start} to {t_end}"

    with col_w:
        w_sel = st.selectbox("Select 7-Day Window", week_options, format_func=_week_label)

    start_idx = w_sel * 168
    mdf = month_df.iloc[start_idx : start_idx + 168]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=mdf["utc_timestamp"], y=mdf["pred_q90"], line=dict(width=0), showlegend=False)
    )
    fig.add_trace(
        go.Scatter(
            x=mdf["utc_timestamp"],
            y=mdf["pred_q10"],
            fill="tonexty",
            fillcolor="rgba(20,184,166,0.2)",
            line=dict(width=0),
            name="10th–90th Interval",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=mdf["utc_timestamp"],
            y=mdf["load_actual"],
            name="Actual Load",
            line=dict(color="#0f172a", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=mdf["utc_timestamp"],
            y=mdf["pred_lgb"],
            name="LightGBM",
            line=dict(color="#0f766e", dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=mdf["utc_timestamp"],
            y=mdf["pred_blend"],
            name="Ensemble Blend",
            line=dict(color="#2563eb", dash="dashdot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=mdf["utc_timestamp"],
            y=mdf["load_tso_forecast"],
            name="Official TSO",
            line=dict(color="#d97706", dash="dot"),
        )
    )
    fig.update_layout(
        xaxis_title="Timestamp (UTC)",
        yaxis_title="Electrical Load (MW)",
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

with t2:
    df_hm = df.copy()
    df_hm["abs_err"] = (df_hm["pred_lgb"] - df_hm["load_actual"]).abs()
    hm = df_hm.pivot_table(index="hour", columns="month", values="abs_err", aggfunc="mean")
    st.plotly_chart(
        px.imshow(
            hm,
            labels=dict(x="Month", y="Hour (UTC)", color="MAE (MW)"),
            title="LightGBM MAE Heatmap by Hour & Month",
        ),
        use_container_width=True,
    )

with t3:
    st.subheader("Interactive Asymmetric Balancing Penalty Simulator")
    s1, s2 = st.columns(2)
    with s1:
        under_cost_eur = st.slider(
            "Under-Forecast Penalty (€/MWh)",
            min_value=10.0,
            max_value=150.0,
            value=60.0,
            step=5.0,
        )
    with s2:
        over_cost_eur = st.slider(
            "Over-Forecast Penalty (€/MWh)",
            min_value=10.0,
            max_value=150.0,
            value=30.0,
            step=5.0,
        )

    y_actual = df["load_actual"].to_numpy()
    cost_lgb = asymmetric_dispatch_cost(y_actual, df["pred_lgb"].to_numpy(), under_cost_eur, over_cost_eur) / 1e6
    cost_blend = asymmetric_dispatch_cost(y_actual, df["pred_blend"].to_numpy(), under_cost_eur, over_cost_eur) / 1e6
    cost_tso = (
        asymmetric_dispatch_cost(y_actual, df["load_tso_forecast"].to_numpy(), under_cost_eur, over_cost_eur) / 1e6
    )

    k1, k2, k3 = st.columns(3)
    k1.metric("LightGBM Balancing Cost", f"€{cost_lgb:.2f}M", f"{cost_lgb - cost_tso:+.2f}M vs TSO")
    k2.metric("Ensemble Blend Cost", f"€{cost_blend:.2f}M", f"{cost_blend - cost_tso:+.2f}M vs TSO")
    k3.metric("Official TSO Cost", f"€{cost_tso:.2f}M")

    live_cost_df = pd.DataFrame(
        [
            {"model": "LightGBM (Monthly Rolling)", "total_asymmetric_cost_eur_m": round(cost_lgb, 2)},
            {"model": "Ensemble Blend (50% Stat + 50% LGBM)", "total_asymmetric_cost_eur_m": round(cost_blend, 2)},
            {"model": "Official TSO Forecast (ENTSO-E)", "total_asymmetric_cost_eur_m": round(cost_tso, 2)},
        ]
    )
    st.dataframe(live_cost_df, use_container_width=True)

    st.subheader("12-Month Rolling-Origin Benchmarks vs. Official TSO")
    st.dataframe(bench, use_container_width=True)
    st.subheader("Baseline Reference Asymmetric Cost (2:1 Default: €60/MWh vs €30/MWh)")
    st.dataframe(cost, use_container_width=True)
