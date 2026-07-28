# Germany Day-Ahead Electricity Load Forecasting vs. Official ENTSO-E Benchmark

**Author:** Ayush Rathi | M.Sc. Data Science, MAHE | [GitHub](https://github.com/Ayush-Rathi85) | [LinkedIn](https://linkedin.com/in/ayush-rathi04)

Day-ahead hourly electrical load forecasting for Germany (`50,400` UTC hours, `2015-01-01` to `2020-09-30`) under the EPEX SPOT `D-1 12:00 UTC` gate-closure constraint, benchmarked directly against the official ENTSO-E TSO day-ahead forecast.

## Repository Contents

- `data/download_data.py` — Idempotent downloader for OPSD hourly Germany load/TSO forecasts and 5-city Open-Meteo archive hourly temperatures (Berlin, Munich, Hamburg, Frankfurt, Cologne).
- `src/forecast/metrics.py` — Load evaluation metrics (`MAE`, `RMSE`, `MAPE`, `Bias`, `Peak-Hour MAE`), pinball quantile loss, asymmetric dispatch cost, and Newey-West HAC Diebold-Mariano test.
- `src/forecast/pipeline.py` — Leakage-safe feature builder (`horizon_hours >= 48` guard, Fourier harmonics, German national holidays & `Brückentage`, HDH/CDH, safe lags `>= 48h`), expanding monthly rolling-origin Ridge + LightGBM point & quantile (`q10`/`q90`) backtester, and weather noise sensitivity check.
- `app/streamlit_app.py` — Interactive Streamlit dashboard with month and 7-day window selection, 80% quantile interval, LightGBM / Ensemble Blend / Official TSO curves, Hour × Month MAE heatmap, and live asymmetric balancing penalty sliders.
- `notebooks/01_germany_load_forecasting.ipynb` — Executed diagnostic notebook covering point/quantile benchmarks, COVID-19 demand-drop bias shift, retraining decay, and rolling backtest verification.
- `docs/` — [Data dictionary](docs/data_dictionary.md) and [forecast task design](docs/task_design.md).
- `tests/test_load_forecast.py` — Unit tests for metrics, feature lag safety, rolling backtest ordering, and weather noise sensitivity.

## Key Findings (50,400 UTC Hours, 2015–2020 + 5-City Weather)

- **Seasonality & Structural Break:** ACF(24) = **0.753**, ACF(168) = **0.904**; MSTL deseasonalized residuals pass ADF ($p < 0.0001$) and KPSS ($p \ge 0.10$). March–June 2020 COVID-19 lockdowns caused a **-6.71%** structural load drop.
- **12-Month Rolling-Origin vs. Official ENTSO-E TSO Forecast:** Under a strict `D-1 12:00 UTC` cutoff (lags `>= 48h`), Monthly Rolling LightGBM achieves **1,279.1 MW MAE (2.44% MAPE, Peak-Hour MAE 1,319.9 MW)**, beating the **Official ENTSO-E TSO Forecast** (**1,562.4 MW MAE, 2.93% MAPE**) — **Diebold-Mariano `DM = -5.968, p < 0.0001`** (-283.3 MW lower MAE).
- **Weather Forecast Noise Sensitivity:** Adding $\sigma = 1.5°C$ and $3.0°C$ Gaussian noise to actual temperature increases LightGBM MAE modestly to **1,291.8 MW** and **1,335.0 MW**, still outperforming the TSO benchmark.
- **Asymmetric Balancing Cost (2:1 Under vs. Over: €60/MWh vs. €30/MWh):** Monthly Rolling LightGBM reduces annual test-year balancing cost to **€486.95M** vs. **€568.95M** for the 50/50 Ridge+LightGBM ensemble blend, **€606.35M** for the official TSO forecast, and **€1,084.63M** for the 4-week naive baseline.
- **2020 Stress Test & Retraining:** During Mar–Jun 2020, LightGBM MAE rose from 1,134.1 MW to 1,569.0 MW (+513.0 MW over-forecast bias); monthly rolling retraining consistently outperforms a static no-retrain model.

![EDA Heatmap, Temperature Response, and COVID-19 Shift](assets/eda_heatmap_temp_covid.png)

![Prediction Intervals, Asymmetric Cost, and Model Decay](assets/intervals_cost_decay.png)

## How to Run

```bash
pip install -r requirements.txt
make test
make app
```
