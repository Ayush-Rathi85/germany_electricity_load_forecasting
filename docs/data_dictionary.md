# Data Dictionary — Germany Electricity Load Forecasting

## Raw & Engineered Features

| Column | Source | Description |
|---|---|---|
| `utc_timestamp` | OPSD / Open-Meteo | Complete UTC hourly index (`2015-01-01` to `2020-09-30`, 50,400 hours; immune to DST duplicates) |
| `load_actual` | OPSD (ENTSO-E) | Germany actual total electrical load (MW) |
| `load_tso_forecast` | OPSD (ENTSO-E) | Official TSO day-ahead load forecast benchmark (MW) |
| `temp_5city_mean` | Open-Meteo Archive | Unweighted mean 2m hourly temperature (°C) across Berlin, Munich, Hamburg, Frankfurt, Cologne |
| `hdh`, `cdh` | Engineered | Heating Degree Hours `max(0, 18 - T)` and Cooling Degree Hours `max(0, T - 22)` |
| `is_holiday`, `is_bridge` | `holidays` (DE) | German national public holidays and `Brückentage` bridge days |
| `sin_24_1`, `cos_24_1`, `sin_24_2`, `cos_24_2`, `sin_168_1`, `cos_168_1`, `sin_yr_1`, `cos_yr_1` | Engineered | Fourier harmonics capturing 24h, 12h, 168h weekly, and annual seasonality |
| `lag_48`, `lag_168`, `lag_336`, `roll_4w_same_hr` | Engineered | Gate-closure-safe load lags (`>= 48h`) and 4-week same-hour rolling average |

## Saved Test-Year Forecast Parquet (`data/germany_load_test_forecasts.parquet`)

| Column | Description |
|---|---|
| `utc_timestamp` | Hourly UTC timestamp (`2019-10-01 00:00` to `2020-09-30 23:00`, 8,784 rows) |
| `hour`, `month` | UTC hour (`0–23`) and calendar month (`1–12`) |
| `load_actual` | Actual Germany total electrical load (MW) |
| `load_tso_forecast` | Official ENTSO-E day-ahead TSO forecast (MW) |
| `pred_lgb` | Monthly rolling-origin LightGBM point forecast (MW) |
| `pred_blend` | 50% Statistical Ridge + 50% LightGBM ensemble blend forecast (MW) |
| `pred_q10`, `pred_q90` | 10th and 90th percentile LightGBM quantile forecasts (MW) |
