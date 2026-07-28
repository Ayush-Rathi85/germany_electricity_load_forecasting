# Forecast Task Design & Information Set — Germany Day-Ahead Load

- **Forecast Origin:** Day `D-1` at `12:00 UTC` (EPEX SPOT day-ahead auction gate closure).
- **Target Horizon:** All 24 hourly load values of Day `D` (`00:00 UTC` to `23:00 UTC`), enforced programmatically via `horizon_hours >= 48` in `engineer_load_features`.
- **Information Set:**
  - Available at `D-1 12:00 UTC`: Calendar features (`hour`, `dayofweek`, `month`, `is_weekend`), Fourier harmonics, German national public holidays and `Brückentage` bridge days, actual load lags `>= 48h` (`lag_48`, `lag_168`, `lag_336`, `roll_4w_same_hr`), and day-ahead weather forecast (proxied by 5-city Open-Meteo temperature with `+1.5°C` / `+3.0°C` Gaussian noise sensitivity testing).
  - Strictly excluded: `lag_1` through `lag_47` (not uniformly observed for all 24 hours of Day `D` at `D-1 12:00 UTC`).
- **Validation Protocol:** Expanding monthly rolling-origin backtest (`rolling_monthly_backtest`) across the final 12 months (`2019-10` to `2020-09`), asserting `train["utc_timestamp"].max() < test["utc_timestamp"].min()` on every fold.
