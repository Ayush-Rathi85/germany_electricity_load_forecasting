"""Download OPSD Germany Hourly Load + Official TSO Forecast & Open-Meteo 5-City Weather."""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "raw"
OPSD_URL = "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

GERMANY_CITIES: dict[str, tuple[float, float]] = {
    "Berlin": (52.52, 13.405),
    "Munich": (48.1351, 11.5820),
    "Hamburg": (53.5511, 9.9937),
    "Frankfurt": (50.1109, 8.6821),
    "Cologne": (50.9375, 6.9603),
}


def download_opsd_load(out_dir: Path = OUT) -> Path:
    """Download OPSD hourly time series CSV idempotently into data/raw/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "time_series_60min_singleindex.csv"
    if not dest.exists():
        print("Downloading OPSD time_series_60min_singleindex.csv...")
        urllib.request.urlretrieve(OPSD_URL, dest)
    print("OPSD hourly file ready:", dest)
    return dest


def fetch_city_temperature(
    city: str,
    lat: float,
    lon: float,
    start_date: str = "2015-01-01",
    end_date: str = "2020-09-30",
) -> pd.DataFrame:
    """Fetch hourly 2m temperature (UTC) for one city from Open-Meteo Archive API."""
    params = urllib.parse.urlencode(
        {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": "temperature_2m",
            "timezone": "UTC",
        }
    )
    url = f"{OPEN_METEO_ARCHIVE_URL}?{params}"
    with urllib.request.urlopen(url, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    hourly = payload["hourly"]
    col_name = f"temp_{city.lower()}"
    df = pd.DataFrame(
        {
            "utc_timestamp": pd.to_datetime(hourly["time"], utc=True),
            col_name: pd.to_numeric(hourly["temperature_2m"], errors="coerce"),
        }
    )
    return df


def download_open_meteo_5city_weather(
    out_dir: Path = OUT,
    start_date: str = "2015-01-01",
    end_date: str = "2020-09-30",
) -> Path:
    """Fetch 5-city Open-Meteo archive hourly temperature and save temp_5city_mean parquet idempotently."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "open_meteo_5city_temp.parquet"
    if dest.exists():
        print("Open-Meteo 5-city weather parquet ready:", dest)
        return dest

    print("Downloading Open-Meteo archive hourly temperature for 5 German cities...")
    merged: pd.DataFrame | None = None
    city_cols: list[str] = []
    for city, (lat, lon) in GERMANY_CITIES.items():
        city_df = fetch_city_temperature(city, lat, lon, start_date=start_date, end_date=end_date)
        city_cols.append(f"temp_{city.lower()}")
        merged = city_df if merged is None else merged.merge(city_df, on="utc_timestamp", how="inner")

    assert merged is not None
    merged = merged.sort_values("utc_timestamp").reset_index(drop=True)
    merged["temp_5city_mean"] = merged[city_cols].mean(axis=1)
    merged.to_parquet(dest, index=False)
    print(f"Saved {len(merged):,} hourly 5-city temperature rows to {dest}")
    return dest


if __name__ == "__main__":
    download_opsd_load(OUT)
    download_open_meteo_5city_weather(OUT)
