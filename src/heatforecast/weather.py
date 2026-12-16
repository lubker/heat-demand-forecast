"""Synthetic Danish weather, and weather forecasts as they would have been issued.

Forecast error grows with lead time, roughly like a random walk, so a forecast for
tomorrow is close to what happens while one for day 5 to 7 is much less certain.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Error growth per variable: standard deviation at lead time h is base + slope * sqrt(h).
FORECAST_ERROR = {
    "temp_c": (0.4, 0.20),     # about 1.4 C at 24 h, 3 C at 168 h
    "wind_ms": (0.6, 0.12),
    "solar_wm2": (25.0, 4.0),
}


def _ar1(n: int, phi: float, sd: float, rng: np.random.Generator) -> np.ndarray:
    eps = rng.normal(0.0, sd * np.sqrt(1 - phi**2), n)
    out = np.empty(n)
    out[0] = rng.normal(0.0, sd)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def _solar_elevation(index_utc: pd.DatetimeIndex, lat_deg: float, lon_deg: float = 10.0) -> np.ndarray:
    doy = index_utc.dayofyear.to_numpy()
    hour = index_utc.hour.to_numpy() + 0.5
    decl = np.radians(23.44) * np.sin(2 * np.pi * (284 + doy) / 365)
    solar_time = hour + lon_deg / 15.0
    ha = np.radians(15 * (solar_time - 12))
    lat = np.radians(lat_deg)
    s = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    return np.clip(s, 0, None)


def simulate_weather(start: str, end: str, lat: float, seed: int, cold_snaps: list[dict] | None = None) -> pd.DataFrame:
    """Hourly weather in UTC with a Danish climate: mean about 8.5 C, January about 1 C, July about 17 C."""
    idx = pd.date_range(start, end, freq="h", tz="UTC", inclusive="left")
    n = len(idx)
    rng = np.random.default_rng(seed)
    t_year = (idx.dayofyear.to_numpy() - 200) / 365.25 * 2 * np.pi
    seasonal = 8.5 + 8.0 * np.cos(t_year)
    winter = 0.5 * (1 + np.cos(t_year + np.pi))  # 1 in winter, 0 in summer
    daily_amp = 1.5 + 2.5 * (1 - winter)
    local_hour = (idx.hour.to_numpy() + 1) % 24
    diurnal = daily_amp * np.cos((local_hour - 15) / 24 * 2 * np.pi)
    # Synoptic anomalies: weather systems lasting a few days, larger in winter.
    anomaly = _ar1(n, 0.985, 1.0, rng) * (2.5 + 2.0 * winter)
    temp = seasonal + diurnal + anomaly

    for snap in cold_snaps or []:
        s = pd.Timestamp(snap["start"], tz="UTC")
        e = s + pd.Timedelta(days=snap["days"])
        mask = (idx >= s) & (idx < e)
        ramp = np.sin(np.linspace(0, np.pi, mask.sum())) ** 0.5
        temp[mask] += snap["delta_c"] * ramp

    wind = np.clip(5.5 + 1.5 * winter + _ar1(n, 0.97, 2.6, rng), 0.2, None)
    cloud = 1 / (1 + np.exp(-(_ar1(n, 0.95, 1.6, rng) + 0.6)))
    clear_sky = 1000 * _solar_elevation(idx, lat)
    solar = clear_sky * (1 - 0.75 * cloud)
    ground = 9.0 + 5.0 * np.cos(t_year - 0.5)  # ground lags air by about a month

    return pd.DataFrame(
        {"temp_c": temp, "wind_ms": wind, "solar_wm2": solar, "ground_c": ground}, index=idx
    )


class SyntheticWeather:
    """WeatherProvider backed by simulated truth plus forecast errors that grow with lead time."""

    def __init__(self, observed: pd.DataFrame, seed: int = 0):
        self._obs = observed
        self._seed = seed

    def observed(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        return self._obs.loc[start:end - pd.Timedelta(hours=1)]

    def forecast(self, issue_time: pd.Timestamp, horizon_hours: int) -> pd.DataFrame:
        target = pd.date_range(issue_time + pd.Timedelta(hours=1), periods=horizon_hours, freq="h")
        truth = self._obs.reindex(target).ffill().bfill()
        rng = np.random.default_rng([self._seed, int(issue_time.value // 3_600_000_000_000)])
        h = np.arange(1, horizon_hours + 1)
        out = truth.copy()
        for col, (base, slope) in FORECAST_ERROR.items():
            walk = np.cumsum(rng.normal(0, 1, horizon_hours)) / np.sqrt(h)  # unit variance at every h
            err = (base + slope * np.sqrt(h)) * walk
            out[col] = truth[col].to_numpy() + err
        out["wind_ms"] = out["wind_ms"].clip(lower=0)
        out["solar_wm2"] = out["solar_wm2"].clip(lower=0).where(truth["solar_wm2"] > 0, 0.0)
        out["horizon_h"] = h
        out.index.name = "target_time"
        return out
