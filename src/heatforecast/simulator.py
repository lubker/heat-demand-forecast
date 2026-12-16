"""Simulated district heating plant with known ground truth.

Each area has its own consumer mix, building inertia and calendar behaviour, and
is exposed through a different meter type, so all three data paths in the
specification are exercised:

* export meter: heat into the network in MW, network loss included
* production meter: cumulative MWh counter, distorted by thermal storage
* consumer meters: hourly kWh at the consumers, loss not included, delivered late
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .calendar import hourly_calendar
from .config import AreaConfig, SiteConfig
from .physics import effective_temperature, network_loss_mw
from .weather import _ar1, simulate_weather

DESIGN_TEMP_C = -12.0
TRUE_LOSS_FACTOR = 1.08  # the real network loses a little more than the configured loss model assumes


def _space_profile(profile: str, cal: pd.DataFrame) -> np.ndarray:
    h = cal["hour"].to_numpy()
    off = cal["is_off"].to_numpy().astype(bool)
    squeeze = cal["is_squeeze_day"].to_numpy().astype(bool)
    xmas = cal["is_christmas_period"].to_numpy().astype(bool)
    summer_vac = (cal["is_school_vacation"].to_numpy().astype(bool)) & np.isin(cal["month"].to_numpy(), [7])

    def residential() -> np.ndarray:
        wk = np.select([h < 5, h < 6, h < 9, h < 16, h < 22], [0.90, 1.00, 1.15, 0.96, 1.06], 0.94)
        we = np.select([h < 6, h < 8, h < 11, h < 16, h < 22], [0.90, 0.98, 1.13, 0.99, 1.06], 0.94)
        # On squeeze days many are home: the weekday morning peak flattens towards the weekend shape.
        p = np.where(off, we, np.where(squeeze, 0.5 * (wk + we), wk))
        return p * np.where(xmas, 1.03, 1.0)

    def commercial() -> np.ndarray:
        work = np.where((h >= 6) & (h < 17), 1.18, 0.84)
        p = np.where(off, 0.78, work)
        p = np.where(squeeze & ~off, 0.5 * (work + 0.78), p)
        return p * np.where(xmas & ~off, 0.9, 1.0)

    def industrial() -> np.ndarray:
        work = np.where((h >= 6) & (h < 22), 1.22, 0.82)
        p = np.where(off, 0.55, work)
        p = np.where(squeeze & ~off, 0.70, p)            # many take the bridge day as vacation
        p = np.where(xmas & ~off, 0.60, p)
        p = np.where(summer_vac & ~off, 0.55, p)          # industry holiday in July
        return p

    if profile == "residential":
        return residential()
    if profile == "commercial":
        return commercial()
    if profile == "industrial":
        return industrial()
    return 0.6 * residential() + 0.4 * commercial()


def _dhw_profile(profile: str, cal: pd.DataFrame) -> np.ndarray:
    h = cal["hour"].to_numpy()
    off = cal["is_off"].to_numpy().astype(bool)
    vac = cal["is_school_vacation"].to_numpy().astype(bool) & np.isin(cal["month"].to_numpy(), [7])
    morning = np.exp(-0.5 * ((h - np.where(off, 9.0, 7.0)) / 1.3) ** 2)
    evening = np.exp(-0.5 * ((h - 20.0) / 1.8) ** 2)
    shape = 0.45 + 1.1 * morning + 0.9 * evening
    shape = shape / shape.mean() if len(shape) else shape
    if profile == "industrial":
        shape = np.where(off, 0.5, 1.2) * np.where((h >= 6) & (h < 22), 1.2, 0.6)
    return shape * np.where(vac, 0.85, 1.0)


@dataclass
class SimulationResult:
    weather: pd.DataFrame
    truth: pd.DataFrame          # per area: consumer, loss, boundary (MW); plus plant total
    raw: dict[str, pd.DataFrame]  # per area raw meter readings in the meter's unit
    storage_mwh: pd.Series

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        (folder / "raw").mkdir(parents=True, exist_ok=True)
        self.weather.to_parquet(folder / "weather.parquet")
        self.truth.to_parquet(folder / "truth.parquet")
        self.storage_mwh.to_frame("storage_mwh").to_parquet(folder / "storage.parquet")
        for area_id, df in self.raw.items():
            df.to_parquet(folder / "raw" / f"{area_id}.parquet")


def _event_factor(area: AreaConfig, idx: pd.DatetimeIndex, events: list[dict]) -> np.ndarray:
    f = np.ones(len(idx))
    for ev in events:
        if ev.get("area") != area.id:
            continue
        s = pd.Timestamp(ev["start"], tz="UTC")
        if ev["type"] == "new_connection":
            # New consumers are connected gradually over four weeks.
            ramp = np.clip((idx - s) / pd.Timedelta(days=28), 0, 1)
            f *= 1 + (ev["load_factor"] - 1) * np.asarray(ramp, dtype=float)
        elif ev["type"] == "industry_shutdown":
            e = s + pd.Timedelta(days=ev["days"])
            f = np.where((idx >= s) & (idx < e), f * ev["factor"], f)
    return f


def simulate(cfg: SiteConfig) -> SimulationResult:
    sim = cfg.simulation
    seed = int(sim.get("seed", 0))
    events = sim.get("events", [])
    snaps = [e for e in events if e["type"] == "cold_snap"]
    weather = simulate_weather(sim["start"], sim["end"], cfg.latitude, seed, snaps)
    idx = weather.index
    cal = hourly_calendar(idx, cfg.timezone, cfg.country, cfg.school_winter_break_week)
    rng = np.random.default_rng(seed + 1)

    truth = {}
    raw = {}
    storage_power = np.zeros(len(idx))
    for k, area in enumerate(cfg.areas):
        t_eff = effective_temperature(weather["temp_c"], area.inertia_hours).to_numpy()
        ua = area.design_load_mw / (area.balance_temp_c - DESIGN_TEMP_C)
        deficit = np.clip(area.balance_temp_c - t_eff, 0, None)
        space = ua * deficit * (1 + area.wind_coef * weather["wind_ms"].to_numpy())
        space = np.clip(space - area.solar_coef * weather["solar_wm2"].to_numpy() * (deficit > 0), 0, None)
        space *= _space_profile(area.profile, cal)
        dhw = area.dhw_mw * _dhw_profile(area.profile, cal)
        noise = 1 + _ar1(len(idx), 0.9, 0.025, rng)
        consumer = (space + dhw) * noise * _event_factor(area, idx, events)

        t_eff24 = effective_temperature(weather["temp_c"], 24).to_numpy()
        loss = area.loss_share * TRUE_LOSS_FACTOR * network_loss_mw(
            t_eff24, weather["ground_c"].to_numpy(), cfg.loss_base_mw, cfg.loss_ref_delta_k
        )
        boundary = consumer + loss
        truth[f"{area.id}_consumer"] = consumer
        truth[f"{area.id}_loss"] = loss
        truth[area.id] = boundary
        raw[area.id] = _meter(area, idx, boundary, consumer, events, rng, storage_power)

    truth_df = pd.DataFrame(truth, index=idx)
    truth_df["plant"] = truth_df[[a.id for a in cfg.areas]].sum(axis=1)
    storage_mwh = pd.Series(400.0 + np.cumsum(storage_power), index=idx, name="storage_mwh")
    return SimulationResult(weather=weather, truth=truth_df, raw=raw, storage_mwh=storage_mwh)


def _meter(area, idx, boundary, consumer, events, rng, storage_power) -> pd.DataFrame:
    n = len(idx)
    if area.meter == "export":
        value = boundary * (1 + rng.normal(0, 0.004, n))
    elif area.meter == "production":
        # Storage charges at night and discharges in the day; production includes the charging.
        h = idx.hour.to_numpy()
        p_store = 2.2 * np.cos((h - 2) / 24 * 2 * np.pi) + rng.normal(0, 0.3, n)
        p_store -= pd.Series(p_store, index=idx).groupby(idx.date).transform("mean").to_numpy()
        p_store = np.maximum(p_store, 0.2 - boundary)  # storage cannot discharge more than the demand
        storage_power[:] += p_store
        production = boundary + p_store
        counter = 99_000.0 + np.cumsum(production)
        rollover = area.counter_rollover_mwh or np.inf
        value = np.mod(counter, rollover)
    else:  # consumer meters, kWh per hour
        value = consumer * 1000.0 * (1 + rng.normal(0, 0.003, n))
        missing = rng.random(n) < 0.005
        value = np.where(missing, np.nan, value)

    df = pd.DataFrame({"value": value}, index=idx)
    for ev in events:
        if ev.get("area") == area.id and ev["type"] == "meter_outage":
            s = pd.Timestamp(ev["start"], tz="UTC")
            df.loc[s:s + pd.Timedelta(hours=ev["hours"] - 1), "value"] = np.nan
    # A few typical data faults: duplicated rows and spikes.
    dup_at = rng.choice(n, 3, replace=False)
    df = pd.concat([df, df.iloc[dup_at]]).sort_index()
    if area.meter != "production":
        spikes = rng.choice(len(df), 4, replace=False)
        df.iloc[spikes, 0] = df.iloc[spikes, 0] * 8
    df.index.name = "time"
    return df
