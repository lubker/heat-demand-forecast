"""Site forecaster: one model per area, the plant total, short-term correction and self-learning.

* Each area is forecast by its own AreaModel.
* Areas metered at the consumer get the network loss added; areas metered at the
  plant already include it. Loss is counted exactly once.
* The plant total is the sum of area forecasts, with its own horizon-calibrated band.
* Short-term correction shifts the next hours by the recent error and fades out. It
  never changes the trained model; only a validated retrain does.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import SiteConfig
from .features import FeatureBuilder, training_rows
from .models.area import AreaModel, band_table
from .normalise import OK, to_average_mw
from .physics import network_loss_mw

CORRECTION_FADE_H = 8.0
CORRECTION_WINDOW_H = 6
MAX_FORECAST_AGE_H = 6  # older forecasts are flagged invalid for OPTIMAX


@dataclass
class LearningEvent:
    time: pd.Timestamp
    area: str
    kind: str          # trained, accepted, rejected, drift_alert
    detail: str
    wape_pct: float = np.nan


@dataclass
class SiteForecaster:
    cfg: SiteConfig
    source: object
    weather: object
    models: dict[str, AreaModel] = field(default_factory=dict)
    plant_bands: pd.DataFrame | None = None
    history: dict[str, pd.DataFrame] = field(default_factory=dict)
    log: list[LearningEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.fb = FeatureBuilder(self.weather, self.cfg.timezone, self.cfg.country,
                                 self.cfg.school_winter_break_week, self.cfg.horizon_hours)
        storage = self.source.storage_energy()
        for a in self.cfg.areas:
            raw = self.source.raw_measurements(a.id)
            self.history[a.id] = to_average_mw(raw, a, storage if a.meter == "production" else None)

    # -- data ----------------------------------------------------------------
    def series(self, area_id: str, until: pd.Timestamp | None = None) -> pd.Series:
        h = self.history[area_id]
        s = h["mw"].where(h["quality"] <= 1)
        return s.loc[:until] if until is not None else s

    def loss_forecast(self, area, wx: pd.DataFrame) -> np.ndarray:
        if area.includes_loss:
            return np.zeros(len(wx))
        return area.loss_share * network_loss_mw(wx["t_eff_24"], wx["ground_c"], self.cfg.loss_base_mw,
                                                 self.cfg.loss_ref_delta_k)

    # -- training ------------------------------------------------------------
    def _issues(self, start: pd.Timestamp, end: pd.Timestamp, every_days: int = 2) -> pd.DatetimeIndex:
        first = start.normalize() + pd.Timedelta(days=14, hours=self.cfg.issue_hour_utc)
        return pd.date_range(first, end - pd.Timedelta(days=1), freq=f"{every_days}D")

    def train_area(self, area_id: str, until: pd.Timestamp, window_days: int | None = None) -> AreaModel:
        area = self.cfg.area(area_id)
        window_days = window_days or self.cfg.training_window_days
        y = self.series(area_id, until - pd.Timedelta(hours=area.data_delay_hours))
        if window_days:
            y = y.loc[until - pd.Timedelta(days=window_days):]
        obs = self.weather.observed(y.index.min(), y.index.max() + pd.Timedelta(hours=1))
        cal = self.fb.calendar(y.index)
        rows = training_rows(self.fb, y, self._issues(y.index.min(), y.index.max()), area.data_delay_hours)
        rows = rows[rows.index <= y.index.max()]
        m = AreaModel(area_id, quantiles=self.cfg.band_quantiles).fit(y, obs, cal, rows, delay_h=area.data_delay_hours)
        self.log.append(LearningEvent(until, area_id, "trained", m.version, 100 * m.holdout_wape_48h))
        return m

    def fit(self, until: pd.Timestamp) -> None:
        for a in self.cfg.areas:
            self.models[a.id] = self.train_area(a.id, until)
        self._fit_plant_bands()

    def _fit_plant_bands(self) -> None:
        parts = []
        for a in self.cfg.areas:
            hp = self.models[a.id].holdout_pred.copy()
            wx_loss = 0.0
            if not a.includes_loss:
                obs = self.weather.observed(hp.index.min() - pd.Timedelta(days=3), hp.index.max() + pd.Timedelta(hours=1))
                t24 = obs["temp_c"].ewm(alpha=1 / 24, adjust=False).mean().reindex(hp.index)
                wx_loss = a.loss_share * network_loss_mw(t24, obs["ground_c"].reindex(hp.index),
                                                         self.cfg.loss_base_mw, self.cfg.loss_ref_delta_k)
            hp["pred"] += wx_loss
            hp["actual"] += wx_loss
            hp["key"] = list(zip(hp["issue_time"], hp.index))
            parts.append(hp.set_index("key")[["pred", "actual", "horizon_h"]])
        common = parts[0].index
        for p in parts[1:]:
            common = common.intersection(p.index)
        if len(common) < 500:
            return  # area holdouts no longer overlap; keep the current plant bands
        pred = sum(p.loc[common, "pred"] for p in parts)
        act = sum(p.loc[common, "actual"] for p in parts)
        self.plant_bands = band_table((act - pred) / pred, parts[0].loc[common, "horizon_h"], self.cfg.band_quantiles)

    def refresh_plant_bands(self, recent: pd.DataFrame) -> None:
        """Recalibrate plant bands from live out-of-sample errors once enough have been collected."""
        p = recent[(recent["area"] == "plant")].dropna(subset=["actual"])
        if len(p) < 30 * 168:
            return
        rel = (p["actual"] - p["forecast"]) / p["forecast"]
        self.plant_bands = band_table(rel, p["horizon_h"], self.cfg.band_quantiles)

    # -- forecasting ---------------------------------------------------------
    def forecast(self, issue: pd.Timestamp, previous: pd.DataFrame | None = None) -> pd.DataFrame:
        """Forecast all areas and the plant total, as issued at `issue`."""
        frames = []
        wx = self.fb.weather_block(issue)
        for a in self.cfg.areas:
            y = self.series(a.id)
            rows = self.fb.rows(issue, y, a.data_delay_hours)
            known = issue - pd.Timedelta(hours=a.data_delay_hours)
            lo = known - pd.Timedelta(days=24)
            obs = self.weather.observed(lo, known + pd.Timedelta(hours=1))
            rows["level"] = self.models[a.id].level_at(y.loc[:known], obs, self.fb.calendar(obs.index), known)
            out = self.models[a.id].predict(rows)
            out["level"] = rows["level"].to_numpy()
            out = self._correct(out, a, issue, previous)
            loss = self.loss_forecast(a, wx)
            for c in ("forecast", "p_lo", "p_hi", "baseline"):
                out[c] = out[c] + loss
            out["loss_added_mw"] = loss
            out["area"] = a.id
            frames.append(out)
        areas = pd.concat(frames)
        plant = areas.groupby(level=0)[["forecast", "baseline", "loss_added_mw"]].sum()
        plant["horizon_h"] = frames[0]["horizon_h"]
        b = self.plant_bands.reindex(np.digitize(plant["horizon_h"], [6, 12, 24, 48, 72, 120], right=True)).to_numpy()
        plant["p_lo"] = plant["forecast"] * (1 + b[:, 0])
        plant["p_hi"] = plant["forecast"] * (1 + b[:, 1])
        vals = areas.groupby(level=0)["validity"].agg(lambda v: "normal" if (v == "normal").all() else
                                                      ("fallback" if (v == "fallback").any() else "corrected"))
        plant["validity"] = vals
        plant["model_version"] = "+".join(m.version for m in self.models.values())
        plant["area"] = "plant"
        res = pd.concat([areas, plant])
        res["issue_time"] = issue
        res["valid_until"] = issue + pd.Timedelta(hours=MAX_FORECAST_AGE_H)
        res.index.name = "target_time"
        return res.reset_index()

    def _correct(self, out: pd.DataFrame, area, issue: pd.Timestamp, previous: pd.DataFrame | None) -> pd.DataFrame:
        """Shift the first hours by the recent relative error of the previous forecast, fading out."""
        out["correction_pct"] = 0.0
        if previous is None:
            return out
        prev = previous[previous["area"] == area.id].set_index("target_time")
        end = issue - pd.Timedelta(hours=area.data_delay_hours)
        window = pd.date_range(end - pd.Timedelta(hours=CORRECTION_WINDOW_H - 1), end, freq="h")
        h = self.history[area.id].reindex(window)
        act = h["mw"].where(h["quality"] == OK)
        fc = prev["forecast"].reindex(window) - prev["loss_added_mw"].reindex(window)
        ok = act.notna() & fc.notna()
        if ok.sum() < 3:
            return out
        rel = float((act[ok] - fc[ok]).sum() / fc[ok].sum())
        rel = float(np.clip(rel, -0.25, 0.25))
        lead = out["horizon_h"].to_numpy() + area.data_delay_hours
        adj = rel * np.exp(-lead / CORRECTION_FADE_H)
        for c in ("forecast", "p_lo", "p_hi"):
            out[c] = out[c] * (1 + adj)
        out["correction_pct"] = 100 * adj
        if abs(adj[0]) > 0.005 and (out["validity"] == "normal").all():
            out["validity"] = "corrected"
        return out
