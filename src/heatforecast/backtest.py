"""Rolling-origin backtest with self-learning switched on.

Every day one forecast is issued using only what was known at that time. Models
retrain on a schedule; a retrained model goes live only if its out-of-sample error
beats the live model's recent error. A drift alert triggers an early retrain.
"""

from __future__ import annotations

import time
from dataclasses import asdict

import numpy as np
import pandas as pd

from .forecaster import LearningEvent, SiteForecaster

DRIFT_WINDOW_DAYS = 7
DRIFT_FACTOR = 1.6
GATE_TOLERANCE = 1.05


def _recent_wape(results: list[pd.DataFrame], area: str, until: pd.Timestamp, days: int, max_h: int = 48) -> float:
    if not results:
        return np.nan
    df = pd.concat(results[-(days + 2):])
    df = df[(df["area"] == area) & (df["horizon_h"] <= max_h) & (df["target_time"] <= until)
            & (df["target_time"] > until - pd.Timedelta(days=days))].dropna(subset=["actual"])
    if df.empty:
        return np.nan
    return 100 * (df["forecast"] - df["actual"]).abs().sum() / df["actual"].abs().sum()


def run_backtest(fc: SiteForecaster, start: str, end: str, retrain_days: int = 14,
                 actuals: dict[str, pd.Series] | None = None, progress: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (forecast results with actuals, learning log)."""
    t0 = time.time()
    s = pd.Timestamp(start, tz="UTC")
    e = pd.Timestamp(end, tz="UTC")
    fc.fit(s)
    last_train = {a.id: s for a in fc.cfg.areas}
    issues = pd.date_range(s + pd.Timedelta(hours=fc.cfg.issue_hour_utc), e, freq="D")
    results: list[pd.DataFrame] = []
    previous = None
    for i, issue in enumerate(issues):
        for a in fc.cfg.areas:
            known = issue - pd.Timedelta(hours=a.data_delay_hours)
            live = fc.models[a.id]
            recent = _recent_wape(results, a.id, known, DRIFT_WINDOW_DAYS)
            drift = np.isfinite(recent) and recent > DRIFT_FACTOR * 100 * live.holdout_wape_48h
            due = issue - last_train[a.id] >= pd.Timedelta(days=retrain_days)
            if drift:
                fc.log.append(LearningEvent(issue, a.id, "drift_alert",
                                            f"recent WAPE {recent:.1f} % vs expected {100 * live.holdout_wape_48h:.1f} %", recent))
            if due or (drift and issue - last_train[a.id] >= pd.Timedelta(days=3)):
                cand = fc.train_area(a.id, issue)
                live_recent = _recent_wape(results, a.id, known, 28)
                bar = live_recent if np.isfinite(live_recent) else 100 * live.holdout_wape_48h
                if drift or 100 * cand.holdout_wape_48h <= GATE_TOLERANCE * bar:
                    fc.models[a.id] = cand
                    fc.log.append(LearningEvent(issue, a.id, "accepted",
                                                f"{cand.version}: {100 * cand.holdout_wape_48h:.1f} % vs live {bar:.1f} %",
                                                100 * cand.holdout_wape_48h))
                    fc._fit_plant_bands()
                else:
                    fc.log.append(LearningEvent(issue, a.id, "rejected",
                                                f"{cand.version}: {100 * cand.holdout_wape_48h:.1f} % vs live {bar:.1f} %",
                                                100 * cand.holdout_wape_48h))
                last_train[a.id] = issue
        if i % 14 == 0 and i >= 45:
            window = _attach_actuals(pd.concat(results[-90:]), fc, actuals)
            fc.refresh_plant_bands(window[window["target_time"] <= issue])
        out = fc.forecast(issue, previous)
        previous = out
        results.append(_attach_actuals(out, fc, actuals))
        if progress and i % 30 == 0:
            print(f"  {issue:%Y-%m-%d}  {time.time() - t0:5.0f} s", flush=True)
    # Fill actuals that arrived after their forecast was made.
    res = _attach_actuals(pd.concat(results, ignore_index=True), fc, actuals)
    log = pd.DataFrame([asdict(x) for x in fc.log])
    return res, log


def _attach_actuals(df: pd.DataFrame, fc: SiteForecaster, actuals: dict[str, pd.Series] | None) -> pd.DataFrame:
    df = df.copy()
    df["actual"] = np.nan
    for area in sorted(df["area"].unique(), key=lambda a: a == "plant"):  # plant last
        m = df["area"] == area
        if actuals is not None and area in actuals:
            s = actuals[area]
        elif area == "plant":
            # No independent plant measurement: the plant actual is the sum of the area actuals.
            key = ["issue_time", "target_time"]
            areas = df[df["area"] != "plant"].groupby(key)["actual"].sum(min_count=len(fc.cfg.areas))
            idx = pd.MultiIndex.from_frame(df.loc[m, key])
            df.loc[m, "actual"] = areas.reindex(idx).to_numpy()
            continue
        else:
            s = fc.series(area)
        df.loc[m, "actual"] = s.reindex(df.loc[m, "target_time"]).to_numpy()
        if area != "plant" and not fc.cfg.area(area).includes_loss and (actuals is None or area not in actuals):
            df.loc[m, "actual"] += df.loc[m, "loss_added_mw"].to_numpy()
    return df
