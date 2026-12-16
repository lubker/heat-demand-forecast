"""Forecast model for one distribution area: physics baseline plus a learned correction.

The correction model (LightGBM) predicts the gap between baseline and actual from
calendar, forecast weather, horizon and recent demand. Prediction bands come from
out-of-sample errors, calibrated separately for each horizon bucket, so they widen
as far as history shows they should.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..features import CAL_COLS, LAG_COLS, TAU_FEATS, WEATHER_COLS
from .baseline import BaselineModel

HORIZON_BUCKETS = [0, 6, 12, 24, 48, 72, 120, 168]
LEVEL_DAYS = 14
LEVEL_LIMITS = (0.7, 1.4)
FEATURES = (
    CAL_COLS + WEATHER_COLS + [f"t_eff_{t}" for t in TAU_FEATS] + LAG_COLS
    + ["horizon_h", "t_eff_issue", "baseline", "last_ratio", "level"]
)
LGB_PARAMS = dict(
    objective="regression_l1", learning_rate=0.05, num_leaves=31, min_data_in_leaf=60,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=4,
)


def horizon_bucket(h) -> np.ndarray:
    return np.digitize(np.asarray(h), HORIZON_BUCKETS[1:-1], right=True)


def band_table(residual: pd.Series, horizon: pd.Series, q: tuple[float, float]) -> pd.DataFrame:
    """Empirical residual quantiles per horizon bucket, as a share of the forecast level."""
    df = pd.DataFrame({"r": residual.to_numpy(), "b": horizon_bucket(horizon)})
    tab = df.groupby("b")["r"].quantile(list(q)).unstack()
    tab.columns = ["lo", "hi"]
    return tab.reindex(range(len(HORIZON_BUCKETS) - 1)).ffill().bfill()


@dataclass
class AreaModel:
    area_id: str
    quantiles: tuple[float, float] = (0.1, 0.9)
    num_rounds: int = 250
    baseline: BaselineModel = field(default_factory=BaselineModel)
    booster: lgb.Booster | None = None
    bands: pd.DataFrame | None = None
    version: str = ""
    trained_until: pd.Timestamp | None = None
    holdout_wape: float = np.nan
    holdout_wape_48h: float = np.nan  # the horizon range used for drift checks and the retrain gate

    # -- level tracking --------------------------------------------------------
    def level_series(self, y: pd.Series, weather_obs: pd.DataFrame, cal: pd.DataFrame) -> pd.Series:
        """Actual over baseline across the last LEVEL_DAYS days, at every hour, using only the past.

        This is how structural change (new consumers connected, renovations) reaches the
        forecast within days: the baseline is scaled by the recent level, and the learned
        correction works on top of it.
        """
        base = pd.Series(self.baseline.predict(weather_obs.reindex(y.index), cal.reindex(y.index)), index=y.index)
        ok = y.notna()
        num = y.where(ok, 0.0).rolling(f"{LEVEL_DAYS}D").sum()
        den = base.where(ok, 0.0).rolling(f"{LEVEL_DAYS}D").sum()
        return (num / den).clip(*LEVEL_LIMITS)

    def level_at(self, y: pd.Series, weather_obs: pd.DataFrame, cal: pd.DataFrame, t: pd.Timestamp) -> float:
        lo = t - pd.Timedelta(days=LEVEL_DAYS + 4)
        ys = y.loc[lo:t]
        if ys.notna().sum() < 24:
            return 1.0
        lv = self.level_series(ys, weather_obs.loc[lo - pd.Timedelta(days=4):t], cal)
        return float(lv.iloc[-1]) if np.isfinite(lv.iloc[-1]) else 1.0

    # -- fitting -------------------------------------------------------------
    def _prepare(self, rows: pd.DataFrame) -> pd.DataFrame:
        rows = rows.copy()
        if "level" not in rows:
            rows["level"] = 1.0
        rows["level"] = rows["level"].fillna(1.0)
        rows["baseline"] = rows["level"] * self.baseline.predict(
            rows[WEATHER_COLS], rows, rows[f"t_eff_{int(self.baseline.tau)}"].to_numpy()
        )
        rows["last_ratio"] = rows["last_mw"] / rows["baseline"].groupby(rows["issue_time"]).transform("first")
        return rows

    def _train_booster(self, rows: pd.DataFrame, weights: np.ndarray) -> lgb.Booster:
        ok = rows["actual"].notna().to_numpy()
        ds = lgb.Dataset(
            rows.loc[ok, FEATURES], (rows["actual"] - rows["baseline"])[ok], weight=weights[ok], free_raw_data=True
        )
        return lgb.train(LGB_PARAMS, ds, num_boost_round=self.num_rounds)

    def fit(self, history: pd.Series, weather_obs: pd.DataFrame, cal_hist: pd.DataFrame, rows: pd.DataFrame,
            holdout_days: int = 60, delay_h: int = 0) -> "AreaModel":
        hist_ok = history.dropna()
        # Fit the baseline on the last two years, so an old level does not dominate.
        recent = history.loc[history.index.max() - pd.Timedelta(days=730):]
        self.baseline = BaselineModel().fit(recent, weather_obs.reindex(recent.index), cal_hist.reindex(recent.index))
        level = self.level_series(history, weather_obs, cal_hist)
        rows = rows.copy()
        rows["level"] = level.reindex(rows["issue_time"] - pd.Timedelta(hours=delay_h)).to_numpy()
        rows = self._prepare(rows)
        age_days = (rows["issue_time"].max() - rows["issue_time"]).dt.days.to_numpy()
        weights = np.where(age_days < 90, 3.0, 1.0)  # recent behaviour counts more

        # Out-of-sample errors on the last weeks calibrate the bands per horizon.
        cut = rows["issue_time"].max() - pd.Timedelta(days=holdout_days)
        train, hold = rows[rows["issue_time"] <= cut], rows[rows["issue_time"] > cut]
        b = self._train_booster(train, weights[(rows["issue_time"] <= cut).to_numpy()])
        pred = hold["baseline"] + b.predict(hold[FEATURES])
        ok = hold["actual"].notna()
        rel = ((hold["actual"] - pred) / pred.clip(lower=0.1))[ok]
        self.bands = band_table(rel, hold.loc[ok, "horizon_h"], self.quantiles)
        self.holdout_wape = float((hold["actual"] - pred)[ok].abs().sum() / hold["actual"][ok].abs().sum())
        short = ok & (hold["horizon_h"] <= 48)
        self.holdout_wape_48h = float((hold["actual"] - pred)[short].abs().sum() / hold["actual"][short].abs().sum())
        self.holdout_pred = pd.DataFrame({"pred": pred[ok], "actual": hold["actual"][ok],
                                          "horizon_h": hold.loc[ok, "horizon_h"], "issue_time": hold.loc[ok, "issue_time"]})

        self.booster = self._train_booster(rows, weights)
        self.trained_until = hist_ok.index.max()
        self.version = f"{self.area_id}-{self.trained_until:%Y%m%d}-{int(time.time()) % 100000}"
        return self

    # -- forecasting ---------------------------------------------------------
    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        rows = self._prepare(rows)
        out = pd.DataFrame(index=rows.index)
        out["horizon_h"] = rows["horizon_h"].to_numpy()
        out["baseline"] = rows["baseline"].to_numpy()
        if self.booster is not None:
            out["forecast"] = np.clip(rows["baseline"] + self.booster.predict(rows[FEATURES]), 0.0, None)
            out["validity"] = "normal"
        else:
            out["forecast"] = rows["baseline"]
            out["validity"] = "fallback"
        b = self.bands.reindex(horizon_bucket(out["horizon_h"])).to_numpy()
        out["p_lo"] = np.clip(out["forecast"] * (1 + b[:, 0]), 0.0, None)
        out["p_hi"] = out["forecast"] * (1 + b[:, 1])
        out["model_version"] = self.version
        return out
