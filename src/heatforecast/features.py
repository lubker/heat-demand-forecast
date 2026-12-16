"""Build training and forecasting rows: one row per (issue time, target time).

Only information available at the issue time is used: weather as forecast at that
time, and measured demand up to the issue time minus the area's data delay.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .calendar import hourly_calendar
from .physics import effective_temperature

CAL_COLS = [
    "hour", "dow", "month", "doy", "is_holiday", "is_weekend", "is_off", "work_run_len",
    "off_period_if_bridged", "is_squeeze_day", "days_to_holiday", "days_from_holiday",
    "is_school_vacation", "is_christmas_period", "is_dst_change_day",
]
WEATHER_COLS = ["temp_c", "wind_ms", "solar_wm2"]
LAG_COLS = ["last_mw", "mean_24h", "same_hour_last_week", "same_hour_yesterday"]
TAU_FEATS = (12, 24, 48, 72)


class FeatureBuilder:
    def __init__(self, weather_provider, timezone: str, country: str, winter_week: int, horizon: int):
        self.wp = weather_provider
        self.tz = timezone
        self.country = country
        self.winter_week = winter_week
        self.horizon = horizon
        self._cal_cache: pd.DataFrame | None = None
        self._wx_cache: dict[pd.Timestamp, pd.DataFrame] = {}

    def calendar(self, index: pd.DatetimeIndex) -> pd.DataFrame:
        if self._cal_cache is None or not index.isin(self._cal_cache.index).all():
            lo = min(index.min(), self._cal_cache.index.min()) if self._cal_cache is not None else index.min()
            hi = max(index.max(), self._cal_cache.index.max()) if self._cal_cache is not None else index.max()
            full = pd.date_range(lo - pd.Timedelta(days=2), hi + pd.Timedelta(days=10), freq="h")
            self._cal_cache = hourly_calendar(full, self.tz, self.country, self.winter_week)
        return self._cal_cache.reindex(index)

    def weather_block(self, issue: pd.Timestamp) -> pd.DataFrame:
        """Observed weather for the past 10 days joined to the forecast issued at `issue`."""
        if issue in self._wx_cache:
            return self._wx_cache[issue]
        past = self.wp.observed(issue - pd.Timedelta(days=10), issue + pd.Timedelta(hours=1))[WEATHER_COLS + ["ground_c"]]
        fc = self.wp.forecast(issue, self.horizon)
        both = pd.concat([past, fc[WEATHER_COLS + ["ground_c"]]])
        both = both[~both.index.duplicated(keep="last")]
        out = fc.copy()
        for tau in TAU_FEATS:
            out[f"t_eff_{tau}"] = effective_temperature(both["temp_c"], tau).reindex(fc.index).to_numpy()
        if len(self._wx_cache) > 2000:
            self._wx_cache.clear()
        self._wx_cache[issue] = out
        return out

    def rows(self, issue: pd.Timestamp, history: pd.Series, delay_h: int) -> pd.DataFrame:
        wx = self.weather_block(issue)
        target = wx.index
        df = wx.copy()
        df["issue_time"] = issue
        cal = self.calendar(target)
        for c in CAL_COLS:
            df[c] = cal[c].to_numpy()
        avail_end = issue - pd.Timedelta(hours=delay_h)
        hist = history.loc[:avail_end]
        recent = hist.iloc[-24:] if len(hist) else hist
        df["last_mw"] = recent.dropna().iloc[-1] if recent.notna().any() else np.nan
        df["mean_24h"] = recent.mean() if len(recent) else np.nan
        for name, lag in (("same_hour_last_week", 168), ("same_hour_yesterday", 24)):
            src = target - pd.Timedelta(hours=lag)
            vals = history.reindex(src).to_numpy()
            df[name] = np.where(src <= avail_end, vals, np.nan)
        df["t_eff_issue"] = df["t_eff_24"].iloc[0]
        return df


def training_rows(fb: FeatureBuilder, history: pd.Series, issues: pd.DatetimeIndex, delay_h: int) -> pd.DataFrame:
    parts = [fb.rows(t, history, delay_h) for t in issues]
    df = pd.concat(parts)
    df["actual"] = history.reindex(df.index).to_numpy()
    return df
