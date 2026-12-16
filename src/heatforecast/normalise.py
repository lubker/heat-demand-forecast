"""Turn raw meter data into average power in MW per hour, with a quality flag.

Energy counters are differenced, interval energy is converted to average power,
and power readings are averaged. The two are never mixed. Faults are flagged and
excluded instead of being learned.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import AreaConfig

OK, FILLED, INVALID = 0, 1, 2
QUALITY_NAMES = {OK: "ok", FILLED: "filled", INVALID: "invalid"}


def _dedupe(raw: pd.DataFrame) -> pd.Series:
    s = raw["value"]
    return s[~s.index.duplicated(keep="first")].sort_index()


def _flag_spikes(mw: pd.Series, window: int = 168, k: float = 2.5) -> pd.Series:
    """Gross faults only: negative values or values far above the recent high (spikes, unit errors).

    Genuine drops (a sunny summer noon, an industry weekend) must not be flagged, so the test
    is against the rolling 95th percentile, not against a rolling median.
    """
    high = mw.rolling(window, center=True, min_periods=24).quantile(0.95)
    return (mw > k * high) | (mw < 0)


def _flag_stuck(mw: pd.Series, hours: int = 6) -> pd.Series:
    same = mw.diff().abs() < 1e-9
    run = same.groupby((~same).cumsum()).cumsum()
    return run >= hours


def to_average_mw(raw: pd.DataFrame, area: AreaConfig, storage_mwh: pd.Series | None = None) -> pd.DataFrame:
    """Return columns mw and quality on a complete hourly UTC index."""
    s = _dedupe(raw)
    full = pd.date_range(s.index.min().floor("h"), s.index.max().floor("h"), freq="h")

    if area.unit == "MW":
        mw = s.resample("h").mean().reindex(full)
    elif area.unit in ("kWh", "MWh"):
        factor = 1000.0 if area.unit == "kWh" else 1.0
        mw = (s.resample("h").sum(min_count=1) / factor).reindex(full)
    elif area.unit == "MWh_counter":
        counter = s.reindex(full)
        diff = counter.diff()
        if area.counter_rollover_mwh:
            # Only a large negative step is a rollover; a small one is a meter fault.
            rolled = diff < -0.5 * area.counter_rollover_mwh
            diff = diff.where(~rolled, diff + area.counter_rollover_mwh)
        # A difference is only valid between two consecutive hourly readings; after a gap it is unknown.
        mw = diff.where(counter.notna() & counter.shift(1).notna())
    else:
        raise ValueError(f"unknown unit {area.unit}")

    if area.meter == "production" and storage_mwh is not None:
        # Production includes heat sent into storage: demand = production - change in storage content.
        d_store = storage_mwh.reindex(full).diff()
        mw = mw - d_store

    bad = _flag_spikes(mw) | _flag_stuck(mw)
    quality = pd.Series(OK, index=full)
    quality[mw.isna()] = INVALID
    quality[bad.fillna(False)] = INVALID
    mw = mw.where(quality == OK)

    # Fill short gaps (up to 3 hours) by interpolation and mark them as filled.
    filled = mw.interpolate(limit=3, limit_area="inside")
    quality[(quality == INVALID) & filled.notna()] = FILLED
    return pd.DataFrame({"mw": filled, "quality": quality.astype(int)}, index=full)
