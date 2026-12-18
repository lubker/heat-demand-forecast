"""Calendar features, including the shape of holiday periods.

A holiday matters not only by itself: when it leaves one or two working days
before a weekend, many people take the whole period off. Each working day is
therefore described by the run of working days it belongs to and by how long
the off period becomes if that run is taken as vacation. Because the features
are general, the model learns from every holiday at once.
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache

import holidays
import numpy as np
import pandas as pd

CAP_DAYS = 14


@lru_cache(maxsize=32)
def _holiday_dates(country: str, years: tuple[int, ...]) -> frozenset[dt.date]:
    """`country` is an ISO code, optionally with a region: "DK", "DE-BW"."""
    code, _, subdiv = country.partition("-")
    days = set(holidays.country_holidays(code, subdiv=subdiv or None, years=list(years)).keys())
    if country == "DK":
        # De facto days off in Denmark that are not statutory holidays.
        for y in years:
            days.update({dt.date(y, 12, 24), dt.date(y, 12, 31), dt.date(y, 6, 5)})
    return frozenset(days)


def _easter(year: int) -> dt.date:
    return next(d for d, n in holidays.DK(years=year).items() if n == "Påskedag")


def school_vacation_days(years: list[int], winter_week: int = 7) -> set[dt.date]:
    """Approximate Danish school vacations. Real dates vary by municipality and belong in site config."""
    out: set[dt.date] = set()
    for y in years:
        for week in (winter_week, 42):
            monday = dt.date.fromisocalendar(y, week, 1)
            out.update(monday + dt.timedelta(days=i) for i in range(5))
        # Summer: from the last Saturday of June for about six weeks.
        d = dt.date(y, 6, 30)
        while d.weekday() != 5:
            d -= dt.timedelta(days=1)
        out.update(d + dt.timedelta(days=i) for i in range(44))
        # Easter: Monday to Wednesday before Maundy Thursday.
        e = _easter(y)
        out.update(e - dt.timedelta(days=i) for i in (6, 5, 4))
        # Christmas break.
        out.update(dt.date(y, 12, d) for d in range(21, 32))
        out.update(dt.date(y, 1, d) for d in range(1, 3))
    return out


def daily_calendar(start: dt.date, end: dt.date, country: str = "DK", winter_week: int = 7) -> pd.DataFrame:
    """One row per local date with day-level features, including holiday-period shape."""
    pad = dt.timedelta(days=CAP_DAYS + 7)
    days = pd.date_range(start - pad, end + pad, freq="D")
    years = tuple(sorted({d.year for d in days}))
    hol = _holiday_dates(country, years)
    # School vacation rules are only built in for Denmark; elsewhere they belong in site config.
    vac = school_vacation_days(list(years), winter_week) if country == "DK" else set()

    dates = [d.date() for d in days]
    is_holiday = np.array([d in hol for d in dates])
    is_weekend = np.array([d.weekday() >= 5 for d in dates])
    is_off = is_holiday | is_weekend
    n = len(dates)

    # Runs of consecutive working or off days.
    run_id = np.concatenate([[0], np.cumsum(is_off[1:] != is_off[:-1])])
    run_len = pd.Series(run_id).map(pd.Series(run_id).value_counts()).to_numpy()

    work_run = np.where(~is_off, run_len, 0)
    # Off period if a short working run is bridged: neighbouring off runs + the working run itself.
    bridged = np.zeros(n, dtype=int)
    runs = pd.DataFrame({"run": run_id, "off": is_off, "len": run_len}).drop_duplicates("run").set_index("run")
    for r, row in runs.iterrows():
        if row["off"]:
            continue
        prev_len = runs["len"].get(r - 1, 0)
        next_len = runs["len"].get(r + 1, 0)
        bridged[run_id == r] = prev_len + row["len"] + next_len
    # Off days: length of their own off period.
    bridged = np.where(is_off, run_len, bridged)

    # Holiday proximity (statutory and de facto holidays only, not ordinary weekends).
    idx = np.arange(n)
    hol_idx = idx[is_holiday]
    if len(hol_idx):
        nxt = np.searchsorted(hol_idx, idx, side="left")
        prv = np.searchsorted(hol_idx, idx, side="right") - 1
        to_h = np.where(nxt < len(hol_idx), hol_idx[np.minimum(nxt, len(hol_idx) - 1)] - idx, CAP_DAYS)
        from_h = np.where(prv >= 0, idx - hol_idx[np.maximum(prv, 0)], CAP_DAYS)
    else:
        to_h = from_h = np.full(n, CAP_DAYS)

    # Short working runs next to a holiday are the classic vacation days.
    near_holiday = (np.minimum(to_h, from_h) <= 4)
    is_squeeze = (~is_off) & (work_run <= 2) & near_holiday

    xmas = np.array([(d.month == 12 and d.day >= 20) or (d.month == 1 and d.day <= 2) for d in dates])

    df = pd.DataFrame(
        {
            "is_holiday": is_holiday.astype(int),
            "is_weekend": is_weekend.astype(int),
            "is_off": is_off.astype(int),
            "work_run_len": work_run,
            "off_period_if_bridged": np.minimum(bridged, CAP_DAYS),
            "is_squeeze_day": is_squeeze.astype(int),
            "days_to_holiday": np.minimum(to_h, CAP_DAYS),
            "days_from_holiday": np.minimum(from_h, CAP_DAYS),
            "is_school_vacation": np.array([d in vac for d in dates]).astype(int),
            "is_christmas_period": xmas.astype(int),
        },
        index=pd.Index(dates, name="date"),
    )
    return df.loc[start:end]


def hourly_calendar(index_utc: pd.DatetimeIndex, tz: str = "Europe/Copenhagen", country: str = "DK",
                    winter_week: int = 7) -> pd.DataFrame:
    """Calendar features for each UTC timestamp, evaluated in local time."""
    local = index_utc.tz_convert(tz)
    dates = local.date
    day = daily_calendar(min(dates), max(dates), country, winter_week)
    feats = day.reindex(dates).set_index(index_utc)
    feats.insert(0, "hour", local.hour)
    feats.insert(1, "dow", local.dayofweek)
    feats.insert(2, "month", local.month)
    feats.insert(3, "doy", local.dayofyear)
    offset = pd.Series(local.map(lambda t: t.utcoffset().total_seconds() / 3600), index=index_utc)
    day_off = offset.groupby(pd.Index(dates)).transform("nunique")
    feats["is_dst_change_day"] = (day_off.to_numpy() > 1).astype(int)
    return feats
