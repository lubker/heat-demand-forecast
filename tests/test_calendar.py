import datetime as dt

from heatforecast.calendar import daily_calendar


def test_christmas_2025_squeeze_days():
    d = daily_calendar(dt.date(2025, 12, 18), dt.date(2026, 1, 4))
    # 22-23 Dec sit between a weekend and Christmas Eve: short working run, likely vacation.
    assert d.loc[dt.date(2025, 12, 22), "work_run_len"] == 2
    assert d.loc[dt.date(2025, 12, 22), "is_squeeze_day"] == 1
    assert d.loc[dt.date(2025, 12, 24), "is_off"] == 1  # de facto day off
    assert d.loc[dt.date(2025, 12, 19), "is_squeeze_day"] == 0


def test_friday_after_ascension_is_a_bridge_day():
    d = daily_calendar(dt.date(2025, 5, 26), dt.date(2025, 6, 1))
    fri = d.loc[dt.date(2025, 5, 30)]
    assert fri["work_run_len"] == 1
    assert fri["off_period_if_bridged"] == 4  # Thursday to Sunday
    assert fri["is_squeeze_day"] == 1


def test_regional_holidays_germany():
    d = daily_calendar(dt.date(2022, 1, 5), dt.date(2022, 1, 7), country="DE-BW")
    assert d.loc[dt.date(2022, 1, 6), "is_holiday"] == 1  # Epiphany, Baden-Wuerttemberg only
    assert d["is_school_vacation"].sum() == 0  # school vacations are built in for Denmark only
