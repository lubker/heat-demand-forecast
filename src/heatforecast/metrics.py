"""Accuracy measures from the specification: WAPE, MAE, bias, band coverage, by horizon."""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON_LABELS = {
    (1, 6): "1-6 h", (7, 12): "7-12 h", (13, 24): "13-24 h", (25, 48): "day 2",
    (49, 72): "day 3", (73, 120): "day 4-5", (121, 168): "day 6-7",
}


def horizon_label(h: pd.Series) -> pd.Series:
    out = pd.Series(index=h.index, dtype=object)
    for (lo, hi), name in HORIZON_LABELS.items():
        out[(h >= lo) & (h <= hi)] = name
    return pd.Categorical(out, categories=list(HORIZON_LABELS.values()), ordered=True)


def scores(df: pd.DataFrame) -> pd.Series:
    ok = df["actual"].notna() & df["forecast"].notna()
    a, f = df.loc[ok, "actual"], df.loc[ok, "forecast"]
    err = f - a
    inside = (a >= df.loc[ok, "p_lo"]) & (a <= df.loc[ok, "p_hi"])
    return pd.Series({
        "wape_pct": 100 * err.abs().sum() / a.abs().sum() if a.abs().sum() else np.nan,
        "mae_mw": err.abs().mean(),
        "bias_pct": 100 * err.sum() / a.sum() if a.sum() else np.nan,
        "coverage_pct": 100 * inside.mean(),
        "n": int(ok.sum()),
    })


def by_horizon(results: pd.DataFrame) -> pd.DataFrame:
    df = results.copy()
    df["horizon"] = horizon_label(df["horizon_h"])
    return df.groupby(["area", "horizon"], observed=True).apply(scores, include_groups=False).reset_index()


def naive_benchmarks(results: pd.DataFrame, actual_series: dict[str, pd.Series]) -> pd.DataFrame:
    """WAPE of 'same hour last week' at each horizon, the benchmark every model must beat."""
    rows = []
    for area, g in results.groupby("area"):
        s = actual_series[area]
        last_week = s.reindex(g["target_time"] - pd.Timedelta(hours=168)).to_numpy()
        h = g["horizon_h"]
        ok = g["actual"].notna() & ~np.isnan(last_week)
        err = np.abs(last_week[ok] - g.loc[ok, "actual"])
        rows.append({"area": area, "naive_last_week_wape_pct": 100 * err.sum() / g.loc[ok, "actual"].sum()})
    return pd.DataFrame(rows)
