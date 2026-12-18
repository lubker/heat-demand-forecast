"""Prepare the public Ulm district heating dataset as a real-data site for the POC.

Source: deepDHC user guide, University of Applied Sciences Kempten
(https://github.com/finkenrm/deepDHC-user-guide, data/data.csv). Hourly aggregate
heat load in MW and weather observations for Ulm, Germany, 2014-09 to 2022-10.
Cite: Leiprecht et al., Energy Reports 7 (2021), doi:10.1016/j.egyr.2021.08.140.
The upstream licence is MIT-style and written for software; check it before any
use beyond internal evaluation. The data is downloaded, never committed here.

Usage:  python scripts/prepare_ulm.py [path/to/data.csv] [--out data/ulm]
"""

from __future__ import annotations

import argparse
import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/finkenrm/deepDHC-user-guide/main/data/data.csv"
LIMITS = {"Load_MW": (0, 60), "Temperature": (-35, 45), "Windspeed": (0, 40)}


def repair_scaled(s: pd.Series, lo: float, hi: float) -> pd.Series:
    """The source has isolated values scaled by 1000; divide those back."""
    bad = (s < lo) | (s > hi)
    fixed = s.where(~bad, s / 1000.0)
    return fixed.where((fixed >= lo) & (fixed <= hi))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="?")
    p.add_argument("--out", default="data/ulm")
    args = p.parse_args()
    if args.csv:
        raw = pd.read_csv(args.csv, index_col=0)
    else:
        with urllib.request.urlopen(URL, timeout=120) as r:
            raw = pd.read_csv(io.BytesIO(r.read()), index_col=0)
    raw.index = pd.to_datetime(raw["MESS_DATUM"], utc=True)
    raw.index.name = "time"
    cols = {c: repair_scaled(raw[c].astype(float), *lim) for c, lim in LIMITS.items()}

    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    cols["Load_MW"].to_frame("value").to_parquet(out / "raw" / "ulm.parquet")
    temp = cols["Temperature"].interpolate(limit=6)
    weather = pd.DataFrame({
        "temp_c": temp,
        "wind_ms": cols["Windspeed"].interpolate(limit=6),
        "solar_wm2": 0.0,  # not in the dataset
        # Ground temperature is not measured: approximate it by a 30-day mean of air temperature.
        "ground_c": temp.rolling("30D", min_periods=24).mean().clip(lower=2.0),
    }).ffill().bfill()
    weather.to_parquet(out / "weather.parquet")
    print(f"{len(weather):,} hours, {weather.index.min():%Y-%m-%d} to {weather.index.max():%Y-%m-%d}, "
          f"load {cols['Load_MW'].min():.1f}-{cols['Load_MW'].max():.1f} MW, "
          f"{int(cols['Load_MW'].isna().sum())} invalid load values -> {out}")


if __name__ == "__main__":
    main()
