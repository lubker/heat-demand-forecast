"""Prepare the public Sønderborg (Denmark) district heating dataset as a real-data site.

Load: "Network Data of the District Heating System for the city of Sønderborg from
2016-2019", Sønderborg Varme A/S, Zenodo 2023, doi:10.5281/zenodo.7972964, CC BY 4.0.
Seven plants, heat load in MW at 15-minute resolution.

Weather: NOAA Integrated Surface Database, station 06118 (Sønderborg airport),
hourly temperature and wind, from the public noaa-global-hourly-pds bucket.

The plants are grouped into distribution areas (see AREAS). Plants 5 and 6 run all
year and follow the season like separate small networks; the rest are taken as the
city network. That grouping is an assumption to confirm with Sønderborg Varme.

Usage:  python scripts/prepare_sonderborg.py [--src folder-with-csvs] [--out data/sonderborg]
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

YEARS = range(2016, 2020)
ZENODO = "https://zenodo.org/api/records/7972964/files/sfjv_dhs_data_{y}.csv/content"
ISD = "https://noaa-global-hourly-pds.s3.amazonaws.com/{y}/06118099999.csv"
AREAS = {"city": [1, 2, 3, 4, 7], "plant5": [5], "plant6": [6]}
TZ_DATA = "Europe/Copenhagen"  # timestamps in the source are local time


def fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=600) as r:
            path.write_bytes(r.read())
    return path


def load_plants(src: Path) -> pd.DataFrame:
    frames = [pd.read_csv(fetch(ZENODO.format(y=y), src / f"sfjv_{y}.csv"), sep=";") for y in YEARS]
    d = pd.concat(frames)
    t = pd.to_datetime(d.pop("date"))
    # Local time without offset: the repeated hour in October is ambiguous, the skipped one in March missing.
    t = t.dt.tz_localize(TZ_DATA, ambiguous="NaT", nonexistent="NaT")
    d.index = t
    d = d[d.index.notna()]
    d = d[~d.index.duplicated()].sort_index()
    return d[[c for c in d.columns if c.endswith("heat_load")]]


def parse_isd(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, usecols=["DATE", "TMP", "WND"], dtype=str)
    t = pd.to_datetime(d["DATE"], utc=True)
    tmp = d["TMP"].str.split(",", expand=True)
    temp = pd.to_numeric(tmp[0], errors="coerce") / 10.0
    temp[(tmp[0] == "+9999") | ~tmp[1].isin(["0", "1", "4", "5", "9", "A", "C", "I", "M", "P", "R", "U"])] = np.nan
    wnd = d["WND"].str.split(",", expand=True)
    wind = pd.to_numeric(wnd[3], errors="coerce") / 10.0
    wind[wnd[3] == "9999"] = np.nan
    w = pd.DataFrame({"temp_c": temp.to_numpy(), "wind_ms": wind.to_numpy()}, index=t)
    return w.resample("h").mean()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="data/sonderborg_src")
    p.add_argument("--out", default="data/sonderborg")
    args = p.parse_args()
    src, out = Path(args.src), Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)

    plants = load_plants(src)
    for area, nums in AREAS.items():
        cols = [f"plant{n}_heat_load" for n in nums]
        mw = plants[cols].sum(axis=1, min_count=len(cols))
        mw.tz_convert("UTC").to_frame("value").rename_axis("time").to_parquet(out / "raw" / f"{area}.parquet")

    w = pd.concat([parse_isd(fetch(ISD.format(y=y), src / f"isd_{y}.csv")) for y in YEARS])
    w = w[~w.index.duplicated()].asfreq("h")
    w = w.interpolate(limit=6).ffill().bfill()
    w["solar_wm2"] = 0.0  # not in the station data
    w["ground_c"] = w["temp_c"].rolling("30D", min_periods=24).mean().clip(lower=2.0).bfill()
    w.to_parquet(out / "weather.parquet")
    total = plants.sum(axis=1).resample("h").mean()
    print(f"{len(w):,} weather hours; load {total.index.min():%Y-%m-%d} to {total.index.max():%Y-%m-%d}, "
          f"mean {total.mean():.1f} MW, peak {total.max():.1f} MW -> {out}")


if __name__ == "__main__":
    main()
