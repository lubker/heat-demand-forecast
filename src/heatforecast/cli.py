"""Command line: simulate a site, run the backtest, write results for the web interface."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from .backtest import run_backtest
from .config import load_config
from .forecaster import SiteForecaster
from .metrics import by_horizon
from .simulator import simulate
from .sources import LocalDataSource
from .weather import SyntheticWeather


def cmd_simulate(args) -> None:
    cfg = load_config(args.config)
    res = simulate(cfg)
    res.save(args.data)
    print(f"simulated {len(res.truth):,} hours for {len(cfg.areas)} areas into {args.data}")


def cmd_backtest(args) -> None:
    cfg = load_config(args.config)
    src = LocalDataSource(args.data)
    wp = SyntheticWeather(src.weather(), seed=args.weather_seed)
    fc = SiteForecaster(cfg, src, wp)
    truth = src.truth()
    t0 = time.time()
    res, log = run_backtest(fc, args.start, args.end, retrain_days=args.retrain_days,
                            actuals={"plant": truth["plant"]} if truth is not None else None)
    out = Path(args.data)
    res.to_parquet(out / "backtest_forecasts.parquet")
    log.to_parquet(out / "backtest_learning_log.parquet")
    for a in cfg.areas:
        fc.history[a.id].to_parquet(out / f"normalised_{a.id}.parquet")
    summary = by_horizon(res)
    summary.to_parquet(out / "backtest_scores.parquet")
    pd.set_option("display.width", 160)
    print(summary.round(2).to_string(index=False))
    print(f"done in {time.time() - t0:.0f} s")


def main() -> None:
    p = argparse.ArgumentParser(prog="heatforecast")
    p.add_argument("--config", default="config/demo_site.yaml")
    p.add_argument("--data", default="data/demo")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("simulate").set_defaults(func=cmd_simulate)
    b = sub.add_parser("backtest")
    b.add_argument("--start", default="2025-01-01")
    b.add_argument("--end", default="2025-12-24")
    b.add_argument("--retrain-days", type=int, default=14)
    b.add_argument("--weather-seed", type=int, default=7)
    b.set_defaults(func=cmd_backtest)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
