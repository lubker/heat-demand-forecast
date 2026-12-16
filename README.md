# Heat demand forecast (POC)

Forecasts the heat a district heating plant must deliver at its plant boundary, in MW,
for the next 7 days at hourly resolution. One model per distribution area, plus the plant
total. Runs locally on simulated data, behind the same interfaces the cloud version will use.

Design and plan: see the project design doc, *Heat Forecast: Calculation design and development plan*.

## Quick start

```bash
pip install -e ".[app,dev]"
heatforecast simulate              # three years of simulated plant data into data/demo
heatforecast backtest              # rolling-origin backtest over 2025 with self-learning (about 10 min)
streamlit run app/streamlit_app.py # web interface
pytest
```

## How it works

| Step | Module | What it does |
| --- | --- | --- |
| Configuration | `config.py`, `config/demo_site.yaml` | Areas, meter types, horizon and loss model are data, not code |
| Simulator | `simulator.py`, `weather.py` | Synthetic town with three areas, Danish weather, forecast errors that grow with lead time, scripted events |
| Normalisation | `normalise.py` | MW, kWh and MWh counters to average MW per hour; rollover, storage, duplicates, spikes, quality flags |
| Calendar | `calendar.py` | Danish holidays, school vacations, and the shape of holiday periods (squeeze days, bridged off periods) |
| Features | `features.py` | One row per issue time and target time, using only what was known at the issue time |
| Baseline | `models/baseline.py` | Degree-hours on effective temperature, wind and sun, plus a daily profile |
| Area model | `models/area.py` | Baseline plus LightGBM correction; bands calibrated per horizon from out-of-sample errors |
| Site forecaster | `forecaster.py` | Area forecasts, loss added only for consumer-metered areas, plant total, short-term correction |
| Backtest | `backtest.py` | Daily forecasts over a year, scheduled retraining, validation gate, drift alerts |
| Web interface | `app/streamlit_app.py` | Forecast, inputs, accuracy, learning and simulator views |

The four boundaries in `interfaces.py` (DataSource, WeatherProvider, ForecastSink, ModelStore)
are what change for the cloud: Insight Data API, a weather provider and a model registry.

## First results (simulated data, backtest over 2025)

Plant total, WAPE by horizon: 3.4 % at 1-6 h, 3.8 % at 13-24 h, 5.7 % on day 2, 10.0 % on days 4-5,
12.1 % on days 6-7. Bias stays within ±0.7 %. The naive "same hour last week" forecast scores about 27 %.

These numbers show the pipeline works; they say little about real accuracy, because the model learns
the simulator's own assumptions. Real plant history is the next step.

The self-learning loop catches the scripted new-district connection in March 2025 through drift alerts
and level tracking; without level tracking the north area ran about 4-8 % low for the rest of the year.

## Known simplifications

* Normalisation runs on the full history once; spike detection uses a centred window, so it
  sees a few hours ahead. In production it runs incrementally.
* The backtest retrains every 14 days rather than nightly to keep the run short.
* School vacation dates are approximate; real ones belong in per-site configuration.
