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

## Known simplifications

* Normalisation runs on the full history once; spike detection uses a centred window, so it
  sees a few hours ahead. In production it runs incrementally.
* The backtest retrains every 14 days rather than nightly to keep the run short.
* School vacation dates are approximate; real ones belong in per-site configuration.
