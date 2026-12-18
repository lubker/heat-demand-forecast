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

## Real data

Two public datasets run through the same pipeline. Data is downloaded by the prepare scripts and never
committed. Weather forecasts are not available for either, so forecast errors are simulated on top of
observed weather, growing with lead time as in the simulator.

| Site | Data | Licence | Backtest | Plant WAPE day-ahead / day 5 | Naive (last week) |
| --- | --- | --- | --- | --- | --- |
| Sønderborg, DK | 7 plants, 15 min, 2016-2019 ([Zenodo](https://doi.org/10.5281/zenodo.7972964)); weather NOAA ISD station 06118 | CC BY 4.0 | 2019, trained on 2016-2018 | 6.4 % / 10.5 % | 16.5 % |
| Ulm, DE | Aggregate network load and weather, hourly, 2014-2022 ([deepDHC](https://github.com/finkenrm/deepDHC-user-guide)) | MIT-style, written for software | Oct 2021 - Sep 2022, 3-year window | 8.2 % / 11.0 % | 18.7 % |

```bash
python scripts/prepare_sonderborg.py        # downloads from Zenodo and NOAA into data/sonderborg
heatforecast --config config/sonderborg.yaml --data data/sonderborg backtest --start 2019-01-01 --end 2019-12-24
python scripts/prepare_ulm.py               # downloads from GitHub into data/ulm
heatforecast --config config/ulm.yaml --data data/ulm backtest --start 2021-10-01 --end 2022-09-27
```

In Sønderborg, plants 5 and 6 are treated as separate small networks and the other plants as the city
network. That grouping is an assumption; the dataset does not say which plants share a network.
Neither dataset has solar radiation, so that input is zero there.

Run one backtest at a time: LightGBM uses all cores, and two runs side by side slow each other down
many times over.

## Known simplifications

* Normalisation runs on the full history once; spike detection uses a centred window, so it
  sees a few hours ahead. In production it runs incrementally.
* The backtest retrains every 14 days rather than nightly to keep the run short.
* School vacation dates are approximate; real ones belong in per-site configuration.
