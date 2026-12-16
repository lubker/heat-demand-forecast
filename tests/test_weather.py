import numpy as np
import pandas as pd

from heatforecast.weather import SyntheticWeather, simulate_weather


def test_forecast_error_grows_with_horizon():
    obs = simulate_weather("2024-01-01", "2024-12-31", 56.0, seed=1)
    wp = SyntheticWeather(obs, seed=3)
    errs = []
    for issue in pd.date_range("2024-01-10 05:00", "2024-11-30", freq="5D", tz="UTC"):
        f = wp.forecast(issue, 168)
        errs.append((f["temp_c"] - obs["temp_c"].reindex(f.index)).to_numpy())
    sd = np.nanstd(np.array(errs), axis=0)
    assert sd[:24].mean() < sd[120:].mean() / 1.5
