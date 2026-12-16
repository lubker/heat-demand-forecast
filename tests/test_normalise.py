import numpy as np
import pandas as pd

from heatforecast.config import AreaConfig
from heatforecast.normalise import INVALID, OK, to_average_mw


def _area(**kw):
    base = dict(id="a", name="a", profile="residential", meter="export", unit="MW", design_load_mw=1, dhw_mw=0.1)
    base.update(kw)
    return AreaConfig(**base)


def test_counter_rollover_and_storage():
    idx = pd.date_range("2025-01-01", periods=48, freq="h", tz="UTC")
    demand = 5.0 + 0.1 * np.sin(np.arange(48))  # real meters never read exactly constant
    store = np.tile([1.0, -1.0], 24)  # charge, discharge
    counter = np.mod(99_990 + np.cumsum(demand + store), 100_000)
    raw = pd.DataFrame({"value": counter}, index=idx)
    storage = pd.Series(100 + np.cumsum(store), index=idx)
    area = _area(meter="production", unit="MWh_counter", counter_rollover_mwh=100_000)
    out = to_average_mw(raw, area, storage)
    ok = out[out["quality"] == OK]
    assert np.allclose(ok["mw"].to_numpy(), demand[1:])
    assert len(ok) == 47


def test_kwh_duplicates_and_spike():
    idx = pd.date_range("2025-01-01", periods=200, freq="h", tz="UTC")
    vals = 3000.0 + 50 * np.sin(np.arange(200) / 3)
    vals[100] = 30000.0
    raw = pd.DataFrame({"value": vals}, index=idx)
    raw = pd.concat([raw, raw.iloc[[5]]]).sort_index()
    out = to_average_mw(raw, _area(meter="consumer", unit="kWh"))
    assert len(out) == 200
    assert out["quality"].iloc[100] != OK
    expected = (vals[99] + vals[101]) / 2000
    assert abs(out["mw"].iloc[100] - expected) < 1e-9  # filled by interpolation, flagged
