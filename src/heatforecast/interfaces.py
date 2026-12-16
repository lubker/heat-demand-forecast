"""The four boundaries between the forecast and the outside world.

The POC implements them with local files and the simulator. In the cloud the same
protocols are implemented against the Insight Data API, a weather provider and a
model registry, and no forecasting code changes.
"""

from __future__ import annotations

from typing import Protocol

import pandas as pd


class DataSource(Protocol):
    def raw_measurements(self, area_id: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Raw meter readings for an area: index = UTC timestamp, column 'value' in the area's unit."""

    def storage_energy(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series | None:
        """Thermal storage content in MWh, for production-metered areas. None if there is no storage."""


class WeatherProvider(Protocol):
    def observed(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Hourly observations: temp_c, wind_ms, solar_wm2, ground_c."""

    def forecast(self, issue_time: pd.Timestamp, horizon_hours: int) -> pd.DataFrame:
        """Forecast as issued at issue_time: index = target time, same columns as observed()."""


class ForecastSink(Protocol):
    def write(self, forecast: pd.DataFrame) -> None:
        """Store one issued forecast (all areas and the plant total)."""


class ModelStore(Protocol):
    def save(self, area_id: str, model: object, metrics: dict) -> str:
        """Store a trained model; returns its version id."""

    def load(self, area_id: str, version: str | None = None) -> object:
        """Load a model version; None means the active one."""
