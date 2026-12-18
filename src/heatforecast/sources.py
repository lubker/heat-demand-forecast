"""Local implementations of the data interfaces, reading simulator output from disk."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


class LocalDataSource:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self._storage = None

    def raw_measurements(self, area_id: str, start=None, end=None) -> pd.DataFrame:
        df = pd.read_parquet(self.folder / "raw" / f"{area_id}.parquet")
        return df.loc[start:end] if start is not None or end is not None else df

    def storage_energy(self, start=None, end=None) -> pd.Series | None:
        p = self.folder / "storage.parquet"
        if not p.exists():
            return None
        if self._storage is None:
            self._storage = pd.read_parquet(p)["storage_mwh"]
        return self._storage.loc[start:end] if start is not None or end is not None else self._storage

    def truth(self) -> pd.DataFrame | None:
        """Ground truth exists only for simulated sites."""
        p = self.folder / "truth.parquet"
        return pd.read_parquet(p) if p.exists() else None

    def weather(self) -> pd.DataFrame:
        return pd.read_parquet(self.folder / "weather.parquet")
