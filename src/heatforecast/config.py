"""Site configuration: areas, data sources and forecast settings are data, not code."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

METER_TYPES = {"export", "production", "consumer"}
PROFILES = {"residential", "mixed", "industrial", "commercial"}


@dataclass(frozen=True)
class AreaConfig:
    id: str
    name: str
    profile: str
    meter: str
    unit: str
    design_load_mw: float
    dhw_mw: float
    balance_temp_c: float = 16.0
    inertia_hours: float = 30.0
    wind_coef: float = 0.02
    solar_coef: float = 0.003
    loss_share: float = 0.33
    data_delay_hours: int = 0
    counter_rollover_mwh: float | None = None

    def __post_init__(self) -> None:
        if self.meter not in METER_TYPES:
            raise ValueError(f"area {self.id}: unknown meter type {self.meter!r}")
        if self.profile not in PROFILES:
            raise ValueError(f"area {self.id}: unknown profile {self.profile!r}")

    @property
    def includes_loss(self) -> bool:
        """Export and production meters sit at the plant, so network loss is already in the data."""
        return self.meter in {"export", "production"}


@dataclass(frozen=True)
class SiteConfig:
    name: str
    timezone: str
    latitude: float
    country: str
    school_winter_break_week: int
    horizon_hours: int
    resolution_minutes: int
    issue_hour_utc: int
    band_quantiles: tuple[float, float]
    loss_base_mw: float
    loss_ref_delta_k: float
    areas: tuple[AreaConfig, ...]
    simulation: dict[str, Any] = field(default_factory=dict)
    training_window_days: int | None = None

    def area(self, area_id: str) -> AreaConfig:
        for a in self.areas:
            if a.id == area_id:
                return a
        raise KeyError(area_id)


def load_config(path: str | Path) -> SiteConfig:
    raw = yaml.safe_load(Path(path).read_text())
    site, fc, loss = raw["site"], raw["forecast"], raw["network_loss"]
    areas = tuple(AreaConfig(**a) for a in raw["areas"])
    ids = [a.id for a in areas]
    if len(ids) != len(set(ids)):
        raise ValueError("area ids must be unique")
    return SiteConfig(
        name=site["name"],
        timezone=site["timezone"],
        latitude=float(site["latitude"]),
        country=site.get("country", "DK"),
        school_winter_break_week=int(site.get("school_winter_break_week", 7)),
        horizon_hours=int(fc["horizon_hours"]),
        resolution_minutes=int(fc.get("resolution_minutes", 60)),
        issue_hour_utc=int(fc.get("issue_hour_utc", 5)),
        band_quantiles=tuple(fc.get("band_quantiles", [0.1, 0.9])),
        loss_base_mw=float(loss["base_mw"]),
        loss_ref_delta_k=float(loss["ref_delta_k"]),
        areas=areas,
        simulation=raw.get("simulation", {}),
        training_window_days=fc.get("training_window_days"),
    )
