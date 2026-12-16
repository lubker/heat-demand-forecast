"""Shared physical relations: effective temperature, supply temperature and network loss."""

from __future__ import annotations

import numpy as np
import pandas as pd


def effective_temperature(temp: pd.Series, inertia_hours: float) -> pd.Series:
    """Outdoor temperature smoothed exponentially: buildings react to the last day or two, not the last hour."""
    return temp.ewm(alpha=1.0 / max(inertia_hours, 1.0), adjust=False).mean()


def supply_temperature(t_eff: np.ndarray | pd.Series) -> np.ndarray:
    """Typical weather-compensated supply curve: 90 C at -12 C outdoor, 70 C from +10 C."""
    return np.clip(70.0 + (10.0 - np.asarray(t_eff)) * (20.0 / 22.0), 70.0, 90.0)


def network_loss_mw(t_eff, ground_c, base_mw: float, ref_delta_k: float) -> np.ndarray:
    """Heat loss from the pipes, proportional to supply temperature above ground temperature."""
    delta = supply_temperature(t_eff) - np.asarray(ground_c)
    return base_mw * delta / ref_delta_k
