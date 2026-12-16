"""Physics baseline: degree-hours on an effective temperature, plus a daily profile.

Fitted per area from history. It extrapolates safely to weather colder than any
in the training data, and it is the fallback when the learned model is unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TAUS = (12, 24, 48, 72)  # same smoothing constants the feature builder provides
BALANCE_TEMPS = (13.0, 14.0, 15.0, 16.0, 17.0, 18.0)


def _design(t_eff: np.ndarray, wind: np.ndarray, solar: np.ndarray, t_bal: float) -> np.ndarray:
    d = np.clip(t_bal - t_eff, 0, None)
    heating = (d > 0).astype(float)
    return np.column_stack([np.ones_like(d), d, d * wind, solar * heating])


@dataclass
class BaselineModel:
    tau: float = 24.0
    t_bal: float = 16.0
    coef: np.ndarray = field(default_factory=lambda: np.zeros(4))
    profile: pd.Series | None = None  # multiplier by (is_off, hour)

    def fit(self, y: pd.Series, weather: pd.DataFrame, cal: pd.DataFrame) -> "BaselineModel":
        ok = y.notna()
        best = None
        for tau in TAUS:
            t_eff = weather["temp_c"].ewm(alpha=1 / tau, adjust=False).mean().to_numpy()
            for t_bal in BALANCE_TEMPS:
                X = _design(t_eff, weather["wind_ms"].to_numpy(), weather["solar_wm2"].to_numpy(), t_bal)
                # Daily means remove the within-day profile before fitting the weather response.
                Xd = pd.DataFrame(X, index=y.index)[ok].groupby(y.index[ok].date).mean()
                yd = y[ok].groupby(y.index[ok].date).mean()
                coef, *_ = np.linalg.lstsq(Xd.to_numpy(), yd.to_numpy(), rcond=None)
                err = float(np.mean((Xd.to_numpy() @ coef - yd.to_numpy()) ** 2))
                if best is None or err < best[0]:
                    best = (err, tau, t_bal, coef)
        _, self.tau, self.t_bal, self.coef = best
        raw = self._weather_part(weather)
        ratio = (y / pd.Series(raw, index=y.index)).replace([np.inf, -np.inf], np.nan)
        key = pd.MultiIndex.from_arrays([cal["is_off"].to_numpy(), cal["hour"].to_numpy()])
        prof = pd.Series(ratio.to_numpy(), index=key)[ok.to_numpy()].groupby(level=[0, 1]).median()
        self.profile = prof.clip(0.5, 1.5)
        return self

    def _weather_part(self, weather: pd.DataFrame, t_eff: np.ndarray | None = None) -> np.ndarray:
        if t_eff is None:
            t_eff = weather["temp_c"].ewm(alpha=1 / self.tau, adjust=False).mean().to_numpy()
        X = _design(t_eff, weather["wind_ms"].to_numpy(), weather["solar_wm2"].to_numpy(), self.t_bal)
        return np.clip(X @ self.coef, 0.05, None)

    def predict(self, weather: pd.DataFrame, cal: pd.DataFrame, t_eff: np.ndarray | None = None) -> np.ndarray:
        base = self._weather_part(weather, t_eff)
        key = pd.MultiIndex.from_arrays([cal["is_off"].to_numpy(), cal["hour"].to_numpy()])
        mult = self.profile.reindex(key).fillna(1.0).to_numpy()
        return base * mult
