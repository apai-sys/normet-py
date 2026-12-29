"""Variance components shared by ordinary and in-context normalisation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import _hooks


@dataclass
class UncDecomposition:
    """Per-date two-way variance attribution across weather draws, model seeds, and interaction."""

    var_weather: np.ndarray
    var_model: np.ndarray
    var_interaction: np.ndarray
    var_total: np.ndarray
    index: pd.Index
    target: str
    n_models: int
    n_weather_draws: int
    seed: int
    notes: list[str] = field(default_factory=list)
    estimate: str = "level"
    _replicate_components: tuple[np.ndarray, np.ndarray, np.ndarray] | None = field(
        default=None, repr=False
    )

    def _pct(self, part: np.ndarray, total: np.ndarray | None = None) -> np.ndarray:
        denom = self.var_total if total is None else total
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(denom > 0, part / np.where(denom > 0, denom, 1.0), np.nan)

    def _ems_components(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Signed moment estimates. Negative components are possible at finite sample size."""
        if self._replicate_components is not None:
            return self._replicate_components
        return _signed_ems(
            self.var_weather,
            self.var_model,
            self.var_interaction,
            self.n_models,
            self.n_weather_draws,
            average=True,
        )

    def _scaled(self, scale: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if scale not in ("draw", "estimator", "estimator_clipped"):
            raise ValueError(
                f"`scale` must be 'draw', 'estimator' or 'estimator_clipped', got {scale!r}."
            )
        if scale != "draw":
            vw, vm, vi = self._ems_components()
            if scale == "estimator_clipped":
                vw, vm, vi = np.maximum(vw, 0.0), np.maximum(vm, 0.0), np.maximum(vi, 0.0)
            return vw, vm, vi, vw + vm + vi
        return self.var_weather, self.var_model, self.var_interaction, self.var_total

    @property
    def pct_weather(self) -> np.ndarray:
        return self._pct(self.var_weather)

    @property
    def pct_model(self) -> np.ndarray:
        return self._pct(self.var_model)

    @property
    def pct_interaction(self) -> np.ndarray:
        return self._pct(self.var_interaction)

    @property
    def var_weather_mc(self) -> np.ndarray:
        return self._ems_components()[0]

    @property
    def var_model_est(self) -> np.ndarray:
        return self._ems_components()[1]

    @property
    def var_interaction_mc(self) -> np.ndarray:
        return self._ems_components()[2]

    @property
    def var_estimator_total(self) -> np.ndarray:
        vw, vm, vi = self._ems_components()
        return vw + vm + vi

    @property
    def pct_weather_mc(self) -> np.ndarray:
        return self._pct(self.var_weather_mc, self.var_estimator_total)

    @property
    def pct_model_est(self) -> np.ndarray:
        return self._pct(self.var_model_est, self.var_estimator_total)

    @property
    def pct_interaction_mc(self) -> np.ndarray:
        return self._pct(self.var_interaction_mc, self.var_estimator_total)

    def frame(self, *, scale: str = "draw") -> pd.DataFrame:
        """Draw variance, signed estimator components or biased estimator_clipped display values."""
        vw, vm, vi, vt = self._scaled(scale)
        keys = (
            ("weather_mc", "model_est", "interaction_mc", "estimator_total")
            if scale != "draw"
            else ("weather", "model", "interaction", "total")
        )
        df = pd.DataFrame(
            {
                f"var_{keys[0]}": vw,
                f"var_{keys[1]}": vm,
                f"var_{keys[2]}": vi,
                f"var_{keys[3]}": vt,
                f"pct_{keys[0]}": self._pct(vw, vt),
                f"pct_{keys[1]}": self._pct(vm, vt),
                f"pct_{keys[2]}": self._pct(vi, vt),
            },
            index=self.index,
        )
        df.index.name = "date"
        return df

    def summary(self, *, scale: str = "draw") -> pd.DataFrame:
        """Per-source median variance and median share of total."""
        vw, vm, vi, vt = self._scaled(scale)
        labels = (
            ("weather_mc", "model", "interaction_mc")
            if scale != "draw"
            else ("weather", "model", "interaction")
        )
        rows = [
            (lbl, float(np.nanmedian(v)), float(np.nanmedian(self._pct(v, vt))))
            for lbl, v in zip(labels, (vw, vm, vi), strict=True)
        ] + [("total", float(np.nanmedian(vt)), 1.0)]
        return pd.DataFrame(rows, columns=["source", "var_median", "pct_median"])

    def plot(
        self,
        *,
        title: str | None = None,
        ylabel: str = "Variance (target units**2)",
        ax: Any | None = None,
        scale: str = "draw",
    ) -> Any:
        """Stacked per-date variance bands (weather, model, interaction)."""
        return _hooks.plot_uncertainty(self, title=title, ylabel=ylabel, ax=ax, scale=scale)

    def __str__(self) -> str:
        med_w, med_m, med_i = (
            float(np.nanmedian(p)) for p in (self.pct_weather, self.pct_model, self.pct_interaction)
        )
        return (
            f"{self.target}: {len(self.index)} dates, {self.n_models} models x "
            f"{self.n_weather_draws} met draws | median spread share: "
            f"weather {100.0 * med_w:.0f}%, model {100.0 * med_m:.0f}%, interaction {100.0 * med_i:.0f}%"
        )


def _signed_ems(
    weather: np.ndarray,
    model: np.ndarray,
    interaction: np.ndarray,
    m: int,
    b: int,
    *,
    average: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crossed random effects for a column average or one entire replicate."""
    if min(m, b) < 2:
        raise ValueError("EMS requires two or more models and draws")
    ms_i = m * b / ((m - 1) * (b - 1)) * interaction
    ms_m = m * b / (m - 1) * model
    ms_w = m * b / (b - 1) * weather
    divisor = b if average else 1
    return (ms_w - ms_i) / m / divisor, (ms_m - ms_i) / b, ms_i / divisor
