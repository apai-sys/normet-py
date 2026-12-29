"""Structural capabilities used by feature inspection and evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd


class PredictableModel(Protocol):
    def predict(self, data: pd.DataFrame, /, **kwargs: Any) -> Any: ...


@runtime_checkable
class HasFeatureNames(Protocol):
    @property
    def feature_names_in_(self) -> Sequence[Any]: ...


@runtime_checkable
class HasMetFeatures(Protocol):
    """Latent predictors that can perturb weather with a fixed calendar basis."""

    _met_cols: list[str]
    _species: list[str]

    def _met_observed(self, df: pd.DataFrame) -> np.ndarray: ...
    def _calendar_basis(self, index: pd.DatetimeIndex) -> np.ndarray: ...
    def _frame_phase(self, df: pd.DataFrame) -> np.ndarray: ...
    def _build_met_features(
        self, df: pd.DataFrame, *, fit_state: bool, tau: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]: ...
    def _predict_latent_components(
        self, X_cal: np.ndarray, X_met: np.ndarray, X_met_raw: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]: ...
    def decode(self, S: np.ndarray) -> np.ndarray: ...
