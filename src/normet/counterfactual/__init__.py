"""Deprecated compatibility shim for :mod:`normet.causal.harmonic`."""

from __future__ import annotations

import warnings

from ..causal.harmonic import HarmonicCounterfactual, HarmonicCounterfactualResult

warnings.warn(
    "Importing from 'normet.counterfactual' is deprecated and will be removed in 1.0.0; import "
    "HarmonicCounterfactual and HarmonicCounterfactualResult from 'normet.causal' or 'normet.causal.harmonic' instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["HarmonicCounterfactual", "HarmonicCounterfactualResult"]
