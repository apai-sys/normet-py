"""Deprecated compatibility shim for :mod:`normet.causal.harmonic`."""

from __future__ import annotations

import sys as _sys
import warnings as _warnings
from importlib import import_module as _import_module

_warnings.warn(
    "Importing 'normet.counterfactual.harmonic' is deprecated and will be removed in 1.0.0; "
    "use 'normet.causal.harmonic' instead.",
    DeprecationWarning,
    stacklevel=2,
)
_sys.modules[__name__] = _import_module("..causal.harmonic", __package__)
