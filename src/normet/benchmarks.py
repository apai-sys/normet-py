"""Deprecated alias of :mod:`normet.eval.benchmarks`, kept for historical import compatibility."""

from __future__ import annotations

import importlib
import sys
import warnings

warnings.warn(
    "Importing 'normet.benchmarks' is deprecated and will be removed in a future release; "
    "use 'normet.eval.benchmarks' instead.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = importlib.import_module("normet.eval.benchmarks")
