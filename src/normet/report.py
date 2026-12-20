"""Deprecated alias of :mod:`normet.reporting.report`, kept for historical import compatibility."""

from __future__ import annotations

import importlib
import sys
import warnings

warnings.warn(
    "Importing 'normet.report' is deprecated and will be removed in a future release; "
    "use 'normet.reporting.report' (or top-level 'normet') instead.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = importlib.import_module("normet.reporting.report")
