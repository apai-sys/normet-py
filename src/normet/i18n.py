"""Deprecated alias of :mod:`normet.core.i18n`, kept for historical import compatibility."""

from __future__ import annotations

import importlib
import sys
import warnings

warnings.warn(
    "Importing 'normet.i18n' is deprecated and will be removed in a future release; "
    "use 'normet.core.i18n' instead.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = importlib.import_module("normet.core.i18n")
