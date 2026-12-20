"""Deprecated alias of :mod:`normet.core.exceptions`, kept for historical import compatibility."""

from __future__ import annotations

import importlib
import sys
import warnings

warnings.warn(
    "Importing 'normet.exceptions' is deprecated and will be removed in a future release; "
    "use 'normet.core.exceptions' (or top-level 'normet') instead.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = importlib.import_module("normet.core.exceptions")
