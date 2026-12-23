"""Deprecated direct submodule alias of :mod:`normet.data.datasets`.

Accessing ``normet.datasets`` as an attribute on ``normet`` resolves directly to
:mod:`normet.data.datasets` without importing this shim; ``import normet.datasets``
and ``from normet.datasets import ...`` remain supported with a deprecation notice.
"""

from __future__ import annotations

import importlib
import sys
import warnings

warnings.warn(
    "Importing submodule 'normet.datasets' directly is deprecated and will be removed in 1.0.0; "
    "use 'normet.data.datasets' or attribute 'normet.datasets' after 'import normet'.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = importlib.import_module("normet.data.datasets")
