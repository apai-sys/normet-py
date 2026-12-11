"""Lazy-import helper for optional dependencies."""

from __future__ import annotations

import importlib
from typing import Any


def require(module: str, hint: str | None = None) -> Any:
    """Import a module or ``module:attr`` dynamically, raising ``ImportError`` with ``hint`` if missing."""
    module = module.strip()
    try:
        if ":" in module:
            mod_name, attr_name = module.split(":", 1)
            return getattr(importlib.import_module(mod_name), attr_name)
        return importlib.import_module(module)
    except ImportError as e:
        msg = f"Optional dependency '{module}' is required but not installed." + (
            f" Install it via: {hint}" if hint else ""
        )
        raise ImportError(msg) from e
    except AttributeError as e:
        raise ImportError(f"Module '{module}' does not provide the requested attribute.") from e
