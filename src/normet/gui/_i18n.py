"""Re-export catalogue engine from :mod:`normet.core.i18n` for GUI compatibility."""

from __future__ import annotations

from ..core.i18n import (  # noqa: F401
    NOT_PROSE,
    TAG_SPLIT,
    build_catalogue,
    figure_font,
    tag_name,
    translate,
)

__all__ = ["NOT_PROSE", "TAG_SPLIT", "build_catalogue", "figure_font", "tag_name", "translate"]
