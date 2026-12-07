"""Names the window and every panel it builds share.

Kept out of :mod:`.main_window` so a module split out of the window can import
them without importing the window itself.
"""

from __future__ import annotations

from ..utils.columns import MET_NAMES

#: Column names auto-recognised as meteorological predictors.  Test a column with
#: :func:`normet.utils.columns.is_met`, which also knows ``*_era5`` columns.
MET_DEFAULTS = set(MET_NAMES)

TIME_VARS = ("date_unix", "day_julian", "weekday", "hour")

DOCS_URL = "https://github.com/apai-sys/normet-py"
