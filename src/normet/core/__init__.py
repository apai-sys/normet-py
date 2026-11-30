"""Core primitives shared by every layer: exceptions, bilingual text engine,
shared HAC variance estimators, and API stability classification.

The historical import paths ``normet.exceptions`` and ``normet.i18n`` remain
as aliases for :mod:`normet.core.exceptions` and :mod:`normet.core.i18n`.
"""

from .hac import newey_west_se_mean, newey_west_se_slope
from .stability import API_GROUPS, MODULE_STABILITY, get_api_stability, list_apis_by_stability

__all__ = [
    "API_GROUPS",
    "MODULE_STABILITY",
    "get_api_stability",
    "list_apis_by_stability",
    "newey_west_se_mean",
    "newey_west_se_slope",
]
