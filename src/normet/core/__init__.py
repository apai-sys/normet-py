"""Core primitives: exceptions, bilingual text engine, HAC variance, and API stability."""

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
