"""Core primitives: exceptions, bilingual text engine, and HAC variance."""

from .hac import newey_west_se_mean, newey_west_se_slope

__all__ = [
    "newey_west_se_mean",
    "newey_west_se_slope",
]
