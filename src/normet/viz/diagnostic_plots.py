"""Site embedding and uncertainty plots."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..core.uncertainty_types import UncDecomposition
from . import style as S
from .style import styled


@styled
def plot_uncertainty(
    result: UncDecomposition,
    *,
    title: str | None = None,
    ylabel: str = "Variance (target units**2)",
    ax: Any | None = None,
    scale: str = "draw",
) -> Any:
    """Stacked per-date variance bands (weather, model, interaction)."""
    vw, vm, vi, vt = result._scaled(scale)
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    labels = (
        ["weather_mc", "model", "interaction_mc"]
        if scale != "draw"
        else ["weather", "model", "interaction"]
    )
    if scale == "estimator":
        for values, label, color in zip(
            (vw, vm, vi), labels, (S.PALETTE[0], S.PALETTE[1], S.PALETTE[3]), strict=True
        ):
            ax.plot(result.index, values, label=label, color=color)
    else:
        ax.stackplot(
            result.index,
            np.vstack([vw, vm, vi]),
            labels=labels,
            colors=[S.PALETTE[0], S.PALETTE[1], S.PALETTE[3]],
            alpha=0.85,
            lw=0,
        )
    S.line(ax, result.index, vt, color=S.INK, emphasis=False, lw=0.8, label="total")
    ax.set_title(title or "Uncertainty: where the spread comes from")
    ax.set_ylabel(ylabel)
    if isinstance(result.index, pd.DatetimeIndex):
        S.format_time_axis(ax)
    ax.margins(x=0)
    S.grid(ax)
    S.legend(ax, loc="upper right", ncols=2)
    return ax


@styled
def plot_embedding_diagnostics(
    vectors: Any,
    *,
    method: str = "pca",
    k_range: Sequence[int] = range(2, 12),
    metric: str = "euclidean",
    seed: int = 0,
    groups: Sequence[str] | None = None,
    title: str | None = None,
) -> Any:
    """Two-panel diagnostic figure: 2-D projection and silhouette curve."""
    import matplotlib.pyplot as plt

    from ..foundation.embedding_diagnostics import (
        _as_matrix,
        embedding_projection,
        silhouette_curve,
    )

    mat, labels = _as_matrix(vectors)
    n = mat.shape[0]
    if groups is not None and len(groups) != n:
        raise ValueError(f"`groups` has {len(groups)} entries; the input has {n} vectors.")
    fig, (ax_s, ax_c) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    pts = embedding_projection(vectors, method=method, seed=seed)
    if groups is None:
        ax_s.scatter(pts[:, 0], pts[:, 1], color=S.PALETTE[0], alpha=0.8, s=28)
    else:
        for i, g in enumerate(sorted(set(groups))):
            m = np.asarray(groups) == g
            ax_s.scatter(
                pts[m, 0], pts[m, 1], color=S.PALETTE[i % len(S.PALETTE)], alpha=0.8, s=28, label=g
            )
        S.legend(ax_s)
    if n <= 20:
        for i, lab in enumerate(labels):
            ax_s.annotate(lab, (pts[i, 0], pts[i, 1]), fontsize=7, alpha=0.8)
    ax_s.set(xlabel="component 1", ylabel="component 2", title=f"{method.upper()} projection")
    S.grid(ax_s)
    curve = silhouette_curve(vectors, k_range=k_range, metric=metric, seed=seed)
    S.line(ax_c, curve["k"], curve["silhouette"], marker="o", ms=4, lw=1.0)
    ax_c.set(xlabel="k (number of groups)", ylabel="mean silhouette", title="silhouette by k")
    S.grid(ax_c)
    fig.suptitle(title or "Site embedding diagnostics")
    return fig
