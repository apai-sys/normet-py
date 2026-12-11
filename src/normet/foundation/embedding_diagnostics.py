"""Diagnostics for choosing how to use multi-site embeddings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..utils._lazy import require
from ..utils.logging import get_logger
from ..viz import style as S
from ..viz.style import styled

log = get_logger(__name__)
__all__ = ["embedding_projection", "plot_embedding_diagnostics", "silhouette_curve"]


def _as_matrix(vectors: Any, *, name: str = "vectors") -> tuple[np.ndarray, list[str]]:
    if isinstance(vectors, Mapping):
        if not vectors:
            raise ValueError(f"`{name}` needs at least two vectors; got an empty mapping.")
        mat, labels = (
            np.vstack([np.asarray(v, dtype=float) for v in vectors.values()]),
            [str(k) for k in vectors],
        )
    elif isinstance(vectors, (np.ndarray, pd.DataFrame)):
        mat = np.asarray(vectors, dtype=float)
        labels = [str(i) for i in range(mat.shape[0] if mat.ndim == 2 else 0)]
    else:
        raise TypeError(
            f"`{name}` must be a mapping of site to vector (as embed_multisite returns) or a 2-D array/DataFrame of vectors, got {type(vectors).__name__}."
        )
    if mat.ndim != 2:
        raise ValueError(f"`{name}` must be 2-D (one row per site), got shape {mat.shape}.")
    if mat.shape[0] < 2:
        raise ValueError(f"`{name}` needs at least two vectors to diagnose; got {mat.shape[0]}.")
    if not np.isfinite(mat).all():
        raise ValueError(
            f"`{name}` carries {int(np.isnan(mat).sum() + np.isinf(mat).sum())} non-finite value(s); clean the vectors first."
        )
    return mat, labels


def silhouette_curve(
    vectors: Any, *, k_range: Sequence[int] = range(2, 12), metric: str = "euclidean", seed: int = 0
) -> pd.DataFrame:
    """Mean silhouette score across ``k_range`` without emitting cluster labels."""
    mat, _ = _as_matrix(vectors)
    n = mat.shape[0]
    cluster, metrics = (
        require("sklearn.cluster", hint="pip install scikit-learn"),
        require("sklearn.metrics", hint="pip install scikit-learn"),
    )
    rows: list[dict[str, float | int]] = []
    for k in sorted({int(k) for k in k_range}):
        if k < 2 or k >= n:
            rows.append({"k": k, "silhouette": np.nan})
            continue
        labels = cluster.KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(mat)
        s = (
            float(
                metrics.silhouette_score(
                    mat, labels, sample_size=min(n, 1000), random_state=seed, metric=metric
                )
            )
            if len(np.unique(labels)) >= 2
            else np.nan
        )
        rows.append({"k": k, "silhouette": s})
    return pd.DataFrame(rows, columns=["k", "silhouette"])


def embedding_projection(
    vectors: Any, *, method: str = "pca", n_components: int = 2, seed: int = 0
) -> np.ndarray:
    """Project vectors onto ``n_components`` dimensions via ``'pca'`` or ``'umap'``."""
    mat, _ = _as_matrix(vectors)
    if method == "pca":
        centred = mat - mat.mean(axis=0, keepdims=True)
        return centred @ np.linalg.svd(centred, full_matrices=False)[2][:n_components].T
    if method == "umap":
        umap_mod = require("umap.umap_", hint="pip install umap-learn")
        return umap_mod.UMAP(
            n_components=n_components,
            n_neighbors=max(2, min(15, mat.shape[0] - 1)),
            random_state=seed,
        ).fit_transform(mat)
    raise ValueError(f"method must be 'pca' or 'umap', got {method!r}")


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
