"""Diagnostics for choosing how to use multi-site embeddings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..core import _hooks
from ..utils._lazy import require
from ..utils.logging import get_logger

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
    return _hooks.plot_embedding_diagnostics(
        vectors,
        method=method,
        k_range=k_range,
        metric=metric,
        seed=seed,
        groups=groups,
        title=title,
    )
