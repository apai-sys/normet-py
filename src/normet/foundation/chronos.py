"""Chronos zero-shot context embeddings and noise-robust time derivatives."""

from __future__ import annotations

import contextlib
import logging
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from .estimator import (
    DEFAULT_MODEL,
    InsufficientContextError,
    _is_auto_device,
    _load_pipeline_on,
    resolve_device,
)

log = logging.getLogger(__name__)
EMBED_DIM = 768


def _no_grad_ctx() -> Any:
    if "torch" not in sys.modules:
        return contextlib.nullcontext()
    from ..utils._omp import import_torch

    return import_torch().no_grad()


def _to_numpy_f32(tensor_or_array: Any) -> np.ndarray:
    if isinstance(tensor_or_array, np.ndarray):
        return np.asarray(tensor_or_array, dtype=np.float32)
    if hasattr(tensor_or_array, "detach"):
        from ..utils._omp import import_torch

        return np.asarray(
            tensor_or_array.detach().cpu().to(import_torch().float32).numpy(), dtype=np.float32
        )
    return np.asarray(tensor_or_array, dtype=np.float32)


class ChronosEmbedder:
    """Zero-shot environmental context embeddings from Chronos-2 / Chronos-3."""

    def __init__(
        self, model_name: str = DEFAULT_MODEL, device: str | None = None, min_coverage: float = 0.1
    ) -> None:
        if "chronos-t5" in model_name or "chronos-bolt" in model_name:
            raise ValueError(
                f"{model_name!r} is a Chronos-1/Bolt checkpoint. Its embed() returns a single stacked tensor "
                f"rather than Chronos-2's per-series patch embeddings, and vectors from the two encoders are not comparable. Use {DEFAULT_MODEL!r}."
            )
        self.model_name, self.device, self.min_coverage, self._pipeline = (
            model_name,
            device,
            float(min_coverage),
            None,
        )

    def _load_model(self) -> Any:
        if self._pipeline is None:
            auto = _is_auto_device(self.device)
            self.device = resolve_device(self.device)
            log.info("Loading %s on %s", self.model_name, self.device)
            self._pipeline, self.device = _load_pipeline_on(self.model_name, self.device, auto)
        return self._pipeline

    def _window(self, series: pd.Series | np.ndarray, context_length: int) -> np.ndarray:
        arr = np.asarray(series, dtype=np.float32).ravel()
        if arr.size == 0:
            raise ValueError("Input series is empty.")
        return (
            arr[-context_length:]
            if arr.size >= context_length
            else np.concatenate([np.full(context_length - arr.size, np.nan, dtype=np.float32), arr])
        )

    def _check_coverage(self, window: np.ndarray, label: str) -> None:
        coverage = float(np.isfinite(window).mean())
        if coverage < self.min_coverage:
            raise InsufficientContextError(
                f"{label}: only {coverage:.1%} of the {window.size}-point context is observed (minimum {self.min_coverage:.0%}). "
                "Chronos masks missing values, so this would return an embedding of an empty series."
            )

    def _prep_window(
        self, series: pd.Series | np.ndarray, context_length: int, label: str
    ) -> np.ndarray:
        w = self._window(series, context_length)
        self._check_coverage(w, label)
        return w

    @staticmethod
    def _validate_pooling(pooling: str) -> str:
        if pooling not in ("mean", "reg"):
            raise ValueError(f"pooling must be 'mean' or 'reg', got {pooling!r}")
        return pooling

    @staticmethod
    def _special_token_info(pipeline: Any) -> tuple[int, bool]:
        cfg = getattr(getattr(pipeline, "model", None), "chronos_config", None)
        if cfg is not None:
            use_reg = bool(getattr(cfg, "use_reg_token", True))
            return (2 if use_reg else 1, use_reg)
        n_spec = int(getattr(pipeline, "n_special_tokens", 0))
        return n_spec, bool(getattr(pipeline, "use_reg_token", n_spec >= 2))

    @staticmethod
    def _pool(embedding: Any, *, pooling: str = "mean", use_reg_token: bool = True) -> np.ndarray:
        mode = ChronosEmbedder._validate_pooling(pooling)
        arr = _to_numpy_f32(embedding)
        if mode == "mean":
            return np.asarray(
                arr.mean(axis=(0, 1) if arr.ndim == 3 else 0) if arr.ndim in (2, 3) else arr,
                dtype=np.float32,
            )
        if not use_reg_token:
            raise ValueError("pooling='reg' requires a checkpoint with use_reg_token=True")
        if arr.ndim not in (2, 3):
            raise ValueError(
                f"pooling='reg' requires a 2D or 3D embedding tensor, got shape {arr.shape}"
            )
        n_tok = arr.shape[1] if arr.ndim == 3 else arr.shape[0]
        if n_tok < 2:
            raise ValueError(
                f"pooling='reg' requires >= 2 patch tokens ([REG] + output), got {n_tok}"
            )
        return np.asarray(
            arr[:, -2, :].mean(axis=0) if arr.ndim == 3 else arr[-2, :], dtype=np.float32
        )

    def embed_patches(
        self,
        series: pd.Series | np.ndarray,
        context_length: int = 2048,
        *,
        include_special_tokens: bool = False,
    ) -> np.ndarray:
        """Extract unpooled patch embeddings ``(n_patches, d_model)`` for ``series``."""
        pipeline = self._load_model()
        window = self._prep_window(series, context_length, "series")
        with _no_grad_ctx():
            embeddings, _ = pipeline.embed([window])
        arr = _to_numpy_f32(embeddings[0])
        if arr.ndim == 3:
            arr = arr.mean(axis=0)
        n_special, _ = self._special_token_info(pipeline)
        if not include_special_tokens and n_special > 0 and arr.shape[0] > n_special:
            arr = arr[:-n_special]
        return np.asarray(arr, dtype=np.float32)

    def patch_regime_shifts(
        self, series: pd.Series | np.ndarray, context_length: int = 2048, window: int = 2
    ) -> pd.DataFrame:
        """Detect structural regime transitions in latent Chronos patch trajectories."""
        win = int(window)
        if win < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        patches = self.embed_patches(series, context_length=context_length)
        n_patches = int(patches.shape[0])
        if n_patches < 2 * win:
            raise ValueError(f"need at least {2 * win} patches for window={win}, got {n_patches}")
        eff_len = min(len(series), int(context_length))
        tail_offset = max(0, len(series) - eff_len)
        has_dates = isinstance(series, pd.Series) and isinstance(series.index, pd.DatetimeIndex)
        rows, dists = [], []
        for i in range(win, n_patches - win + 1):
            b, a = patches[i - win : i].mean(axis=0), patches[i : i + win].mean(axis=0)
            denom = float(np.linalg.norm(b) * np.linalg.norm(a))
            cd = float(np.clip(1.0 - float(np.dot(b, a) / denom), 0.0, 2.0)) if denom > 0.0 else 0.0
            dists.append(cd)
            pos = min(int(round(i * eff_len / n_patches)), max(eff_len - 1, 0))
            row: dict[str, Any] = {"patch_idx": int(i), "position": int(pos), "cosine_distance": cd}
            if has_dates:
                assert isinstance(series, pd.Series)
                row["date"] = series.index[tail_offset + pos]
            rows.append(row)
        d_arr = np.asarray(dists, dtype=float)
        med = float(np.median(d_arr))
        scale = max(1.4826 * float(np.median(np.abs(d_arr - med))), float(np.std(d_arr)), 1e-12)
        for row, z in zip(rows, (d_arr - med) / scale, strict=True):
            row["z_score"] = float(z)
        return pd.DataFrame(
            rows,
            columns=(["date"] if has_dates else [])
            + ["patch_idx", "position", "cosine_distance", "z_score"],
        )

    def embed_series(
        self, series: pd.Series | np.ndarray, context_length: int = 2048, *, pooling: str = "mean"
    ) -> np.ndarray:
        """Extract a single context embedding vector for one time series."""
        self._validate_pooling(pooling)
        pipeline = self._load_model()
        _, use_reg = self._special_token_info(pipeline)
        window = self._prep_window(series, context_length, "series")
        with _no_grad_ctx():
            embeddings, _ = pipeline.embed([window])
        return self._pool(embeddings[0], pooling=pooling, use_reg_token=use_reg)

    def embed_multivariate(
        self,
        df: pd.DataFrame,
        cols: Sequence[str] | None = None,
        *,
        context_length: int = 2048,
        pooling: str = "mean",
    ) -> np.ndarray:
        """Extract a joint multi-variate Chronos embedding from aligned columns."""
        self._validate_pooling(pooling)
        if cols is not None:
            selected = [str(c) for c in cols]
            missing = [c for c in selected if c not in df.columns]
            if missing:
                raise KeyError(f"columns absent from frame: {missing}")
        else:
            selected = [str(c) for c in df.select_dtypes(include="number").columns]
        if not selected:
            raise ValueError("embed_multivariate requires at least one numeric column")
        pipeline = self._load_model()
        _, use_reg = self._special_token_info(pipeline)
        stacked = np.stack(
            [self._prep_window(df[c], context_length, f"column {c!r}") for c in selected], axis=0
        ).astype(np.float32, copy=False)
        with _no_grad_ctx():
            embeddings, _ = pipeline.embed([stacked])
        return self._pool(embeddings[0], pooling=pooling, use_reg_token=use_reg)

    def embed_stations(
        self,
        station_data: dict[str, pd.Series | np.ndarray] | pd.DataFrame,
        context_length: int = 2048,
        batch_size: int = 32,
        *,
        pooling: str = "mean",
    ) -> dict[str, np.ndarray]:
        """Extract context embeddings for many stations in one batched pass."""
        self._validate_pooling(pooling)
        pipeline = self._load_model()
        _, use_reg = self._special_token_info(pipeline)
        items: list[tuple[str, pd.Series | np.ndarray]] = (
            [(str(c), station_data[c].to_numpy()) for c in station_data.columns]
            if isinstance(station_data, pd.DataFrame)
            else [(str(k), v) for k, v in station_data.items()]
        )
        if not items:
            return {}
        stations = [st for st, _ in items]
        windows = [self._prep_window(s, context_length, f"station {st!r}") for st, s in items]
        log.info("Embedding %d stations (batch_size=%d)", len(stations), batch_size)
        with _no_grad_ctx():
            embeddings, _ = pipeline.embed(windows, batch_size=batch_size)
        return {
            st: self._pool(emb, pooling=pooling, use_reg_token=use_reg)
            for st, emb in zip(stations, embeddings, strict=True)
        }

    @staticmethod
    def compute_continuous_gradients(
        series: pd.Series | np.ndarray,
        window_length: int = 15,
        polyorder: int = 3,
        smooth_method: str = "savgol",
    ) -> np.ndarray:
        """Compute continuous, noise-robust time derivatives (dC/dt) for PDE loss constraints."""
        s_clean = (
            pd.Series(np.asarray(series, dtype=np.float64)).interpolate().bfill().ffill().to_numpy()
        )
        if smooth_method == "savgol":
            from scipy.signal import savgol_filter

            w = window_length if window_length % 2 == 1 else window_length + 1
            return (
                np.gradient(s_clean)
                if len(s_clean) <= w
                else np.asarray(
                    savgol_filter(
                        s_clean, window_length=w, polyorder=polyorder, deriv=1, delta=1.0
                    ),
                    dtype=np.float32,
                )
            )
        if smooth_method == "gaussian":
            from scipy.ndimage import gaussian_filter1d

            return np.asarray(np.gradient(gaussian_filter1d(s_clean, sigma=2.0)), dtype=np.float32)
        return np.asarray(np.gradient(s_clean), dtype=np.float32)
