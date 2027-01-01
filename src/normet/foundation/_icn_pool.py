"""Meteorological pools, support checks and counterfactual weather sampling."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ._icn_records import ICNDesign

_CALENDAR_COLS = frozenset(("hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"))


def _reverse_frame(df: pd.DataFrame) -> pd.DataFrame:
    rev = df.iloc[::-1].copy()
    rev.index = df.index[::-1]
    return rev


def _stratified_choice(
    candidates: np.ndarray | int, n_draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw ``n_draws`` indices with exact uniform marginals via 1-D randomized stratification."""
    if isinstance(n_draws, (bool, np.bool_)) or int(n_draws) < 1:
        raise ValueError(f"n_draws must be an integer >= 1, got {n_draws!r}")
    if isinstance(candidates, (bool, np.bool_)):
        raise TypeError("candidates must be a positive integer or 1-D array, not bool")
    k = int(n_draws)
    if isinstance(candidates, (int, np.integer)):
        m = int(candidates)
        if m <= 0:
            raise ValueError(f"pool size must be positive, got {m}")
        if k == 1:
            return np.array([int(rng.integers(0, m))], dtype=np.intp)
        u = (np.arange(k, dtype=np.float64) + rng.random(k)) / float(k)
        idx = np.clip(np.floor(float(m) * u).astype(np.intp), 0, m - 1)
        return np.asarray(rng.permuted(idx), dtype=np.intp)
    arr = np.asarray(candidates)
    m = len(arr)
    if m <= 0:
        raise ValueError("candidates must be non-empty")
    if k == 1:
        return arr[np.array([int(rng.integers(0, m))], dtype=np.intp)]
    u = (np.arange(k, dtype=np.float64) + rng.random(k)) / float(k)
    pos = np.clip(np.floor(float(m) * u).astype(np.intp), 0, m - 1)
    return arr[np.asarray(rng.permuted(pos), dtype=np.intp)]


def _weather_rank_order(values: np.ndarray) -> np.ndarray:
    """Return a permutation of ``0..n-1`` ordered along the dominant standardized weather axis."""
    raw = np.asarray(values)
    if raw.ndim == 1:
        raw = raw[:, None]
    n, p = raw.shape
    if n <= 1 or p == 0:
        return np.arange(n, dtype=np.intp)
    z_cols: list[np.ndarray] = []
    for j in range(p):
        col_raw = raw[:, j]
        if col_raw.dtype == np.bool_:
            continue
        col = (
            np.asarray(col_raw, dtype=np.float64)
            if np.issubdtype(col_raw.dtype, np.number)
            else pd.to_numeric(pd.Series(col_raw), errors="coerce").to_numpy(dtype=np.float64)
        )
        fin = np.isfinite(col)
        if not bool(fin.any()):
            continue
        vals_f = col[fin]
        sd = float(np.std(vals_f))
        if sd <= 1e-12:
            continue
        mu = float(np.mean(vals_f))
        z_cols.append(np.where(fin, (col - mu) / sd, 0.0))
    if not z_cols:
        return np.arange(n, dtype=np.intp)
    if len(z_cols) == 1:
        return np.asarray(np.argsort(z_cols[0], kind="mergesort"), dtype=np.intp)
    z_mat = np.column_stack(z_cols)
    _, vecs = np.linalg.eigh(z_mat.T @ z_mat)
    v = vecs[:, -1]
    pivot = int(np.argmax(np.abs(v)))
    if v[pivot] < 0.0:
        v = -v
    score = z_mat @ v
    return np.asarray(np.argsort(score, kind="mergesort"), dtype=np.intp)


def _lhs_index_matrix(
    candidates: np.ndarray | int, n_draws: int, horizon: int, rng: np.random.Generator
) -> np.ndarray:
    """Return ``(n_draws, horizon)`` indices via per-step 1-D stratified Latin Hypercube Sampling."""
    if isinstance(n_draws, (bool, np.bool_)) or int(n_draws) < 1:
        raise ValueError(f"n_draws must be an integer >= 1, got {n_draws!r}")
    if isinstance(horizon, (bool, np.bool_)) or int(horizon) < 0:
        raise ValueError(f"horizon must be an integer >= 0, got {horizon!r}")
    if isinstance(candidates, (bool, np.bool_)):
        raise TypeError("candidates must be a positive integer or 1-D array, not bool")
    k, h = int(n_draws), int(horizon)
    if isinstance(candidates, (int, np.integer)):
        m = int(candidates)
        if m <= 0:
            raise ValueError(f"pool size must be positive, got {m}")
        if h == 0:
            return np.empty((k, 0), dtype=np.intp)
        if k == 1:
            return np.asarray(rng.integers(0, m, size=(1, h)), dtype=np.intp)
        strata = np.arange(k, dtype=np.float64)[:, None]
        u = (strata + rng.random((k, h))) / float(k)
        raw = np.clip(np.floor(float(m) * u).astype(np.intp), 0, m - 1)
        return np.asarray(rng.permuted(raw, axis=0), dtype=np.intp)
    arr = np.asarray(candidates)
    m = len(arr)
    if m <= 0:
        raise ValueError("candidates must be non-empty")
    if h == 0:
        return np.empty((k, 0), dtype=arr.dtype)
    if k == 1:
        return arr[np.asarray(rng.integers(0, m, size=(1, h)), dtype=np.intp)]
    strata = np.arange(k, dtype=np.float64)[:, None]
    u = (strata + rng.random((k, h))) / float(k)
    pos = np.clip(np.floor(float(m) * u).astype(np.intp), 0, m - 1)
    return arr[np.asarray(rng.permuted(pos, axis=0), dtype=np.intp)]


@dataclass
class MetPool:
    """Counterfactual weather reservoir with calendar-aligned sampling and support gating."""

    df: pd.DataFrame
    met_cols: list[str]
    _continuity_scales: dict[tuple[int, str], float] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _knn_cache: dict[tuple[Any, ...], Any] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _start_cache: dict[int, np.ndarray | None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _missing_cache: tuple[np.ndarray, np.ndarray] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _pointwise_order_cache: np.ndarray | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @classmethod
    def from_frame(cls, df: pd.DataFrame, met_cols: Sequence[str] | None = None) -> MetPool:
        """Construct a :class:`MetPool` from a datetime-indexed or ``date``-column frame."""
        work = df.copy()
        if not isinstance(work.index, pd.DatetimeIndex):
            if "date" in work.columns:
                work = work.set_index("date")
            work.index = pd.to_datetime(work.index)
        work = work.sort_index()
        if met_cols is None:
            cols = [c for c in work.columns if pd.api.types.is_numeric_dtype(work[c])]
        else:
            cols = list(met_cols)
            missing = [c for c in cols if c not in work.columns]
            if missing:
                raise KeyError(f"pool columns absent from frame: {missing}")
        return cls(df=work[cols].copy(), met_cols=cols)

    def reversed(self) -> MetPool:
        """Return a time-reversed copy for reverse-direction ICN passes."""
        return MetPool(df=_reverse_frame(self.df), met_cols=list(self.met_cols))

    def _missing_rows(self) -> tuple[np.ndarray, np.ndarray]:
        """Row masks ``(some weather missing, all weather missing)``.

        Putting a pool of separate seasons on an hourly grid fills the months between
        them with empty rows, and a row without weather is not a draw of the weather.
        Columns that are missing throughout do not count.
        """
        if self._missing_cache is None:
            present = [c for c in self.met_cols if c in self.df.columns]
            na: np.ndarray = self.df[present].isna().to_numpy()
            na = na[:, ~na.all(axis=0)] if len(na) else na
            some = np.asarray(na.any(axis=1), dtype=bool)
            empty = np.asarray(na.all(axis=1), dtype=bool) & some
            self._missing_cache = (some, empty)
        return self._missing_cache

    def _ordered_pointwise_pool(self) -> np.ndarray:
        """Cached permutation of usable pointwise row indices ordered along the principal weather axis."""
        if self._pointwise_order_cache is not None:
            return self._pointwise_order_cache
        some, empty = self._missing_rows()
        lacking = empty if some.all() else some
        base_idx = (
            np.flatnonzero(~lacking) if lacking.any() else np.arange(len(self.df), dtype=np.intp)
        )
        num_cols = [
            c
            for c in self.met_cols
            if c in self.df.columns and pd.api.types.is_numeric_dtype(self.df[c])
        ]
        if num_cols and len(base_idx) > 1:
            mat = self.df[num_cols].iloc[base_idx].to_numpy(dtype=np.float64, na_value=np.nan)
            ordered = base_idx[_weather_rank_order(mat)]
        else:
            ordered = np.asarray(base_idx, dtype=np.intp)
        self._pointwise_order_cache = ordered
        return ordered

    def sample_pointwise_batch(
        self, length: int, n_draws: int, rng: np.random.Generator
    ) -> list[pd.DataFrame]:
        """Draw ``n_draws`` pointwise weather frames of ``length`` rows via per-hour 1-D LHS."""
        if len(self.df) == 0:
            raise ValueError("MetPool is empty; cannot sample pointwise weather")
        if isinstance(length, (bool, np.bool_)) or int(length) < 0:
            raise ValueError(f"length must be an integer >= 0, got {length!r}")
        if isinstance(n_draws, (bool, np.bool_)) or int(n_draws) < 1:
            raise ValueError(f"n_draws must be an integer >= 1, got {n_draws!r}")
        if int(n_draws) == 1:
            some, empty = self._missing_rows()
            lacking = empty if some.all() else some
            pool_ref: np.ndarray | int = np.flatnonzero(~lacking) if lacking.any() else len(self.df)
        else:
            pool_ref = self._ordered_pointwise_pool()
        chosen_mat = _lhs_index_matrix(pool_ref, int(n_draws), int(length), rng)
        grid_idx = pd.date_range("2000-01-01", periods=int(length), freq="h")
        draws: list[pd.DataFrame] = []
        for chosen in chosen_mat:
            src_dates = (
                (str(self.df.index[int(chosen[0])]), str(self.df.index[int(chosen[-1])]))
                if len(chosen)
                else None
            )
            out = self.df.iloc[chosen].reset_index(drop=True).set_index(grid_idx)
            out.attrs["source_dates"] = src_dates
            out.attrs["sample_mode"] = "record_pointwise"
            draws.append(out)
        return draws

    def sample_pointwise(self, length: int, rng: np.random.Generator) -> pd.DataFrame:
        """Independent per-hour draws of complete weather rows (breaks temporal joint structure)."""
        return self.sample_pointwise_batch(length, 1, rng)[0]

    def _contiguous_starts(self, length: int) -> np.ndarray | None:
        """Starts of usable ``length``-row blocks, or ``None`` if every start is one.

        A usable block has no time gap: a pool of selected seasons, or one with rows
        dropped, has neighbouring rows that are months apart, and a block across them is
        not weather that happened. It also lacks weather in at most a tenth of its rows.
        """
        if length in self._start_cache:
            return self._start_cache[length]
        starts: np.ndarray | None = None
        if length > 1 and isinstance(self.df.index, pd.DatetimeIndex):
            step = np.diff(self.df.index.to_numpy("datetime64[ns]").astype("int64"))
            typical = float(np.median(step))
            # half a step of slack keeps calendar steps (months of 28 to 31 days) contiguous
            gap = np.abs(step - typical) > 0.5 * abs(typical)
            if typical != 0.0 and bool(gap.any()):
                before = np.concatenate([[0], np.cumsum(gap)])
                starts = np.flatnonzero(before[length - 1 :] == before[: len(before) - length + 1])
                if starts.size == 0:
                    warnings.warn(
                        f"no gap-free run of {length} rows in the weather pool; "
                        "trajectory draws will join weather across time gaps",
                        UserWarning,
                        stacklevel=3,
                    )
                    starts = None
        some, empty = self._missing_rows()
        if some.any():
            allowed = np.arange(len(self.df) - length + 1) if starts is None else starts
            # Prefer blocks of complete rows; else blocks whose rows at least hold some weather.
            for lacking in (some, empty):
                before = np.concatenate([[0], np.cumsum(lacking)])
                usable = allowed[before[allowed + length] - before[allowed] <= 0.1 * length]
                if usable.size:
                    break
            if usable.size:
                starts = None if usable.size == len(self.df) - length + 1 else usable
            else:
                warnings.warn(
                    f"every {length}-row block of the weather pool lacks weather in more than a "
                    "tenth of its rows; trajectory draws will include hours without weather",
                    UserWarning,
                    stacklevel=3,
                )
        self._start_cache[length] = starts
        return starts

    def sample_trajectories(
        self, length: int, n_draws: int, rng: np.random.Generator
    ) -> list[pd.DataFrame]:
        """Draw ``n_draws`` contiguous blocks via 1-D randomized stratification across valid starts."""
        if isinstance(length, (bool, np.bool_)) or int(length) < 0:
            raise ValueError(f"length must be an integer >= 0, got {length!r}")
        if isinstance(n_draws, (bool, np.bool_)) or int(n_draws) < 1:
            raise ValueError(f"n_draws must be an integer >= 1, got {n_draws!r}")
        if length > len(self.df):
            raise ValueError(f"pool length {len(self.df)} < requested {length}")
        starts = self._contiguous_starts(length)
        pool_ref: np.ndarray | int = (len(self.df) - length + 1) if starts is None else starts
        chosen_starts = _stratified_choice(pool_ref, int(n_draws), rng)
        draws: list[pd.DataFrame] = []
        for s in chosen_starts:
            start = int(s)
            out = self.df.iloc[start : start + length].copy()
            if len(out):
                out.attrs["source_dates"] = (str(out.index[0]), str(out.index[-1]))
            out.attrs["sample_mode"] = "record_trajectory"
            draws.append(out)
        return draws

    def sample_trajectory(self, length: int, rng: np.random.Generator) -> pd.DataFrame:
        """One contiguous block drawn from the record (preserves joint weather)."""
        return self.sample_trajectories(length, 1, rng)[0]

    def sample_climatologies(
        self,
        around: pd.Timestamp,
        length: int,
        n_draws: int,
        rng: np.random.Generator,
        window_days: int = 15,
        *,
        on_empty: str = "fallback",
    ) -> list[pd.DataFrame] | None:
        """Draw ``n_draws`` contiguous climatology blocks stratified evenly across matching years/dates."""
        if on_empty not in ("fallback", "skip", "raise"):
            raise ValueError(f"on_empty must be 'fallback', 'skip', or 'raise', got {on_empty!r}")
        if isinstance(length, (bool, np.bool_)) or int(length) < 0:
            raise ValueError(f"length must be an integer >= 0, got {length!r}")
        if isinstance(n_draws, (bool, np.bool_)) or int(n_draws) < 1:
            raise ValueError(f"n_draws must be an integer >= 1, got {n_draws!r}")
        if length > len(self.df):
            raise ValueError(f"pool length {len(self.df)} < requested {length}")
        doy = int(pd.Timestamp(around).dayofyear)
        positions = np.arange(len(self.df) - length + 1)
        rec_doy = pd.DatetimeIndex(self.df.index).dayofyear.to_numpy()[: len(positions)]
        diff = np.abs(rec_doy - doy)
        circ = np.minimum(diff, 366 - diff)
        candidates = positions[circ <= int(window_days)]
        starts = self._contiguous_starts(length)
        if starts is not None:
            candidates = np.intersect1d(candidates, starts, assume_unique=True)
        if len(candidates) == 0:
            if on_empty == "raise":
                raise ValueError(
                    f"No climatology candidates within +/-{window_days} days of {pd.Timestamp(around).isoformat()}"
                )
            if on_empty == "skip":
                return None
            fallbacks = self.sample_trajectories(length, int(n_draws), rng)
            for out in fallbacks:
                out.attrs["climatology_fallback"] = "no_candidates_in_doy_window"
                out.attrs["sample_mode"] = "climatology_fallback"
            return fallbacks
        chosen_starts = _stratified_choice(candidates, int(n_draws), rng)
        draws: list[pd.DataFrame] = []
        for s in chosen_starts:
            start = int(s)
            out = self.df.iloc[start : start + length].copy()
            if len(out):
                out.attrs["source_dates"] = (str(out.index[0]), str(out.index[-1]))
            out.attrs["sample_mode"] = "climatology"
            draws.append(out)
        return draws

    def sample_climatology(
        self,
        around: pd.Timestamp,
        length: int,
        rng: np.random.Generator,
        window_days: int = 15,
        *,
        on_empty: str = "fallback",
    ) -> pd.DataFrame | None:
        """Draw a contiguous block whose start falls within ``window_days`` of ``around``'s day-of-year."""
        res = self.sample_climatologies(
            around, length, 1, rng, window_days=window_days, on_empty=on_empty
        )
        return None if res is None else res[0]

    def check_context_continuity(
        self, context_tail: pd.DataFrame, future_head: pd.DataFrame
    ) -> dict[str, Any]:
        """O(d) context-to-future step discontinuity check using cached pool 1-step scales."""
        from ..core.met_coords import _DIRECTIONS

        if len(context_tail) == 0 or len(future_head) == 0 or len(self.df) == 0:
            return {"checked": False}
        num_cols = [
            c
            for c in self.met_cols
            if c in self.df.columns
            and c in context_tail.columns
            and c in future_head.columns
            and pd.api.types.is_numeric_dtype(self.df[c])
            and pd.api.types.is_numeric_dtype(future_head[c])
        ]
        if not num_cols:
            return {"checked": False}
        discontinuous: list[str] = []
        max_z = 0.0
        n_pool = len(self.df)
        for c in num_cols:
            prev_v = float(pd.to_numeric(context_tail[c].iloc[-1], errors="coerce"))
            next_v = float(pd.to_numeric(future_head[c].iloc[0], errors="coerce"))
            if not (np.isfinite(prev_v) and np.isfinite(next_v)):
                continue
            is_dir = c.lower().removesuffix("_era5") in _DIRECTIONS
            cache_key = (n_pool, c)
            if cache_key not in self._continuity_scales:
                p_series = pd.to_numeric(self.df[c], errors="coerce").to_numpy(dtype=float)
                p_fin = p_series[np.isfinite(p_series)]
                if is_dir:
                    if len(p_fin) >= 2:
                        step_diffs = np.abs((np.diff(p_fin) + 180.0) % 360.0 - 180.0)
                        sc = float(np.nanpercentile(step_diffs, 99)) if len(step_diffs) else 45.0
                    else:
                        sc = 45.0
                else:
                    if len(p_fin) >= 2:
                        step_diffs = np.abs(np.diff(p_fin))
                        sc = float(np.nanpercentile(step_diffs, 99)) if len(step_diffs) else 0.0
                    else:
                        sc = 0.0
                self._continuity_scales[cache_key] = sc
            scale = self._continuity_scales[cache_key]
            jump = (
                abs((next_v - prev_v + 180.0) % 360.0 - 180.0) if is_dir else abs(next_v - prev_v)
            )
            z_jump = (0.0 if jump <= 1e-12 else float("inf")) if scale <= 1e-12 else (jump / scale)
            if np.isfinite(z_jump):
                max_z = max(max_z, z_jump)
            if z_jump > 1.5:
                discontinuous.append(c)
        return {
            "checked": True,
            "max_jump_ratio": float(max_z),
            "discontinuous_cols": discontinuous,
            "continuous": len(discontinuous) == 0,
        }

    def _cached_multivariate_knn(
        self, num_cols: list[str], k_eff: int, quantile: float
    ) -> tuple[Any, float, list[tuple[bool, np.ndarray, float]]] | None:
        """Build and cache the standardized cKDTree and threshold once per MetPool configuration."""
        from scipy.spatial import cKDTree

        from ..core.met_coords import _DIRECTIONS

        key = (len(self.df), tuple(num_cols), k_eff, float(quantile))
        if key in self._knn_cache:
            return self._knn_cache[key]
        x_pool = self.df[num_cols].to_numpy(dtype=float, na_value=np.nan)
        x_pool = x_pool[np.all(np.isfinite(x_pool), axis=1)]
        if len(x_pool) < 2:
            self._knn_cache[key] = None
            return None
        stats: list[tuple[bool, np.ndarray, float]] = []
        ref_parts: list[np.ndarray] = []
        for j, col in enumerate(num_cols):
            p = x_pool[:, j : j + 1]
            is_dir = col.lower().removesuffix("_era5") in _DIRECTIONS
            if is_dir:
                rad = np.deg2rad(p % 360.0)
                p = np.hstack((np.cos(rad), np.sin(rad)))
            centre = p.mean(axis=0)
            scale = float(np.sqrt(p.var(axis=0).sum()))
            if scale < 1e-12:
                scale = 1.0
            stats.append((is_dir, centre, scale))
            ref_parts.append((p - centre) / scale)
        z_pool = np.hstack(ref_parts)
        k_use = min(max(1, int(k_eff)), len(z_pool) - 1)
        tree = cKDTree(z_pool)
        pool_k = np.asarray(tree.query(z_pool, k=k_use + 1)[0], dtype=float).reshape(
            len(z_pool), k_use + 1
        )[:, -1]
        thresh = float(np.quantile(pool_k, float(quantile)))
        cached = (tree, thresh, stats)
        self._knn_cache[key] = cached
        return cached

    def support_audit(
        self,
        future_met: pd.DataFrame,
        *,
        k: int | None = None,
        quantile: float = 0.99,
        context_tail: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Run marginal + multivariate joint support audit (circular-wind aware) against this pool."""
        from ..core.met_coords import _DIRECTIONS

        num_cols = [
            c
            for c in self.met_cols
            if c in self.df.columns
            and c in future_met.columns
            and pd.api.types.is_numeric_dtype(self.df[c])
            and pd.api.types.is_numeric_dtype(future_met[c])
            and np.isfinite(
                pd.to_numeric(self.df[c], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            ).any()
        ]
        missing_cols = [c for c in self.met_cols if c not in num_cols]
        if not num_cols or len(self.df) == 0 or len(future_met) == 0:
            return {
                "status": "unavailable",
                "marginal_support": float("nan"),
                "joint_support": float("nan"),
                "support_score": 0.0,
                "extrapolation_rate": float("nan"),
                "knn_threshold": float("nan"),
                "per_col": {},
                "missing_cols": missing_cols,
                "context_continuity": {"checked": False},
            }

        per_col: dict[str, float] = {}
        inside_total = cell_total = 0
        for c in num_cols:
            p_vals = pd.to_numeric(self.df[c], errors="coerce").to_numpy(
                dtype=float, na_value=np.nan
            )
            t_vals = pd.to_numeric(future_met[c], errors="coerce").to_numpy(
                dtype=float, na_value=np.nan
            )
            p_fin = p_vals[np.isfinite(p_vals)]
            ok = np.isfinite(t_vals)
            if c.lower().removesuffix("_era5") in _DIRECTIONS:
                angles = np.sort(p_fin % 360.0)
                gaps = np.diff(angles, append=angles[0] + 360.0)
                cut = int(gaps.argmax())
                start = angles[(cut + 1) % len(angles)]
                ok[ok] = (t_vals[ok] - start) % 360.0 <= 360.0 - gaps[cut] + 1e-10
            else:
                ok &= (t_vals >= np.min(p_fin)) & (t_vals <= np.max(p_fin))
            per_col[c] = float(ok.mean()) if len(ok) else 0.0
            inside_total += int(ok.sum())
            cell_total += len(ok)

        marginal = float(inside_total / cell_total) if cell_total else float("nan")
        extrap = float("nan")
        knn_thresh = float("nan")
        status = "partial"

        if missing_cols:
            joint = float("nan")
            score = 0.0
        elif len(num_cols) == 1:
            # In 1-D (including circular wind directions), the marginal interval/arc IS the exact support;
            # kNN on discrete repeated grids would spuriously reject interior interpolation points.
            status = "completed"
            joint = marginal
            extrap = float(1.0 - marginal) if np.isfinite(marginal) else float("nan")
            score = marginal if np.isfinite(marginal) else 0.0
        else:
            x_pool = self.df[num_cols].to_numpy(dtype=float, na_value=np.nan)
            n_complete = int(np.all(np.isfinite(x_pool), axis=1).sum())
            k_eff = (
                (min(10, max(1, n_complete // 8)) if n_complete >= 2 else 1)
                if k is None
                else max(1, int(k))
            )
            cached = self._cached_multivariate_knn(num_cols, k_eff, quantile)
            if cached is not None:
                tree, knn_thresh, stats = cached
                x_tgt = future_met[num_cols].to_numpy(dtype=float, na_value=np.nan)
                tgt_fin_rows = np.all(np.isfinite(x_tgt), axis=1)
                tgt_extrap = np.ones(len(future_met), dtype=bool)
                if np.any(tgt_fin_rows):
                    obs_parts: list[np.ndarray] = []
                    x_sub = x_tgt[tgt_fin_rows]
                    for j, (is_dir, centre, scale) in enumerate(stats):
                        t_col = x_sub[:, j : j + 1]
                        if is_dir:
                            rad = np.deg2rad(t_col % 360.0)
                            t_col = np.hstack((np.cos(rad), np.sin(rad)))
                        obs_parts.append((t_col - centre) / scale)
                    z_tgt = np.hstack(obs_parts)
                    k_use = min(max(1, k_eff), tree.n - 1)
                    k_q = min(tree.n, k_use + 1)
                    dists = np.asarray(tree.query(z_tgt, k=k_q)[0], dtype=float).reshape(
                        len(z_tgt), k_q
                    )
                    tgt_k_fin = (
                        np.where(dists[:, 0] <= 1e-12, dists[:, k_use], dists[:, k_use - 1])
                        if k_q == k_use + 1
                        else dists[:, -1]
                    )
                    tgt_extrap[tgt_fin_rows] = tgt_k_fin > knn_thresh + 1e-12
                status = "completed" if tgt_fin_rows.any() else "partial"
                extrap = float(np.mean(tgt_extrap))
                joint = float(1.0 - extrap)
                score = (
                    min(marginal, joint)
                    if (status == "completed" and np.isfinite(marginal))
                    else marginal
                )
            else:
                joint = float("nan")
                score = marginal if np.isfinite(marginal) else 0.0

        continuity = (
            self.check_context_continuity(context_tail, future_met)
            if context_tail is not None
            else {"checked": False}
        )
        return {
            "status": status,
            "marginal_support": marginal,
            "joint_support": joint,
            "support_score": float(score) if np.isfinite(score) else 0.0,
            "extrapolation_rate": extrap,
            "knn_threshold": float(knn_thresh),
            "per_col": per_col,
            "missing_cols": missing_cols,
            "context_continuity": continuity,
        }

    def support_check(
        self, future_met: pd.DataFrame, k: int | None = None
    ) -> tuple[float, dict[str, float]]:
        """Combined marginal and multivariate joint support score in ``[0, 1]`` plus per-column marginal pass rates."""
        audit = self.support_audit(future_met, k=k)
        return float(audit["support_score"]), dict(audit["per_col"])


def _resolve_met_cols(
    estimator: Any,
    df: pd.DataFrame,
    target: str | Sequence[str],
    met_features: list[str] | None,
    past_only_covariates: Sequence[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    raw_past = list(
        dict.fromkeys(
            str(c)
            for c in (
                past_only_covariates
                if past_only_covariates is not None
                else (getattr(estimator, "past_only_covariates", None) or ())
            )
        )
    )
    if raw_past:
        missing_po = [c for c in raw_past if c not in df.columns]
        if missing_po:
            raise KeyError(f"past-only covariate columns absent from frame: {missing_po}")
        targets = {target} if isinstance(target, str) else set(target)
        bad = [c for c in raw_past if c in targets]
        if bad:
            raise ValueError(f"target columns cannot be past-only covariates: {bad}")
    try:
        cols_all: list[str] = estimator._resolve_covariates(df, target, exclude=raw_past)
    except TypeError:
        cols_all = estimator._resolve_covariates(df, target)
    past_set = set(raw_past)
    cols = [c for c in cols_all if c not in past_set]
    targets = {target} if isinstance(target, str) else set(target)
    if met_features is not None:
        bad_met = [c for c in met_features if c in targets]
        if bad_met:
            raise ValueError(f"target column(s) cannot be met_features: {bad_met}")
        overlap = [c for c in met_features if c in past_set]
        if overlap:
            raise ValueError(f"covariate(s) cannot be both met_features and past-only: {overlap}")
        met_cols = list(met_features)
    else:
        met_cols = [
            c for c in cols if c not in _CALENDAR_COLS and pd.api.types.is_numeric_dtype(df[c])
        ]
    return cols, met_cols, raw_past


def _resolve_ext_pool(pool: MetPool | pd.DataFrame | None, met_cols: list[str]) -> MetPool | None:
    if pool is None:
        return None
    if isinstance(pool, pd.DataFrame):
        return MetPool.from_frame(pool, met_cols)
    if isinstance(pool, MetPool):
        missing = [c for c in met_cols if c not in pool.df.columns]
        if missing:
            raise KeyError(f"pool columns absent from MetPool: {missing}")
        return (
            MetPool(df=pool.df[met_cols].copy(), met_cols=list(met_cols))
            if list(pool.met_cols) != list(met_cols)
            else pool
        )
    raise TypeError(f"pool must be a MetPool or DataFrame, got {type(pool).__name__}")


def _draw_pool_futures(
    pool: MetPool, future_index: pd.Index, horizon: int, design: ICNDesign, rng: np.random.Generator
) -> list[pd.DataFrame] | None:
    n_draws = int(design.n_resamples)
    if design.pool == "record_pointwise":
        return pool.sample_pointwise_batch(horizon, n_draws, rng)
    if design.pool == "record_trajectory":
        return pool.sample_trajectories(horizon, n_draws, rng)
    return pool.sample_climatologies(
        pd.Timestamp(future_index[0]),
        horizon,
        n_draws,
        rng,
        on_empty=design.climatology_empty_policy,
    )


def _sample_cf_futures(
    hist: np.ndarray,
    past: pd.DataFrame,
    factual_full: pd.DataFrame,
    factual_target: pd.DataFrame,
    future_index: pd.Index,
    full_horizon: int,
    pool: MetPool,
    met_cols: list[str],
    cols: list[str],
    design: ICNDesign,
    rng: np.random.Generator,
    low_support: list[tuple[int, float]],
    anchor_start: int,
    *,
    skip_reasons: dict[str, int] | None = None,
    observed_support_scores: list[dict[str, Any]] | None = None,
    sampled_draws_meta: list[dict[str, Any]] | None = None,
) -> list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]] | None:
    """Apply the joint A2 gate and sample counterfactual futures."""
    if met_cols:
        audit = pool.support_audit(factual_target[met_cols])
        support = float(audit["support_score"])
        if observed_support_scores is not None:
            observed_support_scores.append(
                {
                    "anchor": int(anchor_start),
                    "marginal": float(audit["marginal_support"]),
                    "joint": float(audit["joint_support"]),
                    "score": support,
                    "status": str(audit["status"]),
                }
            )
        if design.support_min_frac > 0 and support < design.support_min_frac:
            low_support.append((int(anchor_start), support))
            if skip_reasons is not None:
                skip_reasons["low_support"] = skip_reasons.get("low_support", 0) + 1
            return None
    if not met_cols:
        return []
    sampled = _draw_pool_futures(pool, future_index, full_horizon, design, rng)
    if sampled is None:
        if skip_reasons is not None:
            skip_reasons["empty_climatology_window"] = (
                skip_reasons.get("empty_climatology_window", 0) + 1
            )
        return None
    cf_items: list[tuple[np.ndarray, pd.DataFrame, pd.DataFrame]] = []
    draw_dates: list[Any] = []
    fallbacks: list[str] = []
    n_disc = 0
    ctx_tail = past.iloc[-1:] if len(past) > 0 else None
    for fm in sampled:
        ff = factual_full.copy()
        ff[met_cols] = fm[met_cols].to_numpy()
        cf_items.append((hist, past, ff[cols]))
        if fm.attrs.get("source_dates") is not None:
            draw_dates.append(fm.attrs["source_dates"])
        if fm.attrs.get("climatology_fallback"):
            fallbacks.append(str(fm.attrs["climatology_fallback"]))
        if ctx_tail is not None and len(fm) > 0:
            cont = pool.check_context_continuity(ctx_tail, fm.iloc[:1][met_cols])
            if cont.get("checked") and not cont.get("continuous", True):
                n_disc += 1
    if sampled_draws_meta is not None:
        sampled_draws_meta.append(
            {
                "anchor": int(anchor_start),
                "source_dates": draw_dates,
                "fallback_reasons": fallbacks,
                "n_discontinuous_draws": n_disc,
            }
        )
    return cf_items
