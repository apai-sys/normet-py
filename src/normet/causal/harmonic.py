"""Econometric Harmonic & Calendar Counterfactual Inference Engine (single-unit ITS baseline)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._common import newey_west_se_mean

if TYPE_CHECKING:
    from sklearn.linear_model import Ridge

__all__ = ["HarmonicCounterfactual", "HarmonicCounterfactualResult"]

log = logging.getLogger(__name__)
_DOW_HOUR_CATEGORIES: list[str] = [f"dow_{d}_h_{h:02d}" for d in range(7) for h in range(24)]
_Z90 = 1.2815515655446004
_PCT_DENOM_FLOOR = 1e-3


def _on_index_clock(value: str | pd.Timestamp, index: pd.DatetimeIndex) -> pd.Timestamp:
    ts, tz = pd.Timestamp(value), index.tz
    if tz is None:
        return ts.tz_localize(None) if ts.tzinfo is not None else ts
    return ts.tz_localize(tz) if ts.tzinfo is None else ts.tz_convert(tz)


@dataclass
class HarmonicCounterfactualResult:
    observed: pd.Series
    counterfactual_bau: pd.Series
    counterfactual_p10: pd.Series
    counterfactual_p90: pd.Series
    absolute_impact: pd.Series
    relative_impact_pct: pd.Series
    validation_bias_pct: float
    coefficients: dict[str, float]
    summary_metrics: dict[str, Any]

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "observed": self.observed,
                "counterfactual_bau": self.counterfactual_bau,
                "counterfactual_p10": self.counterfactual_p10,
                "counterfactual_p90": self.counterfactual_p90,
                "impact": self.absolute_impact,
                "impact_pct": self.relative_impact_pct,
            },
            index=self.observed.index,
        )

    def to_scm_frame(self) -> pd.DataFrame:
        """Project onto :func:`normet.run_scm`'s panel-effect schema."""
        idx = self.observed.index
        return pd.DataFrame(
            {
                "observed": self.observed.to_numpy(dtype=float),
                "synthetic": self.counterfactual_bau.reindex(idx).to_numpy(dtype=float),
                "effect": self.absolute_impact.reindex(idx).to_numpy(dtype=float),
                "lower": self.counterfactual_p10.reindex(idx).to_numpy(dtype=float),
                "upper": self.counterfactual_p90.reindex(idx).to_numpy(dtype=float),
            },
            index=pd.Index(idx, name="date"),
        )


class HarmonicCounterfactual:
    """168-D DoW×Hour + Fourier harmonics + trend + optional covariates & Ridge CV counterfactual."""

    def __init__(
        self,
        n_harmonics: int = 4,
        alpha_ridge: float | str = 1.0,
        include_trend: bool = True,
        bank_holidays: list[str] | None = None,
        *,
        alpha_grid: Sequence[float] | None = None,
        cv_folds: int = 5,
        standardize_covariates: bool = True,
        quadratic_covariates: bool = False,
    ) -> None:
        if isinstance(alpha_ridge, str):
            if alpha_ridge.lower() != "auto":
                raise ValueError(f"alpha_ridge must be numeric >= 0 or 'auto', got {alpha_ridge!r}")
        elif float(alpha_ridge) < 0.0:
            raise ValueError(f"alpha_ridge must be non-negative, got {alpha_ridge}")
        if int(cv_folds) < 2:
            raise ValueError(f"cv_folds must be >= 2, got {cv_folds}")

        self.n_harmonics = n_harmonics
        self.alpha_ridge: float | str = alpha_ridge
        self.include_trend = include_trend
        self.bank_holidays = set(pd.to_datetime(bank_holidays).date) if bank_holidays else set()
        self.alpha_grid = list(alpha_grid) if alpha_grid is not None else None
        self.cv_folds = int(cv_folds)
        self.standardize_covariates = bool(standardize_covariates)
        self.quadratic_covariates = bool(quadratic_covariates)

        self.model: Ridge | None = None
        self.feature_names: list[str] = []
        self.res_std: float = 1.0
        self.alpha_selected_: float = 1.0 if isinstance(alpha_ridge, str) else float(alpha_ridge)
        self.cv_scores_: dict[float, float] | None = None
        self.validation_bias_pct_: float | None = None
        self.validation_rmse_: float | None = None
        self.covariate_names_: list[str] = []
        self.cov_mean_: pd.Series | None = None
        self.cov_std_: pd.Series | None = None
        self._t0: pd.Timestamp | None = None
        self._train_X: np.ndarray | None = None
        self._train_y: np.ndarray | None = None
        self._train_residuals: np.ndarray | None = None

    def _clean_covs(
        self,
        times: pd.DatetimeIndex,
        covariates: pd.DataFrame,
        *,
        split_at: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        block = covariates[self.covariate_names_].reindex(times).copy()
        for col in self.covariate_names_:
            block[col] = pd.to_numeric(block[col], errors="coerce")
        if split_at is not None:
            split_ts = _on_index_clock(split_at, times)
            pre_m = np.asarray(times < split_ts, dtype=bool)
            if np.any(pre_m) and not np.all(pre_m):
                pre_clean = block.loc[pre_m].interpolate().bfill().ffill().fillna(0.0)
                seeded = pd.concat([pre_clean.tail(1), block.loc[~pre_m]])
                post_clean = seeded.interpolate().ffill().iloc[1:].bfill().fillna(0.0)
                return pd.concat([pre_clean, post_clean]).reindex(times)
        return block.interpolate().bfill().ffill().fillna(0.0)

    def _prepare_covariate_block(
        self,
        times: pd.DatetimeIndex,
        covariates: pd.DataFrame,
        *,
        split_at: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        missing = [c for c in self.covariate_names_ if c not in covariates.columns]
        if missing:
            raise ValueError(f"covariates missing required column(s): {missing}")
        block = self._clean_covs(times, covariates, split_at=split_at)
        if self.standardize_covariates and self.cov_mean_ is not None and self.cov_std_ is not None:
            block = (block - self.cov_mean_) / self.cov_std_
        cols: dict[str, np.ndarray] = {}
        for col in self.covariate_names_:
            vals = block[col].to_numpy(dtype=np.float64)
            cols[f"cov_{col}"] = vals
            if self.quadratic_covariates:
                cols[f"cov_sq_{col}"] = vals**2
        return pd.DataFrame(cols, index=times)

    def _build_feature_matrix(
        self,
        times: pd.DatetimeIndex,
        t0_timestamp: pd.Timestamp,
        covariates: pd.DataFrame | None = None,
        *,
        split_cov_at: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        dow_hour = pd.Categorical(
            [f"dow_{d}_h_{h:02d}" for d, h in zip(times.dayofweek, times.hour, strict=True)],
            categories=_DOW_HOUR_CATEGORIES,
        )
        parts: list[pd.DataFrame] = [
            pd.get_dummies(dow_hour, prefix="dh", drop_first=True, dtype=np.float64).set_axis(times)
        ]
        extra: dict[str, Any] = {}
        t0_aligned = _on_index_clock(t0_timestamp, times)
        if self.include_trend:
            extra["linear_trend"] = ((times - t0_aligned).total_seconds() / 3600.0) / 8766.0
        t_utc = times.tz_convert("UTC").tz_localize(None) if times.tz is not None else times
        years_j2000 = (t_utc - pd.Timestamp("2000-01-01 00:00:00")).total_seconds().to_numpy(
            dtype=np.float64
        ) / (365.25 * 86400.0)
        for k in range(1, self.n_harmonics + 1):
            ang = 2.0 * np.pi * k * years_j2000
            extra[f"fourier_sin_{k}"], extra[f"fourier_cos_{k}"] = np.sin(ang), np.cos(ang)
        if self.bank_holidays:
            extra["is_bank_holiday"] = np.asarray(
                [t.date() in self.bank_holidays for t in times], dtype=np.float64
            )
        if extra:
            parts.append(pd.DataFrame(extra, index=times))
        if covariates is not None and self.covariate_names_:
            parts.append(self._prepare_covariate_block(times, covariates, split_at=split_cov_at))
        return pd.concat(parts, axis=1).fillna(0.0)

    def _fit_cov_scaler(self, index: pd.DatetimeIndex, covariates: pd.DataFrame) -> None:
        raw = self._clean_covs(index, covariates)
        self.cov_mean_ = raw.mean()
        sd = raw.std(ddof=0)
        self.cov_std_ = sd.where(sd > 1e-8, 1.0).fillna(1.0)

    def fit(
        self,
        series: pd.Series,
        validation_split_date: str | pd.Timestamp | None = None,
        *,
        covariates: pd.DataFrame | None = None,
    ) -> HarmonicCounterfactual:
        index = series.index
        if not isinstance(index, pd.DatetimeIndex):
            raise ValueError("Input series must have a pd.DatetimeIndex.")
        if len(series) == 0:
            raise ValueError("Input series is empty; cannot fit HarmonicCounterfactual.")

        if not index.is_monotonic_increasing:
            series = series.sort_index()
            index = pd.DatetimeIndex(series.index)
        y_all = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        observed = np.isfinite(y_all)
        if not observed.any():
            raise ValueError(
                "Input series has no observed value; cannot fit HarmonicCounterfactual."
            )
        t0 = index[0]
        self._t0 = t0
        split_ts = (
            _on_index_clock(validation_split_date, index)
            if validation_split_date is not None
            else None
        )
        if (
            split_ts is not None
            and (index < split_ts).sum() >= 3
            and (index >= split_ts).sum() >= 1
        ):
            stat_mask = np.asarray(index < split_ts, dtype=bool)
        else:
            stat_mask = np.ones(len(index), dtype=bool)
        fit_rows = stat_mask & observed

        if covariates is not None:
            if not isinstance(covariates, pd.DataFrame):
                raise ValueError("`covariates` must be a pandas.DataFrame indexed by datetime.")
            self.covariate_names_ = list(covariates.columns)
            self._fit_cov_scaler(index[stat_mask], covariates)
        else:
            self.covariate_names_, self.cov_mean_, self.cov_std_ = [], None, None

        X_init = self._build_feature_matrix(index, t0_timestamp=t0, covariates=covariates)
        self.feature_names = list(X_init.columns)

        from sklearn.linear_model import Ridge

        X_cv, y_cv = X_init.loc[fit_rows].to_numpy(dtype=float), y_all[fit_rows]

        if isinstance(self.alpha_ridge, str) and self.alpha_ridge.lower() == "auto":
            grid = (
                np.asarray(self.alpha_grid, dtype=float)
                if self.alpha_grid is not None
                else np.geomspace(1e-2, 1e3, 15)
            )
            n_cv = len(y_cv)
            n_folds = min(self.cv_folds, max(2, n_cv // 24)) if n_cv >= 8 else min(2, n_cv)
            blocks = [
                b
                for b in np.array_split(np.arange(n_cv), max(n_folds, 2))
                if len(b) > 0 and n_cv - len(b) >= 2
            ]
            if len(blocks) >= 2:
                all_pos = np.arange(n_cv)
                scores: dict[float, float] = {}
                for alpha_cand in grid:
                    mses = []
                    for val_idx in blocks:
                        tr_mask = np.ones(n_cv, dtype=bool)
                        tr_mask[val_idx] = False
                        mdl_cv = Ridge(alpha=float(alpha_cand), fit_intercept=True).fit(
                            X_cv[all_pos[tr_mask]], y_cv[all_pos[tr_mask]]
                        )
                        mses.append(
                            float(np.mean((y_cv[val_idx] - mdl_cv.predict(X_cv[val_idx])) ** 2))
                        )
                    scores[float(alpha_cand)] = float(np.mean(mses))
                self.cv_scores_, self.alpha_selected_ = scores, min(scores, key=scores.__getitem__)
            else:
                self.cv_scores_, self.alpha_selected_ = None, 1.0
        else:
            self.cv_scores_, self.alpha_selected_ = None, float(self.alpha_ridge)

        val_mask = ~stat_mask & observed
        if split_ts is not None and val_mask.any() and y_cv.size:
            mdl_v = Ridge(alpha=self.alpha_selected_, fit_intercept=True).fit(X_cv, y_cv)
            val_preds = np.maximum(0.0, mdl_v.predict(X_init.loc[val_mask].to_numpy(dtype=float)))
            val_obs = y_all[val_mask]
            val_obs_m = float(np.mean(val_obs))
            self.validation_bias_pct_ = float(
                ((float(np.mean(val_preds)) - val_obs_m) / max(val_obs_m, _PCT_DENOM_FLOOR)) * 100.0
            )
            self.validation_rmse_ = float(np.sqrt(np.mean((val_obs - val_preds) ** 2)))
        else:
            self.validation_bias_pct_ = self.validation_rmse_ = None

        if covariates is not None and self.covariate_names_ and not np.all(stat_mask):
            self._fit_cov_scaler(index, covariates)
            X_full = self._build_feature_matrix(index, t0_timestamp=t0, covariates=covariates)
        else:
            X_full = X_init

        self.feature_names = list(X_full.columns)
        X_arr, y_obs = X_full.to_numpy(dtype=float)[observed], y_all[observed]
        self.model = Ridge(alpha=self.alpha_selected_, fit_intercept=True).fit(X_arr, y_obs)
        residuals = y_obs - self.model.predict(X_arr)
        n_obs_tr = int(X_arr.shape[0])
        if n_obs_tr >= 2:
            s_tr = np.linalg.svd(X_arr - X_arr.mean(axis=0, keepdims=True), compute_uv=False)
            alpha_eff = max(float(self.alpha_selected_), 0.0)
            s2 = s_tr**2
            denom_s = s2 + alpha_eff
            d_k = np.where(denom_s > 0.0, s2 / denom_s, 0.0)
            nu_res = max(float(n_obs_tr - 1) - float(np.sum(d_k * (2.0 - d_k))), 1.0)
            self.res_std = float(np.sqrt(float(np.dot(residuals, residuals)) / nu_res))
        else:
            self.res_std = float(np.std(residuals))
        self._train_X, self._train_y, self._train_residuals = (
            X_arr.copy(),
            y_obs.copy(),
            residuals.copy(),
        )
        log.info(
            "HarmonicCounterfactual fitted on %d observed timestamps (alpha=%.4g, res_std=%.2f)",
            int(observed.sum()),
            self.alpha_selected_,
            self.res_std,
        )
        return self

    def predict(
        self,
        future_times: pd.DatetimeIndex,
        t0_timestamp: pd.Timestamp | str | None = None,
        *,
        covariates: pd.DataFrame | None = None,
        split_cov_at: pd.Timestamp | str | None = None,
    ) -> pd.Series:
        if self.model is None:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        if self.covariate_names_ and covariates is None:
            raise ValueError(
                f"Model was fitted with covariates {self.covariate_names_}; pass `covariates` to predict()."
            )
        if t0_timestamp is None:
            if self._t0 is None:
                raise ValueError("`t0_timestamp` is required when model has no stored `_t0`.")
            t0_eff = _on_index_clock(self._t0, future_times)
        else:
            t0_eff = _on_index_clock(t0_timestamp, future_times)
        split_eff = (
            _on_index_clock(split_cov_at, future_times) if split_cov_at is not None else None
        )
        X_aligned = self._build_feature_matrix(
            future_times,
            t0_timestamp=t0_eff,
            covariates=covariates,
            split_cov_at=split_eff,
        ).reindex(columns=self.feature_names, fill_value=0.0)
        return pd.Series(
            np.maximum(0.0, self.model.predict(X_aligned.to_numpy(dtype=float))),
            index=future_times,
            name="counterfactual_bau",
        )

    def evaluate_intervention(
        self,
        full_series: pd.Series,
        train_end_date: str | pd.Timestamp,
        intervention_start_date: str | pd.Timestamp,
        val_start_date: str | pd.Timestamp | None = None,
        *,
        covariates: pd.DataFrame | None = None,
        uncertainty: str = "parametric",
        n_boot: int = 200,
        block_hours: int = 24,
        random_state: int = 7_654_321,
        residual_carryover: bool = False,
        carryover_min_phi: float = 0.2,
        carryover_window: int = 6,
    ) -> HarmonicCounterfactualResult:
        unc_mode = (uncertainty or "parametric").lower()
        if unc_mode not in {"parametric", "block_bootstrap"}:
            raise ValueError(
                f"uncertainty must be 'parametric' or 'block_bootstrap', got {uncertainty!r}"
            )
        index = full_series.index
        if not isinstance(index, pd.DatetimeIndex):
            raise ValueError("full_series must have a pd.DatetimeIndex.")
        if len(full_series) == 0:
            raise ValueError("full_series is empty; cannot evaluate intervention.")

        if not index.is_monotonic_increasing:
            full_series = full_series.sort_index()
            index = pd.DatetimeIndex(full_series.index)
        train_ts = _on_index_clock(train_end_date, index)
        interv_ts = _on_index_clock(intervention_start_date, index)
        val_ts = _on_index_clock(val_start_date, index) if val_start_date else train_ts

        train_mask = np.asarray(index <= train_ts, dtype=bool)
        if not np.any(train_mask):
            raise ValueError(
                f"Empty baseline window: no observations fall on or before train_end_date={train_ts} (series starts at {index[0]})."
            )
        if interv_ts <= train_ts:
            raise ValueError(
                f"intervention_start_date ({interv_ts}) must be strictly after train_end_date ({train_ts})."
            )
        interv_mask = np.asarray(index >= interv_ts, dtype=bool)
        if not np.any(interv_mask):
            raise ValueError(
                f"Empty post-intervention window: no observations fall on or after intervention_start_date={interv_ts} (series ends at {index[-1]})."
            )

        in_train_split = (
            val_ts
            if (val_start_date is not None and val_ts <= train_ts and bool(np.any(index < val_ts)))
            else None
        )
        self.fit(
            full_series[train_mask],
            validation_split_date=in_train_split,
            covariates=covariates.reindex(index[train_mask]) if covariates is not None else None,
        )
        t0 = index[0]
        bau_full = self.predict(
            index, t0_timestamp=t0, covariates=covariates, split_cov_at=interv_ts
        )
        bau_values = bau_full.to_numpy(dtype=float)

        boot_net_stats: dict[str, float] = {}
        if unc_mode == "parametric":
            p10_full = pd.Series(np.maximum(0.0, bau_values - _Z90 * self.res_std), index=index)
            p90_full = pd.Series(bau_values + _Z90 * self.res_std, index=index)
        else:
            assert (
                self._train_X is not None
                and self._train_y is not None
                and self._train_residuals is not None
            )
            X_tr, y_tr, r_tr = self._train_X, self._train_y, self._train_residuals
            X_eval = (
                self._build_feature_matrix(
                    index, t0_timestamp=t0, covariates=covariates, split_cov_at=interv_ts
                )
                .reindex(columns=self.feature_names, fill_value=0.0)
                .to_numpy(dtype=float)
            )
            n_tr, n_p = X_tr.shape
            n_tot = len(index)
            B = min(max(1, int(block_hours)), max(1, n_tr // 3))
            n_b_tr, n_b_tot = int(np.ceil(n_tr / B)), int(np.ceil(n_tot / B))
            rng = np.random.default_rng(int(random_state))
            eye_p = np.eye(n_p, dtype=float) * max(float(self.alpha_selected_), 1e-8)
            n_rep = max(10, int(n_boot))
            boot_draws = np.empty((n_rep, n_tot), dtype=float)
            r_centered = r_tr - float(np.mean(r_tr))
            max_start = max(1, n_tr - B + 1)
            for bi in range(n_rep):
                idx_tr = np.concatenate(
                    [np.arange(s, s + B) for s in rng.integers(0, max_start, size=n_b_tr)]
                )[:n_tr]
                Xb, yb = X_tr[idx_tr], y_tr[idx_tr]
                xb_mu, yb_mu = Xb.mean(axis=0), float(yb.mean())
                Xbc = Xb - xb_mu
                lhs, rhs = Xbc.T @ Xbc + eye_p, Xbc.T @ (yb - yb_mu)
                try:
                    coef_b = np.linalg.solve(lhs, rhs)
                except np.linalg.LinAlgError:
                    coef_b, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
                mu_b = (yb_mu - float(np.dot(xb_mu, coef_b))) + X_eval @ coef_b
                idx_res = np.concatenate(
                    [np.arange(s, s + B) for s in rng.integers(0, max_start, size=n_b_tot)]
                )[:n_tot]
                boot_draws[bi] = np.maximum(0.0, mu_b + r_centered[idx_res])
            p10_full = pd.Series(np.quantile(boot_draws, 0.10, axis=0), index=index)
            p90_full = pd.Series(np.quantile(boot_draws, 0.90, axis=0), index=index)

        pre_mask = np.asarray(index < interv_ts, dtype=bool)
        y_pre, bau_pre = full_series.to_numpy(dtype=float)[pre_mask], bau_values[pre_mask]
        fin_pre = np.isfinite(y_pre) & np.isfinite(bau_pre)
        r_pre = y_pre[fin_pre] - bau_pre[fin_pre]
        pre_times_fin = index[pre_mask][fin_pre]
        idx_ns = index.to_numpy(dtype="datetime64[ns]").astype(np.int64)
        dt_sec = (
            float(np.median(np.diff(idx_ns))) / 1e9
            if len(index) >= 2 and float(np.median(np.diff(idx_ns))) > 0.0
            else 3600.0
        )
        phi1 = 0.0
        if len(r_pre) >= 12:
            if len(pre_times_fin) >= 2:
                pre_ns = pre_times_fin.to_numpy(dtype="datetime64[ns]").astype(np.int64)
                gaps_pre = np.diff(pre_ns) / 1e9
                adj_ok = (gaps_pre >= 0.5 * dt_sec) & (gaps_pre <= 1.5 * dt_sec)
                r_prev, r_next = r_pre[:-1][adj_ok], r_pre[1:][adj_ok]
            else:
                r_prev, r_next = r_pre[:-1], r_pre[1:]
            if len(r_prev) >= 8 and float(np.std(r_prev)) > 1e-12 and float(np.std(r_next)) > 1e-12:
                phi1 = float(np.clip(np.corrcoef(r_prev, r_next)[0, 1], 0.0, 0.99))

        carryover_applied, carryover_r0 = False, 0.0
        if (
            residual_carryover
            and interv_mask.any()
            and phi1 >= float(carryover_min_phi)
            and len(r_pre) > 0
        ):
            carryover_r0 = float(np.mean(r_pre[-max(1, min(int(carryover_window), len(r_pre))) :]))
            t_last_pre = pre_times_fin[-1]
            elapsed_steps = np.maximum(
                1.0,
                (index[interv_mask] - t_last_pre).total_seconds().to_numpy(dtype=float)
                / max(dt_sec, 1e-6),
            )
            cvec = carryover_r0 * (phi1**elapsed_steps)
            for attr_s, target in ((bau_full, "bau"), (p10_full, "p10"), (p90_full, "p90")):
                arr = attr_s.to_numpy(dtype=float).copy()
                arr[interv_mask] = np.maximum(0.0, arr[interv_mask] + cvec)
                if target == "bau":
                    bau_full = pd.Series(arr, index=index)
                elif target == "p10":
                    p10_full = pd.Series(arr, index=index)
                else:
                    p90_full = pd.Series(arr, index=index)
            if unc_mode == "block_bootstrap":
                boot_draws[:, interv_mask] = np.maximum(
                    0.0, boot_draws[:, interv_mask] + cvec[None, :]
                )
            carryover_applied = True

        if unc_mode == "block_bootstrap" and interv_mask.any():
            boot_imp = np.nanmean(
                full_series.to_numpy(dtype=float)[interv_mask][None, :]
                - boot_draws[:, interv_mask],
                axis=1,
            )
            boot_net_stats = {
                "net_impact_se": round(float(np.std(boot_imp, ddof=1)), 3),
                "net_impact_p10": round(float(np.quantile(boot_imp, 0.10)), 2),
                "net_impact_p90": round(float(np.quantile(boot_imp, 0.90)), 2),
            }

        pre_audit_metrics: dict[str, Any] = {}
        if covariates is not None and int(fin_pre.sum()) >= 15:
            cov_pre = covariates.reindex(index[pre_mask]).iloc[fin_pre]
            num_cols = [c for c in cov_pre.columns if pd.api.types.is_numeric_dtype(cov_pre[c])]
            if num_cols:
                from ..core.separability import counterfactual_separability_audit

                X_pre = (
                    cov_pre[num_cols]
                    .apply(pd.to_numeric, errors="coerce")
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                )
                pa = counterfactual_separability_audit(
                    y_pre[fin_pre],
                    bau_pre[fin_pre],
                    X_pre,
                    nonlinear=False,
                    met_names=num_cols,
                    n_boot=0,
                    seed=int(random_state),
                )
                pre_audit_metrics = {
                    "pre_rc_score_linear": round(float(pa["rc_score_linear"]), 4),
                    "pre_rho_lb_raw": round(float(pa["interaction_rho_lb_raw"]), 4),
                }

        impact_abs = full_series - bau_full
        impact_pct = (impact_abs / np.maximum(bau_full, _PCT_DENOM_FLOOR)) * 100.0
        post_train_val_mask = (
            (index > train_ts)
            & (index >= (val_ts if val_ts > train_ts else train_ts))
            & (index < interv_ts)
            & full_series.notna().to_numpy(dtype=bool)
        )
        if int(post_train_val_mask.sum()) > 0:
            v_obs = float(full_series[post_train_val_mask].mean())
            v_bau = float(bau_full[post_train_val_mask].mean())
            val_bias_pct = float(((v_bau - v_obs) / max(v_obs, _PCT_DENOM_FLOOR)) * 100.0)
        elif in_train_split is not None and self.validation_bias_pct_ is not None:
            val_bias_pct = float(self.validation_bias_pct_)
        else:
            if val_start_date is not None and val_ts <= index[0]:
                log.warning(
                    "val_start_date %s leaves no training observations before validation; reporting NaN validation bias.",
                    val_ts,
                )
            val_bias_pct = float("nan")

        obs_all_arr = pd.to_numeric(full_series, errors="coerce").to_numpy(dtype=float)
        bau_final_arr = bau_full.to_numpy(dtype=float)
        valid_interv = interv_mask & np.isfinite(obs_all_arr) & np.isfinite(bau_final_arr)
        if np.any(valid_interv):
            mean_obs_i = float(np.mean(obs_all_arr[valid_interv]))
            mean_bau_i = float(np.mean(bau_final_arr[valid_interv]))
            net_imp = float(mean_obs_i - mean_bau_i)
            net_pct = float((net_imp / max(mean_bau_i, _PCT_DENOM_FLOOR)) * 100.0)
        else:
            mean_obs_i = mean_bau_i = net_imp = net_pct = float("nan")
        hac_se, _ = (
            newey_west_se_mean(obs_all_arr[valid_interv] - bau_final_arr[valid_interv])
            if int(valid_interv.sum()) >= 2
            else (float("nan"), 0)
        )

        summary: dict[str, Any] = {
            "train_end": str(train_ts),
            "intervention_start": str(interv_ts),
            "alpha_ridge": round(float(self.alpha_selected_), 6),
            "uncertainty_method": unc_mode,
            "validation_bias_pct": round(val_bias_pct, 2)
            if np.isfinite(val_bias_pct)
            else float("nan"),
            "mean_observed_during_intervention": round(mean_obs_i, 2),
            "mean_counterfactual_bau": round(mean_bau_i, 2),
            "net_impact_ugm3": round(net_imp, 2),
            "net_impact_pct": round(net_pct, 2),
            "net_impact_hac_se": round(float(hac_se), 3) if np.isfinite(hac_se) else float("nan"),
            **boot_net_stats,
            **pre_audit_metrics,
        }
        if residual_carryover:
            summary.update(
                residual_carryover_applied=bool(carryover_applied),
                pre_residual_phi1=round(float(phi1), 4),
                carryover_initial_residual=round(float(carryover_r0), 3),
            )

        coef_dict = (
            {
                n: float(c)
                for n, c in zip(self.feature_names, self.model.coef_, strict=True)
                if abs(c) > 0.01
            }
            if self.model is not None
            else {}
        )
        return HarmonicCounterfactualResult(
            observed=full_series,
            counterfactual_bau=bau_full,
            counterfactual_p10=p10_full,
            counterfactual_p90=p90_full,
            absolute_impact=impact_abs,
            relative_impact_pct=impact_pct,
            validation_bias_pct=val_bias_pct,
            coefficients=coef_dict,
            summary_metrics=summary,
        )
