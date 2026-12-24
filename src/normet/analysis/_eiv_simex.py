"""Second-tier SIMEX simulation-extrapolation meteorological EIV debiasing."""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..core.exceptions import ConfigError, DataError
from ..utils._config import DEFAULT_SEED, available_cores
from ..utils.featureeng import add_met_physics_features, wind_to_uv
from .mediation import _ensure_dated_frame, _oof_linear_r2, _safe_theil_sen_per_year
from .normalise import _is_time_feature, dml_normalise, normalise

# ---------------------------------------------------------------------------
# 2. Model-agnostic SIMEX EIV debiasing (with AR(1)/OU correlated errors)
# ---------------------------------------------------------------------------


@dataclass
class SimexResult:
    """SIMEX output. The trend SE measures conditional Monte Carlo variability.

    The trend of the exported series is reported separately because clipping and
    nonlinear slope estimators need not commute with extrapolation.
    """

    df: pd.DataFrame
    curve: pd.DataFrame
    noisy_vars: list[str]
    noise_sd: dict[str, float]
    noise_mode: str
    extrapolant: str
    trend_estimator: str
    trend_naive_per_year: float
    trend_simex_per_year: float
    trend_simex_linear_per_year: float
    trend_simex_se_per_year: float
    trend_correction_per_year: float
    attenuation_ratio: float
    mrf_naive: float
    mrf_simex: float
    warnings: list[str] = field(default_factory=list)
    error_autocorr: float = 0.0
    error_tau_hours: float | None = None
    trajectory_trend_per_year: float = float("nan")
    refreshed_columns: list[str] = field(default_factory=list)

    def to_normet_frame(self) -> pd.DataFrame:
        return self.df[["observed", "normalised", "naive_normalised"]].copy()

    def to_dict(self) -> dict[str, Any]:
        f_keys = (
            "trend_naive_per_year",
            "trend_simex_per_year",
            "trend_simex_linear_per_year",
            "trend_simex_se_per_year",
            "trajectory_trend_per_year",
            "trend_correction_per_year",
            "attenuation_ratio",
            "mrf_naive",
            "mrf_simex",
            "error_autocorr",
        )
        return {
            "noisy_vars": list(self.noisy_vars),
            "noise_sd": {k: float(v) for k, v in self.noise_sd.items()},
            "noise_mode": self.noise_mode,
            "extrapolant": self.extrapolant,
            "trend_estimator": self.trend_estimator,
            **{k: float(getattr(self, k)) for k in f_keys},
            "error_tau_hours": None
            if self.error_tau_hours is None
            else float(self.error_tau_hours),
            "refreshed_columns": list(self.refreshed_columns),
            "warnings": list(self.warnings),
        }

    def summary(self) -> str:
        noise_desc = ", ".join(f"{k}={v:.4g}" for k, v in self.noise_sd.items())
        lines = [
            f"SIMEX EIV Debiasing (mode={self.noise_mode}, extrapolant={self.extrapolant}, trend={self.trend_estimator})",
            f"  Perturbed covariates    : {noise_desc}",
        ]
        if self.refreshed_columns:
            lines.append(f"  Refreshed derived cols  : {', '.join(self.refreshed_columns)}")
        lines.extend(
            [
                f"  Naive trend             : {self.trend_naive_per_year:+.4g} /yr",
                f"  SIMEX-debiased trend    : {self.trend_simex_per_year:+.4g} /yr (Monte Carlo SE {self.trend_simex_se_per_year:.4g} /yr) (linear extrapolant: {self.trend_simex_linear_per_year:+.4g} /yr)",
                f"  Exported series trend   : {self.trajectory_trend_per_year:+.4g} /yr",
                f"  EIV bias correction     : {self.trend_correction_per_year:+.4g} /yr (attenuation ratio={self.attenuation_ratio:.3f})",
                f"  Meteorological removal (MRF): naive={100.0 * self.mrf_naive:.1f}% -> SIMEX={100.0 * self.mrf_simex:.1f}%",
            ]
        )
        if self.warnings:
            lines.append("  Warnings: " + "; ".join(self.warnings))
        return "\n".join(lines)


def _trend_slope_per_year(series: pd.Series, estimator: str) -> float:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 10:
        return float("nan")
    if estimator == "theil_sen":
        return _safe_theil_sen_per_year(clean)
    if estimator == "ols":
        dates = pd.DatetimeIndex(clean.index)
        t_yr = (dates - dates[0]).total_seconds().to_numpy(dtype=np.float64) / (86400.0 * 365.25)
        t_c, y = t_yr - float(np.mean(t_yr)), clean.to_numpy(dtype=np.float64)
        denom = float(np.dot(t_c, t_c))
        return float("nan") if denom <= 1e-12 else float(np.dot(t_c, y - float(np.mean(y))) / denom)
    raise ConfigError(f"`trend_estimator` must be 'theil_sen' or 'ols', got {estimator!r}.")


def _poly_extrapolate_weights(lambdas: np.ndarray, degree: int) -> np.ndarray:
    X = np.vstack([lambdas**d for d in range(degree + 1)]).T
    return np.array([(-1.0) ** d for d in range(degree + 1)], dtype=np.float64) @ np.linalg.pinv(X)


def _rational_extrapolate(
    lambdas: np.ndarray, values: np.ndarray, ses: np.ndarray
) -> tuple[np.ndarray, float, bool]:
    from scipy.optimize import least_squares

    w_q = _poly_extrapolate_weights(lambdas, min(2, len(lambdas) - 1))
    q_val, q_se = float(w_q @ values), float(np.sqrt(np.sum((w_q * ses) ** 2)))
    if len(lambdas) < 4 or not np.all(np.isfinite(values)):
        return w_q, q_se, False
    y0, y_end = float(values[0]), float(values[-1])
    span = y_end - y0
    if abs(span) <= 1e-12:
        return w_q, q_se, False
    p0 = np.array([y_end + 0.5 * span, -1.5 * span, 2.0], dtype=np.float64)
    try:
        opt = least_squares(
            lambda p: (p[0] + p[1] / (p[2] + lambdas)) - values,
            p0,
            bounds=([-np.inf, -np.inf, 1.05], [np.inf, np.inf, 50.0]),
            max_nfev=400,
        )
    except Exception:
        return w_q, q_se, False
    if not opt.success:
        return w_q, q_se, False
    a_hat, b_hat, c_hat = (float(v) for v in opt.x)
    X_q = np.vstack([lambdas**d for d in range(3)]).T
    rss_q = float(np.sum((X_q @ (np.linalg.pinv(X_q) @ values) - values) ** 2))
    if float(np.sum(opt.fun**2)) > max(rss_q * 1.5, 1e-12) and rss_q > 0.0:
        return w_q, q_se, False
    theta_rat = a_hat + b_hat / (c_hat - 1.0)
    if not np.isfinite(theta_rat) or abs(theta_rat - y0) > 6.0 * max(abs(q_val - y0), abs(span)):
        return w_q, q_se, False
    J = opt.jac
    grad = np.array([1.0, 1.0 / (c_hat - 1.0), -b_hat / ((c_hat - 1.0) ** 2)], dtype=np.float64)
    inv_jtj = np.linalg.pinv(J.T @ J)
    cov_p = inv_jtj @ (J.T @ np.diag(ses**2) @ J) @ inv_jtj
    design = np.column_stack((np.ones(len(lambdas)), 1.0 / (c_hat + lambdas)))
    weights = np.array([1.0, 1.0 / (c_hat - 1.0)]) @ np.linalg.pinv(design)
    return weights, float(np.sqrt(np.maximum(0.0, grad @ cov_p @ grad))), True


def _estimate_ensemble_noise_sd(df: pd.DataFrame, cols: Sequence[str], *, noise_mode: str) -> float:
    use = [c for c in cols if c in df.columns]
    if len(use) < 2:
        raise ConfigError("`reanalysis_cols` needs at least 2 replicate columns to estimate noise.")
    mat = df[use].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    ok = np.all(np.isfinite(mat), axis=1) & (
        np.all(mat > 0.0, axis=1) if noise_mode == "multiplicative" else True
    )
    mat_use = np.log(mat[ok]) if noise_mode == "multiplicative" else mat[ok]
    if len(mat_use) < 10:
        raise DataError(
            "Need at least 10 complete rows across `reanalysis_cols` to estimate noise."
        )
    return float(np.sqrt(max(0.0, float(np.mean(np.var(mat_use, axis=1, ddof=1))))))


_WS_NAMES: tuple[str, ...] = ("ws", "wind_speed")
_BLH_NAMES: tuple[str, ...] = ("blh", "pblh")
_USTAR_NAMES: tuple[str, ...] = ("u_star", "ustar", "friction_velocity")
_NON_KINEMATIC_MET_NAMES: tuple[str, ...] = (
    "t2m",
    "temp",
    "temperature",
    "air_temp",
    "rh",
    "relative_humidity",
    "d2m",
    "dewpoint",
    "sp",
    "surface_pressure",
    "pressure",
    "ssrd",
    "solar_radiation",
    "tp",
    "precip",
    "precipitation",
)


def _num(frame: pd.DataFrame, col: str) -> np.ndarray:
    return pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=np.float64)


def _same_values(a: np.ndarray, b: np.ndarray) -> bool:
    """Equal finite masks and values equal to a relative 1e-6."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    fin_a, fin_b = np.isfinite(a), np.isfinite(b)
    if a.shape != b.shape or not np.array_equal(fin_a, fin_b):
        return False
    if not np.any(fin_a):
        return True
    scale = max(float(np.max(np.abs(a[fin_a]))), 1e-12)
    return bool(np.allclose(a[fin_a], b[fin_a], rtol=1e-6, atol=1e-9 * scale))


def _plan_physics_refresh(
    work: pd.DataFrame, noisy_vars: Sequence[str], relevant: Sequence[str] | None
) -> tuple[Callable[[pd.DataFrame], None], list[str], list[str]]:
    """Plan how SIMEX rebuilds derived physics columns from perturbed inputs.

    A derived column (``ventilation_coef``, ``mechanical_mixing_scale``, ``u_wind`` /
    ``v_wind``, ``stagnation_memory``, ``shear_stability_proxy``) is rebuilt only from
    inputs that reproduce its stored values on the unperturbed table, so the perturbed
    table at zero noise equals the original one. The inputs are found among the usual
    column names and the perturbed columns, so a BLH column named e.g. ``pbl_height``
    is recognised by ``ventilation_coef = ws * pbl_height``. ``relevant`` limits the
    check to the columns the estimator reads (``None``: every column).

    Returns ``(apply, refreshed_columns, warnings)``. Raises ``ConfigError`` when a
    relevant derived column depends on a perturbed column by its usual name but cannot
    be reproduced (built with other parameters, per site, or edited): left frozen it
    would absorb the signal SIMEX perturbs, rebuilt with defaults it would differ from
    the original at zero noise.
    """
    cols = set(work.columns)
    noisy = [str(v) for v in noisy_vars]
    keep = set(relevant) if relevant is not None else cols

    def cands(names: Sequence[str]) -> list[str]:
        return [c for c in names if c in cols] + [v for v in noisy if v not in names]

    def vent(f: pd.DataFrame, w: str, b: str) -> dict[str, np.ndarray]:
        return {"ventilation_coef": _num(f, w) * _num(f, b)}

    def mms(f: pd.DataFrame, u: str, b: str) -> dict[str, np.ndarray]:
        return {
            "mechanical_mixing_scale": np.maximum(_num(f, u), 0.0) * np.maximum(_num(f, b), 0.0)
        }

    def uv(f: pd.DataFrame, w: str, d: str) -> dict[str, np.ndarray]:
        u, v = wind_to_uv(_num(f, w), _num(f, d), convention="meteorological")
        return {
            "u_wind": np.asarray(u, dtype=np.float64),
            "v_wind": np.asarray(v, dtype=np.float64),
        }

    def mem(f: pd.DataFrame, b: str, w: str | None) -> dict[str, np.ndarray]:
        out = add_met_physics_features(
            f,
            ws_col=w,
            wd_col=None,
            blh_col=b,
            temp_col=None,
            rh_col=None,
            dewpoint_col=None,
            ssrd_col=None,
            precip_col=None,
            include_memory=True,
        )
        return {"stagnation_memory": out["stagnation_memory"].to_numpy(dtype=np.float64)}

    def ssp(f: pd.DataFrame, w: str) -> dict[str, np.ndarray]:
        cr, wv = _num(f, "nocturnal_cooling_rate"), np.maximum(_num(f, w), 0.0)
        ok = np.isfinite(cr) & np.isfinite(wv)
        return {
            "shear_stability_proxy": np.where(ok, np.maximum(0.0, cr) / (wv * wv + 0.5), np.nan)
        }

    # (outputs, builder, role names, candidate inputs per role)
    specs: list[
        tuple[
            tuple[str, ...],
            Callable[..., dict[str, np.ndarray]],
            tuple[str, ...],
            list[list[Any]],
        ]
    ] = [
        (
            ("ventilation_coef",),
            vent,
            ("ws", "blh"),
            [cands(_WS_NAMES), cands(_BLH_NAMES)],
        ),
        (
            ("mechanical_mixing_scale",),
            mms,
            ("ustar", "blh"),
            [cands(_USTAR_NAMES), cands(_BLH_NAMES)],
        ),
        (("u_wind", "v_wind"), uv, ("ws", "wd"), [cands(_WS_NAMES), cands(("wd",))]),
        (
            ("stagnation_memory",),
            mem,
            ("blh", "ws"),
            [cands(_BLH_NAMES), [*cands(_WS_NAMES), None]],
        ),
    ]
    if "nocturnal_cooling_rate" in cols:
        specs.append((("shear_stability_proxy",), ssp, ("ws",), [cands(_WS_NAMES)]))

    from itertools import product

    role_cols: dict[str, set[str]] = {
        "ws": {c for c in _WS_NAMES if c in cols},
        "blh": {c for c in _BLH_NAMES if c in cols},
        "ustar": {c for c in _USTAR_NAMES if c in cols},
        "wd": {"wd"} & cols,
    }
    refreshers: list[tuple[Callable[..., dict[str, np.ndarray]], tuple[Any, ...], list[str]]] = []
    identified: set[str] = set()
    unbuildable: list[tuple[str, tuple[str, ...]]] = []
    for out_cols, builder, role_names, roles in specs:
        present_outs = [c for c in out_cols if c in cols]
        if not present_outs:
            continue
        is_relevant = bool(set(present_outs) & keep)
        match: tuple[Any, ...] | None = None
        for combo in product(*roles):
            named = [c for c in combo if c is not None]
            if len(set(named)) < len(named):
                continue
            built = builder(work, *combo)
            if all(_same_values(built[c], _num(work, c)) for c in present_outs):
                match = combo
                break
        if match is None:
            if is_relevant:
                for c in present_outs:
                    if c in keep:
                        unbuildable.append((c, role_names))
            continue
        for r_name, col in zip(role_names, match, strict=True):
            if col is not None:
                col_s = str(col)
                identified.add(col_s)
                role_cols[r_name].add(col_s)
        if is_relevant and (set(noisy) & {str(c) for c in match if c is not None}):
            refreshers.append((builder, match, present_outs))

    # Bulk Richardson scales as 1 / (ws^2 + 0.25): its stored value is updated by the ratio,
    # which is the identity at zero noise.
    ri_ws = next(
        (v for v in noisy if v in role_cols["ws"]),
        next((c for c in _WS_NAMES if c in cols), None),
    )
    use_ri = (
        "bulk_richardson" in cols
        and "bulk_richardson" in keep
        and ri_ws is not None
        and ri_ws in noisy
    )

    errors = [
        c
        for c, r_names in unbuildable
        if set(noisy) & set().union(*(role_cols[r] for r in r_names))
    ]
    if errors:
        raise ConfigError(
            f"SIMEX cannot rebuild {errors} from the perturbed columns {noisy}: the stored values "
            "do not match how SIMEX would recompute them (for example stagnation_memory built "
            "with a non-default residence_tau_hours or per site). Left frozen they would absorb "
            "the error SIMEX adds; pass `derive_fn` to rebuild them, or leave them out."
        )
    known_kinematic = set().union(*role_cols.values())
    unknown = [
        v
        for v in noisy
        if v not in identified and v not in known_kinematic and v not in _NON_KINEMATIC_MET_NAMES
    ]
    warn = (
        [
            f"Could not tell whether {[c for c, _ in unbuildable]} depend on {unknown}; if they do, "
            "pass `derive_fn` to rebuild them from the perturbed columns."
        ]
        if unbuildable and unknown
        else []
    )
    refreshed = [c for _, _, outs in refreshers for c in outs if c in keep] + (
        ["bulk_richardson"] if use_ri else []
    )

    def apply(df_pert: pd.DataFrame) -> None:
        for builder, combo, outs in refreshers:
            built = builder(df_pert, *combo)
            for c in outs:
                df_pert[c] = built[c]
        if use_ri and ri_ws is not None:
            w_old = np.maximum(_num(work, ri_ws), 0.0)
            w_new = np.maximum(_num(df_pert, ri_ws), 0.0)
            df_pert["bulk_richardson"] = _num(work, "bulk_richardson") * (
                (w_old * w_old + 0.25) / (w_new * w_new + 0.25)
            )

    return apply, refreshed, warn


def _generate_unit_ar1_noise(
    rng: np.random.Generator,
    n: int,
    dt_hours: np.ndarray | None,
    *,
    error_autocorr: float = 0.0,
    error_tau_hours: float | None = None,
) -> np.ndarray:
    """Draw unit-variance stationary Gaussian noise with optional AR(1)/OU persistence."""
    z = rng.standard_normal(n)
    if n <= 1 or (error_tau_hours is None and error_autocorr <= 0.0):
        return z
    if error_tau_hours is not None:
        tau = float(error_tau_hours)
        if dt_hours is not None and len(dt_hours) == n:
            dt_pos = np.where(np.isfinite(dt_hours) & (dt_hours > 0.0), dt_hours, np.inf)
            phi = np.where(dt_pos <= 10.0 * tau, np.exp(-dt_pos / tau), 0.0)
        else:
            phi = np.full(n, float(np.exp(-1.0 / tau)), dtype=np.float64)
    else:
        rho = float(np.clip(error_autocorr, 0.0, 0.995))
        if dt_hours is not None and len(dt_hours) == n:
            fin_dt = dt_hours[np.isfinite(dt_hours) & (dt_hours > 0.0)]
            med_dt = float(np.median(fin_dt)) if fin_dt.size > 0 else 1.0
            ratio = np.where(
                np.isfinite(dt_hours) & (dt_hours > 0.0), dt_hours / max(med_dt, 1e-6), np.inf
            )
            phi = np.where(np.isfinite(ratio), np.power(rho, ratio), 0.0)
        else:
            phi = np.full(n, rho, dtype=np.float64)
    phi = np.clip(phi, 0.0, 0.995)
    scale = np.sqrt(np.maximum(0.0, 1.0 - phi * phi))
    u = np.empty(n, dtype=np.float64)
    u[0] = z[0]
    for i in range(1, n):
        u[i] = phi[i] * u[i - 1] + scale[i] * z[i]
    return u


def simex_deweather(
    df: pd.DataFrame,
    target: str = "value",
    *,
    covariates: Sequence[str],
    noise_sd: Mapping[str, float] | None = None,
    reanalysis_cols: Mapping[str, Sequence[str]] | None = None,
    noise_mode: str = "multiplicative",
    diurnal_night_multiplier: float = 1.0,
    night_hours: Sequence[int] = (22, 23, 0, 1, 2, 3, 4, 5),
    error_autocorr: float = 0.0,
    error_tau_hours: float | None = None,
    lambdas: Sequence[float] = (0.0, 0.5, 1.0, 1.5, 2.0),
    n_sim: int = 8,
    extrapolant: str = "quadratic",
    trend_estimator: str = "theil_sen",
    method: str = "world_model",
    backend: str = "lightgbm",
    model_config: dict[str, Any] | None = None,
    n_samples: int = 100,
    log_transform: bool = False,
    paired: bool | str = False,
    deweather_fn: Callable[..., pd.Series | pd.DataFrame] | None = None,
    derive_fn: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    seed: int = DEFAULT_SEED,
    n_cores: int | None = None,
) -> SimexResult:
    """Model-agnostic SIMEX EIV debiasing supporting multiplicative/additive and AR(1)/OU errors.

    Columns derived from a perturbed column must be perturbed with it, or the
    estimator reads the error-free copy and the correction vanishes. SIMEX rebuilds
    ``ventilation_coef``, ``mechanical_mixing_scale``, ``u_wind`` / ``v_wind``,
    ``stagnation_memory``, ``shear_stability_proxy`` and ``bulk_richardson`` from
    the inputs that reproduce their stored values, found among the usual names and
    the perturbed columns. A derived column the estimator reads that depends on a
    perturbed column but cannot be reproduced (built with other parameters or per
    site) raises ``ConfigError``. ``derive_fn`` takes over: it receives each
    perturbed table and returns it with the derived columns rebuilt, and it must
    return the original table unchanged when given it. Either way the perturbed
    table at zero noise equals the original, so SIMEX at vanishing noise returns
    the naive estimate. ``refreshed_columns`` lists what was rebuilt.
    """
    if noise_mode not in ("multiplicative", "additive"):
        raise ConfigError(
            f"`noise_mode` must be 'multiplicative' or 'additive', got {noise_mode!r}."
        )
    if extrapolant not in ("quadratic", "rational", "linear"):
        raise ConfigError(
            f"`extrapolant` must be 'quadratic', 'rational', or 'linear', got {extrapolant!r}."
        )
    if trend_estimator not in ("theil_sen", "ols"):
        raise ConfigError(
            f"`trend_estimator` must be 'theil_sen' or 'ols', got {trend_estimator!r}."
        )
    if method not in ("world_model", "standard", "dml"):
        raise ConfigError(f"`method` must be 'world_model', 'standard', or 'dml', got {method!r}.")
    if float(diurnal_night_multiplier) <= 0.0:
        raise ConfigError("`diurnal_night_multiplier` must be positive.")
    if not (0.0 <= float(error_autocorr) < 1.0):
        raise ConfigError(f"`error_autocorr` must lie in [0.0, 1.0), got {error_autocorr!r}.")
    if error_tau_hours is not None and float(error_tau_hours) <= 0.0:
        raise ConfigError(f"`error_tau_hours` must be positive, got {error_tau_hours!r}.")

    work = _ensure_dated_frame(df)
    if target not in work.columns:
        raise DataError(f"Target column {target!r} not found.")
    cov_list = list(dict.fromkeys(str(c) for c in covariates))
    if missing_cov := [c for c in cov_list if c not in work.columns and not _is_time_feature(c)]:
        raise DataError(f"Missing covariate columns: {missing_cov}.")

    resolved_sd: dict[str, float] = {}
    for k, v in (noise_sd or {}).items():
        if k not in work.columns:
            raise DataError(f"Noisy covariate {k!r} not found in DataFrame.")
        if float(v) < 0.0:
            raise ConfigError(f"`noise_sd[{k!r}]` must be non-negative, got {v!r}.")
        if float(v) > 0.0:
            resolved_sd[str(k)] = float(v)
    for var, rep_cols in (reanalysis_cols or {}).items():
        if var not in work.columns:
            raise DataError(f"Target noisy column {var!r} not found in DataFrame.")
        if (
            var not in resolved_sd
            and (est_sd := _estimate_ensemble_noise_sd(work, rep_cols, noise_mode=noise_mode)) > 0.0
        ):
            resolved_sd[str(var)] = est_sd
    if not resolved_sd:
        raise ConfigError(
            "Provide positive `noise_sd` or `reanalysis_cols` for at least one covariate."
        )

    lam_arr = np.array(sorted({float(x) for x in lambdas}), dtype=np.float64)
    if lam_arr.size < 3 or lam_arr[0] != 0.0 or np.any(lam_arr < 0.0):
        raise ConfigError(
            "`lambdas` must include 0.0 and at least two positive values (e.g. (0.0, 0.5, 1.0, 1.5, 2.0))."
        )
    n_pairs = max(1, (int(n_sim) + 1) // 2)
    n_sim_eff = 2 * n_pairs

    dates = pd.DatetimeIndex(work["date"], name="date")
    y_obs = pd.to_numeric(work[target], errors="coerce").to_numpy(dtype=np.float64)
    met_only = [c for c in cov_list if not _is_time_feature(c) and c in work.columns]
    X_met_obs = (
        work[met_only].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        if met_only
        else np.empty((len(work), 0))
    )
    ok_met = (
        np.all(np.isfinite(X_met_obs), axis=1) & np.isfinite(y_obs)
        if met_only
        else np.zeros(len(work), dtype=bool)
    )
    r2_obs = (
        _oof_linear_r2(X_met_obs[ok_met], y_obs[ok_met])
        if int(ok_met.sum()) >= 20
        else float("nan")
    )

    raw_mult = np.where(
        np.isin(dates.hour.to_numpy(), list({int(h) % 24 for h in night_hours})),
        float(diurnal_night_multiplier),
        1.0,
    )
    diurnal_scale = raw_mult / max(float(np.sqrt(np.mean(raw_mult * raw_mult))), 1e-12)

    user_cores: int | None = int(n_cores) if (n_cores is not None and int(n_cores) > 0) else None
    total_cores = user_cores if user_cores is not None else available_cores()
    total_replicates = int(n_sim_eff) * max(1, int(lam_arr.size - 1))

    deweather_accepts_cores = False
    if deweather_fn is not None:
        try:
            deweather_accepts_cores = "n_cores" in inspect.signature(deweather_fn).parameters
        except (TypeError, ValueError):
            deweather_accepts_cores = False

    # Parallelise independent SIMEX replicates across isolated worker processes (`joblib`/loky)
    # rather than threads: `flaml.tune` mutates module-global `_runner`/`_running_trial` state and
    # raises `StopIteration` if called concurrently across threads, and isolated processes avoid
    # CPython GIL and multi-thread `libomp` contention. Opaque `deweather_fn` callbacks that do not
    # accept `n_cores` stay serial so we neither oversubscribe cores nor break unpicklable closures.
    can_parallel_reps = deweather_fn is None or deweather_accepts_cores
    if can_parallel_reps and total_cores >= 4 and total_replicates >= 2:
        sim_workers = min(total_replicates, 4 if total_cores >= 8 else 2)
        inner_cores: int | None = max(1, total_cores // sim_workers)
    else:
        sim_workers = 1
        inner_cores = user_cores

    def _run_one(
        df_in: pd.DataFrame, rep_seed: int, rep_cores: int | None = inner_cores
    ) -> np.ndarray:
        if deweather_fn is not None:
            s = (
                deweather_fn(df_in, n_cores=rep_cores)
                if deweather_accepts_cores
                else deweather_fn(df_in)
            )
            if isinstance(s, pd.DataFrame):
                s = s["normalised" if "normalised" in s.columns else str(s.columns[0])]
            return pd.to_numeric(
                s.reindex(dates) if isinstance(s.index, pd.DatetimeIndex) else s, errors="coerce"
            ).to_numpy(dtype=np.float64)
        if method == "world_model":
            from ..world_model.latent_wm import WorldModelConfig, fit_world_model

            wm_kw = {"seed": int(rep_seed), "ar_persistence": False, **(model_config or {})}
            wm = fit_world_model(df_in, [target], met_only, config=WorldModelConfig(**wm_kw))
            return pd.to_numeric(
                wm.normalise(df_in, paired=bool(paired), method="auto")
                .to_normet_frame(target)
                .reindex(dates)["paired" if paired else "normalised"],
                errors="coerce",
            ).to_numpy(dtype=np.float64)
        if method == "dml":
            res = dml_normalise(
                df_in,
                target=target,
                covariates=cov_list,
                variables_resample=met_only,
                backend=backend,
                model_config=model_config,
                paired=paired if paired else False,
                n_samples=n_samples,
                log_transform=log_transform,
                method="auto",
                seed=rep_seed,
                n_cores=rep_cores,
                compute_oof_metrics=False,
            ).normalised.reindex(dates)
            return pd.to_numeric(
                res["paired" if (paired and "paired" in res.columns) else "normalised"],
                errors="coerce",
            ).to_numpy(dtype=np.float64)
        from ..model.train import build_model
        from ..utils.prepare import add_date_variables, process_date

        work_std = df_in.copy()
        if any(c not in work_std.columns for c in ("date_unix", "day_julian", "weekday", "hour")):
            work_std = add_date_variables(work_std)
        full_covs = list(
            dict.fromkeys(
                [c for c in ("date_unix", "day_julian", "weekday", "hour") if c in work_std.columns]
                + cov_list
            )
        )
        _, mod = build_model(
            work_std,
            target=target,
            backend=backend,
            covariates=full_covs,
            model_config=model_config,
            seed=rep_seed,
            n_cores=rep_cores,
            log_transform=log_transform,
        )
        proc = process_date(work_std)
        raw_y_std = pd.to_numeric(proc[target], errors="coerce")
        proc["value"] = np.log1p(np.maximum(raw_y_std, 0.0)) if log_transform else raw_y_std
        res = normalise(
            proc,
            model=mod,
            covariates=full_covs,
            variables_resample=met_only,
            n_samples=n_samples,
            log_transform=log_transform,
            paired=paired,
            method="auto",
            seed=rep_seed,
            n_cores=rep_cores,
        ).reindex(dates)
        return pd.to_numeric(
            res["paired" if (paired and "paired" in res.columns) else "normalised"], errors="coerce"
        ).to_numpy(dtype=np.float64)

    def _mrf_of(y_norm: np.ndarray) -> float:
        if (
            not np.isfinite(r2_obs)
            or r2_obs <= 1e-6
            or not met_only
            or int((ok_n := ok_met & np.isfinite(y_norm)).sum()) < 20
        ):
            return float("nan")
        r2_n = _oof_linear_r2(X_met_obs[ok_n], y_norm[ok_n])
        return float(1.0 - r2_n / r2_obs) if np.isfinite(r2_n) else float("nan")

    rng = np.random.default_rng(int(seed))
    noisy_vars = list(resolved_sd.keys())
    base_vals = {
        v: pd.to_numeric(work[v], errors="coerce").to_numpy(dtype=np.float64) for v in noisy_vars
    }
    dt_hours = pd.Series(dates).diff().dt.total_seconds().to_numpy(dtype=np.float64) / 3600.0
    use_ar1 = error_tau_hours is not None or float(error_autocorr) > 0.0

    refresh_warn: list[str] = []
    if derive_fn is not None:
        check = derive_fn(work.copy())
        if not isinstance(check, pd.DataFrame) or len(check) != len(work):
            raise ConfigError("`derive_fn` must return a DataFrame with the rows it was given.")
        check = check.reset_index(drop=True)
        changed = [
            str(c)
            for c in check.columns
            if c in work.columns
            and pd.api.types.is_numeric_dtype(work[c])
            and pd.api.types.is_numeric_dtype(check[c])
            and not _same_values(_num(check, c), _num(work, c))
        ]
        if changed:
            raise ConfigError(
                f"`derive_fn` changes {changed} on the unperturbed table, so SIMEX at zero noise "
                "would not return the naive estimate; it must rebuild them as they were built."
            )
        probe = work.copy()
        for nv in noisy_vars:
            probe[nv] = (
                np.maximum(base_vals[nv], 1e-6) * np.exp(0.1)
                if noise_mode == "multiplicative"
                else base_vals[nv] + max(float(resolved_sd[nv]), 0.1)
            )
        probed = derive_fn(probe)
        if not isinstance(probed, pd.DataFrame) or len(probed) != len(work):
            raise ConfigError("`derive_fn` must return a DataFrame with the rows it was given.")
        probed = probed.reset_index(drop=True)
        refreshed_cols = [
            str(c)
            for c in probed.columns
            if c in work.columns
            and c not in noisy_vars
            and pd.api.types.is_numeric_dtype(work[c])
            and pd.api.types.is_numeric_dtype(probed[c])
            and not _same_values(_num(probed, c), _num(work, c))
        ]
    else:
        relevant = None if deweather_fn is not None else [c for c in cov_list if c in work.columns]
        apply_refresh, refreshed_cols, refresh_warn = _plan_physics_refresh(
            work, noisy_vars, relevant
        )

    is_stochastic_est = deweather_fn is None and (
        method in ("standard", "dml")
        or (
            method == "world_model"
            and (
                str((model_config or {}).get("backend", "separable")) == "torch"
                or str((model_config or {}).get("met_head", "gam")) == "tree"
            )
        )
    )

    def _eval_rep(
        df_t: pd.DataFrame, r_seed: int, cap_blas: bool = False
    ) -> tuple[np.ndarray, float, float]:
        if cap_blas and inner_cores is not None:
            c_str = str(inner_cores)
            for ev in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            ):
                os.environ[ev] = c_str
        y_t = _run_one(df_t, r_seed, inner_cores)
        return (
            y_t,
            _trend_slope_per_year(pd.Series(y_t, index=dates), trend_estimator),
            _mrf_of(y_t),
        )

    def _dispatch_reps(
        tasks: list[tuple[pd.DataFrame, int]],
    ) -> list[tuple[np.ndarray, float, float]]:
        if sim_workers <= 1 or len(tasks) <= 1:
            return [_eval_rep(df_t, r_s, False) for df_t, r_s in tasks]
        from joblib import Parallel, delayed

        n_w = min(sim_workers, len(tasks))
        try:
            return list(
                Parallel(n_jobs=n_w, prefer="processes")(
                    delayed(_eval_rep)(df_t, r_s, True) for df_t, r_s in tasks
                )
            )
        except Exception as exc:
            # Fall back cleanly to serial execution ONLY if a custom `deweather_fn` closure cannot be pickled;
            # genuine estimator / data exceptions must always propagate.
            if deweather_fn is not None and "pickle" in f"{type(exc).__name__} {exc}".lower():
                return [_eval_rep(df_t, r_s, False) for df_t, r_s in tasks]
            raise

    mean_series_by_lam, curve_rows = [], []
    slopes_mean, slopes_se, mrf_mean = (
        np.empty(lam_arr.size),
        np.zeros(lam_arr.size),
        np.empty(lam_arr.size),
    )
    for idx_l, lam in enumerate(lam_arr):
        if lam == 0.0:
            if not is_stochastic_est:
                # Use `inner_cores` identically at lambda=0 and lambda>0 so thread-count-sensitive
                # histogram reductions / AutoML configs preserve the exact zero-noise SIMEX identity.
                y_base, s0, w0 = _eval_rep(work, int(seed), False)
                mean_series_by_lam.append(y_base)
                slopes_mean[idx_l], mrf_mean[idx_l] = s0, w0
                curve_rows.append(
                    {"lambda": 0.0, "n_sim": 1, "trend_per_year": s0, "trend_se": 0.0, "mrf": w0}
                )
            else:
                outs0 = _dispatch_reps([(work, int(seed) + r0_i) for r0_i in range(n_sim_eff)])
                rep_s0, rep_w0 = [], []
                acc_s0, acc_c0 = np.zeros(len(work)), np.zeros(len(work))
                for y_r0, sl0, mr0 in outs0:
                    fin_r0 = np.isfinite(y_r0)
                    acc_s0[fin_r0] += y_r0[fin_r0]
                    acc_c0[fin_r0] += 1.0
                    rep_s0.append(sl0)
                    rep_w0.append(mr0)
                y_base = np.where(acc_c0 > 0, acc_s0 / np.maximum(acc_c0, 1.0), np.nan)
                mean_series_by_lam.append(y_base)
                s0_arr = np.asarray(rep_s0, dtype=float)
                s0_fin = s0_arr[np.isfinite(s0_arr)]
                w0_fin = np.asarray(rep_w0, dtype=float)[np.isfinite(rep_w0)]
                s0 = float(np.mean(s0_fin)) if s0_fin.size else float("nan")
                se0 = (
                    float(np.std(s0_fin, ddof=1) / np.sqrt(s0_fin.size))
                    if s0_fin.size >= 2
                    else 0.0
                )
                w0 = float(np.mean(w0_fin)) if w0_fin.size else float("nan")
                slopes_mean[idx_l], slopes_se[idx_l], mrf_mean[idx_l] = s0, se0, w0
                curve_rows.append(
                    {
                        "lambda": 0.0,
                        "n_sim": int(n_sim_eff),
                        "trend_per_year": s0,
                        "trend_se": se0,
                        "mrf": w0,
                    }
                )
            continue
        sqrt_lam = float(np.sqrt(lam))
        rep_slopes, rep_mrfs = [], []
        acc_s, acc_c = np.zeros(len(work)), np.zeros(len(work))
        # Batch perturbed DataFrames in waves of at most `max(2, 2 * sim_workers)` so large `n_sim`
        # runs cap memory at O(sim_workers) instead of holding all `n_sim_eff` DataFrames in RAM.
        batch_cap = max(2, 2 * sim_workers)
        tasks_batch: list[tuple[pd.DataFrame, int]] = []
        for p_i in range(n_pairs):
            z_draws = {
                nv: (
                    _generate_unit_ar1_noise(
                        rng,
                        len(work),
                        dt_hours,
                        error_autocorr=float(error_autocorr),
                        error_tau_hours=error_tau_hours,
                    )
                    if use_ar1
                    else rng.standard_normal(len(work))
                )
                for nv in noisy_vars
            }
            for sign_i, sign in enumerate((1.0, -1.0)):
                df_pert = work.copy()
                for nv in noisy_vars:
                    step = sign * sqrt_lam * resolved_sd[nv] * diurnal_scale * z_draws[nv]
                    df_pert[nv] = (
                        np.maximum(base_vals[nv], 1e-6) * np.exp(np.clip(step, -4.0, 4.0))
                        if noise_mode == "multiplicative"
                        else base_vals[nv] + step
                    )
                if derive_fn is not None:
                    df_pert = derive_fn(df_pert).reset_index(drop=True)
                else:
                    apply_refresh(df_pert)
                tasks_batch.append((df_pert, int(seed) + 1000 * idx_l + 2 * p_i + sign_i + 1))
            if len(tasks_batch) >= batch_cap or p_i == n_pairs - 1:
                for y_rep, sl_r, mr_r in _dispatch_reps(tasks_batch):
                    fin_r = np.isfinite(y_rep)
                    acc_s[fin_r] += y_rep[fin_r]
                    acc_c[fin_r] += 1.0
                    rep_slopes.append(sl_r)
                    rep_mrfs.append(mr_r)
                tasks_batch.clear()
        mean_series_by_lam.append(np.where(acc_c > 0, acc_s / np.maximum(acc_c, 1.0), np.nan))
        pair_means = np.asarray(rep_slopes, dtype=float).reshape(-1, 2).mean(axis=1)
        sl_fin = pair_means[np.isfinite(pair_means)]
        mrf_fin = np.asarray(rep_mrfs, dtype=np.float64)[np.isfinite(rep_mrfs)]
        mu_s = float(np.mean(sl_fin)) if sl_fin.size else float("nan")
        se_s = (
            float(np.std(sl_fin, ddof=1) / np.sqrt(sl_fin.size))
            if sl_fin.size >= 2
            else float("nan")
        )
        mu_w = float(np.mean(mrf_fin)) if mrf_fin.size else float("nan")
        slopes_mean[idx_l], slopes_se[idx_l], mrf_mean[idx_l] = mu_s, se_s, mu_w
        curve_rows.append(
            {
                "lambda": float(lam),
                "n_sim": int(n_sim_eff),
                "trend_per_year": mu_s,
                "trend_se": se_s,
                "mrf": mu_w,
            }
        )

    linear_weights = _poly_extrapolate_weights(lam_arr, 1)
    trend_naive, trend_lin = float(slopes_mean[0]), float(linear_weights @ slopes_mean)
    if extrapolant == "rational":
        weights, trend_se, used_rat = _rational_extrapolate(lam_arr, slopes_mean, slopes_se)
        used_extrap = "rational" if used_rat else "quadratic"
    else:
        weights = (
            linear_weights if extrapolant == "linear" else _poly_extrapolate_weights(lam_arr, 2)
        )
        trend_se = float(np.sqrt(np.sum((weights * slopes_se) ** 2)))
        used_extrap = extrapolant
    trend_simex = float(weights @ slopes_mean)

    trend_corr = float(trend_simex - trend_naive)
    att_ratio = (
        float(trend_naive / trend_simex)
        if (np.isfinite(trend_simex) and abs(trend_simex) > 1e-12)
        else float("nan")
    )
    mrf_naive = float(mrf_mean[0])
    mrf_simex = (
        float(np.clip(float(weights @ mrf_mean), -1.0, 1.0))
        if np.all(np.isfinite(mrf_mean))
        else float("nan")
    )
    y_simex = weights @ np.vstack(mean_series_by_lam)
    if bool(np.all(y_obs[np.isfinite(y_obs)] >= 0.0)):
        y_simex = np.where(np.isfinite(y_simex), np.maximum(0.0, y_simex), np.nan)
    out_df = pd.DataFrame(
        {
            "observed": y_obs,
            "naive_normalised": mean_series_by_lam[0],
            "normalised": y_simex,
            "simex_correction": y_simex - mean_series_by_lam[0],
        },
        index=dates,
    )

    warn_list: list[str] = list(refresh_warn)
    if (
        np.isfinite(trend_corr)
        and np.isfinite(trend_naive)
        and abs(trend_corr) > 0.25 * max(abs(trend_naive), 1e-6)
    ):
        warn_list.append(
            f"Substantial EIV trend correction ({trend_corr:+.4g}/yr vs naive {trend_naive:+.4g}/yr): measurement error noticeably biases the naive trend."
        )
    if (
        used_extrap == "quadratic"
        and np.isfinite(trend_simex)
        and np.isfinite(trend_lin)
        and abs(trend_simex - trend_lin) > max(0.5 * abs(trend_corr), 2.0 * max(trend_se, 1e-6))
    ):
        warn_list.append(
            "Quadratic and linear SIMEX extrapolants diverge noticeably; verify `noise_sd` or increase `n_sim`."
        )

    return SimexResult(
        df=out_df,
        curve=pd.DataFrame(curve_rows),
        noisy_vars=noisy_vars,
        noise_sd=resolved_sd,
        noise_mode=noise_mode,
        extrapolant=used_extrap,
        trend_estimator=trend_estimator,
        trend_naive_per_year=trend_naive,
        trend_simex_per_year=trend_simex,
        trend_simex_linear_per_year=trend_lin,
        trend_simex_se_per_year=trend_se,
        trajectory_trend_per_year=_trend_slope_per_year(out_df["normalised"], trend_estimator),
        trend_correction_per_year=trend_corr,
        attenuation_ratio=att_ratio,
        mrf_naive=mrf_naive,
        mrf_simex=mrf_simex,
        warnings=warn_list,
        error_autocorr=float(error_autocorr),
        error_tau_hours=None if error_tau_hours is None else float(error_tau_hours),
        refreshed_columns=list(refreshed_cols),
    )


SimexResult.__module__ = "normet.analysis.eiv"
simex_deweather.__module__ = "normet.analysis.eiv"
