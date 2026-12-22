"""Synthetic ground-truth benchmarks (F1-F6) for meteorological normalisation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "SyntheticBenchmark",
    "make_synthetic_benchmark",
    "make_pr3_benchmark_suite",
    "benchmark_interaction_diagnostics",
    "evaluate_benchmark",
]

_VALID_FAMILIES = frozenset(
    {
        "F1_additive",
        "F2_multiplicative",
        "F3_titration",
        "F4_nonstationary",
        "F5_transport",
        "F6_interaction_dial",
    }
)
_MW_O3, _MW_NO2, _MW_NO = 48.0000, 46.0055, 30.0061


@dataclass
class SyntheticBenchmark:
    """Container for one synthetic ground-truth benchmark dataset."""

    family: str
    df: pd.DataFrame
    truth: pd.DataFrame
    covariates: list[str]
    met_covariates: list[str]
    target: str
    event_start: pd.Timestamp
    event_end: pd.Timestamp
    metadata: dict[str, Any] = field(default_factory=dict)


def _generate_synoptic_meteorology(
    dates: pd.DatetimeIndex, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Generate physically plausible hourly meteorology with diurnal, synoptic, and seasonal cycles."""
    n = len(dates)
    hr = dates.hour.to_numpy(dtype=np.float64)
    doy = dates.dayofyear.to_numpy(dtype=np.float64)
    dt_h = max(float((dates[1] - dates[0]).total_seconds() / 3600.0), 1.0) if n > 1 else 1.0
    phi_ar = float(np.exp(-dt_h / 72.0))

    def _ar1(scale: float) -> np.ndarray:
        x = np.empty(n, dtype=np.float64)
        cur = float(rng.normal(0.0, scale))
        inn_sd = scale * float(np.sqrt(max(1.0 - phi_ar**2, 1e-6)))
        for t in range(n):
            cur = phi_ar * cur + float(rng.normal(0.0, inn_sd))
            x[t] = cur
        return x

    syn_wind, syn_temp, syn_pres = _ar1(1.4), _ar1(3.2), _ar1(8.0)
    diurnal_s = np.sin(2.0 * np.pi * (hr - 9.0) / 24.0)
    ws = np.clip(4.2 + 1.1 * diurnal_s + syn_wind + rng.normal(0.0, 0.4, n), 0.4, 18.0)
    wd_raw = (210.0 + 45.0 * np.sin(2.0 * np.pi * doy / 365.25) + _ar1(45.0)) % 360.0
    t2m = 12.0 + 7.5 * np.sin(2.0 * np.pi * (doy - 105.0) / 365.25) + 4.0 * diurnal_s + syn_temp
    rh = np.clip(72.0 - 14.0 * diurnal_s - 0.8 * syn_temp + rng.normal(0.0, 4.0, n), 18.0, 98.0)
    blh = np.clip(
        450.0
        + 480.0 * np.maximum(0.0, np.sin(np.pi * np.clip((hr - 6.0) / 13.0, 0.0, 1.0)))
        + 90.0 * (ws - 4.2)
        + rng.normal(0.0, 45.0, n),
        80.0,
        2400.0,
    )
    ssrd = np.clip(
        650.0
        * np.maximum(0.0, np.sin(np.pi * np.clip((hr - 6.0) / 12.0, 0.0, 1.0))) ** 1.3
        * (0.7 + 0.3 * np.sin(2.0 * np.pi * (doy - 80.0) / 365.25))
        * np.clip(1.0 - 0.004 * np.maximum(rh - 55.0, 0.0), 0.25, 1.0),
        0.0,
        950.0,
    )
    sp = 1013.25 + syn_pres
    rain_latent = -1.2 + 0.025 * (rh - 70.0) - 0.05 * syn_pres + rng.normal(0.0, 0.6, n)
    tp = np.where(rain_latent > 0.0, 0.4 * rain_latent**2, 0.0)
    return {
        "ws": ws,
        "wd": wd_raw,
        "t2m": t2m,
        "rh": rh,
        "blh": blh,
        "ssrd": ssrd,
        "sp": sp,
        "tp": tp,
    }


def _compute_weather_channels(
    met: Mapping[str, np.ndarray] | pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute zero-mean additive weather anomaly and unit-mean dilution factor."""
    ws = np.asarray(met["ws"], dtype=np.float64)
    blh = np.asarray(met["blh"], dtype=np.float64)
    t2m = np.asarray(met["t2m"], dtype=np.float64)
    tp = np.asarray(met["tp"], dtype=np.float64)
    w_raw = (
        18.0 * np.exp(-ws / 3.2)
        + 12.0 * (350.0 / np.maximum(blh, 80.0))
        + 0.35 * (t2m - 12.0)
        - 4.5 * np.log1p(tp)
    )
    dil_raw = (
        (3.8 / np.maximum(ws, 0.6)) ** 0.45
        * (550.0 / np.maximum(blh, 80.0)) ** 0.35
        * np.exp(-0.08 * tp)
    )
    return w_raw - float(np.mean(w_raw)), dil_raw / float(np.mean(dil_raw))


def _f_no2(nox_v: np.ndarray, ssrd_v: np.ndarray, t_v: np.ndarray) -> np.ndarray:
    logit = -0.35 + 0.85 * np.log1p(nox_v / 15.0) - 0.0022 * ssrd_v - 0.025 * (t_v - 12.0)
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -10.0, 10.0)))


def _titration_species(
    ox_v: np.ndarray, nox_v: np.ndarray, phi_v: np.ndarray, ssrd_v: np.ndarray, t_v: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ox_g, nox_g = ox_v * (0.75 + 0.25 * phi_v), nox_v * phi_v
    no2_g = np.clip(_f_no2(nox_g, ssrd_v, t_v) * ox_g, 0.0, np.minimum(ox_g, nox_g))
    return np.maximum(0.0, ox_g - no2_g), no2_g, np.maximum(0.0, nox_g - no2_g)


def _apply_weather_memory(
    series: np.ndarray, *, dt_hours: float, memory_hours: float, mode: str
) -> np.ndarray:
    """Apply causal exponential atmospheric memory kernel with time constant ``memory_hours``."""
    tau = float(memory_hours)
    if tau <= 0.0 or len(series) == 0:
        return series
    alpha = float(np.exp(-float(dt_hours) / tau))
    one_minus = 1.0 - alpha
    out = np.empty(len(series), dtype=np.float64)
    cur = float(series[0])
    out[0] = cur
    for t in range(1, len(series)):
        cur = alpha * cur + one_minus * float(series[t])
        out[t] = cur
    if mode == "additive":
        return out - float(np.mean(out))
    # multiplicative: preserve strictly positive unit-mean dilution factor
    pos = np.maximum(out, 1e-3)
    return pos / float(np.mean(pos))


def _inject_station_missingness(
    arr: np.ndarray,
    *,
    missing_frac: float,
    block_hours: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject realistic contiguous station outages without disturbing the primary RNG stream."""
    out = arr.astype(np.float64, copy=True)
    n = len(out)
    mask = np.zeros(n, dtype=bool)
    frac = float(missing_frac)
    if frac <= 0.0 or n == 0:
        return out, mask
    rng = np.random.default_rng(int(seed) + 10_000_003)
    blk = max(1, int(block_hours))
    # Guard first 24 hours so initial history is not completely blanked
    start_lo = min(24, max(0, n - blk))
    max_maskable = max(1, n - start_lo)
    target_n = min(max(1, int(round(n * frac))), max_maskable)
    attempts = 0
    while int(mask.sum()) < target_n and attempts < n * 4:
        attempts += 1
        rem = target_n - int(mask.sum())
        length = min(blk, rem) if rem < blk else int(rng.integers(max(1, blk // 2), blk + 1))
        hi = max(start_lo + 1, n - length + 1)
        pos = int(rng.integers(start_lo, hi))
        mask[pos : pos + length] = True
    out[mask] = np.nan
    return out, mask


def make_synthetic_benchmark(
    family: str = "F1_additive",
    *,
    n_days: int = 180,
    freq: str = "h",
    start_date: str = "2023-01-01",
    event_start_day: int | None = None,
    event_duration_days: int | None = None,
    event_duration_hours: int | None = None,
    event_reduction_pct: float = -30.0,
    null_control: bool = False,
    trend_pct_per_year: float = -5.0,
    noise_sd: float = 1.5,
    interaction_lambda: float = 0.5,
    floor_clip_quantile: float = 0.0,
    met_memory_hours: float = 0.0,
    missing_frac: float = 0.0,
    missing_block_hours: int = 12,
    nonstationary_weather_drift: float = 0.0,
    seed: int = 42,
) -> SyntheticBenchmark:
    """Create a synthetic air-quality benchmark with exact ground-truth components."""
    if family not in _VALID_FAMILIES:
        raise ValueError(f"Unknown family {family!r}; expected one of {sorted(_VALID_FAMILIES)}")
    if n_days < 7:
        raise ValueError(f"`n_days` must be >= 7, got {n_days}")
    if not (0.0 <= float(interaction_lambda) <= 1.0):
        raise ValueError(f"`interaction_lambda` must lie in [0, 1], got {interaction_lambda!r}")
    if not (0.0 <= float(floor_clip_quantile) < 1.0):
        raise ValueError(f"`floor_clip_quantile` must lie in [0, 1), got {floor_clip_quantile!r}")
    if not np.isfinite(float(met_memory_hours)) or float(met_memory_hours) < 0.0:
        raise ValueError(f"`met_memory_hours` must be finite and >= 0, got {met_memory_hours!r}")
    if not np.isfinite(float(missing_frac)) or not (0.0 <= float(missing_frac) < 0.9):
        raise ValueError(f"`missing_frac` must be finite and in [0, 0.9), got {missing_frac!r}")
    if int(missing_block_hours) < 1:
        raise ValueError(f"`missing_block_hours` must be >= 1, got {missing_block_hours!r}")
    if not np.isfinite(float(nonstationary_weather_drift)):
        raise ValueError(
            f"`nonstationary_weather_drift` must be finite, got {nonstationary_weather_drift!r}"
        )
    if event_start_day is not None and not (0 <= int(event_start_day) < int(n_days)):
        raise ValueError(
            f"`event_start_day` must lie in [0, n_days={n_days}), got {event_start_day!r}"
        )
    if event_duration_days is not None and event_duration_hours is not None:
        raise ValueError("Pass either `event_duration_days` or `event_duration_hours`, not both.")
    if event_duration_hours is not None and int(event_duration_hours) < 1:
        raise ValueError(f"`event_duration_hours` must be >= 1, got {event_duration_hours!r}")

    rng = np.random.default_rng(int(seed))
    t0 = pd.Timestamp(start_date)
    try:
        step = pd.tseries.frequencies.to_offset(freq)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid `freq` {freq!r}: {exc}") from exc
    dates = pd.date_range(t0, t0 + pd.Timedelta(days=int(n_days)) - step, freq=freq)
    n = len(dates)
    dt_h = max(float((dates[1] - dates[0]).total_seconds() / 3600.0), 1e-6) if n > 1 else 1.0

    met = _generate_synoptic_meteorology(dates, rng)
    t_yr = (dates - t0).total_seconds().to_numpy(dtype=np.float64) / (365.25 * 86400.0)
    if float(nonstationary_weather_drift) != 0.0:
        # Smooth non-stationary regime shift over the record (stagnation + warming trend)
        prog = np.linspace(0.0, 1.0, n, dtype=np.float64)
        drift = float(nonstationary_weather_drift)
        met = dict(met)
        met["ws"] = np.clip(met["ws"] - 1.6 * drift * prog, 0.3, 18.0)
        met["blh"] = np.clip(met["blh"] - 220.0 * drift * prog, 80.0, 2400.0)
        met["t2m"] = met["t2m"] + 3.5 * drift * prog
    hr = dates.hour.to_numpy(dtype=np.float64)
    dw = dates.dayofweek.to_numpy(dtype=np.float64)
    doy = dates.dayofyear.to_numpy(dtype=np.float64)

    ev_start_d = int(event_start_day) if event_start_day is not None else max(1, int(n_days) // 2)
    ev_start = t0 + pd.Timedelta(days=ev_start_d)
    if event_duration_hours is not None:
        ev_end = ev_start + pd.Timedelta(hours=int(event_duration_hours))
    else:
        ev_dur_d = (
            int(event_duration_days)
            if event_duration_days is not None
            else min(14, max(2, int(n_days) // 6))
        )
        ev_end = ev_start + pd.Timedelta(days=ev_dur_d)
    ev_mask = (dates >= ev_start) & (dates < ev_end)
    eff_reduction_pct = 0.0 if null_control else float(event_reduction_pct)
    ev_mult = np.where(ev_mask, 1.0 + eff_reduction_pct / 100.0, 1.0)

    diurnal = 5.0 * np.sin(2.0 * np.pi * (hr - 6.0) / 24.0) - 3.0 * np.cos(4.0 * np.pi * hr / 24.0)
    weekly = np.where(dw < 5, 2.5, -4.5)
    seasonal = 4.0 * np.cos(2.0 * np.pi * (doy - 15.0) / 365.25)

    slope_1 = float(trend_pct_per_year) / 100.0
    if family == "F4_nonstationary":
        mid_yr = 0.5 * float(n_days) / 365.25
        trend_factor = np.where(
            t_yr <= mid_yr,
            1.0 + slope_1 * t_yr,
            1.0 + slope_1 * mid_yr - 2.0 * slope_1 * (t_yr - mid_yr),
        )
        seas_amp = (1.0 + 0.35 * t_yr) * seasonal
    else:
        trend_factor, seas_amp = 1.0 + slope_1 * t_yr, seasonal

    baseline_true = np.maximum(5.0, (42.0 + seas_amp + diurnal + weekly) * trend_factor)
    emission_true = baseline_true * ev_mult
    weather_add, phi_dil = _compute_weather_channels(met)
    if float(met_memory_hours) > 0.0:
        weather_add = _apply_weather_memory(
            weather_add, dt_hours=dt_h, memory_hours=float(met_memory_hours), mode="additive"
        )
        phi_dil = _apply_weather_memory(
            phi_dil, dt_hours=dt_h, memory_hours=float(met_memory_hours), mode="multiplicative"
        )

    df_out = pd.DataFrame(
        {
            "date": dates,
            **met,
            "date_unix": dates.astype("int64") // 10**9,
            "day_julian": dates.dayofyear,
            "weekday": dates.dayofweek + 1,
            "hour": dates.hour,
        }
    )
    met_covs = ["ws", "wd", "t2m", "rh", "blh", "ssrd", "sp", "tp"]
    eps = rng.normal(0.0, float(noise_sd), n)
    floor_value, target_col = 0.5, "value"
    extra_truth: dict[str, Any] = {}

    if family == "F3_titration":
        ox_emi_mol = np.maximum(
            18.0,
            (46.0 + 10.0 * np.sin(2.0 * np.pi * (doy - 100.0) / 365.25) + 0.4 * diurnal)
            * (1.0 + 0.25 * slope_1 * t_yr),
        )
        nox_emi_mol = np.maximum(4.0, (38.0 + 0.6 * diurnal + weekly) * trend_factor * ev_mult)
        noise_nox_mol = rng.normal(0.0, float(noise_sd) / _MW_NO2, n)
        ox_mol_obs = np.maximum(2.0, ox_emi_mol * (0.75 + 0.25 * phi_dil) + eps / _MW_O3)
        nox_mol_obs = np.maximum(1.0, nox_emi_mol * phi_dil + noise_nox_mol)
        no2_mol_obs = np.clip(
            _f_no2(nox_mol_obs, met["ssrd"], met["t2m"]) * ox_mol_obs,
            0.0,
            np.minimum(ox_mol_obs, nox_mol_obs),
        )
        o3_mol_obs, no_mol_obs = (
            np.maximum(0.0, ox_mol_obs - no2_mol_obs),
            np.maximum(0.0, nox_mol_obs - no2_mol_obs),
        )

        o3_mol_clean, _, _ = _titration_species(
            ox_emi_mol, nox_emi_mol, phi_dil, met["ssrd"], met["t2m"]
        )
        pool_pos = (
            np.arange(n, dtype=np.int64)
            if n <= 4096
            else np.linspace(0, n - 1, 4096, dtype=np.int64)
        )
        o3_t, no2_t, no_t = _titration_species(
            ox_emi_mol[:, None],
            nox_emi_mol[:, None],
            phi_dil[None, pool_pos],
            met["ssrd"][None, pool_pos],
            met["t2m"][None, pool_pos],
        )
        o3_mol_true, no2_mol_true, no_mol_true = (
            o3_t.mean(axis=1),
            no2_t.mean(axis=1),
            no_t.mean(axis=1),
        )
        df_out["O3"] = o3_mol_obs * _MW_O3
        df_out["NO2"] = no2_mol_obs * _MW_NO2
        df_out["NO"] = no_mol_obs * _MW_NO
        df_out["Ox"] = ox_mol_obs * _MW_O3
        df_out["NOx"] = nox_mol_obs * _MW_NO2
        df_out["value"] = df_out["O3"]
        target_col = "O3"
        truth = pd.DataFrame(
            {
                "observed": df_out["O3"].to_numpy(dtype=float),
                "emission_true": o3_mol_true * _MW_O3,
                "O3_true_deweathered": o3_mol_true * _MW_O3,
                "NO2_true_deweathered": no2_mol_true * _MW_NO2,
                "NO_true_deweathered": no_mol_true * _MW_NO,
                "Ox_true_deweathered": ox_emi_mol * _MW_O3,
                "NOx_true_deweathered": nox_emi_mol * _MW_NO2,
                "weather_true": (o3_mol_clean - o3_mol_true) * _MW_O3,
                "event_mask": ev_mask,
            },
            index=dates,
        )
    else:
        if family in ("F1_additive", "F4_nonstationary"):
            weather_true = weather_add
            obs = np.maximum(0.5, emission_true + weather_true + eps)
        elif family == "F2_multiplicative":
            weather_true = emission_true * (phi_dil - 1.0)
            obs = np.maximum(0.5, emission_true * phi_dil + eps)
        elif family == "F5_transport":
            upwind_gate = np.maximum(0.0, np.cos(np.deg2rad(met["wd"] - 240.0))) ** 2
            fp_upwind = np.clip(upwind_gate * (0.4 + 0.6 * rng.exponential(0.5, n)), 0.0, 2.5)
            df_out["traj_footprint_upwind"] = fp_upwind
            met_covs.append("traj_footprint_upwind")
            transport_contrib = 14.0 * (fp_upwind - float(np.mean(fp_upwind)))
            weather_true = weather_add + transport_contrib
            obs = np.maximum(0.5, emission_true + weather_true + eps)
            extra_truth["transport_true"] = transport_contrib
        else:  # F6_interaction_dial
            lam = float(interaction_lambda)
            y_unclipped = (
                (1.0 - lam) * (emission_true + weather_add) + lam * (emission_true * phi_dil) + eps
            )
            floor_value = (
                max(0.5, float(np.quantile(y_unclipped, float(floor_clip_quantile))))
                if float(floor_clip_quantile) > 0.0
                else 0.5
            )
            obs = np.maximum(floor_value, y_unclipped)
            weather_true = (1.0 - lam) * weather_add + lam * emission_true * (phi_dil - 1.0)
        df_out["value"] = obs
        truth = pd.DataFrame(
            {
                "observed": obs,
                "emission_true": emission_true,
                "baseline_true": baseline_true,
                "weather_true": weather_true,
                **extra_truth,
                "event_mask": ev_mask,
            },
            index=dates,
        )

    missing_mask = np.zeros(n, dtype=bool)
    if float(missing_frac) > 0.0:
        obs_complete = df_out[target_col].to_numpy(dtype=float).copy()
        obs_with_gaps, missing_mask = _inject_station_missingness(
            obs_complete,
            missing_frac=float(missing_frac),
            block_hours=int(missing_block_hours),
            seed=int(seed),
        )
        df_out[target_col] = obs_with_gaps
        if target_col != "value" and "value" in df_out.columns:
            df_out["value"] = obs_with_gaps
        truth["observed_complete"] = obs_complete
        truth["observed"] = obs_with_gaps
        truth["missing_mask"] = missing_mask

    meta: dict[str, Any] = {
        "n_days": n_days,
        "freq": freq,
        "event_reduction_pct": eff_reduction_pct,
        "null_control": bool(null_control),
        "event_duration_hours": int(round((ev_end - ev_start).total_seconds() / 3600.0)),
        "trend_pct_per_year": trend_pct_per_year,
        "met_memory_hours": float(met_memory_hours),
        "missing_frac": float(missing_frac),
        "missing_realized_frac": float(np.mean(missing_mask)),
        "missing_block_hours": int(missing_block_hours),
        "nonstationary_weather_drift": float(nonstationary_weather_drift),
        "seed": seed,
    }
    if family == "F6_interaction_dial":
        meta.update(
            {
                "interaction_lambda": float(interaction_lambda),
                "floor_clip_quantile": float(floor_clip_quantile),
                "floor_value": float(floor_value),
            }
        )
    return SyntheticBenchmark(
        family=family,
        df=df_out,
        truth=truth,
        covariates=[*met_covs, "date_unix", "day_julian", "weekday", "hour"],
        met_covariates=met_covs,
        target=target_col,
        event_start=ev_start,
        event_end=ev_end,
        metadata=meta,
    )


def make_pr3_benchmark_suite(
    *,
    n_days: int = 35,
    seed: int = 42,
    event_start_day: int | None = None,
    event_reduction_pct: float = -30.0,
) -> dict[str, SyntheticBenchmark]:
    """Generate the canonical PR 3 synthetic research stress suite.

    Covers:
    * Atmospheric memory horizons: ``6h``, ``24h``, ``72h`` (``memory_6h``, ``memory_24h``, ``memory_72h``)
    * Emission pulse durations from hours to weeks: ``pulse_6h``, ``pulse_24h``, ``pulse_72h``, ``pulse_336h``
    * Matched zero-intervention control: ``null_control`` (same weather & noise as ``pulse_72h``)
    * Station missingness stress case: ``station_missing_20pct``
    * Non-stationary weather regime shift: ``nonstationary_weather``
    """
    ev_day = int(event_start_day) if event_start_day is not None else max(10, int(n_days) // 2)
    pulse_long_days = max(int(n_days), ev_day + 16)
    return {
        "memory_6h": make_synthetic_benchmark(
            "F1_additive",
            n_days=n_days,
            event_start_day=ev_day,
            event_duration_hours=72,
            event_reduction_pct=event_reduction_pct,
            met_memory_hours=6.0,
            seed=seed,
        ),
        "memory_24h": make_synthetic_benchmark(
            "F1_additive",
            n_days=n_days,
            event_start_day=ev_day,
            event_duration_hours=72,
            event_reduction_pct=event_reduction_pct,
            met_memory_hours=24.0,
            seed=seed,
        ),
        "memory_72h": make_synthetic_benchmark(
            "F1_additive",
            n_days=n_days,
            event_start_day=ev_day,
            event_duration_hours=72,
            event_reduction_pct=event_reduction_pct,
            met_memory_hours=72.0,
            seed=seed,
        ),
        "pulse_6h": make_synthetic_benchmark(
            "F2_multiplicative",
            n_days=n_days,
            event_start_day=ev_day,
            event_duration_hours=6,
            event_reduction_pct=event_reduction_pct,
            seed=seed + 1,
        ),
        "pulse_24h": make_synthetic_benchmark(
            "F2_multiplicative",
            n_days=n_days,
            event_start_day=ev_day,
            event_duration_hours=24,
            event_reduction_pct=event_reduction_pct,
            seed=seed + 1,
        ),
        "pulse_72h": make_synthetic_benchmark(
            "F2_multiplicative",
            n_days=n_days,
            event_start_day=ev_day,
            event_duration_hours=72,
            event_reduction_pct=event_reduction_pct,
            seed=seed + 1,
        ),
        "pulse_336h": make_synthetic_benchmark(
            "F2_multiplicative",
            n_days=pulse_long_days,
            event_start_day=ev_day,
            event_duration_hours=336,
            event_reduction_pct=event_reduction_pct,
            seed=seed + 1,
        ),
        "null_control": make_synthetic_benchmark(
            "F2_multiplicative",
            n_days=n_days,
            event_start_day=ev_day,
            event_duration_hours=72,
            null_control=True,
            seed=seed + 1,
        ),
        "station_missing_20pct": make_synthetic_benchmark(
            "F1_additive",
            n_days=n_days,
            event_start_day=ev_day,
            event_duration_hours=72,
            event_reduction_pct=event_reduction_pct,
            missing_frac=0.20,
            missing_block_hours=12,
            seed=seed + 2,
        ),
        "nonstationary_weather": make_synthetic_benchmark(
            "F4_nonstationary",
            n_days=n_days,
            event_start_day=ev_day,
            event_duration_hours=72,
            event_reduction_pct=event_reduction_pct,
            met_memory_hours=24.0,
            nonstationary_weather_drift=1.0,
            seed=seed + 3,
        ),
    }


def _linear_r2(X: np.ndarray, y: np.ndarray) -> float:
    if len(y) < 5 or X.shape[1] == 0:
        return 0.0
    sd = np.where(X.std(axis=0) > 1e-12, X.std(axis=0), 1.0)
    Z = np.column_stack([np.ones(len(X)), (X - X.mean(axis=0)) / sd])
    reg = np.eye(Z.shape[1]) * 1e-4
    reg[0, 0] = 0.0
    pred = Z @ np.linalg.solve(Z.T @ Z + reg, Z.T @ y)
    sst = float(np.sum((y - np.mean(y)) ** 2))
    return 0.0 if sst <= 1e-12 else float(max(0.0, 1.0 - float(np.sum((y - pred) ** 2)) / sst))


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if int(m.sum()) < 2:
        return float("nan")
    yt, yp = y_true[m], y_pred[m]
    var_t = float(np.var(yt))
    return float("nan") if var_t <= 1e-12 else float(1.0 - float(np.mean((yt - yp) ** 2)) / var_t)


def _anova_interaction_ratio(Z: np.ndarray) -> float:
    col_mean = Z.mean(axis=0, keepdims=True)
    denom = float(np.mean((Z - col_mean) ** 2))
    if denom <= 1e-12:
        return 0.0
    inter = Z - Z.mean(axis=1, keepdims=True) - col_mean + float(Z.mean())
    return float(np.clip(np.mean(inter**2) / denom, 0.0, 1.0))


def benchmark_interaction_diagnostics(
    benchmark: SyntheticBenchmark, *, n_draws: int = 256, seed: int = 0
) -> dict[str, Any]:
    """Compute exact simulator-level separability and interaction diagnostics."""
    df, truth, fam = benchmark.df, benchmark.truth, benchmark.family
    n = len(df)
    if n < 5:
        raise ValueError("Need at least 5 timestamps for benchmark_interaction_diagnostics.")

    weather_add, phi_dil = _compute_weather_channels(df)
    pool_idx = np.random.default_rng(int(seed)).integers(0, n, size=max(16, int(n_draws)))
    obs = pd.to_numeric(truth["observed"], errors="coerce").to_numpy(dtype=float)
    emi = pd.to_numeric(truth["emission_true"], errors="coerce").to_numpy(dtype=float)

    if fam == "F3_titration":
        ox_emi = (
            pd.to_numeric(truth["Ox_true_deweathered"], errors="coerce").to_numpy(dtype=float)
            / _MW_O3
        )
        nox_emi = (
            pd.to_numeric(truth["NOx_true_deweathered"], errors="coerce").to_numpy(dtype=float)
            / _MW_NO2
        )
        ev_mult = np.where(
            truth["event_mask"].to_numpy(dtype=bool),
            1.0 + float(benchmark.metadata.get("event_reduction_pct", -30.0)) / 100.0,
            1.0,
        )
        nox_base = np.where(np.abs(ev_mult) > 1e-6, nox_emi / ev_mult, nox_emi)
        ssrd_a, t2m_a = df["ssrd"].to_numpy(dtype=float), df["t2m"].to_numpy(dtype=float)
        Z = (
            _titration_species(
                ox_emi[:, None],
                nox_emi[:, None],
                phi_dil[None, pool_idx],
                ssrd_a[None, pool_idx],
                t2m_a[None, pool_idx],
            )[0]
            * _MW_O3
        )
        mu_base_draws = (
            _titration_species(
                ox_emi[:, None],
                nox_base[:, None],
                phi_dil[None, pool_idx],
                ssrd_a[None, pool_idx],
                t2m_a[None, pool_idx],
            )[0]
            * _MW_O3
        )
        mu_base_fact = _titration_species(ox_emi, nox_base, phi_dil, ssrd_a, t2m_a)[0] * _MW_O3
    elif fam in _VALID_FAMILIES:
        base = pd.to_numeric(truth["baseline_true"], errors="coerce").to_numpy(dtype=float)
        if fam in ("F1_additive", "F4_nonstationary", "F5_transport"):
            w_eff = weather_add + (
                pd.to_numeric(truth["transport_true"], errors="coerce").to_numpy(dtype=float)
                if fam == "F5_transport"
                else 0.0
            )
            Z = np.maximum(0.5, emi[:, None] + w_eff[None, pool_idx])
            mu_base_draws = np.maximum(0.5, base[:, None] + w_eff[None, pool_idx])
            mu_base_fact = np.maximum(0.5, base + w_eff)
        elif fam == "F2_multiplicative":
            Z = np.maximum(0.5, emi[:, None] * phi_dil[None, pool_idx])
            mu_base_draws = np.maximum(0.5, base[:, None] * phi_dil[None, pool_idx])
            mu_base_fact = np.maximum(0.5, base * phi_dil)
        else:  # F6_interaction_dial
            lam = float(benchmark.metadata.get("interaction_lambda", 0.5))
            fv = float(benchmark.metadata.get("floor_value", 0.5))
            Z = np.maximum(
                fv,
                (1.0 - lam) * (emi[:, None] + weather_add[None, pool_idx])
                + lam * (emi[:, None] * phi_dil[None, pool_idx]),
            )
            mu_base_draws = np.maximum(
                fv,
                (1.0 - lam) * (base[:, None] + weather_add[None, pool_idx])
                + lam * (base[:, None] * phi_dil[None, pool_idx]),
            )
            mu_base_fact = np.maximum(
                fv, (1.0 - lam) * (base + weather_add) + lam * (base * phi_dil)
            )
    else:
        raise ValueError(f"Unsupported benchmark family: {fam!r}")

    mu_base_cf = mu_base_draws.mean(axis=1)
    z_cf = np.log1p(np.maximum(mu_base_cf, 0.0))
    z_obs = np.log1p(np.maximum(obs, 0.0))
    z_fact = np.log1p(np.maximum(mu_base_fact, 0.0))

    lo, hi = float(np.nanmin(obs)), float(np.nanmax(obs))
    med_abs = float(np.median(np.abs(obs)))
    tol_zero = max(1e-6, 0.01 * med_abs) if med_abs > 1e-6 else 1e-6
    floor_rate = float(np.mean(obs <= tol_zero))
    if floor_rate == 0.0 and hi - lo > 1e-12:
        n_lo = int(np.sum(obs <= lo + max(1e-7, 1e-5 * (hi - lo))))
        if n_lo >= max(3, int(0.02 * n)):
            floor_rate = float(n_lo / n)

    return {
        "family": fam,
        "rho_raw": float(_anova_interaction_ratio(Z)),
        "rho_log": float(_anova_interaction_ratio(np.log1p(np.maximum(Z, 0.0)))),
        "oracle_no_outcome_r2": float(_r2_score(emi, mu_base_cf)),
        "factual_copy_r2": float(_r2_score(emi, obs)),
        "ideal_residual_r2_raw": float(_r2_score(emi, mu_base_cf + (obs - mu_base_fact))),
        "ideal_residual_r2_log": float(
            _r2_score(emi, np.maximum(np.expm1(z_cf + (z_obs - z_fact)), 0.0))
        ),
        "floor_saturation_rate": float(floor_rate),
    }


def evaluate_benchmark(
    benchmark: SyntheticBenchmark,
    result: pd.DataFrame,
    *,
    col: str = "normalised",
    target_truth_col: str = "emission_true",
    shuffle_control: bool = False,
    seed: int = 0,
) -> dict[str, float]:
    """Score a normalised series against known synthetic benchmark ground truth."""
    if col not in result.columns:
        raise KeyError(f"Column {col!r} not found in `result`.")
    if target_truth_col not in benchmark.truth.columns:
        raise KeyError(f"Column {target_truth_col!r} not found in `benchmark.truth`.")

    res_s = pd.to_numeric(result[col], errors="coerce")
    if not isinstance(res_s.index, pd.DatetimeIndex):
        if "date" not in result.columns:
            raise ValueError("`result` must have a DatetimeIndex or 'date' column.")
        res_s = pd.Series(res_s.to_numpy(dtype=float), index=pd.to_datetime(result["date"]))

    common = benchmark.truth.index.intersection(res_s.index)
    if common.empty:
        raise ValueError("`result` and `benchmark.truth` share no overlapping timestamps.")

    est = res_s.reindex(common).to_numpy(dtype=float)
    truth = pd.to_numeric(benchmark.truth.loc[common, target_truth_col], errors="coerce").to_numpy(
        dtype=float
    )
    obs = pd.to_numeric(benchmark.truth.loc[common, "observed"], errors="coerce").to_numpy(
        dtype=float
    )
    ev_m = benchmark.truth.loc[common, "event_mask"].to_numpy(dtype=bool)

    fin = np.isfinite(est) & np.isfinite(truth) & np.isfinite(obs)
    if int(fin.sum()) < 5:
        raise ValueError("Fewer than 5 overlapping finite points to evaluate benchmark.")

    est_f, truth_f, obs_f, ev_f = est[fin], truth[fin], obs[fin], ev_m[fin]
    mean_truth = max(float(np.mean(truth_f)), 1e-12)
    nrmse_pct = 100.0 * float(np.sqrt(np.mean((est_f - truth_f) ** 2))) / mean_truth
    bias_pct = 100.0 * float(np.mean(est_f - truth_f)) / mean_truth
    pearson_r = (
        float(np.corrcoef(est_f, truth_f)[0, 1])
        if float(np.std(est_f)) > 1e-12 and float(np.std(truth_f)) > 1e-12
        else float("nan")
    )

    event_recovery_pct = absorption_pct = float("nan")
    if np.any(ev_f) and np.any(~ev_f):
        true_jump = float(np.mean(truth_f[ev_f]) - np.mean(truth_f[~ev_f]))
        if abs(true_jump) > 1e-6:
            event_recovery_pct = 100.0 * (
                float(np.mean(est_f[ev_f]) - np.mean(est_f[~ev_f])) / true_jump
            )
            absorption_pct = 100.0 - event_recovery_pct

    met_df = benchmark.df.set_index("date").reindex(common).iloc[fin][benchmark.met_covariates]
    X_w = met_df.apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if "weather_true" in benchmark.truth.columns:
        w_true = pd.to_numeric(
            benchmark.truth.loc[common, "weather_true"], errors="coerce"
        ).to_numpy(dtype=float)[fin]
        X_w = np.column_stack([X_w, np.nan_to_num(w_true, nan=0.0)])
    err_obs, err_est = obs_f - truth_f, est_f - truth_f
    v_obs = _linear_r2(X_w, err_obs) * float(np.var(err_obs))
    v_est = _linear_r2(X_w, err_est) * float(np.var(err_est))
    mrf_linear = float(max(0.0, 1.0 - v_est / v_obs)) if v_obs > 1e-9 else float("nan")

    out: dict[str, float] = {
        "nrmse_pct": float(nrmse_pct),
        "bias_pct": float(bias_pct),
        "event_recovery_pct": float(event_recovery_pct),
        "absorption_pct": float(absorption_pct),
        "mrf_linear": float(mrf_linear),
        "pearson_r": float(pearson_r),
        "cf_r2": float(_r2_score(truth_f, est_f)),
        "factual_copy_r2": float(_r2_score(truth_f, obs_f)),
    }
    if shuffle_control:
        perm = np.random.default_rng(int(seed)).permutation(len(est_f))
        out["shuffle_control_r2"] = float(_r2_score(truth_f, est_f[perm]))
    return out
