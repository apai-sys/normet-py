"""Plain-text analytical readings for normet tables, models, and results (:mod:`normet.agent`)."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..utils.columns import is_met, is_pollutant

TIME_FEATURES = ("date_unix", "day_julian", "weekday", "hour")
_STATS = ("n", "R2", "r", "RMSE", "MB", "NMB", "FAC2", "COE", "IOA")
_MET_PHYSICS_FEATURES = (
    "u_wind",
    "v_wind",
    "ventilation_coef",
    "vpd",
    "dewpoint_depression",
    "rh_derived",
    "stagnation_memory",
    "photochemical_dose",
    "wet_scavenging_memory",
)


def num(x: Any, digits: int = 4) -> str:
    """A number as text: *digits* significant figures for floats, exact ints, ``—`` for missing."""
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(v):
        return "—"
    if v == 0:
        return "0"
    av = abs(v)
    if av >= 10 ** (digits + 2) or av < 10 ** -(digits - 1):
        return f"{v:.{digits - 1}e}"
    if av >= 10**digits:
        exp = int(math.floor(math.log10(av)))
        return f"{round(v, digits - 1 - exp):.0f}"
    return f"{v:.{digits}g}"


def table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """Rows as an aligned plain-text table."""
    cells = [[str(h) for h in header]] + [
        [c if isinstance(c, str) else num(c) for c in r] for r in rows
    ]
    widths = [max(len(r[i]) for r in cells) for i in range(len(header))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in cells]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def role(column: str) -> str:
    return "pollutant" if is_pollutant(column) else ("met" if is_met(column) else "other")


def _dates(df: pd.DataFrame) -> pd.Series | None:
    if "date" in df.columns:
        return pd.to_datetime(df["date"], errors="coerce")
    return pd.Series(df.index, index=df.index) if isinstance(df.index, pd.DatetimeIndex) else None


def _date_indexed(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.index, pd.DatetimeIndex) and "date" in df.columns:
        return df.set_index(pd.to_datetime(df["date"])).drop(columns="date")
    return df.copy()


def _step(dates: pd.Series) -> pd.Timedelta | None:
    stamps = dates.dropna().drop_duplicates().sort_values().to_numpy()
    if len(stamps) < 2:
        return None
    return pd.Timedelta(int(np.median(np.diff(stamps).astype("timedelta64[ns]").astype("int64"))))


def human_step(step: pd.Timedelta) -> str:
    secs = int(step.total_seconds())
    if secs % 86400 == 0:
        days = secs // 86400
        return f"{days} day" + ("s" if days != 1 else "")
    if secs % 3600 == 0:
        return f"{secs // 3600}h"
    if secs % 60 == 0:
        return f"{secs // 60}min"
    return f"{secs}s"


def panel_units(df: pd.DataFrame) -> tuple[str, int] | None:
    dates = _dates(df)
    if dates is None or not dates.duplicated().any():
        return None
    for col in df.columns:
        if col == "date" or pd.api.types.is_numeric_dtype(df[col]):
            continue
        n = int(df[col].nunique())
        if 1 < n < len(df) and not df.assign(_d=dates.values).duplicated(["_d", col]).any():
            return str(col), n
    return None


def _periods(index: pd.DatetimeIndex) -> tuple[str, str]:
    return ("YE", "year") if index.year.nunique() >= 3 else ("ME", "month")


def data_reading(df: pd.DataFrame, target: str | None = None, name: str = "the table") -> str:
    """Summarise rows, span, step, panel layout, missingness, ranges, and correlations with *target*."""
    lines = [f"{name}: {len(df):,} rows × {df.shape[1]} columns."]
    dates = _dates(df)
    if df.empty:
        if dates is None:
            lines.append("No 'date' column: normet needs one, with the timestamp of each row.")
        if target is not None and target not in df.columns:
            lines.append(f"No column {target!r}.")
        lines.append(
            f"No rows to type or summarise (columns: {', '.join(map(str, df.columns)) or 'none'})."
        )
        return "\n".join(lines)
    panel = panel_units(df)
    if dates is None:
        lines.append("No 'date' column: normet needs one, with the timestamp of each row.")
    else:
        bad = int(dates.isna().sum())
        lines.append(
            f"Dates {dates.min()} to {dates.max()}" + (f"; {bad} unreadable." if bad else ".")
        )
        if panel is not None:
            col, n = panel
            lines.append(
                f"A panel: {n} units in column '{col}', one row per unit and date (a synthetic-control layout: the SCM tools, not do-all)."
            )
        else:
            step = _step(dates)
            if step is not None and step > pd.Timedelta(0):
                expected = int((dates.max() - dates.min()) / step) + 1
                present, dup = int(dates.dropna().nunique()), int(dates.duplicated().sum())
                lines.append(
                    f"Usual step {human_step(step)}; {present:,} of {expected:,} timestamps at that step present ({expected - present:,} missing)"
                    + (f"; {dup} duplicated." if dup else ".")
                )
    numeric = [c for c in df.columns if c != "date" and pd.api.types.is_numeric_dtype(df[c])]
    if target is not None and target not in df.columns:
        lines.append(f"No column {target!r}.")
        target = None
    rows = []
    for c in numeric:
        s = df[c]
        miss = int(s.isna().sum())
        row: list[Any] = [
            c,
            role(c) + (" (target)" if c == target else ""),
            f"{miss:,} ({100 * miss / max(len(s), 1):.1f}%)",
            s.min(),
            s.median(),
            s.max(),
        ]
        if target is not None:
            row.append("" if c == target else s.corr(df[target]))
        rows.append(row)
    header = [
        "column",
        "role",
        "missing",
        "min",
        "median",
        "max",
        *([f"r with {target}"] if target is not None else []),
    ]
    if rows:
        lines += ["", table(header, rows)]
    other = [c for c in df.columns if c != "date" and c not in numeric]
    if other:
        lines.append(f"\nNot numeric: {', '.join(map(str, other))}.")
    lines.append(
        f"\nRoles are read from the column names only. normet adds the time features ({', '.join(TIME_FEATURES)}) to every model itself."
    )
    return "\n".join(lines)


def feature_importance(model: Any) -> tuple[list[str], list[float]] | None:
    try:
        if hasattr(model, "feature_importance"):
            vals = [float(v) for v in model.feature_importance()]
            names = [str(n) for n in getattr(model, "feature_names", [])]
            if len(vals) == len(names):
                return names, vals
        automl = getattr(model, "model", model)
        est = getattr(automl, "model", automl)
        fi = getattr(est, "feature_importances_", None)
        # feature_names_in_ is an array: `a or b` on it raises, which the except
        # below used to turn into "no importance" for every FLAML model.
        fn = getattr(automl, "feature_names_in_", None)
        if fn is None:
            fn = getattr(est, "feature_names_in_", None)
        if fi is not None and fn is not None and len(fn) == len(fi):
            return [str(n) for n in fn], [float(v) for v in fi]
    except Exception:
        pass
    return None


def model_reading(df_prep: pd.DataFrame, model: Any) -> str:
    from normet import modStats

    stats = modStats(df_prep, model)
    cols = [c for c in _STATS if c in stats.columns]
    stats = stats.sort_values(
        "set", key=lambda s: s.map({"testing": 0, "training": 1, "all": 2}).fillna(9)
    )
    lines = [
        "Model fit (normet.modStats; 'testing' is the rows held out of training):",
        "",
        table(["set", *cols], [[r["set"], *(r[c] for c in cols)] for _, r in stats.iterrows()]),
    ]
    fi = feature_importance(model)
    if fi is not None:
        names, vals = fi
        total = sum(vals) or 1.0
        top = sorted(zip(names, vals, strict=True), key=lambda p: -p[1])[:12]
        lines += [
            "",
            "Feature importance (the model's own, as a share of its total):",
            "",
            table(["feature", "share"], [[n, f"{100 * v / total:.1f}%"] for n, v in top]),
        ]
    return "\n".join(lines)


def world_model_reading(result: pd.DataFrame, summary: dict[str, Any] | None = None) -> str:
    df = _date_indexed(result)
    species = [str(c)[: -len("_observed")] for c in df.columns if str(c).endswith("_observed")]
    if not species:
        return data_reading(result, name="the world-model output")
    rows = []
    for sp in species:
        if f"{sp}_normalised" not in df.columns:
            continue
        obs, norm = (
            pd.to_numeric(df[f"{sp}_observed"], errors="coerce"),
            pd.to_numeric(df[f"{sp}_normalised"], errors="coerce"),
        )
        ok = obs.notna() & norm.notna()
        if ok.any():
            base, part = float(obs[ok].mean()), float(norm[ok].mean()) - float(obs[ok].mean())
            rows.append(
                [
                    sp,
                    num(base),
                    num(norm[ok].mean()),
                    num(part),
                    f"{100.0 * part / base:+.1f} %" if abs(base) > 0 else "—",
                ]
            )
    lines = [
        f"World-model de-weathering: {len(df):,} rows, {len(species)} species ({', '.join(species)}).",
        "",
        table(["species", "mean observed", "mean normalised", "met part", "change"], rows),
    ]
    gain = (summary or {}).get("separability_gain") or {}
    keep = [
        k
        for k in (
            "mean_rho_lb_raw",
            "mean_rho_lb_latent",
            "rho_lb_reduction",
            "mean_rc_raw",
            "mean_rc_latent",
        )
        if k in gain
    ]
    if keep:
        lines += [
            "",
            "Separability certificate (latent against raw):",
            "",
            table(["metric", "value"], [[k, num(gain[k])] for k in keep]),
        ]
        if gain.get("rho_lb_reduction") is not None and float(gain["rho_lb_reduction"]) < 0.0:
            lines.append(
                "rho_lb_reduction is negative: on this record the latent split did not beat raw chemistry — read any trend from it with that caveat."
            )
    return "\n".join(lines)


def normalised_reading(result: pd.DataFrame) -> str:
    if not isinstance(result.index, pd.DatetimeIndex) and "date" not in result.columns:
        raise ValueError("a normalised result needs a 'date' column or a datetime index")
    df = _date_indexed(result)
    if not {"observed", "normalised"} <= set(df.columns):
        raise ValueError(
            f"expected 'observed' and 'normalised' columns, found {', '.join(map(str, df.columns))}"
        )
    obs, norm = df["observed"], df["normalised"]
    met = obs - norm
    rule, word = _periods(pd.DatetimeIndex(df.index))
    by = df[["observed", "normalised"]].resample(rule).mean()
    by["met part"] = by["observed"] - by["normalised"]
    fmt = "%Y" if word == "year" else "%Y-%m"
    lines = [
        f"{len(df):,} rows, {df.index.min()} to {df.index.max()}.",
        f"Mean observed {num(obs.mean())}, mean normalised {num(norm.mean())}; meteorological part (observed − normalised): mean {num(met.mean())}, standard deviation {num(met.std())}.",
        f"Standard deviation: observed {num(obs.std())}, normalised {num(norm.std())}.",
        "",
        f"Means by {word}:",
        "",
        table(
            [word, "observed", "normalised", "met part"],
            [
                [t.strftime(fmt), *r]
                for t, r in zip(pd.DatetimeIndex(by.index), by.itertuples(index=False), strict=True)
            ],
        ),
    ]
    other = [c for c in df.columns if c not in ("observed", "normalised")]
    if other:
        lines.append(f"\nAlso in the result: {', '.join(map(str, other))}.")
    return "\n".join(lines)


def decomposition_reading(result: pd.DataFrame) -> str:
    df = result.drop(columns=["date"], errors="ignore")
    cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    return "\n".join(
        [
            f"{len(df):,} rows; {len(cols)} components.",
            "",
            table(
                ["component", "mean", "std", "min", "max"],
                [[c, df[c].mean(), df[c].std(), df[c].min(), df[c].max()] for c in cols],
            ),
        ]
    )


def rolling_reading(result: pd.DataFrame) -> str:
    df = _date_indexed(result)
    cols = [
        c for c in df.columns if isinstance(c, str) and re.fullmatch(r"(window|rolling)_\d+", c)
    ]
    if not cols:
        raise ValueError("a rolling result has window_01, window_02, ... columns")
    windows = df[cols].apply(pd.to_numeric, errors="coerce")
    mean, spread = windows.mean(axis=1), windows.std(axis=1)
    lines = [
        f"{len(cols)} windows over {len(df):,} rows, {df.index.min()} to {df.index.max()}.",
        f"Mean of the windows' normalised series {num(mean.mean())}; where windows overlap they differ by {num(spread.mean())} on average (standard deviation across them).",
    ]
    if isinstance(df.index, pd.DatetimeIndex):
        rule, word = _periods(df.index)
        by = pd.DataFrame({"windows' mean": mean, "spread": spread}).resample(rule).mean()
        fmt = "%Y" if word == "year" else "%Y-%m"
        lines += [
            "",
            f"By {word}:",
            "",
            table(
                [word, "windows' mean", "spread"],
                [
                    [t.strftime(fmt), *r]
                    for t, r in zip(by.index, by.itertuples(index=False), strict=True)
                ],
            ),
        ]
    return "\n".join(lines)


def pdp_reading(result: pd.DataFrame) -> str:
    need = {"variable", "value", "pdp_mean"}
    if not need <= set(result.columns):
        raise ValueError(f"a PDP result has columns {', '.join(sorted(need))}")
    rows: list[list[Any]] = []
    for var, g in result.groupby("variable", sort=False):
        g = g.dropna(subset=["pdp_mean"])
        if not g.empty:
            lo, hi = g.loc[g["pdp_mean"].idxmin()], g.loc[g["pdp_mean"].idxmax()]
            rows.append(
                [
                    var,
                    hi["pdp_mean"] - lo["pdp_mean"],
                    lo["value"],
                    lo["pdp_mean"],
                    hi["value"],
                    hi["pdp_mean"],
                ]
            )
    rows.sort(key=lambda r: -float(r[1]))
    return "\n".join(
        [
            f"Partial dependence of {len(rows)} variables, widest range first: the predicted mean at the value where it is lowest and where it is highest.",
            "",
            table(
                ["variable", "range", "lowest at", "prediction", "highest at", "prediction"], rows
            ),
        ]
    )


def scm_reading(result: pd.DataFrame, cutoff: str) -> str:
    from normet import scm_diagnostics

    df = _date_indexed(result)
    d = scm_diagnostics(df, cutoff)
    rows: list[list[Any]] = [
        ["pre-period points", d.get("pre_n")],
        ["pre-period RMSE", d.get("pre_rmse")],
        ["pre-period MAE", d.get("pre_mae")],
        ["pre-period R²", d.get("pre_r2")],
        ["post-period points", d.get("post_n")],
        ["ATT (mean effect after the cutoff)", d.get("att")],
        ["cumulative effect", d.get("att_cum")],
        ["post-period RMSE", d.get("post_rmse")],
    ]
    if d.get("n_donors"):
        rows += [
            ["donors with weight", d.get("n_donors")],
            ["effective number of donors", d.get("effective_n_donors")],
            ["largest donor share", d.get("top_donor_share")],
        ]
    pt = d.get("pre_trend") or {}
    rows += [
        [
            "treated unit's pre-period mean",
            df.loc[df.index < pd.Timestamp(cutoff), "observed"].mean(),
        ],
        ["pre-trend p-value (slope)", pt.get("p_slope")],
        ["pre-trend drift (final third vs rest)", pt.get("rmpe_drift")],
    ]
    lines = [
        f"Synthetic control, cutoff {cutoff} (normet.scm_diagnostics):",
        "",
        table(["", "value"], rows),
    ]
    if pt.get("verdict"):
        lines += ["", f"pre-trend: {pt['verdict']}"]
    return "\n".join(lines)


def cv_reading(scores: pd.DataFrame) -> str:
    df = scores.drop(columns=["date"], errors="ignore")
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    lines = [
        f"{len(df)} folds.",
        "",
        table(
            [str(c) for c in df.columns], [[*(r[c] for c in df.columns)] for _, r in df.iterrows()]
        ),
    ]
    if numeric:
        lines += [
            "",
            f"Means over the folds: {', '.join(f'{c} {num(df[c].mean())}' for c in numeric if c != 'fold')}.",
        ]
    return "\n".join(lines)


def separability_report(diag: Any, lang: str = "en") -> str:
    zh = lang == "zh"
    mrf, mrf_nl = float(diag.mrf_linear), diag.mrf_nonlinear
    r2o, r2n = float(diag.r2_met_observed_linear), float(diag.r2_met_normalised_linear)
    lines = [
        (
            f"气象去除比（线性）：{mrf:.3f}"
            + (f"；非线性：{float(mrf_nl):.3f}" if mrf_nl is not None else "")
        )
        if zh
        else (
            f"Weather removed (linear): {mrf:.3f}"
            + (f"; nonlinear: {float(mrf_nl):.3f}" if mrf_nl is not None else "")
        ),
        f"气象可解释的方差：观测 {r2o:.3f} → 归一化后 {r2n:.3f}"
        if zh
        else f"Variance the meteorology explains: observed {r2o:.3f} → normalised {r2n:.3f}",
    ]
    if diag.support_fraction is not None:
        extrap = diag.extrapolation_rate
        lines.append(
            (
                f"气象支撑：{float(diag.support_fraction):.3f}"
                + (f"；kNN 外推率 {float(extrap):.3f}" if extrap is not None else "")
            )
            if zh
            else (
                f"Marginal support: {float(diag.support_fraction):.3f}"
                + (f"; kNN extrapolation rate {float(extrap):.3f}" if extrap is not None else "")
            )
        )
    pool_sup = getattr(diag, "pool_support_fraction", None)
    if pool_sup is not None:
        pool_ext = getattr(diag, "pool_extrapolation_rate", None)
        lines.append(
            (
                f"重采样池反向支撑（池⊂目标）：{float(pool_sup):.3f}"
                + (f"；kNN 外推率 {float(pool_ext):.3f}" if pool_ext is not None else "")
            )
            if zh
            else (
                f"Pool-in-target support: {float(pool_sup):.3f}"
                + (
                    f"; kNN extrapolation rate {float(pool_ext):.3f}"
                    if pool_ext is not None
                    else ""
                )
            )
        )
    tr_sup = getattr(diag, "train_support", None)
    if isinstance(tr_sup, dict) and tr_sup:
        t_sf, t_ex = tr_sup.get("target_support_fraction"), tr_sup.get("target_extrapolation_rate")
        p_sf, p_ex = tr_sup.get("pool_support_fraction"), tr_sup.get("pool_extrapolation_rate")
        if t_sf is not None and t_ex is not None:
            line_tr = (
                f"训练支撑（目标⊂训练）：{float(t_sf):.3f}（kNN 外推率 {float(t_ex):.3f}）"
                if zh
                else f"Training support (target in train): {float(t_sf):.3f} (kNN extrapolation {float(t_ex):.3f})"
            )
            if pool_sup is not None and p_sf is not None and p_ex is not None:
                line_tr += (
                    f"；池⊂训练 {float(p_sf):.3f}（kNN 外推率 {float(p_ex):.3f}）"
                    if zh
                    else f"; pool in train {float(p_sf):.3f} (kNN extrapolation {float(p_ex):.3f})"
                )
            lines.append(line_tr)
    cf = diag.counterfactual_diagnostics
    if isinstance(cf, dict) and cf:
        keys = [
            ("rc_score_linear", "RC 得分（线性）" if zh else "RC score (linear)"),
            ("rc_score_linear_upper95", "RC 得分 95% 上界" if zh else "RC score 95% upper bound"),
            ("rc_score_last_block", "最后一块 RC 得分" if zh else "RC score, last block"),
            ("interaction_rho_lb_raw", "交互下界（原始）" if zh else "Interaction bound (raw)"),
            ("interaction_rho_lb_log", "交互下界（log）" if zh else "Interaction bound (log)"),
            ("optimal_power_gamma", "推荐幂次" if zh else "Recommended power"),
            ("floor_saturation_rate", "下限饱和率" if zh else "Floor saturation"),
            ("ceiling_saturation_rate", "上限饱和率" if zh else "Ceiling saturation"),
            ("residual_fresh_share", "非持续残差占比" if zh else "Non-persistent residual share"),
        ]
        shown = [(lbl, cf[k]) for k, lbl in keys if cf.get(k) is not None]
        if shown:
            w = max(len(lbl) for lbl, _ in shown)
            lines += ["", "反事实可分离性：" if zh else "Counterfactual separability:"]
            for lbl, val in shown:
                try:
                    fv = float(val)
                    fstr = f"{fv:.3f}" if (fv == 0.0 or abs(fv) >= 0.001) else f"{fv:.2e}"
                    lines.append(f"  {lbl.ljust(w)}  {fstr}")
                except (TypeError, ValueError):
                    lines.append(f"  {lbl.ljust(w)}  {val}")
    else:
        lines.append(
            "没有反事实基线：无法计算残差可分离性（标准归一化会按模型取事实预测）。"
            if zh
            else "No factual baseline: the residual separability could not be computed."
        )
    tm = getattr(diag, "thermal_mediation", None)
    if isinstance(tm, dict) and tm:
        p_val, share = tm.get("heating_kink_p_value"), tm.get("hdd_variance_share")
        parts = [f"{'风险' if zh else 'risk'}={tm.get('over_adjustment_risk', 'unknown')}"]
        if p_val is not None:
            parts.append(f"{'HDD 拐点 p' if zh else 'HDD kink p'}={float(p_val):.3g}")
        if share is not None:
            parts.append(f"{'HDD 解释份额' if zh else 'HDD share'}={float(share):.3f}")
        lines += [
            "",
            ("温度中介审计（T→E→Y）：" + "，".join(parts))
            if zh
            else ("Thermal mediation audit (T -> E -> Y): " + ", ".join(parts)),
        ]
    de = getattr(diag, "diurnal_eiv", None)
    if isinstance(de, dict) and de:
        t_day, t_night, r2_eiv = (
            de.get("trend_day_anchor_per_year"),
            de.get("trend_night_per_year"),
            de.get("night_proxy_leakage_r2"),
        )
        parts = [f"{'严重度' if zh else 'severity'}={de.get('severity', 'unknown')}"]
        if t_day is not None and t_night is not None:
            parts.append(
                f"午后锚点趋势={float(t_day):+.3g}/年，夜间趋势={float(t_night):+.3g}/年"
                if zh
                else f"day anchor trend={float(t_day):+.3g}/yr, night trend={float(t_night):+.3g}/yr"
            )
        if r2_eiv is not None:
            parts.append(
                f"夜间稳定度代理泄漏 R²={float(r2_eiv):.3f}"
                if zh
                else f"night proxy leakage R^2={float(r2_eiv):.3f}"
            )
        lines.append(
            ("昼夜 BLH 测量误差审计（EIV）：" + "，".join(parts))
            if zh
            else ("Diurnal BLH EIV audit: " + ", ".join(parts))
        )
    warns = list(diag.warnings)
    if warns:
        lines += ["", "需要注意：" if zh else "Warnings:", *(f"  - {w}" for w in warns)]
        verdict = (
            "读趋势前先处理上面这些：残差里仍有气象结构时，反事实会带偏。"
            if zh
            else "Read the trend only after these: residual meteorological structure biases the counterfactual."
        )
    else:
        verdict = (
            "没有触发任何检查：在这条记录上，反事实是站得住的。"
            if zh
            else "No check fired: on this record the counterfactual holds up."
        )
    return "\n".join([*lines, "", verdict])


def trend_reading(res: Any, name: str = "series") -> str:
    t, s = res.test, res.slope
    unit = "per day" if s.time_unit == "day" else "per step"
    rows: list[list[Any]] = [["series", res.name], ["rows used", res.n]]
    if res.n_dropped:
        rows.append(["missing dropped", res.n_dropped])
    rows += [
        ["direction (5%)", t.direction],
        ["Mann-Kendall S", t.S],
        ["MK z", num(t.z, 3)],
        ["MK p (two-sided, classical)", num(t.p, 4)],
        [f"slope ({unit})", num(s.slope, 4)],
        [f"slope 95% CI ({unit})", f"[{num(s.ci_low, 4)}, {num(s.ci_high, 4)}]"],
    ]
    if s.slope_per_year is not None:
        rows.append(["slope per year", num(s.slope_per_year, 4)])
    rows += [["AR(1) residual acf", num(res.ar1_acf, 3)], ["AR(1) p", num(res.ar1_p, 4)]]
    if res.ar_autocorrelated:
        if res.boot_slope_se is not None:
            rows += [
                ["bootstrap SE (block)", num(res.boot_slope_se, 4)],
                [
                    f"bootstrap 95% CI ({unit})",
                    f"[{num(res.boot_ci_low, 4)}, {num(res.boot_ci_high, 4)}]",
                ],
                ["p (Wald on block bootstrap)", num(res.p_wald_boot, 4)],
                ["block length", res.block_length],
                ["bootstrap replicates", res.n_bootstrap],
                [
                    "quote",
                    f"{res.name}: {t.direction} at 5%, slope {num(s.slope, 4)} {unit} (bootstrap CI [{num(res.boot_ci_low, 4)}, {num(res.boot_ci_high, 4)}], p_wald {num(res.p_wald_boot, 4)})",
                ],
            ]
        else:
            rows.append(
                ["quote", "AR(1) detected but the block bootstrap was unavailable — see the notes"]
            )
    return "\n".join(
        [
            f"Trend analysis on {name} (normet.trend):",
            "",
            table(["", "value"], rows),
            "",
            *res.notes,
        ]
    )


def trend_breaks_reading(res: Any, name: str = "series") -> str:
    unit = "per day" if res.time_unit == "day" else "per step"
    rows: list[list[Any]] = [
        ["series", res.name],
        ["rows used", res.n],
        ["segments", res.n_segments],
    ]
    if res.n_dropped:
        rows.append(["missing dropped", res.n_dropped])
    header = ["start", "end", "n", f"slope ({unit})", "slope 95% CI", "slope per year"]
    seg_rows = [
        [
            str(st)[:16],
            str(en)[:16],
            seg.n,
            num(seg.slope, 4),
            f"[{num(seg.ci_low, 4)}, {num(seg.ci_high, 4)}]",
            num(seg.slope_per_year, 3) if seg.slope_per_year is not None else "n/a",
        ]
        for st, en, seg in zip(res.starts, res.ends, res.segments, strict=False)
    ]
    lines = [f"Segmented trend analysis on {name} (normet.detect_trend_breaks):", ""]
    if res.n_segments > 1:
        from normet.analysis.trend import _fmt_index

        breaks = ", ".join(_fmt_index(v) for v in res.starts[1:])
        rows += [
            ["break(s)", breaks],
            ["single-slope SSE", num(res.sse_single, 6)],
            ["segmented SSE", num(res.sse_segmented, 6)],
            ["SSE improvement", f"{num(res.improvement_pct, 1)} %"],
            [
                "BIC (single / segmented)",
                f" {num(res.bic_single, 6)} / {num(res.bic_segmented, 6)}",
            ],
            ["p (block bootstrap of the search)", num(res.p_value, 4)],
            ["alpha", res.alpha],
        ]
        if res.n_bootstrap is not None:
            rows += [["bootstrap replicates", res.n_bootstrap], ["block length", res.block_length]]
        lines += [
            table(["", "value"], rows),
            "",
            table(header, seg_rows),
            "",
            f"Quote: {res.n_segments} segments, break(s) at {breaks}; p={num(res.p_value, 4)} (block bootstrap over {res.n_bootstrap} resamples is the multiple-testing-corrected, autocorrelation-aware test -- the one to quote). Each segment's Theil-Sen slope above, with its interval; compare adjacent segments against their Sen intervals, do not re-test.",
        ]
    else:
        rows += [
            ["single-slope SSE", num(res.sse_single, 6)],
            ["BIC (single / searched)", f" {num(res.bic_single, 6)} / {num(res.bic_segmented, 6)}"],
        ]
        if res.p_value is not None:
            rows += [
                [
                    "best candidate cut",
                    str(res.best_break)[:16] if res.best_break is not None else "n/a",
                ],
                ["best candidate SSE improvement", f"{num(res.best_split_pct, 1)} %"],
                ["p (block bootstrap of the search)", num(res.p_value, 4)],
            ]
        lines.append(table(["", "value"], rows))
    return "\n".join([*lines, "", *res.notes])


def imputation_reading(df: pd.DataFrame) -> str:
    for col in ("observed", "imputed", "is_imputed"):
        if col not in df.columns:
            raise ValueError(f"imputation table missing required column {col!r}")
    total = len(df)
    mask = df["is_imputed"].fillna(False).to_numpy(dtype=bool)
    n_imp = int(mask.sum())
    spans: list[int] = []
    run = 0
    for f in mask:
        if f:
            run += 1
        elif run:
            spans.append(run)
            run = 0
    if run:
        spans.append(run)
    imp_vals = pd.to_numeric(df["imputed"], errors="coerce")
    rows: list[list[Any]] = [
        ["rows", f"{total:,}"],
        ["imputed rows", f"{n_imp:,} ({num(100.0 * n_imp / total if total else 0.0, 3)} %)"],
        ["imputed spans", len(spans)],
        ["longest span", max(spans) if spans else 0],
        ["remaining NaNs", int(imp_vals.isna().sum())],
    ]
    if n_imp > 0:
        filled = imp_vals[mask]
        if filled.notna().any():
            rows.append(["imputed mean", num(filled.mean(), 4)])
        if "lower" in df.columns and "upper" in df.columns:
            widths = (
                pd.to_numeric(df.loc[mask, "upper"], errors="coerce")
                - pd.to_numeric(df.loc[mask, "lower"], errors="coerce")
            ).dropna()
            if not widths.empty:
                rows.append(["mean interval width", num(widths.mean(), 4)])
    return "\n".join(["Imputation result (chronos_impute):", "", table(["", "value"], rows)])


def backtest_reading(df: pd.DataFrame) -> str:
    for col in ("lead", "crps"):
        if col not in df.columns:
            raise ValueError(f"backtest table missing required column {col!r}")
    if df.empty:
        return "Backtest result: empty table."
    bt = df.sort_values("lead").reset_index(drop=True)
    srows: list[list[Any]] = [
        ["lead range", f"{int(bt['lead'].min())}–{int(bt['lead'].max())} ({len(bt)} steps)"],
        ["mean CRPS", num(bt["crps"].mean(), 4)],
    ]
    for col, lbl in (
        ("crps_skill", "mean CRPS skill against climatology"),
        ("pinball_50", "mean pinball (q50)"),
        ("mae", "mean MAE"),
        ("rmse", "mean RMSE"),
        ("bias", "mean bias"),
        ("pit_ks_stat", "mean PIT KS"),
        ("coverage_50", "mean cov50"),
        ("coverage_80", "mean cov80"),
        ("coverage_90", "mean cov90"),
    ):
        if col in bt.columns and bt[col].notna().any():
            v = float(bt[col].mean())
            srows.append(
                [lbl, f"{num(100.0 * v, 3)} %" if col.startswith("coverage_") else num(v, 4)]
            )
    n = len(bt)
    sample = (
        bt
        if n <= 8
        else bt.iloc[sorted({int(round(i * (n - 1) / 7.0)) for i in range(8)} | {0, n - 1})]
    )
    cols = [
        c
        for c in ("lead", "crps", "crps_skill", "mae", "rmse", "coverage_80", "pit_ks_stat")
        if c in bt.columns
    ]
    return "\n".join(
        [
            "Rolling probabilistic backtest (chronos_backtest):",
            "",
            table(["metric", "value"], srows),
            "",
            table(cols, [[r[c] for c in cols] for _, r in sample.iterrows()]),
        ]
    )


def events_reading(df: pd.DataFrame) -> str:
    if df.empty:
        return "Events: 0 anomalous episodes detected."
    total_steps = int(df["n"].sum()) if "n" in df.columns else len(df)
    top = df.head(10)
    cols = [
        c
        for c in (
            ["start", "end", "n", "direction", "max_surprise", "mean_residual"]
            if "max_surprise" in df.columns
            else ["start", "end", "n", "max_score", "mean_score"]
        )
        if c in df.columns
    ] or list(df.columns[:6])
    rows = [
        [str(r[c])[:16] if c in ("start", "end") else r[c] for c in cols] for _, r in top.iterrows()
    ]
    hdr = (
        f"Detected events: {len(df):,} episode(s) covering {total_steps:,} step(s)"
        + (f" (showing top {len(top)})" if len(df) > len(top) else "")
        + ":"
    )
    return "\n".join([hdr, "", table(cols, rows)])


def met_features_reading(df: pd.DataFrame) -> str:
    lines = [f"Meteorological physics features: {len(df):,} rows × {df.shape[1]} columns."]
    dates = _dates(df)
    if dates is not None and not df.empty:
        lines.append(f"Dates {dates.min()} to {dates.max()}.")
    present = [
        c for c in _MET_PHYSICS_FEATURES if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not present:
        return "\n".join([*lines, "No derived meteorological physics features were added."])
    if df.empty:
        return "\n".join([*lines, f"Derived feature columns (0 rows): {', '.join(present)}."])
    rows = [
        [c, int(s.notna().sum()), s.mean(), s.std(), s.min(), s.max()]
        for c in present
        for s in [pd.to_numeric(df[c], errors="coerce")]
    ]
    return "\n".join(
        [
            *lines,
            f"Derived features ({len(present)}): {', '.join(present)}.",
            "",
            table(["feature", "non-missing", "mean", "std", "min", "max"], rows),
        ]
    )


def ox_reading(df: pd.DataFrame) -> str:
    srows = [
        [sp, obs.mean(), norm.mean(), (obs - norm).mean()]
        for sp in ("O3", "NO2", "Ox", "NOx", "NO")
        if f"{sp}_observed" in df.columns and f"{sp}_normalised" in df.columns
        for obs, norm in [
            (
                pd.to_numeric(df[f"{sp}_observed"], errors="coerce"),
                pd.to_numeric(df[f"{sp}_normalised"], errors="coerce"),
            )
        ]
    ]
    if not srows:
        raise ValueError(
            f"expected Ox–NOx species columns (e.g. O3_observed, O3_normalised), found {', '.join(map(str, df.columns))}"
        )
    dates = _dates(df)
    hdr = f"Conserved Ox–NOx deweathering: {len(df):,} rows" + (
        f", {dates.min()} to {dates.max()}." if dates is not None and not df.empty else "."
    )
    if df.empty:
        return hdr
    lines = [
        hdr,
        "",
        table(["species", "mean observed", "mean normalised", "mean (obs - norm)"], srows),
    ]
    extras: list[str] = []
    if "O3_titration_effect" in df.columns:
        tit = pd.to_numeric(df["O3_titration_effect"], errors="coerce")
        extras.append(f"mean O3 titration effect {num(tit.mean())} (std {num(tit.std())})")
    if "f_no2_normalised" in df.columns:
        extras.append(
            f"mean normalised f_NO2 {num(pd.to_numeric(df['f_no2_normalised'], errors='coerce').mean())}"
        )
    if extras:
        lines += ["", "; ".join(extras) + "."]
    return "\n".join(lines)


def regime_reading(df: pd.DataFrame) -> str:
    if df.empty:
        return f"Regime-conditioned deweathering: 0 rows × {df.shape[1]} columns."
    text = normalised_reading(df)
    extras: list[str] = []
    if "normalised_unconditioned" in df.columns:
        extras.append(
            f"mean unconditioned normalised {num(pd.to_numeric(df['normalised_unconditioned'], errors='coerce').mean())}"
        )
    if "precursor_regime_effect" in df.columns:
        eff = pd.to_numeric(df["precursor_regime_effect"], errors="coerce")
        extras.append(f"precursor regime effect: mean {num(eff.mean())}, std {num(eff.std())}")
    return (text + "\n" + "; ".join(extras) + ".") if extras else text


def shapley_interactions_reading(df: pd.DataFrame) -> str:
    if not {"term", "kind"} <= set(df.columns):
        return decomposition_reading(df)
    if df.empty:
        return "Shapley interactions: 0 terms (no meteorological players)."
    cols = [c for c in ("term", "kind", "mean", "std", "mean_abs", "max_abs") if c in df.columns]
    top = df.head(25)
    hdr = (
        f"Shapley interactions: {int((df['kind'] == 'main').sum())} main effect(s), {int((df['kind'] == 'interaction').sum())} pairwise interaction(s)"
        + (f" (showing top {len(top)})" if len(df) > len(top) else "")
        + ":"
    )
    return "\n".join([hdr, "", table(cols, [[r[c] for c in cols] for _, r in top.iterrows()])])


def benchmark_reading(
    df: pd.DataFrame, metadata: dict[str, Any] | None = None, scores: dict[str, Any] | None = None
) -> str:
    lines: list[str] = []
    if metadata:
        lines += [
            "Synthetic benchmark:",
            "",
            table(["setting", "value"], [[k, metadata[k]] for k in metadata]),
            "",
        ]
    if scores:
        lines += [
            "Benchmark evaluation scores:",
            "",
            table(["metric", "value"], [[k, scores[k]] for k in scores]),
            "",
        ]
    lines.append(data_reading(df, name="benchmark.csv"))
    return "\n".join(lines)


def inversion_reading(
    summary: dict[str, Any],
    site_metrics: pd.DataFrame | None = None,
    regions: pd.DataFrame | None = None,
) -> str:
    rows: list[list[Any]] = [
        [k, summary[k]] for k in ("n_obs", "alpha", "spatial_alpha", "r2", "rmse") if k in summary
    ]
    intercepts = summary.get("intercepts")
    if isinstance(intercepts, dict) and intercepts:
        rows += [
            ["sites", len(intercepts)],
            ["intercepts", ", ".join(f"{k}={num(v)}" for k, v in intercepts.items())],
        ]
    if regions is not None and not regions.empty:
        rows.append(["regions", len(regions)])
    lines = [
        "Multi-site footprint inversion (invert_multisite_footprints):",
        "",
        table(["", "value"], rows),
    ]
    if site_metrics is not None and not site_metrics.empty:
        cols = list(site_metrics.columns[:8])
        lines += [
            "",
            "Site metrics:",
            "",
            table(cols, [[r[c] for c in cols] for _, r in site_metrics.head(20).iterrows()]),
        ]
    return "\n".join(lines)
