"""The evidence a normet analysis is judged by, written out as text.

An analyst chooses the target and its predictors from the table, judges a model
by how well it predicts the rows it was not trained on, and reads a normalised
series against the observed one. The window shows these as figures; a language
model needs them as numbers. These functions say what is there and stop: no
predictor is chosen and no result is judged here (:mod:`normet.agent`).

Every number an assistant quotes should come from one of these readings.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..utils.columns import is_met, is_pollutant

#: Time features normet adds to every model.
TIME_FEATURES = ("date_unix", "day_julian", "weekday", "hour")


def num(x: Any, digits: int = 4) -> str:
    """A number as text: *digits* significant figures, ``—`` for missing."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(v):
        return "—"
    if v == 0:
        return "0"
    if abs(v) >= 10 ** (digits + 2) or abs(v) < 10 ** -(digits - 1):
        return f"{v:.{digits - 1}e}"
    return f"{v:.{digits}g}"


def table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """Rows as an aligned plain-text table."""
    cells = [[str(h) for h in header]] + [
        [c if isinstance(c, str) else num(c) for c in row] for row in rows
    ]
    widths = [max(len(r[i]) for r in cells) for i in range(len(header))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in cells]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def role(column: str) -> str:
    """What a column's name says it is: ``pollutant``, ``met`` or ``other``."""
    if is_pollutant(column):
        return "pollutant"
    if is_met(column):
        return "met"
    return "other"


def _dates(df: pd.DataFrame) -> pd.Series | None:
    if "date" in df.columns:
        return pd.to_datetime(df["date"], errors="coerce")
    if isinstance(df.index, pd.DatetimeIndex):
        return pd.Series(df.index, index=df.index)
    return None


def _step(dates: pd.Series) -> pd.Timedelta | None:
    stamps = dates.dropna().drop_duplicates().sort_values().to_numpy()
    if len(stamps) < 2:
        return None
    return pd.Timedelta(int(np.median(np.diff(stamps).astype("timedelta64[ns]").astype("int64"))))


def human_step(step: pd.Timedelta) -> str:
    """A time step as one says it: ``1h``, ``30min``, ``1 day``, ``7 days``."""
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
    """The column naming units if *df* is a panel (dates repeated, one row per
    unit and date), with how many units; None for a single series."""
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


def data_reading(df: pd.DataFrame, target: str | None = None, name: str = "the table") -> str:
    """A table before anything is fitted: its size and span, the time step and
    gaps, and each numeric column's role, missing values and range -- with
    *target*, each column's correlation with it."""
    lines = [f"{name}: {len(df):,} rows × {df.shape[1]} columns."]
    dates = _dates(df)
    if df.empty:
        if dates is None:
            lines.append("No 'date' column: normet needs one, with the timestamp of each row.")
        if target is not None and target not in df.columns:
            lines.append(f"No column {target!r}.")
        cols = ", ".join(map(str, df.columns)) or "none"
        lines.append(f"No rows to type or summarise (columns: {cols}).")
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
                f"A panel: {n} units in column '{col}', one row per unit and date "
                "(a synthetic-control layout: the SCM tools, not do-all)."
            )
        else:
            step = _step(dates)
            if step is not None and step > pd.Timedelta(0):
                expected = int((dates.max() - dates.min()) / step) + 1
                present = int(dates.dropna().nunique())
                dup = int(dates.duplicated().sum())
                lines.append(
                    f"Usual step {human_step(step)}; {present:,} of {expected:,} timestamps at that step "
                    f"present ({expected - present:,} missing)"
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
    header = ["column", "role", "missing", "min", "median", "max"]
    if target is not None:
        header.append(f"r with {target}")
    if rows:
        lines += ["", table(header, rows)]
    other = [c for c in df.columns if c != "date" and c not in numeric]
    if other:
        lines.append(f"\nNot numeric: {', '.join(map(str, other))}.")
    lines.append(
        "\nRoles are read from the column names only. normet adds the time features "
        f"({', '.join(TIME_FEATURES)}) to every model itself."
    )
    return "\n".join(lines)


def feature_importance(model: Any) -> tuple[list[str], list[float]] | None:
    """Best-effort ``(names, values)`` from a trained model, else None."""
    try:
        if hasattr(model, "feature_importance"):  # LgbModel
            vals = [float(v) for v in model.feature_importance()]
            names = [str(n) for n in getattr(model, "feature_names", [])]
            if len(vals) == len(names):
                return names, vals
        automl = getattr(model, "model", model)
        est = getattr(automl, "model", automl)  # flaml AutoML.model -> sklearn wrapper
        fi = getattr(est, "feature_importances_", None)
        fn = getattr(automl, "feature_names_in_", None)
        if fn is None:
            fn = getattr(est, "feature_names_in_", None)
        if fi is not None and fn is not None and len(fn) == len(fi):
            return [str(n) for n in fn], [float(v) for v in fi]
    except Exception:
        pass
    return None


#: modStats' columns an assistant is shown, in this order.
_STATS = ("n", "R2", "r", "RMSE", "MB", "NMB", "FAC2", "COE", "IOA")


def model_reading(df_prep: pd.DataFrame, model: Any) -> str:
    """How well a trained model predicts: :func:`normet.modStats` on the rows it
    was trained on, the rows held out, and all -- and its features' importance."""
    from normet import modStats

    stats = modStats(df_prep, model)
    cols = [c for c in _STATS if c in stats.columns]
    order = {"testing": 0, "training": 1, "all": 2}
    stats = stats.sort_values("set", key=lambda s: s.map(order).fillna(9))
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


def _periods(index: pd.DatetimeIndex) -> tuple[str, str]:
    years = index.year.nunique()
    return ("YE", "year") if years >= 3 else ("ME", "month")


def world_model_reading(result: pd.DataFrame, summary: dict[str, Any] | None = None) -> str:
    """A world-model de-weathering: each species' observed mean against its
    normalised mean, plus the fit's separability certificate when the job
    wrote one.

    The latent split can fail on a record even when the fit converges, so the
    certificate is part of the reading rather than a footnote: a negative
    ``rho_lb_reduction`` means the latent space did not separate emission from
    weather better than raw chemistry there.
    """
    df = result.copy()
    if not isinstance(df.index, pd.DatetimeIndex) and "date" in df.columns:
        df = df.set_index(pd.to_datetime(df["date"])).drop(columns="date")
    species = [str(c)[: -len("_observed")] for c in df.columns if str(c).endswith("_observed")]
    if not species:
        return data_reading(result, name="the world-model output")
    lines = [
        f"World-model de-weathering: {len(df):,} rows, {len(species)} species "
        f"({', '.join(species)})."
    ]
    rows = []
    for sp in species:
        obs_col, norm_col = f"{sp}_observed", f"{sp}_normalised"
        if norm_col not in df.columns:
            continue
        obs = pd.to_numeric(df[obs_col], errors="coerce")
        norm = pd.to_numeric(df[norm_col], errors="coerce")
        ok = obs.notna() & norm.notna()
        if not ok.any():
            continue
        base = float(obs[ok].mean())
        part = float(norm[ok].mean()) - base
        rows.append(
            [
                sp,
                num(base),
                num(norm[ok].mean()),
                num(part),
                f"{100.0 * part / base:+.1f} %" if abs(base) > 0 else "—",
            ]
        )
    lines += [
        "",
        table(
            ["species", "mean observed", "mean normalised", "met part", "change"],
            rows,
        ),
    ]
    gain = (summary or {}).get("separability_gain") or {}
    if gain:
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
            reduction = gain.get("rho_lb_reduction")
            if reduction is not None and float(reduction) < 0.0:
                lines.append(
                    "rho_lb_reduction is negative: on this record the latent split did "
                    "not beat raw chemistry — read any trend from it with that caveat."
                )
    return "\n".join(lines)


def normalised_reading(result: pd.DataFrame) -> str:
    """A normalised series against the observed one: their means overall and by
    year (or month, for a short record), and the meteorological part
    (observed − normalised)."""
    df = result.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        if "date" not in df.columns:
            raise ValueError("a normalised result needs a 'date' column or a datetime index")
        df = df.set_index(pd.to_datetime(df["date"])).drop(columns="date")
    if not {"observed", "normalised"} <= set(df.columns):
        raise ValueError(
            f"expected 'observed' and 'normalised' columns, found {', '.join(map(str, df.columns))}"
        )
    obs, norm = df["observed"], df["normalised"]
    met = obs - norm
    lines = [
        f"{len(df):,} rows, {df.index.min()} to {df.index.max()}.",
        f"Mean observed {num(obs.mean())}, mean normalised {num(norm.mean())}; "
        f"meteorological part (observed − normalised): mean {num(met.mean())}, "
        f"standard deviation {num(met.std())}.",
        f"Standard deviation: observed {num(obs.std())}, normalised {num(norm.std())}.",
    ]
    rule, word = _periods(pd.DatetimeIndex(df.index))
    by = df[["observed", "normalised"]].resample(rule).mean()
    by["met part"] = by["observed"] - by["normalised"]
    label = "%Y" if word == "year" else "%Y-%m"
    lines += [
        "",
        f"Means by {word}:",
        "",
        table(
            [word, "observed", "normalised", "met part"],
            [
                [t.strftime(label), *r]
                for t, r in zip(pd.DatetimeIndex(by.index), by.itertuples(index=False), strict=True)
            ],
        ),
    ]
    other = [c for c in df.columns if c not in ("observed", "normalised")]
    if other:
        lines.append(f"\nAlso in the result: {', '.join(map(str, other))}.")
    return "\n".join(lines)


def decomposition_reading(result: pd.DataFrame) -> str:
    """Each component of a decomposition: its mean, spread and range."""
    df = result.drop(columns=["date"], errors="ignore")
    cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    rows = [[c, df[c].mean(), df[c].std(), df[c].min(), df[c].max()] for c in cols]
    return "\n".join(
        [
            f"{len(df):,} rows; {len(cols)} components.",
            "",
            table(["component", "mean", "std", "min", "max"], rows),
        ]
    )


def rolling_reading(result: pd.DataFrame) -> str:
    """A rolling normalisation: how many windows, their mean series by year (or month)
    and how far the windows that overlap a time disagree there."""
    import re

    df = result.copy()
    if not isinstance(df.index, pd.DatetimeIndex) and "date" in df.columns:
        df = df.set_index(pd.to_datetime(df["date"])).drop(columns="date")
    cols = [
        c for c in df.columns if isinstance(c, str) and re.fullmatch(r"(window|rolling)_\d+", c)
    ]
    if not cols:
        raise ValueError("a rolling result has window_01, window_02, ... columns")
    windows = df[cols].apply(pd.to_numeric, errors="coerce")
    mean, spread = windows.mean(axis=1), windows.std(axis=1)
    lines = [
        f"{len(cols)} windows over {len(df):,} rows, {df.index.min()} to {df.index.max()}.",
        f"Mean of the windows' normalised series {num(mean.mean())}; where windows overlap "
        f"they differ by {num(spread.mean())} on average (standard deviation across them).",
    ]
    if isinstance(df.index, pd.DatetimeIndex):
        rule, word = _periods(df.index)
        by = pd.DataFrame({"windows' mean": mean, "spread": spread}).resample(rule).mean()
        label = "%Y" if word == "year" else "%Y-%m"
        lines += [
            "",
            f"By {word}:",
            "",
            table(
                [word, "windows' mean", "spread"],
                [
                    [t.strftime(label), *r]
                    for t, r in zip(by.index, by.itertuples(index=False), strict=True)
                ],
            ),
        ]
    return "\n".join(lines)


def pdp_reading(result: pd.DataFrame) -> str:
    """Partial dependence: for each variable, the prediction's range over its values and
    where along them it is lowest and highest."""
    need = {"variable", "value", "pdp_mean"}
    if not need <= set(result.columns):
        raise ValueError(f"a PDP result has columns {', '.join(sorted(need))}")
    rows: list[list] = []
    for var, g in result.groupby("variable", sort=False):
        g = g.dropna(subset=["pdp_mean"])
        if g.empty:
            continue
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
            f"Partial dependence of {len(rows)} variables, widest range first: the predicted "
            "mean at the value where it is lowest and where it is highest.",
            "",
            table(
                ["variable", "range", "lowest at", "prediction", "highest at", "prediction"], rows
            ),
        ]
    )


def scm_reading(result: pd.DataFrame, cutoff: str) -> str:
    """A synthetic-control fit (:func:`normet.scm_diagnostics`): how closely the
    synthetic unit follows the treated one before *cutoff*, and the effect after."""
    from normet import scm_diagnostics

    df = result
    if "date" in df.columns:
        df = df.set_index(pd.to_datetime(df["date"])).drop(columns="date")
    d = scm_diagnostics(df, cutoff)
    rows = [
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
    pre_mean = df.loc[df.index < pd.Timestamp(cutoff), "observed"].mean()
    rows.append(["treated unit's pre-period mean", pre_mean])
    pt = d.get("pre_trend") or {}
    rows += [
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
    """A time-series cross-validation's scores, fold by fold, with their means."""
    df = scores.drop(columns=["date"], errors="ignore")
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    rows = [[*(r[c] for c in df.columns)] for _, r in df.iterrows()]
    lines = [f"{len(df)} folds.", "", table([str(c) for c in df.columns], rows)]
    if numeric:
        means = ", ".join(f"{c} {num(df[c].mean())}" for c in numeric if c not in ("fold",))
        lines += ["", f"Means over the folds: {means}."]
    return "\n".join(lines)


def separability_report(diag: Any, lang: str = "en") -> str:
    """The separability certificate as text, from :func:`diagnose_normalisation`.

    The window shows this after a normalisation because no single number in the
    normalised series says whether its counterfactual can be trusted: the
    weather-removal fraction can be high while the factual residual still
    carries meteorological structure, and it is that residual structure that
    turns into action-contrast bias. The library's own warnings are quoted as
    they are; the verdict line only classifies them.
    """
    zh = lang == "zh"
    lines: list[str] = []
    wrf = float(diag.wrf_linear)
    wrf_nl = diag.wrf_nonlinear
    if zh:
        lines.append(
            f"气象去除比（线性）：{wrf:.3f}"
            + (f"；非线性：{float(wrf_nl):.3f}" if wrf_nl is not None else "")
        )
    else:
        lines.append(
            f"Weather removed (linear): {wrf:.3f}"
            + (f"; nonlinear: {float(wrf_nl):.3f}" if wrf_nl is not None else "")
        )
    r2o, r2n = float(diag.r2_met_observed_linear), float(diag.r2_met_normalised_linear)
    if zh:
        lines.append(f"气象可解释的方差：观测 {r2o:.3f} → 归一化后 {r2n:.3f}")
    else:
        lines.append(
            f"Variance the meteorology explains: observed {r2o:.3f} → normalised {r2n:.3f}"
        )
    if diag.support_fraction is not None:
        support = float(diag.support_fraction)
        extrap = diag.extrapolation_rate
        if zh:
            text = f"气象支撑：{support:.3f}"
            if extrap is not None:
                text += f"；kNN 外推率 {float(extrap):.3f}"
        else:
            text = f"Marginal support: {support:.3f}"
            if extrap is not None:
                text += f"; kNN extrapolation rate {float(extrap):.3f}"
        lines.append(text)
    cf = diag.counterfactual_diagnostics
    if isinstance(cf, dict) and cf:
        keys = [
            ("rc_score_linear", "RC 得分（线性）" if zh else "RC score (linear)"),
            ("rc_score_linear_upper95", "RC 得分 95% 上界" if zh else "RC score 95% upper bound"),
            ("rc_score_last_block", "最后一块 RC 得分" if zh else "RC score, last block"),
            (
                "interaction_rho_lb_raw",
                "交互下界（原始）" if zh else "Interaction bound (raw)",
            ),
            ("interaction_rho_lb_log", "交互下界（log）" if zh else "Interaction bound (log)"),
            ("optimal_power_gamma", "推荐幂次" if zh else "Recommended power"),
            ("floor_saturation_rate", "下限饱和率" if zh else "Floor saturation"),
            ("ceiling_saturation_rate", "上限饱和率" if zh else "Ceiling saturation"),
            ("residual_fresh_share", "非持续残差占比" if zh else "Non-persistent residual share"),
        ]
        shown = [(label, cf[key]) for key, label in keys if cf.get(key) is not None]
        if shown:
            lines.append("")
            lines.append("反事实可分离性：" if zh else "Counterfactual separability:")
            width = max(len(label) for label, _ in shown)
            for label, value in shown:
                try:
                    lines.append(f"  {label.ljust(width)}  {float(value):.3f}")
                except (TypeError, ValueError):
                    lines.append(f"  {label.ljust(width)}  {value}")
    else:
        lines.append(
            "没有反事实基线：无法计算残差可分离性（标准归一化会按模型取事实预测）。"
            if zh
            else "No factual baseline: the residual separability could not be computed."
        )
    tm = getattr(diag, "thermal_mediation", None)
    if isinstance(tm, dict) and tm:
        risk = tm.get("over_adjustment_risk", "unknown")
        p_val = tm.get("heating_kink_p_value")
        share = tm.get("hdd_variance_share")
        if zh:
            parts = [f"风险={risk}"]
            if p_val is not None:
                parts.append(f"HDD 拐点 p={float(p_val):.3g}")
            if share is not None:
                parts.append(f"HDD 解释份额={float(share):.3f}")
            lines.append("")
            lines.append("温度中介审计（T→E→Y）：" + "，".join(parts))
        else:
            parts = [f"risk={risk}"]
            if p_val is not None:
                parts.append(f"HDD kink p={float(p_val):.3g}")
            if share is not None:
                parts.append(f"HDD share={float(share):.3f}")
            lines.append("")
            lines.append("Thermal mediation audit (T -> E -> Y): " + ", ".join(parts))
    de = getattr(diag, "diurnal_eiv", None)
    if isinstance(de, dict) and de:
        sev = de.get("severity", "unknown")
        t_day = de.get("trend_day_anchor_per_year")
        t_night = de.get("trend_night_per_year")
        r2_n = de.get("night_proxy_leakage_r2")
        if zh:
            parts = [f"严重度={sev}"]
            if t_day is not None and t_night is not None:
                parts.append(
                    f"午后锚点趋势={float(t_day):+.3g}/年，夜间趋势={float(t_night):+.3g}/年"
                )
            if r2_n is not None:
                parts.append(f"夜间稳定度代理泄漏 R²={float(r2_n):.3f}")
            lines.append("昼夜 BLH 测量误差审计（EIV）：" + "，".join(parts))
        else:
            parts = [f"severity={sev}"]
            if t_day is not None and t_night is not None:
                parts.append(
                    f"day anchor trend={float(t_day):+.3g}/yr, night trend={float(t_night):+.3g}/yr"
                )
            if r2_n is not None:
                parts.append(f"night proxy leakage R^2={float(r2_n):.3f}")
            lines.append("Diurnal BLH EIV audit: " + ", ".join(parts))
    warns = list(diag.warnings)
    if warns:
        lines.append("")
        lines.append("需要注意：" if zh else "Warnings:")
        lines.extend(f"  - {w}" for w in warns)
        verdict = (
            "读趋势前先处理上面这些：残差里仍有气象结构时，反事实会带偏。"
            if zh
            else "Read the trend only after these: residual meteorological structure biases "
            "the counterfactual."
        )
    else:
        verdict = (
            "没有触发任何检查：在这条记录上，反事实是站得住的。"
            if zh
            else "No check fired: on this record the counterfactual holds up."
        )
    lines += ["", verdict]
    return "\n".join(lines)


def trend_reading(res: Any, name: str = "series") -> str:
    """A trend analysis on a series (normet.trend result): its direction and the
    Mann-Kendall test, the slope with its interval, and -- where the record is
    autocorrelated -- the block-bootstrap interval and Wald p, which is the one
    to quote (the classical MK p is anti-conservative there and says so)."""
    t = res.test
    s = res.slope
    unit = "per day" if s.time_unit == "day" else "per step"
    rows = [
        ["series", res.name],
        ["rows used", res.n],
    ]
    if res.n_dropped:
        rows.append(["missing dropped", res.n_dropped])
    rows += [
        ["direction (5%)", t.direction],
        ["Mann-Kendall S", res.test.S],
        ["MK z", num(t.z, 3)],
        ["MK p (two-sided, classical)", num(t.p, 4)],
        [f"slope ({unit})", num(s.slope, 4)],
        [f"slope 95% CI ({unit})", f"[{num(s.ci_low, 4)}, {num(s.ci_high, 4)}]"],
    ]
    if s.slope_per_year is not None:
        rows.append(["slope per year", num(s.slope_per_year, 4)])
    rows += [
        ["AR(1) residual acf", num(res.ar1_acf, 3)],
        ["AR(1) p", num(res.ar1_p, 4)],
    ]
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
            ]
            rows.append(
                [
                    "quote",
                    f"{res.name}: {t.direction} at 5%, slope {num(s.slope, 4)} {unit} "
                    f"(bootstrap CI [{num(res.boot_ci_low, 4)}, {num(res.boot_ci_high, 4)}], "
                    f"p_wald {num(res.p_wald_boot, 4)})",
                ]
            )
        else:
            rows.append(
                ["quote", "AR(1) detected but the block bootstrap was unavailable — see the notes"]
            )
    lines = [f"Trend analysis on {name} (normet.trend):", ""]
    lines.append(table(["", "value"], rows))
    lines += ["", *res.notes]
    return "\n".join(lines)


def trend_breaks_reading(res: Any, name: str = "series") -> str:
    """A segmented trend analysis on a series (normet.detect_trend_breaks result): where
    the trend breaks, each segment with its own Theil-Sen slope and Sen (1968)
    interval, and the block-bootstrap p of the search over every candidate
    position -- the multiple-testing-corrected, autocorrelation-aware one to
    quote; the record's reason for staying one regime where the gates refused a
    split."""
    unit = "per day" if res.time_unit == "day" else "per step"
    rows = [
        ["series", res.name],
        ["rows used", res.n],
        ["segments", res.n_segments],
    ]
    if res.n_dropped:
        rows.append(["missing dropped", res.n_dropped])
    header = ["start", "end", "n", f"slope ({unit})", "slope 95% CI", "slope per year"]
    seg_rows = []
    for start, end, seg in zip(res.starts, res.ends, res.segments, strict=False):
        row = [
            str(start)[:16],
            str(end)[:16],
            seg.n,
            num(seg.slope, 4),
            f"[{num(seg.ci_low, 4)}, {num(seg.ci_high, 4)}]",
        ]
        row.append(num(seg.slope_per_year, 3) if seg.slope_per_year is not None else "n/a")
        seg_rows.append(row)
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
            rows += [
                ["bootstrap replicates", res.n_bootstrap],
                ["block length", res.block_length],
            ]
        lines.append(table(["", "value"], rows))
        lines += ["", table(header, seg_rows)]
        lines += [
            "",
            f"Quote: {res.n_segments} segments, break(s) at {breaks}; "
            f"p={num(res.p_value, 4)} (block bootstrap over {res.n_bootstrap} resamples "
            f"is the multiple-testing-corrected, autocorrelation-aware test -- the one "
            f"to quote). Each segment's Theil-Sen slope above, with its interval; "
            "compare adjacent segments against their Sen intervals, do not re-test.",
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
        # the notes say where the search wanted to cut and why it was refused
    lines += ["", *res.notes]
    return "\n".join(lines)


def imputation_reading(df: pd.DataFrame) -> str:
    """Chronos gap imputation summary: imputed span count, filled fraction, and band width."""
    for col in ("observed", "imputed", "is_imputed"):
        if col not in df.columns:
            raise ValueError(f"imputation table missing required column {col!r}")

    total = len(df)
    mask = df["is_imputed"].fillna(False).to_numpy(dtype=bool)
    n_imp = int(mask.sum())
    pct = 100.0 * n_imp / total if total else 0.0

    # Contiguous gap runs
    span_lengths: list[int] = []
    run = 0
    for flag in mask:
        if flag:
            run += 1
        elif run:
            span_lengths.append(run)
            run = 0
    if run:
        span_lengths.append(run)

    imp_vals = pd.to_numeric(df["imputed"], errors="coerce")
    remaining_nan = int(imp_vals.isna().sum())
    rows: list[list[Any]] = [
        ["rows", f"{total:,}"],
        ["imputed rows", f"{n_imp:,} ({num(pct, 3)} %)"],
        ["imputed spans", len(span_lengths)],
        ["longest span", max(span_lengths) if span_lengths else 0],
        ["remaining NaNs", remaining_nan],
    ]
    if n_imp > 0:
        filled = imp_vals[mask]
        if filled.notna().any():
            rows.append(["imputed mean", num(filled.mean(), 4)])
        if "lower" in df.columns and "upper" in df.columns:
            lo = pd.to_numeric(df.loc[mask, "lower"], errors="coerce")
            hi = pd.to_numeric(df.loc[mask, "upper"], errors="coerce")
            widths = (hi - lo).dropna()
            if not widths.empty:
                rows.append(["mean interval width", num(widths.mean(), 4)])
    return "\n".join(["Imputation result (chronos_impute):", "", table(["", "value"], rows)])


def backtest_reading(df: pd.DataFrame) -> str:
    """Rolling probabilistic Chronos backtest summary by lead step."""
    for col in ("lead", "crps"):
        if col not in df.columns:
            raise ValueError(f"backtest table missing required column {col!r}")
    if df.empty:
        return "Backtest result: empty table."

    bt = df.sort_values("lead").reset_index(drop=True)
    summary_rows: list[list[Any]] = [
        ["lead range", f"{int(bt['lead'].min())}–{int(bt['lead'].max())} ({len(bt)} steps)"],
        ["mean CRPS", num(bt["crps"].mean(), 4)],
    ]
    for col, label in (
        ("crps_skill", "mean CRPS skill"),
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
            val = float(bt[col].mean())
            summary_rows.append(
                [label, f"{num(100.0 * val, 3)} %" if col.startswith("coverage_") else num(val, 4)]
            )

    # Sample up to 8 evenly spaced leads (always keeping first and last).
    n = len(bt)
    if n <= 8:
        sample = bt
    else:
        idxs = sorted({int(round(i * (n - 1) / 7.0)) for i in range(8)} | {0, n - 1})
        sample = bt.iloc[idxs]

    cols = [
        c
        for c in ("lead", "crps", "crps_skill", "mae", "rmse", "coverage_80", "pit_ks_stat")
        if c in bt.columns
    ]
    tbl_rows = [[row[c] for c in cols] for _, row in sample.iterrows()]
    lines = [
        "Rolling probabilistic backtest (chronos_backtest):",
        "",
        table(["metric", "value"], summary_rows),
        "",
        table(cols, tbl_rows),
    ]
    return "\n".join(lines)


def events_reading(df: pd.DataFrame) -> str:
    """Detected anomalous episodes summary (Chronos conditional or classical)."""
    if df.empty:
        return "Events: 0 anomalous episodes detected."

    total_steps = int(df["n"].sum()) if "n" in df.columns else len(df)
    top = df.head(10)
    chronos_cols = ["start", "end", "n", "direction", "max_surprise", "mean_residual"]
    classic_cols = ["start", "end", "n", "max_score", "mean_score"]
    cols = [c for c in chronos_cols if c in df.columns]
    if "max_surprise" not in df.columns:
        cols = [c for c in classic_cols if c in df.columns]
    if not cols:
        cols = list(df.columns[:6])

    rows = [
        [str(row[c])[:16] if c in ("start", "end") else row[c] for c in cols]
        for _, row in top.iterrows()
    ]
    header_line = f"Detected events: {len(df):,} episode(s) covering {total_steps:,} step(s)"
    if len(df) > len(top):
        header_line += f" (showing top {len(top)})"
    header_line += ":"
    return "\n".join([header_line, "", table(cols, rows)])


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


def met_features_reading(df: pd.DataFrame) -> str:
    """Derived meteorological physics features added to a table."""
    lines = [f"Meteorological physics features: {len(df):,} rows × {df.shape[1]} columns."]
    dates = _dates(df)
    if dates is not None and not df.empty:
        lines.append(f"Dates {dates.min()} to {dates.max()}.")
    present = [
        c for c in _MET_PHYSICS_FEATURES if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not present:
        lines.append("No derived meteorological physics features were added.")
        return "\n".join(lines)
    if df.empty:
        lines.append(f"Derived feature columns (0 rows): {', '.join(present)}.")
        return "\n".join(lines)
    rows = []
    for col in present:
        s = pd.to_numeric(df[col], errors="coerce")
        rows.append([col, int(s.notna().sum()), s.mean(), s.std(), s.min(), s.max()])
    lines += [
        f"Derived features ({len(present)}): {', '.join(present)}.",
        "",
        table(["feature", "non-missing", "mean", "std", "min", "max"], rows),
    ]
    return "\n".join(lines)


def ox_reading(df: pd.DataFrame) -> str:
    """Conserved Ox–NOx photochemical deweathering summary."""
    species_rows: list[list[Any]] = []
    for sp in ("O3", "NO2", "Ox", "NOx", "NO"):
        obs_col, norm_col = f"{sp}_observed", f"{sp}_normalised"
        if obs_col in df.columns and norm_col in df.columns:
            obs = pd.to_numeric(df[obs_col], errors="coerce")
            norm = pd.to_numeric(df[norm_col], errors="coerce")
            species_rows.append([sp, obs.mean(), norm.mean(), (obs - norm).mean()])
    if not species_rows:
        raise ValueError(
            "expected Ox–NOx species columns (e.g. O3_observed, O3_normalised), "
            f"found {', '.join(map(str, df.columns))}"
        )
    lines = [f"Conserved Ox–NOx deweathering: {len(df):,} rows."]
    dates = _dates(df)
    if dates is not None and not df.empty:
        lines[0] = (
            f"Conserved Ox–NOx deweathering: {len(df):,} rows, {dates.min()} to {dates.max()}."
        )
    if df.empty:
        return "\n".join(lines)
    lines += [
        "",
        table(["species", "mean observed", "mean normalised", "mean (obs - norm)"], species_rows),
    ]
    extras: list[str] = []
    if "O3_titration_effect" in df.columns:
        tit = pd.to_numeric(df["O3_titration_effect"], errors="coerce")
        extras.append(f"mean O3 titration effect {num(tit.mean())} (std {num(tit.std())})")
    if "f_no2_normalised" in df.columns:
        fno2 = pd.to_numeric(df["f_no2_normalised"], errors="coerce")
        extras.append(f"mean normalised f_NO2 {num(fno2.mean())}")
    if extras:
        lines += ["", "; ".join(extras) + "."]
    return "\n".join(lines)


def regime_reading(df: pd.DataFrame) -> str:
    """Precursor-conditioned regime deweathering summary."""
    if df.empty:
        return f"Regime-conditioned deweathering: 0 rows × {df.shape[1]} columns."
    text = normalised_reading(df)
    extras: list[str] = []
    if "normalised_unconditioned" in df.columns:
        uncond = pd.to_numeric(df["normalised_unconditioned"], errors="coerce")
        extras.append(f"mean unconditioned normalised {num(uncond.mean())}")
    if "precursor_regime_effect" in df.columns:
        eff = pd.to_numeric(df["precursor_regime_effect"], errors="coerce")
        extras.append(f"precursor regime effect: mean {num(eff.mean())}, std {num(eff.std())}")
    if extras:
        return text + "\n" + "; ".join(extras) + "."
    return text


def shapley_interactions_reading(df: pd.DataFrame) -> str:
    """Grabisch–Roubens Shapley main effects and pairwise interactions summary."""
    if not {"term", "kind"} <= set(df.columns):
        return decomposition_reading(df)
    if df.empty:
        return "Shapley interactions: 0 terms (no meteorological players)."
    n_main = int((df["kind"] == "main").sum())
    n_inter = int((df["kind"] == "interaction").sum())
    cols = [c for c in ("term", "kind", "mean", "std", "mean_abs", "max_abs") if c in df.columns]
    top = df.head(25)
    rows = [[row[c] for c in cols] for _, row in top.iterrows()]
    header = f"Shapley interactions: {n_main} main effect(s), {n_inter} pairwise interaction(s)"
    if len(df) > len(top):
        header += f" (showing top {len(top)})"
    header += ":"
    return "\n".join([header, "", table(cols, rows)])


def benchmark_reading(
    df: pd.DataFrame,
    metadata: dict[str, Any] | None = None,
    scores: dict[str, Any] | None = None,
) -> str:
    """Synthetic benchmark table (with optional metadata and evaluation scores)."""
    lines = []
    if metadata:
        meta_rows = [[k, metadata[k]] for k in metadata]
        lines += ["Synthetic benchmark:", "", table(["setting", "value"], meta_rows), ""]
    if scores:
        score_rows = [[k, scores[k]] for k in scores]
        lines += ["Benchmark evaluation scores:", "", table(["metric", "value"], score_rows), ""]
    lines.append(data_reading(df, name="benchmark.csv"))
    return "\n".join(lines)


def inversion_reading(
    summary: dict[str, Any],
    site_metrics: pd.DataFrame | None = None,
    regions: pd.DataFrame | None = None,
) -> str:
    """Joint multi-receptor footprint inversion summary."""
    rows: list[list[Any]] = []
    for key in ("n_obs", "alpha", "spatial_alpha", "r2", "rmse"):
        if key in summary:
            rows.append([key, summary[key]])
    intercepts = summary.get("intercepts")
    if isinstance(intercepts, dict) and intercepts:
        rows.append(["sites", len(intercepts)])
        rows.append(
            [
                "intercepts",
                ", ".join(f"{k}={num(v)}" for k, v in intercepts.items()),
            ]
        )
    if regions is not None and not regions.empty:
        rows.append(["regions", len(regions)])
    lines = [
        "Multi-site footprint inversion (invert_multisite_footprints):",
        "",
        table(["", "value"], rows),
    ]
    if site_metrics is not None and not site_metrics.empty:
        cols = list(site_metrics.columns[:8])
        sm_rows = [[row[c] for c in cols] for _, row in site_metrics.head(20).iterrows()]
        lines += ["", "Site metrics:", "", table(cols, sm_rows)]
    return "\n".join(lines)
