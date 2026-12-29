"""Self-contained HTML and Markdown report generation from a :class:`NormetRun`."""

from __future__ import annotations

import base64
import datetime as _dt
import html
import io
import json
import re as _re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..core._i18n_zh_data import _REPORT_ZH as _REPORT_ZH
from ..utils.logging import get_logger
from ..utils.provenance import NormetRun
from ..viz import style as S
from ..viz.style import styled

log = get_logger(__name__)

__all__ = ["generate_html", "report_to_markdown"]

_IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
_KV_KEYS = (
    "kind",
    "normet_version",
    "python_version",
    "platform",
    "host",
    "user",
    "timestamp",
    "seed",
    "data_hash",
    "config_hash",
)
_TEMPLATE = (
    '<!doctype html>\n<html lang="{lang}"><head>\n<meta charset="utf-8">\n<title>{title}</title>\n<style>\n'
    "  body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 1100px; margin: 2rem auto; padding: 0 1rem; color: #222; }}\n"
    "  h1, h2 {{ border-bottom: 1px solid #ddd; padding-bottom: .3rem; }} h1 {{ font-size: 1.6rem; }} h2 {{ font-size: 1.2rem; margin-top: 2.2rem; }}\n"
    "  .kv {{ display: grid; grid-template-columns: 12rem 1fr; gap: .25rem 1rem; font-size: .9rem; }}\n"
    "  .kv dt {{ color: #888; }} .kv dd {{ margin: 0; font-family: ui-monospace, monospace; }}\n"
    "  pre.nm-meta {{ background: #f7f7f8; padding: .8rem; border-radius: 4px; overflow-x: auto; font-size: .8rem; line-height: 1.4; }}\n"
    "  table.nm-tbl {{ border-collapse: collapse; font-size: .85rem; }} table.nm-tbl th, table.nm-tbl td {{ padding: .25rem .6rem; text-align: right; }}\n"
    "  table.nm-tbl th {{ background: #f0f0f2; border-bottom: 1px solid #ccc; }} table.nm-tbl tr:nth-child(even) {{ background: #fafafa; }}\n"
    "  img.nm-plot {{ max-width: 100%; border: 1px solid #eee; padding: 6px; background: white; margin-top: .6rem; }}\n"
    "  footer {{ margin-top: 3rem; color: #888; font-size: .8rem; border-top: 1px solid #eee; padding-top: .6rem; }}\n"
    '</style>\n</head><body>\n\n<h1>{title}</h1>\n<dl class="kv">\n{kv_rows}\n</dl>\n\n'
    "{scale_block}\n<h2>{h_plot}</h2>\n{plot_block}\n\n<h2>{h_preview}</h2>\n{table_block}\n\n"
    "<h2>{h_provenance}</h2>\n{meta_block}\n\n{model_block}\n\n<footer>\n{footer}\n</footer>\n\n</body></html>\n"
)


def _fig_to_b64(fig: Any) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _image_to_b64(path: str | Path) -> tuple[str, str]:
    file_path = Path(path)
    mime = _IMAGE_MIME.get(file_path.suffix.lower())
    if mime is None:
        raise ValueError(
            f"cannot embed {file_path.name!r}: use one of " + ", ".join(sorted(_IMAGE_MIME))
        )
    return (
        f"data:{mime};base64,{base64.b64encode(file_path.read_bytes()).decode('ascii')}",
        file_path.name,
    )


def _fmt_meta(val: Any) -> str:
    if val is None or val == "":
        return "—"
    if isinstance(val, bool | np.bool_):
        return str(bool(val))
    if isinstance(val, int | np.integer):
        return str(int(val))
    if isinstance(val, float | np.floating):
        v = float(val)
        return "—" if not np.isfinite(v) else f"{v:.4g}"
    return str(val)


def _normalise_df_head(df: pd.DataFrame, *, max_rows: int = 12) -> pd.DataFrame:
    head = df.head(max_rows)
    return head.astype(object).where(head.notna(), "—")


def _df_table(df: Any, *, max_rows: int = 12) -> str:
    if not isinstance(df, pd.DataFrame):
        return f"<pre>{html.escape(repr(df))}</pre>"
    if df.empty:
        return "<p><em>(empty)</em></p>"
    return _normalise_df_head(df, max_rows=max_rows).to_html(
        classes="nm-tbl", border=0, na_rep="—", float_format=lambda x: f"{x:.4g}"
    )


def _json_or_repr(obj: Any) -> tuple[str, str]:
    try:
        return "json", json.dumps(obj, indent=2, sort_keys=True, default=repr)
    except Exception:
        return "text", repr(obj)


def _json_pre(obj: Any) -> str:
    return f"<pre class='nm-meta'>{html.escape(_json_or_repr(obj)[1])}</pre>"


@styled
def _auto_plot(run: NormetRun) -> Any:
    """Pick a sensible default plot for the run kind, or return ``None``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kind = (run.metadata.get("kind") or "").lower()
    res = run.result
    if not isinstance(res, pd.DataFrame) or res.empty:
        return None
    cols = set(res.columns)
    fig = None
    try:
        if {"observed", "normalised"} <= cols:
            from ..viz.plotting import normalise_plot

            q_cols = [
                c for c in res.columns if c.startswith("q") and c[1:].replace(".", "", 1).isdigit()
            ]
            ci_low = ci_high = None
            if len(q_cols) >= 2:
                try:
                    qs = sorted(q_cols, key=lambda x: float(x[1:]))
                    ci_low, ci_high = qs[0], qs[-1]
                except ValueError:
                    pass
            fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
            normalise_plot(
                res,
                observed_col="observed",
                normalised_col="normalised",
                ci_low=ci_low,
                ci_high=ci_high,
                title=kind or "normalised series",
                ylabel="value",
                ax=ax,
            )
        elif {"observed", "synthetic", "effect"} <= cols:
            cutoff = run.metadata.get("config", {}).get("cutoff_date") if run.metadata else None
            if cutoff:
                if "synthetic_low" in cols:
                    from ..viz.plotting import plot_bayesian_scm

                    fig = plot_bayesian_scm(
                        res, cutoff_date=str(cutoff), title=kind or "Bayesian SCM"
                    )
                else:
                    from ..viz.plotting import scm_dashboard

                    fig = scm_dashboard(res, cutoff_date=str(cutoff), title=kind or "SCM")
        elif {"observed", "imputed", "is_imputed"} <= cols:
            from ..viz.plotting import plot_imputation

            fig = plot_imputation(res, title=kind or "imputation")
        elif {"variable", "value", "pdp_mean"} <= cols:
            from ..viz.plotting import pdp_grid

            fig = pdp_grid(res, title=kind or "partial dependence")
        elif {"lead", "crps"} <= cols:
            bt = res.sort_values("lead")
            fig, ax = plt.subplots(figsize=(7.5, 3.0), layout="constrained")
            ax.plot(
                bt["lead"], bt["crps"], color=S.COMPONENT, lw=1.4, marker="o", ms=3, label="CRPS"
            )
            if "mae" in bt.columns:
                ax.plot(bt["lead"], bt["mae"], color=S.OBSERVED, lw=1.1, ls="--", label="MAE")
            ax.set_xlabel("Lead step")
            ax.set_ylabel("Score")
            ax.set_title(kind or "Chronos backtest by lead")
            S.grid(ax)
            S.legend(ax, loc="best")
        elif "observed" in cols and len(cols - {"observed", "model_pred", "residual", "base"}) >= 2:
            from ..viz.plotting import decomposition_stack

            fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
            decomposition_stack(res, ax=ax, title=kind or "decomposition")
        elif {"fold", "RMSE"} <= cols or {"fold", "r"} <= cols:
            metric = "RMSE" if "RMSE" in cols else "r"
            fig, ax = plt.subplots(figsize=(6, 2.8), layout="constrained")
            ax.bar(res["fold"], res[metric], color=S.COMPONENT, width=0.6)
            ax.set_xlabel("fold")
            ax.set_ylabel(metric)
            ax.set_title("Walk-forward CV scores")
            S.grid(ax, axis="y")
    except Exception as e:
        log.debug("auto_plot failed: %s", e)
        if fig is not None:
            plt.close(fig)
        return None
    return fig


def _say(text: str, lang: str, **values: Any) -> str:
    filled = (
        _re.sub(
            r"\{(\w+)(:[^}]*)?\}",
            lambda m: (
                format(values[m.group(1)], m.group(2).lstrip(":"))
                if m.group(2)
                else str(values[m.group(1)])
            ),
            text,
        )
        if values
        else text
    )
    from ..core.i18n import translate

    out = translate(filled, lang)
    return out if out is not None else filled


def translate_figure(fig: Any, lang: str) -> None:
    """Translate ``fig`` texts into ``lang`` via :func:`normet.core.i18n.localize_figure`."""
    if lang == "en" or fig is None:
        return
    from ..core.i18n import localize_figure

    localize_figure(fig, lang)


def _low_value_share(result: Any) -> float | None:
    if isinstance(result, pd.DataFrame) and "observed" in result.columns:
        obs = pd.to_numeric(result["observed"], errors="coerce").dropna()
        if len(obs):
            return float((obs < 1.0).mean())
    return None


def _log_scale_note(run: NormetRun, lang: str) -> str:
    meta = run.metadata or {}
    cfg = meta.get("config")
    if not (cfg.get("log_transform") if isinstance(cfg, dict) else meta.get("log_transform")):
        return ""
    text = _say(
        "Log-scale fit: the model was fitted on log1p(value) and every column of "
        "the result is back-transformed through expm1, so the numbers below are "
        "in the original units (and non-negative by construction).",
        lang,
    )
    share = _low_value_share(run.result)
    if share is not None:
        text += _say(
            " {share:.0%} of the observations sit below 1 in the original units — "
            "the low-concentration tail where a linear fit spends most of its "
            "error budget on the high values instead.",
            lang,
            share=share,
        )
    return f'<p class="nm-note">{html.escape(text)}</p>'


def generate_html(
    run: NormetRun,
    out_path: str | Path,
    *,
    title: str | None = None,
    extra_plots: list | None = None,
    extra_images: list | None = None,
    lang: str = "en",
) -> Path:
    """Render a self-contained single-file HTML report for a :class:`NormetRun`."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(run.metadata or {})
    title = title or _say("normet report — {kind}", lang, kind=meta.get("kind", "run"))
    kv_rows = "\n".join(
        f"<dt>{html.escape(_say(k, lang))}</dt><dd>{html.escape(_fmt_meta(meta.get(k)))}</dd>"
        for k in _KV_KEYS
    )

    plot_parts: list[str] = []
    fig = _auto_plot(run)
    if fig is not None:
        translate_figure(fig, lang)
        try:
            plot_parts.append(f'<img class="nm-plot" src="{_fig_to_b64(fig)}" alt="auto plot">')
        finally:
            import matplotlib.pyplot as plt

            plt.close(fig)
    for extra in extra_plots or []:
        try:
            plot_parts.append(f'<img class="nm-plot" src="{_fig_to_b64(extra)}" alt="user plot">')
        except Exception as e:
            log.warning("extra plot serialisation failed: %s", e)
    for image in extra_images or []:
        try:
            src, alt = _image_to_b64(image)
            plot_parts.append(f'<img class="nm-plot" src="{src}" alt="{html.escape(alt)}">')
        except Exception as e:
            log.warning("extra image serialisation failed: %s", e)
    no_plot = html.escape(_say("No plot available.", lang))
    plot_block = "\n".join(plot_parts) or f"<p><em>{no_plot}</em></p>"

    table_block = _df_table(run.result)
    model_block = ""
    if run.model is not None:
        m_title, m_type, m_back = _say("Model", lang), _say("type", lang), _say("backend", lang)
        m_cls = html.escape(type(run.model).__name__)
        m_be = html.escape(_fmt_meta(getattr(run.model, "backend", None)))
        model_block = f'\n<h2>{m_title}</h2>\n<dl class="kv">\n  <dt>{m_type}</dt><dd>{m_cls}</dd>\n  <dt>{m_back}</dt><dd>{m_be}</dd>\n</dl>\n'

    body = _TEMPLATE.format(
        title=html.escape(title),
        kv_rows=kv_rows,
        scale_block=_log_scale_note(run, lang),
        plot_block=plot_block,
        table_block=table_block,
        meta_block=_json_pre(meta),
        model_block=model_block,
        lang="zh-CN" if lang == "zh" else "en",
        h_plot=_say("Plot", lang),
        h_preview=_say("Result preview", lang),
        h_provenance=_say("Provenance", lang),
        footer=_say(
            "Generated by normet on {at}.",
            lang,
            at=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        ),
    )
    from ..core.i18n import localize_html

    sentinel = "<!--nm-table-->"
    body = localize_html(body.replace(table_block, sentinel) if table_block else body, lang)
    body = body.replace(sentinel, table_block) if table_block else body
    out_path.write_text(body, encoding="utf-8")
    log.info("HTML report → %s (%.1f KB)", out_path, out_path.stat().st_size / 1024)
    return out_path


def _fmt_md_cell(val: Any) -> str:
    if isinstance(val, bool | np.bool_):
        return str(bool(val))
    if isinstance(val, int | np.integer):
        return str(int(val))
    if isinstance(val, float | np.floating):
        v = float(val)
        return "—" if not np.isfinite(v) else f"{v:.4g}"
    return str(val).replace("|", "\\|").replace("\n", " ")


def _df_markdown(df: pd.DataFrame, *, max_rows: int = 12) -> str:
    head = _normalise_df_head(df, max_rows=max_rows)
    formatted = head.apply(lambda col: col.map(_fmt_md_cell))
    try:
        return formatted.to_markdown()
    except Exception as e:
        log.debug("to_markdown() failed (is 'tabulate' installed?); building table manually: %s", e)
    cols = [str(c) for c in formatted.columns]
    is_dt = isinstance(formatted.index, pd.DatetimeIndex)
    header = (["date"] + cols) if is_dt else cols
    rows = [
        ([str(idx)] if is_dt else []) + [str(v) for v in row] for idx, row in formatted.iterrows()
    ]
    return "\n".join(
        ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
        + ["| " + " | ".join(r) + " |" for r in rows]
    )


def _render_md_leaf(val: Any, max_rows: int) -> list[str]:
    if isinstance(val, pd.DataFrame):
        return ["*(empty)*"] if val.empty else [_df_markdown(val, max_rows=max_rows)]
    if isinstance(val, pd.Series):
        if val.empty:
            return ["*(empty)*"]
        return [
            _df_markdown(
                val.to_frame(name=val.name if val.name is not None else "value"), max_rows=max_rows
            )
        ]
    if isinstance(val, dict | list | tuple | set):
        lang_tag, text = _json_or_repr(val)
        return [f"```{lang_tag}", text, "```"]
    return ["```text", repr(val), "```"]


def _result_markdown(result: Any, *, max_rows: int = 12) -> list[str]:
    if result is None:
        return ["*(empty)*"]
    if isinstance(result, dict):
        if not result:
            return ["*(empty)*"]
        lines: list[str] = []
        in_bullets = False
        for key, val in result.items():
            if val is None or isinstance(val, str | int | float | bool | np.number | np.bool_):
                lines.append(f"- **{key}**: `{_fmt_meta(val)}`")
                in_bullets = True
                continue
            if in_bullets:
                lines.append("")
                in_bullets = False
            lines.extend([f"### {key}", "", *_render_md_leaf(val, max_rows), ""])
        if lines and lines[-1] == "":
            lines.pop()
        return lines
    return _render_md_leaf(result, max_rows)


def report_to_markdown(run: NormetRun, out_path: str | Path, *, title: str | None = None) -> Path:
    """Render a single-file plain-text Markdown report for a :class:`NormetRun`."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(run.metadata or {})
    title = title or f"normet report — {meta.get('kind', 'run')}"
    lines = [
        f"# {title}",
        "",
        *(f"- **{k}**: `{_fmt_meta(meta.get(k))}`" for k in _KV_KEYS),
        "",
        "## Result Preview",
        "",
        *_result_markdown(run.result),
        "",
    ]
    if run.model is not None:
        be = _fmt_meta(getattr(run.model, "backend", None))
        lines.extend(
            [
                "## Model Summary",
                "",
                f"- **type**: `{type(run.model).__name__}`",
                f"- **backend**: `{be}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Full Provenance Metadata",
            "",
            "```json",
            _json_or_repr(meta)[1],
            "```",
            "",
            f"Generated by normet on {_dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')}.",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("Markdown report → %s (%.1f KB)", out_path, out_path.stat().st_size / 1024)
    return out_path
