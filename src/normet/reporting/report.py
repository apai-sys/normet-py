# src/normet/report.py
"""
One-command HTML report generation from a :class:`NormetRun`.

Output is a single self-contained HTML file with embedded base64-encoded
PNG plots, full provenance metadata, model summary, and result preview.
No browser-side JS, no external CDN dependencies.
"""

from __future__ import annotations

import base64
import datetime as _dt
import html
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..utils.logging import get_logger
from ..utils.provenance import NormetRun
from ..viz import style as S
from ..viz.style import styled

log = get_logger(__name__)

__all__ = ["generate_html", "report_to_markdown"]


def _fig_to_b64(fig: Any) -> str:
    """Serialise a matplotlib Figure to an inline data URI."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode("ascii")


_IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


def _image_to_b64(path: str | Path) -> tuple[str, str]:
    """Serialise an image file to an inline data URI and its alt text.

    The figures laid out for print are files, not live matplotlib objects, so
    a report embedding them needs the file itself. Only browser-displayable
    formats are accepted: a PDF or TIFF would be a link at best and a broken
    image at worst, so an unsupported suffix raises rather than embedding
    bytes no browser renders. The alt text is the file name.
    """
    file_path = Path(path)
    mime = _IMAGE_MIME.get(file_path.suffix.lower())
    if mime is None:
        raise ValueError(
            f"cannot embed {file_path.name!r}: use one of " + ", ".join(sorted(_IMAGE_MIME))
        )
    encoded = base64.b64encode(file_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}", file_path.name


def _fmt_meta(val: Any) -> str:
    """Render a metadata scalar, normalising missing/empty values to '—'."""
    if val is None or val == "":
        return "—"
    if isinstance(val, float | np.floating) and np.isnan(val):
        return "—"
    return str(val)


def _normalise_df_head(df: pd.DataFrame, *, max_rows: int = 12) -> pd.DataFrame:
    """Slice up to ``max_rows`` and normalise all missing values to '—'."""
    head = df.head(max_rows)
    return head.astype(object).where(head.notna(), "—")


def _df_table(df: Any, *, max_rows: int = 12) -> str:
    """Render a small HTML table for the head of a DataFrame."""
    if not isinstance(df, pd.DataFrame):
        return f"<pre>{html.escape(repr(df))}</pre>"
    if df.empty:
        return "<p><em>(empty)</em></p>"
    head = _normalise_df_head(df, max_rows=max_rows)
    return head.to_html(classes="nm-tbl", border=0, na_rep="—", float_format=lambda x: f"{x:.4g}")


def _json_pre(obj: Any) -> str:
    """Pretty-print a metadata dict."""
    try:
        s = json.dumps(obj, indent=2, sort_keys=True, default=repr)
    except Exception:
        s = repr(obj)
    return f"<pre class='nm-meta'>{html.escape(s)}</pre>"


@styled
def _auto_plot(run: NormetRun) -> Any:
    """Pick a sensible default plot for the run kind. Returns the figure (or None)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kind = (run.metadata.get("kind") or "").lower()
    res = run.result

    if not isinstance(res, pd.DataFrame) or res.empty:
        return None

    fig = None
    try:
        # do_all / normalise → observed vs normalised
        if {"observed", "normalised"} <= set(res.columns):
            from ..viz.plotting import normalise_plot

            ci_low = None
            ci_high = None
            # Find any quantiles or uncertainty columns
            q_cols = [
                c for c in res.columns if c.startswith("q") and c[1:].replace(".", "", 1).isdigit()
            ]
            if len(q_cols) >= 2:
                try:
                    q_cols_sorted = sorted(q_cols, key=lambda x: float(x[1:]))
                    ci_low = q_cols_sorted[0]
                    ci_high = q_cols_sorted[-1]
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

        # SCM-like
        elif {"observed", "synthetic", "effect"} <= set(res.columns):
            cutoff = run.metadata.get("config", {}).get("cutoff_date") if run.metadata else None
            if cutoff:
                if "synthetic_low" in res.columns:
                    from ..viz.plotting import plot_bayesian_scm

                    fig = plot_bayesian_scm(
                        res, cutoff_date=str(cutoff), title=kind or "Bayesian SCM"
                    )
                else:
                    from ..viz.plotting import scm_dashboard

                    fig = scm_dashboard(res, cutoff_date=str(cutoff), title=kind or "SCM")

        # Imputation (check before broad decomposition match on `observed`)
        elif {"observed", "imputed", "is_imputed"} <= set(res.columns):
            from ..viz.plotting import plot_imputation

            fig = plot_imputation(res, title=kind or "imputation")

        # Partial dependence
        elif {"variable", "value", "pdp_mean"} <= set(res.columns):
            from ..viz.plotting import pdp_grid

            fig = pdp_grid(res, title=kind or "partial dependence")

        # Rolling probabilistic backtest profile by lead
        elif {"lead", "crps"} <= set(res.columns):
            bt = res.sort_values("lead")
            fig, ax = plt.subplots(figsize=(7.5, 3.0), layout="constrained")
            ax.plot(
                bt["lead"], bt["crps"], color=S.COMPONENT, lw=1.4, marker="o", ms=3, label="CRPS"
            )
            if "mae" in bt.columns:
                ax.plot(bt["lead"], bt["mae"], color=S.OBSERVED, lw=1.1, ls="--", label="MAE")
            ax.set_xlabel("Lead step")
            ax.set_ylabel("Score")
            ax.set_title(kind or "Chronos-2 backtest by lead")
            S.grid(ax)
            S.legend(ax, loc="best")

        # decomposition (has many feature columns + observed)
        elif (
            "observed" in res.columns
            and len(
                [c for c in res.columns if c not in {"observed", "model_pred", "residual", "base"}]
            )
            >= 2
        ):
            from ..viz.plotting import decomposition_stack

            fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
            decomposition_stack(res, ax=ax, title=kind or "decomposition")

        # CV scores
        elif {"fold", "RMSE"}.issubset(res.columns) or {"fold", "r"}.issubset(res.columns):
            metric = "RMSE" if "RMSE" in res.columns else "r"
            fig, ax = plt.subplots(figsize=(6, 2.8), layout="constrained")
            ax.bar(res["fold"], res[metric], color=S.COMPONENT, width=0.6)
            ax.set_xlabel("fold")
            ax.set_ylabel(metric)
            ax.set_title("Walk-forward CV scores")
            S.grid(ax, axis="y")
    except Exception as e:
        log.debug("auto_plot failed: %s", e)
        # The figure was created before the call that raised, so nothing else
        # holds a reference to it and pyplot's registry would keep it alive for
        # the life of the process.
        if fig is not None:
            plt.close(fig)
        return None

    return fig


#: The report's own words in Chinese (lang="zh"); the figure's are the window's
#: catalogue's (normet.gui.ui_zh), read without Qt.
_REPORT_ZH = {
    "Plot": "图",
    "Result preview": "结果预览",
    "Provenance": "溯源信息",
    "Model": "模型",
    "No plot available.": "没有可用的图。",
    "Generated by normet on {s0}.": "由 normet 于 {s0} 生成。",
    "normet report — {s0}": "normet 报告——{s0}",
    "kind": "类型",
    "normet_version": "normet 版本",
    "python_version": "Python 版本",
    "platform": "平台",
    "host": "主机",
    "user": "用户",
    "timestamp": "时间",
    "seed": "随机种子",
    "data_hash": "数据哈希",
    "config_hash": "配置哈希",
    "type": "类型",
    "backend": "后端",
    "scale": "尺度",
    "Log-scale fit: the model was fitted on log1p(value) and every column of the result is back-transformed through expm1, so the numbers below are in the original units (and non-negative by construction).": "对数尺度拟合：模型在 log1p(value) 上训练，结果的每一列都经 expm1 反变换回原单位（按构造非负）。",
    " {share:.0%} of the observations sit below 1 in the original units — the low-concentration tail where a linear fit spends most of its error budget on the high values instead.": " 原单位下有 {share:.0%} 的观测低于 1——正是对数尺度所针对的低浓度尾部，线性拟合的误差预算大多花在了高值上。",
}


def _say(text: str, lang: str, **values: Any) -> str:
    """One of the report's own texts in ``lang``, its ``{name}`` filled from ``values``.

    Read through the catalogue engine (normet.core.i18n): the report's words are templates
    there (``{n0}``/``{s0}`` for the values), so a text with numbers in it matches its
    template rather than needing its exact string in ``_REPORT_ZH``."""
    if values:
        # The values go in as their text: the catalogue's template matches the text, and
        # a value's own words (a kind's name) are translated where they stand. A mark's
        # format spec ({share:.0%}) is spent on the value here.
        import re as _re

        def _fill(m: _re.Match[str]) -> str:
            spec = m.group(2) or ""
            if spec:
                return format(values[m.group(1)], spec.lstrip(":"))
            return str(values[m.group(1)])

        filled = _re.sub(r"\{(\w+)(:[^}]*)?\}", _fill, text)
    else:
        filled = text
    from ..core.i18n import translate

    out = translate(filled, lang)
    return out if out is not None else filled


def translate_figure(fig: Any, lang: str) -> None:
    """``fig``'s texts in ``lang`` -- titles, labels, legends and the date axis' words --
    as the window writes them (normet.gui.ui_zh, through the catalogue engine), with a
    face that has the language's characters; a formula in a translated text is written
    out in sub- and superscripts, as mathtext has no Chinese. A text with no
    translation, and a figure where the machine has no such face, stay English."""
    if lang == "en" or fig is None:
        return
    from ..core.i18n import localize_figure

    localize_figure(fig, lang)


_TEMPLATE = """<!doctype html>
<html lang="{lang}"><head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 1100px;
          margin: 2rem auto; padding: 0 1rem; color: #222; }}
  h1, h2 {{ border-bottom: 1px solid #ddd; padding-bottom: .3rem; }}
  h1 {{ font-size: 1.6rem; }}
  h2 {{ font-size: 1.2rem; margin-top: 2.2rem; }}
  .kv {{ display: grid; grid-template-columns: 12rem 1fr; gap: .25rem 1rem;
         font-size: .9rem; }}
  .kv dt {{ color: #888; }}
  .kv dd {{ margin: 0; font-family: ui-monospace, monospace; }}
  pre.nm-meta {{ background: #f7f7f8; padding: .8rem; border-radius: 4px;
                  overflow-x: auto; font-size: .8rem; line-height: 1.4; }}
  table.nm-tbl {{ border-collapse: collapse; font-size: .85rem; }}
  table.nm-tbl th, table.nm-tbl td {{ padding: .25rem .6rem; text-align: right; }}
  table.nm-tbl th {{ background: #f0f0f2; border-bottom: 1px solid #ccc; }}
  table.nm-tbl tr:nth-child(even) {{ background: #fafafa; }}
  img.nm-plot {{ max-width: 100%; border: 1px solid #eee; padding: 6px;
                  background: white; margin-top: .6rem; }}
  footer {{ margin-top: 3rem; color: #888; font-size: .8rem;
            border-top: 1px solid #eee; padding-top: .6rem; }}
</style>
</head><body>

<h1>{title}</h1>
<dl class="kv">
{kv_rows}
</dl>

{scale_block}
<h2>{h_plot}</h2>
{plot_block}

<h2>{h_preview}</h2>
{table_block}

<h2>{h_provenance}</h2>
{meta_block}

{model_block}

<footer>
{footer}
</footer>

</body></html>
"""


def _low_value_share(result: Any) -> float | None:
    """The share of the run's observed series below 1 in the original units.

    That population is what the log scale is for: below 1, ``expm1`` is nearly
    linear, so a log fit's relative accuracy is exactly what a linear fit's
    absolute error budget would otherwise spend on the high values instead.
    None when the result carries no usable ``observed`` column.
    """
    if isinstance(result, pd.DataFrame) and "observed" in result.columns:
        obs = pd.to_numeric(result["observed"], errors="coerce")
        obs = obs[pd.notna(obs)]
        if len(obs):
            return float((obs < 1.0).mean())
    return None


def _log_scale_note(run: NormetRun, lang: str) -> str:
    """A paragraph saying the run was fitted on the log scale and back-transformed.

    The flag rides in the run's provenance -- ``metadata["config"]["log_transform"]``
    when the caller recorded its config, or ``metadata["log_transform"]`` -- and
    the note adds the share of low observations the scale exists for, when the
    result carries an observed column. Empty string when the flag is off, so a
    linear run's report is byte-for-byte what it was before.
    """
    meta = run.metadata or {}
    cfg = meta.get("config")
    flag = cfg.get("log_transform") if isinstance(cfg, dict) else meta.get("log_transform")
    if not flag:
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
    """
    Render a single-file HTML report for a :class:`NormetRun`.

    Parameters
    ----------
    run : NormetRun
        Output of :func:`make_run` (or loaded via :func:`load_run`).
    out_path : str | Path
        Destination HTML file. Parent directory is created if missing.
    title : str, optional
        Report title. Defaults to ``"normet run report — {kind}"``.
    extra_plots : list of matplotlib.figure.Figure, optional
        Additional figures to embed below the auto-generated plot.
    extra_images : list of str or pathlib.Path, optional
        Image files (PNG, JPEG, SVG, GIF, WebP) to embed below the extra
        plots, in order: typically figures laid out for print with
        :func:`normet.viz.figstyle.save_for_print`. A file whose bytes a
        browser cannot show (PDF, TIFF) is skipped with a warning rather
        than breaking the report.
    lang : {"en", "zh"}, default "en"
        The report's language: its headings, labels and its figure's texts. Data's own
        words (column names, file names, the provenance record) stay as they are.

    Returns
    -------
    pathlib.Path
        Path to the written HTML file.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = dict(run.metadata or {})
    kind = meta.get("kind", "run")
    title = title or _say("normet report — {kind}", lang, kind=kind)

    # KV header
    kv_keys = [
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
    ]
    kv_rows = "\n".join(
        f"<dt>{html.escape(_say(k, lang))}</dt><dd>{html.escape(_fmt_meta(meta.get(k)))}</dd>"
        for k in kv_keys
    )

    # Plot
    fig = _auto_plot(run)
    plot_block_parts = []
    if fig is not None:
        translate_figure(fig, lang)
        try:
            plot_block_parts.append(
                f'<img class="nm-plot" src="{_fig_to_b64(fig)}" alt="auto plot">'
            )
        finally:
            # This figure was made here and has served its purpose as a PNG.
            # pyplot keeps every figure it creates alive until closed, so a
            # report generated per site in a loop otherwise accumulates them
            # all. Figures passed in through extra_plots belong to the caller
            # and are deliberately left alone.
            import matplotlib.pyplot as plt

            plt.close(fig)
    for extra in extra_plots or []:
        try:
            plot_block_parts.append(
                f'<img class="nm-plot" src="{_fig_to_b64(extra)}" alt="user plot">'
            )
        except Exception as e:
            log.warning("extra plot serialisation failed: %s", e)
    for image in extra_images or []:
        try:
            src, alt = _image_to_b64(image)
            plot_block_parts.append(f'<img class="nm-plot" src="{src}" alt="{html.escape(alt)}">')
        except Exception as e:
            log.warning("extra image serialisation failed: %s", e)
    plot_block = "\n".join(plot_block_parts) or (
        f"<p><em>{html.escape(_say('No plot available.', lang))}</em></p>"
    )

    # Table preview
    table_block = _df_table(run.result)

    # Provenance
    meta_block = _json_pre(meta)

    # Model summary
    model_block = ""
    if run.model is not None:
        model_block = f"""
<h2>{_say("Model", lang)}</h2>
<dl class="kv">
  <dt>{_say("type", lang)}</dt><dd>{html.escape(type(run.model).__name__)}</dd>
  <dt>{_say("backend", lang)}</dt><dd>{html.escape(_fmt_meta(getattr(run.model, "backend", None)))}</dd>
</dl>
"""

    body = _TEMPLATE.format(
        title=html.escape(title),
        kv_rows=kv_rows,
        scale_block=_log_scale_note(run, lang),
        plot_block=plot_block,
        table_block=table_block,
        meta_block=meta_block,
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
    # The page whole, through the catalogue: what _say did not reach (a word added later)
    # is translated here; code and markup stay. The table's headers are the result's own
    # column names -- data's words, not the report's -- and stay as they are.
    from ..core.i18n import localize_html

    sentinel = "<!--nm-table-->"
    body = body.replace(table_block, sentinel) if table_block else body
    body = localize_html(body, lang)
    body = body.replace(sentinel, table_block) if table_block else body
    out_path.write_text(body, encoding="utf-8")
    log.info("HTML report → %s (%.1f KB)", out_path, out_path.stat().st_size / 1024)
    return out_path


def _fmt_md_cell(val: Any) -> str:
    """Format a single cell for Markdown table output."""
    if isinstance(val, bool | np.bool_):
        return str(val)
    if isinstance(val, int | float | np.number):
        return f"{val:.4g}"
    return str(val).replace("|", "\\|").replace("\n", " ")


def _df_markdown(df: pd.DataFrame, *, max_rows: int = 12) -> str:
    """Render the head of a non-empty DataFrame as a Markdown table."""
    head = _normalise_df_head(df, max_rows=max_rows)
    try:
        return head.to_markdown()
    except Exception as e:
        log.debug("to_markdown() failed (is 'tabulate' installed?); building table manually: %s", e)
    cols = [str(c) for c in head.columns]
    if isinstance(head.index, pd.DatetimeIndex):
        header = ["date"] + cols
        rows = [[str(idx)] + [_fmt_md_cell(v) for v in row] for idx, row in head.iterrows()]
    else:
        header = cols
        rows = [[_fmt_md_cell(v) for v in row] for _, row in head.iterrows()]
    align = ["---"] * len(header)
    tbl_lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    for row_cells in rows:
        tbl_lines.append("| " + " | ".join(row_cells) + " |")
    return "\n".join(tbl_lines)


def _json_or_repr(obj: Any) -> tuple[str, str]:
    """Return (fence_lang, formatted_text) for arbitrary objects."""
    try:
        return "json", json.dumps(obj, indent=2, sort_keys=True, default=repr)
    except Exception:
        return "text", repr(obj)


def _result_markdown(result: Any, *, max_rows: int = 12) -> list[str]:
    """Render ``run.result`` (DataFrame, Series, dict, None, or arbitrary object) to Markdown."""
    if result is None:
        return ["*(empty)*"]
    if isinstance(result, pd.DataFrame):
        return ["*(empty)*"] if result.empty else [_df_markdown(result, max_rows=max_rows)]
    if isinstance(result, pd.Series):
        if result.empty:
            return ["*(empty)*"]
        col = result.name if result.name is not None else "value"
        return [_df_markdown(result.to_frame(name=col), max_rows=max_rows)]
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
            lines.append(f"### {key}")
            lines.append("")
            if isinstance(val, pd.DataFrame):
                lines.append("*(empty)*" if val.empty else _df_markdown(val, max_rows=max_rows))
            elif isinstance(val, pd.Series):
                if val.empty:
                    lines.append("*(empty)*")
                else:
                    col = val.name if val.name is not None else "value"
                    lines.append(_df_markdown(val.to_frame(name=col), max_rows=max_rows))
            elif isinstance(val, dict | list | tuple | set):
                lang_tag, text = _json_or_repr(val)
                lines.extend([f"```{lang_tag}", text, "```"])
            else:
                lines.extend(["```text", repr(val), "```"])
            lines.append("")
        if lines and lines[-1] == "":
            lines.pop()
        return lines
    if isinstance(result, list | tuple):
        lang_tag, text = _json_or_repr(result)
        return [f"```{lang_tag}", text, "```"]
    return ["```text", repr(result), "```"]


def report_to_markdown(
    run: NormetRun,
    out_path: str | Path,
    *,
    title: str | None = None,
) -> Path:
    """
    Render a single-file plain-text Markdown report for a :class:`NormetRun`.

    Parameters
    ----------
    run : NormetRun
        Output of :func:`make_run` (or loaded via :func:`load_run`).
    out_path : str | Path
        Destination Markdown file. Parent directory is created if missing.
    title : str, optional
        Report title. Defaults to ``"normet report — {kind}"``.

    Returns
    -------
    pathlib.Path
        Path to the written Markdown file.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = dict(run.metadata or {})
    kind = meta.get("kind", "run")
    title = title or f"normet report — {kind}"

    lines = []
    lines.append(f"# {title}")
    lines.append("")

    # Metadata overview
    kv_keys = [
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
    ]
    for k in kv_keys:
        lines.append(f"- **{k}**: `{_fmt_meta(meta.get(k))}`")
    lines.append("")

    # Result preview
    lines.append("## Result Preview")
    lines.append("")
    lines.extend(_result_markdown(run.result))
    lines.append("")

    # Model Summary
    if run.model is not None:
        lines.append("## Model Summary")
        lines.append("")
        lines.append(f"- **type**: `{type(run.model).__name__}`")
        lines.append(f"- **backend**: `{_fmt_meta(getattr(run.model, 'backend', None))}`")
        lines.append("")

    # Full Provenance Metadata JSON block
    lines.append("## Full Provenance Metadata")
    lines.append("")
    lines.append("```json")
    try:
        s = json.dumps(meta, indent=2, sort_keys=True, default=repr)
    except Exception:
        s = repr(meta)
    lines.append(s)
    lines.append("```")
    lines.append("")

    lines.append(
        f"Generated by normet on {_dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')}."
    )

    body = "\n".join(lines)
    out_path.write_text(body, encoding="utf-8")
    log.info("Markdown report → %s (%.1f KB)", out_path, out_path.stat().st_size / 1024)
    return out_path
