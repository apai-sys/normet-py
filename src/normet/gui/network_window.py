"""Network Studio: multisite separable world model splitting regional vs. local variance."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from PySide6 import QtCore as Qc
from PySide6 import QtWidgets as Qw

from ._lists import _checked_items, _fill_checklist
from ._widgets import (
    CanvasTab,
    cfg,
    hbox,
    make_btn,
    make_checklist,
    make_combo,
    make_form,
    make_spin,
    vbox,
)
from .workers import TaskRunner

log = logging.getLogger(__name__)
SITE_HINTS = ("site", "station", "id", "unit", "stn")


def network_call(
    df: pd.DataFrame,
    *,
    date_col: str,
    unit_col: str,
    value_col: str,
    met_cols: list[str] | tuple[str, ...],
    n_regional_factors: int = 1,
    n_samples: int = 60,
    seed: int = 7_654_321,
) -> object:
    """Fit MultisiteWorldModel per site and return its regional/local decomposition."""
    from normet.world_model import MultisiteWorldModel, WorldModelConfig

    model = MultisiteWorldModel(
        n_regional_factors=int(n_regional_factors), config=WorldModelConfig(seed=int(seed))
    )
    model.fit(
        df,
        date_col=date_col,
        unit_col=unit_col,
        outcome_col=value_col,
        met_cols=list(met_cols),
        n_samples=int(n_samples),
    )
    return model.decompose()


def site_shares(dec: Any) -> pd.DataFrame:
    """Per-site regional vs. local share of de-weathered variance."""
    regional, local, rows = (
        pd.DataFrame(dec.regional_component),
        pd.DataFrame(dec.local_component),
        [],
    )
    for site in regional.columns:
        plume = regional[site].to_numpy(dtype=float)
        own = local[site].to_numpy(dtype=float) if site in local.columns else plume * 0.0
        ok = np.isfinite(plume) & np.isfinite(own)
        if not bool(ok.any()):
            continue
        vr, vl = float(np.var(plume[ok])), float(np.var(own[ok]))
        total = vr + vl
        rows.append(
            {
                "site": str(site),
                "regional_var": vr,
                "local_var": vl,
                "regional_share": vr / total if total > 0 else float("nan"),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["local_share"] = 1.0 - out["regional_share"]
    return out


def network_figure(dec: Any, shares: pd.DataFrame) -> Any:
    """Three-panel figure: network mean, regional/local variance shares, and shared factors."""
    import matplotlib.pyplot as plt

    observed, deweathered, factors = (
        pd.DataFrame(dec.observed),
        pd.DataFrame(dec.deweathered),
        pd.DataFrame(dec.regional_factors),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9), constrained_layout=True)
    idx = pd.DatetimeIndex(observed.index)
    axes[0].plot(idx, observed.mean(axis=1), color="0.55", lw=0.9, label="observed")
    axes[0].plot(idx, deweathered.mean(axis=1), color="#1f6feb", lw=0.9, label="de-weathered")
    axes[0].set_title("Network mean")
    axes[0].set_ylabel("concentration")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].tick_params(axis="x", labelrotation=20, labelsize=7)
    if not shares.empty:
        y = np.arange(len(shares))
        axes[1].barh(y, shares["regional_share"], color="#1f6feb", label="regional")
        axes[1].barh(
            y, shares["local_share"], left=shares["regional_share"], color="#d29922", label="local"
        )
        axes[1].set_yticks(y)
        axes[1].set_yticklabels(shares["site"], fontsize=7)
        axes[1].set_xlim(0.0, 1.0)
        axes[1].set_xlabel("share of de-weathered variance")
        axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    axes[1].set_title("Regional against local")
    for col in factors.columns:
        axes[2].plot(idx, factors[col], lw=0.9, label=str(col))
    axes[2].set_title("Shared regional factor" + ("s" if factors.shape[1] > 1 else ""))
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].tick_params(axis="x", labelrotation=20, labelsize=7)
    return fig


def network_table(dec: Any, shares: pd.DataFrame) -> tuple[list[str], list[list[str]]]:
    """Summary table of per-site regional shares, loadings, and factor variance ratio."""
    variance, loadings = pd.DataFrame(dec.variance_explained), pd.DataFrame(dec.site_loadings)
    share_of = (
        dict(zip(shares["site"], shares["regional_share"], strict=False)) if len(shares) else {}
    )
    first = loadings.columns[0] if loadings.shape[1] else None
    rows = []
    for site in loadings.index:
        share, loading = (
            share_of.get(str(site)),
            (float(loadings.loc[site, first]) if first is not None else float("nan")),
        )
        rows.append(
            [
                str(site),
                f"{share:.3f}" if share is not None and share == share else "—",
                f"{loading:.3f}" if loading == loading else "—",
            ]
        )
    if not variance.empty and "variance_ratio" in variance.columns:
        rows.append(
            [
                "regional factor 1",
                f"{float(variance['variance_ratio'].iloc[0]):.1%} of the panel",
                "",
            ]
        )
    return ["site", "regional share", "loading"], rows


class NetworkWindow(Qw.QMainWindow):
    """Network Studio window: pooled table in, regional/local split out."""

    def __init__(self, parent: Qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Normet — Network Studio")
        self.resize(1320, 860)
        self.df, self.dec = None, None
        self.runner = cfg(
            TaskRunner(self),
            on={
                "started": lambda name: self.statusBar().showMessage(f"{name}…"),
                "finished": self._task_finished,
            },
        )
        self.tab = CanvasTab("Load a pooled table, map its columns, then run the network.")
        splitter = Qw.QSplitter(Qc.Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_panel())
        splitter.addWidget(vbox((self.tab, 1), margins=(0, 4, 4, 0), wrap=True))
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setCollapsible(0, False)
        splitter.setSizes([330, 980])
        self.setCentralWidget(splitter)

    def _build_panel(self) -> Qw.QWidget:
        t_box = Qw.QGroupBox("Table")
        self.path_edit = cfg(
            Qw.QLineEdit(),
            placeholder_text="a pooled CSV/XLSX: one row per site and timestamp",
            read_only=True,
        )
        self.load_btn = make_btn("Open…", self._choose_table)
        make_form(t_box).addRow(hbox((self.path_edit, 1), self.load_btn))
        c_box = Qw.QGroupBox("Columns")
        cf = make_form(c_box)
        self.date_col, self.unit_col, self.value_col = (
            make_combo(on_change=self._sync_enabled) for _ in range(3)
        )
        self.met_list = make_checklist(
            max_h=150,
            tip="The meteorological covariates the latent action is fitted on.\nEvery site is fitted with the same columns.",
        )
        self.met_list.itemChanged.connect(self._sync_enabled)
        for lbl, w in (("Date", self.date_col), ("Site", self.unit_col), ("Value", self.value_col)):
            cf.addRow(lbl, w)
        cf.addRow(Qw.QLabel("Meteorology"))
        cf.addRow(self.met_list)
        f_box = Qw.QGroupBox("Fit")
        ff = make_form(f_box)
        self.factors_spin = make_spin(
            1,
            6,
            1,
            tip="How many shared regional factors the panel is split into.\nOne is a single plume; a network spanning more than one\nairshed needs more.",
        )
        self.samples_spin = make_spin(
            5, 500, 60, tip="Counterfactual draws per site: the cost is the sites times this."
        )
        ff.addRow("Regional factors", self.factors_spin)
        ff.addRow("Draws per site", self.samples_spin)
        self.run_btn = make_btn(
            "▶  Fit the network",
            self._run_fit,
            enabled=False,
            primary=True,
            tip="Fit one separable world model per site, de-weather each, and split the\npanel into a shared regional component and station-local residuals.",
        )
        self.export_btn = make_btn("⬇  Export components (CSV)", self._export, enabled=False)
        return cfg(
            vbox(
                t_box,
                c_box,
                f_box,
                self.run_btn,
                self.export_btn,
                stretch=True,
                margins=(9, 9, 9, 9),
                wrap=True,
            ),
            minimum_width=320,
            maximum_width=380,
        )

    def offer_main_data(self, df: pd.DataFrame) -> None:
        if df is not None and not df.empty and "date" in df.columns:
            unit = next((c for c in df.columns if str(c).lower() in SITE_HINTS), None)
            if unit is not None and len(df[unit].unique()) > 1:
                self._ingest(df, "<the open table>")

    def _choose_table(self) -> None:
        if not (
            path := Qw.QFileDialog.getOpenFileName(
                self, "Open a pooled table", "", "Tables (*.csv *.txt *.tsv *.xlsx *.parquet)"
            )[0]
        ):
            return
        try:
            from normet.io.tables import read_table

            df = read_table(path)
        except Exception as exc:
            Qw.QMessageBox.warning(self, "Network Studio", str(exc))
            return
        self._ingest(df, path)

    def _ingest(self, df: pd.DataFrame, label: str) -> None:
        self.df, self.dec = df, None
        self.export_btn.setEnabled(False)
        self.path_edit.setText(label)
        cols = [str(c) for c in df.columns]
        for combo in (self.date_col, self.unit_col, self.value_col):
            combo.clear()
            combo.addItems(cols)
        date = next((c for c in cols if c.lower() in ("date", "time", "datetime")), cols[0])
        unit = next((c for c in cols if c.lower() in SITE_HINTS), None)
        numeric = [c for c in cols if pd.api.types.is_numeric_dtype(df[c]) and c != unit]
        value = next(
            (c for c in numeric if c.upper() in ("PM25", "NO2", "O3", "VALUE")),
            numeric[0] if numeric else None,
        )
        self.date_col.setCurrentText(date)
        if unit is not None:
            self.unit_col.setCurrentText(unit)
        if value is not None:
            self.value_col.setCurrentText(value)
        _fill_checklist(
            self.met_list,
            numeric,
            {
                c
                for c in numeric
                if c != value
                and any(
                    t in c.lower()
                    for t in ("ws", "wd", "blh", "temp", "t2m", "rh", "u10", "v10", "sp")
                )
            },
        )
        self._sync_enabled()
        self.tab.show_message(
            f"{len(df):,} rows, {int(df[unit].nunique()) if unit else 0} sites. Check the meteorology, then fit the network."
        )

    def _met_columns(self) -> list[str]:
        """The ticked columns, without those mapped to the date, the site or the value."""
        mapped = {c.currentText() for c in (self.date_col, self.unit_col, self.value_col)}
        return [c for c in _checked_items(self.met_list) if c not in mapped]

    def _sync_enabled(self, *_: Any) -> None:
        if not hasattr(self, "run_btn"):  # the panel is still being built
            return
        self.run_btn.setEnabled(
            bool(
                self.df is not None
                and self.unit_col.currentText()
                and self.value_col.currentText()
                and self._met_columns()
            )
            and not self.runner.busy
        )

    def _run_fit(self) -> None:
        if self.df is None:
            return
        if not (met := self._met_columns()):
            Qw.QMessageBox.information(
                self, "Meteorology", "Tick at least one meteorological column to fit against."
            )
            return
        self.run_btn.setEnabled(False)
        self.runner.submit(
            "network world model",
            network_call,
            self._fit_done,
            self._show_error,
            self.df,
            date_col=self.date_col.currentText(),
            unit_col=self.unit_col.currentText(),
            value_col=self.value_col.currentText(),
            met_cols=met,
            n_regional_factors=self.factors_spin.value(),
            n_samples=self.samples_spin.value(),
        )

    def _task_finished(self) -> None:
        self._sync_enabled()

    def _show_error(self, tb: str) -> None:
        last = tb.splitlines()[-1] if tb else "Unknown error"
        Qw.QMessageBox.warning(self, "Network Studio", last)
        self.statusBar().showMessage(last)

    def _fit_done(self, dec: Any) -> None:
        self.dec, shares = dec, site_shares(dec)
        header, rows = network_table(dec, shares)
        n_sites = int(shares.shape[0]) if not shares.empty else 0
        mean_share = float(shares["regional_share"].mean()) if n_sites else float("nan")
        if n_sites and mean_share == mean_share:
            level = "ok" if mean_share >= 0.2 else "warn"
            tail = (
                ""
                if level == "ok"
                else " A low share says the network is not one plume: raise the regional factors or check the site mapping."
            )
            verdict = (
                level,
                f"{n_sites} sites: the regional factor carries {mean_share:.0%} of the de-weathered variance on average; the rest is station-local.{tail}",
            )
        else:
            verdict = ("warn", "The fit returned no per-site components to split.")
        self.tab.show_result(network_figure(dec, shares), verdict=verdict, header=header, rows=rows)
        self.export_btn.setEnabled(True)
        self.statusBar().showMessage(f"Network fitted: {n_sites} sites.")

    def _export(self) -> None:
        if self.dec is None or not (
            path := Qw.QFileDialog.getSaveFileName(
                self, "Export the network's components", "network_components.csv", "CSV (*.csv)"
            )[0]
        ):
            return
        frames = [
            pd.DataFrame(getattr(self.dec, n))
            .copy()
            .rename_axis("date")
            .reset_index()
            .melt(id_vars="date", var_name="site", value_name=n)
            for n in ("observed", "deweathered", "regional_component", "local_component")
        ]
        merged = frames[0]
        for frame in frames[1:]:
            merged = merged.merge(frame, on=["date", "site"], how="outer")
        merged.to_csv(path, index=False)
        self.statusBar().showMessage(f"Wrote {path}")
