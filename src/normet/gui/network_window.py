"""Network Studio: the multisite world model over a pooled table.

The main window holds one record. A network of stations is a different shape --
one row per site and timestamp -- and the question it answers is one no
single-site view can: how much of each station's de-weathered signal is a plume
the whole network shares, and how much is local to that station.

The studio fits :class:`~normet.world_model.MultisiteWorldModel` on a pooled
table: one separable latent model per site, then a rank-``k`` decomposition of
the de-weathered panel into a shared regional component and station-local
residuals. The regional factor is a choice, not an estimate -- one factor is a
single plume, and a network spanning more than one airshed needs more.

Everything the studio shows comes from the fit; no science is done here. The run
is a worker task so the window stays live, and the task is a module-level call
so the command log can name it.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ._lists import _checked_items
from ._widgets import CanvasTab, NoWheelComboBox, NoWheelSpinBox, run_button
from .workers import TaskRunner

log = logging.getLogger(__name__)

#: Columns that name the station in a pooled table, read from their own headers.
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
    """Fit the network as one worker task (:func:`fit_multisite_world_model`).

    One :class:`~normet.world_model.SeparableWorldModel` per site, each
    de-weathered over ``n_samples`` draws, then the panel split into a rank-``k``
    regional component and station-local residuals. Cost grows with the number
    of sites, which is why this is a task and not a click handler.
    """
    from normet.world_model import MultisiteWorldModel, WorldModelConfig

    # Built directly rather than through the convenience constructor: that one
    # fits with the default draw count and would fit every site twice.
    model = MultisiteWorldModel(
        n_regional_factors=int(n_regional_factors),
        config=WorldModelConfig(seed=int(seed)),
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
    """Each site's share of de-weathered variance carried by the regional plume.

    The split is by variance, not by mass: a station can sit far from the plume
    on average yet still have most of its *variation* explained by it, and it is
    the variation that a trend reads. ``local_share`` is the complement.
    """
    regional = pd.DataFrame(dec.regional_component)
    local = pd.DataFrame(dec.local_component)
    rows = []
    for site in regional.columns:
        plume = regional[site].to_numpy(dtype=float)
        own = local[site].to_numpy(dtype=float) if site in local.columns else plume * 0.0
        ok = np.isfinite(plume) & np.isfinite(own)
        if not bool(ok.any()):
            continue
        vr = float(np.var(plume[ok]))
        vl = float(np.var(own[ok]))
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
    """Three panels: the network's own series, the split by site, the plume.

    The first panel is the network mean, because plotting every station at once
    on a 500-pixel canvas says less than the mean plus the shares beside it; the
    third is the shared factor itself, which is the series a regional story has
    to be told from.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    observed = pd.DataFrame(dec.observed)
    deweathered = pd.DataFrame(dec.deweathered)
    factors = pd.DataFrame(dec.regional_factors)

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9), constrained_layout=True)

    ax = axes[0]
    idx = pd.DatetimeIndex(observed.index)
    ax.plot(idx, observed.mean(axis=1), color="0.55", lw=0.9, label="observed")
    ax.plot(idx, deweathered.mean(axis=1), color="#1f6feb", lw=0.9, label="de-weathered")
    ax.set_title("Network mean")
    ax.set_ylabel("concentration")
    ax.legend(frameon=False, fontsize=8)
    ax.tick_params(axis="x", labelrotation=20, labelsize=7)

    ax = axes[1]
    if not shares.empty:
        y = np.arange(len(shares))
        ax.barh(y, shares["regional_share"], color="#1f6feb", label="regional")
        ax.barh(
            y,
            shares["local_share"],
            left=shares["regional_share"],
            color="#d29922",
            label="local",
        )
        ax.set_yticks(y)
        ax.set_yticklabels(shares["site"], fontsize=7)
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("share of de-weathered variance")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Regional against local")

    ax = axes[2]
    for column in factors.columns:
        ax.plot(idx, factors[column], lw=0.9, label=str(column))
    ax.set_title("Shared regional factor" + ("s" if factors.shape[1] > 1 else ""))
    ax.legend(frameon=False, fontsize=8)
    ax.tick_params(axis="x", labelrotation=20, labelsize=7)
    return fig


def network_table(dec: Any, shares: pd.DataFrame) -> tuple[list[str], list[list[str]]]:
    """The fit's own summary: singular values, and each site's loading and share."""
    variance = pd.DataFrame(dec.variance_explained)
    loadings = pd.DataFrame(dec.site_loadings)
    header = ["site", "regional share", "loading"]
    rows: list[list[str]] = []
    share_of = (
        dict(zip(shares["site"], shares["regional_share"], strict=False)) if len(shares) else {}
    )
    first = loadings.columns[0] if loadings.shape[1] else None
    for site in loadings.index:
        share = share_of.get(str(site))
        loading = float(loadings.loc[site, first]) if first is not None else float("nan")
        rows.append(
            [
                str(site),
                f"{share:.3f}" if share is not None and share == share else "—",
                f"{loading:.3f}" if loading == loading else "—",
            ]
        )
    if not variance.empty and "variance_ratio" in variance.columns:
        ratio = float(variance["variance_ratio"].iloc[0])
        rows.append(["regional factor 1", f"{ratio:.1%} of the panel", ""])
    return header, rows


class NetworkWindow(QMainWindow):
    """A pooled table in, a regional/local split out."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Normet — Network Studio")
        self.resize(1320, 860)

        self.df: pd.DataFrame | None = None
        self.dec: Any = None

        self.runner = TaskRunner(self)
        self.runner.started.connect(lambda name: self.statusBar().showMessage(f"{name}…"))
        self.runner.finished.connect(self._task_finished)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_panel())
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 4, 4, 0)
        self.tab = CanvasTab("Load a pooled table, map its columns, then run the network.")
        rv.addWidget(self.tab, 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setCollapsible(0, False)
        splitter.setSizes([330, 980])
        self.setCentralWidget(splitter)

    # -- the panel -----------------------------------------------------------
    def _build_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(320)
        panel.setMaximumWidth(380)
        lay = QVBoxLayout(panel)

        box = QGroupBox("Table")
        bf = QFormLayout(box)
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("a pooled CSV/XLSX: one row per site and timestamp")
        self.path_edit.setReadOnly(True)
        self.load_btn = QPushButton("Open…")
        self.load_btn.clicked.connect(self._choose_table)
        row = QHBoxLayout()
        row.addWidget(self.path_edit, 1)
        row.addWidget(self.load_btn)
        bf.addRow(row)
        lay.addWidget(box)

        box = QGroupBox("Columns")
        cf = QFormLayout(box)
        self.date_col = NoWheelComboBox()
        self.unit_col = NoWheelComboBox()
        self.value_col = NoWheelComboBox()
        cf.addRow("Date", self.date_col)
        cf.addRow("Site", self.unit_col)
        cf.addRow("Value", self.value_col)
        self.met_list = QListWidget()
        self.met_list.setMaximumHeight(150)
        self.met_list.setToolTip(
            "The meteorological covariates the latent action is fitted on.\n"
            "Every site is fitted with the same columns."
        )
        cf.addRow(QLabel("Meteorology"))
        cf.addRow(self.met_list)
        lay.addWidget(box)

        box = QGroupBox("Fit")
        ff = QFormLayout(box)
        self.factors_spin = NoWheelSpinBox()
        self.factors_spin.setRange(1, 6)
        self.factors_spin.setValue(1)
        self.factors_spin.setToolTip(
            "How many shared regional factors the panel is split into.\n"
            "One is a single plume; a network spanning more than one\n"
            "airshed needs more."
        )
        self.samples_spin = NoWheelSpinBox()
        self.samples_spin.setRange(5, 500)
        self.samples_spin.setValue(60)
        self.samples_spin.setToolTip(
            "Counterfactual draws per site: the cost is the sites times this."
        )
        ff.addRow("Regional factors", self.factors_spin)
        ff.addRow("Draws per site", self.samples_spin)
        lay.addWidget(box)

        self.run_btn = run_button(
            "▶  Fit the network",
            "Fit one separable world model per site, de-weather each, and split the\n"
            "panel into a shared regional component and station-local residuals.",
        )
        self.run_btn.setEnabled(False)
        self.run_btn.clicked.connect(self._run_fit)
        lay.addWidget(self.run_btn)
        self.export_btn = QPushButton("⬇  Export components (CSV)")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self._export)
        lay.addWidget(self.export_btn)
        lay.addStretch(1)
        return panel

    # -- data ----------------------------------------------------------------
    def offer_main_data(self, df: pd.DataFrame) -> None:
        """Use the window's own table when it is already a panel."""
        if df is None or df.empty or "date" not in df.columns:
            return
        unit = next((c for c in df.columns if str(c).lower() in SITE_HINTS), None)
        if unit is not None and len(df[unit].unique()) > 1:
            self._ingest(df, "<the open table>")

    def _choose_table(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open a pooled table", "", "Tables (*.csv *.txt *.tsv *.xlsx *.parquet)"
        )
        if not path:
            return
        try:
            from normet.io.tables import read_table

            df = read_table(path)
        except Exception as exc:  # the reader says what it could not do
            QMessageBox.warning(self, "Network Studio", str(exc))
            return
        self._ingest(df, path)

    def _ingest(self, df: pd.DataFrame, label: str) -> None:
        self.df = df
        self.path_edit.setText(label)
        columns = [str(c) for c in df.columns]
        self.date_col.clear()
        self.date_col.addItems(columns)
        self.unit_col.clear()
        self.unit_col.addItems(columns)
        self.value_col.clear()
        self.value_col.addItems(columns)

        date = next((c for c in columns if c.lower() in ("date", "time", "datetime")), columns[0])
        unit = next((c for c in columns if c.lower() in SITE_HINTS), None)
        numeric = [c for c in columns if pd.api.types.is_numeric_dtype(df[c]) and c not in (unit,)]
        value = next((c for c in numeric if c.upper() in ("PM25", "NO2", "O3", "VALUE")), None)
        if value is None and numeric:
            value = numeric[0]
        self.date_col.setCurrentText(date)
        if unit is not None:
            self.unit_col.setCurrentText(unit)
        if value is not None:
            self.value_col.setCurrentText(value)

        self.met_list.clear()
        for column in numeric:
            item = QListWidgetItem(column)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked
                if column != value
                and any(
                    token in column.lower()
                    for token in ("ws", "wd", "blh", "temp", "t2m", "rh", "u10", "v10", "sp")
                )
                else Qt.CheckState.Unchecked
            )
            self.met_list.addItem(item)
        self._sync_enabled()
        n_sites = int(df[unit].nunique()) if unit else 0
        self.tab.show_message(
            f"{len(df):,} rows, {n_sites} sites. Check the meteorology, then fit the network."
        )

    def _sync_enabled(self) -> None:
        ready = bool(
            self.df is not None
            and self.unit_col.currentText()
            and self.value_col.currentText()
            and _checked_items(self.met_list)
        )
        self.run_btn.setEnabled(ready and not self.runner.busy)

    # -- the run -------------------------------------------------------------
    def _run_fit(self) -> None:
        if self.df is None:
            return
        met = _checked_items(self.met_list)
        if not met:
            QMessageBox.information(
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
        QMessageBox.warning(self, "Network Studio", last)
        self.statusBar().showMessage(last)

    def _fit_done(self, dec: Any) -> None:
        self.dec = dec
        shares = site_shares(dec)
        header, rows = network_table(dec, shares)
        n_sites = int(shares.shape[0]) if not shares.empty else 0
        mean_share = float(shares["regional_share"].mean()) if n_sites else float("nan")
        if n_sites and mean_share == mean_share:
            level = "ok" if mean_share >= 0.2 else "warn"
            verdict = (
                level,
                f"{n_sites} sites: the regional factor carries {mean_share:.0%} of the "
                "de-weathered variance on average; the rest is station-local."
                + (
                    ""
                    if level == "ok"
                    else " A low share says the network is not one plume: raise the "
                    "regional factors or check the site mapping."
                ),
            )
        else:
            verdict = ("warn", "The fit returned no per-site components to split.")
        fig = network_figure(dec, shares)
        self.tab.show_result(fig, verdict=verdict, header=header, rows=rows)
        self.export_btn.setEnabled(True)
        self.statusBar().showMessage(f"Network fitted: {n_sites} sites.")

    # -- export --------------------------------------------------------------
    def _export(self) -> None:
        if self.dec is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export the network's components", "network_components.csv", "CSV (*.csv)"
        )
        if not path:
            return
        frames = []
        for name in ("observed", "deweathered", "regional_component", "local_component"):
            frame = pd.DataFrame(getattr(self.dec, name)).copy()  # noqa: B009 - a loop over names
            frame.index.name = "date"
            long = frame.reset_index().melt(id_vars="date", var_name="site", value_name=name)
            frames.append(long)
        merged = frames[0]
        for frame in frames[1:]:
            merged = merged.merge(frame, on=["date", "site"], how="outer")
        merged.to_csv(path, index=False)
        self.statusBar().showMessage(f"Wrote {path}")
