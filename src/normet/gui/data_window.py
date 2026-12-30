"""Data Studio — fetch air-quality + meteorology and build a model-ready table."""

from __future__ import annotations

import logging
import os

import pandas as pd
from PySide6 import QtCore as Qc
from PySide6 import QtWidgets as Qw

from normet.io.stations import (
    DEFAULT_POLLUTANTS,
    EEA_NETWORK,
    MET_CDS,
    MET_OPEN_METEO,
    NETWORKS,
    OPENAQ_NETWORK,
    POLLUTANTS,
    PROV_EEA,
    PROV_OPENAQ,
    PROV_UK,
)
from normet.io.stations import fetch_and_merge as _fetch_and_merge
from normet.io.stations import fetch_stations as _fetch_batch
from normet.io.stations import find_stations as _find_stations
from normet.io.stations import network_meta as _network_meta
from normet.viz import style as S

from ._clock import TaskClock
from ._lists import _checked_items
from ._station_map import StationMap
from ._widgets import (
    CanvasTab,
    cfg,
    hbox,
    hint_label,
    init_studio_chrome,
    make_btn,
    make_checklist,
    make_combo,
    make_form,
    vbox,
)
from .workers import TaskRunner

log = logging.getLogger(__name__)


def _fetch_many(
    stations: list[dict],
    pollutants: list[str],
    date_from: str,
    date_to: str,
    met_source: str,
    provider: str,
    source: str | None,
    country: str,
    api_key: str | None,
) -> pd.DataFrame:
    """Batch fetch wrapper forwarding this module's ``_fetch_and_merge`` seam."""
    return _fetch_batch(
        stations,
        pollutants,
        date_from,
        date_to,
        met_source,
        provider,
        source,
        country,
        api_key,
        merge=_fetch_and_merge,
    )


class DataWindow(Qw.QMainWindow):
    """Data Studio: air-quality networks (UK, EEA, OpenAQ) + reanalysis meteorology."""

    def __init__(self, parent: Qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Normet — Data Studio (AQ + met)")
        self.resize(1240, 820)
        self._main, self.stations, self.merged = parent, None, None
        # The (provider, source, country) the running search and the table's stations are of.
        self._asked_of: tuple[str, str | None, str] | None = None
        self._stations_from: tuple[str, str | None, str] | None = None
        self.runner = cfg(
            TaskRunner(self), on={"started": self._task_started, "finished": self._task_finished}
        )
        self.task_clock = TaskClock(self, self.runner)
        self._build_menu()
        init_studio_chrome(
            self,
            self._build_panel(),
            self._build_action_bar(),
            self._build_tabs(),
            sizes=[360, 880],
            status="Pick a network, tick pollutants, click 🔍 Find stations, pick a site, then ▶ Fetch & merge.",
            notices=True,
            cancel_tip="Abandon the running download.",
        )
        self._sync_enabled()

    def _build_menu(self) -> None:
        fm = self.menuBar().addMenu("&File")
        fm.addAction("Save merged CSV…", self._save_csv).setShortcut("Ctrl+S")
        fm.addSeparator()
        fm.addAction("&Close", self.close).setShortcut("Ctrl+W")

    def _build_panel(self) -> Qw.QWidget:
        aq_box = Qw.QGroupBox("Air quality")
        self.net_combo = cfg(
            make_combo(
                [*NETWORKS, EEA_NETWORK, OPENAQ_NETWORK],
                tip="Air-quality source to search.\nThe six UK networks (AURN national + the regional networks);\nthe EEA reporting network for all of Europe; or OpenAQ for\nmost of the world (needs a free API key, see below).",
            ),
            on={"currentIndexChanged": self._network_changed},
        )
        self.ctx_box = Qw.QGroupBox("Source settings")
        cv = make_form(self.ctx_box)
        self.country_edit = cfg(
            Qw.QLineEdit(), placeholder_text="ISO-2, e.g. GB, DE, FR, PL, CN", maximum_width=180
        )
        self.openaq_key = cfg(
            Qw.QLineEdit(),
            placeholder_text="free key from explore.openaq.org (else OPENAQ_API_KEY)",
            echo_mode=Qw.QLineEdit.EchoMode.Password,
            on={"textEdited": lambda *_: self._clear_key_tip()},
        )
        self.openaq_hint = hint_label("", small=True)
        cv.addRow("Country", self.country_edit)
        cv.addRow("OpenAQ key", self.openaq_key)
        cv.addRow(self.openaq_hint)
        self._refresh_context()
        self.pol_list = make_checklist(
            max_h=150,
            items=POLLUTANTS,
            checked=DEFAULT_POLLUTANTS,
            tip="Each ticked pollutant becomes one column of the merged table.",
        )
        self.find_btn = make_btn(
            "🔍  Find stations",
            self._run_find_stations,
            primary=True,
            tip="List every site in the chosen network measuring the ticked\npollutants, on the right.",
        )
        self.station_hint = hint_label("No station chosen yet", small=False)
        vbox(
            Qw.QLabel("Network"),
            self.net_combo,
            self.ctx_box,
            Qw.QLabel("Pollutants"),
            self.pol_list,
            self.find_btn,
            self.station_hint,
            parent=aq_box,
        )

        rng_box = Qw.QGroupBox("Date range")
        rf = make_form(rng_box)
        today = Qc.QDate.currentDate()
        self.date_from = cfg(
            Qw.QDateEdit(Qc.QDate(today.year() - 3, 1, 1)),
            calendar_popup=True,
            display_format="yyyy-MM-dd",
        )
        self.date_to = cfg(
            Qw.QDateEdit(today.addDays(-3)), calendar_popup=True, display_format="yyyy-MM-dd"
        )
        rf.addRow("From", self.date_from)
        rf.addRow("To", self.date_to)
        rf.addRow(
            hint_label(
                "The archives run from each station's opening date (see the\nfrom/to columns); selecting a station snaps the range to it.\nWhole years are downloaded, then trimmed to this range."
            )
        )

        met_box = Qw.QGroupBox("Meteorology")
        mf = make_form(met_box)
        self.met_combo = make_combo(
            (MET_OPEN_METEO, MET_CDS),
            tip="Hourly meteorology at the station coordinates.\nOpen-Meteo serves the ERA5 archive without registration;\nthe Copernicus CDS needs an account and ~/.cdsapirc.",
        )
        mf.addRow("Source", self.met_combo)
        mf.addRow(
            hint_label(
                "Adds t2m, d2m, rh2m, sp, tcc, tp, ssrd, ws, wd, u10, v10 —\nthe predictors the Train step auto-recognises as met."
            )
        )

        self.fetch_btn = make_btn(
            "▶  Fetch && merge",
            self._run_fetch,
            primary=True,
            tip="Download the pollutant series and the meteorology, and join them\ninto one hourly table ready for training.",
        )
        self._run_buttons = [self.find_btn, self.fetch_btn]
        panel = vbox(aq_box, rng_box, met_box, self.fetch_btn, stretch=True, wrap=True)
        return cfg(
            Qw.QScrollArea(),
            widget=panel,
            widget_resizable=True,
            fixed_width=380,
            horizontal_scroll_bar_policy=Qc.Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
        )

    def _build_action_bar(self) -> Qw.QWidget:
        self.save_btn = make_btn("💾  Save merged CSV…", self._save_csv, enabled=False)
        self.send_btn = make_btn(
            "⬆  Send to main window",
            self._send_to_main,
            enabled=False,
            tip="Load the merged table into the main window, ready for training.",
        )
        return hbox(self.save_btn, self.send_btn, stretch=True, margins=(4, 0, 4, 0), wrap=True)

    def _build_tabs(self) -> Qw.QTabWidget:
        self.tabs = cfg(Qw.QTabWidget(), document_mode=True)
        self.search_edit = cfg(
            Qw.QLineEdit(),
            placeholder_text="e.g. Manchester or MAN3",
            on={"textChanged": self._filter_stations},
        )
        self.station_table = cfg(
            Qw.QTableWidget(),
            selection_behavior=Qw.QAbstractItemView.SelectionBehavior.SelectRows,
            selection_mode=Qw.QAbstractItemView.SelectionMode.ExtendedSelection,
            edit_triggers=Qw.QTableWidget.EditTrigger.NoEditTriggers,
            on={
                "itemSelectionChanged": self._station_selected,
                "itemDoubleClicked": self._station_double_clicked,
            },
        )
        self.station_map = cfg(StationMap(), on={"selectionChanged": self._map_selection})
        stations = Qw.QSplitter(Qc.Qt.Orientation.Vertical)
        stations.addWidget(self.station_map)
        stations.addWidget(self.station_table)
        stations.setStretchFactor(0, 3)
        stations.setStretchFactor(1, 2)
        stations.setSizes([380, 260])
        self.tabs.addTab(
            vbox(
                hbox(Qw.QLabel("Search"), self.search_edit),
                (stations, 1),
                hint_label(
                    "Click 🔍 Find stations, then select the site(s) to use — a row, its\npoint on the map, or a box around several of them."
                ),
                wrap=True,
            ),
            "Stations",
        )
        self.tab_preview = CanvasTab("Fetch data to preview the merged table here.")
        self.tabs.addTab(self.tab_preview, "Preview")
        self.preview_summary = cfg(Qw.QLabel("No data fetched yet."), word_wrap=True)
        self.preview_table = cfg(
            Qw.QTableWidget(), edit_triggers=Qw.QTableWidget.EditTrigger.NoEditTriggers
        )
        self.tabs.addTab(vbox(self.preview_summary, (self.preview_table, 1), wrap=True), "Table")
        return self.tabs

    def _checked_pollutants(self) -> list[str]:
        return _checked_items(self.pol_list)

    def _sync_enabled(self) -> None:
        busy, has_data = self.runner.busy, self.merged is not None
        self.find_btn.setEnabled(not busy)
        self.fetch_btn.setEnabled(not busy and bool(self._selected_stations()))
        self.save_btn.setEnabled(has_data)
        self.send_btn.setEnabled(has_data and self._main is not None)
        self.cancel_btn.setEnabled(busy)

    def _task_started(self, _name: str) -> None:
        for b in self._run_buttons:
            b.setEnabled(False)
        self.cancel_btn.setEnabled(True)

    def _task_finished(self) -> None:
        self._sync_enabled()

    def _abandon(self) -> None:
        if self.runner.busy:
            self.runner.abandon()
            self.statusBar().showMessage("Download abandoned.")

    def _show_error(self, tb: str) -> None:
        self.notices.notify(
            "download-error",
            f"Download failed: {tb.splitlines()[-1] if tb else 'Unknown error'}",
            kind="error",
        )
        log.error("%s", tb)

    def _provider(self) -> tuple[str, str | None, str]:
        prov, src = _network_meta(self.net_combo.currentText())
        return prov, src, self.country_edit.text().strip().upper()

    def _openaq_key(self) -> str | None:
        return self.openaq_key.text().strip() or (os.environ.get("OPENAQ_API_KEY") or None)

    def _refresh_context(self) -> None:
        prov = _network_meta(self.net_combo.currentText())[0]
        self.country_edit.setVisible(prov in (PROV_EEA, PROV_OPENAQ))
        self.openaq_key.setVisible(prov == PROV_OPENAQ)
        self.openaq_hint.setText(
            "Set OPENAQ_API_KEY or paste a free key to search OpenAQ."
            if prov == PROV_OPENAQ
            else ""
        )
        self.ctx_box.setVisible(prov != PROV_UK)

    def _clear_key_tip(self) -> None:
        if self.openaq_hint and self.openaq_key.text().strip():
            self.openaq_hint.setText("")

    def _network_changed(self) -> None:
        self.stations = self._stations_from = None
        self.station_table.clearContents()
        self.station_table.setRowCount(0)
        self.station_map.set_stations(None)
        self.station_hint.setText("No station chosen yet")
        self._refresh_context()
        self.statusBar().showMessage(
            f"Network set to {self.net_combo.currentText()} — click 🔍 Find stations."
        )
        self._sync_enabled()

    def _run_find_stations(self) -> None:
        if not (pollutants := self._checked_pollutants()):
            self.notices.notify("no-pollutants", "Tick at least one pollutant.")
            return
        prov, src, country = self._provider()
        if prov in (PROV_EEA, PROV_OPENAQ) and not country:
            self.notices.notify(
                "no-country",
                "Type an ISO-2 country code first (GB, DE, FR, …)."
                if prov == PROV_EEA
                else "Type an ISO-2 country code first (GB, US, BR, …).",
            )
            return
        key = self._openaq_key()
        if prov == PROV_OPENAQ and not key:
            self.notices.notify(
                "no-openaq-key",
                "OpenAQ needs a free API key — paste one above or set OPENAQ_API_KEY. Register at https://explore.openaq.org/register.",
            )
            return
        prev_asked = getattr(self, "_asked_of", None)
        self._asked_of = (prov, src, country)
        submitted = self.runner.submit(
            "find stations",
            _find_stations,
            self._stations_done,
            self._show_error,
            prov,
            src,
            country,
            pollutants,
            key,
        )
        if not submitted and prev_asked is not None:
            self._asked_of = prev_asked

    def _stations_done(self, df: pd.DataFrame) -> None:
        self.stations, self._stations_from = df, self._asked_of
        self._fill_station_table(df)
        self.tabs.setCurrentIndex(0)
        self.statusBar().showMessage(
            f"{len(df)} sites measure the ticked pollutants — search, or pick one on the map."
        )

    def _fill_station_table(self, df: pd.DataFrame) -> None:
        cols = ["site", "code", "site_type", "pollutants", "from", "to", "lat", "lon"]
        self.station_table.clear()
        cfg(
            self.station_table,
            row_count=len(df),
            column_count=len(cols),
            horizontal_header_labels=[
                "Site",
                "Code",
                "Type",
                "Pollutants",
                "From",
                "To",
                "Lat",
                "Lon",
            ],
        )
        for r, (_, row) in enumerate(df.iterrows()):
            for c, col in enumerate(cols):
                val = row[col]
                item = Qw.QTableWidgetItem(
                    f"{float(val):.4f}" if col in ("lat", "lon") and pd.notna(val) else str(val)
                )
                if c == 0:
                    item.setData(Qc.Qt.ItemDataRole.UserRole, int(row.name))
                self.station_table.setItem(r, c, item)
        self.station_table.resizeColumnsToContents()
        self.station_map.set_stations(df)

    def _filter_stations(self, text: str) -> None:
        if self.stations is None:
            return
        df = self.stations
        if q := text.strip().lower():
            m = df["site"].astype(str).str.lower().str.contains(q, na=False)
            for col in ("code", "site_type"):
                m |= df[col].astype(str).str.lower().str.contains(q, na=False)
            df = df[m]
        self._fill_station_table(df)

    def _selected_keys(self) -> list[int]:
        return [
            int(k)
            for r in sorted({i.row() for i in self.station_table.selectedItems()})
            if (it := self.station_table.item(r, 0)) is not None
            and (k := it.data(Qc.Qt.ItemDataRole.UserRole)) is not None
        ]

    def _selected_stations(self) -> list[dict]:
        return (
            []
            if self.stations is None
            else [
                self.stations.loc[k].to_dict()
                for k in self._selected_keys()
                if k in self.stations.index
            ]
        )

    def _station_double_clicked(self, item: Qw.QTableWidgetItem) -> None:
        if (cell := self.station_table.item(item.row(), 0)) is not None and (
            key := cell.data(Qc.Qt.ItemDataRole.UserRole)
        ) is not None:
            self.station_map.zoom_to(int(key))

    def _map_selection(self, keys: list[int]) -> None:
        wanted, sel, model, first = set(keys), Qc.QItemSelection(), self.station_table.model(), None
        for r in range(self.station_table.rowCount()):
            if (it := self.station_table.item(r, 0)) is not None and it.data(
                Qc.Qt.ItemDataRole.UserRole
            ) in wanted:
                sel.select(model.index(r, 0), model.index(r, self.station_table.columnCount() - 1))
                first = r if first is None else first
                self.station_table.scrollToItem(
                    it, Qw.QAbstractItemView.ScrollHint.PositionAtCenter
                )
        if first is not None:
            self.station_table.setCurrentCell(
                first, 0, Qc.QItemSelectionModel.SelectionFlag.NoUpdate
            )
        self.station_table.selectionModel().select(
            sel,
            Qc.QItemSelectionModel.SelectionFlag.ClearAndSelect
            | Qc.QItemSelectionModel.SelectionFlag.Rows,
        )

    def _station_selected(self) -> None:
        keys = self._selected_keys()
        self.station_map.highlight(keys)
        st = self._selected_stations()[0] if keys else None
        if len(keys) > 1:
            sites = (
                [str(x) for x in self.stations.loc[keys, "site"]]
                if self.stations is not None
                else []
            )
            names = ", ".join(sites[:3]) + (" …" if len(sites) > 3 else "")
            cfg(
                self.station_hint,
                text=f"{len(keys)} stations selected: {names}\nFetch & merge downloads each one and joins them into one table.",
                style_sheet="",
            )
        elif st:
            cov = f"{st.get('from', '')} → {st.get('to', '')}" if st.get("to") else "unknown"
            code, stype = (
                (f" ({st['code']})" if st.get("code") else ""),
                (f"\ntype: {st['site_type']}" if st.get("site_type") else ""),
            )
            cfg(
                self.station_hint,
                text=f"Selected: {st['site']}{code}{stype}\nmeasures: {st['pollutants']}\ndata held: {cov}",
                style_sheet="",
            )
            if st.get("from") and st.get("to"):
                lo, hi = (
                    Qc.QDate.fromString(str(st["from"]), "yyyy-MM-dd"),
                    Qc.QDate.fromString(str(st["to"]), "yyyy-MM-dd"),
                )
                if lo.isValid() and hi.isValid():
                    hi = min(hi, Qc.QDate.currentDate().addDays(-5))
                    self.date_from.setDate(max(lo, hi.addYears(-5)))
                    self.date_to.setDate(hi)
        self._sync_enabled()

    def _run_fetch(self) -> None:
        if not (sites := self._selected_stations()):
            self.notices.notify("no-station", "Find stations and select one in the table first.")
            return
        d_from, d_to = (
            self.date_from.date().toString("yyyy-MM-dd"),
            self.date_to.date().toString("yyyy-MM-dd"),
        )
        if pd.Timestamp(d_from) >= pd.Timestamp(d_to):
            self.notices.notify("bad-range", "'From' must be before 'To'.")
            return
        # The stations in the table are the network's they were asked of, whatever the
        # country box says now.
        prov, src, country = self._stations_from or self._provider()
        name = sites[0]["site"] if len(sites) == 1 else f"{len(sites)} stations"
        self.runner.submit(
            f"fetch {name}",
            _fetch_many,
            self._fetch_done,
            self._show_error,
            sites,
            self._checked_pollutants(),
            d_from,
            d_to,
            self.met_combo.currentText(),
            prov,
            src,
            country,
            self._openaq_key(),
        )

    def _fetch_done(self, df: pd.DataFrame) -> None:
        self.merged = df
        pol_cols = [c for c in df.columns if c in POLLUTANTS]
        met_cols = [c for c in df.columns if c in ("t2m", "ws", "wd", "sp", "rh2m")]
        n_sites = int(df["site"].nunique()) if "site" in df.columns else 1
        self.preview_summary.setText(
            f"{len(df):,} hourly rows × {df.shape[1]} columns"
            + (f"   |   {n_sites} stations" if n_sites > 1 else "")
            + f"   |   {df['date'].min():%Y-%m-%d} → {df['date'].max():%Y-%m-%d}   |   pollutants: {', '.join(pol_cols)}   |   missing cells: {int(df.isna().sum().sum()):,}"
        )
        self._fill_preview_table(df)
        self._draw_preview(df, pol_cols)
        self.tabs.setCurrentWidget(self.tab_preview)
        self._sync_enabled()
        self.statusBar().showMessage(
            f"Merged table ready ({'with met' if met_cols else 'WITHOUT met'}) — save it or send it to the main window."
        )

    def _fill_preview_table(self, df: pd.DataFrame, max_rows: int = 300) -> None:
        head = df.head(max_rows)
        self.preview_table.clear()
        cfg(
            self.preview_table,
            row_count=len(head),
            column_count=df.shape[1],
            horizontal_header_labels=[str(c) for c in df.columns],
        )
        for r in range(len(head)):
            for c in range(df.shape[1]):
                val = head.iat[r, c]
                self.preview_table.setItem(
                    r, c, Qw.QTableWidgetItem(f"{val:.4g}" if isinstance(val, float) else str(val))
                )
        self.preview_table.resizeColumnsToContents()

    def _draw_preview(self, df: pd.DataFrame, pol_cols: list[str]) -> None:
        import matplotlib.pyplot as plt

        n = max(1, len(pol_cols))
        fig, axes = plt.subplots(n, 1, figsize=(8, 1.5 * n + 0.4), sharex=True, squeeze=False)
        d = df.set_index("date")
        sites = list(dict.fromkeys(d["site"])) if "site" in d.columns else [None]
        drawn = sites[:6]
        lw, shown = (0.5 if len(df) > 1500 * len(drawn) else 0.9), []
        for ax, pol in zip(axes.ravel(), pol_cols or [None], strict=False):
            if pol is None:
                ax.axis("off")
                continue
            for i, site in enumerate(drawn):
                part = d if site is None else d[d["site"] == site]
                S.line(
                    ax,
                    part.index,
                    part[pol],
                    lw=lw,
                    color=S.PALETTE[i % len(S.PALETTE)],
                    label=str(site) if len(drawn) > 1 else None,
                )
            title = f"{S.formula(pol)} — {d[pol].notna().mean() * 100:.0f} % coverage" + (
                f" (first {len(drawn)} of {len(sites)} stations)" if len(sites) > len(drawn) else ""
            )
            ax.set_title(title, fontsize=8)
            ax.set_ylabel(S.formula(pol))
            ax.margins(x=0)
            S.grid(ax)
            if len(drawn) > 1:
                ax.legend(fontsize=6, ncol=2, frameon=False, loc="upper right")
            shown.append(ax)
        if shown and isinstance(d.index, pd.DatetimeIndex):
            S.format_time_axis(shown[-1])
        S.outer_ticks(shown)
        fig.align_ylabels(shown)
        verdict = (
            (
                "ok",
                f"Fetched {len(df):,} hourly rows for {df['site'].iloc[0]}."
                if df["site"].nunique() == 1
                else f"Fetched {len(df):,} hourly rows for {df['site'].nunique()} stations.",
            )
            if len(df)
            else ("warn", "Empty result.")
        )
        self.tab_preview.show_result(
            fig,
            verdict=verdict,
            lines=[
                "Columns follow the modelling convention: met variables are auto-ticked as features for training."
            ],
        )

    def _save_csv(self) -> None:
        if self.merged is None:
            return
        n_sites = int(self.merged["site"].nunique()) if len(self.merged) else 0
        stem = (
            (str(self.merged["site"].iloc[0]).replace(" ", "_") if len(self.merged) else "data")
            if n_sites <= 1
            else f"{n_sites}_stations"
        )
        if path := Qw.QFileDialog.getSaveFileName(
            self, "Save merged CSV", f"normet_{stem}.csv", "CSV (*.csv)"
        )[0]:
            self.merged.to_csv(path, index=False)
            self.statusBar().showMessage(f"Saved {os.path.basename(path)}")
        self.raise_()
        self.activateWindow()

    def _send_to_main(self) -> None:
        if self.merged is None or self._main is None:
            return
        sites = [str(s) for s in self.merged["site"].dropna().unique()]
        self._main.ingest_dataframe(
            self.merged.copy(),
            f"Data Studio: {', '.join(sites[:3])}"
            + (f" and {len(sites) - 3} more" if len(sites) > 3 else ""),
        )
        self._main.raise_()
        self._main.activateWindow()
        self.statusBar().showMessage("Sent to the main window — train a model there.")

    def closeEvent(self, event) -> None:  # noqa: N802
        self.runner.shutdown()
        super().closeEvent(event)
