"""Data Studio — fetch air-quality + meteorology and build a model-ready table.

Two-step workflow in the house style (parameter panel left, result tabs right):

1. **Find stations** — pick a network, tick pollutants, list the sites that
   measure them, then pick one from the station table, by search, or by
   clicking its point on the map.
2. **Fetch & merge** — download the hourly measurements for every ticked
   pollutant at that site, fetch hourly meteorology for the site coordinates
   (Open-Meteo ERA5 archive by default — no API key; Copernicus CDS
   optionally), and outer-join everything on the hourly timestamp into the
   wide ``date + pollutants + met`` table the modelling steps expect.

The merged table can be saved as CSV or sent straight to the main window.

Data sources
------------
Three families behind one network picker:

- the six **UK networks** (AURN, AQE, SAQN, WAQN, NI, LMAM) via
  :mod:`normet.io.ukaq` — openair ``.RData`` archives, ~1500 stations, whole
  calendar years; no key.
- the **EEA** (European Environment Agency) reporting network via
  :mod:`normet.io.eea` — the ArcGIS station layer for listing and the
  agency's public per-station Parquet blobs for the series; no key.
- **OpenAQ** via :mod:`normet.io.openaq` — a free API key (``OPENAQ_API_KEY``
  or the field in the panel), any country it hosts.
"""

from __future__ import annotations

import logging
import os

import pandas as pd
from PySide6.QtCore import QDate, QItemSelection, QItemSelectionModel, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDateEdit,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from normet.viz import style as S

from ._clock import TaskClock
from ._station_map import StationMap
from ._widgets import CanvasTab, NoWheelComboBox, SmoothProgress, hint_label, run_button
from .workers import TaskRunner

log = logging.getLogger(__name__)

# The station search and download live in ``normet.io.stations``, shared with
# the macOS bridge, which cannot import this module (PySide6 at top level).
from normet.io.stations import (  # noqa: E402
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
from normet.io.stations import fetch_and_merge as _fetch_and_merge  # noqa: E402
from normet.io.stations import fetch_stations as _fetch_batch  # noqa: E402
from normet.io.stations import find_stations as _find_stations  # noqa: E402
from normet.io.stations import network_meta as _network_meta  # noqa: E402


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
    """The batch loop, reading this module's ``_fetch_and_merge``.

    The wrapper keeps the window's long-standing patch seam: tests (and any
    caller here) replace ``_fetch_and_merge`` on this module and the batch
    follows, while the shared module stays unaware of Qt-side seams.
    """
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


class DataWindow(QMainWindow):
    """ "Get data" window: air-quality networks + reanalysis met, merged.

    The UK networks, the EEA reporting network and OpenAQ all run through
    the same pick-a-station → fetch & merge flow.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Normet — Data Studio (AQ + met)")
        self.resize(1240, 820)
        self._main = parent
        self.stations: pd.DataFrame | None = None
        self.merged: pd.DataFrame | None = None

        self.runner = TaskRunner(self)
        self.runner.started.connect(self._task_started)
        self.runner.finished.connect(self._task_finished)
        self.task_clock = TaskClock(self, self.runner)

        self._build_menu()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_panel())
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 4, 4, 0)
        rv.addWidget(self._build_action_bar())
        from .notices import NoticeStack

        self.notices = NoticeStack()
        rv.addWidget(self.notices)
        rv.addWidget(self._build_tabs(), 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([360, 880])
        self.setCentralWidget(splitter)

        self.progress = SmoothProgress()
        self.progress.layout().setContentsMargins(0, 0, 8, 0)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setToolTip("Abandon the running download.")
        self.cancel_btn.clicked.connect(self._abandon)
        self.statusBar().addPermanentWidget(self.cancel_btn)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().showMessage(
            "Pick a network, tick pollutants, click 🔍 Find stations, "
            "pick a site, then ▶ Fetch & merge."
        )
        self._sync_enabled()

    def _build_menu(self) -> None:
        """File: save the merged table, close."""
        fm = self.menuBar().addMenu("&File")
        act = fm.addAction("Save merged CSV…", self._save_csv)
        act.setShortcut("Ctrl+S")
        fm.addSeparator()
        fm.addAction("&Close", self.close).setShortcut("Ctrl+W")

    # ------------------------------------------------------------- left panel
    def _build_panel(self) -> QWidget:
        panel = QWidget()
        v = QVBoxLayout(panel)

        aq_box = QGroupBox("Air quality")
        av = QVBoxLayout(aq_box)
        av.addWidget(QLabel("Network"))
        self.net_combo = NoWheelComboBox()
        self.net_combo.addItems(list(NETWORKS) + [EEA_NETWORK, OPENAQ_NETWORK])
        self.net_combo.setToolTip(
            "Air-quality source to search.\n"
            "The six UK networks (AURN national + the regional networks);\n"
            "the EEA reporting network for all of Europe; or OpenAQ for\n"
            "most of the world (needs a free API key, see below)."
        )
        self.net_combo.currentIndexChanged.connect(self._network_changed)
        av.addWidget(self.net_combo)

        # Context fields shown only where the network needs one. EEA is a
        # single reporting network keyed by country; OpenAQ needs its key.
        ctx_box = QGroupBox("Source settings")
        cv = QFormLayout(ctx_box)
        cv.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.country_edit = QLineEdit()
        self.country_edit.setPlaceholderText("ISO-2, e.g. GB, DE, FR, PL, CN")
        self.country_edit.setMaximumWidth(180)
        cv.addRow("Country", self.country_edit)
        self.openaq_key = QLineEdit()
        self.openaq_key.setPlaceholderText("free key from explore.openaq.org (else OPENAQ_API_KEY)")
        self.openaq_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.openaq_key.textEdited.connect(lambda *_: self._clear_key_tip())
        cv.addRow("OpenAQ key", self.openaq_key)
        self.openaq_hint = hint_label("", small=True)
        cv.addRow(self.openaq_hint)
        self.ctx_box = ctx_box
        av.addWidget(ctx_box)
        # Only the visibility rules here: the station table does not exist yet,
        # so the full _network_changed would run before its widgets.
        self._refresh_context()

        av.addWidget(QLabel("Pollutants"))
        self.pol_list = QListWidget()
        self.pol_list.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.pol_list.setMaximumHeight(150)
        self.pol_list.setToolTip("Each ticked pollutant becomes one column of the merged table.")
        for pol in POLLUTANTS:
            item = QListWidgetItem(pol)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked if pol in DEFAULT_POLLUTANTS else Qt.CheckState.Unchecked
            )
            self.pol_list.addItem(item)
        av.addWidget(self.pol_list)
        self.find_btn = run_button(
            "🔍  Find stations",
            "List every site in the chosen network measuring the ticked\npollutants, on the right.",
        )
        self.find_btn.clicked.connect(self._run_find_stations)
        av.addWidget(self.find_btn)
        self.station_hint = hint_label("No station chosen yet", small=False)
        av.addWidget(self.station_hint)
        v.addWidget(aq_box)

        rng_box = QGroupBox("Date range")
        rf = QFormLayout(rng_box)
        rf.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        today = QDate.currentDate()
        self.date_from = QDateEdit(QDate(today.year() - 3, 1, 1))
        self.date_to = QDateEdit(today.addDays(-3))
        for de in (self.date_from, self.date_to):
            de.setCalendarPopup(True)
            de.setDisplayFormat("yyyy-MM-dd")
        rf.addRow("From", self.date_from)
        rf.addRow("To", self.date_to)
        rf.addRow(
            hint_label(
                "The archives run from each station's opening date (see the\n"
                "from/to columns); selecting a station snaps the range to it.\n"
                "Whole years are downloaded, then trimmed to this range."
            )
        )
        v.addWidget(rng_box)

        met_box = QGroupBox("Meteorology")
        mf = QFormLayout(met_box)
        mf.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.met_combo = NoWheelComboBox()
        self.met_combo.addItems([MET_OPEN_METEO, MET_CDS])
        self.met_combo.setToolTip(
            "Hourly meteorology at the station coordinates.\n"
            "Open-Meteo serves the ERA5 archive without registration;\n"
            "the Copernicus CDS needs an account and ~/.cdsapirc."
        )
        mf.addRow("Source", self.met_combo)
        mf.addRow(
            hint_label(
                "Adds t2m, d2m, rh2m, sp, tcc, tp, ssrd, ws, wd, u10, v10 —\n"
                "the predictors the Train step auto-recognises as met."
            )
        )
        v.addWidget(met_box)

        self.fetch_btn = run_button(
            "▶  Fetch && merge",
            "Download the pollutant series and the meteorology, and join them\ninto one hourly table ready for training.",
        )
        self.fetch_btn.clicked.connect(self._run_fetch)
        v.addWidget(self.fetch_btn)

        v.addStretch(1)
        self._run_buttons = [self.find_btn, self.fetch_btn]

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(380)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        return scroll

    def _build_action_bar(self) -> QWidget:
        bar = QWidget()
        h = QHBoxLayout(bar)
        h.setContentsMargins(4, 0, 4, 0)
        self.save_btn = QPushButton("💾  Save merged CSV…")
        self.save_btn.clicked.connect(self._save_csv)
        self.save_btn.setEnabled(False)
        self.send_btn = QPushButton("⬆  Send to main window")
        self.send_btn.setToolTip("Load the merged table into the main window, ready for training.")
        self.send_btn.clicked.connect(self._send_to_main)
        self.send_btn.setEnabled(False)
        h.addWidget(self.save_btn)
        h.addWidget(self.send_btn)
        h.addStretch(1)
        return bar

    def _build_tabs(self) -> QTabWidget:
        self.tabs = QTabWidget()
        # Pages on the window's own ground, as the toolbars above their figures are: a
        # framed pane drew them lighter, and each toolbar as a grey band across it.
        self.tabs.setDocumentMode(True)

        st_tab = QWidget()
        sl = QVBoxLayout(st_tab)
        search_row = QHBoxLayout()
        search_row.addWidget(QLabel("Search"))
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("e.g. Manchester or MAN3")
        self.search_edit.textChanged.connect(self._filter_stations)
        search_row.addWidget(self.search_edit)
        sl.addLayout(search_row)
        self.station_table = QTableWidget()
        self.station_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        # Several stations fetch together into one table (a panel), so the list
        # selects several; the map is the other way to make that selection.
        self.station_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.station_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.station_table.itemSelectionChanged.connect(self._station_selected)
        self.station_table.itemDoubleClicked.connect(self._station_double_clicked)
        # The map and the table show one list two ways: the map is where the
        # stations are, the table is what each one measures and holds.
        self.station_map = StationMap()
        self.station_map.selectionChanged.connect(self._map_selection)
        stations = QSplitter(Qt.Orientation.Vertical)
        stations.addWidget(self.station_map)
        stations.addWidget(self.station_table)
        stations.setStretchFactor(0, 3)
        stations.setStretchFactor(1, 2)
        stations.setSizes([380, 260])
        sl.addWidget(stations, 1)
        sl.addWidget(
            hint_label(
                "Click 🔍 Find stations, then select the site(s) to use — a row, its\n"
                "point on the map, or a box around several of them."
            )
        )
        self.tabs.addTab(st_tab, "Stations")

        self.tab_preview = CanvasTab("Fetch data to preview the merged table here.")
        self.tabs.addTab(self.tab_preview, "Preview")

        pv_tab = QWidget()
        pl = QVBoxLayout(pv_tab)
        self.preview_summary = QLabel("No data fetched yet.")
        self.preview_summary.setWordWrap(True)
        pl.addWidget(self.preview_summary)
        self.preview_table = QTableWidget()
        self.preview_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        pl.addWidget(self.preview_table, 1)
        self.tabs.addTab(pv_tab, "Table")
        return self.tabs

    # ---------------------------------------------------------------- helpers
    def _checked_pollutants(self) -> list[str]:
        return [
            self.pol_list.item(i).text()
            for i in range(self.pol_list.count())
            if self.pol_list.item(i).checkState() == Qt.CheckState.Checked
        ]

    def _sync_enabled(self) -> None:
        busy = self.runner.busy
        self.find_btn.setEnabled(not busy)
        self.fetch_btn.setEnabled(not busy and bool(self._selected_stations()))
        has_data = self.merged is not None
        self.save_btn.setEnabled(has_data)
        self.send_btn.setEnabled(has_data and self._main is not None)
        self.cancel_btn.setEnabled(busy)

    def _task_started(self, name: str) -> None:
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

    # ---------------------------------------------------------------- actions
    def _provider(self) -> tuple[str, str | None, str]:
        """(provider, ukaq source, country) for the current network text."""
        prov, src = _network_meta(self.net_combo.currentText())
        country = self.country_edit.text().strip().upper()
        return prov, src, country

    def _openaq_key(self) -> str | None:
        key = self.openaq_key.text().strip()
        return key or (os.environ.get("OPENAQ_API_KEY") or None)

    def _refresh_context(self) -> None:
        """Show only the source fields the chosen network needs."""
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
        """A station list belongs to one network; drop it when that changes."""
        self.stations = None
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
        pollutants = self._checked_pollutants()
        if not pollutants:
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
                "OpenAQ needs a free API key — paste one above or set OPENAQ_API_KEY. "
                "Register at https://explore.openaq.org/register.",
            )
            return
        self.runner.submit(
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

    def _stations_done(self, df: pd.DataFrame) -> None:
        self.stations = df
        self._fill_station_table(df)
        self.tabs.setCurrentIndex(0)
        self.statusBar().showMessage(
            f"{len(df)} sites measure the ticked pollutants — search, or pick one on the map."
        )

    def _fill_station_table(self, df: pd.DataFrame) -> None:
        cols = ["site", "code", "site_type", "pollutants", "from", "to", "lat", "lon"]
        self.station_table.clear()
        self.station_table.setRowCount(len(df))
        self.station_table.setColumnCount(len(cols))
        self.station_table.setHorizontalHeaderLabels(
            ["Site", "Code", "Type", "Pollutants", "From", "To", "Lat", "Lon"]
        )
        for r, (_, row) in enumerate(df.iterrows()):
            for c, col in enumerate(cols):
                val = row[col]
                if col in ("lat", "lon") and pd.notna(val):
                    val = f"{float(val):.4f}"
                item = QTableWidgetItem(str(val))
                if c == 0:
                    item.setData(Qt.ItemDataRole.UserRole, int(row.name))
                self.station_table.setItem(r, c, item)
        self.station_table.resizeColumnsToContents()
        self.station_map.set_stations(df)

    def _filter_stations(self, text: str) -> None:
        if self.stations is None:
            return
        text = text.strip().lower()
        df = self.stations
        if text:
            match = df["site"].astype(str).str.lower().str.contains(text, na=False)
            match |= df["code"].astype(str).str.lower().str.contains(text, na=False)
            # Site type is searchable too: "rural" or "traffic" is often what
            # you actually want to filter on across ~1500 stations.
            match |= df["site_type"].astype(str).str.lower().str.contains(text, na=False)
            df = df[match]
        self._fill_station_table(df)

    def _selected_keys(self) -> list[int]:
        """The station frame indices of the table's selected rows, in its order."""
        rows = sorted({i.row() for i in self.station_table.selectedItems()})
        keys = []
        for r in rows:
            item = self.station_table.item(r, 0)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) is not None:
                keys.append(int(item.data(Qt.ItemDataRole.UserRole)))
        return keys

    def _selected_stations(self) -> list[dict]:
        if self.stations is None:
            return []
        return [
            self.stations.loc[k].to_dict()
            for k in self._selected_keys()
            if k in self.stations.index
        ]

    def _station_double_clicked(self, item: QTableWidgetItem) -> None:
        """Double-clicking a row zooms the map to that station."""
        cell = self.station_table.item(item.row(), 0)
        key = None if cell is None else cell.data(Qt.ItemDataRole.UserRole)
        if key is not None:
            self.station_map.zoom_to(int(key))

    def _map_selection(self, keys: list[int]) -> None:
        """A selection made on the map becomes the table's, and the row's path follows."""
        wanted = set(keys)
        sel = QItemSelection()
        model = self.station_table.model()
        first: int | None = None
        for r in range(self.station_table.rowCount()):
            item = self.station_table.item(r, 0)
            key = None if item is None else item.data(Qt.ItemDataRole.UserRole)
            if key in wanted:
                sel.select(model.index(r, 0), model.index(r, self.station_table.columnCount() - 1))
                if first is None:
                    first = r
                if item is not None:
                    self.station_table.scrollToItem(
                        item, QAbstractItemView.ScrollHint.PositionAtCenter
                    )
        if first is not None:  # the keyboard's row follows the first pick
            self.station_table.setCurrentCell(first, 0, QItemSelectionModel.SelectionFlag.NoUpdate)
        self.station_table.selectionModel().select(
            sel,
            QItemSelectionModel.SelectionFlag.ClearAndSelect
            | QItemSelectionModel.SelectionFlag.Rows,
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
            self.station_hint.setText(
                f"{len(keys)} stations selected: {names}\n"
                "Fetch & merge downloads each one and joins them into one table."
            )
            self.station_hint.setStyleSheet("")
        elif st:
            cov = f"{st.get('from', '')} → {st.get('to', '')}" if st.get("to") else "unknown"
            code = f" ({st['code']})" if st.get("code") else ""
            stype = f"\ntype: {st['site_type']}" if st.get("site_type") else ""
            self.station_hint.setText(
                f"Selected: {st['site']}{code}{stype}\n"
                f"measures: {st['pollutants']}\ndata held: {cov}"
            )
            self.station_hint.setStyleSheet("")
            # Snap the pickers to the period the archive covers. Unlike the
            # old SOS path there is no rolling window to fight, so the whole
            # record is offered rather than the last ~6 months -- but capped
            # at 5 years so a first click does not queue a 25-year download.
            if st.get("from") and st.get("to"):
                lo = QDate.fromString(str(st["from"]), "yyyy-MM-dd")
                hi = QDate.fromString(str(st["to"]), "yyyy-MM-dd")
                if lo.isValid() and hi.isValid():
                    # Open-Meteo's archive lags a few days behind real time.
                    hi = min(hi, QDate.currentDate().addDays(-5))
                    self.date_from.setDate(max(lo, hi.addYears(-5)))
                    self.date_to.setDate(hi)
        self._sync_enabled()

    def _run_fetch(self) -> None:
        sites = self._selected_stations()
        if not sites:
            self.notices.notify("no-station", "Find stations and select one in the table first.")
            return
        pollutants = self._checked_pollutants()
        d_from = self.date_from.date().toString("yyyy-MM-dd")
        d_to = self.date_to.date().toString("yyyy-MM-dd")
        if pd.Timestamp(d_from) >= pd.Timestamp(d_to):
            self.notices.notify("bad-range", "'From' must be before 'To'.")
            return
        met = self.met_combo.currentText()
        prov, src, country = self._provider()
        name = sites[0]["site"] if len(sites) == 1 else f"{len(sites)} stations"
        self.runner.submit(
            f"fetch {name}",
            _fetch_many,
            self._fetch_done,
            self._show_error,
            sites,
            pollutants,
            d_from,
            d_to,
            met,
            prov,
            src,
            country,
            self._openaq_key(),
        )

    def _fetch_done(self, df: pd.DataFrame) -> None:
        self.merged = df
        n_nan = int(df.isna().sum().sum())
        pol_cols = [c for c in df.columns if c in POLLUTANTS]
        met_cols = [c for c in df.columns if c in ("t2m", "ws", "wd", "sp", "rh2m")]
        n_sites = int(df["site"].nunique()) if "site" in df.columns else 1
        self.preview_summary.setText(
            f"{len(df):,} hourly rows × {df.shape[1]} columns"
            + (f"   |   {n_sites} stations" if n_sites > 1 else "")
            + f"   |   {df['date'].min():%Y-%m-%d} → {df['date'].max():%Y-%m-%d}"
            f"   |   pollutants: {', '.join(pol_cols)}   |   missing cells: {n_nan:,}"
        )
        self._fill_preview_table(df)
        self._draw_preview(df, pol_cols)
        self.tabs.setCurrentWidget(self.tab_preview)
        self._sync_enabled()
        verdict_met = "with met" if met_cols else "WITHOUT met"
        self.statusBar().showMessage(
            f"Merged table ready ({verdict_met}) — save it or send it to the main window."
        )

    def _fill_preview_table(self, df: pd.DataFrame, max_rows: int = 300) -> None:
        head = df.head(max_rows)
        self.preview_table.clear()
        self.preview_table.setRowCount(len(head))
        self.preview_table.setColumnCount(df.shape[1])
        self.preview_table.setHorizontalHeaderLabels([str(c) for c in df.columns])
        for r in range(len(head)):
            for c in range(df.shape[1]):
                val = head.iat[r, c]
                if isinstance(val, float):
                    val = f"{val:.4g}"
                self.preview_table.setItem(r, c, QTableWidgetItem(str(val)))
        self.preview_table.resizeColumnsToContents()

    def _draw_preview(self, df: pd.DataFrame, pol_cols: list[str]) -> None:
        import matplotlib.pyplot as plt

        n = max(1, len(pol_cols))
        fig, axes = plt.subplots(n, 1, figsize=(8, 1.5 * n + 0.4), sharex=True, squeeze=False)
        d = df.set_index("date")
        sites = list(dict.fromkeys(d["site"])) if "site" in d.columns else [None]
        # A panel of many stations would be a thicket: draw the first few and say so.
        drawn = sites[:6]
        lw = 0.5 if len(df) > 1500 * len(drawn) else 0.9
        shown = []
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
            cov = d[pol].notna().mean() * 100
            title = f"{S.formula(pol)} — {cov:.0f} % coverage"
            if len(sites) > len(drawn):
                title += f" (first {len(drawn)} of {len(sites)} stations)"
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
        self.tab_preview.show_result(
            fig,
            verdict=(
                "ok",
                f"Fetched {len(df):,} hourly rows for {df['site'].iloc[0]}."
                if df["site"].nunique() == 1
                else f"Fetched {len(df):,} hourly rows for {df['site'].nunique()} stations.",
            )
            if len(df)
            else ("warn", "Empty result."),
            lines=[
                "Columns follow the modelling convention: met variables are "
                "auto-ticked as features for training."
            ],
        )

    def _save_csv(self) -> None:
        if self.merged is None:
            return
        n_sites = int(self.merged["site"].nunique()) if len(self.merged) else 0
        site = str(self.merged["site"].iloc[0]).replace(" ", "_") if len(self.merged) else "data"
        stem = site if n_sites <= 1 else f"{n_sites}_stations"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save merged CSV", f"normet_{stem}.csv", "CSV (*.csv)"
        )
        if path:
            self.merged.to_csv(path, index=False)
            self.statusBar().showMessage(f"Saved {os.path.basename(path)}")
        # macOS returns focus to the parent (main) window after the file
        # dialog closes; keep this window in front.
        self.raise_()
        self.activateWindow()

    def _send_to_main(self) -> None:
        if self.merged is None or self._main is None:
            return
        self._main.ingest_dataframe(
            self.merged.copy(), f"Data Studio: {self.merged['site'].iloc[0]}"
        )
        self._main.raise_()
        self._main.activateWindow()
        self.statusBar().showMessage("Sent to the main window — train a model there.")

    def closeEvent(self, event) -> None:  # noqa: N802
        self.runner.shutdown()
        super().closeEvent(event)
