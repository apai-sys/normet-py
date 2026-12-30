"""Transport Studio — HYSPLIT back-trajectory features, receptor maps, clustering & inversion."""

from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

import pandas as pd
from PySide6 import QtCore as Qc
from PySide6 import QtWidgets as Qw
from PySide6.QtWidgets import QFileDialog, QMessageBox

from normet.io.trajectory import _missing_gdas1_files, _naive_utc
from normet.viz import style as S

from ._clock import TaskClock
from ._widgets import (
    CanvasTab,
    cfg,
    hbox,
    hint_label,
    init_studio_chrome,
    make_btn,
    make_check,
    make_combo,
    make_form,
    make_spin,
    vbox,
)
from .workers import TaskRunner

log = logging.getLogger(__name__)
_ASK_ABOVE_FILES, _GDAS1_FILE_GB = 4, 0.57


def _n_features(result: pd.DataFrame) -> int:
    return result.shape[1] - int("site" in result.columns)


def _cells(table: Qw.QTableWidget, row: int) -> list[str]:
    return [
        (it.text().strip() if (it := table.item(row, c)) is not None else "")
        for c in range(table.columnCount())
    ]


def _filled(value: str) -> bool:
    try:
        return float(value) != 0
    except ValueError:
        return bool(value)


class _EditableTable(Qw.QTableWidget):
    _COLS: list[str] = []
    _HEADS: list[str] = []
    _TIP: str = ""

    def __init__(self, *, stretch_all: bool = True) -> None:
        super().__init__(0, len(self._COLS))
        cfg(self, horizontalHeaderLabels=self._HEADS, toolTip=self._TIP or None)
        self.horizontalHeader().setSectionResizeMode(
            Qw.QHeaderView.ResizeMode.Stretch
        ) if stretch_all else self.horizontalHeader().setStretchLastSection(True)

    def remove_selected(self) -> None:
        for idx in sorted({i.row() for i in self.selectedIndexes()}, reverse=True):
            self.removeRow(idx)

    def _append_values(
        self, values: tuple[Any, ...], *, readonly_cols: tuple[int, ...] = ()
    ) -> None:
        r = self.rowCount()
        self.insertRow(r)
        for c, v in enumerate(values):
            item = Qw.QTableWidgetItem(str(v))
            if c in readonly_cols:
                item.setFlags(item.flags() & ~Qc.Qt.ItemFlag.ItemIsEditable)
            self.setItem(r, c, item)


class SourceRegionTable(_EditableTable):
    """Editable ``{name: (lon_min, lat_min, lon_max, lat_max)}`` table."""

    _COLS = ["name", "lon_min", "lat_min", "lon_max", "lat_max"]
    _HEADS = ["Name", "Lon min", "Lat min", "Lon max", "Lat max"]
    _TIP = "Named bounding boxes; for each, the fraction of trajectory time\nspent inside is added as a traj_resid_<name> feature (a\nresidence-time-over-source-region proxy)."

    def add_row(self, name: str = "", box: tuple[float, float, float, float] | None = None) -> None:
        self._append_values((name, *(box or (0.0, 0.0, 0.0, 0.0))))

    def regions(
        self, *, allow_dateline_wrap: bool = False
    ) -> dict[str, tuple[float, float, float, float]]:
        out: dict[str, tuple[float, float, float, float]] = {}
        for r in range(self.rowCount()):
            name, *nums = _cells(self, r)
            if not name and not any(_filled(v) for v in nums):
                continue
            where = f"Source region row {r + 1}" + (f" ({name})" if name else "")
            if not name:
                raise ValueError(f"{where}: give it a name.")
            try:
                lon0, lat0, lon1, lat1 = (float(v) for v in nums)
            except ValueError:
                raise ValueError(
                    f"{where}: lon_min, lat_min, lon_max and lat_max must be numbers."
                ) from None
            if not (lat0 < lat1) or (not allow_dateline_wrap and not (lon0 < lon1)):
                raise ValueError(
                    f"{where}: lon_min must be less than lon_max, and lat_min than lat_max."
                )
            if allow_dateline_wrap and lon0 == lon1:
                raise ValueError(f"{where}: lon_min and lon_max cannot be equal.")
            if lat0 < -90 or lat1 > 90 or lon0 < -180 or lon1 > 180:
                raise ValueError(f"{where}: latitudes run -90 to 90, longitudes -180 to 180.")
            if name in out:
                raise ValueError(f"{where}: another row is called {name!r} already.")
            out[name] = (lon0, lat0, lon1, lat1)
        return out


class RegionFileTable(_EditableTable):
    """Editable ``[(name, path), ...]`` list of GeoJSON/Shapefile region files."""

    _COLS, _HEADS = ["name", "path"], ["Name", "File"]
    _TIP = "Loaded region files. 'Name' is used directly for single-region\nfiles (e.g. one administrative boundary); multi-region files\nkeep their own per-feature names, prefixed with this one."

    def __init__(self) -> None:
        super().__init__(stretch_all=False)
        self.setColumnWidth(0, 90)

    def add_row(self, name: str, path: str) -> None:
        self._append_values((name, path), readonly_cols=(1,))

    def entries(self) -> list[tuple[str, str]]:
        return [
            (name or Path(path).stem, path)
            for r in range(self.rowCount())
            for name, path in [_cells(self, r)]
            if path
        ]


class ReceptorTable(_EditableTable):
    """Editable ``(name, lat, lon)`` receptor sites table for HYSPLIT runs."""

    _COLS, _HEADS = ["name", "lat", "lon"], ["Name", "Lat", "Lon"]
    _TIP = "One row per receptor site. hyts_std runs once per (site, time),\nand each result is tagged with the row's name in a 'site' column."

    def add_row(self, name: str = "", lat: float = 0.0, lon: float = 0.0) -> None:
        self._append_values((name, lat, lon))

    def receptors(self) -> list[tuple[str, float, float]]:
        out: list[tuple[str, float, float]] = []
        for r in range(self.rowCount()):
            name, *nums = _cells(self, r)
            if not name and not any(_filled(v) for v in nums):
                continue
            where = f"Receptor row {r + 1}" + (f" ({name})" if name else "")
            if not name:
                raise ValueError(f"{where}: give it a name; it tags the site's results.")
            try:
                lat, lon = (float(v) for v in nums)
            except ValueError:
                raise ValueError(f"{where}: lat and lon must be numbers.") from None
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError(f"{where}: lat runs -90 to 90, lon -180 to 180.")
            if any(name == n for n, _, _ in out):
                raise ValueError(f"{where}: another row is called {name!r} already.")
            out.append((name, lat, lon))
        return out


class TrajectoryWindow(Qw.QMainWindow):
    """Transport Studio: build/run HYSPLIT trajectory features and Layer-2 analyses."""

    def __init__(self, parent: Qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Normet — Transport Studio (HYSPLIT trajectories)")
        self.resize(1240, 820)
        self._main, self.features, self._hysplit_stop = parent, None, None
        self._tdump_paths: list[str] = []
        self._last_tdump_paths: list[str] = []
        self._run_min_h: int | None = None  # the shortest trajectory the last run kept
        self._work_dirs: list[Path] = []
        self._gdas_paths: list[str] = []
        self.runner = cfg(
            TaskRunner(self), on={"started": self._task_started, "finished": self._task_finished}
        )
        self.task_clock = TaskClock(self, self.runner)
        self._build_menu()
        panel = self._build_panel()
        init_studio_chrome(
            self,
            panel,
            self._build_action_bar(),
            self._build_tabs(),
            sizes=[self.panel.least_width, 860],
            status="Add tdump files (or run HYSPLIT on its page), then ▶ Build trajectory features.",
            notices=True,
        )
        self._sync_enabled()

    def _build_menu(self) -> None:
        fm = self.menuBar().addMenu("&File")
        fm.addAction("Send features to main window", self._send_to_main).setShortcut("Ctrl+Return")
        fm.addSeparator()
        fm.addAction("&Close", self.close).setShortcut("Ctrl+W")

    def _build_panel(self) -> Qw.QWidget:
        from ._pages import StepPanel

        tdump_box = Qw.QGroupBox()
        self.tdump_list = cfg(
            Qw.QListWidget(),
            selectionMode=Qw.QAbstractItemView.SelectionMode.ExtendedSelection,
            maximumHeight=120,
        )
        self.build_site_edit = cfg(
            Qw.QLineEdit(), placeholderText="e.g. MY1 — leave blank for single-site data"
        )
        sf = make_form()
        sf.addRow("Site name (optional)", self.build_site_edit)
        self.build_min_check = make_check(
            "Null trajectories shorter than",
            tip="A trajectory that reaches back less than this -- the met data ran\nout, or it left the domain -- gets NaN features instead of passing\nfor a short-range one (traj_age_max_h says how far each reached).",
        )
        self.build_min_spin = make_spin(1, 480, 72, suffix=" h", enabled=False)
        self.build_min_check.toggled.connect(self.build_min_spin.setEnabled)
        self.blh_coupled_check = make_check(
            "BLH-coupled footprint",
            checked=True,
            tip="Gate exposure by boundary-layer height (or 1500 m fallback when BLH is absent)\nand scale sensitivity as 1000 / max(BLH, 100 m).",
        )
        self.decay_spin = make_spin(
            0,
            720,
            0,
            special="off",
            suffix=" h",
            tip="Optional first-order chemical/deposition decay lifetime (e-folding hours).",
        )
        self.scav_spin = make_spin(
            0.0,
            2.0,
            0.0,
            step=0.05,
            special="off",
            suffix=" /mm",
            double=True,
            tip="Causal wet-scavenging coefficient applied to downstream rainfall strictly\nbetween each upstream point and the receptor.",
        )
        self.horizons_check = make_check(
            "Multi-scale horizons (0–12 / 12–36 / 36–72 h)",
            tip="Also emit separate near/regional/long-range horizon slices.",
        )
        pf = make_form()
        for row in (
            (self.blh_coupled_check,),
            ("Decay lifetime", self.decay_spin),
            ("Wet scavenging", self.scav_spin),
            (self.horizons_check,),
        ):
            pf.addRow(*row)
        vbox(
            hint_label(
                "HYSPLIT back-trajectory output — generate separately (hyts_std, pysplit, splitr) or on the HYSPLIT page."
            ),
            self.tdump_list,
            hbox(
                make_btn("Add files…", self._add_tdump_files),
                make_btn("Remove selected", self._remove_tdump_selected),
            ),
            sf,
            hint_label(
                "If these tdump files are all for one receptor site, name it as the main data's 'site' column does: each site's batch, built and sent one at a time, then fills only its own rows."
            ),
            hbox(self.build_min_check, self.build_min_spin, stretch=True, wrap=True),
            pf,
            parent=tdump_box,
            margins=(8, 8, 8, 8),
        )

        region_box = Qw.QGroupBox("Source regions (optional)")
        self.region_table = cfg(SourceRegionTable(), maximumHeight=120)
        self.dateline_check = make_check("Allow dateline wrap (lon_min > lon_max)")
        self.region_file_table = cfg(RegionFileTable(), maximumHeight=90)
        self.prefix_edit = Qw.QLineEdit("traj_")
        pfx_f = make_form()
        pfx_f.addRow("Column prefix", self.prefix_edit)
        vbox(
            self.region_table,
            hbox(
                make_btn("Add row", lambda: self.region_table.add_row()),
                make_btn("Remove row", self.region_table.remove_selected),
            ),
            self.dateline_check,
            self.region_file_table,
            hbox(
                make_btn(
                    "Load region file(s)…",
                    self._load_region_file,
                    tip="Exact point-in-polygon residence time instead of a bounding\nbox — use real administrative or airshed boundaries. Pick\nseveral at once, or click again to add more; rename a row by\ndouble-clicking its 'Name' cell.",
                ),
                make_btn("Remove row", self.region_file_table.remove_selected),
            ),
            pfx_f,
            parent=region_box,
            margins=(8, 8, 8, 8),
        )

        self.build_btn = make_btn(
            "▶  Build trajectory features",
            self._run_build,
            primary=True,
            tip="Parse the tdump files above into one feature row per receptor\ntime — transport distance/speed, inflow direction, residence\ntime over the source regions, along-path rainfall/BLH.",
        )
        build_box = cfg(Qw.QGroupBox(), flat=True)
        vbox(self.build_btn, parent=build_box, margins=(8, 4, 8, 4))

        run_box = Qw.QGroupBox()
        rf = make_form(run_box)
        self.hysplit_exec_edit, self.gdas_dir_edit = (
            Qw.QLineEdit(),
            Qw.QLineEdit(os.path.expanduser("~/normet_gdas1")),
        )
        today = Qc.QDate.currentDate()
        self.gdas_from = cfg(
            Qw.QDateEdit(today.addDays(-10)), calendarPopup=True, displayFormat="yyyy-MM-dd"
        )
        self.gdas_to = cfg(
            Qw.QDateEdit(today.addDays(-3)), calendarPopup=True, displayFormat="yyyy-MM-dd"
        )
        self.gdas_btn = make_btn("⬇  Download GDAS1 for this range", self._run_download_gdas)
        self.met_files_btn = make_btn(
            "Use existing met files…",
            self._choose_met_files,
            tip="ARL-format meteorology already on disk (GDAS1 weekly files, or\nany other ARL archive) instead of downloading.",
        )
        self.gdas_hint = hint_label("No met files yet: download GDAS1, or use existing ones.")
        self.receptor_table = cfg(ReceptorTable(), maximumHeight=120)
        self.height_spin = make_spin(1, 20_000, 500, suffix=" m agl")
        self.heights_edit = cfg(
            Qw.QLineEdit(),
            placeholderText="e.g. 100, 500, 1000 — blank uses Height",
            toolTip="Optional comma-separated start heights (m AGL) run together in one CONTROL pass.",
        )
        self.workers_spin = make_spin(
            1, 16, 1, tip="Parallel worker count for HYSPLIT runs across timestamps."
        )
        self.hours_back_spin = make_spin(
            1, 240, 72, suffix=" h", on_change=self._suggest_gdas_range
        )
        self.run_min_check = make_check(
            "Null trajectories cut short",
            checked=True,
            tip="A trajectory HYSPLIT ended before 'Hours back' -- the met data ran\nout, or it left the domain -- gets NaN features instead of passing\nfor a short-range one (traj_age_max_h says how far each reached).",
        )
        self.time_res_spin = make_spin(
            1,
            720,
            1,
            suffix=" h",
            tip="Time resolution of the back-trajectory runs: compute one\ntrajectory every N hours across the main window's date range\n(1 = hourly, the usual choice; raise it to cut runtime).",
        )
        self.diag_checks: dict[str, Qw.QCheckBox] = {}
        diag_names = [
            ("pressure", "Pressure"),
            ("rainfall", "Rainfall"),
            ("blh", "BLH"),
            ("rh", "RH"),
            ("temp", "Temp"),
        ]
        diag_widget = vbox(
            *(
                hbox(
                    *(
                        self.diag_checks.setdefault(k, make_check(lbl, checked=True))
                        for k, lbl in diag_names[i : i + 3]
                    ),
                    stretch=True,
                )
                for i in range(0, len(diag_names), 3)
            ),
            margins=(0, 0, 0, 0),
            wrap=True,
        )
        self.times_source = cfg(
            Qw.QLabel("Receptor times: main window's date range"), wordWrap=True
        )
        self.run_btn = make_btn(
            "▶  Run back-trajectories",
            self._run_hysplit,
            primary=True,
            tip="Runs hyts_std once per (site, time) — from the main window's\ndate range at the chosen resolution — then builds features\nfrom the resulting tdump files.",
        )
        for row in (
            (
                hint_label(
                    "Needs a local HYSPLIT install (hyts_std) and ARL-format meteorology. Most users only need the Trajectories page. Its source regions go into the features built here too."
                ),
            ),
            (
                "hyts_std",
                hbox(
                    self.hysplit_exec_edit,
                    make_btn("Browse…", self._browse_hysplit_exec),
                    wrap=True,
                ),
            ),
            (
                "GDAS1 cache dir",
                hbox(self.gdas_dir_edit, make_btn("Browse…", self._browse_gdas_dir), wrap=True),
            ),
            (Qw.QLabel("GDAS1 range"),),
            (hbox(self.gdas_from, Qw.QLabel("→"), self.gdas_to, wrap=True),),
            (self.gdas_btn,),
            (self.met_files_btn,),
            (self.gdas_hint,),
            (Qw.QLabel("Receptor sites"),),
            (self.receptor_table,),
            (
                "",
                hbox(
                    make_btn("Add row", lambda: self.receptor_table.add_row()),
                    make_btn("Remove row", self.receptor_table.remove_selected),
                    wrap=True,
                ),
            ),
            (
                hint_label(
                    "One or more (Name, Lat, Lon) rows. Each name tags its results in a 'site' column: name them as the main data's 'site' does."
                ),
            ),
            ("Height", self.height_spin),
            ("Multi-heights", self.heights_edit),
            ("Workers", self.workers_spin),
            ("Hours back", self.hours_back_spin),
            ("", self.run_min_check),
            ("Compute every", self.time_res_spin),
            (Qw.QLabel("Record diagnostics"),),
            (diag_widget,),
            (
                hint_label(
                    "Along-trajectory meteorology hyts_std writes into tdump — feeds traj_rain_sum/blh_mean/rh_mean/pressure_mean/temp_mean."
                ),
            ),
            (self.times_source,),
            (self.run_btn,),
        ):
            rf.addRow(*row)

        an_box = Qw.QGroupBox("Receptor & source attribution")
        af = make_form(an_box)
        self.receptor_source_combo = make_combo(
            ("auto (de-weathered if run)", "observed (main target)", "de-weathered (normalised)")
        )
        self.receptor_method = make_combo(("wcwt", "wpscf"))
        self.grid_res_spin = make_spin(0.1, 5.0, 0.5, step=0.1, suffix=" °", double=True)
        self.receptor_btn = make_btn(
            "▶  Run WPSCF / WCWT map",
            self._run_receptor_grid,
            primary=True,
            tip="Map target (or de-weathered) concentrations along BLH-weighted trajectories.",
        )
        self.cluster_k_spin = make_spin(
            0, 12, 0, special="auto", tip="Cluster count k (0 = automatic TSV elbow selection)."
        )
        self.cluster_btn = make_btn(
            "▶  Cluster trajectories",
            self._run_clusters,
            primary=True,
            tip="Group back-trajectories in tangent-plane space and plot centroids.",
        )
        self.inv_btn = make_btn(
            "▶  Invert source footprints",
            self._run_inversion,
            primary=True,
            tip="Fit non-negative regularized linear inversion from region footprints to target.",
        )
        self.multi_inv_btn = make_btn(
            "▶  Invert multiple receptor sites",
            self._run_multisite_inversion,
            primary=True,
            tip="Joint inversion over every receptor directory in the tdump list:\none shared source intensity per region, a separate background per\nsite. The tdump subdirectories (NN_<site>, as the HYSPLIT page\nwrites them) must match the main data's 'site' column.",
        )
        for row in (
            ("Target series", self.receptor_source_combo),
            ("Receptor method", self.receptor_method),
            ("Grid resolution", self.grid_res_spin),
            (self.receptor_btn,),
            ("Clusters (k)", self.cluster_k_spin),
            (self.cluster_btn,),
            (self.inv_btn,),
            (self.multi_inv_btn,),
        ):
            af.addRow(*row)

        self._run_buttons = [
            self.build_btn,
            self.gdas_btn,
            self.met_files_btn,
            self.run_btn,
            self.receptor_btn,
            self.cluster_btn,
            self.inv_btn,
            self.multi_inv_btn,
        ]
        self.panel = StepPanel(
            [
                ("Trajectories", (tdump_box, region_box, build_box)),
                ("HYSPLIT", (run_box,)),
                ("Analysis", (an_box,)),
            ]
        )
        return self.panel

    def _build_action_bar(self) -> Qw.QWidget:
        self.save_btn = make_btn("💾  Save features CSV…", self._save_csv, enabled=False)
        self.send_btn = make_btn(
            "⬆  Send to main window",
            self._send_to_main,
            enabled=False,
            tip="Join the traj_* columns onto the main window's data: each row takes\nthe latest trajectory to have arrived, within one release interval\n(a row with none stays empty), ready to tick as predictors.",
        )
        return hbox(self.save_btn, self.send_btn, None, margins=(4, 0, 4, 0), wrap=True)

    def _build_tabs(self) -> Qw.QTabWidget:
        self.tabs = cfg(Qw.QTabWidget(), documentMode=True)
        for attr, title, ph in (
            (
                "tab_features",
                "Features",
                "Build trajectory features (left) to preview the transport\ndescriptors here.",
            ),
            (
                "tab_receptor",
                "Receptor Map",
                "Run WPSCF / WCWT map (Analysis page) to map regional source probabilities.",
            ),
            (
                "tab_clusters",
                "Clusters",
                "Cluster trajectories (Analysis page) to inspect air-mass pathways.",
            ),
            (
                "tab_inversion",
                "Footprint Inversion",
                "Invert source footprints (Analysis page) to estimate region contributions.",
            ),
        ):
            tab = CanvasTab(ph)
            setattr(self, attr, tab)
            self.tabs.addTab(tab, title)
        return self.tabs

    def _refocus(self) -> None:
        self.raise_()
        self.activateWindow()

    def offer_main_data(self, df: pd.DataFrame) -> None:
        self._main_df = df
        if len(df):
            self.times_source.setText(
                f"Receptor times: main window's date range ({df['date'].min():%Y-%m-%d} → {df['date'].max():%Y-%m-%d})"
            )
        self._suggest_gdas_range()

    def _receptor_span(self) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        df = getattr(self, "_main_df", None)
        if df is None or "date" not in df.columns:
            return None
        dates = _naive_utc(df["date"]).dropna()
        return (dates.min(), dates.max()) if len(dates) else None

    def _suggest_gdas_range(self) -> None:
        if (span := self._receptor_span()) is None:
            return
        start = span[0] - pd.Timedelta(hours=self.hours_back_spin.value())
        self.gdas_from.setDate(Qc.QDate(start.year, start.month, start.day))
        self.gdas_to.setDate(Qc.QDate(span[1].year, span[1].month, span[1].day))

    def _add_tdump_files(self) -> None:
        for p in QFileDialog.getOpenFileNames(self, "Add tdump files", "", "All files (*)")[0]:
            if p not in self._tdump_paths:
                self._tdump_paths.append(p)
                self.tdump_list.addItem(os.path.basename(p))
        self._sync_enabled()
        self._refocus()

    def _remove_tdump_selected(self) -> None:
        for row in sorted({i.row() for i in self.tdump_list.selectedIndexes()}, reverse=True):
            self.tdump_list.takeItem(row)
            del self._tdump_paths[row]
        self._sync_enabled()

    def _browse_hysplit_exec(self) -> None:
        if path := QFileDialog.getOpenFileName(self, "Locate hyts_std", "", "All files (*)")[0]:
            self.hysplit_exec_edit.setText(path)
        self._refocus()

    def _browse_gdas_dir(self) -> None:
        if path := QFileDialog.getExistingDirectory(self, "GDAS1 cache directory"):
            self.gdas_dir_edit.setText(path)
        self._refocus()

    def _load_region_file(self) -> None:
        from normet import load_source_regions

        for path in QFileDialog.getOpenFileNames(
            self,
            "Load source region file(s)",
            "",
            "Region files (*.geojson *.json *.shp);;All files (*)",
        )[0]:
            try:
                names = list(load_source_regions(path))
            except Exception as exc:
                self.notices.notify(
                    "region-load-error", f"Failed to load region file {path}: {exc}", kind="error"
                )
                continue
            self.region_file_table.add_row(
                Path(path).stem if len(names) == 1 else (names[0] if names else "region"), path
            )
            self.statusBar().showMessage(
                f"{os.path.basename(path)}: {len(names)} region(s) — {', '.join(names)}"
            )
        self._refocus()

    def _merged_regions(self) -> dict | None:
        regions: dict = dict(
            self.region_table.regions(allow_dateline_wrap=self.dateline_check.isChecked())
        )
        if self.region_file_table.rowCount():
            from normet import load_source_regions

            for name, path in self.region_file_table.entries():
                loaded = load_source_regions(path)
                if len(loaded) == 1:
                    regions[name] = next(iter(loaded.values()))
                else:
                    regions.update({f"{name}_{k}": v for k, v in loaded.items()})
        return regions or None

    def _physics_kwargs(self) -> dict[str, Any]:
        decay_v, scav_v = self.decay_spin.value(), float(self.scav_spin.value())
        return {
            "blh_coupled": self.blh_coupled_check.isChecked(),
            "decay_hours": float(decay_v) if decay_v > 0 else None,
            "scavenging_coeff": scav_v if scav_v > 0.0 else None,
            "horizons_h": ((0, 12), (12, 36), (36, 72))
            if self.horizons_check.isChecked()
            else None,
        }

    def _active_tdumps(self) -> list[str]:
        return list(self._tdump_paths) or list(self._last_tdump_paths)

    def _min_h(self) -> int | None:
        """The shortest trajectory to read: the Build page's for files added there, the
        run's own for the files HYSPLIT has just written."""
        if not self._tdump_paths and self._last_tdump_paths:
            return self._run_min_h
        return self.build_min_spin.value() if self.build_min_check.isChecked() else None

    def _phys_no_h(self) -> dict[str, Any]:
        return {k: v for k, v in self._physics_kwargs().items() if k != "horizons_h"}

    def _sync_enabled(self) -> None:
        busy, has_tdumps, has_features = (
            self.runner.busy,
            bool(self._active_tdumps()),
            self.features is not None,
        )
        self.build_btn.setEnabled(not busy and bool(self._tdump_paths))
        self.gdas_btn.setEnabled(not busy)
        self.run_btn.setEnabled(not busy and bool(self.hysplit_exec_edit.text().strip()))
        for b in (self.receptor_btn, self.cluster_btn, self.inv_btn, self.multi_inv_btn):
            b.setEnabled(not busy and has_tdumps)
        self.save_btn.setEnabled(has_features)
        self.send_btn.setEnabled(has_features and self._main is not None)
        self.cancel_btn.setEnabled(busy)

    def _task_started(self, _name: str) -> None:
        for b in self._run_buttons:
            b.setEnabled(False)
        self.cancel_btn.setEnabled(True)

    def _task_finished(self) -> None:
        self._hysplit_stop = None
        self._sync_enabled()

    def _abandon(self) -> None:
        if not self.runner.busy:
            return
        if (stop := self._hysplit_stop) is not None:
            stop.set()
        self.runner.abandon()
        self.statusBar().showMessage(
            "Cancelled — the HYSPLIT run in progress was stopped."
            if stop is not None
            else "Task abandoned — it finishes in the background and its result is discarded."
        )

    def _show_error(self, tb: str) -> None:
        self.notices.notify(
            "task-error",
            f"Task failed: {tb.splitlines()[-1] if tb else 'Unknown error'}",
            kind="error",
        )
        log.error("%s", tb)

    def _regions_or_warn(self) -> tuple[bool, dict | None]:
        try:
            return True, self._merged_regions()
        except Exception as exc:
            self.notices.notify("bad-regions", f"Source regions: {exc}", kind="warn")
            return False, None

    def _run_build(self) -> None:
        if not self._tdump_paths:
            self.notices.notify("no-tdump", "Add at least one tdump file.")
            return
        from normet import build_trajectory_features

        ok, regions = self._regions_or_warn()
        if not ok:
            return
        self._pending_site = self.build_site_edit.text().strip()
        self.runner.submit(
            "build trajectory features",
            build_trajectory_features,
            self._on_build_result,
            self._show_error,
            list(self._tdump_paths),
            source_regions=regions,
            prefix=self.prefix_edit.text() or "traj_",
            physics=True,
            min_hours=self._min_h(),
            **self._physics_kwargs(),
        )

    def _on_build_result(self, result: pd.DataFrame) -> None:
        if result is not None and not result.empty and self._pending_site:
            result = result.copy()
            result.insert(0, "site", self._pending_site)
        self._show_features(result)

    def _show_features(self, result: pd.DataFrame | None) -> None:
        if result is None or result.empty:
            self.tab_features.show_result(
                None, verdict=("warn", "No trajectory features were produced — check the inputs.")
            )
            self.features = None
            self._sync_enabled()
            return
        self.features = result
        self._draw_features(result)
        self._sync_enabled()
        n_sites, n_feats = (
            (result["site"].nunique() if "site" in result.columns else 1),
            _n_features(result),
        )
        self.statusBar().showMessage(
            f"Built {n_feats} transport features for {len(result):,} receptor times{f' across {n_sites} site(s)' if n_sites > 1 else ''}."
        )
        log.info("Built trajectory features: %d rows x %d features", len(result), n_feats)

    def _draw_features(self, result: pd.DataFrame) -> None:
        import matplotlib.pyplot as plt

        plot_cols = [
            c
            for c in result.columns
            if c.endswith(("dist_km", "speed_kmh", "straightness", "inflow_deg"))
        ]
        fig, axes = plt.subplots(
            max(1, len(plot_cols)),
            1,
            figsize=(8, 1.5 * max(1, len(plot_cols)) + 0.4),
            sharex=True,
            squeeze=False,
        )
        has_sites = "site" in result.columns and result["site"].nunique() > 1
        groups, marker, shown = (
            (list(result.groupby("site")) if has_sites else [(None, result)]),
            ("o" if len(result) <= 200 else None),
            [],
        )
        for ax, col in zip(axes.ravel(), plot_cols or [None], strict=False):
            if col is None:
                ax.axis("off")
                continue
            for i, (site, sub) in enumerate(groups):
                ax.plot(
                    sub.index,
                    sub[col],
                    lw=0.8,
                    marker=marker,
                    ms=2.5,
                    color=S.PALETTE[i % len(S.PALETTE)],
                    label=site if has_sites else None,
                )
            ax.set_title(col)
            if col.endswith("inflow_deg"):
                ax.set_ylim(0, 360)
                ax.set_yticks([0, 90, 180, 270, 360], ["N", "E", "S", "W", "N"])
            S.grid(ax)
            if has_sites and col == (plot_cols or [None])[0]:
                S.legend(ax, loc="upper right", ncols=min(4, len(groups)))
            shown.append(ax)
        if shown and isinstance(result.index, pd.DatetimeIndex):
            S.format_time_axis(shown[-1])
        S.outer_ticks(shown)
        site_note = f" ({result['site'].nunique()} sites)" if has_sites else ""
        self.tab_features.show_result(
            fig,
            verdict=(
                "ok",
                f"{_n_features(result)} transport features × {len(result):,} rows{site_note}.",
            ),
            lines=[f"Columns: {', '.join(result.columns)}"],
        )

    def _save_csv(self) -> None:
        if self.features is not None and (
            path := QFileDialog.getSaveFileName(
                self, "Save trajectory features", "normet_traj_features.csv", "CSV (*.csv)"
            )[0]
        ):
            self.features.to_csv(path)
            self.statusBar().showMessage(f"Saved {os.path.basename(path)}")
        self._refocus()

    def _send_to_main(self) -> None:
        if self.features is None or self._main is None:
            return
        if not (n := self._main.merge_trajectory_features(self.features)):
            self.statusBar().showMessage("Nothing joined — the main window says why.")
            return
        self._main.raise_()
        self._main.activateWindow()
        self.statusBar().showMessage(f"Joined onto {n:,} row(s) of the main window's data.")

    def _run_download_gdas(self) -> None:
        if not (cache_dir := self.gdas_dir_edit.text().strip()):
            self.notices.notify("no-cache", "Pick a GDAS1 cache directory.")
            return
        from normet import fetch_gdas1, gdas1_filenames

        d0, d1 = (
            self.gdas_from.date().toString("yyyy-MM-dd"),
            self.gdas_to.date().toString("yyyy-MM-dd"),
        )
        names = gdas1_filenames(d0, d1)
        todo = [n for n in names if not (Path(cache_dir).expanduser() / n).exists()]
        if (
            len(todo) > _ASK_ABOVE_FILES
            and QMessageBox.question(
                self,
                "Download GDAS1",
                f"{len(todo)} weekly GDAS1 file(s) to download, about {_GDAS1_FILE_GB * len(todo):.0f} GB ({len(names) - len(todo)} already in the cache). Go ahead?",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        self.runner.submit(
            "download GDAS1",
            fetch_gdas1,
            self._gdas_done,
            self._show_error,
            d0,
            d1,
            cache_dir,
            on_missing="warn",
        )

    def _gdas_done(self, paths: list[str]) -> None:
        self._set_met_files(paths, "GDAS1 file(s) ready")
        self.statusBar().showMessage(f"Downloaded/cached {len(paths)} GDAS1 file(s).")

    def _choose_met_files(self) -> None:
        if paths := QFileDialog.getOpenFileNames(
            self, "Use existing ARL met files", self.gdas_dir_edit.text(), "All files (*)"
        )[0]:
            self._set_met_files(sorted(paths), "met file(s) chosen")
        self._refocus()

    def _set_met_files(self, paths: list[str], what: str) -> None:
        self._gdas_paths = list(paths)
        self.gdas_hint.setText(
            f"{len(paths)} {what}: {', '.join(os.path.basename(p) for p in paths)}"
        )

    def _run_hysplit(self) -> None:
        if not (exe := self.hysplit_exec_edit.text().strip()):
            self.notices.notify("no-hyts", "Point 'hyts_std' at your HYSPLIT install.")
            return
        if not self._gdas_paths:
            self.notices.notify(
                "no-met", "Download GDAS1 files first, or use existing ARL met files."
            )
            return
        try:
            receptors = self.receptor_table.receptors()
        except ValueError as exc:
            self.notices.notify("bad-receptors", f"Receptor sites: {exc}", kind="warn")
            return
        if not receptors:
            self.notices.notify("no-receptors", "Add at least one receptor site (name, lat, lon).")
            return
        if (span := self._receptor_span()) is None:
            self.notices.notify(
                "no-receptor-times",
                "Load data in the main window first — its dates set the receptor time range.",
            )
            return
        times = list(
            pd.date_range(
                span[0].floor("h"), span[1].ceil("h"), freq=f"{self.time_res_spin.value()}h"
            )
        )
        hours_back, met_files = self.hours_back_spin.value(), list(self._gdas_paths)
        if missing := _missing_gdas1_files(
            met_files, times[0] - pd.Timedelta(hours=hours_back), times[-1]
        ):
            self._suggest_gdas_range()
            shown = ", ".join(missing[:6]) + (", ..." if len(missing) > 6 else "")
            if (
                QMessageBox.question(
                    self,
                    "Meteorology missing",
                    f"The receptor times and their {hours_back}-h backward windows need {len(missing)} GDAS1 file(s) the met files lack: {shown}.\n\nRun anyway? Times no met file covers are skipped, and trajectories that reach into a gap are cut short. (The GDAS1 range above now covers the missing weeks, to download them instead.)",
                )
                != QMessageBox.StandardButton.Yes
            ):
                return
        ok, source_regions = self._regions_or_warn()
        if not ok:
            return
        from normet import run_back_trajectories

        heights_m: list[float] | None = None
        if ht := self.heights_edit.text().strip():
            try:
                heights_m = [float(x.strip()) for x in ht.split(",") if x.strip()]
                if not heights_m or any(h <= 0.0 for h in heights_m):
                    raise ValueError("Heights must be positive numbers.")
            except ValueError as exc:
                self.notices.notify("bad-heights", f"Multi-heights: {exc}", kind="warn")
                return
        height_m, n_workers, phys = (
            float(self.height_spin.value()),
            self.workers_spin.value(),
            self._physics_kwargs(),
        )
        prefix, diagnostics, min_hours = (
            self.prefix_edit.text() or "traj_",
            [n for n, cb in self.diag_checks.items() if cb.isChecked()],
            (hours_back if self.run_min_check.isChecked() else None),
        )
        stop, run_work = threading.Event(), Path(tempfile.mkdtemp(prefix="nm_traj_gui_"))
        self._work_dirs.append(run_work)

        def job() -> pd.DataFrame:
            frames = []
            for i, (name, lat, lon) in enumerate(receptors):
                if stop.is_set():
                    break
                res = run_back_trajectories(
                    times,
                    lat,
                    lon,
                    met_files=met_files,
                    hysplit_exec=exe,
                    height_m=height_m,
                    heights_m=heights_m,
                    hours_back=hours_back,
                    work_dir=run_work / f"{i:02d}_{self._sanitise_site(name) or 'site'}",
                    diagnostics=diagnostics,
                    source_regions=source_regions,
                    prefix=prefix,
                    physics=True,
                    min_hours=min_hours,
                    n_workers=n_workers,
                    stop=stop,
                    **phys,
                )
                if res is not None and not res.empty:
                    res = res.copy()
                    res.insert(0, "site", name)
                    frames.append(res)
            self._last_tdump_paths = sorted(str(p) for p in run_work.rglob("tdump_*"))
            self._run_min_h = min_hours
            return (
                (pd.concat(frames) if len(frames) > 1 else frames[0]) if frames else pd.DataFrame()
            )

        prev_stop = getattr(self, "_hysplit_stop", None)
        self._hysplit_stop = stop
        if not self.runner.submit(
            f"run HYSPLIT back-trajectories ({len(receptors)} site(s), {len(times)} time(s))",
            job,
            self._show_features,
            self._show_error,
        ):
            self._hysplit_stop = prev_stop

    def _pick_target_frame(self) -> tuple[pd.DataFrame, str, str] | None:
        if (main := self._main) is None:
            return None
        mode, norm_df = (
            self.receptor_source_combo.currentText(),
            getattr(main, "results", {}).get("normalise"),
        )
        if (
            (mode.startswith("de-weathered") or mode.startswith("auto"))
            and isinstance(norm_df, pd.DataFrame)
            and "normalised" in norm_df.columns
        ):
            return norm_df, "normalised", "de-weathered normalised"
        if getattr(main, "df_raw", None) is not None and hasattr(main, "target_combo"):
            tgt = main.target_combo.currentText()
            if tgt in main.df_raw.columns and "date" in main.df_raw.columns:
                return main.df_raw, tgt, tgt
        return None

    def _analysis_target_series(self) -> tuple[pd.Series, str] | None:
        if (picked := self._pick_target_frame()) is None:
            return None
        frame, col, label = picked
        if col == "normalised":
            s = pd.to_numeric(frame[col], errors="coerce").dropna()
        else:
            s = pd.Series(
                pd.to_numeric(frame[col], errors="coerce").to_numpy(),
                index=pd.to_datetime(frame["date"], errors="coerce"),
                name=col,
            )
            s = s[s.index.notna()].dropna()
        if s.empty:
            return None
        if hasattr(self._main, "_zone"):
            from normet.io.tables import clock_to_utc

            s.index = pd.DatetimeIndex(clock_to_utc(s.index.to_series(), self._main._zone()))
        return s.sort_index(), label

    def _finish_analysis(self, tab: CanvasTab, fig: Any, status: str, **kw: Any) -> None:
        tab.show_result(fig, **kw)
        self.tabs.setCurrentWidget(tab)
        self.statusBar().showMessage(status)

    def _run_receptor_grid(self) -> None:
        if not (tdumps := self._active_tdumps()):
            self.notices.notify("no-tdump", "Add tdump files or run HYSPLIT first.")
            return
        if (tgt_info := self._analysis_target_series()) is None:
            self.notices.notify(
                "no-target-series", "Load data (or run normalisation) in the main window first."
            )
            return
        ok, regions = self._regions_or_warn()
        if not ok:
            return
        series, tgt_label = tgt_info
        method, grid_res, min_h, phys = (
            self.receptor_method.currentText(),
            float(self.grid_res_spin.value()),
            self._min_h(),
            self._phys_no_h(),
        )

        def job():
            from normet import gridded_receptor_model, read_trajectory_endpoints

            return gridded_receptor_model(
                read_trajectory_endpoints(tdumps, min_hours=min_h),
                series,
                method=method,
                grid_res=grid_res,
                **phys,
            )

        self._pending_analysis_ctx = (regions, tgt_label)
        self.runner.submit(
            f"receptor map ({method.upper()})", job, self._receptor_grid_done, self._show_error
        )

    def _receptor_grid_done(self, grid: Any) -> None:
        from normet import plot_receptor_grid

        regions, tgt_label = getattr(self, "_pending_analysis_ctx", (None, ""))
        fig = plot_receptor_grid(
            grid,
            regions=regions,
            title=f"{grid.method.upper()} ({tgt_label}) — {grid.n_matched_trajectories} trajectories",
        )
        rows = [
            [
                f"{r['lat']:.2f}",
                f"{r['lon']:.2f}",
                f"{r['weighted']:.2f}",
                f"{r['exposure']:.1f}",
                int(r["count"]),
            ]
            for _, r in grid.to_dataframe().head(12).iterrows()
        ]
        self._finish_analysis(
            self.tab_receptor,
            fig,
            f"{grid.method.upper()} receptor map done.",
            verdict=(
                "ok",
                f"{grid.method.upper()} mapped {grid.n_matched_trajectories} trajectories onto {len(grid.to_dataframe())} grid cells.",
            ),
            header=["Lat", "Lon", "Weighted", "Exposure", "Trajs"],
            rows=rows,
        )

    def _run_clusters(self) -> None:
        if not (tdumps := self._active_tdumps()):
            self.notices.notify("no-tdump", "Add tdump files or run HYSPLIT first.")
            return
        k_val, min_h = self.cluster_k_spin.value(), self._min_h()
        n_clusters = int(k_val) if k_val >= 2 else None
        series = tgt[0] if (tgt := self._analysis_target_series()) is not None else None

        def job():
            from normet import cluster_trajectories, read_trajectory_endpoints

            return cluster_trajectories(
                read_trajectory_endpoints(tdumps, min_hours=min_h),
                n_clusters=n_clusters,
                series=series,
            )

        self.runner.submit("cluster trajectories", job, self._clusters_done, self._show_error)

    def _clusters_done(self, res: Any) -> None:
        from normet import plot_trajectory_clusters

        has_t = "target_mean" in res.summary.columns
        header = ["Cluster", "Trajectories", "Share", "Dist (km)", "Inflow (°)"] + (
            ["Target mean"] if has_t else []
        )
        rows = [
            [
                f"C{int(r['cluster'])}",
                int(r["n_trajectories"]),
                f"{100.0 * r['freq']:.1f}%",
                f"{r['mean_dist_km']:.1f}",
                f"{r['mean_inflow_deg']:.0f}°",
            ]
            + ([f"{r['target_mean']:.2f}" if pd.notna(r["target_mean"]) else "—"] if has_t else [])
            for _, r in res.summary.iterrows()
        ]
        self._finish_analysis(
            self.tab_clusters,
            plot_trajectory_clusters(res),
            f"Trajectory clustering done (k={res.n_clusters}).",
            verdict=(
                "ok",
                f"Grouped {int(res.summary['n_trajectories'].sum())} trajectories into {res.n_clusters} air-mass clusters.",
            ),
            header=header,
            rows=rows,
        )

    def _run_inversion(self) -> None:
        if not (tdumps := self._active_tdumps()):
            self.notices.notify("no-tdump", "Add tdump files or run HYSPLIT first.")
            return
        if (tgt_info := self._analysis_target_series()) is None:
            self.notices.notify(
                "no-target-series", "Load data (or run normalisation) in the main window first."
            )
            return
        ok, regions = self._regions_or_warn()
        if not ok:
            return
        if not regions:
            self.notices.notify(
                "no-regions",
                "Define at least one source region for footprint inversion.",
                kind="warn",
            )
            return
        series, tgt_label = tgt_info
        min_h, phys = self._min_h(), self._phys_no_h()

        def job():
            from normet import (
                build_footprint_matrix,
                invert_source_footprints,
                read_trajectory_endpoints,
            )

            return invert_source_footprints(
                build_footprint_matrix(
                    read_trajectory_endpoints(tdumps, min_hours=min_h), regions, **phys
                ),
                series,
            )

        self._pending_inv_label = tgt_label
        self.runner.submit("invert source footprints", job, self._inversion_done, self._show_error)

    def _inversion_done(self, inv: Any) -> None:
        from normet import plot_footprint_inversion

        fig = plot_footprint_inversion(
            inv, title=f"Source footprint inversion ({getattr(self, '_pending_inv_label', '')})"
        )
        rows = [
            [
                str(r["region"]),
                f"{r['beta']:.3f}",
                f"[{r['beta_ci_low']:.3f}, {r['beta_ci_high']:.3f}]"
                if pd.notna(r["beta_ci_low"])
                else "—",
                f"{r['mean_contribution']:.2f}",
                f"{100.0 * r['share_of_transport']:.1f}%"
                if pd.notna(r["share_of_transport"])
                else "—",
            ]
            for _, r in inv.regions.sort_values("mean_contribution", ascending=False).iterrows()
        ]
        self._finish_analysis(
            self.tab_inversion,
            fig,
            "Footprint inversion done.",
            verdict=(
                "ok",
                f"Background={inv.intercept:.2f}, R²={inv.r2:.3f}, RMSE={inv.rmse:.2f} (n={inv.n_obs}).",
            ),
            header=["Region", "Beta", "95% CI", "Mean contrib", "Transport share"],
            rows=rows,
        )

    def _tdump_site_groups(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = {}
        fallback, paths = self.build_site_edit.text().strip(), self._active_tdumps()
        single_dir = len({str(Path(p).parent) for p in paths}) == 1
        for p in paths:
            parent = Path(p).parent
            m = re.match(r"^\d+_(.*)$", parent.name)
            label = m.group(1) if m and m.group(1) else (fallback if single_dir else parent.name)
            groups.setdefault(
                (fallback or "site") if not label or label == "site" else label, []
            ).append(p)
        return groups

    @staticmethod
    def _sanitise_site(name: str) -> str:
        return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)

    def _match_site_groups(
        self, groups: dict[str, list[str]], data_sites: list[str]
    ) -> tuple[dict[str, list[str]], list[str]]:
        by_safe, matched, unmatched = {self._sanitise_site(s): s for s in data_sites}, {}, []
        for label, files in groups.items():
            if (site := label if label in data_sites else by_safe.get(label)) is None:
                unmatched.append(label)
            else:
                matched[site] = files
        return matched, unmatched

    def _multisite_target_frame(self) -> tuple[pd.DataFrame, str, str] | None:
        if (picked := self._pick_target_frame()) is None:
            return None
        frame, col, label = picked[0].copy(), picked[1], picked[2]
        if "date" not in frame.columns and isinstance(frame.index, pd.DatetimeIndex):
            frame["date"] = frame.index
        if "site" not in frame.columns or "date" not in frame.columns:
            return None
        frame = frame[pd.to_datetime(frame["date"], errors="coerce").notna()].copy()
        if frame.empty:
            return None
        if hasattr(self._main, "_zone"):
            from normet.io.tables import clock_to_utc

            frame["date"] = clock_to_utc(frame["date"], self._main._zone()).to_numpy()
        out = pd.DataFrame(
            {
                "date": pd.to_datetime(frame["date"]).to_numpy(),
                "site": frame["site"].astype(str).to_numpy(),
                col: pd.to_numeric(frame[col], errors="coerce").to_numpy(),
            }
        )
        out = out[out[col].notna()]
        return (out, col, label) if not out.empty else None

    def _run_multisite_inversion(self) -> None:
        if not self._active_tdumps():
            self.notices.notify("no-tdump", "Add tdump files or run HYSPLIT first.")
            return
        if (tgt := self._multisite_target_frame()) is None:
            self.notices.notify(
                "no-multisite-series",
                "Multi-site inversion needs a main table with 'date', 'site' and a target column (and, for de-weathered input, a 'normalise' result that keeps 'site').",
            )
            return
        frame, value_col, label = tgt
        groups, data_sites = (
            self._tdump_site_groups(),
            sorted(str(s) for s in frame["site"].unique()),
        )
        matched, unmatched = self._match_site_groups(groups, data_sites)
        missing = [s for s in data_sites if s not in matched]
        if len(matched) < 2:
            self.notices.notify(
                "multisite-needs-two",
                f"Multi-site inversion needs at least two receptor directories in the tdump list matched to data sites. tdump labels: {sorted(groups)}; data sites: {data_sites}.",
                kind="warn",
            )
            return
        ok, regions = self._regions_or_warn()
        if not ok:
            return
        if not regions:
            self.notices.notify(
                "no-regions",
                "Define at least one source region for footprint inversion.",
                kind="warn",
            )
            return
        if unmatched:
            log.warning("Multisite inversion: unmatched tdump directories %s", unmatched)
        if missing:
            log.warning("Multisite inversion: data sites without tdump files %s", missing)
        min_h, phys = self._min_h(), self._phys_no_h()
        series_by_site = {
            site: sub[["date", value_col]]
            for site, sub in frame.groupby("site")
            if str(site) in matched
        }

        def job():
            from normet import (
                build_footprint_matrix,
                invert_multisite_footprints,
                read_trajectory_endpoints,
            )

            fps = {
                site: build_footprint_matrix(
                    read_trajectory_endpoints(files, min_hours=min_h, site=site), regions, **phys
                )
                for site, files in matched.items()
            }
            # Every column of the matrix, the footprint outside all regions included.
            return invert_multisite_footprints(fps, series_by_site, value_col=value_col)

        self._pending_multisite_label = f"{label}, {len(matched)} sites" + (
            f" (+{len(missing)} unmatched)" if missing else ""
        )
        self.runner.submit(
            f"invert multiple receptor sites ({len(matched)} sites)",
            job,
            self._multisite_inversion_done,
            self._show_error,
        )

    def _multisite_inversion_done(self, inv: Any) -> None:
        import matplotlib.pyplot as plt

        reg = inv.regions.sort_values("mean_contribution", ascending=True).reset_index(drop=True)
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained")
        ypos = list(range(len(reg)))
        ax_l.barh(ypos, reg["mean_contribution"], color=S.PALETTE[0], alpha=0.85)
        ax_l.set_yticks(ypos, [str(r) for r in reg["region"]])
        ax_l.set_xlabel("Mean contribution")
        ax_l.set_title("Shared regional sources")
        S.grid(ax_l)
        contrib = inv.contributions
        for i, (site, sub) in enumerate(contrib.groupby("site")):
            ax_r.scatter(
                sub["observed"],
                sub["predicted"],
                s=9,
                alpha=0.6,
                color=S.PALETTE[i % len(S.PALETTE)],
                label=str(site),
            )
        vals = pd.concat([contrib["observed"], contrib["predicted"]], ignore_index=True)
        if len(vals):
            lo, hi = float(vals.min()), float(vals.max())
            pad = 0.05 * (hi - lo or 1.0)
            lim = (lo - pad, hi + pad)
            ax_r.plot(lim, lim, color="0.45", lw=0.8)
            ax_r.set_xlim(lim)
            ax_r.set_ylim(lim)
        ax_r.set_xlabel("Observed")
        ax_r.set_ylabel("Predicted")
        ax_r.set_title("Per-site fit")
        S.legend(ax_r, loc="upper left")
        S.grid(ax_r)
        fig.suptitle(
            f"Multi-site footprint inversion ({getattr(self, '_pending_multisite_label', '')})",
            fontsize=10,
        )
        rows = [
            [
                str(r["site"]),
                f"{int(r['n_obs'])}",
                f"{r['intercept']:.2f}",
                f"{r['rmse']:.2f}",
                f"{r['r2']:.3f}" if pd.notna(r["r2"]) else "—",
            ]
            for _, r in inv.site_metrics.sort_values("site").iterrows()
        ]
        self._finish_analysis(
            self.tab_inversion,
            fig,
            "Multi-site footprint inversion done.",
            verdict=(
                "ok",
                f"R²={inv.r2:.3f}, RMSE={inv.rmse:.2f}, n={inv.n_obs} across {len(inv.site_metrics)} sites (alpha={inv.alpha:.3g}).",
            ),
            lines=[
                "Region contributions: "
                + ", ".join(
                    f"{r['region']} {r['mean_contribution']:.2f}"
                    for _, r in inv.regions.sort_values(
                        "mean_contribution", ascending=False
                    ).iterrows()
                )
            ],
            header=["Site", "n", "Background", "RMSE", "R²"],
            rows=rows,
        )

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._hysplit_stop is not None:
            self._hysplit_stop.set()
        self.runner.shutdown(wait_ms=5000)
        for wd in getattr(self, "_work_dirs", []):
            shutil.rmtree(wd, ignore_errors=True)
        # The window opens again with its state: its files are gone.
        self._work_dirs, self._last_tdump_paths, self._run_min_h = [], [], None
        super().closeEvent(event)
