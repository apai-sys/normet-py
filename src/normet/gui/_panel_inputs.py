"""The Data and Columns boxes: loading a table and choosing what to model.

The left panel's Data page, with everything that reacts to it -- the table loader
(:func:`normet.io.read_time_series`: text, Excel, Parquet, Feather or JSON, its times
however written, put on UTC from the time zone chosen), the examples (``._examples``,
offered under File → Load Example and on the welcome), the
drag-and-drop handlers and the target series preview.
A mixin of :class:`~.main_window.MainWindow`: the widgets it creates are
attributes of the window, which is how the run handlers reach them.
"""

from __future__ import annotations

import logging
import os

import pandas as pd
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from normet.io.tables import TABLE_SUFFIXES
from normet.utils.columns import is_met

from . import _settings, commandlog
from ._errors import read_error
from ._lists import ALL_TIP, _checked_items, _fill_checklist, _toggle_all
from ._widgets import NoWheelComboBox, NoWheelDoubleSpinBox, hint_label

log = logging.getLogger(__name__)

#: What Open Data… offers, by kind.
TABLE_FILTER = (
    "Tables (*.csv *.txt *.tsv *.dat *.gz *.xlsx *.xlsm *.xls *.parquet *.feather *.json);;"
    "CSV and text (*.csv *.txt *.tsv *.dat *.gz);;Excel (*.xlsx *.xlsm *.xls);;"
    "Parquet, Feather, JSON (*.parquet *.feather *.json);;All files (*)"
)

#: The clocks a table can be kept on: (what the list shows, the IANA zone). The
#: meteorology joined to a table -- ERA5, Open-Meteo, HYSPLIT -- is on UTC.
ZONES: tuple[tuple[str, str], ...] = (
    ("UTC (as recorded)", "UTC"),
    ("UK — Europe/London (GMT/BST)", "Europe/London"),
    ("Central Europe — Europe/Paris (CET/CEST)", "Europe/Paris"),
    ("China — Asia/Shanghai (UTC+8)", "Asia/Shanghai"),
    ("Hong Kong — Asia/Hong_Kong (UTC+8)", "Asia/Hong_Kong"),
    ("Taiwan — Asia/Taipei (UTC+8)", "Asia/Taipei"),
    ("Japan — Asia/Tokyo (UTC+9)", "Asia/Tokyo"),
    ("Korea — Asia/Seoul (UTC+9)", "Asia/Seoul"),
    ("India — Asia/Kolkata (UTC+5:30)", "Asia/Kolkata"),
    ("US Eastern — America/New_York", "America/New_York"),
    ("US Central — America/Chicago", "America/Chicago"),
    ("US Mountain — America/Denver", "America/Denver"),
    ("US Pacific — America/Los_Angeles", "America/Los_Angeles"),
    ("Australia East — Australia/Sydney", "Australia/Sydney"),
    ("UTC+8, no summer time — Etc/GMT-8", "Etc/GMT-8"),
    ("UTC−5, no summer time — Etc/GMT+5", "Etc/GMT+5"),
)
ZONE_PREF = "data_time_zone"


class InputsMixin(QMainWindow):
    def _build_data_box(self) -> QGroupBox:
        """Data: open a table, and the clock its times are kept on. The examples are under
        File → Load Example and on the welcome."""
        from PySide6.QtCore import QSettings

        box = QGroupBox("Data")
        dv = QVBoxLayout(box)
        self.file_btn = QPushButton("Open Data…")
        self.file_btn.setToolTip(
            "Load a time series: CSV or other delimited text, Excel, Parquet, Feather or "
            "JSON, with its times in a column (date, datetime, timestamp, time …) or in "
            "year, month, day and hour columns, written in any of the usual ways. You can "
            "also drop a file onto the window."
        )
        self.file_btn.clicked.connect(self._open_csv)
        dv.addWidget(self.file_btn)
        self.attach_btn = QPushButton("Attach meteorology…")
        self.attach_btn.setToolTip(
            "Read a second table of meteorology (for example a station's measured wind) "
            "and join its columns to the open table by timestamp, as the Data Studio's "
            "fetched meteorology is joined. Times are read on the time zone chosen above; "
            "columns already in the table are left as they are; rows without a match stay "
            "empty. Attach the meteorology before training."
        )
        self.attach_btn.clicked.connect(self._attach_met_dialog)
        dv.addWidget(self.attach_btn)
        self.file_label = hint_label("No data loaded", small=False)
        dv.addWidget(self.file_label)
        zone_row = QHBoxLayout()
        zone_row.setContentsMargins(0, 0, 0, 0)
        zone_row.addWidget(QLabel("Time zone"))
        self.zone_combo = NoWheelComboBox()
        # Its width from the panel, not from its longest zone: the list opens wider.
        self.zone_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.zone_combo.setMinimumContentsLength(10)
        for text, zone in ZONES:
            self.zone_combo.addItem(text, zone)
        self.zone_combo.setToolTip(
            "The clock the analysis keeps, and its figures and tables show: the site's local "
            "time, or UTC. A table's times written without an offset are taken to be on it; "
            "times written with one (+08:00) are put on it. The hour and weekday the model "
            "learns from are then the site's own, so a rush hour stays at its hour through "
            "summer time. Meteorology and trajectories fetched on UTC (the Data and "
            "Transport Studios) are put on this clock as they are joined."
        )
        kept = str(QSettings("apai-sys", "normet-gui").value(ZONE_PREF, "UTC"))
        self.zone_combo.setCurrentIndex(max(0, self.zone_combo.findData(kept)))
        self.zone_combo.currentIndexChanged.connect(self._zone_changed)
        zone_row.addWidget(self.zone_combo, 1)
        dv.addLayout(zone_row)
        self.dates_label = hint_label("")
        self.dates_label.setVisible(False)
        dv.addWidget(self.dates_label)
        #: The file the table on screen was read from, read again when the zone changes.
        self._data_path: str | None = None
        #: Meteorology attached to it since it was read: (path, columns), joined again
        #: when the zone changes and the base file is read on the new clock.
        self._met_attachments: list[tuple[str, list[str]]] = []
        return box

    def _zone(self) -> str:
        return str(self.zone_combo.currentData() or "UTC")

    def _zone_changed(self, _index: int) -> None:
        """Another clock chosen: kept for the next session, and the open file read again
        on it (the model and results go with the old times). Meteorology attached to it
        is read on the same clock and joined again."""
        from PySide6.QtCore import QSettings

        QSettings("apai-sys", "normet-gui").setValue(ZONE_PREF, self._zone())
        if self._data_path is not None and self.df_raw is not None:
            attachments = list(self._met_attachments)
            self.load_csv(self._data_path)
            for path, _columns in attachments:
                # Recorded again: load_csv has just logged the base table read on the
                # new clock, so the session's script must join the meteorology on that
                # clock too -- an unrecorded re-attach would leave the log's table
                # without the columns the screen has.
                self.attach_met(path, record=True)

    def _build_columns_box(self) -> QGroupBox:
        """Columns: the target series and the predictors ticked for the model."""
        box = QGroupBox("Columns")
        cv = QVBoxLayout(box)
        cv.addWidget(QLabel("Target (pollutant)"))
        self.target_combo = NoWheelComboBox()
        self.target_combo.setToolTip("The variable to model and normalise.")
        self.target_combo.currentTextChanged.connect(self._target_changed)
        cv.addWidget(self.target_combo)
        cv.addWidget(QLabel("Features (predictors)"))
        self.feature_list = QListWidget()
        self.feature_list.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.feature_list.setToolTip(
            "Tick the meteorological (and other) predictors for the model."
        )
        self.feature_list.setMinimumHeight(140)
        self.feature_list.setMaximumHeight(200)
        cv.addWidget(self.feature_list)
        btn_row = QHBoxLayout()
        b_all = QPushButton("All")
        b_all.setToolTip(ALL_TIP)
        b_met = QPushButton("Met only")
        b_met.setToolTip("Tick only the recognised meteorological variables.")
        b_all.clicked.connect(lambda: _toggle_all(self.feature_list))
        b_met.clicked.connect(self._check_met_only)
        btn_row.addWidget(b_all)
        btn_row.addWidget(b_met)
        cv.addLayout(btn_row)
        cv.addWidget(
            hint_label(
                "Time features (date_unix, day_julian, weekday, hour) are added automatically."
            )
        )
        return box

    def _open_csv(self) -> None:
        from .uilang import pref

        path, _ = QFileDialog.getOpenFileName(self, "Open data", pref("last_dir", ""), TABLE_FILTER)
        if path:
            self.load_csv(path, remember=True)

    def _attach_met_dialog(self) -> None:
        from .uilang import pref

        path, _ = QFileDialog.getOpenFileName(
            self, "Attach meteorology", pref("last_dir", ""), TABLE_FILTER
        )
        if path:
            self.attach_met(path)

    def attach_met(self, path: str, *, record: bool = True) -> None:
        """Join a second table's columns to the open table by timestamp -- a station's
        measured wind, a meteorology file kept apart from the observations.

        Its times are read on the time zone chosen for the open table. A column the
        table already has is left as it is (the table's own measured value wins over
        the attached file's); the others are left-joined, so a timestamp the attached
        table does not cover stays empty. The rows left out by the Exclude box stay
        left out, and the table on screen is the attached one -- the model and its
        results were made on the table before, so they are cleared.
        """
        from normet.io import read_time_series

        if self.df_loaded is None:
            QMessageBox.warning(
                self, "No data loaded", "Open the observations first, then attach meteorology."
            )
            return
        try:
            met = read_time_series(path, zone=self._zone())
        except ValueError as exc:
            QMessageBox.warning(self, "No times found", str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - a file pandas cannot read, said as it is
            QMessageBox.critical(self, "Failed to read the meteorology", read_error(path, exc))
            return

        base = self.df_loaded
        met = met.dropna(subset=["date"]).drop_duplicates("date").set_index("date")
        new_cols = [c for c in met.columns if c not in base.columns]
        skipped = [c for c in met.columns if c in base.columns]
        if not new_cols:
            QMessageBox.warning(
                self,
                "Nothing to attach",
                f"Every column of {os.path.basename(path)} is already in the table "
                f"({', '.join(skipped)}). The table's own values are kept.",
            )
            return

        old_exclusions = list(self.exclusions)
        old_target = self.target_combo.currentText()
        old_features = set(self._selected_features())
        base_label = os.path.basename(self._data_path) if self._data_path else "table"
        merged = base.merge(
            met[new_cols].reset_index(), on="date", how="left", validate="many_to_one"
        )
        merged.attrs = dict(base.attrs)
        matched = int(merged["date"].isin(met.index).sum())

        self._ingest(merged, f"{base_label} + {os.path.basename(path)}")
        self._show_dates(merged)
        # The target and predictors chosen before the attach stand; a newly attached
        # meteorological column is ticked, since attaching it is why it is here.
        if old_target and self.target_combo.findText(old_target) >= 0:
            self.target_combo.setCurrentText(old_target)
        available = [self.feature_list.item(i).text() for i in range(self.feature_list.count())]
        new_met = {c for c in new_cols if is_met(c)}
        ticked = old_features | new_met
        ticked.discard(self.target_combo.currentText())
        _fill_checklist(self.feature_list, available, ticked)
        if old_exclusions:
            from ._data_tab import excluded_mask, parse_exclusions

            mask = excluded_mask(self.df_loaded["date"], parse_exclusions(old_exclusions))
            self.exclusions = old_exclusions
            self.df_raw = (
                self.df_loaded[~mask].reset_index(drop=True) if mask.any() else self.df_loaded
            )
            self._say_rows()
        self._met_attachments.append((os.path.abspath(path), new_cols))
        if record:
            self._log_command(
                commandlog.attach_table(
                    os.path.abspath(path), self._zone(), new_cols, old_exclusions
                )
            )
        covered = matched / len(merged) * 100 if len(merged) else 0.0
        extra = f"; kept the table's own {', '.join(skipped)}" if skipped else ""
        self.statusBar().showMessage(
            f"Attached {', '.join(new_cols)} from {os.path.basename(path)}: "
            f"{matched:,} of {len(merged):,} timestamps matched ({covered:.1f}%){extra}. "
            "Train the model again to use them."
        )
        log.info(
            "Attached %s to %s: %d/%d timestamps matched; skipped %s",
            path,
            base_label,
            matched,
            len(merged),
            skipped,
        )

    def load_example(self, key: str = "synthetic") -> None:
        """An example (``._examples.EXAMPLES``), opened with its target and predictors set
        as its source sets them."""
        from ._examples import EXAMPLES

        ex = EXAMPLES[key]
        df = ex.load()
        self._data_path = None
        self._ingest(df, ex.title)
        self._show_dates(None)
        if ex.target in df.columns:
            self.target_combo.setCurrentText(ex.target)
        if ex.features is not None:
            numeric = [self.feature_list.item(i).text() for i in range(self.feature_list.count())]
            _fill_checklist(self.feature_list, numeric, set(ex.features))
        self._log_command(commandlog.load_example(ex))
        self.statusBar().showMessage(
            f"{ex.title}: set up as {ex.source} — check the target and features, then "
            "▶ Train model."
        )

    def load_benchmark(self) -> None:
        """Generate a synthetic benchmark (families F1-F5) with known ground truth."""
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QSpinBox

        from ..eval.benchmarks import make_synthetic_benchmark

        dialog = QDialog(self)
        dialog.setWindowTitle("Synthetic benchmark")
        form = QFormLayout(dialog)
        family = NoWheelComboBox()
        family.addItems(
            [
                "F1_additive",
                "F2_multiplicative",
                "F3_titration",
                "F4_nonstationary",
                "F5_transport",
                "F6_interaction_dial",
            ]
        )
        family.setToolTip(
            "F1 additive weather; F2 multiplicative; F3 nonlinear titration;\n"
            "F4 non-stationary; F5 intermittent transport; F6 a meteorological\n"
            "x emission interaction dial (0 separable, 1 strongly interacting)."
        )
        days = QSpinBox()
        days.setRange(30, 3650)
        days.setValue(180)
        seed = QSpinBox()
        seed.setRange(0, 2_147_483_647)
        seed.setValue(42)
        interaction = NoWheelDoubleSpinBox()
        interaction.setRange(0.0, 1.0)
        interaction.setDecimals(2)
        interaction.setSingleStep(0.1)
        interaction.setValue(0.5)
        interaction.setToolTip(
            "F6 only: how strongly the weather multiplies the emission term.\n"
            "0 is additive (a method should recover the event), 1 is strongly\n"
            "interacting (every method should struggle)."
        )
        floor_clip = NoWheelDoubleSpinBox()
        floor_clip.setRange(0.0, 1.0)
        floor_clip.setDecimals(2)
        floor_clip.setSingleStep(0.05)
        floor_clip.setValue(0.0)
        floor_clip.setToolTip(
            "F6 only: quantile of the record at which concentrations are\n"
            "clipped, so part of the series sits on a floor (0 = no clipping)."
        )

        def _f6_only(enabled: bool) -> None:
            """The interaction dial's own knobs matter only for F6."""
            interaction.setEnabled(enabled)
            floor_clip.setEnabled(enabled)

        family.currentTextChanged.connect(lambda text: _f6_only(text == "F6_interaction_dial"))
        _f6_only(False)
        form.addRow("Family", family)
        form.addRow("Days", days)
        form.addRow("Seed", seed)
        form.addRow("Interaction λ", interaction)
        form.addRow("Floor clip q", floor_clip)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        bench = make_synthetic_benchmark(
            family.currentText(),
            n_days=days.value(),
            seed=seed.value(),
            interaction_lambda=interaction.value(),
            floor_clip_quantile=floor_clip.value(),
        )
        self._data_path = None
        self._ingest(bench.df, f"Synthetic benchmark {bench.family}")
        self._benchmark = bench
        self._show_dates(None)
        self.target_combo.setCurrentText(bench.target)
        numeric = [self.feature_list.item(i).text() for i in range(self.feature_list.count())]
        _fill_checklist(self.feature_list, numeric, set(bench.met_covariates))
        self.statusBar().showMessage(
            f"{bench.family}: truth is known ({bench.metadata.get('n_days')} days); "
            "train, normalise, then File → Score benchmark against it."
        )

    def score_benchmark(self) -> None:
        """Score the current normalisation against the loaded benchmark's truth."""
        from ..eval.benchmarks import evaluate_benchmark

        bench = getattr(self, "_benchmark", None)
        if bench is None:
            QMessageBox.information(
                self,
                "No benchmark",
                "Load one first: File → Load Example → Synthetic benchmark…",
            )
            return
        result = self.results.get("normalise")
        if result is None:
            QMessageBox.information(
                self,
                "Nothing to score",
                "Run the normalisation first; its 'normalised' column is scored.",
            )
            return
        answer = QMessageBox.question(
            self,
            "Shuffle control",
            "Also run the shuffle control?\n\n"
            "A second scoring pass with the weather shuffled: what the method reaches "
            "with no real weather signal is the baseline its score should beat.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        try:
            scores = evaluate_benchmark(
                bench,
                result,
                col="normalised",
                shuffle_control=answer == QMessageBox.StandardButton.Yes,
            )
        except (KeyError, ValueError) as exc:
            QMessageBox.warning(self, "Benchmark", str(exc))
            return
        lines = [
            f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}"
            for key, value in scores.items()
        ]
        QMessageBox.information(self, "Benchmark scores", "\n".join(lines))
        self.statusBar().showMessage(f"Benchmark {bench.family} scored against known truth.")

    def add_met_features(self) -> None:
        """Add derived physics columns (ventilation, VPD, wind, ODE memory, stability proxies)."""
        from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QLabel, QVBoxLayout

        from normet import add_met_physics_features

        if self.df_raw is None:
            QMessageBox.information(
                self, "No data", "Load a table first; physics features are derived from it."
            )
            return
        has_site = "site" in self.df_raw.columns
        dlg = QDialog(self)
        dlg.setWindowTitle("Meteorological physics features")
        lay = QVBoxLayout(dlg)
        lay.addWidget(
            QLabel(
                "Derive physical features (wind u/v, ventilation ws·blh, VPD)"
                + (" per site:" if has_site else ":")
            )
        )
        mem_chk = QCheckBox("Causal ODE memory (stagnation, photochemical dose, wet scavenging)")
        stab_chk = QCheckBox(
            "Nocturnal stability & thermal proxies (cooling rate, DTR, shear proxy, HDD/CDD)"
        )
        stab_chk.setChecked(True)
        lay.addWidget(mem_chk)
        lay.addWidget(stab_chk)
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        enriched = add_met_physics_features(
            self.df_raw,
            include_memory=mem_chk.isChecked(),
            include_stability=stab_chk.isChecked(),
            group_col="site" if has_site else None,
        )
        added = [c for c in enriched.columns if c not in self.df_raw.columns]
        if not added:
            QMessageBox.information(
                self,
                "Nothing derived",
                "The table lacks the conventional meteorology columns "
                "(ws/wd/blh/t2m/rh/d2m/ssrd/tp), so no feature could be computed.",
            )
            return
        self._ingest(enriched, f"physics features (+{len(added)})")
        self.statusBar().showMessage(f"Added physics features: {', '.join(added)}.")

    def calibrate_met_dialog(self) -> None:
        """File → Calibrate met errors (EIV): Regression Calibration on the loaded table."""
        from PySide6.QtWidgets import (
            QCheckBox,
            QComboBox,
            QDialog,
            QDialogButtonBox,
            QFormLayout,
            QLabel,
            QVBoxLayout,
        )

        from normet import calibrate_met_errors

        if self.df_raw is None:
            QMessageBox.information(
                self, "No data", "Load a table carrying both the noisy and reference columns first."
            )
            return
        numeric = [c for c in self.df_raw.columns if pd.api.types.is_numeric_dtype(self.df_raw[c])]
        if len(numeric) < 2:
            QMessageBox.information(
                self,
                "Insufficient columns",
                "Need at least two numeric columns (noisy covariate + validation reference).",
            )
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Calibrate meteorological errors (Regression Calibration)")
        lay = QVBoxLayout(dlg)
        lay.addWidget(
            QLabel(
                "Calibrate a noisy reanalysis covariate (e.g. ERA5 blh) against a sparse "
                "validation column (e.g. radiosonde/ceilometer BLH) to convert classical EIV "
                "into zero-attenuation Berkson error."
            )
        )
        form = QFormLayout()
        met_combo = QComboBox()
        met_combo.addItems(numeric)
        if "blh" in numeric:
            met_combo.setCurrentText("blh")
        ref_combo = QComboBox()
        ref_combo.addItems(numeric)
        for cand in numeric:
            if any(tok in cand.lower() for tok in ("sonde", "lidar", "ref", "obs", "true")):
                ref_combo.setCurrentText(cand)
                break
        log_chk = QCheckBox("Calibrate in log space (strictly positive variables like BLH)")
        log_chk.setChecked(True)
        rep_chk = QCheckBox("Replace column in place (archive original as *_raw)")
        form.addRow("Noisy column", met_combo)
        form.addRow("Reference column", ref_combo)
        form.addRow(log_chk)
        form.addRow(rep_chk)
        lay.addLayout(form)
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        met_col = met_combo.currentText()
        ref_col = ref_combo.currentText()
        if met_col == ref_col:
            QMessageBox.warning(self, "Calibration", "Noisy and reference columns must differ.")
            return
        cond = [
            c
            for c in numeric
            if c not in (met_col, ref_col) and c != self.target_combo.currentText()
        ]
        try:
            res = calibrate_met_errors(
                self.df_raw,
                met_col=met_col,
                reference_col=ref_col,
                conditioning_cols=cond[:8],
                log_positive=log_chk.isChecked(),
                replace=rep_chk.isChecked(),
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Calibration failed", str(exc))
            return
        self._ingest(res.df, f"calibrated {res.output_col}")
        QMessageBox.information(self, "Calibration summary", res.summary())
        self.statusBar().showMessage(f"Calibrated {met_col} -> {res.output_col}.")

    def fuse_blh_dialog(self) -> None:
        """Zero-sonde latent BLH RTS Kalman fusion using BLH-independent stability proxies."""
        from PySide6.QtWidgets import (
            QCheckBox,
            QComboBox,
            QDialog,
            QDialogButtonBox,
            QFormLayout,
            QLabel,
            QVBoxLayout,
        )

        from normet import fuse_latent_blh

        if self.df_raw is None:
            QMessageBox.information(
                self, "No data", "Load a table carrying BLH and meteorological columns first."
            )
            return
        numeric = [c for c in self.df_raw.columns if pd.api.types.is_numeric_dtype(self.df_raw[c])]
        if len(numeric) < 2:
            QMessageBox.information(
                self,
                "Insufficient columns",
                "Need at least BLH plus one meteorological stability proxy column.",
            )
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Fuse latent BLH (Zero-Sonde RTS Kalman)")
        lay = QVBoxLayout(dlg)
        lay.addWidget(
            QLabel(
                "Combine noisy reanalysis BLH with BLH-independent nocturnal stability proxies\n"
                "(wind speed, cooling rate, diurnal temp range) via cross-fitted Berkson projection\n"
                "and RTS Kalman smoothing — no radiosonde/ceilometer required."
            )
        )
        form = QFormLayout()
        blh_combo = QComboBox()
        blh_combo.addItems(numeric)
        if "blh" in numeric:
            blh_combo.setCurrentText("blh")
        ws_combo = QComboBox()
        ws_combo.addItems(numeric)
        if "ws" in numeric:
            ws_combo.setCurrentText("ws")
        temp_combo = QComboBox()
        temp_combo.addItems(numeric)
        for cand in ("t2m", "temp", "air_temp", "temperature"):
            if cand in numeric:
                temp_combo.setCurrentText(cand)
                break
        tau_spin = NoWheelDoubleSpinBox()
        tau_spin.setRange(0.5, 48.0)
        tau_spin.setDecimals(1)
        tau_spin.setSingleStep(1.0)
        tau_spin.setValue(4.0)
        tau_spin.setSuffix(" h")
        model_combo = QComboBox()
        model_combo.addItems(["ridge", "lightgbm"])
        rep_chk = QCheckBox("Replace column in place (archive original as *_raw)")
        form.addRow("BLH column", blh_combo)
        form.addRow("Wind speed column", ws_combo)
        form.addRow("Temperature column", temp_combo)
        form.addRow("Kalman τ", tau_spin)
        form.addRow("Proxy model", model_combo)
        form.addRow(rep_chk)
        lay.addLayout(form)
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        blh_col = blh_combo.currentText()
        try:
            res = fuse_latent_blh(
                self.df_raw,
                blh_col=blh_col,
                ws_col=ws_combo.currentText(),
                temp_col=temp_combo.currentText(),
                model_type=model_combo.currentText(),
                kalman_tau_hours=float(tau_spin.value()),
                replace=rep_chk.isChecked(),
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "BLH fusion failed", str(exc))
            return
        self._ingest(res.df, f"fused {res.output_col}")
        QMessageBox.information(self, "Latent BLH fusion summary", res.summary())
        self.statusBar().showMessage(f"Fused {blh_col} -> {res.output_col}.")

    def load_csv(self, path: str, remember: bool = False) -> None:
        """Load the table at *path* (any file :func:`normet.io.read_time_series` reads)
        into the Data tab, its times on UTC from the time zone chosen, and populate the
        column selectors."""
        from normet.io import read_time_series

        try:
            df = read_time_series(path, zone=self._zone())
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "No times found",
                f"{exc}\n\nFor synthetic-control panel data, use the SCM Studio instead "
                "(Analysis → Synthetic Control (SCM) Studio).",
            )
            return
        except Exception as exc:  # noqa: BLE001 - a file pandas cannot read, said as it is
            QMessageBox.critical(self, "Failed to read the file", read_error(path, exc))
            return
        self._data_path = path
        self._ingest(df, os.path.basename(path))
        self._show_dates(df)
        self._log_command(commandlog.open_table(os.path.abspath(path), self._zone()))
        from .uilang import set_pref

        set_pref("last_dir", os.path.dirname(os.path.abspath(path)))
        if remember:
            _settings.add_recent(path)
            self._rebuild_recent_menu()
        log.info("Loaded %s (%d rows): times %s", path, len(df), df.attrs.get("normet_dates"))

    def _show_dates(self, df: pd.DataFrame | None) -> None:
        """How the table's times were read, under the file's name -- and, where some could
        not be, how many."""
        if df is None:
            self.dates_label.setVisible(False)
            return
        how = df.attrs.get("normet_dates", "")
        bad = int(df["date"].isna().sum())
        parts = ["Times", *how.split(" · ")] if how else []
        if bad:
            parts.append(f"{bad:,} could not be read and are left empty")
        text = " · ".join(parts)
        self.dates_label.setText(text)
        self.dates_label.setVisible(bool(text))

    def _ingest(self, df: pd.DataFrame, label: str) -> None:
        self.df_raw = self.df_loaded = df
        self._refresh_title()
        self.exclusions = []
        self._met_attachments = []
        self._benchmark = None
        self.df_prep = None
        self.model = None
        self.chronos_check = None
        self.trained_features = []
        self.results.clear()
        self._multiscale_raw = None
        self.tab_model.show_message("Train a model to see its quality here.")

        # The clock the times are on: every figure and table after this one keeps it.
        span = f"{df['date'].min():%Y-%m-%d} → {df['date'].max():%Y-%m-%d} ({self._zone()})"
        self.file_label.setText(f"{label}\n{len(df):,} rows × {df.shape[1]} columns")
        self.file_label.setStyleSheet("")

        n_nan = int(df.isna().sum().sum())
        self.data_summary.setText(
            f"{len(df):,} rows × {df.shape[1]} columns   |   date range: {span}"
            f"   |   missing values: {n_nan:,}"
        )

        numeric = [c for c in df.columns if c != "date" and pd.api.types.is_numeric_dtype(df[c])]
        self.target_combo.blockSignals(True)
        self.target_combo.clear()
        self.target_combo.addItems(numeric)
        pollutant = next(
            (
                c
                for c in numeric
                if c.upper() in {"PM2.5", "PM25", "PM10", "NO2", "O3", "SO2", "CO", "NOX"}
            ),
            numeric[0] if numeric else "",
        )
        if pollutant:
            self.target_combo.setCurrentText(pollutant)
        self.target_combo.blockSignals(False)

        met = {c for c in numeric if is_met(c)}
        _fill_checklist(self.feature_list, numeric, met or set(numeric))
        self._refresh_chem_columns(numeric)
        self.pdp_vars.clear()
        self._reset_pdp_toggle_buttons()

        self._sync_enabled()
        self._sync_welcome()
        self._draw_data_preview()
        self.tabs.setCurrentIndex(0)
        self.statusBar().showMessage(
            "Data loaded — check the target and features, then ▶ Train model."
        )

    def _target_changed(self, _text: str) -> None:
        if self.df_raw is not None:
            self._draw_data_preview()

    def _check_met_only(self) -> None:
        for i in range(self.feature_list.count()):
            item = self.feature_list.item(i)
            met = is_met(item.text())
            item.setCheckState(Qt.CheckState.Checked if met else Qt.CheckState.Unchecked)

    def _draw_data_preview(self) -> None:
        """The Data tab over the table as loaded and the rows kept: the overview (daily
        means when dense), the cycles, the winds, the statistics."""
        if self.df_loaded is None:
            return
        from ._data_tab import parse_exclusions

        self.data_tab.set_data(
            self.df_loaded,
            self.df_raw,
            self.target_combo.currentText(),
            parse_exclusions(self.exclusions),
        )

    def _set_exclusions(self, lines: list[str]) -> None:
        """The rows the Exclude box names left out of every step: df_raw is the table as
        loaded without them. Logged as the line that leaves them out; a model already
        trained was trained on the rows before, which the window says."""
        from ._data_tab import excluded_mask, parse_exclusions

        lines = list(lines)
        if self.df_loaded is None or lines == self.exclusions:
            return
        mask = excluded_mask(self.df_loaded["date"], parse_exclusions(lines))
        self.exclusions = lines
        self.df_raw = self.df_loaded[~mask].reset_index(drop=True) if mask.any() else self.df_loaded
        self._log_command(commandlog.exclude(lines))
        self._say_rows()
        if self.model is not None:
            self.notify(
                "The rows left out changed: the model and its results were made with the "
                "rows before. Train again to use them.",
                key="exclusions-changed",
                kind="warn",
                actions=(("Train", self._run_train),),
            )
        self._draw_data_preview()
        self._sync_enabled()

    def _say_rows(self) -> None:
        """The data summary: the rows kept, and those left out where any are."""
        df = self.df_loaded
        if df is None:
            return
        span = f"{df['date'].min():%Y-%m-%d} → {df['date'].max():%Y-%m-%d} ({self._zone()})"
        n_nan = int(df.isna().sum().sum())
        left = len(df) - len(self.df_raw)
        self.data_summary.setText(
            f"{len(df):,} rows × {df.shape[1]} columns   |   date range: {span}"
            f"   |   missing values: {n_nan:,}"
            + (f"   |   left out: {left:,} rows" if left else "")
        )

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        md = event.mimeData()
        if md.hasUrls() and any(
            u.toLocalFile().lower().endswith(TABLE_SUFFIXES) for u in md.urls()
        ):
            event.acceptProposedAction()
            self._show_drop_overlay()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self._hide_drop_overlay()
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        self._hide_drop_overlay()
        for u in event.mimeData().urls():
            p = u.toLocalFile()
            if p.lower().endswith(TABLE_SUFFIXES):
                self.load_csv(p, remember=True)
                break

    def _show_drop_overlay(self) -> None:
        """The dashed target the native shell draws while a table is dragged in
        (DropOverlay, Shell.swift): without it the window gives no sign that the drop
        will open anything, or what it accepts."""
        overlay = getattr(self, "_drop_overlay_widget", None)
        if overlay is None:
            overlay = QFrame(self)
            overlay.setObjectName("dropOverlay")
            overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            v = QVBoxLayout(overlay)
            v.addStretch(1)
            tile = QLabel("⤓")
            tile.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tile.setFixedSize(56, 56)
            tile.setStyleSheet(
                "background: palette(highlight); color: palette(highlighted-text);"
                " font-size: 22pt; border-radius: 12px;"
            )
            row = QHBoxLayout()
            row.addStretch(1)
            row.addWidget(tile)
            row.addStretch(1)
            v.addLayout(row)
            text = QLabel("Drop a table to open it")
            text.setAlignment(Qt.AlignmentFlag.AlignCenter)
            text.setStyleSheet("font-size: 15pt; font-weight: 600;")
            v.addWidget(text)
            v.addStretch(1)
            overlay.setStyleSheet(
                "QFrame#dropOverlay { background: palette(base);"
                " border: 2px dashed palette(highlight); border-radius: 10px; }"
            )
            self._drop_overlay_widget = overlay
        # The detail area, as the native overlay's: the tabs over the settings panel,
        # not the menus or the toolbar.
        tabs = getattr(self, "tabs", None)
        if tabs is not None:
            origin = tabs.mapTo(self, QPoint(0, 0))
            overlay.setGeometry(origin.x(), origin.y(), tabs.width(), tabs.height())
        else:
            central = self.centralWidget()
            overlay.setGeometry(central.geometry() if central is not None else self.rect())
        overlay.show()
        overlay.raise_()

    def _hide_drop_overlay(self) -> None:
        overlay = getattr(self, "_drop_overlay_widget", None)
        if overlay is not None:
            overlay.hide()

    def _selected_features(self) -> list[str]:
        target = self.target_combo.currentText()
        return [f for f in _checked_items(self.feature_list) if f != target]
