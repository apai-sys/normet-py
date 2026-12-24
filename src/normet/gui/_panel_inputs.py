"""Data & Columns panel boxes, table loading, physics/calibration dialogs, drag-and-drop."""

from __future__ import annotations

import logging
import os
from typing import Any

import pandas as pd
from PySide6 import QtCore as Qc
from PySide6 import QtWidgets as Qw
from PySide6.QtWidgets import QMessageBox

from normet.io.tables import TABLE_SUFFIXES
from normet.utils.columns import is_met

from . import _settings, commandlog
from ._errors import read_error
from ._lists import ALL_TIP, _checked_items, _fill_checklist, _toggle_all
from ._widgets import (
    cfg,
    hbox,
    hint_label,
    make_btn,
    make_check,
    make_checklist,
    make_combo,
    make_form,
    make_spin,
    vbox,
)

log = logging.getLogger(__name__)
TABLE_FILTER = (
    "Tables (*.csv *.txt *.tsv *.dat *.gz *.xlsx *.xlsm *.xls *.parquet *.feather *.json);;"
    "CSV and text (*.csv *.txt *.tsv *.dat *.gz);;Excel (*.xlsx *.xlsm *.xls);;"
    "Parquet, Feather, JSON (*.parquet *.feather *.json);;All files (*)"
)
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


def _exec_form_dialog(
    parent: Qw.QMainWindow, title: str, rows: list[Any], intro: str | None = None
) -> bool:
    dlg = cfg(Qw.QDialog(parent), window_title=title)
    form = make_form()
    for row in rows:
        form.addRow(*row) if isinstance(row, tuple) else form.addRow(row)
    btns = cfg(
        Qw.QDialogButtonBox(
            Qw.QDialogButtonBox.StandardButton.Ok | Qw.QDialogButtonBox.StandardButton.Cancel
        ),
        on={"accepted": dlg.accept, "rejected": dlg.reject},
    )
    items = ([Qw.QLabel(intro)] if intro else []) + [form, btns]
    vbox(*items, parent=dlg)
    return dlg.exec() == Qw.QDialog.DialogCode.Accepted


class InputsMixin(Qw.QMainWindow):
    def _build_data_box(self) -> Qw.QGroupBox:
        box = Qw.QGroupBox("Data")
        self.file_btn = make_btn(
            "Open Data…",
            self._open_csv,
            tip="Load a time series: CSV or other delimited text, Excel, Parquet, Feather or JSON, with its times in a column (date, datetime, timestamp, time …) or in year, month, day and hour columns, written in any of the usual ways. You can also drop a file onto the window.",
        )
        self.attach_btn = make_btn(
            "Attach meteorology…",
            self._attach_met_dialog,
            tip="Read a second table of meteorology (for example a station's measured wind) and join its columns to the open table by timestamp, as the Data Studio's fetched meteorology is joined. Times are read on the time zone chosen above; columns already in the table are left as they are; rows without a match stay empty. Attach the meteorology before training.",
        )
        self.file_label = hint_label("No data loaded", small=False)
        self.zone_combo = cfg(
            make_combo(
                data_items=ZONES,
                tip="The clock the analysis keeps, and its figures and tables show: the site's local time, or UTC. A table's times written without an offset are taken to be on it; times written with one (+08:00) are put on it. The hour and weekday the model learns from are then the site's own, so a rush hour stays at its hour through summer time. Meteorology and trajectories fetched on UTC (the Data and Transport Studios) are put on this clock as they are joined.",
            ),
            size_adjust_policy=Qw.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon,
            minimum_contents_length=10,
        )
        kept = str(Qc.QSettings("apai-sys", "normet-gui").value(ZONE_PREF, "UTC"))
        cfg(
            self.zone_combo,
            current_index=max(0, self.zone_combo.findData(kept)),
            on={"currentIndexChanged": self._zone_changed},
        )
        self.dates_label = cfg(hint_label(""), visible=False)
        vbox(
            self.file_btn,
            self.attach_btn,
            self.file_label,
            hbox(Qw.QLabel("Time zone"), (self.zone_combo, 1), margins=(0, 0, 0, 0)),
            self.dates_label,
            parent=box,
        )
        self._data_path: str | None = None
        self._met_attachments: list[tuple[str, list[str]]] = []
        # Columns made in the window, and the clock the open table's times are on.
        self._derived_columns: list[str] = []
        self._table_zone = self._zone()
        return box

    def _zone(self) -> str:
        return str(self.zone_combo.currentData() or "UTC")

    def _zone_changed(self, _index: int) -> None:
        Qc.QSettings("apai-sys", "normet-gui").setValue(ZONE_PREF, self._zone())
        if self.df_loaded is None or self._zone() == self._table_zone:
            return
        if self._data_path is None:
            # A table made in memory has no file to read again: put its times on the new clock.
            from normet.io.tables import clock_to_utc, utc_to_clock

            moved = self.df_loaded.copy()
            moved["date"] = utc_to_clock(
                clock_to_utc(moved["date"], self._table_zone), self._zone()
            )
            self._extend_table(moved, self.file_label.text().split("\n")[0])
            return
        attachments, derived = list(self._met_attachments), list(self._derived_columns)
        kept = self._table_choices()
        path = self._data_path
        self.load_csv(path)
        if self._data_path != path or self._table_zone != self._zone():
            return
        for met_path, _cols in attachments:
            self.attach_met(met_path, record=True)
        self._restore_choices(kept)
        if kept["exclusions"]:
            self._log_command(commandlog.exclude(kept["exclusions"]))
        if derived:
            self.notify(
                f"The table was read again on the new clock, without the columns made in this window: {', '.join(derived)}. Make them again if the model needs them.",
                key="derived-dropped",
                kind="warn",
            )

    def _table_choices(self) -> dict[str, Any]:
        """The target, the ticked features and the rows left out."""
        return {
            "target": self.target_combo.currentText(),
            "features": set(self._selected_features()),
            "exclusions": list(self.exclusions),
        }

    def _restore_choices(self, choices: dict[str, Any], ticked: Any = ()) -> None:
        """Put *choices* back on the open table, with *ticked* columns ticked as well."""
        if choices["target"] and self.target_combo.findText(choices["target"]) >= 0:
            self.target_combo.setCurrentText(choices["target"])
        available = [self.feature_list.item(i).text() for i in range(self.feature_list.count())]
        _fill_checklist(
            self.feature_list,
            available,
            (choices["features"] | set(ticked)) - {self.target_combo.currentText()},
        )
        if choices["exclusions"]:
            from ._data_tab import excluded_mask, parse_exclusions

            mask = excluded_mask(self.df_loaded["date"], parse_exclusions(choices["exclusions"]))
            self.exclusions = list(choices["exclusions"])
            self.df_raw = (
                self.df_loaded[~mask].reset_index(drop=True) if mask.any() else self.df_loaded
            )
            self._say_rows()
            self._draw_data_preview()
        self._sync_enabled()

    def _extend_table(
        self, df: pd.DataFrame, label: str, *, ticked: Any = (), derived: Any = ()
    ) -> None:
        """Take *df*, the whole open table with columns added or changed.

        The target, the ticked features and the rows left out stay as they were, and so
        does the record of what was attached and made.
        """
        choices, attached = self._table_choices(), list(self._met_attachments)
        made = list(dict.fromkeys([*self._derived_columns, *derived]))
        self._ingest(df, label)
        self._restore_choices(choices, ticked)
        self._met_attachments, self._derived_columns = attached, made

    def _derive(
        self, made: pd.DataFrame, entry: commandlog.Entry, what: str, *, whole: bool = False
    ) -> None:
        """Take the columns *made* from the kept rows (or the *whole* table) into the table."""
        from ._data_tab import excluded_mask, parse_exclusions, put_back

        table = self.df_loaded
        if not whole:
            left_out = excluded_mask(table["date"], parse_exclusions(self.exclusions))
            made = put_back(table, made, left_out)
        added = [c for c in made.columns if c not in table.columns or not made[c].equals(table[c])]
        self._extend_table(
            made,
            f"{self.file_label.text().splitlines()[0]} + {what}",
            ticked=[c for c in added if is_met(c)],
            derived=added,
        )
        self._log_command(entry)

    def _build_columns_box(self) -> Qw.QGroupBox:
        box = Qw.QGroupBox("Columns")
        self.target_combo = make_combo(
            tip="The variable to model and normalise.", on_change=self._target_changed
        )
        self.feature_list = make_checklist(
            min_h=140,
            max_h=200,
            tip="Tick the meteorological (and other) predictors for the model.",
        )
        vbox(
            Qw.QLabel("Target (pollutant)"),
            self.target_combo,
            Qw.QLabel("Features (predictors)"),
            self.feature_list,
            hbox(
                make_btn("All", lambda: _toggle_all(self.feature_list), tip=ALL_TIP),
                make_btn(
                    "Met only",
                    self._check_met_only,
                    tip="Tick only the recognised meteorological variables.",
                ),
            ),
            hint_label(
                "Time features (date_unix, day_julian, weekday, hour) are added automatically."
            ),
            parent=box,
        )
        return box

    def _pick_table(self, title: str) -> str:
        from .uilang import pref

        return Qw.QFileDialog.getOpenFileName(self, title, pref("last_dir", ""), TABLE_FILTER)[0]

    def _open_csv(self) -> None:
        if path := self._pick_table("Open data"):
            self.load_csv(path, remember=True)

    def _attach_met_dialog(self) -> None:
        if path := self._pick_table("Attach meteorology"):
            self.attach_met(path)

    def attach_met(self, path: str, *, record: bool = True) -> None:
        """Left-join a second meteorological table to the open table by timestamp."""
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
        except Exception as exc:  # noqa: BLE001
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
                f"Every column of {os.path.basename(path)} is already in the table ({', '.join(skipped)}). The table's own values are kept.",
            )
            return
        old_exclusions, base_label = list(self.exclusions), self.file_label.text().split("\n")[0]
        merged = base.merge(
            met[new_cols].reset_index(), on="date", how="left", validate="many_to_one"
        )
        merged.attrs = dict(base.attrs)
        matched = int(merged["date"].isin(met.index).sum())
        self._extend_table(
            merged,
            f"{base_label} + {os.path.basename(path)}",
            ticked=[c for c in new_cols if is_met(c)],
        )
        self._show_dates(merged)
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
            f"Attached {', '.join(new_cols)} from {os.path.basename(path)}: {matched:,} of {len(merged):,} timestamps matched ({covered:.1f}%){extra}. Train the model again to use them."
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
        """Open a shipped example dataset with its canonical target and features."""
        from ._examples import EXAMPLES

        ex = EXAMPLES[key]
        df = ex.load()
        self._data_path = None
        self._ingest(df, ex.title)
        self._show_dates(None)
        if ex.target in df.columns:
            self.target_combo.setCurrentText(ex.target)
        if ex.features is not None:
            _fill_checklist(
                self.feature_list,
                [self.feature_list.item(i).text() for i in range(self.feature_list.count())],
                set(ex.features),
            )
        self._log_command(commandlog.load_example(ex))
        self.statusBar().showMessage(
            f"{ex.title}: set up as {ex.source} — check the target and features, then ▶ Train model."
        )

    def load_benchmark(self) -> None:
        """Generate a synthetic benchmark (F1-F6) with known ground truth."""
        from ..eval.benchmarks import make_synthetic_benchmark

        family = make_combo(
            (
                "F1_additive",
                "F2_multiplicative",
                "F3_titration",
                "F4_nonstationary",
                "F5_transport",
                "F6_interaction_dial",
            ),
            tip="F1 additive weather; F2 multiplicative; F3 nonlinear titration;\nF4 non-stationary; F5 intermittent transport; F6 a meteorological\nx emission interaction dial (0 separable, 1 strongly interacting).",
        )
        days, seed = (
            make_spin(30, 3650, 180, wheel=True),
            make_spin(0, 2_147_483_647, 42, wheel=True),
        )
        interaction = make_spin(
            0.0,
            1.0,
            0.5,
            step=0.1,
            decimals=2,
            enabled=False,
            double=True,
            tip="F6 only: how strongly the weather multiplies the emission term.\n0 is additive (a method should recover the event), 1 is strongly\ninteracting (every method should struggle).",
        )
        floor_clip = make_spin(
            0.0,
            1.0,
            0.0,
            step=0.05,
            decimals=2,
            enabled=False,
            double=True,
            tip="F6 only: quantile of the record at which concentrations are\nclipped, so part of the series sits on a floor (0 = no clipping).",
        )
        family.currentTextChanged.connect(
            lambda t: (
                interaction.setEnabled(t == "F6_interaction_dial"),
                floor_clip.setEnabled(t == "F6_interaction_dial"),
            )
        )
        if not _exec_form_dialog(
            self,
            "Synthetic benchmark",
            [
                ("Family", family),
                ("Days", days),
                ("Seed", seed),
                ("Interaction λ", interaction),
                ("Floor clip q", floor_clip),
            ],
        ):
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
        _fill_checklist(
            self.feature_list,
            [self.feature_list.item(i).text() for i in range(self.feature_list.count())],
            set(bench.met_covariates),
        )
        self.statusBar().showMessage(
            f"{bench.family}: truth is known ({bench.metadata.get('n_days')} days); train, normalise, then File → Score benchmark against it."
        )

    def score_benchmark(self) -> None:
        """Score the current normalisation against the loaded benchmark's truth."""
        from ..eval.benchmarks import evaluate_benchmark

        if (bench := getattr(self, "_benchmark", None)) is None:
            QMessageBox.information(
                self, "No benchmark", "Load one first: File → Load Example → Synthetic benchmark…"
            )
            return
        if (result := self.results.get("normalise")) is None:
            QMessageBox.information(
                self,
                "Nothing to score",
                "Run the normalisation first; its 'normalised' column is scored.",
            )
            return
        answer = QMessageBox.question(
            self,
            "Shuffle control",
            "Also run the shuffle control?\n\nA second scoring pass with the weather shuffled: what the method reaches with no real weather signal is the baseline its score should beat.",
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
        QMessageBox.information(
            self,
            "Benchmark scores",
            "\n".join(
                f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}" for k, v in scores.items()
            ),
        )
        self.statusBar().showMessage(f"Benchmark {bench.family} scored against known truth.")

    def add_met_features(self) -> None:
        """Add derived physics columns (ventilation, VPD, wind, ODE memory, stability proxies)."""
        from normet import add_met_physics_features

        if self.df_raw is None:
            QMessageBox.information(
                self, "No data", "Load a table first; physics features are derived from it."
            )
            return
        has_site = "site" in self.df_loaded.columns
        mem_chk = make_check("Causal ODE memory (stagnation, photochemical dose, wet scavenging)")
        stab_chk = make_check(
            "Nocturnal stability & thermal proxies (cooling rate, DTR, shear proxy, HDD/CDD)",
            checked=True,
        )
        if not _exec_form_dialog(
            self,
            "Meteorological physics features",
            [mem_chk, stab_chk],
            "Derive physical features (wind u/v, ventilation ws·blh, VPD)"
            + (" per site:" if has_site else ":"),
        ):
            return
        # Over every row, those left out too: the weather of a bad pollutant reading is
        # good, and the memory terms need it unbroken.
        opts: dict[str, Any] = {
            "include_memory": mem_chk.isChecked(),
            "include_stability": stab_chk.isChecked(),
            "group_col": "site" if has_site else None,
        }
        enriched = add_met_physics_features(self.df_loaded, **opts)
        added = [c for c in enriched.columns if c not in self.df_loaded.columns]
        if not added:
            QMessageBox.information(
                self,
                "Nothing derived",
                "The table lacks the conventional meteorology columns (ws/wd/blh/t2m/rh/d2m/ssrd/tp), so no feature could be computed.",
            )
            return
        self._derive(
            enriched,
            commandlog.derive(
                "Add physics features",
                "add_met_physics_features",
                list(opts.items()),
                exclude_lines=self.exclusions,
                whole=True,
            ),
            f"physics features ({len(added)})",
            whole=True,
        )
        self.statusBar().showMessage(f"Added physics features: {', '.join(added)}.")

    def _numeric_cols_or_warn(self, empty_msg: str, short_msg: str) -> list[str] | None:
        if self.df_raw is None:
            QMessageBox.information(self, "No data", empty_msg)
            return None
        numeric = [c for c in self.df_raw.columns if pd.api.types.is_numeric_dtype(self.df_raw[c])]
        if len(numeric) < 2:
            QMessageBox.information(self, "Insufficient columns", short_msg)
            return None
        return numeric

    def calibrate_met_dialog(self) -> None:
        """File → Calibrate met errors (EIV): Regression Calibration on the loaded table."""
        from normet import calibrate_met_errors

        if (
            numeric := self._numeric_cols_or_warn(
                "Load a table carrying both the noisy and reference columns first.",
                "Need at least two numeric columns (noisy covariate + validation reference).",
            )
        ) is None:
            return
        met_combo = make_combo(numeric, current="blh" if "blh" in numeric else None, wheel=True)
        ref_combo = make_combo(
            numeric,
            current=next(
                (
                    c
                    for c in numeric
                    if any(t in c.lower() for t in ("sonde", "lidar", "ref", "obs", "true"))
                ),
                None,
            ),
            wheel=True,
        )
        log_chk = make_check(
            "Calibrate in log space (strictly positive variables like BLH)", checked=True
        )
        rep_chk = make_check("Replace column in place (archive original as *_raw)")
        if not _exec_form_dialog(
            self,
            "Calibrate meteorological errors (Regression Calibration)",
            [("Noisy column", met_combo), ("Reference column", ref_combo), log_chk, rep_chk],
            "Calibrate a noisy reanalysis covariate (e.g. ERA5 blh) against a sparse validation column (e.g. radiosonde/ceilometer BLH) to convert classical EIV into zero-attenuation Berkson error.",
        ):
            return
        met_col, ref_col = met_combo.currentText(), ref_combo.currentText()
        if met_col == ref_col:
            QMessageBox.warning(self, "Calibration", "Noisy and reference columns must differ.")
            return
        cond = [
            c
            for c in numeric
            if c not in (met_col, ref_col) and c != self.target_combo.currentText()
        ]
        opts: dict[str, Any] = {
            "met_col": met_col,
            "reference_col": ref_col,
            "conditioning_cols": cond[:8],
            "log_positive": log_chk.isChecked(),
            "replace": rep_chk.isChecked(),
        }
        try:
            res = calibrate_met_errors(self.df_raw, **opts)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Calibration failed", str(exc))
            return
        self._derive(
            res.df,
            commandlog.derive(
                f"Calibrate {met_col}",
                "calibrate_met_errors",
                list(opts.items()),
                exclude_lines=self.exclusions,
                result_df=True,
            ),
            f"calibrated {res.output_col}",
        )
        QMessageBox.information(self, "Calibration summary", res.summary())
        self.statusBar().showMessage(f"Calibrated {met_col} -> {res.output_col}.")

    def fuse_blh_dialog(self) -> None:
        """Zero-sonde latent BLH RTS Kalman fusion using BLH-independent stability proxies."""
        from normet import fuse_latent_blh

        if (
            numeric := self._numeric_cols_or_warn(
                "Load a table carrying BLH and meteorological columns first.",
                "Need at least BLH plus one meteorological stability proxy column.",
            )
        ) is None:
            return
        blh_combo = make_combo(numeric, current="blh" if "blh" in numeric else None, wheel=True)
        ws_combo = make_combo(numeric, current="ws" if "ws" in numeric else None, wheel=True)
        temp_combo = make_combo(
            numeric,
            current=next(
                (c for c in ("t2m", "temp", "air_temp", "temperature") if c in numeric), None
            ),
            wheel=True,
        )
        tau_spin = make_spin(0.5, 48.0, 4.0, step=1.0, decimals=1, suffix=" h", double=True)
        model_combo = make_combo(("ridge", "lightgbm"), wheel=True)
        rep_chk = make_check("Replace column in place (archive original as *_raw)")
        if not _exec_form_dialog(
            self,
            "Fuse latent BLH (Zero-Sonde RTS Kalman)",
            [
                ("BLH column", blh_combo),
                ("Wind speed column", ws_combo),
                ("Temperature column", temp_combo),
                ("Kalman τ", tau_spin),
                ("Proxy model", model_combo),
                rep_chk,
            ],
            "Combine noisy reanalysis BLH with BLH-independent nocturnal stability proxies\n(wind speed, cooling rate, diurnal temp range) via cross-fitted Berkson projection\nand RTS Kalman smoothing — no radiosonde/ceilometer required.",
        ):
            return
        blh_col = blh_combo.currentText()
        opts: dict[str, Any] = {
            "blh_col": blh_col,
            "ws_col": ws_combo.currentText(),
            "temp_col": temp_combo.currentText(),
            "model_type": model_combo.currentText(),
            "kalman_tau_hours": float(tau_spin.value()),
            "replace": rep_chk.isChecked(),
        }
        try:
            res = fuse_latent_blh(self.df_raw, **opts)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "BLH fusion failed", str(exc))
            return
        self._derive(
            res.df,
            commandlog.derive(
                f"Fuse {blh_col}",
                "fuse_latent_blh",
                list(opts.items()),
                exclude_lines=self.exclusions,
                result_df=True,
            ),
            f"fused {res.output_col}",
        )
        QMessageBox.information(self, "Latent BLH fusion summary", res.summary())
        self.statusBar().showMessage(f"Fused {blh_col} -> {res.output_col}.")

    def load_csv(self, path: str, remember: bool = False) -> None:
        """Load the time-series table at *path* on the chosen time zone."""
        from normet.io import read_time_series

        from .uilang import set_pref

        try:
            df = read_time_series(path, zone=self._zone())
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "No times found",
                f"{exc}\n\nFor synthetic-control panel data, use the SCM Studio instead (Analysis → Synthetic Control (SCM) Studio).",
            )
            return
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Failed to read the file", read_error(path, exc))
            return
        self._data_path = path
        self._ingest(df, os.path.basename(path))
        self._show_dates(df)
        self._log_command(commandlog.open_table(os.path.abspath(path), self._zone()))
        set_pref("last_dir", os.path.dirname(os.path.abspath(path)))
        if remember:
            _settings.add_recent(path)
            self._rebuild_recent_menu()
        log.info("Loaded %s (%d rows): times %s", path, len(df), df.attrs.get("normet_dates"))

    def _show_dates(self, df: pd.DataFrame | None) -> None:
        if df is None:
            self.dates_label.setVisible(False)
            return
        how = df.attrs.get("normet_dates", "")
        parts = ["Times", *how.split(" · ")] if how else []
        if bad := int(df["date"].isna().sum()):
            parts.append(f"{bad:,} could not be read and are left empty")
        text = " · ".join(parts)
        cfg(self.dates_label, text=text, visible=bool(text))

    def _ingest(self, df: pd.DataFrame, label: str) -> None:
        self.df_raw = self.df_loaded = df
        self._refresh_title()
        self.exclusions, self._met_attachments, self.trained_features = [], [], []
        self._derived_columns, self._table_zone = [], self._zone()
        self._benchmark = self.df_prep = self.model = None
        self._trained_with, self._ran = {}, {}
        self._clear_results()
        cfg(
            self.file_label,
            text=f"{label}\n{len(df):,} rows × {df.shape[1]} columns",
            style_sheet="",
        )
        self._say_rows()
        numeric = [c for c in df.columns if c != "date" and pd.api.types.is_numeric_dtype(df[c])]
        self.target_combo.blockSignals(True)
        self.target_combo.clear()
        self.target_combo.addItems(numeric)
        if pollutant := next(
            (
                c
                for c in numeric
                if c.upper() in {"PM2.5", "PM25", "PM10", "NO2", "O3", "SO2", "CO", "NOX"}
            ),
            numeric[0] if numeric else "",
        ):
            self.target_combo.setCurrentText(pollutant)
        self.target_combo.blockSignals(False)
        _fill_checklist(
            self.feature_list, numeric, {c for c in numeric if is_met(c)} or set(numeric)
        )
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
            it = self.feature_list.item(i)
            it.setCheckState(
                Qc.Qt.CheckState.Checked if is_met(it.text()) else Qc.Qt.CheckState.Unchecked
            )

    def _draw_data_preview(self) -> None:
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
                "The rows left out changed: the model and its results were made with the rows before. Train again to use them.",
                key="exclusions-changed",
                kind="warn",
                actions=(("Train", self._run_train),),
            )
        self._draw_data_preview()
        self._sync_enabled()

    def _say_rows(self) -> None:
        if (df := self.df_loaded) is None:
            return
        span = f"{df['date'].min():%Y-%m-%d} → {df['date'].max():%Y-%m-%d} ({self._zone()})"
        left = len(df) - len(self.df_raw)
        self.data_summary.setText(
            f"{len(df):,} rows × {df.shape[1]} columns   |   date range: {span}   |   missing values: {int(df.isna().sum().sum()):,}"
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
            if (p := u.toLocalFile()).lower().endswith(TABLE_SUFFIXES):
                self.load_csv(p, remember=True)
                break

    def _show_drop_overlay(self) -> None:
        overlay = getattr(self, "_drop_overlay_widget", None)
        if overlay is None:
            overlay = cfg(
                Qw.QFrame(self),
                object_name="dropOverlay",
                style_sheet="QFrame#dropOverlay { background: palette(base); border: 2px dashed palette(highlight); border-radius: 10px; }",
            )
            overlay.setAttribute(Qc.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            tile = cfg(
                Qw.QLabel("⤓"),
                alignment=Qc.Qt.AlignmentFlag.AlignCenter,
                fixed_size=(56, 56),
                style_sheet="background: palette(highlight); color: palette(highlighted-text); font-size: 22pt; border-radius: 12px;",
            )
            text = cfg(
                Qw.QLabel("Drop a table to open it"),
                alignment=Qc.Qt.AlignmentFlag.AlignCenter,
                style_sheet="font-size: 15pt; font-weight: 600;",
            )
            vbox(None, hbox(None, tile, None), text, None, parent=overlay)
            self._drop_overlay_widget = overlay
        if (tabs := getattr(self, "tabs", None)) is not None:
            o = tabs.mapTo(self, Qc.QPoint(0, 0))
            overlay.setGeometry(o.x(), o.y(), tabs.width(), tabs.height())
        else:
            c = self.centralWidget()
            overlay.setGeometry(c.geometry() if c is not None else self.rect())
        overlay.show()
        overlay.raise_()

    def _hide_drop_overlay(self) -> None:
        if (overlay := getattr(self, "_drop_overlay_widget", None)) is not None:
            overlay.hide()

    def _selected_features(self) -> list[str]:
        target = self.target_combo.currentText()
        return [f for f in _checked_items(self.feature_list) if f != target]
