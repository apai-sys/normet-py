"""Studio window launchers (SCM, Network, Data, Transport, Polar) and data return hooks."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from PySide6.QtWidgets import QMainWindow, QMessageBox

from normet.utils._time import to_datetime_coerced

from . import commandlog

log = logging.getLogger(__name__)


class StudiosMixin(QMainWindow):
    def _open_studio(self, attr: str, cls: type, offer: Any = None) -> Any:
        if (win := getattr(self, attr)) is None:
            win = cls(parent=self)
            setattr(self, attr, win)
        if offer is not None:
            win.offer_main_data(offer)
        win.show()
        win.raise_()
        win.activateWindow()
        return win

    def open_scm_studio(self) -> None:
        from .scm_window import SCMWindow

        self._open_studio("_scm_window", SCMWindow, self.df_raw)

    def open_scm_example(self) -> None:
        self.open_scm_studio()
        if self._scm_window is not None:
            self._scm_window.load_example()

    def open_network_studio(self) -> None:
        from .network_window import NetworkWindow

        self._open_studio("_network_window", NetworkWindow, self.df_raw)

    def open_polar_plot(self) -> None:
        from .polar_window import PolarWindow

        if self.df_raw is None:
            self.notify("Open a table first: the polar plot is drawn from its wind columns.")
            return
        frame = self.df_raw.set_index("date") if "date" in self.df_raw.columns else self.df_raw
        self._polar_window = PolarWindow(frame, self.target_combo.currentText(), parent=self)
        self._polar_window.show()
        self._polar_window.raise_()

    def open_data_studio(self) -> None:
        from .data_window import DataWindow

        self._open_studio("_data_window", DataWindow)

    def ingest_dataframe(self, df: pd.DataFrame, label: str) -> None:
        """Load an in-memory UTC table into the main window on its active clock."""
        from normet.io.tables import utc_to_clock

        df = df.copy()
        df["date"] = utc_to_clock(to_datetime_coerced(df["date"]), self._zone())
        self._data_path = None
        self._show_dates(None)
        self._ingest(df, label)
        self._log_command(commandlog.from_memory(label))

    def open_transport_studio(self) -> None:
        from .trajectory_window import TrajectoryWindow

        offer = None
        if self.df_raw is not None:
            from normet.io.tables import clock_to_utc

            offer = self.df_raw.copy()
            offer["date"] = clock_to_utc(offer["date"], self._table_zone)
        self._open_studio("_transport_window", TrajectoryWindow, offer)

    def merge_trajectory_features(self, features: pd.DataFrame) -> int:
        """Join UTC trajectory features onto the loaded table and tick non-QC predictors."""
        if self.df_raw is None:
            self.notify(
                "Open a table in the main window first: the trajectory features are joined onto it.",
                key="need-data",
                actions=(("Open Data…", self._open_csv),),
            )
            return 0
        from normet.io.tables import utc_to_clock
        from normet.io.trajectory import is_trajectory_qc_column, join_trajectory_features

        features = features.copy()
        features.index = pd.DatetimeIndex(utc_to_clock(features.index.to_series(), self._zone()))
        try:
            merged = join_trajectory_features(self.df_loaded, features)
        except (KeyError, ValueError) as exc:
            QMessageBox.warning(self, "Transport features not joined", str(exc).strip("'\""))
            return 0
        traj_cols = [c for c in features.columns if c != "site"]
        table = self.df_loaded
        by_site = "site" in features.columns and "site" in table.columns
        feat_sites = sorted(features["site"].astype(str).unique()) if by_site else []
        in_scope = (
            table["site"].astype(str).isin(feat_sites)
            if by_site
            else pd.Series(True, index=table.index)
        )
        n_scope, n_hit = (
            int(in_scope.sum()),
            int((merged[traj_cols].notna().any(axis=1) & in_scope).sum()),
        )
        if not n_hit:
            if by_site and not n_scope:
                ms = sorted(table["site"].astype(str).unique())
                why = f"The features are for site(s) {', '.join(feat_sites)}, but the data's 'site' column holds {', '.join(ms[:8])}{', ...' if len(ms) > 8 else ''}.\n\nName the site as the data does (Transport Studio, 'Site name' or the receptor's name) and send it again."
            else:
                dates = pd.to_datetime(features.index)
                why = f"No row of the data falls within a release interval after a trajectory: the trajectories arrive {dates.min():%Y-%m-%d %H:%M} → {dates.max():%Y-%m-%d %H:%M}, the data spans {table['date'].min():%Y-%m-%d} → {table['date'].max():%Y-%m-%d}."
            QMessageBox.warning(self, "Transport features not joined", why)
            log.warning("Transport features not joined: no row took a trajectory")
            return 0
        self._data_path = None
        self._show_dates(None)
        exclusions = list(self.exclusions)
        self._extend_table(
            merged,
            f"{self.file_label.text().splitlines()[0]} + transport features",
            ticked=[c for c in traj_cols if not is_trajectory_qc_column(c)],
            derived=traj_cols,
        )
        self._log_command(commandlog.from_memory("the Transport Studio's trajectory features"))
        if exclusions:
            self._log_command(commandlog.exclude(exclusions))
        log.info(
            "Joined %d transport feature column(s) onto the dataset: %d of %d row(s) took a trajectory%s",
            len(traj_cols),
            n_hit,
            n_scope,
            f" (site(s) {', '.join(feat_sites)})" if by_site else "",
        )
        return n_hit
