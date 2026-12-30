"""Session persistence (.normet joblib bundles, autosave, and session script replay)."""

from __future__ import annotations

import datetime
import logging
import os
import re
import tempfile
import threading
from typing import Any

import pandas as pd
from PySide6.QtWidgets import QFileDialog, QMainWindow, QMessageBox

from ..reporting.commandlog import SESSION_SUFFIX as SUFFIX
from ..reporting.commandlog import SESSION_VERSION as VERSION
from . import _chronos, _settings
from ._errors import read_error

log = logging.getLogger(__name__)
_STEPS = ("normalise", "decompose", "rolling", "pdp")


def _window_names(res: pd.DataFrame) -> pd.DataFrame:
    from normet.analysis.rolling import window_column

    if not (
        old := {
            int(c[8:]): c
            for c in res.columns
            if isinstance(c, str) and re.fullmatch(r"rolling_\d+", c)
        }
    ):
        return res
    total = max(old) + 1
    return res.rename(columns={c: window_column(i + 1, total) for i, c in old.items()})


def last_session_path() -> str:
    return os.path.join(_settings.config_dir(), "last_session" + SUFFIX)


def _write_session(bundle: Any, path: str) -> None:
    import joblib

    fd, tmp = tempfile.mkstemp(
        dir=os.path.dirname(path) or ".", prefix=os.path.basename(path) + ".", suffix=".part"
    )
    os.close(fd)
    try:
        joblib.dump(bundle, tmp, compress=3)
        os.replace(tmp, path)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


class SavedResultsMixin(QMainWindow):
    """Save/restore whole analysis sessions and replay saved session scripts."""

    def session_bundle(self) -> dict[str, Any]:
        chronos = self._model_is_chronos()
        return {
            "version": VERSION,
            "saved": datetime.datetime.now().isoformat(timespec="seconds"),
            "label": self.file_label.text().split("\n")[0] if self.df_raw is not None else "",
            "df_raw": self.df_loaded if self.df_loaded is not None else self.df_raw,
            "config": self.get_config(),
            "df_prep": self.df_prep,
            "model": None if chronos else self.model,
            "chronos": chronos,
            "trained_features": list(self.trained_features),
            "trained_with": dict(self._trained_with),
            "normalised_with": dict(self._normalised_with),
            "results": {k: v for k, v in self.results.items() if k in _STEPS},
            "multiscale": getattr(self, "_multiscale_raw", None),
            "trend": (self._trend_raw, self._trend_name, self._trend_note, self._trend_table)
            if getattr(self, "_trend_raw", None) is not None
            else None,
            "uncertainty": getattr(self, "_unc_raw", None),
            "decompositions": {
                m: view[1]
                for m, view in self._decom_views.items()
                if self._decom_model is self.model
            },
            "commands": list(self.command_log.entries),
            "ran": dict(self._ran),
        }

    def save_results(self) -> None:
        if self.df_raw is None:
            self.notify("Nothing to save yet: open a table and run a step first.", key="nothing")
            return
        if not (
            path := QFileDialog.getSaveFileName(
                self, "Save results", "normet_session" + SUFFIX, f"normet session (*{SUFFIX})"
            )[0]
        ):
            return
        path = path if path.endswith(SUFFIX) else path + SUFFIX
        try:
            _write_session(self.session_bundle(), path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Save failed", str(exc))
            return
        self.statusBar().showMessage(f"Saved {os.path.basename(path)}")
        log.info("Session saved to %s", path)

    def autosave_session(self) -> None:
        if self.df_raw is None or getattr(self, "_restoring", False):
            return
        bundle, path = self.session_bundle(), last_session_path()

        def write() -> None:
            try:
                _write_session(bundle, path)
            except Exception:  # noqa: BLE001
                log.debug("Autosave failed", exc_info=True)

        threading.Thread(target=write, name="normet-autosave", daemon=True).start()

    def load_results(self, path: str | None = None) -> None:
        if not (
            path := path
            or QFileDialog.getOpenFileName(
                self, "Load results", "", f"normet session (*{SUFFIX});;All files (*)"
            )[0]
        ):
            return
        try:
            import joblib

            bundle = joblib.load(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Load failed", read_error(path, exc))
            return
        if not isinstance(bundle, dict) or "df_raw" not in bundle:
            QMessageBox.critical(self, "Load failed", "Not a normet session file.")
            return
        self.restore_session(bundle)
        self.statusBar().showMessage(f"Loaded {os.path.basename(path)}")

    def reopen_last_session(self) -> None:
        if not os.path.exists(path := last_session_path()):
            self.notify(
                "No session has been kept yet: one is after each step that finishes.",
                key="no-session",
            )
            return
        self.load_results(path)

    def load_session_script(self, path: str | None = None, *, ask: bool = True) -> None:
        from . import _script

        if not (
            path := path
            or QFileDialog.getOpenFileName(
                self, "Load session script", "", "Python (*.py);;All files (*)"
            )[0]
        ):
            return
        try:
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
            calls = _script.read_calls(text)
        except (OSError, SyntaxError, UnicodeDecodeError) as exc:
            QMessageBox.critical(self, "Not a session script", read_error(path, exc))
            return
        if "build_model" not in calls and "load_estimator" not in calls:
            QMessageBox.critical(
                self,
                "Not a session script",
                "It trains no model: a session script is one the command log wrote (File -> Save Session as Script).",
            )
            return
        if (
            ask
            and QMessageBox.question(
                self,
                "Run this script?",
                f"{os.path.basename(path)} is Python and runs as it is written, as running it yourself would. Run only a script you or the window wrote.",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        prev_script = self._pending_script
        self._pending_script = (calls, os.path.basename(path))
        if not self.runner.submit(
            "session script",
            _script.run_script,
            self._script_result,
            self._show_error,
            text,
            os.path.dirname(os.path.abspath(path)),
        ):
            self._pending_script = prev_script

    def _script_result(self, made: dict[str, Any]) -> None:
        self._script_done(made, *self._pending_script)

    def _script_done(self, made: dict[str, Any], calls: dict[str, Any], name: str) -> None:
        from . import _script

        if not isinstance(df := made.get("df"), pd.DataFrame):
            self.notify(f"{name} ran but made no table called df.", kind="warn")
            return
        config, ms = _script.config_from_calls(calls), made.get("multiscale")
        self.restore_session(
            {
                "saved": name,
                "label": name,
                "df_raw": df,
                "config": config,
                "df_prep": made.get("df_prep"),
                "model": made.get("model"),
                "chronos": False,
                "trained_features": list(config.get("features") or []),
                "results": {
                    step: made[v]
                    for v, step in _script.RESULTS.items()
                    if isinstance(made.get(v), pd.DataFrame)
                },
                "multiscale": ms if isinstance(ms, dict) else None,
                "commands": [],
                "ran": calls,
            }
        )

    def restore_session(self, bundle: dict[str, Any]) -> None:
        if (df := bundle["df_raw"]) is None:
            return
        self._restoring, self._submitted = True, None
        try:
            self._data_path = None
            self._show_dates(None)
            self._ingest(df, bundle.get("label") or "restored session")
            config, model = bundle.get("config") or {}, bundle.get("model")
            self.apply_config(config)
            if model is not None and bundle.get("df_prep") is not None:
                self._pending_features = list(bundle.get("trained_features") or [])
                self._submitted = bundle.get("trained_with") or None
                self._train_done((bundle["df_prep"], model))
                self._submitted = None
                self.apply_config(config)
            results = bundle.get("results") or {}
            if model is not None:
                for step in _STEPS:
                    if (res := results.get(step)) is None:
                        continue
                    if step == "rolling":
                        res = _window_names(res)
                    elif step == "decompose":
                        method = "meteorology" if "met_total" in res.columns else "emission"
                        for other, earlier in (bundle.get("decompositions") or {}).items():
                            if other != method:
                                self._decompose_done(earlier)
                        self.decom_method.setCurrentText(method)
                    if step == "normalise":
                        self._submitted = bundle.get("normalised_with") or None
                    getattr(self, f"_{step}_done")(res)
                    self._submitted = None
                if bundle.get("multiscale") is not None:
                    self._multiscale_done(bundle["multiscale"])
                if (kept := bundle.get("trend")) is not None:
                    seq = isinstance(kept, (tuple, list))
                    res = kept[0] if seq else kept
                    self._trend_name, self._trend_note = (
                        ((kept[1] if seq and len(kept) > 1 else "") or ""),
                        ((kept[2] if seq and len(kept) > 2 else "") or ""),
                    )
                    if isinstance(kept, tuple) and len(kept) > 3 and isinstance(kept[3], tuple):
                        self._trend_table = kept[3]
                    (
                        self._trend_breaks_done
                        if type(res).__name__ == "TrendBreaks"
                        else self._trend_done
                    )(res)
                if bundle.get("uncertainty") is not None:
                    self._unc_done(bundle["uncertainty"])
            self.command_log.entries, self._ran = (
                list(bundle.get("commands") or []),
                dict(bundle.get("ran") or {}),
            )
            self._refresh_command_log()
        finally:
            self._restoring, self._submitted = False, None
        self._sync_enabled()
        when = bundle.get("saved", "")
        if bundle.get("chronos"):
            self.backend_combo.setCurrentText(_chronos.BACKEND)
            self.notify(
                f"Session of {when} restored without its Chronos model, which is not saved: Load Chronos again to go on.",
                key="restored",
                kind="warn",
                actions=(("Load Chronos", self._run_train),),
            )
        else:
            steps = [s for s in ("train", *_STEPS, "multiscale") if s in self.results]
            self.notify(
                f"Session of {when} restored: {', '.join(steps) if steps else 'the table and its settings'}.",
                key="restored",
            )
        if isinstance(df, pd.DataFrame):
            log.info("Session restored: %d rows, %d results", len(df), len(self.results))
