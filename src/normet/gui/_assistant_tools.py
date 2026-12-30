"""Window tool bindings and window-state readers for :mod:`normet.gui.assistant`."""

from __future__ import annotations

import functools
import os
import re
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from PySide6 import QtCore as Qc
from PySide6 import QtWidgets as Qw

from normet.agent import assistant_shared as _sh
from normet.agent import llm, readings

from . import _code, uilang

if TYPE_CHECKING:
    from .assistant import AssistantDock
    from .main_window import MainWindow

CHAIN = _sh.CHAIN


def _asst() -> Any:
    from . import assistant

    return assistant


class _Bridge(Qc.QObject):
    ask = Qc.Signal(object)

    def __init__(self, parent: Qc.QObject) -> None:
        super().__init__(parent)
        self.ask.connect(lambda job: job(), Qc.Qt.ConnectionType.QueuedConnection)


def _checked(widget: Any) -> list[str]:
    return [
        widget.item(i).text()
        for i in range(widget.count())
        if widget.item(i).checkState() == Qc.Qt.CheckState.Checked
    ]


def _set_checked(widget: Any, names: list[str]) -> list[str]:
    have = {widget.item(i).text() for i in range(widget.count())}
    for i in range(widget.count()):
        it = widget.item(i)
        it.setCheckState(
            Qc.Qt.CheckState.Checked if it.text() in names else Qc.Qt.CheckState.Unchecked
        )
    return [n for n in names if n not in have]


def _on_gui(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def wrapper(self: WindowTools, *args: Any, **kwargs: Any) -> Any:
        return self._gui(lambda: fn(self, *args, **kwargs))

    return wrapper


class WindowTools:
    """Readings of the open window and actions driving its steps."""

    OFFERED = (
        ("window", None),
        ("inspect_data", "data"),
        ("model_fit", "model"),
        ("normalised", "normalised"),
        ("decomposition", "decomposed"),
        ("wait_for_run", None),
        ("log", None),
        ("propose_setup", "data"),
        ("train", "data"),
        ("normalise", "model"),
        ("decompose", "model"),
        ("trend", "decomposed"),
        ("trend_breaks", "decomposed"),
        ("rolling", "model"),
        ("multiscale", "normalised"),
        ("pdp", "model"),
        ("polar_plot", "data"),
        ("results", None),
        ("propose_save", "data"),
        ("scm_open", None),
        ("scm_fit", "panel"),
        ("scm_placebo", "scm"),
        ("scm_bands", "scm"),
        ("api_help", None),
        ("carry_out", None),
    )
    WANTING = {
        "data": "no table is open",
        "model": "no model is trained: train first",
        "normalised": "nothing is normalised: normalise first",
        "decomposed": "nothing is decomposed: decompose first",
        "panel": "the SCM Studio has no panel open: scm_open first",
        "scm": "no synthetic control is fitted: scm_fit first",
    }
    BEYOND = {
        "train": "a model with any other setting is normet's build_model in carry_out (api_help('build_model'))",
        "normalise": "a normalisation with any other setting is normet's normalise in carry_out (api_help('normalise'))",
        "decompose": "a decomposition with any other setting is normet's decompose in carry_out (api_help('decompose'))",
        "trend": "a trend of any other series is normet's trend in carry_out (api_help('trend'))",
        "trend_breaks": "a segment split of any other series is normet's detect_trend_breaks in carry_out (api_help('detect_trend_breaks'))",
        "api_help": "name is one of normet's calls, as api_help('') lists them",
        "carry_out": "code is normet's calls on the table open; reasons are said to the analyst",
    }
    SYNONYMS = {
        "carry_out": {"call": "code", "calls": "code", "script": "code", "reason": "reasons"},
        "api_help": {
            "topic": "name",
            "query": "name",
            "symbol": "name",
            "function": "name",
            "call": "name",
        },
        "normalise": {"variables": "resample_vars", "variables_resample": "resample_vars"},
        "pdp": {"var_list": "variables", "vars": "variables"},
        "polar_plot": {"var": "variable", "pollutant": "variable", "stat": "statistic"},
        "train": {
            "n_trials": "budget",
            "max_iter": "budget",
            "time_budget": "budget",
            "split": "split_method",
        },
        "propose_setup": {"predictors": "features", "covariates": "features", "reason": "reasons"},
        "propose_save": {"what": "items", "files": "items", "reason": "reasons"},
    }
    ENVELOPE = {"servername", "toolname", "toolaction", "toolsummary"}
    ARG_TEXT: dict[Any, str] = {
        "reasons": "your reasons, in the analyst's words, shown on the card",
        ("propose_setup", "confidence"): "how sure you are, from 0 to 1 (0.7 = fairly sure)",
        ("propose_save", "items"): "any of 'report', 'results', 'script', 'session'",
        ("propose_setup", "features"): "the predictors: the table's meteorological columns",
        ("api_help", "name"): "one of normet's calls, e.g. 'rolling'; '' lists them",
        (
            "carry_out",
            "code",
        ): "normet's calls on the table open (df), as api_help shows them, printing what the analyst should read",
        ("train", "budget"): "the search trials for the model",
        (
            "trend",
            "series",
        ): "'emission' (the decomposition's emission part), 'met' (its weather part), or 'observed' (the target as recorded)",
        (
            "trend",
            "seasonal",
        ): "'auto' (the window's own choice), 'none' (the classical test), or '24' (hourly), '7' (daily), '12' (monthly) calendar periods",
        (
            "trend_breaks",
            "series",
        ): "'long-term' (the separated long-term trend, the default -- the cycles already taken out), 'emission' (its emission part), 'met' (its weather part) or 'observed' (the target as recorded)",
        (
            "trend_breaks",
            "segments",
        ): "2 to 4: the most segments the fit may split the record into (it stops earlier where a split earns no keep)",
        ("scm_fit", "cutoff"): "the intervention date, YYYY-MM-DD",
    }

    def __init__(self, win: MainWindow, dock: AssistantDock) -> None:
        self.win, self.dock, self.stop, self.called, self._readings = (
            win,
            dock,
            threading.Event(),
            set(),
            {},
        )

    def _sig(self, key: str) -> tuple:
        w = self.win
        own = {
            "inspect_data": (id(w.df_raw), w.target_combo.currentText()),
            "model_fit": (id(w.model),),
            "normalised": (id(w.results.get("normalise")),),
            "decomposition": (id(w.results.get("decompose")),),
        }.get(key, ())
        return (*state_parts(w), *own)

    def _same_once(self, key: str) -> str | None:
        if self.win.runner.busy:
            return None
        sig = self._sig(key)
        if self._readings.get(key) != sig:
            self._readings[key] = sig
            return None
        self._readings.pop(key, None)
        return "Unchanged since you last read it. The whole reading is in your earlier rounds while they last: one more call and it comes whole."

    def _reading(self, key: str, read: Callable[[], str]) -> str:
        return str(
            self._gui(
                lambda: (
                    same
                    if (same := self._same_once(key)) is not None
                    else read() + (_asst()._next(key) if key in _asst().NEXT_TEXT else "")
                )
            )
        )

    def _holds(self) -> set[str]:
        w = self.win
        have = {
            k
            for k, cond in (
                ("data", w.df_raw is not None),
                ("model", w.model is not None),
                ("normalised", "normalise" in w.results),
                ("decomposed", "decompose" in w.results),
            )
            if cond
        }
        if (scm := getattr(w, "_scm_window", None)) is not None and getattr(
            scm, "df", None
        ) is not None:
            have.add("panel")
            if getattr(scm, "result", None) is not None:
                have.add("scm")
        return have

    def check_arguments(self, t: llm.Tool, args: dict[str, Any]) -> str | None:
        import difflib

        props = t.schema.get("properties", {})
        for k in [
            k for k in args if k not in props and k.lower().replace("_", "") in self.ENVELOPE
        ]:
            del args[k]
        for other, own in self.SYNONYMS.get(t.name, {}).items():
            if other in args and own not in args:
                args[own] = args.pop(other)
        need = t.schema.get("required", [])
        unknown, missing = [k for k in args if k not in props], [k for k in need if k not in args]
        if not unknown and not missing:
            return None
        said = [
            f"{k!r} is not one of its arguments"
            + (
                f" (did you mean {close[0]!r}?)"
                if (close := difflib.get_close_matches(k, list(props), n=1))
                else ""
            )
            for k in unknown
        ]
        if missing:
            said.append("it needs " + ", ".join(missing))
        takes = ", ".join(p + ("" if p in need else " (optional)") for p in props) or "nothing"
        return f"{t.name} takes {takes}: {'; '.join(said)}." + (
            f" {self.BEYOND[t.name]}." if t.name in self.BEYOND else ""
        )

    def not_offered(self, name: str) -> str:
        offered = dict(self.OFFERED)
        if name in offered and (need := offered.get(name, "")) not in self._gui(self._holds):
            return f"{name} is not offered now: {self.WANTING.get(need, need)}"
        return f"no tool {name!r}"

    def _gui(self, fn: Callable[[], Any]) -> Any:
        if Qc.QThread.currentThread() is self.win.thread():
            return fn()
        box, done = {}, threading.Event()

        def job() -> None:
            try:
                box["out"] = fn()
            except Exception as exc:  # noqa: BLE001
                box["exc"] = exc
            done.set()

        self.dock.bridge.ask.emit(job)
        done.wait()
        if "exc" in box:
            raise box["exc"]
        return box.get("out")

    def _step(
        self,
        start: Callable[[], None],
        marker: Callable[[], Any],
        describe: Callable[[], str],
        window: Any = None,
    ) -> str:
        ended, box = threading.Event(), {}

        def begin() -> None:
            runner = (window or self.win).runner
            if runner.busy:
                box["error"] = "the window is running something: wait for it to end"
                ended.set()
                return
            box["before"] = marker()
            try:
                start()
            except Exception as exc:  # noqa: BLE001
                box["exc"] = exc
                ended.set()
                return
            if not runner.busy:
                box["error"] = "the window did not start it (it says why on screen)"
                ended.set()
                return

            def finished() -> None:
                runner.finished.disconnect(finished)
                Qc.QTimer.singleShot(0, ended.set)

            runner.finished.connect(finished)

        self.dock.bridge.ask.emit(begin)
        while not ended.wait(0.25):
            if self.stop.is_set():
                return "stopped by the analyst; the window's step carries on and its result comes on screen"
        if "exc" in box:
            raise box["exc"]
        if "error" in box:
            return str(box["error"])
        return str(
            self._gui(
                lambda: (
                    "the step did not finish: the window says why on screen (and in its log)"
                    if marker() is box.get("before")
                    else describe()
                )
            )
        )

    @_on_gui
    def window(self) -> str:
        """The window as it stands: table open, target/predictors, model and results."""
        return state_text(self.win)

    def inspect_data(self, target: str | None = None) -> str:
        """Read the open table's size, span, step, gaps, column roles and target correlations."""

        def read() -> str:
            if self.win.df_raw is None:
                raise ValueError("no table is open in the window")
            return readings.data_reading(
                self.win.df_raw,
                target or self.win.target_combo.currentText() or None,
                name="The table open",
            )

        return self._reading("inspect_data", read)

    def model_fit(self) -> str:
        """Read the trained model's modStats (testing/training/all) and feature importance."""

        def read() -> str:
            if self.win.model is None or self.win.df_prep is None:
                raise ValueError("no model is trained in the window yet")
            return self._fit_now()

        return self._reading("model_fit", read)

    def normalised(self) -> str:
        """Read the normalised series against observed means and meteorological contribution."""

        def read() -> str:
            if (result := self.win.results.get("normalise")) is None:
                raise ValueError("nothing is normalised in the window yet")
            return readings.normalised_reading(result)

        return self._reading("normalised", read)

    def decomposition(self) -> str:
        """Read each decomposition component's mean, spread and range."""

        def read() -> str:
            if (result := self.win.results.get("decompose")) is None:
                raise ValueError("nothing is decomposed in the window yet")
            return readings.decomposition_reading(result)

        return self._reading("decomposition", read)

    def wait_for_run(self, max_wait: float = 600.0) -> str:
        """Wait for the window's running step to finish (up to max_wait s)."""
        t0 = time.monotonic()
        while self._gui(lambda: self.win.runner.busy):
            if time.monotonic() - t0 > float(max_wait):
                return f"still running after {max_wait:.0f} s ({self.win.runner.task_name}); call wait_for_run again"
            if self.stop.wait(0.5):
                return "stopped by the analyst; the window's step carries on"
        return "nothing is running. The window: " + self.window()

    def log(self, lines: int = 40) -> str:
        """Return the last *lines* of the window's log."""
        return (
            "\n".join(
                str(self._gui(lambda: self.win.log_view.toPlainText())).splitlines()[
                    -max(1, int(lines)) :
                ]
            )
            or "(the log is empty)"
        )

    def propose_setup(
        self,
        target: str,
        features: list[str],
        reasons: str,
        confidence: float,
        resample_vars: list[str] | None = None,
    ) -> str:
        """Recommend target, predictors and resample_vars as an interactive card."""

        def check() -> None:
            if (df := self.win.df_raw) is None:
                raise ValueError("no table is open in the window")
            if missing := [c for c in [target, *features] if c not in df.columns]:
                raise ValueError(f"the table has no column {', '.join(missing)}")
            if target in features:
                raise ValueError("the target cannot also be a predictor")

        self._gui(check)
        resample = list(resample_vars or [])
        body = (
            f"**Target:** {target}\n\n**Predictors:** {', '.join(features)}"
            + (f"\n\n**Resample when normalising:** {', '.join(resample)}" if resample else "")
            + f"\n\n{reasons}\n\n*Confidence {max(0.0, min(1.0, float(confidence))):.0%}*"
        )

        def apply() -> str:
            self.win.target_combo.setCurrentText(target)
            unknown = _set_checked(self.win.feature_list, features)
            self.dock.pending_resample = resample
            return "Applied" + (f" ({', '.join(unknown)} not in the list)" if unknown else "")

        if _asst().auto_on():
            said = str(self._gui(apply))
            self.dock.post_card.emit("Proposed set-up", body, apply, said, "Apply", "setup")
            return f"{said} at once (full automatic is on): the panel has the target and predictors ticked. Go on with the chain."
        self.dock.post_card.emit(
            "Proposed set-up",
            body,
            lambda: (
                said := apply(),
                self.dock.train_applied(f"target {target}; predictors {', '.join(features)}"),
                said,
            )[2],
            "",
            "Apply and train",
            "setup",
        )
        return "Shown to the analyst as a card; its Apply ticks the set-up and starts training. Stop here and let them answer."

    def _fit_now(self) -> str:
        return (
            chronos_reading(self.win)
            if self.win._model_is_chronos()
            else readings.model_reading(self.win.df_prep, self.win.model)
        )

    def train(
        self,
        backend: str | None = None,
        budget: int | None = None,
        split_method: str | None = None,
        train_fraction: float | None = None,
        seed: int | None = None,
    ) -> str:
        """Train the model with the panel's set-up and optional overrides; returns the fit."""

        def start() -> None:
            w = self.win
            for combo, val, name in (
                (w.backend_combo, backend, "backend"),
                (w.split_combo, split_method, "split_method"),
            ):
                if val is not None:
                    _choose(combo, val, name)
            for spin, val, cast in (
                (w.budget_spin, budget, int),
                (w.train_fraction_spin, train_fraction, float),
                (w.seed_spin, seed, int),
            ):
                if val is not None:
                    spin.setValue(cast(val))
            w._run_train()

        return self._step(start, lambda: self.win.model, self._fit_now)

    def normalise(
        self,
        resample_vars: list[str] | None = None,
        n_samples: int | None = None,
        quantiles: bool | None = None,
    ) -> str:
        """Run meteorological normalisation with optional overrides; returns the reading."""

        def start() -> None:
            if names := (resample_vars or self.dock.pending_resample):
                _set_checked(self.win.norm_vars, list(names))
                # The proposal sets the first run up; after it the panel is the analyst's.
                self.dock.pending_resample = []
            if n_samples is not None:
                self.win.norm_samples.setValue(int(n_samples))
            if quantiles is not None:
                self.win.norm_quantiles.setChecked(bool(quantiles))
            self.win._run_normalise()

        return self._step(
            start,
            lambda: self.win.results.get("normalise"),
            lambda: readings.normalised_reading(self.win.results["normalise"]),
        )

    def decompose(self, method: str = "emission", n_samples: int | None = None) -> str:
        """Decompose with method 'emission' or 'meteorology'; returns the reading."""
        if method not in ("emission", "meteorology"):
            raise ValueError("method is 'emission' or 'meteorology'")
        if method == "emission" and self._gui(self.win._steps_use_chronos):
            raise ValueError(
                "the emission decomposition is not available on chronos: it reads the calendar off the target's own history, so the time-scale components would come back near zero. Use method='meteorology', or train with flaml or lightgbm."
            )

        def start() -> None:
            self.win.decom_method.setCurrentText(method)
            if n_samples is not None:
                self.win.decom_samples.setValue(int(n_samples))
            self.win._run_decompose()

        return self._step(
            start,
            lambda: self.win.results.get("decompose"),
            lambda: readings.decomposition_reading(self.win.results["decompose"]),
        )

    def trend(self, series: str = "emission", seasonal: str = "auto") -> str:
        """Run Mann-Kendall / Theil-Sen trend test on 'emission', 'met' or 'observed'."""
        if series not in ("emission", "met", "observed"):
            raise ValueError("series is 'emission', 'met' or 'observed'")
        if seasonal not in ("auto", "none", "24", "7", "12"):
            raise ValueError("seasonal is 'auto', 'none', '24', '7' or '12'")
        if series == "emission" and self._gui(self.win._steps_use_chronos):
            raise ValueError(
                "the emission part does not exist on chronos: its decomposition cannot make it. Take series='observed' instead, or 'met' once the meteorological decomposition has run."
            )

        def start() -> None:
            self.win.tre_segments.setValue(1)
            self.win.trend_series.setCurrentText(_asst()._TREND_SERIES_LABELS[series])
            self.win.tre_seasonal.setCurrentText(seasonal)
            self.win._run_trend()

        return self._step(
            start,
            lambda: self.win.results.get("trend"),
            lambda: readings.trend_reading(
                self.win._trend_raw, name=self.win._trend_name or "series"
            ),
        )

    def trend_breaks(
        self, series: str = "long-term", segments: int = 2, n_bootstrap: int | None = None
    ) -> str:
        """Run segmented trend break detection (2..4 segments) on the chosen series."""
        if series not in _asst()._TREND_SERIES_LABELS:
            raise ValueError("series is 'long-term' (the default), 'emission', 'met' or 'observed'")
        if not 2 <= int(segments) <= 4:
            raise ValueError("segments is 2 to 4")
        if series in ("emission", "long-term") and self._gui(self.win._steps_use_chronos):
            raise ValueError(
                "the emission part and its separated long-term trend do not exist on chronos: its decomposition cannot make them. Take series='observed' instead, or 'met' once the meteorological decomposition has run."
            )

        def start() -> None:
            self.win.tre_segments.setValue(int(segments))
            self.win.trend_series.setCurrentText(_asst()._TREND_SERIES_LABELS[series])
            if n_bootstrap is not None:
                self.win.tre_n_bootstrap.setValue(int(n_bootstrap))
            self.win._run_trend()

        return self._step(
            start,
            lambda: self.win.results.get("trend"),
            lambda: readings.trend_breaks_reading(
                self.win._trend_raw, name=self.win._trend_name or "series"
            ),
        )

    def rolling(
        self,
        window_days: int | None = None,
        step_days: int | None = None,
        n_samples: int | None = None,
    ) -> str:
        """Run rolling normalisation across moving windows; returns the reading."""
        if self._gui(self.win._steps_use_chronos):
            raise ValueError(
                "rolling normalisation is not available on chronos: it needs a fitted model's response to the calendar variables, which Chronos reads off the target's own history. Train with flaml or lightgbm."
            )

        def start() -> None:
            for spin, val in (
                (self.win.roll_window, window_days),
                (self.win.roll_step, step_days),
                (self.win.roll_samples, n_samples),
            ):
                if val is not None:
                    spin.setValue(int(val))
            self.win._run_rolling()

        return self._step(
            start,
            lambda: self.win.results.get("rolling"),
            lambda: (
                readings.rolling_reading(self.win.results["rolling"]) + _asst()._next("rolling")
            ),
        )

    def multiscale(
        self,
        fast_days: int | None = None,
        meso_days: int | None = None,
        slow_days: int | None = None,
    ) -> str:
        """Run multi-scale rolling band decomposition; returns the tab reading."""
        if self._gui(self.win._steps_use_chronos):
            raise ValueError(
                "the multi-scale decomposition is not available on chronos: it runs rolling normalisations, which need a fitted model's response to the calendar variables. Train with flaml or lightgbm."
            )

        def start() -> None:
            for spin, val in (
                (self.win.ms_fast, fast_days),
                (self.win.ms_meso, meso_days),
                (self.win.ms_slow, slow_days),
            ):
                if val is not None:
                    spin.setValue(int(val))
            self.win._run_multiscale()

        return self._step(
            start,
            lambda: getattr(self.win, "_multiscale_raw", None),
            lambda: _tab_says(self.win.tab_multiscale),
        )

    def pdp(self, variables: list[str] | None = None, grid_points: int | None = None) -> str:
        """Compute partial dependence on *variables* at *grid_points* values."""

        def start() -> None:
            if variables and (unknown := _set_checked(self.win.pdp_vars, list(variables))):
                raise ValueError(f"the model has no variable {', '.join(unknown)}")
            if grid_points is not None:
                self.win.pdp_grid.setValue(int(grid_points))
            self.win._run_pdp()

        return self._step(
            start,
            lambda: self.win.results.get("pdp"),
            lambda: readings.pdp_reading(self.win.results["pdp"]) + _asst()._next("pdp"),
        )

    def polar_plot(self, variable: str | None = None, statistic: str = "mean") -> str:
        """Open the wind polar plot for *variable* and return direction/speed means."""
        from .polar_window import STATISTICS, wind_columns

        stats = [s for _label, s in STATISTICS]
        if statistic not in stats:
            raise ValueError(f"statistic is one of {', '.join(stats)}")

        def show() -> str:
            if (w := self.win).df_raw is None:
                raise ValueError("no table is open in the window")
            frame, ws, wd = wind_columns(
                w.df_raw.set_index("date") if "date" in w.df_raw.columns else w.df_raw
            )
            if ws is None or wd is None:
                raise ValueError(
                    "the table has no wind speed and direction (ws, wd, or u10 and v10)"
                )
            if (var := variable or w.target_combo.currentText()) not in frame.columns:
                raise ValueError(f"the table has no column {var}")
            w.open_polar_plot()
            if (pw := getattr(w, "_polar_window", None)) is not None:
                _choose(pw.var_combo, var, "variable")
                pw.stat_combo.setCurrentIndex(stats.index(statistic))
            return _wind_reading(frame, var, ws, wd)

        return str(self._gui(show))

    @_on_gui
    def results(self) -> str:
        """Read every populated result tab's verdict, notes and tables."""
        return _all_tabs_say(self.win)

    def propose_save(self, items: list[str], reasons: str) -> str:
        """Offer to save report, results, script or session files to a chosen folder."""
        want = [str(i).strip().lower() for i in items]
        if (bad := [i for i in want if i not in _asst().SAVE_ITEMS]) or not want:
            raise ValueError(
                f"items: any of {', '.join(_asst().SAVE_ITEMS)} ({', '.join(bad) or 'none'} given)"
            )
        want = list(dict.fromkeys(want))
        body = (
            "**Save:**\n\n"
            + "\n".join(f"- {i}: {_asst().SAVE_TEXT[i]}" for i in want)
            + f"\n\n{reasons}"
        )
        if _asst().auto_on():
            said = str(self._gui(lambda: self.dock.save_items(want, auto=True)))
            self.dock.post_card.emit("Save", body, lambda: said, said, "Save", "")
            folder, written, skipped = self.dock.last_saved
            return (
                f"Carried out at once (full automatic is on): {said} into {folder}: "
                + (", ".join(os.path.basename(p) for p in written) or "nothing")
                + ("; not saved: " + "; ".join(skipped) if skipped else "")
                + ". Go on with the chain."
            )
        self.dock.post_card.emit(
            "Save", body, lambda: self.dock.save_items(want, auto=False), "", "Save", ""
        )
        return "Shown to the analyst with a Save button; nothing is written until they click it and pick a folder. Stop here and let them answer."

    def _scm(self) -> Any:
        if (w := getattr(self.win, "_scm_window", None)) is None or w.df is None:
            raise ValueError("the SCM Studio has no panel open: scm_open first")
        return w

    @_on_gui
    def scm_open(self, example: str = "") -> str:
        """Open the SCM Studio with *example* ('ulez'/'synthetic') or the main panel."""
        self.win.open_scm_studio()
        w = self.win._scm_window
        if example:
            w.load_example(example)
        elif w.df is None and getattr(w, "_main_df", None) is not None:
            if w._panel_candidate(w._main_df) is None:
                raise ValueError("the table open is not a panel: no unit column repeats over dates")
            w._use_main_data()
        if w.df is None:
            raise ValueError("no panel: give example='ulez', or open a panel in the SCM Studio")
        return _scm_design(w)

    def scm_fit(
        self,
        treated: str | None = None,
        cutoff: str | None = None,
        backend: str | None = None,
        donors: list[str] | None = None,
    ) -> str:
        """Fit a synthetic control in the SCM Studio and return diagnostics."""

        def start() -> None:
            w = self._scm()
            for combo, val, name in (
                (w.treated_combo, treated, "treated"),
                (w.backend_combo, backend, "backend"),
            ):
                if val is not None:
                    _choose(combo, val, name)
            if cutoff is not None:
                if not (d := Qc.QDate.fromString(str(cutoff)[:10], "yyyy-MM-dd")).isValid():
                    raise ValueError("cutoff is a date, YYYY-MM-DD")
                w.cutoff_edit.setDate(d)
            if donors and (unknown := _set_checked(w.donor_list, list(donors))):
                raise ValueError(f"the panel has no unit {', '.join(unknown)}")
            w._run_fit()

        w = self._gui(self._scm)
        return self._step(
            start, lambda: getattr(w, "result", None), lambda: _scm_fit_reading(w), window=w
        )

    @staticmethod
    def _not_bayes(w: Any) -> None:
        if w.backend_combo.currentText() == "bayesian":
            raise ValueError(
                "placebo tests and donor-resampling bands are not available for the bayesian backend: it gives its own posterior credible bands. Choose another backend and fit again."
            )

    def scm_placebo(self, kind: str = "space") -> str:
        """Run space or time placebo tests in the SCM Studio."""
        if kind not in ("space", "time"):
            raise ValueError("kind is 'space' or 'time'")
        w = self._gui(self._scm)
        self._gui(lambda: self._not_bayes(w))
        tab = w.tab_pspace if kind == "space" else w.tab_ptime
        return self._step(
            w._run_placebo_space if kind == "space" else w._run_placebo_time,
            lambda: _tab_says(tab),
            lambda: _tab_says(tab),
            window=w,
        )

    def scm_bands(self, method: str | None = None) -> str:
        """Compute SCM uncertainty bands with optional *method* override."""
        w = self._gui(self._scm)
        self._gui(lambda: self._not_bayes(w))

        def start() -> None:
            if method is not None:
                _choose(w.unc_method, method, "method")
            w._run_uncertainty()

        return self._step(
            start, lambda: _tab_says(w.tab_unc), lambda: _tab_says(w.tab_unc), window=w
        )

    def api_help(self, name: str = "") -> str:
        """List normet's API calls (name='') or show one call's signature and docstring."""
        if name.strip() in {n for n, _ in self.OFFERED}:
            return f"{name.strip()} is not a call for carry_out: it is a tool of yours -- call it as your tool list describes it."
        return _code.api_help(name)

    def carry_out(self, code: str, reasons: str) -> str:
        """Propose or run Python code using normet's API on the open table."""
        if not code.strip():
            raise ValueError("no code")
        body = f"```\n{code.strip()}\n```\n\n{reasons}"
        if _asst().auto_on():
            self.dock.post_card.emit("Run in the window", body, lambda: "Ran", "Ran", "Run", "run")
            df, df_prep, model = self._gui(
                lambda: (self.win.df_raw, self.win.df_prep, self.win.model)
            )
            return "Ran at once (full automatic is on).\n\n" + _code.run_code(
                code, df, df_prep, model
            )
        self.dock.post_card.emit(
            "Run in the window",
            body,
            lambda: (self.dock.run_code(code), "Running…")[1],
            "",
            "Run",
            "run",
        )
        return "Shown to the analyst as a card; Run carries it out on the table, and their next message says what it gave. Stop here and let them answer."

    def tools(self) -> list[llm.Tool]:
        have = self._gui(self._holds)
        offered = {n for n, need in self.OFFERED if need is None or need in have}
        out = [t for t in self.all_tools() if t.name in offered]
        for t in out:
            for arg, schema in t.schema.get("properties", {}).items():
                if text := (self.ARG_TEXT.get((t.name, arg)) or self.ARG_TEXT.get(arg)):
                    schema["description"] = text
        return out

    def all_tools(self) -> list[llm.Tool]:
        return [llm.as_tool(getattr(self, name)) for name, _ in self.OFFERED]


def _choose(combo: Any, text: str, what: str) -> None:
    offered = [combo.itemText(i) for i in range(combo.count())]
    if text not in offered:
        raise ValueError(f"{what} is one of {', '.join(offered)}, not {text!r}")
    combo.setCurrentText(text)


def _tab_says(tab: Any) -> str:
    lines = [
        lbl.text().strip()
        for lbl in tab.findChildren(Qw.QLabel)
        if lbl.isVisibleTo(tab) and lbl.text().strip() and "<" not in lbl.text()
    ]
    for tw in tab.findChildren(Qw.QTableWidget):
        if not tw.isVisibleTo(tab) or not tw.rowCount():
            continue
        header = [
            (tw.horizontalHeaderItem(c).text() if tw.horizontalHeaderItem(c) else "")
            for c in range(tw.columnCount())
        ]
        rows = [
            [(tw.item(r, c).text() if tw.item(r, c) else "") for c in range(tw.columnCount())]
            for r in range(min(tw.rowCount(), 30))
        ]
        lines += ["", readings.table(header, rows)]
    return "\n".join(lines) or "The tab shows nothing in words yet."


def _all_tabs_say(win: MainWindow) -> str:
    out = [
        f"## {win.tabs.tabText(i)}\n{said}"
        for i in range(win.tabs.count())
        if (said := _tab_says(win.tabs.widget(i))) and not said.startswith("The tab shows nothing")
    ]
    return "\n\n".join(out) or "No result tab says anything yet: nothing has run."


def _wind_reading(frame: Any, var: str, ws: str, wd: str) -> str:
    import pandas as pd

    if (d := frame[[var, ws, wd]].apply(pd.to_numeric, errors="coerce").dropna()).empty:
        raise ValueError(f"no rows have {var}, {ws} and {wd} all")
    names = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    by_dir = d.groupby(
        pd.Categorical([names[int(((x % 360) + 22.5) // 45) % 8] for x in d[wd]], categories=names),
        observed=False,
    )[var].agg(["mean", "count"])
    by_speed = d.groupby(pd.qcut(d[ws], 4, duplicates="drop"), observed=True)[var].mean()
    share = 100.0 * by_dir["count"] / by_dir["count"].sum()
    return "\n".join(
        [
            f"{var} by wind direction ({len(d):,} rows with wind; the polar plot is open):",
            "",
            readings.table(
                ["from", f"mean {var}", "% of hours"],
                [[k, r["mean"], s] for (k, r), s in zip(by_dir.iterrows(), share, strict=True)],
            ),
            "",
            f"{var} by wind speed ({ws}, quartiles):",
            "",
            readings.table(
                [f"{ws} range", f"mean {var}"],
                [[f"{iv.left:.2f}–{iv.right:.2f}", v] for iv, v in by_speed.items()],
            ),
        ]
    )


def _scm_design(w: Any) -> str:
    n_units = w.df[w.unit_combo.currentText()].nunique() if w.unit_combo.currentText() else 0
    offered = ", ".join(w.backend_combo.itemText(i) for i in range(w.backend_combo.count()))
    return f"The SCM Studio has a panel of {len(w.df):,} rows, {n_units} units; outcome {w.outcome_combo.currentText()}, unit column {w.unit_combo.currentText()}, date column {w.date_combo.currentText()}. Treated unit {w.treated_combo.currentText()}, cutoff {w.cutoff_edit.date().toString('yyyy-MM-dd')}, {len(_checked(w.donor_list))} donors ticked, backend {w.backend_combo.currentText()} (offered: {offered})."


def _scm_fit_reading(w: Any) -> str:
    d = w.diagnostics or {}
    rows = [
        [k, d.get(k)]
        for k in ("pre_r2", "pre_rmse", "att", "effective_n_donors", "n_donors", "top_donors")
        if k in d
    ]
    return "\n".join(
        s
        for s in (
            readings.table(["diagnostic", "value"], rows) if rows else "",
            _tab_says(w.tab_fit),
        )
        if s
    )


def chronos_reading(win: MainWindow) -> str:
    est = win.model
    head = f"The model is {getattr(est, 'model_name', 'chronos')} (on {getattr(est, 'device', '?')}), zero-shot: nothing is fitted, so there is no held-out fit or feature importance. Its check is covariate sensitivity -- how far the median forecast moves when the future meteorology is shuffled. Near zero, the model is reading the series' own history, not the weather, and its normalised series means little."
    if win.chronos_check is None:
        return head + "\nThe check could not be run on this record (see the Model tab)."
    shift, (level, said) = win.chronos_check
    rows = [
        ["mean absolute median shift", shift.get("mean_abs_shift")],
        ["max absolute median shift", shift.get("max_abs_shift")],
        ["shift as % of the prediction", shift.get("pct_of_prediction")],
    ]
    return "\n".join(
        [
            head,
            "",
            readings.table(["", "value"], rows),
            "",
            f"The window's verdict ({level}): {said}",
        ]
    )


def suggested_message(win: MainWindow, called: set[str]) -> str:
    if win.df_raw is None:
        return "What can you do in this window?"
    if win.runner.busy:
        return "Wait for the step under way, then tell me how it went."
    if win.model is None:
        return (
            "Train the model with the set-up in the panel."
            if "propose_setup" in called
            else "Look at the data and propose a target and predictors."
        )
    if "normalise" not in win.results:
        return "How well does the model fit? If it is good enough, normalise."
    if "decompose" not in win.results:
        return "What does the normalised series show? Then decompose it."
    return "Summarise what the analysis shows."


def unstamp(text: str) -> str:
    return re.sub(r"^\s*\[?Window now:[^\]\n]*\]\s*", "", text)


def state_text(win: MainWindow) -> str:
    return "; ".join(state_parts(win))


def state_brief(parts: list[str]) -> str:
    return f"as before -- {parts[0]}; unchanged since the last message"


def state_parts(win: MainWindow) -> list[str]:
    if win.df_raw is None:
        return ["no table open"]
    parts = [f"table: {win.file_label.text().splitlines()[0]} ({len(win.df_raw):,} rows)"]
    if left := (0 if win.df_loaded is None else len(win.df_loaded) - len(win.df_raw)):
        parts[0] += f", {left:,} rows left out of every step (Data tab, Exclude)"
    if target := win.target_combo.currentText():
        parts.append(f"target: {target}")
    parts += [
        f"predictors ticked: {', '.join(f for f in _checked(win.feature_list) if f != target) or 'none'}",
        f"backend: {win.backend_combo.currentText()}",
    ]
    if win.model is not None:
        parts.append(f"model trained on: {', '.join(win.trained_features)}")
    if made := [
        k for k in ("normalise", "decompose", "rolling", "pdp", "trend") if k in win.results
    ]:
        from ._shell import report_language

        parts += [
            f"results: {', '.join(made)}",
            f"the report in {uilang.LANGUAGES[report_language()]}",
        ]
    if win.runner.busy:
        parts.append(f"running: {win.runner.task_name}")
    if (scm := getattr(win, "_scm_window", None)) is not None and getattr(
        scm, "df", None
    ) is not None:
        parts.append(
            "SCM Studio: a panel open"
            + (", a fit made" if getattr(scm, "result", None) is not None else "")
        )
    if _asst().auto_on():
        parts.append("the Assistant's full automatic is on: what it proposes is applied at once")
    return parts


def chain_left(win: MainWindow, called: set[str]) -> list[str]:
    if win.df_raw is None:
        return []
    trained = win.model is not None
    done = {
        "data": trained or "inspect_data" in called,
        "setup": trained or "propose_setup" in called,
        "train": trained,
        "normalise": "normalise" in win.results,
        "decompose": "decompose" in win.results,
    }
    left = [s for s in CHAIN if not done[s]]
    return ["wait", *left] if win.runner.busy else left


def reply_language_text(talk: str | None = None) -> str:
    return _sh.format_reply_language(talk, uilang.language())


def window_task_text(text: str, talk: str | None = None) -> str:
    return f"{text}\n\n[{reply_language_text(talk)}]"


def nudge_text(left: list[str], state: str, talk: str | None = None) -> str:
    return _sh.format_nudge(
        left,
        f"Window now: {state}.",
        _asst().CHAIN_TEXT,
        _asst().CHAIN_TEXT["wait"],
        reply_language_text(talk),
    )
