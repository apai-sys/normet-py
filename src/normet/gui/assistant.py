"""View -> Assistant: language-model dock working with normet's window tools."""

from __future__ import annotations

import functools
import html
import json
import os
import re
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from PySide6 import QtCore as Qc
from PySide6 import QtGui as Qg
from PySide6 import QtWidgets as Qw

from normet.agent import assistant_cli, llm, readings
from normet.agent import assistant_loop as _loop
from normet.agent import assistant_shared as _sh
from normet.agent.assistant_kernel import (
    KERNEL_SLASH_COMMANDS,
    expand_kernel_slash_command,
    verify_reply_numeric_claims,
)
from normet.agent.mcp_http import ToolServer
from normet.core.i18n import written_language

from . import _code, uilang
from ._widgets import WrappedLabel, cfg, hbox, make_btn, vbox
from .chatview import ChatView, Look, composer_sheet
from .theme import theme_manager

if TYPE_CHECKING:
    from .main_window import MainWindow

AUTO_NUDGES, AUTO_RETRIES, AUTO_STALLS = _sh.AUTO_NUDGES, _sh.AUTO_RETRIES, _sh.AUTO_STALLS
CHAIN, REPLY_IN, UNPARSED = _sh.CHAIN, _sh.REPLY_IN, _sh.UNPARSED
without_next, split_next, documents_folder = _sh.visible_part, _sh.split_next, _sh.documents_folder

SYSTEM = """\
You are an assistant to an analyst using normet, which removes the effect of weather
from air-quality time series (meteorological normalisation, or de-weathering): a
machine-learning model of the pollutant is trained on meteorology and time, then the
meteorology is resampled so that what remains is the change weather does not explain.
You work in normet's window, with the table the analyst has open; your tools read what
the window holds and run its steps the way its buttons do.

Work in the window's order, as the analyst asks: look at the data (inspect_data, with
the target), agree the target and predictors (propose_setup), train (train), read the
model (model_fit), normalise (normalise), read it (normalised), decompose
(decompose, then decomposition), and test the trend of a series (trend; its
segmented form, where the trend breaks, is trend_breaks).

Which tool does what the analyst asks:
- The window's own steps are tools, each run as its button runs it, with the settings
  the analyst named (and no others): train (backend, budget, split, seed), normalise,
  decompose, rolling (rolling normalisation), multiscale, pdp (partial dependence),
  trend (the trend analysis of a series: Mann-Kendall, Theil-Sen slope, block-bootstrap
  corrected), polar_plot (a variable by wind direction and speed), and the SCM
  Studio's synthetic control: scm_open, scm_fit, scm_placebo, scm_bands. results
  reads every result tab. propose_save(items, reasons) offers to save the reports, the
  result tables, the script or the session, into a folder the analyst picks.
- Everything else normet's API does goes to the analyst with carry_out: code on the
  table open, CODE_CONVENTIONS api_help("") lists the API and api_help(name) shows a
  call; write a call from what api_help shows. Do not say normet cannot do something
  before api_help("") has listed what it does.

Where you help most is what to model and how to read the result. RECOMMEND, with your
reasons and how sure you are; the analyst decides.
- Put a target and predictors to the analyst with propose_setup: a card whose Apply
  button ticks them in the panel and starts training. Predictors are meteorological
  columns (wind, temperature, humidity, pressure, boundary layer height, radiation,
  cloud, rain); normet adds the time features itself.
  Say what you left out and why. After proposing, stop and let the analyst answer: their
  Apply trains the model, and their next message says so -- do not train it again.
- Train, normalise or decompose only when the analyst has asked or agreed: each takes
  time (training can take minutes), so say what you start before starting it.
- Judge a model on the 'testing' rows (R2, RMSE, FAC2) and say plainly where it is weak.
- Describe the normalised series by the means the reading gives; do not claim a trend or
  a cause the numbers do not show.
Quote normet's numbers as the tools give them; do not compute or invent others.
Each message starts with the window as it stands ([Window now: ...]).
Answer in the language the analyst writes in. The panel shows Markdown; keep it short.
End every reply with one line of its own, <!-- next: ... -->, holding the message the
analyst is most likely to send next: in their language, as they would type it, following
from what you just said -- an offer you made, its acceptance; a question you asked, its
likely answer. The panel puts it in their box as a suggestion, not in your reply.
"""
_ASKED = """\
  Say what you left out and why. After proposing, stop and let the analyst answer: their
  Apply trains the model, and their next message says so -- do not train it again.
- Train, normalise or decompose only when the analyst has asked or agreed: each takes
  time (training can take minutes), so say what you start before starting it.
"""
_AUTO = """\
  Say what you left out and why. Full automatic is on: the set-up is applied the moment
  you propose it, and no one is asked.
- Work the chain to its end without waiting for a click: look at the data, propose the
  set-up, train, normalise and decompose, reading each result as it comes (a step returns
  its reading once it has ended). Say what ran and where it stands.
"""

API_MODELS = (
    "anthropic:claude-sonnet-5-5",
    "anthropic:claude-opus-5-5",
    "anthropic:claude-haiku-5-5",
    "deepseek:deepseek-chat",
)
AUTO_KEY, SAVE_KEY, SERVERS_KEY, EXTRA_KEY, TYPED_KEY = (
    "assistant/auto",
    "assistant/save_folder",
    "assistant/servers",
    "assistant/extra_models",
    "assistant/typed",
)
MAX_ROUNDS, MAX_TOKENS, KEEP_ROUNDS, AUTO_RETRY_WAIT = 30, 16384, 2, 20.0
FOLDED, PINNED = (
    llm.ContextPolicy.FOLDED,
    ("inspect_data", "model_fit", "normalised", "decomposition", "results"),
)
NEXT_TEXT = {
    "inspect_data": "propose_setup -- the target and the meteorological predictors, with your reasons (what you left out and why)",
    "model_fit": "where the testing rows fit well (R2, FAC2), normalise; where they do not, say what to change -- predictors, the budget, the backend",
    "normalised": "decompose: 'emission' splits the normalised series by time scale, 'meteorology' the weather's part by variable; rolling or multiscale show how the weather's part moves over the record",
    "decomposition": "results reads each tab; trend tests the series for a trend (Mann-Kendall, Theil-Sen, the block-bootstrap-corrected p where the record is autocorrelated); pdp shows how the model answers each variable; polar_plot where the target comes from by the wind",
    "rolling": "multiscale reads the bands between rolling widths (it needs the normalisation); results reads every tab",
    "pdp": "results reads every tab; polar_plot reads the target by wind direction",
}
CHAIN_TEXT = {
    "wait": "the step under way: wait_for_run",
    "data": "the data looked at: inspect_data, with the target",
    "setup": "the target and predictors: propose_setup (applied at once)",
    "train": "the model: train, and say how well it fits the testing rows",
    "normalise": "the normalisation: normalise",
    "decompose": "the decomposition: decompose (method='meteorology' on chronos, where the emission one is not available)",
}
CHAIN_WORDS = {
    "wait": "the run under way",
    "data": "a look at the data",
    "setup": "the set-up",
    "train": "training",
    "normalise": "the normalisation",
    "decompose": "the decomposition",
}
LOCAL, ADD_SERVER, SAVE_ITEMS = (
    ("lmstudio",),
    "Add a server…",
    ("report", "results", "script", "session"),
)
SAVE_TEXT = {
    "report": "an HTML report for each result tab that has been run",
    "results": "each result table as CSV",
    "script": "the command log as a Python script that repeats the session",
    "session": "the whole session as a normet results file (File -> Load Results reads it back)",
}
INPUT_PLACEHOLDER = "Ask about the data, or type / for commands… (Enter sends)"
_NAME, _SESSION_KEYS, _MUTED = (
    re.compile(r"^[A-Za-z0-9_.-]+$"),
    {},
    "color: palette(placeholder-text);",
)
_TREND_SERIES_LABELS = {
    "long-term": "long-term trend (separated)",
    "emission": "emission part (emi_total)",
    "met": "meteorology part (met_total)",
    "observed": "observed target",
}


def _settings() -> Qc.QSettings:
    return Qc.QSettings("apai-sys", "normet-gui")


def auto_on() -> bool:
    return bool(_settings().value(AUTO_KEY, False, type=bool))


def chosen_folder() -> str | None:
    chosen = str(_settings().value(SAVE_KEY, "") or "")
    return chosen if chosen and os.path.isdir(chosen) else None


def auto_folder(data_path: str | None) -> str:
    if chosen := chosen_folder():
        return chosen
    d = os.path.dirname(os.path.abspath(data_path)) if data_path else ""
    return (
        os.path.join(d, "normet-auto")
        if d and os.path.isdir(d) and os.access(d, os.W_OK) and not _sh.shipped_folder(d)
        else _sh.documents_folder()
    )


def _start_folder(win: MainWindow) -> str:
    start = auto_folder(getattr(win, "_data_path", None))
    if not os.path.isdir(start):
        parent = os.path.dirname(start)
        start = parent if os.path.isdir(parent) else os.path.expanduser("~")
    return start


def _folder_link(folder: str) -> str:
    return f'<a href="{Qc.QUrl.fromLocalFile(folder).toString()}">{html.escape(folder)}</a>'


def dataset_key(win: MainWindow) -> str:
    return getattr(win, "_data_path", None) or f"unsaved table {id(win.df_raw)}"


def dataset_keys(win: MainWindow) -> list[str]:
    keys = [dataset_key(win)] if win.df_raw is not None else []
    if (df := getattr(getattr(win, "_scm_window", None), "df", None)) is not None:
        keys.append(f"SCM panel {id(df)}")
    return keys


def save_into(win: MainWindow, folder: str, items: list[str]) -> tuple[list[str], list[str]]:
    """Write requested *items* from *win* into *folder*; returns ``(written, skipped)``."""
    import pandas as pd

    os.makedirs(folder, exist_ok=True)
    written, skipped = [], []
    tables = {k: v for k, v in win.results.items() if isinstance(v, pd.DataFrame)}
    for item in dict.fromkeys(items):
        try:
            if item == "results":
                if not tables:
                    skipped.append("results (no result table yet)")
                for key, table in tables.items():
                    path = os.path.join(folder, f"normet_{key}.csv")
                    table.to_csv(path)
                    written.append(path)
            elif item == "report":
                from normet import generate_html_report, make_run

                from ._shell import report_language

                if not tables:
                    skipped.append("report (no result table yet)")
                for key, table in tables.items():
                    run = make_run(
                        table,
                        kind=key,
                        config=win.get_config(),
                        df=win.df_raw,
                        model=win.model,
                        seed=win.seed_spin.value(),
                    )
                    path = os.path.join(folder, f"normet_{key}_report.html")
                    generate_html_report(run, path, lang=report_language())
                    written.append(path)
            elif item == "script":
                if not len(win.command_log):
                    skipped.append("script (nothing in the command log yet)")
                    continue
                path = os.path.join(folder, "normet_session.py")
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(win.command_log.script())
                written.append(path)
            elif item == "session":
                if win.df_raw is None:
                    skipped.append("session (no table is open)")
                    continue
                import joblib

                from ._saved import SUFFIX

                path = os.path.join(folder, "normet_session" + SUFFIX)
                joblib.dump(win.session_bundle(), path, compress=3)
                written.append(path)
        except Exception as exc:  # noqa: BLE001
            skipped.append(f"{item} ({type(exc).__name__}: {exc})")
    return written, skipped


def _next(key: str) -> str:
    return "\nThen: " + NEXT_TEXT[key] + "."


def system_prompt() -> str:
    return (SYSTEM.replace(_ASKED, _AUTO) if auto_on() else SYSTEM).replace(
        "CODE_CONVENTIONS", f"written in {_code.CONVENTIONS}"
    )


def keychain_get(provider: str) -> str | None:
    return _sh.keychain_get(provider, skip_test_home=False)


def keychain_store(provider: str, key: str) -> bool:
    return _sh.keychain_store(provider, key, skip_test_home=False)


def find_key(provider: str) -> str | None:
    env = (llm.provider_spec(provider) or ("", "", None))[2]
    return (
        _SESSION_KEYS.get(provider)
        or keychain_get(provider)
        or (llm._zshrc_key(env) if env else None)
        or (os.environ.get(env) if env else None)
    )


def _stored(key: str) -> Any:
    try:
        return json.loads(str(_settings().value(key, "")) or "null")
    except ValueError:
        return None


def saved_servers() -> dict[str, dict[str, Any]]:
    return got if isinstance(got := _stored(SERVERS_KEY), dict) else {}


def load_servers() -> None:
    for name, s in saved_servers().items():
        try:
            llm.register_provider(
                name, s["address"], key_env=_sh.key_variable(name) if s.get("key") else None
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            continue


def keep_server(name: str, address: str, needs_key: bool) -> None:
    llm.register_provider(name, address, key_env=_sh.key_variable(name) if needs_key else None)
    servers = saved_servers()
    servers[name] = {"address": address.strip().rstrip("/"), "key": needs_key}
    _settings().setValue(SERVERS_KEY, json.dumps(servers))


def drop_server(name: str) -> None:
    llm.forget_provider(name)
    servers = saved_servers()
    if servers.pop(name, None) is not None:
        _settings().setValue(SERVERS_KEY, json.dumps(servers))


def remember_model(name: str) -> None:
    if name.partition(":")[0] not in llm.custom_providers():
        return
    got = _stored(EXTRA_KEY)
    _settings().setValue(
        EXTRA_KEY,
        json.dumps([name, *[m for m in (got if isinstance(got, list) else []) if m != name]][:20]),
    )


def models_offered() -> list[str]:
    got = _stored(EXTRA_KEY)
    return list(
        dict.fromkeys(
            [
                *API_MODELS,
                *llm.hpc_models(),
                *(m for m in (got if isinstance(got, list) else []) if isinstance(m, str)),
            ]
        )
    )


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
                    else read() + (_next(key) if key in NEXT_TEXT else "")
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

        if auto_on():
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
            self.win.trend_series.setCurrentText(_TREND_SERIES_LABELS[series])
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
        if series not in _TREND_SERIES_LABELS:
            raise ValueError("series is 'long-term' (the default), 'emission', 'met' or 'observed'")
        if not 2 <= int(segments) <= 4:
            raise ValueError("segments is 2 to 4")
        if series in ("emission", "long-term") and self._gui(self.win._steps_use_chronos):
            raise ValueError(
                "the emission part and its separated long-term trend do not exist on chronos: its decomposition cannot make them. Take series='observed' instead, or 'met' once the meteorological decomposition has run."
            )

        def start() -> None:
            self.win.tre_segments.setValue(int(segments))
            self.win.trend_series.setCurrentText(_TREND_SERIES_LABELS[series])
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
            lambda: readings.rolling_reading(self.win.results["rolling"]) + _next("rolling"),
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
            lambda: readings.pdp_reading(self.win.results["pdp"]) + _next("pdp"),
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
        if (bad := [i for i in want if i not in SAVE_ITEMS]) or not want:
            raise ValueError(
                f"items: any of {', '.join(SAVE_ITEMS)} ({', '.join(bad) or 'none'} given)"
            )
        want = list(dict.fromkeys(want))
        body = (
            "**Save:**\n\n" + "\n".join(f"- {i}: {SAVE_TEXT[i]}" for i in want) + f"\n\n{reasons}"
        )
        if auto_on():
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
        if auto_on():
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
    if auto_on():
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
        left, f"Window now: {state}.", CHAIN_TEXT, CHAIN_TEXT["wait"], reply_language_text(talk)
    )


class _Composer(Qw.QPlainTextEdit):
    send = Qc.Signal()

    def __init__(self) -> None:
        super().__init__()
        self.suggestion = ""

    def keyPressEvent(self, e: Qg.QKeyEvent) -> None:  # noqa: N802
        if e.key() in (Qc.Qt.Key.Key_Return, Qc.Qt.Key.Key_Enter) and not (
            e.modifiers() & Qc.Qt.KeyboardModifier.ShiftModifier
        ):
            self.send.emit()
            return
        if e.key() == Qc.Qt.Key.Key_Tab and self.suggestion and not self.toPlainText().strip():
            self.setPlainText(self.suggestion)
            self.moveCursor(Qg.QTextCursor.MoveOperation.End)
            return
        super().keyPressEvent(e)


class _ChatThread(Qc.QThread):
    event, failed, talk, auto = Qc.Signal(object), Qc.Signal(str), None, False

    def __init__(
        self, model: llm.ChatModel, messages: list[dict[str, Any]], tools: WindowTools
    ) -> None:
        super().__init__()
        self.model, self.messages, self.box = model, messages, tools

    def _note(self, text: str) -> None:
        self.event.emit({"type": "note", "text": text})

    def _left(self) -> list[str]:
        return list(self.box._gui(lambda: chain_left(self.box.win, self.box.called)))

    def _mend(self) -> None:
        for m in self.messages:
            if (
                m["role"] == "assistant"
                and not m.get("calls")
                and not (m.get("text") or "").strip()
            ):
                m["text"] = "(empty reply)"

    def _close(self, text: str) -> None:
        if self.messages and self.messages[-1]["role"] != "assistant":
            self.messages.append({"role": "assistant", "text": text, "calls": []})

    def _policy(self) -> llm.ContextPolicy:
        return llm.ContextPolicy(
            KEEP_ROUNDS,
            PINNED if self.auto else (),
            reset_on_tools=("train", "normalise", "decompose"),
        )

    def _payload(self) -> list[dict[str, Any]]:
        return self._policy().prepare(self.messages)

    def _pinned(self) -> set[str]:
        return llm.ContextPolicy(KEEP_ROUNDS, PINNED)._pinned_ids(self.messages)

    def run(self) -> None:
        self.auto, turn_tool_outputs, last_reply = auto_on(), [], [""]

        def _on_reply(reply: Any, stored_text: str, _r: str, _st: bool, _sr: bool) -> None:
            if stored_text:
                last_reply[0] = stored_text
            self.event.emit(
                {
                    "type": "model",
                    "text": reply.text,
                    "calls": [{"name": c.name, "arguments": c.arguments} for c in reply.calls],
                }
            )

        def _on_tool(c: Any, text: str, error: bool) -> None:
            if not error:
                turn_tool_outputs.append(str(text or ""))
            self.event.emit(
                {
                    "type": "tool",
                    "name": c.name,
                    "arguments": c.arguments,
                    "output": text,
                    "error": error,
                }
            )

        def _on_done(_sug: str | None) -> None:
            clean, _ = split_next(unstamp(last_reply[0]))
            if (
                clean
                and turn_tool_outputs
                and (audit := verify_reply_numeric_claims(clean, turn_tool_outputs)).get(
                    "checked", 0
                )
                > 0
            ):
                self.event.emit({"type": "claim_audit", **audit})

        _loop.run_agentic_turn(
            _loop.AgenticLoopConfig(
                model=self.model,
                system_prompt=system_prompt,
                messages=self.messages,
                prepare_payload=lambda msgs: self._policy().prepare(msgs),
                get_tools=self.box.tools,
                is_cancelled=self.box.stop.is_set,
                mend_messages=lambda note: self._mend() if note is None else self._close(note),
                check_arguments=lambda t, a: (
                    fn(t, a) if (fn := getattr(self.box, "check_arguments", None)) else None
                ),
                not_offered=lambda n, _b: (
                    str(fn(n))
                    if (fn := getattr(self.box, "not_offered", None))
                    else f"no tool {n!r}"
                ),
                pop_images=lambda: [],
                called=self.box.called,
                auto=self.auto,
                chain_left=self._left,
                build_nudge=lambda left: nudge_text(
                    left, str(self.box._gui(lambda: state_text(self.box.win))), self.talk
                ),
                sleep_cancellable=lambda s: (self.box.stop.wait(s), self.box.stop.is_set())[1],
                wait_tool_names=frozenset({"wait_for_run"}),
                max_parallel_tools=1,
                max_rounds=MAX_ROUNDS,
                free_waits=10,
                retry_wait=AUTO_RETRY_WAIT,
                strip_next_from_messages=False,
                cancel_tool_text="stopped by the analyst before this call ran",
                nudge_note_template="Full automatic: not finished, so it goes on -- left: {left}.",
                format_nudge_left=lambda left: ", ".join(CHAIN_WORDS[s] for s in left),
                mutate_call_arguments=True,
            ),
            _loop.LoopCallbacks(
                on_reply=_on_reply,
                on_usage=lambda u: self.event.emit({"type": "usage", "usage": u}),
                on_tool_result=_on_tool,
                on_note=self._note,
                on_error=self.failed.emit,
                on_stopped=lambda _r: self._note("Stopped."),
                on_done=_on_done,
            ),
        )


class _ModelBox(Qw.QComboBox):
    def __init__(self, on_open: Callable[[], None]) -> None:
        super().__init__()
        self._on_open = on_open

    def showPopup(self) -> None:  # noqa: N802
        self._on_open()
        super().showPopup()


def _ok_cancel(dlg: Qw.QDialog) -> Qw.QDialogButtonBox:
    return cfg(
        Qw.QDialogButtonBox(
            Qw.QDialogButtonBox.StandardButton.Ok | Qw.QDialogButtonBox.StandardButton.Cancel
        ),
        on={"accepted": dlg.accept, "rejected": dlg.reject},
    )


def _muted_note(text: str, wrap: bool = True) -> Qw.QLabel:
    return cfg(Qw.QLabel(text), wordWrap=wrap, styleSheet=_MUTED)


class _ServerDialog(Qw.QDialog):
    def __init__(self, parent: Qw.QWidget, provider: str, kind: str, address: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle("API key" if kind == "builtin" else "Model server")
        self.key_edit = cfg(Qw.QLineEdit(), echoMode=Qw.QLineEdit.EchoMode.Password)
        self.addr_edit = cfg(
            Qw.QLineEdit(address),
            placeholderText="http://127.0.0.1:11443/v1" if kind == "custom" else None,
        )
        items: list[Any] = [Qw.QLabel(f"Key for {provider}:"), self.key_edit]
        if kind == "hpc":
            items.append(
                _muted_note(
                    "The address is hpc-agent's forward, found at each message. Without a key here, the one hpc-agent keeps in OpenCode's config is used."
                )
            )
        elif kind == "custom":
            items += [
                Qw.QLabel("Address of the server (OpenAI-compatible):"),
                self.addr_edit,
                *(
                    [_muted_note("Empty the address to remove this server.", wrap=False)]
                    if address
                    else []
                ),
            ]
        vbox(*items, _ok_cancel(self), parent=self, margins=(12, 12, 12, 12))


class _AddServerDialog(Qw.QDialog):
    def __init__(self, parent: Qw.QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add a server")
        items: list[Any] = []
        for attr, title, initial, ph, secret in (
            ("name_edit", "Name of the server", "local", "", False),
            (
                "addr_edit",
                "Address of the server (OpenAI-compatible).",
                "",
                "http://127.0.0.1:8080/v1",
                False,
            ),
            ("model_edit", "Model the server serves", "", "qwen3:32b", False),
            ("key_edit", "API key, if the server wants one", "", "", True),
        ):
            edit = cfg(
                Qw.QLineEdit(initial),
                placeholderText=ph or None,
                echoMode=Qw.QLineEdit.EchoMode.Password if secret else None,
            )
            setattr(self, attr, edit)
            items += [cfg(Qw.QLabel(title), wordWrap=True), edit]
        self.error = cfg(Qw.QLabel(""), wordWrap=True)
        vbox(*items, self.error, _ok_cancel(self), parent=self, margins=(12, 12, 12, 12))

    def accept(self) -> None:
        name, address = self.name_edit.text().strip(), self.addr_edit.text().strip()
        for bad, msg in (
            (not _NAME.match(name), "A name is letters, digits, '_', '-' and '.'."),
            (
                name in assistant_cli.AGENTS or name in llm.hpc_clusters(),
                f"{name} is a model's own name; choose another one.",
            ),
            (
                not address.startswith(("http://", "https://")),
                "The address begins with http:// or https://.",
            ),
            (not self.model_edit.text().strip(), "Give the model the server serves."),
        ):
            if bad:
                self.error.setText(msg)
                return
        super().accept()


class _ContextChip(Qw.QToolButton):
    def __init__(self, parent: Qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self._full = ""
        cfg(
            self,
            sizePolicy=(Qw.QSizePolicy.Policy.Preferred, Qw.QSizePolicy.Policy.Preferred),
            minimumWidth=24,
        )

    def minimumSizeHint(self) -> Qc.QSize:  # noqa: N802
        return Qc.QSize(24, super().minimumSizeHint().height())

    def set_full_text(self, text: str) -> None:
        self._full = text
        self.setToolTip(text)
        self._fit_text()

    def resizeEvent(self, event: Any) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._fit_text()

    def _fit_text(self) -> None:
        if self._full:
            uilang.set_elided(
                self, self._full, max(32, self.width() - 16 if self.width() > 64 else 220)
            )


class _PromptCard(Qw.QFrame):
    chosen = Qc.Signal(str)

    def __init__(self, question: str, look: Look, parent: Qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self._look, self._hover = look, False
        self.label, self._glyph = (
            WrappedLabel(question, target_width=230, min_width=120),
            Qw.QLabel("⤵"),
        )
        for w in (self.label, self._glyph):
            w.setAttribute(Qc.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        cfg(
            self,
            objectName="welcome_card",
            cursor=Qc.Qt.CursorShape.PointingHandCursor,
            toolTip="Insert into message box",
        )
        self.setSizePolicy(Qw.QSizePolicy.Policy.Preferred, Qw.QSizePolicy.Policy.Minimum)
        hbox(
            (self.label, 1),
            (self._glyph, 0, Qc.Qt.AlignmentFlag.AlignVCenter),
            parent=self,
            margins=(11, 9, 11, 9),
            spacing=8,
        )
        self.style_look(look)

    def style_look(self, look: Look) -> None:
        self._look, c = look, Qg.QColor.name
        self.setStyleSheet(
            f"QFrame#welcome_card {{ background: {c(look.hover if self._hover else look.card)}; border: 1px solid {c(look.border)}; border-radius: 10px; }}"
        )
        cfg(
            self.label,
            font=look.font(max(11.0, look.size - 0.5)),
            styleSheet=f"color: {c(look.text)};",
        )
        cfg(self._glyph, font=look.font(look.small), styleSheet=f"color: {c(look.muted)};")

    def enterEvent(self, event: Any) -> None:  # noqa: N802
        self._hover = True
        self.style_look(self._look)
        super().enterEvent(event)

    def leaveEvent(self, event: Any) -> None:  # noqa: N802
        self._hover = False
        self.style_look(self._look)
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802
        if event.button() == Qc.Qt.MouseButton.LeftButton:
            self.chosen.emit(self.label.text())
            event.accept()
            return
        super().mouseReleaseEvent(event)


class _Welcome(Qw.QWidget):
    chosen = Qc.Signal(str)

    def __init__(self, look: Look, parent: Qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self._look, self.cards = look, []
        self.tile = cfg(
            Qw.QLabel("✦"), alignment=Qc.Qt.AlignmentFlag.AlignCenter, fixedSize=(32, 32)
        )
        self.title = Qw.QLabel("Ask about your analysis")
        self.subtitle = WrappedLabel(
            "Reads the active table, fits and results through normet's tools.",
            target_width=220,
            min_width=120,
        )
        self.cards_lay = vbox(spacing=8)
        vbox(
            hbox(
                (self.tile, 0, Qc.Qt.AlignmentFlag.AlignTop),
                (vbox(self.title, self.subtitle, spacing=2), 1),
                spacing=10,
            ),
            self.cards_lay,
            parent=self,
            margins=(0, 6, 0, 0),
            spacing=12,
        )
        self.style_look(look)

    def style_look(self, look: Look) -> None:
        self._look, c = look, Qg.QColor.name
        cfg(
            self.tile,
            font=look.font(16),
            styleSheet=f"background: {c(look.hover)}; color: {c(look.accent)}; border-radius: 8px;",
        )
        cfg(self.title, font=look.font(14, bold=True), styleSheet=f"color: {c(look.text)};")
        cfg(self.subtitle, font=look.font(look.small), styleSheet=f"color: {c(look.muted)};")
        for card in self.cards:
            card.style_look(look)

    def set_prompts(self, questions: list[str]) -> None:
        while self.cards_lay.count():
            if (w := self.cards_lay.takeAt(0).widget()) is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.cards = []
        for q in questions:
            card = cfg(_PromptCard(q, self._look), on={"chosen": self.chosen.emit})
            self.cards_lay.addWidget(card)
            self.cards.append(card)


class _QtCliRelay(Qc.QObject):
    """Thread-safe Qt signal relay for headless :class:`~normet.agent.assistant_cli.CliChat`."""

    text = Qc.Signal(str)
    step = Qc.Signal(str)
    turn_done = Qc.Signal(object)
    failed = Qc.Signal(str)
    ended = Qc.Signal()


class AssistantDock(Qw.QDockWidget):
    """Dockable AI Assistant panel with model selector, slash menu, and proposal cards."""

    post_card = Qc.Signal(str, str, object, str, str, str)
    _tool_started, _tool_ended = Qc.Signal(str, object), Qc.Signal(str, str, bool)

    def __init__(self, win: MainWindow) -> None:
        super().__init__("Assistant", win)
        cfg(self, objectName="assistantDock", minimumWidth=300)
        self.win, self.bridge, self.tools = win, _Bridge(self), WindowTools(win, self)
        self.pending_resample, self.messages, self.notes, self._open_tools = [], [], [], []
        self._model_next = self._state_parts = self._thread = self._cli = self._server = (
            self._talk
        ) = self._typed_at = self._acting = self._welcome = None
        self.usage, self._cli_text, self._retried, self.consented, self._typed_draft = (
            {"input": 0, "output": 0},
            "",
            False,
            set(),
            "",
        )
        self._typed = [t for t in (_stored(TYPED_KEY) or []) if isinstance(t, str)][-50:]
        self.last_saved: tuple[str, list[str], list[str]] = ("", [], [])
        self._agents = {label: (agent, model) for label, agent, model in assistant_cli.choices()}
        body = Qw.QWidget()
        v = vbox(parent=body, margins=(10, 8, 10, 10), spacing=8)
        load_servers()
        self._build_header(v)
        self.view = ChatView()
        self.working = self.view.working
        v.addWidget(self.view, 1)
        v.addWidget(self.working)
        self._build_composer(v)
        self.setWidget(body)
        self.view.restyled.connect(self._style_composer)
        self._style_composer(self.view.look)
        cfg(
            Qg.QShortcut(Qg.QKeySequence(Qg.QKeySequence.StandardKey.Find), body),
            context=Qc.Qt.ShortcutContext.WidgetWithChildrenShortcut,
            on={"activated": self.view.open_find},
        )
        theme_manager().themeChanged.connect(self._follow_theme)
        win.runner.finished.connect(self._step_ended)
        cfg(
            self,
            on={
                "post_card": self._post_card,
                "_tool_started": self._on_tool_started,
                "_tool_ended": self._on_tool_ended,
            },
        )
        self._sync_key_button()
        self._fill_efforts()
        if not all(assistant_cli.find_cli(cmd) for cmd, _ in assistant_cli.AGENTS.values()):
            assistant_cli.login_path_in_background()
        self._show_welcome()

    def _build_header(self, v: Qw.QVBoxLayout) -> None:
        self.model_box = cfg(
            _ModelBox(self._refresh_models),
            editable=True,
            toolTip="An API model as provider:model (anthropic, openai, deepseek, gemini, lmstudio); a model hpc-agent forwards from a cluster (bede:model, csf3:model); a server of your own (name:model, its address given by Key…); or a command-line agent signed in to your own plan: Claude Code, Codex, Antigravity agy or GitHub Copilot. Add a server… names one of your own in one dialog.",
            sizeAdjustPolicy=Qw.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon,
            minimumContentsLength=10,
            on={"activated": lambda _i=0: self._model_name_start()},
        )
        self.model_box.addItems([*models_offered(), *self._agents, ADD_SERVER])
        self.model_box.setCurrentText(str(_settings().value("assistant/model", API_MODELS[0])))
        self._model_name_start()
        self._model_before_server = self.model_box.currentText()
        self.model_box.currentTextChanged.connect(self._model_chosen)
        self.effort_box = cfg(
            Qw.QComboBox(),
            toolTip="Effort: how long the model thinks before it answers; auto leaves the server's own.",
            sizeAdjustPolicy=Qw.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon,
            minimumContentsLength=4,
            on={"currentTextChanged": self._effort_changed},
        )
        self.key_btn = cfg(
            make_btn(
                "Key…",
                self.ask_key,
                tip="Store this provider's API key in the macOS keychain (or for this session); for a server of your own, also its address.",
            ),
            minimumWidth=44,
        )
        self.auto_btn = cfg(
            Qw.QToolButton(),
            text="Auto",
            checkable=True,
            checked=auto_on(),
            popupMode=Qw.QToolButton.ToolButtonPopupMode.MenuButtonPopup,
            toolTip="Full automatic: the set-up the Assistant proposes is applied at once, and it works the analysis through -- data, set-up, training, normalisation, decomposition -- without waiting for you.",
            on={"toggled": self._auto_chosen, "clicked": self._auto_clicked},
        )
        auto_menu = Qw.QMenu(self.auto_btn)
        auto_menu.addAction("Save folder…", lambda: self._pick_auto_folder())
        auto_menu.addAction("What full automatic does…", self._about_auto)
        self.auto_btn.setMenu(auto_menu)
        controls = (self.model_box, self.effort_box, self.key_btn, self.auto_btn)
        row_h = max(w.sizeHint().height() for w in controls)
        for w in controls:
            w.setFixedHeight(row_h)
        self.context_btn = cfg(
            _ContextChip(),
            objectName="context_chip",
            cursor=Qc.Qt.CursorShape.PointingHandCursor,
            toolTip="Inspect attached context & privacy",
            on={"clicked": self.show_context},
        )
        v.addLayout(hbox((self.model_box, 1), self.effort_box, self.key_btn))
        v.addLayout(hbox(self.auto_btn, None, self.context_btn, spacing=5))
        self._refresh_context_chip()

    def _build_composer(self, v: Qw.QVBoxLayout) -> None:
        self.composer_box = cfg(Qw.QFrame(), objectName="composer")
        self.composer = cfg(
            _Composer(),
            objectName="composer_input",
            frameShape=Qw.QFrame.Shape.NoFrame,
            placeholderText=INPUT_PLACEHOLDER,
            on={"send": self.send, "textChanged": self._fit_input},
        )
        self.composer.installEventFilter(self)
        self.status = cfg(
            Qw.QLabel(""),
            objectName="composer_status",
            styleSheet=_MUTED,
            sizePolicy=(Qw.QSizePolicy.Policy.Ignored, Qw.QSizePolicy.Policy.Preferred),
        )
        self.slash_btn = cfg(
            Qw.QToolButton(),
            objectName="composer_slash",
            text="/",
            toolTip="Slash commands (/inspect, /train, /diagnose, /mediation, /eiv…)",
            popupMode=Qw.QToolButton.ToolButtonPopupMode.InstantPopup,
        )
        slash_menu = Qw.QMenu(self.slash_btn)
        for cmd_name, cmd_desc in KERNEL_SLASH_COMMANDS.items():
            slash_menu.addAction(f"{cmd_name}  —  {cmd_desc[:54]}").triggered.connect(
                lambda _c=False, c=cmd_name: self._insert_slash(c)
            )
        self.slash_btn.setMenu(slash_menu)
        for attr, label, obj, slot, tip, enabled in (
            (
                "new_btn",
                "New chat",
                "composer_new",
                self.new_conversation,
                "Start a new conversation.",
                True,
            ),
            ("stop_btn", "Stop", "composer_stop", self.stop, "", False),
            ("send_btn", "Send", "composer_send", self.send, "", True),
        ):
            setattr(
                self, attr, cfg(make_btn(label, slot, tip=tip, enabled=enabled), objectName=obj)
            )
        vbox(
            self.composer,
            hbox(
                (self.status, 1),
                self.slash_btn,
                self.new_btn,
                self.stop_btn,
                self.send_btn,
                spacing=6,
            ),
            parent=self.composer_box,
            margins=(10, 6, 8, 6),
            spacing=4,
        )
        v.addWidget(self.composer_box)

    def _style_composer(self, look: Look) -> None:
        self.composer_box.setStyleSheet(composer_sheet(look))
        self.composer.setFont(look.font())
        if hasattr(self, "context_btn"):
            self._style_context_chip(look)
        if self._welcome is not None:
            self._welcome.style_look(look)
        self._fit_input()

    def _fit_input(self) -> None:
        lines, margin = (
            int(self.composer.document().documentLayout().documentSize().height()),
            int(self.composer.document().documentMargin()),
        )
        self.composer.setFixedHeight(
            max(2, min(8, lines)) * self.composer.fontMetrics().lineSpacing() + 2 * margin + 4
        )

    def _follow_theme(self, _dark: bool = False) -> None:
        self.view.follow_palette()

    def changeEvent(self, e: Qc.QEvent) -> None:  # noqa: N802
        super().changeEvent(e)
        if e.type() == Qc.QEvent.Type.PaletteChange and hasattr(self, "view"):
            self.view.follow_palette()

    def _suggest(self, text: str) -> None:
        self.composer.suggestion = text
        self.composer.setPlaceholderText(text or INPUT_PLACEHOLDER)

    def _step_ended(self) -> None:
        self._refresh_context_chip()
        if not self.busy() and self.messages_sent():
            self._say_tokens()
            self._suggest(suggested_message(self.win, self.tools.called))

    def _say_tokens(self) -> None:
        self.status.setText(
            f"tokens: {self.usage['input']:,} in, {self.usage['output']:,} out"
            if (self.usage["input"] or self.usage["output"])
            else ""
        )

    def messages_sent(self) -> bool:
        return bool(self.messages) or self._cli is not None

    def train_applied(self, what: str) -> None:
        if self.win.runner.busy:
            self.view.note("A step is running: train once it has ended.")
            self.notes.append(
                f"[The analyst applied the proposed set-up ({what}); a step was running, so training did not start.]"
            )
            return
        self.win._run_train()
        if not self.win.runner.busy:
            self.view.note("Training did not start: the window says why.")
            self.notes.append(
                f"[The analyst applied the proposed set-up ({what}), but the window did not start training (it says why on screen).]"
            )
            return
        self.view.note("Training started in the window.")
        self.status.setText(f"{self.win.runner.task_name} running in the window…")
        self.notes.append(
            f"[The analyst applied the proposed set-up ({what}) and training started in the window: wait_for_run, then model_fit reads it. Do not train it again.]"
        )

    def _post_card(
        self, title: str, body: str, apply: Callable[[], str], applied: str, action: str, kind: str
    ) -> None:
        ref: list[Qw.QPushButton] = []

        def acting() -> str:
            self._acting = ref[0] if ref else None
            try:
                return apply()
            finally:
                self._acting = None

        ref.append(self.view.card(title, body, acting, applied, action, kind))

    @staticmethod
    def _reopen(button: Qw.QPushButton | None, action: str) -> None:
        if button is not None:
            Qc.QTimer.singleShot(0, lambda: (button.setText(action), button.setEnabled(True)))

    def run_code(self, code: str) -> None:
        w, card = self.win, self._acting
        item = self.view.tool("carry_out", {"lines": len(code.strip().splitlines())})

        def done(said: str) -> None:
            failed = "\nError:\n" in f"\n{said}"
            self.view.tool_done(item, said, failed)
            if card is not None:
                self.view.card_done(card, "Failed" if failed else "Ran")
            self.notes.append("[The analyst ran your code. What it gave:\n" + said + "]")
            if not self.busy() and self.messages_sent():
                self._suggest(suggested_message(w, self.tools.called))

        def failed(message: str) -> None:
            self.view.tool_done(item, message, True)
            if card is not None:
                self.view.card_done(card, "Failed")
            self.notes.append(f"[The analyst ran your code; it failed: {message}]")

        if not w.runner.submit(
            "carry out", _code.run_code, done, failed, code, w.df_raw, w.df_prep, w.model
        ):
            self.view.tool_done(item, "A step is running: run it again once it has ended.", True)
            self._reopen(card, "Run")

    def eventFilter(self, obj: Qc.QObject, ev: Qc.QEvent) -> bool:  # noqa: N802
        if (box := getattr(self, "composer", None)) is not None and obj is box:
            if ev.type() in (Qc.QEvent.Type.FocusIn, Qc.QEvent.Type.FocusOut):
                self.composer_box.setProperty("focus", ev.type() == Qc.QEvent.Type.FocusIn)
                self.composer_box.style().unpolish(self.composer_box)
                self.composer_box.style().polish(self.composer_box)
            elif (
                isinstance(ev, Qg.QKeyEvent)
                and ev.type() == Qc.QEvent.Type.KeyPress
                and ev.key() in (Qc.Qt.Key.Key_Up, Qc.Qt.Key.Key_Down)
                and ev.modifiers() == Qc.Qt.KeyboardModifier.NoModifier
                and self._typed_key(ev.key())
            ):
                return True
        return super().eventFilter(obj, ev)

    def _typed_key(self, key: Qc.Qt.Key) -> bool:
        box = self.composer
        blk = box.textCursor().blockNumber()
        if (
            not (
                (blk == 0) if key == Qc.Qt.Key.Key_Up else (blk == box.document().blockCount() - 1)
            )
            or not self._typed
        ):
            return False
        if key == Qc.Qt.Key.Key_Up:
            if self._typed_at is None:
                self._typed_draft, self._typed_at = box.toPlainText(), len(self._typed) - 1
            elif self._typed_at > 0:
                self._typed_at -= 1
            self._typed_show(self._typed[self._typed_at])
            return True
        if self._typed_at is None:
            return False
        if self._typed_at < len(self._typed) - 1:
            self._typed_at += 1
            self._typed_show(self._typed[self._typed_at])
        else:
            self._typed_at = None
            self._typed_show(self._typed_draft)
        return True

    def _typed_show(self, text: str) -> None:
        self.composer.setPlainText(text)
        self.composer.moveCursor(Qg.QTextCursor.MoveOperation.End)

    def _remember_typed(self, text: str) -> None:
        if not self._typed or self._typed[-1] != text:
            self._typed.append(text)
            del self._typed[:-50]
        self._typed_at, self._typed_draft = None, ""
        _settings().setValue(TYPED_KEY, json.dumps(self._typed))

    def _is_agent(self) -> bool:
        return self.model_box.currentText() in self._agents

    def _fill_efforts(self) -> None:
        name = self.model_box.currentText().strip()
        if agent := self._agents.get(name):
            offered, key, default = assistant_cli.efforts(*agent), "assistant/effort", "medium"
        else:
            provider, _, model = name.partition(":")
            raw = llm.reasoning_efforts(provider, model)
            offered, key, default = (("auto", *raw) if raw else ()), "assistant/effort_api", "auto"
        self.effort_box.blockSignals(True)
        self.effort_box.clear()
        self.effort_box.addItems(list(offered))
        kept = str(_settings().value(key, default))
        self.effort_box.setCurrentText(
            kept if kept in offered else (offered[len(offered) // 2] if offered else "")
        )
        self.effort_box.blockSignals(False)
        self.effort_box.setVisible(bool(offered))

    def _effort_changed(self, effort: str) -> None:
        if effort:
            _settings().setValue(
                "assistant/effort" if self._is_agent() else "assistant/effort_api", effort
            )
        self._close_cli()

    def _sync_key_button(self) -> None:
        name = self.model_box.currentText().strip()
        self.key_btn.setEnabled(
            not self._is_agent() and ":" in name and bool(_NAME.match(name.partition(":")[0]))
        )

    def _model_name_start(self) -> None:
        if (edit := self.model_box.lineEdit()) is not None:
            edit.setCursorPosition(0)

    def _model_chosen(self, name: str) -> None:
        if name == ADD_SERVER:
            Qc.QTimer.singleShot(0, self.add_server)
            return
        self._model_before_server = name
        self._model_changed(name)

    def add_server(self) -> None:
        dlg = _AddServerDialog(self)
        if dlg.exec() != Qw.QDialog.DialogCode.Accepted:
            self.model_box.setCurrentText(self._model_before_server)
            return
        name, model = dlg.name_edit.text().strip(), dlg.model_edit.text().strip()
        self.view.note(self.apply_server(name, dlg.key_edit.text(), dlg.addr_edit.text()))
        if name not in llm.custom_providers() and name not in llm.PROVIDERS:
            self.model_box.setCurrentText(self._model_before_server)
            return
        full = f"{name}:{model}"
        remember_model(full)
        if self.model_box.findText(full) < 0:
            self.model_box.insertItem(max(self.model_box.count() - 1, 0), full)
        self.model_box.setCurrentText(full)

    def _model_changed(self, name: str) -> None:
        self._sync_key_button()
        self._fill_efforts()
        _settings().setValue("assistant/model", name)
        self._close_cli()

    def _refresh_models(self) -> None:
        clusters, live = llm.hpc_clusters(), llm.hpc_models()
        assistant_cli.forget_model_cache()
        self.model_box.blockSignals(True)
        for label in list(self._agents):
            if (idx := self.model_box.findText(label)) >= 0:
                self.model_box.removeItem(idx)
        self._agents = {label: (agent, model) for label, agent, model in assistant_cli.choices()}
        self.model_box.insertItems(self.model_box.count() - 2, list(self._agents))
        current = self.model_box.currentText()
        for i in reversed(range(self.model_box.count())):
            if (
                (text := self.model_box.itemText(i)).partition(":")[0] in clusters
                and text not in live
                and text != current
            ):
                self.model_box.removeItem(i)
        for m in live:
            if self.model_box.findText(m) < 0:
                self.model_box.insertItem(len(API_MODELS), m)
        self.model_box.setCurrentText(current)
        self.model_box.blockSignals(False)

    def ask_key(self) -> None:
        if not _NAME.match(provider := self.model_box.currentText().partition(":")[0].strip()):
            return
        kind = (
            "builtin"
            if provider in llm.PROVIDERS
            else ("hpc" if provider in llm.hpc_clusters() else "custom")
        )
        known = llm.custom_providers().get(provider)
        dlg = _ServerDialog(self, provider, kind, known[1] if known else "")
        if dlg.exec() == Qw.QDialog.DialogCode.Accepted:
            self.view.note(self.apply_server(provider, dlg.key_edit.text(), dlg.addr_edit.text()))

    def apply_server(self, provider: str, key: str, address: str = "") -> str:
        key, address, said = key.strip(), address.strip(), []
        if provider not in llm.PROVIDERS and provider not in llm.hpc_clusters():
            if not address:
                if provider in llm.custom_providers():
                    drop_server(provider)
                    return f"The {provider} server is removed."
                return f"Give the address of {provider} to add it as a server."
            try:
                keep_server(
                    provider,
                    address,
                    bool(key) or bool(saved_servers().get(provider, {}).get("key")),
                )
            except ValueError as exc:
                return str(exc)
            said.append(f"The {provider} server is kept at {address}.")
        if key:
            _SESSION_KEYS[provider] = key
            said.append(
                f"The {provider} key is kept in {'the macOS keychain' if keychain_store(provider, key) else 'this session'}."
            )
        self._sync_key_button()
        return " ".join(said) or "Nothing changed."

    def _model(self) -> llm.Model:
        name = self.model_box.currentText().strip()
        provider = name.partition(":")[0]
        if ":" in name and _NAME.match(provider) and llm.provider_spec(provider) is None:
            raise ValueError(
                f"No server is named {provider!r}: click Key… to give its address, or use one of "
                + ", ".join(llm.known_providers())
            )
        effort = self.effort_box.currentText() if self.effort_box.count() else ""
        model = llm.Model(
            name,
            api_key=find_key(provider) if llm.provider_spec(provider) else None,
            max_tokens=MAX_TOKENS,
            effort=None if effort in ("", "auto") else effort,
        )
        llm.ca_bundle()
        remember_model(name)
        return model

    def busy(self) -> bool:
        return (self._thread is not None and self._thread.isRunning()) or (
            self._cli is not None and self._cli.running()
        )

    def _provider(self) -> str:
        agent = self._agents.get(self.model_box.currentText())
        return agent[0] if agent else self.model_box.currentText().strip().partition(":")[0]

    def context_label(self) -> str:
        table = (
            "Table: none"
            if self.win.df_raw is None
            else "Table: "
            + (os.path.basename(src) if (src := getattr(self.win, "_data_path", None)) else "open")
        )
        return f"{table} · target: {self._target() or 'none'}"

    def _target(self) -> str:
        combo = getattr(self.win, "target_combo", None)
        try:
            return combo.currentText().strip() if combo is not None else ""
        except RuntimeError:
            return ""

    def _refresh_context_chip(self) -> None:
        if (btn := getattr(self, "context_btn", None)) is not None:
            btn.set_full_text(self.context_label())
        if (welcome := getattr(self, "_welcome", None)) is not None:
            welcome.set_prompts(self.welcome_prompts())

    def _style_context_chip(self, look: Look) -> None:
        c = Qg.QColor.name
        cfg(
            self.context_btn,
            styleSheet=f"QToolButton#context_chip {{ background: {c(look.hover)}; color: {c(look.muted)}; border: none; border-radius: 6px; padding: 2px 7px; }} QToolButton#context_chip:hover {{ color: {c(look.text)}; }}",
            font=look.font(look.small),
        )

    def welcome_prompts(self) -> list[str]:
        if self.win.df_raw is None:
            return [
                "What data do I need to train a model?",
                "Summarize what the current workspace holds.",
                "How do I choose a target and predictors?",
            ]
        if not self._target():
            return [
                "Inspect the table and propose a target and predictors.",
                "Which meteorological covariates should I use?",
                "Summarize the table's coverage and gaps.",
            ]
        if getattr(self.win, "model", None) is None:
            return [
                "Train the model with this set-up and read the fit.",
                "Which predictors carry most of the signal?",
                "Say what would improve this fit.",
            ]
        return [
            "Read the fit and say what would improve it.",
            "Normalise the record with this model.",
            "Decompose the emission signal and summarize the trend.",
        ]

    def _show_welcome(self) -> None:
        if self._welcome is not None:
            self._welcome.set_prompts(self.welcome_prompts())
            return
        self._welcome = cfg(_Welcome(self.view.look), on={"chosen": self._fill_from_welcome})
        self._welcome.set_prompts(self.welcome_prompts())
        self.view.welcome(self._welcome)

    def _hide_welcome(self) -> None:
        if self._welcome is not None:
            self.view._lay.removeWidget(self._welcome)
            self._welcome.hide()
            self._welcome.setParent(None)
            self._welcome.deleteLater()
            self._welcome = None

    def _fill_from_welcome(self, question: str) -> None:
        self.composer.setPlainText(question)
        self.composer.setFocus()
        self.composer.moveCursor(Qg.QTextCursor.MoveOperation.End)

    def show_context(self) -> None:
        win, provider, look, c = self.win, self._provider(), self.view.look, Qg.QColor.name
        local, keys = provider in LOCAL, dataset_keys(win)
        consented = not local and bool(keys) and all((provider, k) in self.consented for k in keys)
        dlg = cfg(Qw.QDialog(self), windowTitle="Attached context & privacy")
        detail = (
            " · ".join(
                [
                    os.path.basename(getattr(win, "_data_path", "") or "") or "open, unsaved",
                    f"{int(win.df_raw.shape[0])} rows",
                    f"{int(win.df_raw.shape[1])} columns",
                ]
            )
            if win.df_raw is not None
            else "No dataset open"
        )
        rows = [
            hbox(
                cfg(Qw.QLabel(lbl + ":"), styleSheet=f"color: {c(look.muted)};", minimumWidth=88),
                (cfg(Qw.QLabel(val), wordWrap=True), 1),
            )
            for lbl, val in (
                ("Dataset", detail),
                ("Active results", "a trained model is on screen" if win.results else "None"),
                ("Target", self._target() or "None"),
            )
        ]
        btns = [
            None,
            *(
                [
                    make_btn(
                        "Revoke",
                        lambda: (
                            [self.consented.discard((provider, k)) for k in keys],
                            dlg.accept(),
                        ),
                    )
                ]
                if consented
                else []
            ),
            make_btn("Close", dlg.accept),
        ]
        vbox(
            cfg(Qw.QLabel("Attached context & privacy"), styleSheet="font-weight: 600;"),
            *rows,
            cfg(Qw.QLabel("Provider data consent"), styleSheet="font-weight: 600;"),
            cfg(
                Qw.QLabel(
                    "Local — nothing leaves this machine"
                    if local
                    else ("Approved for this dataset" if consented else "Will ask before sending")
                ),
                styleSheet=f"color: {c(look.ok if local or consented else look.muted)};",
            ),
            cfg(
                Qw.QLabel(
                    "Summary readings only — raw time-series tables never leave this machine."
                ),
                wordWrap=True,
                styleSheet=f"color: {c(look.muted)};",
            ),
            hbox(*btns),
            parent=dlg,
            margins=(12, 12, 12, 12),
            spacing=8,
        )
        dlg.exec()

    def _confirm(self, title: str, text: str) -> bool:
        b = Qw.QMessageBox.StandardButton
        return Qw.QMessageBox.question(self, title, text, b.Yes | b.No, b.No) == b.Yes

    def _consent(self, path: str | None = None) -> bool:
        provider, keys = self._provider(), [path] if path else dataset_keys(self.win)
        pairs = [(provider, k) for k in keys]
        if provider in LOCAL or not keys or all(p in self.consented for p in pairs):
            return True
        spec = llm.provider_spec(provider)
        host = (
            {
                "claude-code": "Anthropic, through Claude Code and your sign-in",
                "codex": "OpenAI, through Codex and your ChatGPT sign-in",
                "agy": "Google, through agy and your subscription",
                "copilot": "GitHub, through Copilot's CLI and your sign-in",
            }.get(provider)
            or (
                f"{provider}, your job on that cluster through hpc-agent's tunnel"
                if provider in llm.hpc_clusters()
                and provider not in llm.PROVIDERS
                and provider not in llm.custom_providers()
                else None
            )
            or (Qc.QUrl(spec[1]).host() if spec else "")
            or provider
        )
        if not self._confirm(
            f"Send to {provider}?",
            f"The assistant sends what normet's tools read of the table open to {provider} ({host}): the table's size and span, each column's name, role, missing values, range and correlation with the target, the model's fit scores and feature importance, the normalised and decomposed series' means and ranges, the trend statistics -- and what the code it writes for you prints -- with your messages.\n\nIt does not send the table itself, row by row.\n\nAllow it for this data set?",
        ):
            return False
        self.consented.update(pairs)
        return True

    def send(self, text: str | None = None) -> None:
        if (
            text := (text if isinstance(text, str) else self.composer.toPlainText()).strip()
        ) and not self.busy():
            self._dispatch(text, typed=True)

    def can_task(self) -> bool:
        if self.busy() or not self.model_box.currentText().strip():
            return False
        if (provider := self._provider()) in LOCAL:
            return True
        return bool(keys := dataset_keys(self.win)) and all(
            (provider, k) in self.consented for k in keys
        )

    def task(self, text: str) -> bool:
        if not (text := str(text).strip()):
            return False
        if self.busy():
            self.view.note("The assistant is mid-turn: the window's ask waits for it.")
            return False
        if not self.model_box.currentText().strip() or not self.can_task():
            return False
        self._dispatch(text, typed=False)
        return True

    def _insert_slash(self, cmd: str) -> None:
        self._fill_from_welcome(cmd + " ")

    def _dispatch(self, text: str, typed: bool) -> None:
        self._hide_welcome()
        model = None
        if not self._is_agent():
            try:
                model = self._model()
            except (ValueError, RuntimeError) as exc:
                self.view.note(str(exc) if typed else "Not asked: " + str(exc), error=True)
                return
        elif (
            self._cli is None
            and assistant_cli.find_cli(
                command := assistant_cli.AGENTS[self._agents[self.model_box.currentText()][0]][0]
            )
            is None
        ):
            self.view.note(f"'{command}' is not installed, or not on PATH.", error=True)
            return
        if not self._consent():
            return
        expanded = expand_kernel_slash_command(text) if typed else text
        if typed:
            self._remember_typed(text)
            self.composer.clear()
            self.view.you(text)
            self._talk = written_language(expanded) or self._talk
        else:
            self.view.note("The window asks: " + text)
            expanded = window_task_text(text, self._talk)
        told = "".join(n + "\n" for n in self.notes)
        self.notes.clear()
        parts = state_parts(self.win)
        state = state_brief(parts) if parts == self._state_parts else "; ".join(parts)
        self._state_parts = parts
        stamped = f"[Window now: {state}]\n{told}{expanded}"
        self.tools.stop.clear()
        self._model_next = None
        self.status.setText("Thinking…")
        if model is None:
            self._send_cli(stamped)
            return
        self.messages.append({"role": "user", "content": stamped})
        self._thread = cfg(
            _ChatThread(model, self.messages, self.tools),
            on={
                "event": self._on_event,
                "failed": lambda msg: self.view.note(msg, error=True),
                "finished": self._idle,
            },
        )
        self._thread.talk = self._talk
        self._working(True)
        self._thread.start()

    def _on_event(self, e: dict[str, Any]) -> None:
        kind = e["type"]
        if kind == "note":
            self.view.note(e["text"])
        elif kind == "usage":
            for k in ("input", "output"):
                self.usage[k] += int(e["usage"].get(k, 0) or 0)
        elif kind == "model":
            text, said = split_next(unstamp(e.get("text") or ""))
            if said:
                self._model_next = said
            self.view.reply(text)
            for c in e.get("calls") or []:
                self._on_tool_started(c["name"], c["arguments"])
        elif kind == "tool":
            self._on_tool_ended(e.get("name", ""), e["output"], e["error"])
        elif kind == "claim_audit":
            self.view.claim_audit(e) if hasattr(self.view, "claim_audit") else (
                self.view.note(str(e["summary"]), error=(e.get("status") == "warning"))
                if e.get("summary")
                else None
            )

    def _say_running(self, name: str) -> None:
        self._doing(
            f"{name} running in the window…"
            if name in ("train", "normalise", "decompose", "wait_for_run")
            else f"{name}…"
        )

    def _doing(self, what: str) -> None:
        self.status.setText(what)
        if self.busy():
            self.view.working.say(what)

    def _on_tool_started(self, name: str, arguments: dict[str, Any]) -> None:
        self._open_tools.append(self.view.tool(name, arguments))
        self._say_running(name)

    def _on_tool_ended(self, _name: str, output: str, error: bool) -> None:
        if self._open_tools:
            self.view.tool_done(self._open_tools.pop(0), output, error)
        self._doing("Thinking…")

    def _working(self, on: bool) -> None:
        self.view.working.say("Thinking…") if on else self.view.working.stop()
        self.send_btn.setEnabled(not on)
        self.stop_btn.setEnabled(on)

    def _idle(self) -> None:
        self._working(False)
        self._open_tools.clear()
        self._say_tokens()
        self._suggest(self._model_next or suggested_message(self.win, self.tools.called))
        self._model_next = None

    def _auto_chosen(self, on: bool) -> None:
        _settings().setValue(AUTO_KEY, bool(on))
        self.view.note(
            "Full automatic on: what the Assistant proposes is applied at once, and it works the analysis through."
            if on
            else "Full automatic off: proposals wait for Apply again."
        )

    def _auto_clicked(self, on: bool) -> None:
        if on and not self._pick_auto_folder("Full automatic: where should its results be saved?"):
            self.auto_btn.setChecked(False)

    def _pick_auto_folder(self, title: str = "Full automatic: save into folder") -> bool:
        if not (
            folder := Qw.QFileDialog.getExistingDirectory(self, title, _start_folder(self.win))
        ):
            return False
        _settings().setValue(SAVE_KEY, folder)
        self._say_auto_folder()
        return True

    def _say_auto_folder(self) -> None:
        where = (
            _folder_link(chosen)
            if (chosen := chosen_folder())
            else "beside the data (its folder's normet-auto/); an example's, and data in a folder that cannot be written, in "
            + _folder_link(_sh.documents_folder())
        )
        self.view.note(f"Full automatic saves into {where}.", rich=True)

    def save_items(self, items: list[str], auto: bool = False) -> str:
        card = self._acting
        folder = (
            auto_folder(getattr(self.win, "_data_path", None))
            if auto
            else Qw.QFileDialog.getExistingDirectory(
                self, "Save into folder", _start_folder(self.win)
            )
        )
        if not folder:
            self._reopen(card, "Save")
            return "Not saved"
        written, skipped = save_into(self.win, folder, items)
        self.last_saved = (folder, written, skipped)
        names = ", ".join(os.path.basename(p) for p in written)
        self.view.note(
            f"Saved into {_folder_link(folder)}: {html.escape(names or 'nothing')}"
            + (f" — not saved: {html.escape('; '.join(skipped))}" if skipped else ""),
            rich=True,
            error=not written,
        )
        if not auto:
            self.notes.append(
                f"[The analyst saved {len(written)} file(s) into {folder}: {names}"
                + (f"; not saved: {'; '.join(skipped)}" if skipped else "")
                + ".]"
            )
        return f"Saved {len(written)} file(s)" if written else "Nothing saved"

    def _about_auto(self) -> None:
        Qw.QMessageBox.information(
            self,
            "Full automatic",
            "With Auto on, the Assistant works without waiting for you:\n\n"
            "• the target and predictors it proposes are applied at once;\n"
            "• it goes through the analysis in the window's order -- the data, the set-up, training, normalisation, decomposition -- reading each result;\n"
            "• if it stops with steps left, it is told what is left and goes on (up to 8 times; it stops when two reminders in a row change nothing);\n"
            "• a failed or empty answer from the model is asked again, twice at most;\n"
            "• what it saves (propose_save) goes into the folder chosen as Auto is turned on (Save folder… in its menu changes it), else beside the data in normet-auto/.\n\n"
            "Stop ends it at any time. With an API model all of this applies; a command-line agent has the set-up applied at once and works the chain as its own loop allows.",
        )

    def stop(self) -> None:
        self.tools.stop.set()
        if self._cli is not None:
            self._cli.stop()

    def new_conversation(self) -> None:
        if self.busy():
            return
        self.messages.clear()
        self.notes.clear()
        self.pending_resample = []
        self.tools.called.clear()
        self.tools._readings.clear()
        self.usage = {"input": 0, "output": 0}
        self._model_next = self._state_parts = self._talk = self._typed_at = self._welcome = None
        self._typed_draft = ""
        self._close_cli()
        self.view.clear()
        self._show_welcome()
        self.status.setText("")
        self._suggest("")

    def _send_cli(self, text: str) -> None:
        if self._cli is None:
            if self._server is None:
                self._server = ToolServer(
                    self.tools.all_tools,
                    instructions=system_prompt(),
                    on_call=lambda n, a: self._tool_started.emit(n, a),
                    on_result=lambda n, t, err: self._tool_ended.emit(n, t, err),
                )
            agent, model = self._agents[self.model_box.currentText()]
            effort = self.effort_box.currentText() if self.effort_box.count() else ""
            if (cli := assistant_cli.make_chat(agent, model, effort, self._server)) is None:
                self.view.note(
                    f"'{assistant_cli.AGENTS[agent][0]}' is not installed, or not on PATH.",
                    error=True,
                )
                return
            relay = _QtCliRelay(self)
            cli.text.connect(relay.text.emit)
            cli.step.connect(relay.step.emit)
            cli.turn_done.connect(relay.turn_done.emit)
            cli.failed.connect(relay.failed.emit)
            cli.ended.connect(relay.ended.emit)
            cfg(
                relay,
                on={
                    "text": self._cli_text_in,
                    "step": self._cli_step,
                    "turn_done": self._cli_turn,
                    "failed": lambda msg: self.view.note(msg, error=True),
                    "ended": self._cli_ended,
                },
            )
            self._cli_relay = relay
            self._cli = cli
            self._retried = False
        self._working(True)
        try:
            self._cli.send(text, system_prompt())
        except (OSError, RuntimeError) as exc:
            self.view.note(str(exc), error=True)
            self._idle()

    def _cli_step(self, name: str) -> None:
        self.view.note(f"the agent's own step: {name}")
        self._doing(f"agent: {name}…")

    def _cli_turn(self, usage: dict) -> None:
        for k in ("input", "output"):
            self.usage[k] += int(usage.get(k, 0) or 0)
        self._doing("Thinking…")

    def _cli_text_in(self, t: str) -> None:
        if not self.view.writing:
            self._cli_text = ""
        self._cli_text += t
        self.view.reply_live(without_next(unstamp(self._cli_text)))
        self.view.working.stop()

    def _cli_ended(self) -> None:
        if (
            (cli := self._cli) is not None
            and cli.interrupted
            and not self._retried
            and not self.tools.stop.is_set()
        ):
            self._retried = True
            self.view.note("The agent's stream was interrupted: asking it to continue.")
            cli.send(assistant_cli.STREAM_INTERRUPTED, system_prompt())
            return
        self._retried = False
        text, said = split_next(unstamp(self._cli_text))
        if said:
            self._model_next = said
            self.view.reply_live(text)
        self._cli_text = ""
        self._idle()

    def _close_cli(self) -> None:
        if self._cli is not None:
            self._cli.close()
            self._cli = None
        if (relay := getattr(self, "_cli_relay", None)) is not None:
            relay.deleteLater()
            self._cli_relay = None

    def shutdown(self) -> None:
        self.stop()
        self._close_cli()
        if self._server is not None:
            self._server.close()
            self._server = None
        if self._thread is not None:
            self._thread.wait(2000)
