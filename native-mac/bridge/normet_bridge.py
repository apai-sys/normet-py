#!/usr/bin/env python3
"""Line-oriented JSON-RPC bridge between the native macOS app and normet's engine.

The app launches this script once and keeps it running:

    request   {"id": 7, "method": "series", "params": {...}}
    response  {"id": 7, "ok": true, "result": {...}}
              {"id": 7, "ok": false, "error": "..."}

One request and one response per line. stdout is the protocol's alone: the bridge
takes a private duplicate of it (`_own_stdout`) and points the process's real
stdout at stderr, so anything a library or a child prints cannot corrupt the
stream.

No science lives here. A fit is a `normet` CLI subprocess in its own folder --
the same command the command line runs, so its argv is its record and it can be
reproduced without the app. The bridge only starts, polls and cancels those
processes and hands the app numbers to draw: a result file's columns, and the
engine's readings of it.

Methods
-------
``ping``      version, python, repository root.
``examples``  the bundled tables the app can load without a file.
``materialise`` an example written as a CSV the CLI reads, so a job can use it.
``trend``     a trend of one result column (the engine's TrendResult).
``polar``     a table binned by wind direction and speed (the polar plot's numbers).
``network``   a pooled table through the multisite world model (regional/local split).
``inversion`` a multi-receptor inversion folder, as the engine's own reading.
``fetch_meteo`` Open-Meteo meteorology for named sites, written as a CSV.
``ask``       one assistant turn over the engine's tools (needs NORMET_LLM).
``load``      a table (path or example), summarised: rows, span, each numeric
              column's role/missing/range, and a preview.
``start``     queue a `normet <command> ...` job; returns its id at once.
``job``       a job's state, elapsed time, files and the tail of its log.
``jobs``      the jobs, newest first.
``cancel``    stop a job.
``series``    a result CSV as arrays, downsampled to a drawing budget.
``readings``  the engine's own reading of a result file (as text).
``methods``   the Methods paragraph, from what a session ran.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from typing import Any

_LOCK = threading.Lock()
_PROTOCOL: Any = None
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: Points a chart is given. More than this and a 900-pixel canvas draws the same
#: pixel many times; the reduction keeps each bucket's extremes, so a spike is
#: never the point that was dropped.
PLOT_BUDGET = 1500

_TIME_HINTS = ("date", "time", "datetime", "timestamp")
# `train_flaml`'s own search; it is local to that function, and a test pins it.
_FLAML_SEARCH: dict[str, Any] = {"max_iter": 30, "estimator_list": ["lgbm"]}


# --------------------------------------------------------------------------- io


def _own_stdout() -> None:
    """Give the protocol a private pipe and leave the process's stdout on stderr."""
    global _PROTOCOL
    if _PROTOCOL is not None:
        return
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    _PROTOCOL = protocol


def _finite(value: Any) -> Any:
    """*value* with every non-finite number replaced by None."""
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _encode(payload: dict[str, Any]) -> str:
    """One reply line as strict JSON.

    ``json.dumps`` writes a missing statistic as ``NaN``, which the app's decoder
    rejects, so the whole reply was lost to one undefined number.
    """
    try:
        return json.dumps(payload, default=str, allow_nan=False)
    except ValueError:
        return json.dumps(_finite(payload), default=str, allow_nan=False)


def _send(payload: dict[str, Any]) -> None:
    global _PROTOCOL
    if _PROTOCOL is None:
        sys.stdout.write(_encode(payload) + "\n")
        sys.stdout.flush()
        return
    with _LOCK:
        _PROTOCOL.write(_encode(payload) + "\n")
        _PROTOCOL.flush()


def _python() -> str:
    return os.environ.get("NORMET_PYTHON") or sys.executable


def _normet_argv(args: list[str]) -> list[str]:
    """`normet <args>` as a command, without needing the console script on PATH."""
    return [_python(), "-m", "normet.cli", *[str(a) for a in args]]


def _env() -> dict[str, str]:
    env = dict(os.environ)
    src = os.path.join(_REPO, "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("OMP_NUM_THREADS", "1")
    return env


# ------------------------------------------------------------------------ jobs


def _read_object(path: str) -> dict[str, Any]:
    """A JSON object from a file, or nothing if it is absent or not one."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


class Jobs:
    """`normet` processes in folders of their own, one at a time."""

    def __init__(self, home: str) -> None:
        self.home = home
        os.makedirs(home, exist_ok=True)
        self._procs: dict[str, subprocess.Popen[bytes]] = {}
        self._lock = threading.Lock()

    def submit(self, command: list[str], label: str = "") -> dict[str, Any]:
        now = time.time()
        job_id = f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(now))}-{uuid.uuid4().hex[:4]}"
        folder = os.path.join(self.home, job_id)
        os.makedirs(folder, exist_ok=True)
        argv = _normet_argv(command)
        with open(os.path.join(folder, "job.json"), "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "id": job_id,
                    "label": label,
                    "argv": command,
                    "command": "normet " + " ".join(str(a) for a in command),
                    "submitted": now,
                },
                fh,
            )
        # The child owns these descriptors; the parent closes its own copies at once.
        with (
            open(os.path.join(folder, "stdout.txt"), "wb") as out,
            open(os.path.join(folder, "stderr.txt"), "wb") as err,
        ):
            proc = subprocess.Popen(  # noqa: S603 - the engine's own CLI, built here
                argv,
                cwd=folder,
                env=_env(),
                stdout=out,
                stderr=err,
                stdin=subprocess.DEVNULL,
            )
        with self._lock:
            self._procs[job_id] = proc
        # Time the end as it happens, whether or not anyone is asking then.
        threading.Thread(target=lambda: self._record(job_id, proc.wait()), daemon=True).start()
        return self.status(job_id)

    def _record(self, job_id: str, code: int) -> dict[str, Any]:
        """A finished job's exit code and end time, written the first time it is seen.

        The marker stops the job's clock, and is all a restarted app has to go on.
        """
        path = os.path.join(self.home, job_id, "exit.json")
        with self._lock:
            marker = _read_object(path)
            if not marker:
                marker = {"code": code, "finished": time.time()}
                # A job folder deleted under us still has a state to report.
                with contextlib.suppress(OSError), open(path, "w", encoding="utf-8") as fh:
                    json.dump(marker, fh)
        return marker

    def _state(self, job_id: str) -> tuple[str, float | None]:
        """The job's state and the seconds it ran, ``None`` where that is not known."""
        submitted = float(self._meta(job_id).get("submitted", 0.0))
        with self._lock:
            proc = self._procs.get(job_id)
        if proc is not None:
            code = proc.poll()
            if code is None:
                return "running", time.time() - submitted
            marker = self._record(job_id, code)
        else:
            # A job this process did not start (the app was restarted): read its marker.
            marker = _read_object(os.path.join(self.home, job_id, "exit.json"))
        if "code" not in marker:
            return "unknown", None
        state = "done" if int(marker["code"]) == 0 else "failed"
        finished = marker.get("finished")
        return state, None if finished is None else float(finished) - submitted

    def _meta(self, job_id: str) -> dict[str, Any]:
        return _read_object(os.path.join(self.home, job_id, "job.json"))

    def status(self, job_id: str) -> dict[str, Any]:
        folder = os.path.join(self.home, job_id)
        meta = self._meta(job_id)
        state, elapsed = self._state(job_id)
        files = (
            sorted(
                os.path.join(folder, name)
                for name in os.listdir(folder)
                if name not in ("job.json", "exit.json", "stdout.txt", "stderr.txt")
            )
            if os.path.isdir(folder)
            else []
        )
        tail = ""
        for name in ("stderr.txt", "stdout.txt"):
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                try:
                    with open(path, "rb") as fh:
                        fh.seek(0, 2)
                        size = fh.tell()
                        fh.seek(max(0, size - 1200))
                        tail = fh.read().decode("utf-8", "replace").strip()
                except OSError:
                    pass
                if tail:
                    break
        return {
            "id": job_id,
            "state": state,
            "label": meta.get("label", ""),
            "command": meta.get("command", ""),
            "elapsed": None if elapsed is None else round(elapsed, 1),
            "folder": folder,
            "files": files,
            "tail": tail,
        }

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            proc = self._procs.get(job_id)
        if proc is not None and proc.poll() is None:
            proc.terminate()
        return self.status(job_id)

    def ids(self) -> list[str]:
        """The submitted jobs, newest first.

        Only a folder holding ``job.json`` is a job: the same home also keeps the
        exported example tables, which would otherwise be listed as a job in an
        unknown state, timed from 1970.
        """
        if not os.path.isdir(self.home):
            return []
        return sorted(
            (
                name
                for name in os.listdir(self.home)
                if os.path.isfile(os.path.join(self.home, name, "job.json"))
            ),
            reverse=True,
        )


_JOBS: Jobs | None = None


def jobs() -> Jobs:
    global _JOBS
    if _JOBS is None:
        home = os.environ.get("NORMET_JOBS") or os.path.join(
            os.path.expanduser("~"), ".normet", "native-jobs"
        )
        _JOBS = Jobs(home)
    return _JOBS


# ---------------------------------------------------------------------- tables


def _read_table(path: str) -> Any:
    from normet.io.tables import read_table

    return read_table(path)


_CADENCES = {
    1800: ("half-hourly", "半小时"),
    3600: ("hourly", "逐时"),
    10800: ("3-hourly", "每 3 小时"),
    21600: ("6-hourly", "每 6 小时"),
    43200: ("12-hourly", "每 12 小时"),
    86400: ("daily", "逐日"),
    604800: ("weekly", "逐周"),
}


def _cadence(seconds: float) -> tuple[str, str]:
    """A record's time step in words, English and Chinese, as the Qt window puts it.

    Repeated here because the window's own helper sits in a module that imports Qt.
    """
    exact = _CADENCES.get(round(seconds))
    if exact is not None:
        return exact
    if 28 * 86400 <= seconds <= 31 * 86400:
        return ("monthly", "逐月")
    if 365 * 86400 <= seconds <= 366 * 86400:
        return ("annual", "逐年")
    if seconds < 3600:
        minutes = round(seconds / 60)
        if minutes >= 1 and abs(seconds - minutes * 60) < 1:
            return (f"{minutes}-minute", f"每 {minutes} 分钟")
        return (f"{seconds:g}-second", f"每 {seconds:g} 秒")
    if seconds < 86400:
        return (f"{seconds / 3600:g}-hourly", f"每 {seconds / 3600:g} 小时")
    return (f"{seconds / 86400:g}-day", f"每 {seconds / 86400:g} 天")


def _load(params: dict[str, Any]) -> dict[str, Any]:
    example = params.get("example")
    if example:
        from normet.gui._examples import EXAMPLES

        spec = EXAMPLES.get(str(example))
        if spec is None:
            raise ValueError(f"no example {example!r}")
        df = spec.load()
        source = f"example:{example}"
    else:
        path = params.get("path")
        if not path:
            raise ValueError("give a path or an example")
        df = _read_table(str(path))
        source = str(path)

    import pandas as pd

    from normet.utils.columns import is_met, is_pollutant

    if "date" in df.columns:
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    numeric = []
    for column in df.columns:
        series = df[column]
        is_num = pd.api.types.is_numeric_dtype(series)
        role = "time" if str(column).lower() in _TIME_HINTS else "other"
        if is_num:
            name = str(column)
            # "value" is what normet itself calls a prepared target.
            if is_pollutant(name) or name.lower() == "value":
                role = "target"
            elif is_met(name):
                role = "met"
            else:
                role = "other"
        finite = pd.to_numeric(series, errors="coerce").dropna() if is_num else series.dropna()
        numeric.append(
            {
                "name": str(column),
                "numeric": bool(is_num),
                "role": role,
                "missing": int(series.isna().sum()),
                "min": float(finite.min()) if is_num and len(finite) else None,
                "max": float(finite.max()) if is_num and len(finite) else None,
            }
        )
    span = step = None
    if "date" in df.columns:
        dates = pd.to_datetime(df["date"], errors="coerce").dropna()
        if len(dates):
            span = [str(dates.min()), str(dates.max())]
        # The median gap between distinct stamps, so a pooled table (several rows
        # a timestamp) still reads as hourly or daily.
        gaps = pd.Series(dates.sort_values().unique()).diff().dropna()
        if len(gaps):
            step = list(_cadence(gaps.median().total_seconds()))
    preview = json.loads(df.head(12).to_json(orient="records", date_format="iso"))
    return {
        "source": source,
        "rows": int(len(df)),
        "columns": [str(c) for c in df.columns],
        "span": span,
        "step": step,
        "fields": numeric,
        "preview": preview,
    }


def _inspect(params: dict[str, Any]) -> dict[str, Any]:
    from normet.agent import readings

    df = _read_table(str(params["path"]))
    return {"text": readings.data_reading(df, target=params.get("target"))}


# -------------------------------------------------------------------- results


def _series(params: dict[str, Any]) -> dict[str, Any]:
    """A result CSV as arrays a chart draws, reduced to a drawing budget."""
    import numpy as np
    import pandas as pd

    path = str(params["path"])
    df = pd.read_csv(path)
    date_column = next((c for c in df.columns if str(c).lower() in _TIME_HINTS), None)
    x: list[str] = []
    if date_column is not None:
        stamps = pd.to_datetime(df[date_column], errors="coerce")
        x = [("" if pd.isna(value) else value.isoformat()) for value in stamps]
    columns = [c for c in df.columns if c != date_column]
    total = len(df)
    if total > PLOT_BUDGET:
        # Bucket edges by index, keeping each bucket's first and last row: a spike
        # inside a bucket survives as the bucket's extreme, and the line keeps its
        # shape at the resolution a 900-pixel canvas can show.
        edges = np.linspace(0, total, PLOT_BUDGET + 1).astype(int)
        keep: list[int] = []
        for start, stop in zip(edges[:-1], edges[1:], strict=False):
            if stop <= start:
                continue
            keep.append(start)
            keep.append(stop - 1)
        keep = sorted(set(keep))
        df = df.iloc[keep].reset_index(drop=True)
        if x:
            x = [x[i] for i in keep]
    arrays: dict[str, list[float | None]] = {}
    for column in columns:
        values = pd.to_numeric(df[column], errors="coerce")
        arrays[str(column)] = [None if pd.isna(v) else float(v) for v in values]
    return {
        "path": path,
        "rows": int(total),
        "shown": int(len(df)),
        "x": x,
        "columns": arrays,
    }


def _network(params: dict[str, Any]) -> dict[str, Any]:
    """A pooled table through the multisite world model: the regional/local split.

    One separable model per site, then the de-weathered panel split into a
    rank-k shared plume and station-local residuals. The shares are by variance
    (the variation a trend reads), and are computed here only because the
    decomposition returns frames rather than a summary.
    """
    import numpy as np

    from normet.world_model import MultisiteWorldModel, WorldModelConfig

    df = _read_table(str(params["path"]))
    met = [str(c) for c in (params.get("met_cols") or [])]
    if not met:
        raise ValueError("give the meteorological columns the per-site models fit on")
    model = MultisiteWorldModel(
        n_regional_factors=int(params.get("factors", 1)),
        config=WorldModelConfig(seed=int(params.get("seed", 7_654_321))),
    )
    model.fit(
        df,
        date_col=str(params.get("date_col", "date")),
        unit_col=str(params.get("unit_col", "ID")),
        outcome_col=str(params.get("value_col", "value")),
        met_cols=met,
        n_samples=int(params.get("samples", 60)),
    )
    dec = model.decompose()
    regional, local = dec.regional_component, dec.local_component
    sites = []
    for site in regional.columns:
        r = np.asarray(regional[site], dtype=float)
        own = np.asarray(local[site], dtype=float) if site in local.columns else r * 0.0
        ok = np.isfinite(r) & np.isfinite(own)
        if not bool(ok.any()):
            continue
        vr, vl = float(np.var(r[ok])), float(np.var(own[ok]))
        total = vr + vl
        sites.append(
            {
                "site": str(site),
                "regional_share": vr / total if total > 0 else None,
                "regional_var": vr,
                "local_var": vl,
            }
        )
    variance = dec.variance_explained
    return {
        "sites": sites,
        "regional_factors": int(variance.shape[0]),
        "variance_ratio": float(variance["variance_ratio"].iloc[0]) if len(variance) else None,
        "rows": int(len(df)),
    }


def _local_models(base: str, timeout: float = 1.5) -> list[str]:
    """What a local server serves, from its OpenAI-compatible /v1/models.

    Only for a server on this machine: a remote provider's catalogue would need its
    key, and answering with an empty list is honest while a wrong one is not.
    """
    import urllib.request

    address = base.rstrip("/")
    if not address.endswith("/v1"):
        address += "/v1"
    try:
        with urllib.request.urlopen(address + "/models", timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return []
    data = payload.get("data") if isinstance(payload, dict) else None
    return [str(entry["id"]) for entry in data or [] if isinstance(entry, dict) and "id" in entry]


#: The API models the Qt window offers (`normet.gui.assistant.API_MODELS`). Read
#: from there when PySide6 is installed; the pair is pinned by a test so the two
#: cannot drift.
_FALLBACK_API_MODELS = (
    "anthropic:claude-sonnet-5-5",
    "anthropic:claude-opus-5-5",
    "anthropic:claude-haiku-5-5",
    "deepseek:deepseek-chat",
)


def _api_models() -> tuple[str, ...]:
    try:
        from normet.gui.assistant import API_MODELS
    except Exception:  # noqa: BLE001 - PySide6 may not be installed
        return _FALLBACK_API_MODELS
    return tuple(API_MODELS)


def _efforts(provider: str, model: str) -> list[str]:
    from normet.agent import llm

    try:
        return list(llm.reasoning_efforts(provider, model))
    except Exception:  # noqa: BLE001 - an unknown provider takes none
        return []


def _cli_agents() -> list[dict[str, Any]]:
    """The command-line agents the Qt window offers, with their models and efforts."""
    try:
        from normet.gui import assistant_cli
    except Exception:  # noqa: BLE001
        return []
    out: list[dict[str, Any]] = []
    for agent, (binary, label) in assistant_cli.AGENTS.items():
        models = []
        for name in assistant_cli.models(agent):
            models.append(
                {
                    "name": f"cli:{agent}:{name}",
                    "label": name,
                    "efforts": list(assistant_cli.efforts(agent, name)),
                }
            )
        out.append(
            {
                "id": agent,
                "label": label,
                "binary": binary,
                "installed": bool(assistant_cli.find_cli(binary)),
                "models": models,
            }
        )
    return out


def _assistant_providers(_params: dict[str, Any]) -> dict[str, Any]:
    """Every agent the assistant can be pointed at, with its models and efforts.

    The list is the engine's own: the providers ``normet.agent.llm`` ships, the
    servers an analyst named, the models hpc-agent forwards now, and the models
    the Qt window offers for each API provider -- so the app and the window name
    the same ones. Each model carries the reasoning efforts it accepts, which is
    what the header offers beside it.
    """
    from normet.agent import llm

    clusters = set(llm.hpc_clusters())
    forwards = llm.hpc_forwards()
    by_cluster: dict[str, list[dict[str, Any]]] = {}
    for entry in forwards:
        by_cluster.setdefault(entry["cluster"], []).append(
            {
                "model": entry["model"],
                "full_name": f"{entry['cluster']}:{entry['model']}",
                "port": entry["local"],
                "alive": bool(llm._listening(entry["local"])),
            }
        )
    api_by_provider: dict[str, list[str]] = {}
    for full in _api_models():
        provider, _, model = full.partition(":")
        api_by_provider.setdefault(provider, []).append(model)

    providers: list[dict[str, Any]] = []
    for name in llm.known_providers():
        spec = llm.provider_spec(name)
        if spec is None:
            continue
        _, base, key_env = spec
        is_cluster = name in clusters
        models: list[dict[str, Any]] = []
        for model in api_by_provider.get(name, []):
            models.append(
                {"name": f"{name}:{model}", "label": model, "efforts": _efforts(name, model)}
            )
        for forward in by_cluster.get(name, []):
            models.append(
                {
                    "name": forward["full_name"],
                    "label": forward["model"],
                    "efforts": _efforts(name, forward["model"]),
                }
            )
        if not models and not is_cluster and "127.0.0.1" in base or "localhost" in base:
            for model in _local_models(base):
                models.append(
                    {"name": f"{name}:{model}", "label": model, "efforts": _efforts(name, model)}
                )
        providers.append(
            {
                "id": name,
                "label": name.replace("_", " ").title(),
                "kind": "hpc"
                if is_cluster
                else ("local" if ("localhost" in base or "127.0.0.1" in base) else "api"),
                "address": base,
                "key_env": key_env,
                "key_set": bool(key_env and (os.environ.get(key_env) or llm._zshrc_key(key_env))),
                "models": models,
                "forwards": by_cluster.get(name, []),
            }
        )
    return {
        "providers": providers,
        "agents": _cli_agents(),
        "selected": os.environ.get("NORMET_LLM", ""),
    }


def _assistant_tools(params: dict[str, Any]) -> tuple[list[Any], str]:
    """The tools one answer may call, and what the model is told about them.

    The window gives its assistant the table and the results it has loaded; the app
    passes the same two paths here, so `inspect_data` (whose `data` would
    otherwise have to be guessed) is bound to the loaded table and the model is
    told which files its answers are about.
    """
    from normet.agent import llm
    from normet.agent.tools import Tools

    data_path = str(params.get("data_path") or "")
    results_path = str(params.get("results_path") or "")
    roots = [os.path.expanduser("~")]
    for path in (data_path, results_path):
        if path:
            folder = os.path.dirname(os.path.abspath(path))
            if folder not in roots:
                roots.append(folder)
    tools = Tools(roots=roots)

    def inspect_data(data: str | None = None, target: str | None = None) -> str:
        """A table before anything is fitted: its size and span, the time step and
        gaps, and each numeric column's role, missing values and range."""
        return tools.inspect_data(data or data_path or None, target=target)

    specs: list[Any] = [llm.as_tool(inspect_data)]
    for method in ("list_examples", "read_result", "trend", "jobs"):
        fn = getattr(tools, method, None)
        if callable(fn):
            specs.append(llm.as_tool(fn))
    note = ""
    if data_path:
        note += f"The table loaded in the app is {data_path} (inspect_data uses it by default). "
    if results_path:
        note += f"The run whose results are open is {results_path}. "
    return specs, note


def _turn_text(turn: Any) -> str:
    """What the model last said, from the turn's events.

    `llm.Turn` carries the events, the usage and why it stopped -- not the answer:
    the answer is the text of its last `model` event. Reading an attribute the
    engine does not have raised AttributeError in the middle of a conversation.
    """
    for event in reversed(getattr(turn, "events", None) or []):
        if isinstance(event, dict) and event.get("type") == "model":
            return str(event.get("text") or "")
    return ""


# Set by `ask_stop`, read by a running `ask_stream`: one answer at a time, as the
# assistant asks one question at a time.
_STOP = threading.Event()


def _emit(event: dict[str, Any], stream: Any) -> None:
    """A line the client reads while its request is still running."""
    _send({"event": event, "stream": stream})


def _assistant_stop(_params: dict[str, Any]) -> dict[str, Any]:
    """Ask the running answer to stop after the turn it is in."""
    _STOP.set()
    return {"stopped": True}


def _model_from(params: dict[str, Any], name: str) -> Any:
    """The engine's model, with what the header was given beside its name: its key,
    the address of a server the library does not ship, and the effort to ask for."""
    from normet.agent import llm

    kwargs: dict[str, Any] = {}
    key = str(params.get("key") or "").strip()
    if key:
        kwargs["api_key"] = key
    base = str(params.get("base_url") or "").strip()
    if base:
        kwargs["base_url"] = base
    effort = str(params.get("effort") or "").strip()
    if effort and effort != "auto":
        kwargs["effort"] = effort
    return llm.Model(name, **kwargs)


def _cli_agents_models() -> dict[str, str]:
    """The model names each CLI agent offers, by agent: what `cli:agent:model` names."""
    try:
        from normet.gui import assistant_cli
    except Exception:  # noqa: BLE001
        return {}
    out: dict[str, str] = {}
    for agent in assistant_cli.AGENTS:
        for name in assistant_cli.models(agent):
            out[f"cli:{agent}:{name}"] = agent
    return out


def _cli_answer(model: str, question: str, effort: str, stream: Any) -> dict[str, Any]:
    """One question answered by a command-line agent signed in to the analyst's plan.

    The agent brings its own loop and tools; the window's tools are not attached
    here, so the answer is the agent's own reading of the question.
    """
    import subprocess

    from normet.gui import assistant_cli

    agent, _, name = model[len("cli:") :].partition(":")
    if agent not in assistant_cli.AGENTS:
        raise ValueError(f"unknown command-line agent {agent!r}")
    command, label = assistant_cli.AGENTS[agent]
    binary = assistant_cli.find_cli(command)
    if not binary:
        raise RuntimeError(f"{label} is not installed ({command} not on PATH)")
    _emit(
        {"type": "tool", "name": label, "arguments": {"model": name}, "output": "", "error": ""},
        stream,
    )
    if agent == "claude-code":
        argv = [binary, "-p", question, "--model", name]
        if effort and effort != "auto":
            argv += ["--effort", effort]
    elif agent == "codex":
        argv = [binary, "exec", question]
    elif agent == "agy":
        argv = [binary, "-p", question, "--model", name]
    else:
        argv = [binary, "-p", question]
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        raise RuntimeError(f"{label} failed: {tail[-1] if tail else proc.returncode}")
    text = (proc.stdout or "").strip()
    _emit({"type": "model", "text": text, "calls": []}, stream)
    return {"text": text, "events": 2, "stopped": False}


def _assistant_stream(params: dict[str, Any]) -> dict[str, Any]:
    """One assistant turn, reporting what it does as it does it.

    The reply carries the final text; before it, each model turn and each tool call
    is written as an event on the same connection, so the column can show the
    answer arriving and the tools behind it. `ask_stop` sets the flag this call
    passes to the engine, which stops between turns.
    """
    from normet.agent import llm

    name = str(params.get("model") or os.environ.get("NORMET_LLM", "")).strip()
    stream = params.get("stream")
    if not name:
        return {
            "text": "",
            "note": "No model configured: set NORMET_LLM=provider:model "
            "(and the provider's key) and try again.",
        }
    question = str(params.get("question", "")).strip()
    if not question:
        raise ValueError("ask a question")
    if name.startswith("cli:"):
        if name not in _cli_agents_models():
            raise ValueError(f"{name} is not a model of a command-line agent")
        return _cli_answer(name, question, str(params.get("effort") or ""), stream)
    _STOP.clear()
    specs, note = _assistant_tools(params)
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]

    def on_event(event: dict[str, Any]) -> None:
        _emit(event, stream)

    turn = llm.converse(
        _model_from(params, name),
        specs,
        "You are normet's assistant. Answer from the tools' results; quote their numbers. "
        "Call a tool when the question needs one. " + note,
        messages,
        max_turns=int(params.get("max_turns", 6)),
        on_event=on_event,
        stop=_STOP,
    )
    return {
        "text": _turn_text(turn),
        "events": len(turn.events),
        "stopped": bool(getattr(turn, "stopped", "") == "turns" or _STOP.is_set()),
    }


def _assistant_models(params: dict[str, Any]) -> dict[str, Any]:
    """What one agent serves now, as the header's model list.

    A cluster: the models hpc-agent forwards (`alive` says whether the tunnel still
    answers). A local server: its own `/v1/models`. An API provider: the models the
    Qt window offers for it -- the same list, so the two name the same ones. A
    command-line agent: the models the window offers it with.
    """
    from normet.agent import llm

    provider = str(params.get("provider") or "")
    if not provider:
        raise ValueError("give a provider")
    base = str(params.get("base_url") or "")
    models: list[dict[str, Any]] = []
    error = ""

    if provider.startswith("cli:"):
        agent = provider[4:]
        try:
            from normet.gui import assistant_cli
        except Exception as exc:  # noqa: BLE001
            return {"provider": provider, "ok": False, "error": str(exc), "models": []}
        if params.get("refresh"):
            # A command-line agent's own list changes with the analyst's plan (agy
            # ships a model without a release of this package): read it again.
            assistant_cli.forget_model_cache()
        for name in assistant_cli.models(agent):
            models.append(
                {
                    "name": f"cli:{agent}:{name}",
                    "label": name,
                    "efforts": list(assistant_cli.efforts(agent, name)),
                    "alive": True,
                }
            )
        return {"provider": provider, "ok": True, "error": "", "models": models}

    if provider in llm.hpc_clusters():
        for entry in llm.hpc_forwards():
            if entry["cluster"] != provider:
                continue
            models.append(
                {
                    "name": f"{provider}:{entry['model']}",
                    "label": entry["model"],
                    "efforts": _efforts(provider, entry["model"]),
                    "alive": bool(llm._listening(entry["local"])),
                }
            )
        if not models:
            error = (
                f"hpc-agent forwards no model from {provider}: start one "
                f"(hpc-agent --cluster {provider} start), then read again"
            )
        return {"provider": provider, "ok": bool(models), "error": error, "models": models}

    spec = llm.provider_spec(provider)
    if spec is None:
        return {
            "provider": provider,
            "ok": False,
            "error": f"unknown provider {provider!r}",
            "models": [],
        }
    fmt, address, _ = spec
    local = "localhost" in (base or address) or "127.0.0.1" in (base or address)
    if local:
        found = _local_models(base or address)
        for model in found:
            models.append(
                {
                    "name": f"{provider}:{model}",
                    "label": model,
                    "efforts": _efforts(provider, model),
                    "alive": True,
                }
            )
        if not models:
            error = (
                "the server answers nothing at that address: check that it is running "
                "and that the address is its OpenAI-compatible /v1 endpoint"
            )
        return {"provider": provider, "ok": bool(models), "error": error, "models": models}

    for model in _api_models():
        owner, _, name = model.partition(":")
        if owner != provider:
            continue
        models.append(
            {"name": model, "label": name, "efforts": _efforts(provider, name), "alive": True}
        )
    if not models:
        error = f"the window offers no model for {provider}: name one yourself"
    return {"provider": provider, "ok": bool(models), "error": error, "models": models}


def _assistant_info(_params: dict[str, Any]) -> dict[str, Any]:
    """What the assistant will answer with: the model the environment names."""
    name = str(os.environ.get("NORMET_LLM", "")).strip()
    provider = name.partition(":")[0] if name else ""
    return {"model": name, "provider": provider, "configured": bool(name)}


def _assistant_reply(params: dict[str, Any]) -> dict[str, Any]:
    """One assistant turn, over the engine's own tools.

    The model is ``NORMET_LLM`` ("provider:model") -- the same spelling the agent
    plugin and the window use; its key comes from the provider's environment
    variable or ``~/.zshrc``. Without it the reply says so instead of failing,
    because an unconfigured assistant is a normal state, not an error.
    """
    from normet.agent import llm

    name = str(params.get("model") or os.environ.get("NORMET_LLM", "")).strip()
    if not name:
        return {
            "text": "",
            "note": "No model configured: set NORMET_LLM=provider:model "
            "(and the provider's key) and try again.",
        }
    question = str(params.get("question", "")).strip()
    if not question:
        raise ValueError("ask a question")
    specs, note = _assistant_tools(params)
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    turn = llm.converse(
        llm.Model(name),
        specs,
        "You are normet's assistant. Answer from the tools' results; quote their numbers. "
        "Call a tool when the question needs one. " + note,
        messages,
        max_turns=int(params.get("max_turns", 6)),
    )
    return {"text": _turn_text(turn), "events": len(turn.events)}


def _fetch_meteo(params: dict[str, Any]) -> dict[str, Any]:
    """Open-Meteo meteorology for named sites, written as a CSV the app can open.

    The adapter is normet's (no API key); the bridge only turns the site list
    into the mapping it wants and writes the result beside the jobs.
    """
    from normet.io.openmeteo import fetch_openmeteo_timeseries

    sites = params.get("sites") or []
    mapping: dict[str, tuple[float, float]] = {}
    for item in sites:
        name = str(item.get("site", "")).strip()
        if not name:
            continue
        mapping[name] = (float(item["lat"]), float(item["lon"]))
    if not mapping:
        raise ValueError("give at least one site as {site, lat, lon}")
    frame = fetch_openmeteo_timeseries(
        sites=mapping,
        date_from=str(params["date_from"]),
        date_to=str(params["date_to"]),
        variables=list(params.get("variables") or []) or None,
    )
    folder = os.path.join(jobs().home, "meteo")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "openmeteo.csv")
    frame.to_csv(path, index=False)
    return {"path": path, "rows": int(len(frame))}


def _inversion(params: dict[str, Any]) -> dict[str, Any]:
    """A multi-receptor inversion folder read as the engine's own summary."""
    import pandas as pd

    from normet.agent import readings

    folder = os.path.dirname(os.path.abspath(str(params["path"])))
    summary_path = os.path.join(folder, "summary.json")
    if not os.path.isfile(summary_path):
        raise FileNotFoundError(f"no summary.json beside {params['path']}")
    with open(summary_path, encoding="utf-8") as fh:
        summary = json.load(fh)
    if not isinstance(summary, dict):
        raise ValueError("summary.json does not hold an object")
    site_metrics = None
    metrics_path = os.path.join(folder, "site_metrics.csv")
    if os.path.isfile(metrics_path):
        site_metrics = pd.read_csv(metrics_path)
    regions = None
    regions_path = os.path.join(folder, "regions.csv")
    if os.path.isfile(regions_path):
        regions = pd.read_csv(regions_path)
    return {"text": readings.inversion_reading(summary, site_metrics=site_metrics, regions=regions)}


def _polar(params: dict[str, Any]) -> dict[str, Any]:
    """A table binned by wind direction and speed: the window's polar plot, as numbers.

    Presentation, not science: the engine's values are averaged into sectors and
    speed bands so the app can draw the same picture the Qt polar window draws.
    """
    import numpy as np
    import pandas as pd

    df = _read_table(str(params["path"]))
    value_col = str(params.get("value_col", "value"))
    wd_col = str(params.get("wd_col", "wd"))
    ws_col = str(params.get("ws_col", "ws"))
    for column in (value_col, wd_col, ws_col):
        if column not in df.columns:
            raise KeyError(f"no column {column!r} in {params['path']}")
    sectors = max(4, int(params.get("sectors", 16)))
    bins = max(2, int(params.get("speed_bins", 6)))
    wd = pd.to_numeric(df[wd_col], errors="coerce").to_numpy(dtype=float) % 360.0
    ws = pd.to_numeric(df[ws_col], errors="coerce").to_numpy(dtype=float)
    values = pd.to_numeric(df[value_col], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(wd) & np.isfinite(ws) & np.isfinite(values)
    if not ok.any():
        return {"cells": [], "sectors": sectors, "speed_bins": bins}
    wd, ws, values = wd[ok], ws[ok], values[ok]
    width = 360.0 / sectors
    sector = np.minimum((wd // width).astype(int), sectors - 1)
    edges = np.linspace(float(np.min(ws)), float(np.max(ws)) + 1e-9, bins + 1)
    band = np.clip(np.digitize(ws, edges) - 1, 0, bins - 1)
    cells = []
    for s_i in range(sectors):
        for b_i in range(bins):
            mask = (sector == s_i) & (band == b_i)
            n = int(mask.sum())
            cells.append(
                {
                    "sector": s_i,
                    "direction": round(s_i * width + width / 2.0, 1),
                    "speed_band": b_i,
                    "speed": round(float((edges[b_i] + edges[b_i + 1]) / 2.0), 3),
                    "mean": float(values[mask].mean()) if n else None,
                    "n": n,
                }
            )
    return {
        "cells": cells,
        "sectors": sectors,
        "speed_bins": bins,
        "speed_edges": [round(float(e), 3) for e in edges],
    }


def _readings(params: dict[str, Any]) -> dict[str, Any]:
    import pandas as pd

    from normet.agent import readings

    kind = str(params.get("kind", "normalised"))
    df = pd.read_csv(str(params["path"]))
    if kind in ("normalised", "do_all", "deweather"):
        return {"text": readings.normalised_reading(df)}
    if kind in ("decomposition", "decompose"):
        return {"text": readings.decomposition_reading(df)}
    if kind == "events":
        return {"text": readings.events_reading(df)}
    if kind == "cv":
        return {"text": readings.cv_reading(df)}
    if kind == "world_model":
        # The certificate lives beside the table; without it the reading still
        # gives the per-species means and the meteorological part.
        summary_path = os.path.join(
            os.path.dirname(os.path.abspath(str(params["path"]))), "world_model_summary.json"
        )
        summary = None
        if os.path.isfile(summary_path):
            with open(summary_path, encoding="utf-8") as fh:
                summary = json.load(fh)
        return {"text": readings.world_model_reading(df, summary)}
    return {"text": readings.data_reading(df, name=str(params["path"]).rsplit("/", 1)[-1])}


def _methods(params: dict[str, Any]) -> dict[str, Any]:
    from normet.gui.methods import methods_paragraph

    info = _with_engine_defaults(dict(params.get("info") or {}))
    text = methods_paragraph(info, str(params.get("lang", "en")))
    return {"text": text or ""}


def _with_engine_defaults(info: dict[str, Any]) -> dict[str, Any]:
    """*info* with the settings the app left to the engine written in.

    The app names neither the hyperparameter search nor the Double-ML folds, so
    the engine's defaults ran; without them the paragraph reads "a random search
    of None trials".
    """
    ran = {step: dict(call) for step, call in (info.get("ran") or {}).items()}
    fit = ran.get("build_model")
    if fit is not None and not fit.get("model_config"):
        if fit.get("backend") == "lightgbm":
            from normet.backends.lgb_backend import _DEFAULT_CONFIG

            fit["model_config"] = {"n_trials": _DEFAULT_CONFIG["n_trials"]}
        else:
            fit["model_config"] = dict(_FLAML_SEARCH)
    dml = ran.get("dml_normalise_frame")
    if dml is not None:
        from normet.pipeline.do_all import SingleConfig

        dml.setdefault("cutoff_days", SingleConfig.dml_cutoff_days)
        dml.setdefault("n_splits", SingleConfig.cv_folds)
    return {**info, "ran": ran}


def _materialise(params: dict[str, Any]) -> dict[str, Any]:
    """An example written as a CSV the CLI can read, once, under the jobs folder."""
    from normet.gui._examples import EXAMPLES

    key = str(params.get("example"))
    spec = EXAMPLES.get(key)
    if spec is None:
        raise ValueError(f"no example {key!r}")
    folder = os.path.join(jobs().home, "examples")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{key}.csv")
    if not os.path.exists(path):
        frame = spec.load()
        frame.to_csv(path + ".part", index=False)
        os.replace(path + ".part", path)
    return {"path": path, "rows": int(len(spec.load()))}


def _trend(params: dict[str, Any]) -> dict[str, Any]:
    """A trend of one result column: the engine's TrendResult, as text and numbers."""
    import pandas as pd

    from normet import trend

    df = pd.read_csv(str(params["path"]), index_col=0, parse_dates=True)
    column = str(params.get("column", "normalised"))
    if column not in df.columns:
        raise ValueError(f"no column {column!r} in {params['path']}")
    result = trend(df[column], name=column)
    slope = result.slope
    # The interval that goes with the per-year slope: the block bootstrap's when
    # it ran, else Theil-Sen's. Bootstrap bounds are per day, as the slope is.
    low, high, source = slope.ci_low_per_year, slope.ci_high_per_year, "theil-sen"
    boot_low, boot_high = result.boot_ci_low, result.boot_ci_high
    if slope.slope_per_year is not None and boot_low is not None and boot_high is not None:
        low, high, source = boot_low * 365.25, boot_high * 365.25, "bootstrap"
    return {
        "text": str(result),
        "slope_per_year": slope.slope_per_year,
        "p_value": result.test.p,
        "autocorrelated": bool(result.ar_autocorrelated),
        "boot_ci_low": boot_low,
        "boot_ci_high": boot_high,
        "ci_low_per_year": low,
        "ci_high_per_year": high,
        "ci_source": source,
    }


def _examples(_params: dict[str, Any]) -> list[dict[str, Any]]:
    from normet.gui._examples import EXAMPLES

    return [
        {"key": key, "title": spec.title, "about": spec.description}
        for key, spec in EXAMPLES.items()
    ]


def _load_run(path: str) -> Any:
    from normet.utils.provenance import load_run

    run = load_run(path)
    if run.model is None or run.df_prep is None:
        raise ValueError("this run archive holds no model and prepared table")
    return run


def _write_beside(run_path: str, name: str, frame: Any) -> str:
    folder = os.path.dirname(os.path.abspath(run_path))
    path = os.path.join(folder, name)
    frame.to_csv(path)
    return path


def _rolling(params: dict[str, Any]) -> dict[str, Any]:
    """Rolling-window normalisation of a run archive, as a charted series."""
    from normet import rolling

    run = _load_run(str(params["run"]))
    frame = rolling(
        run.df_prep,
        run.model,
        window_days=int(params.get("window_days", 14)),
        rolling_every=int(params.get("step_days", 7)),
        n_samples=int(params.get("n_samples", 100)),
        # The mean over the windows covering each time step: what the app charts.
        include_summary=True,
    )
    path = _write_beside(str(params["run"]), "rolling.csv", frame)
    return {"path": path, "series": _series({"path": path})}


def _pdp(params: dict[str, Any]) -> dict[str, Any]:
    """Partial dependence of the run's model on its own variables."""
    from normet import pdp

    run = _load_run(str(params["run"]))
    variables = [str(v) for v in (params.get("vars") or []) if str(v) in run.df_prep.columns]
    frame = pdp(run.df_prep, run.model, var_list=variables or None, n_cores=1)
    path = _write_beside(str(params["run"]), "pdp.csv", frame)
    return {"path": path, "series": _series({"path": path}), "curves": _curves(frame)}


def _curves(frame: Any) -> list[dict[str, Any]]:
    """The long partial-dependence table as one curve per variable, in file order."""
    return [
        {
            "variable": str(name),
            "x": [float(v) for v in part["value"]],
            "mean": [float(v) for v in part["pdp_mean"]],
            "std": [float(v) for v in part["pdp_std"]],
        }
        for name, part in frame.groupby("variable", sort=False)
    ]


def _uncertainty(params: dict[str, Any]) -> dict[str, Any]:
    """Model-form against weather uncertainty, as the engine's own summary text."""
    from normet import decompose_uncertainty

    run = _load_run(str(params["run"]))
    config = dict(run.metadata.get("config") or {})
    # A prepared table carries the target as `value`; the run's config names the
    # column it was read from, which is no longer a column after preparation.
    target = str(params.get("target") or "value")
    if target not in run.df_prep.columns and "value" in run.df_prep.columns:
        target = "value"
    # The run archive records the covariates as the CLI received them (a comma
    # separated string); the engine wants the list.
    raw = params.get("covariates") or config.get("covariates") or []
    covariates = [c.strip() for c in raw.split(",")] if isinstance(raw, str) else list(raw)
    if not covariates:
        raise ValueError("this run archive records no covariates; pass them explicitly")
    result = decompose_uncertainty(
        run.df_prep,
        target,
        covariates=covariates,
        n_models=int(params.get("n_models", 5)),
        n_samples=int(params.get("n_samples", 100)),
        n_cores=1,
    )
    summary = result.summary() if hasattr(result, "summary") else result
    if hasattr(summary, "to_csv"):
        frame = summary if hasattr(summary, "index") else None
        text = frame.to_string() if frame is not None else str(summary)
    else:
        text = str(summary)
    return {"text": text}


def _info(_params: dict[str, Any]) -> dict[str, Any]:
    import platform

    import normet

    return {
        "version": normet.__version__,
        "python": platform.python_version(),
        "repo": _REPO,
        "executable": _python(),
        "jobs": jobs().home,
        "commands": [
            "do-all",
            "train",
            "normalise",
            "decompose",
            "deweather",
            "normalise-ox",
            "normalise-regime",
            "world-model",
            "icn-decompose",
            "shapley-interactions",
            "met-features",
            "benchmark",
            "invert-footprints",
            "scm",
            "cv",
            "impute",
            "backtest",
            "events",
        ],
    }


def _start(params: dict[str, Any]) -> dict[str, Any]:
    command = params.get("command")
    if not isinstance(command, list) or not command:
        raise ValueError("`command` is the CLI subcommand and its arguments")
    job = jobs().submit([str(a) for a in command], label=str(params.get("label", "")))
    return {"job": job}


def _job(params: dict[str, Any]) -> dict[str, Any]:
    job_id = str(params.get("id"))
    return jobs().status(job_id)


def _jobs_list(_params: dict[str, Any]) -> list[dict[str, Any]]:
    return [jobs().status(job_id) for job_id in jobs().ids()[:30]]


def _cancel(params: dict[str, Any]) -> dict[str, Any]:
    return jobs().cancel(str(params.get("id")))


#: Handlers that retrain or resample: seconds to minutes, so they run off the
#: protocol thread and the app can still poll a job meanwhile.
# Anything that can take longer than a poll, or that writes events while it runs:
# the read loop stays free, so `ask_stop` answers a running `ask_stream`.
ASYNC_METHODS = frozenset(
    {
        "rolling",
        "pdp",
        "uncertainty",
        "trend",
        "network",
        "fetch_meteo",
        "ask",
        "assistant_providers",
        "ask_stream",
        "assistant_models",
    }
)


HANDLERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "ping": lambda params: {"ok": True, "version": _info({})["version"]},
    "info": _info,
    "examples": _examples,
    "materialise": _materialise,
    "trend": _trend,
    "rolling": _rolling,
    "pdp": _pdp,
    "uncertainty": _uncertainty,
    "load": _load,
    "inspect": _inspect,
    "start": _start,
    "job": _job,
    "jobs": _jobs_list,
    "cancel": _cancel,
    "series": _series,
    "readings": _readings,
    "polar": _polar,
    "network": _network,
    "inversion": _inversion,
    "fetch_meteo": _fetch_meteo,
    "ask": _assistant_reply,
    "assistant_info": _assistant_info,
    "ask_stream": _assistant_stream,
    "ask_stop": _assistant_stop,
    "assistant_models": _assistant_models,
    "assistant_providers": _assistant_providers,
    "methods": _methods,
}


# ---------------------------------------------------------------------- server


def handle(request: dict[str, Any]) -> dict[str, Any]:
    request_id = request.get("id")
    method = str(request.get("method"))
    handler = HANDLERS.get(method)
    if handler is None:
        return {"id": request_id, "ok": False, "error": f"unknown method {method!r}"}
    try:
        result = handler(dict(request.get("params") or {}))
        return {"id": request_id, "ok": True, "result": result}
    except Exception as exc:  # the app shows the message; the traceback goes to the log
        traceback.print_exc()
        return {"id": request_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"}


def serve(stdin: Any = None) -> None:
    global _PROTOCOL
    _own_stdout()
    if stdin is not None:
        # Socket mode: the protocol is the connection, not fd 1 (which the app
        # gives to /dev/null). Without this the replies went to /dev/null and the
        # app waited on a socket that was never written to.
        _PROTOCOL = stdin
    trace = os.environ.get("NORMET_BRIDGE_TRACE")
    if trace:
        with open(trace, "a", encoding="utf-8") as fh:
            fh.write(f"started pid={os.getpid()}\n")
    stream = stdin or sys.stdin
    for line in stream:
        if trace:
            with open(trace, "a", encoding="utf-8") as fh:
                fh.write(f"read {line[:60]!r}\n")
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError as exc:
            _send({"id": None, "ok": False, "error": f"bad JSON: {exc}"})
            continue
        if request.get("method") in ASYNC_METHODS:
            threading.Thread(target=lambda req=request: _send(handle(req)), daemon=True).start()
        else:
            _send(handle(request))


def _serve_socket(port: int) -> None:
    """Listen on localhost and answer one client until it disconnects."""
    import socket

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", port))
    server.listen(1)
    print("listening", port, file=sys.stderr, flush=True)
    connection, _ = server.accept()
    stream = connection.makefile("rw", encoding="utf-8", buffering=1)
    serve(stream)
    try:
        connection.close()
    finally:
        server.close()


def main() -> int:
    if "--selftest" in sys.argv:
        print(json.dumps(_info({}), indent=2))
        return 0
    if "--port" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1])
        _serve_socket(port)
        return 0
    serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
