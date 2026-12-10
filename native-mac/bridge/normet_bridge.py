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
``assistant_*`` the assistant's own conversation: a session with a turn thread the
              app drains by polling, its settings, and the save card.
``load``      a table (path or example), summarised: rows, span, each numeric
              column's role/missing/range, and a preview.
``start``     queue a `normet <command> ...` job; returns its id at once.
``job``       a job's state, elapsed time, files and the tail of its log.
``jobs``      the jobs, newest first.
``cancel``    stop a job.
``script``    the job history as a runnable bash script, oldest job first.
``series``    a result CSV as arrays, downsampled to a drawing budget.
``readings``  the engine's own reading of a result file (as text).
``methods``   the Methods paragraph, from what a session ran.
"""

from __future__ import annotations

import faulthandler
import signal

# A stuck import or call shows its Python stack on `kill -USR1 <pid>`; the app
# keeps the process's stderr in ~/.normet/bridge.err.
faulthandler.register(signal.SIGUSR1, all_threads=True)

import contextlib
import json
import math
import os
import shlex
import subprocess
import sys
import sysconfig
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
    """`normet <args>` as a command, without needing the console script on PATH.

    Jobs run with ``-S``: site processing imports the editable install's ``.pth``
    finder, whose first missing-module search lists every ``sys.path`` folder,
    and on the exFAT checkout that listing blocks in a launchd context (see
    ``_env``). The package directories come in on ``PYTHONPATH`` instead.
    """
    return [_python(), "-S", "-m", "normet.cli", *[str(a) for a in args]]


def _env() -> dict[str, str]:
    env = dict(os.environ)
    src = os.path.join(_REPO, "src")
    parts = [src, sysconfig.get_path("purelib")]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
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

    def log(self) -> list[dict[str, Any]]:
        """Every job, oldest first: its record and current state.

        The order is the order they were submitted, which is the order the
        analysis took; a run recorded by a later app launch (its ``job.json`` and
        ``exit.json`` read back) takes its place in that order too.
        """
        entries: list[dict[str, Any]] = []
        for job_id in reversed(self.ids()):
            meta = self._meta(job_id)
            if not meta:
                continue
            entries.append({**meta, "state": self._state(job_id)[0]})
        return entries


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
    """A result CSV as arrays a chart draws, reduced to a drawing budget.

    ``columns`` names the columns to carry; without it every non-date column
    is carried, as saved results are read whole.
    """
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
    wanted = params.get("columns")
    if wanted:
        if isinstance(wanted, str):
            wanted = [wanted]
        names = {str(c) for c in wanted}
        columns = [c for c in columns if str(c) in names]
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


def _cycles(params: dict[str, Any]) -> dict[str, Any]:
    """A variable's mean by hour of day, weekday and month, with its 95 % CI.

    The bins and the band are ``normet.viz.plotting.profile_axes``' (the Qt Data
    tab's Cycles page), answered as arrays so the Swift charts draw them without
    round-tripping a matplotlib figure; a record whose time step shows no cycle
    (a daily record has no hour of day) answers none.
    """
    import numpy as np
    import pandas as pd

    from normet.viz.plotting import CYCLES, usable_cycles

    df = _read_table(str(params["path"]))
    date_column = _time_column(df)
    if date_column is None:
        return {"cycles": []}
    frame = df.copy()
    frame[date_column] = pd.to_datetime(frame[date_column], errors="coerce")
    frame = frame.loc[frame[date_column].notna()].set_index(date_column)
    columns = [str(c) for c in (params.get("columns") or []) if str(c) in frame.columns]
    out: list[dict[str, Any]] = []
    for cycle in usable_cycles(frame.index):
        attr, bins, names, label = CYCLES[cycle]
        series = []
        for column in columns:
            values = pd.to_numeric(frame[column], errors="coerce").dropna()
            if values.empty:
                continue
            groups = values.groupby(getattr(values.index, attr))
            prof = pd.DataFrame({"mean": groups.mean(), "n": groups.size()})
            se = groups.std() / np.sqrt(prof["n"].clip(lower=1))
            prof["low"] = prof["mean"] - 1.96 * se
            prof["high"] = prof["mean"] + 1.96 * se
            prof = prof.reindex(bins)
            series.append(
                {
                    "name": column,
                    "mean": [None if pd.isna(v) else float(v) for v in prof["mean"]],
                    "low": [None if pd.isna(v) else float(v) for v in prof["low"]],
                    "high": [None if pd.isna(v) else float(v) for v in prof["high"]],
                }
            )
        if series:
            out.append(
                {
                    "cycle": cycle,
                    "label": label,
                    "x": names if names is not None else [str(b) for b in bins],
                    "series": series,
                }
            )
    return {"cycles": out}


def _stats(params: dict[str, Any]) -> dict[str, Any]:
    """Each column's count, missing share and spread, as the Qt Data tab's table.

    Computed on the rows kept (the working table is what every later step reads),
    so the means and quantiles describe the record the analysis sees.
    """
    import pandas as pd

    df = _read_table(str(params["path"]))
    rows: list[dict[str, Any]] = []
    for column in df.columns:
        if str(column).lower() in _TIME_HINTS:
            continue
        series = df[column]
        entry: dict[str, Any] = {
            "name": str(column),
            "values": int(series.notna().sum()),
            "missing_pct": round(100.0 * float(series.isna().mean()), 1) if len(series) else 0.0,
            "numeric": bool(pd.api.types.is_numeric_dtype(series)),
            "mean": None,
            "sd": None,
            "min": None,
            "q25": None,
            "median": None,
            "q75": None,
            "max": None,
        }
        if entry["numeric"]:
            values = pd.to_numeric(series, errors="coerce")
            q = values.quantile([0.25, 0.5, 0.75])
            for key, value in (
                ("mean", values.mean()),
                ("sd", values.std()),
                ("min", values.min()),
                ("q25", q[0.25]),
                ("median", q[0.5]),
                ("q75", q[0.75]),
                ("max", values.max()),
            ):
                entry[key] = None if pd.isna(value) else float(value)
        rows.append(entry)
    return {"rows": int(len(df)), "columns": rows}


# Points a component panel draws, and the decomposition's columns that are not a
# weather variable's contribution.
_COMPONENT_BUDGET = 1200
_EMISSION_COMPONENTS = ("date_unix", "day_julian", "weekday", "hour", "emi_noise")
_NOT_CONTRIBUTIONS = frozenset(
    {"observed", "predicted", "residual", "emi_total", "emi_base", "met_total"}
    | {"met_base", "met_noise", "met_explained"}
    | set(_EMISSION_COMPONENTS)
)


def _extreme_rows(values: Any, budget: int) -> Any:
    """The rows a line of *values* keeps: each bucket's lowest and highest.

    A component is often an oscillation faster than a bucket. Taking rows at fixed
    positions would sample it at fixed phases and draw a cycle that is not there.
    """
    import numpy as np

    finite = np.flatnonzero(np.isfinite(values))
    if len(finite) <= budget:
        return finite
    keep = [finite[0], finite[-1]]
    for bucket in np.array_split(finite, (budget - 2) // 2):
        keep.append(bucket[np.argmin(values[bucket])])
        keep.append(bucket[np.argmax(values[bucket])])
    return np.unique(keep)


def _time_column(df: Any) -> str | None:
    """The column a table's timestamps are in, by the names the app recognises."""
    return next((c for c in df.columns if str(c).lower() in _TIME_HINTS), None)


def _parsed_dates(series: Any) -> Any:
    """Timestamps read on their wall clock: a zone-aware series loses the zone."""
    import pandas as pd

    stamps = pd.to_datetime(series, errors="coerce")
    if getattr(stamps.dt, "tz", None) is not None:
        stamps = stamps.dt.tz_localize(None)
    return stamps


def _beside_result(folder: str, stem: str, frame: Any, record: dict[str, Any]) -> str:
    """Write a derived table under *folder*, with a JSON record of how it was made."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{stem}-{uuid.uuid4().hex[:8]}.csv")
    frame.to_csv(path + ".part", index=False)
    os.replace(path + ".part", path)
    with open(path + ".json", "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, default=str)
    return path


def _curate(params: dict[str, Any]) -> dict[str, Any]:
    """The table with the spans the Exclude box names left out.

    The rows kept are written as a CSV of their own, beside a JSON record of the
    source and the spans, so every job the app then runs reads a file whose
    provenance is on disk. No spans, or no row inside them, returns the source
    unchanged.
    """
    from normet.io.curation import excluded_mask, exclusion_lines, parse_exclusions

    path = str(params["path"])
    lines = params.get("exclude") or []
    if isinstance(lines, str):
        lines = lines.splitlines()
    frame = _read_table(path)
    date_column = _time_column(frame)
    if date_column is None:
        raise ValueError("the table has no timestamp column to exclude by")
    spans = parse_exclusions(lines)
    mask = excluded_mask(frame[date_column], spans)
    written_spans = [{"start": start.isoformat(), "end": end.isoformat()} for start, end in spans]
    if not mask.any():
        return {
            "path": path,
            "source": path,
            "rows": int(len(frame)),
            "source_rows": int(len(frame)),
            "left_out": 0,
            "spans": written_spans,
            "lines": exclusion_lines(spans),
        }
    kept = frame.loc[~mask]
    stem = os.path.splitext(os.path.basename(path))[0]
    out = _beside_result(
        os.path.join(jobs().home, "curated"),
        stem,
        kept,
        {
            "source": os.path.abspath(path),
            "exclude": list(lines),
            "spans": written_spans,
            "source_rows": int(len(frame)),
            "rows": int(len(kept)),
        },
    )
    return {
        "path": out,
        "source": path,
        "rows": int(len(kept)),
        "source_rows": int(len(frame)),
        "left_out": int(mask.sum()),
        "spans": written_spans,
        "lines": exclusion_lines(spans),
    }


def _attach_met(params: dict[str, Any]) -> dict[str, Any]:
    """A second table's columns joined to the working table by timestamp.

    A column the table already has is left as it is -- the table's own measured
    value wins -- and the others are left-joined, so a timestamp the attached
    table does not cover stays empty. The merge is many-to-one: a timestamp the
    attached table repeats keeps its first row. The result is written as a CSV
    of its own with a JSON record of both sources and the columns added.
    """
    base_path = str(params["base"])
    met_path = str(params["met"])
    base = _read_table(base_path)
    met = _read_table(met_path)
    base_date, met_date = _time_column(base), _time_column(met)
    if base_date is None:
        raise ValueError("the working table has no timestamp column to join on")
    if met_date is None:
        raise ValueError("the meteorology table has no timestamp column to join on")
    met = met.assign(**{met_date: _parsed_dates(met[met_date])})
    met = met.dropna(subset=[met_date]).drop_duplicates(met_date).set_index(met_date)
    new_cols = [c for c in met.columns if c not in base.columns]
    skipped = [c for c in met.columns if c in base.columns]
    if not new_cols:
        raise ValueError(
            "every column of the meteorology table is already in the working table: "
            + ", ".join(str(c) for c in skipped)
        )
    base = base.copy()
    base[base_date] = _parsed_dates(base[base_date])
    right = met[new_cols].reset_index()
    if met_date != base_date:
        right = right.rename(columns={met_date: base_date})
    merged = base.merge(right, on=base_date, how="left", validate="many_to_one")
    matched = int(merged[base_date].isin(met.index).sum())
    coverage = matched / len(merged) if len(merged) else 0.0
    stem = os.path.splitext(os.path.basename(base_path))[0]
    out = _beside_result(
        os.path.join(jobs().home, "attached"),
        stem,
        merged,
        {
            "source": os.path.abspath(base_path),
            "met": os.path.abspath(met_path),
            "added": [str(c) for c in new_cols],
            "skipped": [str(c) for c in skipped],
            "rows": int(len(merged)),
            "matched": matched,
        },
    )
    return {
        "path": out,
        "source": base_path,
        "met": met_path,
        "rows": int(len(merged)),
        "matched": matched,
        "coverage": coverage,
        "added": [str(c) for c in new_cols],
        "skipped": [str(c) for c in skipped],
    }


def _trajectory_join(params: dict[str, Any]) -> dict[str, Any]:
    """Trajectory features joined to the working table, the Qt "Send to main" step.

    A row takes the latest trajectory to have arrived at or before it, within
    one release interval (``join_trajectory_features``) — not the nearest one,
    which would hand a row air that has not reached the receptor yet. When both
    tables carry a site column, each row takes only its own site's
    trajectories, so several sites can be joined one batch at a time.
    """
    import pandas as pd

    from normet.io.trajectory import join_trajectory_features

    base_path = str(params["base"])
    features_path = str(params["features"])
    base = _read_table(base_path)
    features = _read_table(features_path)
    date_col = str(params.get("date_col") or "") or _time_column(base)
    if date_col is None or date_col not in base.columns:
        raise ValueError("the working table has no timestamp column to join on")
    feat_date = str(params.get("features_date_col") or "") or _time_column(features)
    if feat_date is None or feat_date not in features.columns:
        raise ValueError("the trajectory table has no timestamp column to join on")
    features = features.assign(**{feat_date: _parsed_dates(features[feat_date])})
    features = features.dropna(subset=[feat_date]).set_index(feat_date)
    features = features.drop(columns=[feat_date], errors="ignore")
    site_col = str(params.get("site_col") or "site")
    kwargs: dict[str, Any] = {}
    if site_col in base.columns and site_col in features.columns:
        kwargs["site_col"] = site_col
    tolerance = str(params.get("tolerance") or "").strip()
    if tolerance:
        kwargs["tolerance"] = tolerance
    merged = join_trajectory_features(base, features, date_col=date_col, **kwargs)
    added = [str(c) for c in features.columns if c not in base.columns]
    replaced = [str(c) for c in features.columns if c in base.columns]
    if not added:
        raise ValueError(
            "every trajectory column is already in the working table: " + ", ".join(replaced)
        )
    matched = int(merged[added].notna().any(axis=1).sum())
    stem = os.path.splitext(os.path.basename(base_path))[0]
    out = _beside_result(
        os.path.join(jobs().home, "joined"),
        stem,
        merged,
        {
            "source": os.path.abspath(base_path),
            "features": os.path.abspath(features_path),
            "date_col": date_col,
            "added": added,
            "replaced": replaced,
            "rows": int(len(merged)),
            "matched": matched,
        },
    )
    return {
        "path": out,
        "source": base_path,
        "features": features_path,
        "rows": int(len(merged)),
        "matched": matched,
        "coverage": matched / len(merged) if len(merged) else 0.0,
        "added": added,
        "replaced": replaced,
    }


def _read_json(params: dict[str, Any]) -> dict[str, Any]:
    """A JSON file the engine wrote, decoded for a result card."""
    path = str(params["path"])
    with open(path, encoding="utf-8") as handle:
        return {"path": path, "data": json.load(handle)}


def _components(params: dict[str, Any]) -> dict[str, Any]:
    """A decomposition CSV as one series per component, ready for small multiples.

    The spreads and the daily and weekly cycles are computed on every row; only the
    drawn lines are reduced.
    """
    import numpy as np
    import pandas as pd

    path = str(params["path"])
    df = pd.read_csv(path)
    date_column = next((c for c in df.columns if str(c).lower() in _TIME_HINTS), None)
    stamps = None
    if date_column is not None:
        stamps = pd.to_datetime(df[date_column], errors="coerce")

    if {"emi_total", "emi_noise"} <= set(df.columns):
        kind = "emission"
    elif {"met_total", "met_base"} <= set(df.columns):
        kind = "meteorology"
    else:
        kind = "none"

    def values_of(column: str) -> Any:
        values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
        return np.where(np.isfinite(values), values, np.nan)

    def spread(values: Any) -> float:
        finite = values[np.isfinite(values)]
        return float(finite.std(ddof=1)) if len(finite) > 1 else 0.0

    def series(column: str, role: str, offset: float | None = None) -> dict[str, Any]:
        values = values_of(column)
        rows = _extreme_rows(values, _COMPONENT_BUDGET)
        drawn = values[rows] + (offset or 0.0)
        time = []
        if stamps is not None:
            time = ["" if pd.isna(t) else t.isoformat() for t in stamps.iloc[rows]]
        return {
            "name": column,
            "role": role,
            "sigma": spread(values),
            "level": offset is not None,
            "index": [int(i) for i in rows],
            "value": [float(v) for v in drawn],
            "time": time,
        }

    # The cycles a record of this resolution can show.
    usable: set[str] = set()
    if stamps is not None and stamps.notna().sum() > 2:
        step = stamps.dropna().sort_values().diff().median()
        if step < pd.Timedelta(days=0.99):
            usable.add("hour")
        if step < pd.Timedelta(days=0.99 * 7):
            usable.add("weekday")

    def cycle(column: str) -> dict[str, Any]:
        values = values_of(column)
        assert stamps is not None
        key = stamps.dt.hour if column == "hour" else stamps.dt.dayofweek
        frame = pd.DataFrame({"bin": key, "value": values}).dropna()
        grouped = frame.groupby("bin")["value"]
        mean = grouped.mean()
        return {
            "name": column,
            "sigma": spread(values),
            "bins": [int(b) for b in mean.index],
            "mean": [float(v) for v in mean],
            "low": [float(v) for v in grouped.quantile(0.25)],
            "high": [float(v) for v in grouped.quantile(0.75)],
        }

    components: list[dict[str, Any]] = []
    cycles: list[dict[str, Any]] = []
    # A record under a year leaves the linear trend and the annual cycle nearly
    # collinear: their split is a convention, so the panels must be read as a sum.
    confounded = False
    present = [c for c in df.columns if c != date_column and np.isfinite(values_of(c)).any()]
    if kind == "emission":
        base = values_of("emi_base") if "emi_base" in present else None
        if {"date_unix", "day_julian"} <= set(present):
            trend, season = values_of("date_unix"), values_of("day_julian")
            paired = np.isfinite(trend) & np.isfinite(season)
            if paired.sum() > 2:
                r = np.corrcoef(trend[paired], season[paired])[0, 1]
                confounded = bool(abs(r) >= 0.95)
        for column in _EMISSION_COMPONENTS:
            if column not in present:
                continue
            if column in usable:
                cycles.append(cycle(column))
            elif column == "date_unix" and base is not None:
                # The trend is read as a level, on top of the constant base.
                offset = float(base[np.isfinite(base)][0])
                components.append(series(column, "trend", offset))
            elif column == "emi_noise":
                components.append(series(column, "remainder"))
            else:
                components.append(series(column, "component"))
    elif kind == "meteorology":
        components.append(series("met_total", "total"))
        contributions = [
            series(c, "contribution")
            for c in present
            if c not in _NOT_CONTRIBUTIONS
            and not str(c).endswith(("_se", "_ci_low", "_ci_high", "_factor"))
        ]
        components += sorted(contributions, key=lambda item: -item["sigma"])
        if "met_noise" in present:
            components.append(series("met_noise", "remainder"))
    return {
        "path": path,
        "kind": kind,
        "rows": int(len(df)),
        "confounded": confounded,
        "components": components,
        "cycles": cycles,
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


def _site_group_labels(df: Any, site_col: str, group_col: str) -> dict[str, str]:
    """One grouping label per site, refusing a site that carries two.

    The labels only colour the diagnostic projection; an ambiguous column
    would draw a site under a label it does not have, so it is refused.
    """
    if site_col not in df.columns or group_col not in df.columns:
        raise ValueError(f"no column {group_col!r} in the table")
    labels: dict[str, str] = {}
    for site, frame in df.groupby(site_col, dropna=False):
        values = sorted({str(v) for v in frame[group_col].dropna().unique()})
        if not values:
            raise ValueError(f"site {site!r} has no {group_col!r} label")
        if len(values) > 1:
            raise ValueError(f"site {site!r} carries several {group_col!r} labels: {values}")
        labels[str(site)] = values[0]
    return labels


def _embed_sites(params: dict[str, Any]) -> dict[str, Any]:
    """Embed every site's dynamics and score how separated they are.

    ``embed_multisite`` gives one Chronos vector per site; the silhouette
    curve asks how many groups of behaviour the space roughly carries and the
    projection lays the sites out for the eye. No membership and no
    recommended k leave this handler: the curve is a reading.
    """
    import numpy as np
    import pandas as pd

    from normet import embed_multisite, embedding_projection, silhouette_curve

    path = str(params["path"])
    df = _read_table(path)
    date_col = str(params.get("date_col") or "").strip() or _time_column(df) or ""
    if not date_col:
        raise ValueError(f"{path} has no timestamp column; pass date_col")
    site_col = str(params.get("site_col") or "").strip() or "ID"
    value_col = str(params.get("value_col") or "").strip() or "value"
    for name in (site_col, value_col):
        if name not in df.columns:
            raise ValueError(f"no column {name!r} in {path}")
    stamps = pd.to_datetime(df[date_col], errors="coerce").dropna()
    n_points = int(stamps.nunique())
    context = params.get("context_length")
    context_length = min(2048, n_points) if context in (None, 0, "0", "") else int(context)
    coverage = params.get("min_coverage")
    min_coverage = 0.1 if coverage is None else float(coverage)
    group_col = str(params.get("group_col") or "").strip()
    group_of = _site_group_labels(df, site_col, group_col) if group_col else {}
    vectors = embed_multisite(
        df,
        site_col,
        value_col,
        date_col=date_col,
        context_length=context_length,
        batch_size=int(params.get("batch_size") or 32),
        device=params.get("device") or None,
        min_coverage=min_coverage,
    )
    if len(vectors) < 2:
        raise ValueError(f"embedding needs at least two sites; {path} has {len(vectors)}")
    raw_bounds = params.get("k_range")
    if raw_bounds is None or (isinstance(raw_bounds, str) and not raw_bounds.strip()):
        lo, hi = 2, 11
    elif isinstance(raw_bounds, str):
        parts = [part for part in raw_bounds.split(",") if part.strip()]
        lo, hi = int(parts[0]), int(parts[1])
    else:
        lo, hi = int(raw_bounds[0]), int(raw_bounds[1])
    if lo < 2 or hi < lo:
        raise ValueError(f"k_range needs 2 <= LO <= HI, got {lo},{hi}")
    metric = str(params.get("metric") or "euclidean")
    method = str(params.get("projection") or "pca")
    components = int(params.get("components") or 2)
    seed = int(params.get("seed") or 0)
    curve = silhouette_curve(vectors, k_range=range(lo, hi + 1), metric=metric, seed=seed)
    projected = np.asarray(
        embedding_projection(vectors, method=method, n_components=components, seed=seed),
        dtype=float,
    )
    matrix = np.vstack([np.asarray(vector, dtype=float) for vector in vectors.values()])
    sites = [str(site) for site in vectors]
    groups = [group_of[site] for site in sites] if group_of else None

    folder = str(params.get("folder") or "").strip() or os.path.join(jobs().home, "embedding")
    os.makedirs(folder, exist_ok=True)
    vectors_path = os.path.join(folder, "embedding_vectors.csv")
    projection_path = os.path.join(folder, "embedding_projection.csv")
    silhouette_path = os.path.join(folder, "silhouette_curve.csv")
    summary_path = os.path.join(folder, "embedding_summary.json")
    frame = pd.DataFrame(matrix, columns=[f"dim_{i}" for i in range(matrix.shape[1])])
    frame.insert(0, "site", sites)
    if groups is not None:
        frame.insert(1, "group", groups)
    frame.to_csv(vectors_path, index=False)
    layout = pd.DataFrame(
        projected, columns=[f"component_{i + 1}" for i in range(projected.shape[1])]
    )
    layout.insert(0, "site", sites)
    if groups is not None:
        layout.insert(1, "group", groups)
    layout.to_csv(projection_path, index=False)
    curve.to_csv(silhouette_path, index=False)
    summary = {
        "sites": len(sites),
        "dims": int(matrix.shape[1]),
        "context_length": context_length,
        "batch_size": int(params.get("batch_size") or 32),
        "min_coverage": min_coverage,
        "k_range": [lo, hi],
        "metric": metric,
        "projection": method,
        "components": components,
        "seed": seed,
        "groups": sorted(set(groups)) if groups is not None else [],
    }
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    points = [
        {
            "site": sites[i],
            "x": _finite_json(projected[i, 0]),
            "y": _finite_json(projected[i, 1]) if projected.shape[1] > 1 else 0.0,
            "group": groups[i] if groups is not None else None,
        }
        for i in range(len(sites))
    ]
    silhouette_events = {
        "path": silhouette_path,
        "rows": int(len(curve)),
        "shown": int(len(curve)),
        "x": [str(int(k)) for k in curve["k"]],
        "columns": {"silhouette": [_finite_json(value) for value in curve["silhouette"]]},
    }
    return {
        "path": vectors_path,
        "silhouette_path": silhouette_path,
        "projection_path": projection_path,
        "summary_path": summary_path,
        "sites": len(sites),
        "dims": int(matrix.shape[1]),
        "context_length": context_length,
        "k_scores": int(len(curve)),
        "points": points,
        "groups": sorted(set(groups)) if groups is not None else [],
        "silhouette": silhouette_events,
        "table": _load({"path": projection_path}),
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


def _assistant_providers(params: dict[str, Any]) -> dict[str, Any]:
    """Every agent the assistant can be pointed at, with its models and efforts.

    The list is the engine's own: the providers ``normet.agent.llm`` ships, the
    servers an analyst named, the models hpc-agent forwards now, and the models
    the Qt window offers for each API provider -- so the app and the window name
    the same ones. Each model carries the reasoning efforts it accepts, which is
    what the header offers beside it.
    """
    from normet.agent import llm

    try:  # the servers the analyst named in the assistant's settings
        _assistant_module().load_servers()
    except Exception:  # noqa: BLE001 - the catalogue stands without them
        pass
    if params.get("fresh"):
        # A command-line agent's own list changes with the analyst's plan (agy ships
        # a model without a release of this package): read it again on request.
        try:
            from normet.gui import assistant_cli

            assistant_cli.forget_model_cache()
        except Exception:  # noqa: BLE001 - Qt may be absent
            pass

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


# -- the assistant's conversation (normet_assistant.Session) -------------------------------
#: The open conversations, by session id. One turn at a time per session; the app
#: drains each turn's events with `assistant_poll`.
_SESSIONS: dict[str, Any] = {}
_SESSIONS_LOCK = threading.Lock()


def _assistant_module() -> Any:
    """The session module beside this script (``normet_assistant.py``).

    Imported by name where this script's folder is already on ``sys.path`` (the app
    starts it so); loaded from its file otherwise, as the tests load this module,
    with one module object either way -- two copies would keep two settings caches.
    """
    try:
        import normet_assistant

        return normet_assistant
    except ImportError:  # pragma: no cover - the bridge started as a plain file
        pass
    import importlib.util

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "normet_assistant.py")
    spec = importlib.util.spec_from_file_location("normet_assistant", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"no assistant module at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["normet_assistant"] = module
    spec.loader.exec_module(module)
    return module


def _session(params: dict[str, Any]) -> Any:
    session_id = str(params.get("session_id") or "")
    with _SESSIONS_LOCK:
        session = _SESSIONS.get(session_id)
    if session is None:
        raise ValueError(f"no assistant session {session_id!r}: start one first")
    return session


def _session_or_none(params: dict[str, Any]) -> Any:
    """The session a card names, where it is still open: applying a card must not
    need the conversation that proposed it."""
    session_id = str(params.get("session_id") or "")
    if not session_id:
        return None
    with _SESSIONS_LOCK:
        return _SESSIONS.get(session_id)


def _push_assistant_event(session_id: str) -> None:
    """One line the app reads at once instead of waiting for its poll timer.

    Polling remains a complete fallback: the line names the session and nothing else,
    so a lost push costs a delay, never an event. ``NORMET_BRIDGE_EVENTS=0`` turns
    the push off (polling only), as the app's own tests and older clients do.
    """
    if os.environ.get("NORMET_BRIDGE_EVENTS", "1") == "0":
        return
    _send({"event": "assistant", "session_id": session_id})


def _assistant_start(params: dict[str, Any]) -> dict[str, Any]:
    """One conversation: a provider (a provider id, ``cli:<agent>`` or a named
    server), its model and effort, the window as it stands, the two switches, and
    -- where a saved conversation is reopened -- its history to seed the model with."""
    module = _assistant_module()
    context = params.get("context")
    history = params.get("history")
    session = module.Session(
        str(params.get("provider") or ""),
        model=str(params.get("model") or ""),
        effort=str(params.get("effort") or ""),
        context=context if isinstance(context, dict) else {},
        base_url=str(params.get("base_url") or ""),
        api_key=str(params.get("api_key") or ""),
        auto=bool(params.get("auto")),
        arbiter=bool(params.get("arbiter")),
        on_event=_push_assistant_event,
        history=history if isinstance(history, list) else None,
    )
    with _SESSIONS_LOCK:
        _SESSIONS[session.id] = session
    return {"session_id": session.id}


def _assistant_send(params: dict[str, Any]) -> dict[str, Any]:
    """One message: the window's context first, then the turn on its own thread.

    Attachments are the composer's: a file is named by path, an image by a data URL
    or base64 payload, and the session turns them into prompt lines and image blocks.
    """
    session = _session(params)
    context = params.get("context")
    if isinstance(context, dict) and context:
        session.set_context(context)
    notes = params.get("notes")
    attachments = params.get("attachments")
    session.send(
        str(params.get("text") or ""),
        notes=[str(n) for n in notes] if isinstance(notes, list) else None,
        attachments=attachments if isinstance(attachments, list) else None,
    )
    return {"ok": True}


def _assistant_poll(params: dict[str, Any]) -> dict[str, Any]:
    """The turn's events since the last poll, and whether the turn is still running."""
    return _session(params).poll()


def _assistant_context(params: dict[str, Any]) -> dict[str, Any]:
    """The window as it stands now, for the turn about to be sent (or the one running)."""
    context = params.get("context")
    if isinstance(context, dict):
        _session(params).set_context(context)
    return {"ok": True}


def _assistant_set_mode(params: dict[str, Any]) -> dict[str, Any]:
    """Full automatic and the Arbiter, from here on: the next turn's brief, and the
    cards and nudges read them when they run."""
    return _session(params).set_mode(params.get("auto"), params.get("arbiter"))


def _assistant_cancel(params: dict[str, Any]) -> dict[str, Any]:
    """Stop the turn in flight; the conversation is kept for the next."""
    return _session(params).cancel()


def _assistant_close(params: dict[str, Any]) -> dict[str, Any]:
    """End the conversation: its process, its tool server and the buffered events."""
    session_id = str(params.get("session_id") or "")
    with _SESSIONS_LOCK:
        session = _SESSIONS.pop(session_id, None)
    if session is not None:
        session.close()
    return {"ok": True}


def _assistant_settings(_params: dict[str, Any]) -> dict[str, Any]:
    """The assistant's persisted preferences, prompt history, servers and key status."""
    return _assistant_module().get_settings()


def _assistant_save_settings(params: dict[str, Any]) -> dict[str, Any]:
    """Update one or more preferences, a typed message, a key or a custom server."""
    return _assistant_module().update_settings(dict(params or {}))


def _assistant_save_items(params: dict[str, Any]) -> dict[str, Any]:
    """Write the save card's items into the folder the analyst chose.

    The four are the Qt window's own -- the HTML report, the result tables, the
    script and the session. The app's job history is read here and passed in:
    the session module must not import this bridge, and the script item is the
    commands the app actually ran. A missing result is skipped and named, never
    an exception.
    """
    items = params.get("items")
    wanted = [str(i) for i in items] if isinstance(items, list) else []
    store = jobs()
    records = [
        {**meta, "folder": os.path.join(store.home, str(meta.get("id") or ""))}
        for meta in store.log()
    ]
    return _assistant_module().save_items(
        str(params.get("folder") or ""),
        wanted,
        data_path=str(params.get("data_path") or ""),
        results_path=str(params.get("results_path") or ""),
        jobs=records,
        lang=str(params.get("lang") or "en"),
    )


def _assistant_apply_names(params: dict[str, Any]) -> dict[str, Any]:
    """Apply a names card's factor names to its result.

    The session is optional: a card can be applied after its conversation closed,
    and the names still go beside the result the card named.
    """
    session = _session_or_none(params)
    names = params.get("names")
    return _assistant_module().apply_names(
        str(params.get("results") or ""),
        [str(n) for n in names] if isinstance(names, list) else [],
        session=session,
    )


def _assistant_apply_interpretation(params: dict[str, Any]) -> dict[str, Any]:
    """Write an interpretation card's text beside its result and into the run's report."""
    session = _session_or_none(params)
    return _assistant_module().apply_interpretation(
        str(params.get("results") or ""),
        str(params.get("text") or ""),
        lang=str(params.get("lang") or "en"),
        model=str(params.get("model") or ""),
        provider=str(params.get("provider") or ""),
        session=session,
    )


# -- saved conversations ------------------------------------------------------------------
#: The same Qt-free store the Qt dock uses: ``~/.normet/assistant_sessions``.
def _assistant_history_list(params: dict[str, Any]) -> dict[str, Any]:
    from normet.agent import chat_store

    return {"sessions": chat_store.list_sessions(limit=int(params.get("limit") or 50))}


def _assistant_history_save(params: dict[str, Any]) -> dict[str, Any]:
    from normet.agent import chat_store

    summary = chat_store.save_session(
        session_id=params.get("id"),
        title=str(params.get("title") or ""),
        provider=str(params.get("provider") or ""),
        model=str(params.get("model") or ""),
        dataset=str(params.get("dataset") or ""),
        results=str(params.get("results") or ""),
        messages=params.get("messages") if isinstance(params.get("messages"), list) else [],
        usage_in=int(params.get("usage_in") or 0),
        usage_out=int(params.get("usage_out") or 0),
    )
    return {"session": summary}


def _assistant_history_load(params: dict[str, Any]) -> dict[str, Any]:
    from normet.agent import chat_store

    record = chat_store.load_session(str(params["id"]))
    # A figure stripped for compact storage is read back from its file: the transcript
    # draws without the app having to re-render anything.
    return {"session": chat_store.rehydrate_figures(record)}


def _assistant_history_delete(params: dict[str, Any]) -> dict[str, Any]:
    from normet.agent import chat_store

    return {"deleted": chat_store.delete_session(str(params["id"]))}


def _assistant_history_export(params: dict[str, Any]) -> dict[str, Any]:
    from normet.agent import chat_store

    if params.get("id"):
        record = chat_store.load_session(str(params["id"]))
    else:
        record = dict(params.get("record") or {})
    return {"markdown": chat_store.export_markdown(record)}


def _assistant_history_export_bundle(params: dict[str, Any]) -> dict[str, Any]:
    from normet.agent import chat_store

    out_path = str(params["path"])
    if params.get("id") and not params.get("record"):
        record = chat_store.load_session(str(params["id"]))
    else:
        record = dict(params.get("record") or {})
    return chat_store.export_bundle(record, out_path)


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


#: Names a wind speed and a wind direction go by, first match wins (case
#: ignored); the same lists the Qt polar window searches.
WIND_SPEED_NAMES = ("ws", "wind_speed", "windspeed", "ws10", "wspd")
WIND_DIRECTION_NAMES = ("wd", "wind_direction", "winddir", "wd10", "wdir")


def _wind_frame(
    df: Any, ws_col: Any = None, wd_col: Any = None
) -> tuple[Any, str | None, str | None, bool]:
    """``df`` with a wind speed and direction, their names, and whether made.

    The requested columns are used when both are in the table. Where they are
    not -- or where they are the ``u10``/``v10`` components themselves -- a
    recognised speed/direction name pair is searched (the Qt polar window's
    lists, case ignored), else ``u10``/``v10`` are turned into ``ws``/``wd``
    (the speed, and the direction the wind blows from, degrees from north) the
    way that window does. ``(df, None, None, False)`` when there is no wind
    in the table at all.
    """
    import numpy as np
    import pandas as pd

    lower = {str(c).lower(): c for c in df.columns}
    u10 = lower.get("u10")
    v10 = lower.get("v10")
    ws_wanted = str(ws_col) if ws_col else ""
    wd_wanted = str(wd_col) if wd_col else ""
    if ws_wanted in df.columns and wd_wanted in df.columns:
        components = u10 is not None and v10 is not None
        if not (components and {ws_wanted, wd_wanted} == {str(u10), str(v10)}):
            return df, ws_wanted, wd_wanted, False
    ws = next((lower[name] for name in WIND_SPEED_NAMES if name in lower), None)
    wd = next((lower[name] for name in WIND_DIRECTION_NAMES if name in lower), None)
    if ws is not None and wd is not None:
        return df, str(ws), str(wd), False
    if u10 is not None and v10 is not None:
        u = pd.to_numeric(df[u10], errors="coerce").astype(float)
        v = pd.to_numeric(df[v10], errors="coerce").astype(float)
        frame = df.copy()
        frame["ws"] = np.hypot(u, v)
        frame["wd"] = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
        return frame, "ws", "wd", True
    return df, None, None, False


def _polar_grid(
    df: Any,
    value_col: str,
    ws_col: str,
    wd_col: str,
    statistic: str,
    sectors: int,
    bins: int,
    ws_edges: Any = None,
) -> dict[str, Any]:
    """The sector x speed-band cells of ``df``, one entry per cell.

    ``ws_edges`` overrides the default linear range from the smallest to the
    largest speed; the Data tab's wind view passes ``polar_plot``'s 0..p99
    edges so its third panel matches the Qt figure's.
    """
    import numpy as np
    import pandas as pd

    wd = pd.to_numeric(df[wd_col], errors="coerce").to_numpy(dtype=float) % 360.0
    ws = pd.to_numeric(df[ws_col], errors="coerce").to_numpy(dtype=float)
    values = pd.to_numeric(df[value_col], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(wd) & np.isfinite(ws) & np.isfinite(values)
    if not ok.any():
        return {"cells": [], "sectors": sectors, "speed_bins": bins, "statistic": statistic}
    wd, ws, values = wd[ok], ws[ok], values[ok]
    width = 360.0 / sectors
    sector = np.minimum((wd // width).astype(int), sectors - 1)
    edges = (
        np.asarray(ws_edges, dtype=float)
        if ws_edges is not None
        else np.linspace(float(np.min(ws)), float(np.max(ws)) + 1e-9, bins + 1)
    )
    band = np.clip(np.digitize(ws, edges) - 1, 0, bins - 1)
    cells = []
    for s_i in range(sectors):
        for b_i in range(bins):
            mask = (sector == s_i) & (band == b_i)
            n = int(mask.sum())
            if not n:
                value = None
            elif statistic == "mean":
                value = float(values[mask].mean())
            elif statistic == "median":
                value = float(np.median(values[mask]))
            elif statistic == "p95":
                value = float(np.percentile(values[mask], 95))
            else:
                value = float(values[mask].max())
            cells.append(
                {
                    "sector": s_i,
                    "direction": round(s_i * width + width / 2.0, 1),
                    "speed_band": b_i,
                    "speed": round(float((edges[b_i] + edges[b_i + 1]) / 2.0), 3),
                    # Kept under "mean" so old series payloads read it; the
                    # response's statistic names what it actually is.
                    "mean": value,
                    "n": n,
                }
            )
    return {
        "cells": cells,
        "sectors": sectors,
        "speed_bins": bins,
        "speed_edges": [round(float(e), 3) for e in edges],
        "statistic": statistic,
    }


def _polar(params: dict[str, Any]) -> dict[str, Any]:
    """A table binned by wind direction and speed: the window's polar plot, as numbers.

    Presentation, not science: the engine's values are averaged into sectors and
    speed bands so the app can draw the same picture the Qt polar window draws.
    The wind columns are the requested ones, else found by name, else made from
    ``u10``/``v10`` (``_wind_frame``); the reply names the pair it used.
    """
    df, ws_col, wd_col, derived = _wind_frame(
        _read_table(str(params["path"])), params.get("ws_col"), params.get("wd_col")
    )
    value_col = str(params.get("value_col", "value"))
    statistic = str(params.get("statistic") or "mean").lower()
    if statistic not in {"mean", "median", "p95", "max"}:
        raise ValueError(f"statistic must be mean, median, p95 or max, got {statistic!r}")
    if ws_col is None or wd_col is None:
        raise KeyError(
            f"no wind speed and direction in {params['path']} (ws and wd, or u10 and v10)"
        )
    if value_col not in df.columns:
        raise KeyError(f"no column {value_col!r} in {params['path']}")
    sectors = max(4, int(params.get("sectors", 16)))
    bins = max(2, int(params.get("speed_bins", 6)))
    out = _polar_grid(df, value_col, ws_col, wd_col, statistic, sectors, bins)
    out["ws_col"] = ws_col
    out["wd_col"] = wd_col
    out["derived"] = derived
    return out


def _rose_share(direction: Any, values: Any, edges: Any, sectors: int) -> list[list[float]]:
    """Stacked sector shares, percent, counted as ``normet.viz.plotting._rose`` does.

    A sector is centred on its heading (north's is 0°), unlike the polar plot's
    bins, which run from 0° to the sector width; the last class is open-ended.
    """
    import numpy as np

    width = 360.0 / sectors
    sector = np.floor(((direction.to_numpy(dtype=float) % 360.0) + width / 2) / width)
    sector = sector.astype(int) % sectors
    klass = np.clip(
        np.searchsorted(edges, values.to_numpy(dtype=float), side="right") - 1,
        0,
        len(edges) - 2,
    )
    counts = np.zeros((sectors, len(edges) - 1))
    np.add.at(counts, (sector, klass.astype(int)), 1)
    share = 100.0 * counts / max(1, counts.sum())
    return [[round(float(v), 3) for v in row] for row in share]


def _wind_view(params: dict[str, Any]) -> dict[str, Any]:
    """The Qt Data tab's Wind page as numbers: two roses and a polar plot.

    The page draws three matplotlib panels over one read of the table; the app
    draws them itself from these shares. Each rose is the percent of rows per
    16 direction sector, cut into five classes -- wind speed for the wind rose,
    the value's own concentration for the pollution rose, on the round breaks
    to the 95th percentile that ``normet.viz.plotting`` makes. The polar grid
    is ``polar_plot``'s (36 sectors, eighths of 0..p99 speed, mean). A table
    with no wind answers ``has_wind`` false rather than an error: that state is
    the page's own message, not a failed request.
    """
    import numpy as np
    import pandas as pd

    from normet.viz.plotting import _class_edges

    frame, ws_col, wd_col, derived = _wind_frame(
        _read_table(str(params["path"])), params.get("ws_col"), params.get("wd_col")
    )
    if ws_col is None or wd_col is None:
        return {"has_wind": False, "derived": False}
    value_col = str(params.get("value_col") or "value")
    sectors = max(4, int(params.get("sectors", 16)))
    ws = pd.to_numeric(frame[ws_col], errors="coerce")
    wd = pd.to_numeric(frame[wd_col], errors="coerce")
    with_wind = ws.notna() & wd.notna()
    speed_edges = _class_edges(ws[with_wind], None)
    out: dict[str, Any] = {
        "has_wind": True,
        "ws_col": ws_col,
        "wd_col": wd_col,
        "derived": derived,
        "value_col": value_col if value_col in frame.columns else None,
        "sectors": sectors,
        "speed": {
            "sectors": sectors,
            "edges": [round(float(e), 3) for e in speed_edges[:-1]],
            "share": _rose_share(wd[with_wind], ws[with_wind], speed_edges, sectors),
        },
    }
    if value_col in frame.columns and value_col not in (ws_col, wd_col):
        values = pd.to_numeric(frame[value_col], errors="coerce")
        usable = with_wind & values.notna()
        class_edges = _class_edges(values[usable], None)
        out["pollution"] = {
            "sectors": sectors,
            "edges": [round(float(e), 3) for e in class_edges[:-1]],
            "share": _rose_share(wd[usable], values[usable], class_edges, sectors),
        }
        # polar_plot's grid: the speed range is 0..p99, so a calm record's
        # first ring is not stretched by its single strongest gust.
        ws_used = ws[usable].to_numpy(dtype=float)
        p99 = float(np.nanpercentile(ws_used, 99)) if ws_used.size else 0.0
        polar_edges = np.linspace(0.0, p99 if p99 > 0 else 1.0, 9)
        out["polar"] = _polar_grid(
            frame, value_col, ws_col, wd_col, "mean", 36, 8, ws_edges=polar_edges
        )
    else:
        out["pollution"] = None
        out["polar"] = None
    return out


def _scm_met_cols(params: dict[str, Any]) -> list[str]:
    """The meteorological columns a jepa fit reads, from the page's field.

    The Qt window's covariates field and the app's are the same input; the
    page sends an array, a hand-built request may send the comma string.
    """
    raw = params.get("met_cols")
    if isinstance(raw, str):
        return [part.strip() for part in raw.split(",") if part.strip()]
    if isinstance(raw, (list, tuple)):
        return [str(part).strip() for part in raw if str(part).strip()]
    return []


def _scm_ml_kwargs(params: dict[str, Any]) -> dict[str, Any]:
    """The AutoML settings an mlscm refit takes, from the page's own fields.

    ``mlscm`` delegates to ``build_model``, whose ``backend``/``model_config``
    keywords are the two dials the page exposes (Qt's mlscm row: backend plus
    a FLAML iteration budget). They are forwarded through ``run_scm``'s kwargs
    by placebo, All Units and uncertainty, so every refit uses the same AutoML
    settings as the fit. A budget of zero (the page's default) leaves the
    engine's own defaults, keeping the refits bit-identical to earlier runs.
    """
    import json

    out: dict[str, Any] = {}
    backend = str(params.get("ml_backend") or "").strip()
    if backend:
        out["backend"] = backend
    config = params.get("ml_model_config")
    if isinstance(config, str) and config.strip():
        try:
            config = json.loads(config)
        except json.JSONDecodeError as exc:
            raise ValueError(f"ml_model_config is not valid JSON: {exc}") from exc
    budget = params.get("ml_budget")
    if budget is not None and int(budget) > 0:
        # Qt sends this FLAML configuration with a non-zero budget; the keys
        # are build_model's own, not the page's.
        base: dict[str, Any] = {
            "max_iter": int(budget),
            "metric": "r2",
            "estimator_list": ["lgbm"],
            "task": "regression",
        }
        if isinstance(config, dict):
            base.update(config)
        config = base
    if isinstance(config, dict) and config:
        out["model_config"] = config
    return out


def _scm_placebo(params: dict[str, Any]) -> dict[str, Any]:
    """The placebo-in-space reference distribution of a synthetic-control fit.

    Every donor is fitted in turn as a pseudo-treated unit against the other
    donors; the treatment effect is ranked against those placebo effects for a
    permutation p-value. Returned as one chartable table: the treated fit's
    effect beside the placebo band's mean and percentiles.
    """
    import math

    import pandas as pd

    from normet.causal import effect_bands_space, effect_bands_time
    from normet.causal.placebo import placebo_in_space, placebo_in_time

    path = str(params["path"])
    frame = _read_table(path)
    donors = params.get("donors")
    if isinstance(donors, str):
        donors = [part.strip() for part in donors.split(",") if part.strip()]
    cutoff = str(params["cutoff"])
    backend = str(params.get("backend") or "scm")
    n_cores = int(params["n_cores"]) if params.get("n_cores") else None
    place = str(params.get("place") or "space")
    max_ratio = params.get("max_pre_mspe_ratio")
    jepa_kwargs: dict[str, Any] = {}
    if backend == "jepa":
        met_cols = _scm_met_cols(params)
        if not met_cols:
            raise ValueError("the jepa backend needs the panel's meteorological columns")
        jepa_kwargs["met_cols"] = met_cols
    ml_kwargs = _scm_ml_kwargs(params)
    if place == "time":
        res = placebo_in_time(
            frame,
            date_col=str(params.get("date_col") or "date"),
            unit_col=str(params.get("unit_col") or "ID"),
            outcome_col=str(params.get("outcome_col") or "value"),
            treated_unit=str(params["treated"]),
            cutoff_date=cutoff,
            donors=[str(d) for d in donors] if donors else None,
            scm_backend=backend,
            post_agg=str(params.get("post_agg") or "mean"),
            min_pre_period=int(params.get("min_pre_period") or 30),
            placebo_every=int(params.get("placebo_every") or 7),
            n_cores=n_cores,
            **jepa_kwargs,
            **ml_kwargs,
        )
        band = res.get("ref_band_event_time")
        treated = res["treated"]
        # Event time k is the k-th post-cutoff period, so the band's x axis
        # is the treated series' own post-cutoff dates. The effect_bands_time
        # columns are placebo quantiles aligned to the common event horizon;
        # they are the interval Qt's time-placebo tab draws.
        bands = None
        if res.get("placebos"):
            try:
                bands = effect_bands_time(res, level=0.95, method="quantile")["bands"]
            except ValueError:
                bands = None
        post = treated.loc[treated.index >= pd.Timestamp(cutoff)]
        if band is None or post.empty:
            out = post.reset_index()
        else:
            span = min(len(post), len(band))
            out = pd.DataFrame(
                {
                    "date": post.index[:span],
                    "effect": post["effect"].to_numpy(dtype=float)[:span],
                    "p10": band["p10"].to_numpy(dtype=float)[:span],
                    "p90": band["p90"].to_numpy(dtype=float)[:span],
                    "p2_5": band["ci_lo"].to_numpy(dtype=float)[:span],
                    "p97_5": band["ci_hi"].to_numpy(dtype=float)[:span],
                }
            )
            if bands is not None:
                # The common event horizon can be shorter than the treated
                # series' post period; pad the tail with NaN rather than
                # failing the whole placebo run.
                for column in ("lower", "upper"):
                    aligned = (
                        bands[column]
                        .reset_index(drop=True)
                        .reindex(range(span))
                        .to_numpy(dtype=float)
                    )
                    out[column] = aligned
        name = "scm_placebo_time.csv"
    else:
        res = placebo_in_space(
            frame,
            date_col=str(params.get("date_col") or "date"),
            unit_col=str(params.get("unit_col") or "ID"),
            outcome_col=str(params.get("outcome_col") or "value"),
            treated_unit=str(params["treated"]),
            cutoff_date=cutoff,
            donors=[str(d) for d in donors] if donors else None,
            scm_backend=backend,
            post_agg=str(params.get("post_agg") or "mean"),
            n_cores=n_cores,
            max_pre_mspe_ratio=float(max_ratio) if max_ratio is not None else None,
            **jepa_kwargs,
            **ml_kwargs,
        )
        band = res["ref_band"][["mean", "p10", "p90", "p2_5", "p97_5"]]
        out = res["treated"].join(band, how="left").reset_index()
        if str(out.columns[0]) != "date":
            out = out.rename(columns={out.columns[0]: "date"})
        # Pivotal inversion around the treated effect: the interval the
        # placebo distribution supports, not the raw placebo quantiles above.
        bands = effect_bands_space(res, level=0.95, method="quantile")
        extra = bands[["lower", "upper"]].reset_index()
        extra = extra.rename(columns={str(extra.columns[0]): "date"})
        out = out.merge(extra, on="date", how="left")
        name = "scm_placebo_space.csv"
    written = _write_beside(path, name, out)
    p_value = res.get("p_value")
    # Abadie's RMSPE-ratio test is arithmetic on the same effects, so it
    # rides on the space run instead of taking a refit of its own.
    rmspe = None
    if place == "space":
        try:
            from normet.causal import rmspe_ratio_test

            test = rmspe_ratio_test(res, cutoff)
            ratio = float(test["treated_ratio"])
            test_p = float(test["p_value"])
            rank = float(test["rank"])
            rmspe = {
                "treated_ratio": ratio if math.isfinite(ratio) else None,
                "p_value": test_p if math.isfinite(test_p) else None,
                "rank": int(rank) if math.isfinite(rank) else None,
                "n_placebos": int(len(test["placebo_ratios"])),
            }
        except Exception:
            rmspe = None
    return {
        "series": _series({"path": written}),
        "path": written,
        "p_value": None if p_value is None or not math.isfinite(float(p_value)) else float(p_value),
        "n_placebos": len(res.get("placebos") or {}),
        "rmspe": rmspe,
    }


def _scm_pre_trend(params: dict[str, Any]) -> dict[str, Any]:
    """The pre-trend verdict of a fitted effect path, at the chosen level.

    Qt's Fit Checks tab runs ``pre_trend_test`` on its own so the analyst can
    move the significance level; the diagnostics reading quotes the engine's
    default. This is the same one-OLS test ``plot_event_study`` accompanies.
    """
    import math

    import pandas as pd

    from normet.causal import pre_trend_test

    frame = _read_table(str(params["path"]))
    date_col = str(params.get("date_col") or "date")
    if date_col not in frame.columns:
        raise KeyError(f"no column {date_col!r} in {params['path']}")
    frame = frame.assign(**{date_col: pd.to_datetime(frame[date_col], errors="coerce")})
    frame = frame.loc[frame[date_col].notna()].set_index(date_col).sort_index()
    out = pre_trend_test(
        {"synthetic": frame},
        str(params["cutoff"]),
        alpha=float(params.get("alpha") or 0.05),
    )

    def finite(value: float) -> float | None:
        number = float(value)
        return number if math.isfinite(number) else None

    return {
        "slope": finite(out.slope),
        "p_value": finite(out.p_slope),
        "drift": finite(out.rmpe_drift),
        "n_pre": int(out.n_periods),
        "verdict": out.verdict,
        "se": finite(out.se_slope),
        "se_type": out.se_type,
        "hac_lags": int(out.hac_lags),
    }


def _scm_honest_did(params: dict[str, Any]) -> dict[str, Any]:
    """The HonestDiD bounds of a fitted effect path (Rambachan–Roth).

    Qt's Fit Checks tab evaluates how strong a parallel-trends violation the
    effect tolerates before zero enters its robust interval. The sensitivity
    grid is written beside the fit for export; the reply carries the points
    the app's curve draws and both breakdown magnitudes.
    """
    import math

    import pandas as pd

    from normet.causal import honest_did_bounds

    path = str(params["path"])
    frame = _read_table(path)
    date_col = str(params.get("date_col") or "date")
    if date_col not in frame.columns:
        raise KeyError(f"no column {date_col!r} in {path}")
    frame = frame.assign(**{date_col: pd.to_datetime(frame[date_col], errors="coerce")})
    frame = frame.loc[frame[date_col].notna()].set_index(date_col).sort_index()
    grid = params.get("m_grid")
    if isinstance(grid, str):
        grid = [part.strip() for part in grid.split(",") if part.strip()]
    if grid is not None:
        grid = [float(value) for value in grid]
    out = honest_did_bounds(
        {"synthetic": frame},
        str(params["cutoff"]),
        method=str(params.get("method") or "relative_magnitude"),
        m_grid=grid,
        ci_level=float(params.get("ci_level") or 0.95),
        se=None if params.get("se") is None else float(params["se"]),
        maxlags=None if params.get("maxlags") is None else int(params["maxlags"]),
        horizon=None if params.get("horizon") is None else int(params["horizon"]),
    )
    written = _write_beside(path, "scm_honest_did.csv", out.table, index=False)

    def finite(value: float) -> float | None:
        number = float(value)
        return number if math.isfinite(number) else None

    points = [
        {
            "M": float(row.M),
            "id_low": float(row.id_low),
            "id_high": float(row.id_high),
            "ci_low": float(row.ci_low),
            "ci_high": float(row.ci_high),
            "contains_zero_id": bool(row.contains_zero_id),
            "contains_zero_ci": bool(row.contains_zero_ci),
        }
        for row in out.table.itertuples()
    ]
    return {
        "path": written,
        "table": _load({"path": written}),
        "points": points,
        "att": finite(out.att),
        "se": finite(out.se),
        "method": out.method,
        "ci_level": float(out.ci_level),
        "breakdown_m": finite(out.breakdown_m),
        "breakdown_m_id": finite(out.breakdown_m_id),
        "reference_scale": finite(out.reference_scale),
        "pre_slope": finite(out.pre_slope),
        "n_pre": int(out.n_pre),
        "n_post": int(out.n_post),
    }


def _scm_staggered(params: dict[str, Any]) -> dict[str, Any]:
    """A staggered design: several treated units, each with its own cutoff.

    Every treated unit gets its own fit, later-treated units may serve as
    donors while still untreated, and the cross-unit permutation test gives
    the pooled p-value and the event-study bands. The summary, the per-unit
    long frames and the pooled event study are written beside the panel; the
    reply carries the summary table, the event points and the pooled
    effect/median.
    """
    import math

    import pandas as pd

    from normet.causal import run_scm_staggered

    path = str(params["path"])
    frame = _read_table(path)
    treated = params.get("treated")
    if isinstance(treated, str):
        treated = [part.strip() for part in treated.split(",") if part.strip()]
    if not isinstance(treated, (list, tuple)) or not treated:
        raise ValueError("name the staggered treated units first")
    treated = [str(unit) for unit in treated]
    cutoffs = params.get("cutoffs")
    if isinstance(cutoffs, str):
        entries = [part.strip() for part in cutoffs.split(",") if part.strip()]
        if entries and all("=" in entry for entry in entries):
            cutoffs = dict(entry.split("=", 1) for entry in entries)
        else:
            cutoffs = entries
    if isinstance(cutoffs, dict):
        cutoffs = {str(k).strip(): str(v).strip() for k, v in cutoffs.items()}
    elif isinstance(cutoffs, (list, tuple)):
        cutoffs = [str(value) for value in cutoffs]
    if not cutoffs:
        raise ValueError("name each treated unit's cutoff first")
    donors = params.get("donors")
    if isinstance(donors, str):
        donors = [part.strip() for part in donors.split(",") if part.strip()]
    backend = str(params.get("backend") or "scm")
    kwargs: dict[str, Any] = {}
    if backend == "jepa":
        met_cols = _scm_met_cols(params)
        if not met_cols:
            raise ValueError("the jepa engine needs the meteorological covariates")
        kwargs["met_cols"] = met_cols
    if backend == "mlscm" and params.get("ml_backend"):
        kwargs["backend"] = str(params["ml_backend"])
    summary = run_scm_staggered(
        frame,
        treated_units=treated,
        cutoff_dates=cutoffs,
        date_col=str(params.get("date_col") or "date"),
        unit_col=str(params.get("unit_col") or "ID"),
        outcome_col=str(params.get("outcome_col") or "value"),
        donors=donors,
        scm_backend=backend,
        post_agg=str(params.get("post_agg") or "mean"),
        include_not_yet_treated=bool(params.get("include_not_yet_treated", False)),
        horizon=None if params.get("horizon") is None else int(params["horizon"]),
        max_permutations=int(params.get("max_permutations") or 2000),
        random_state=(
            int(params["random_state"]) if params.get("random_state") is not None else 7_654_321
        ),
        n_cores=None if params.get("n_cores") is None else int(params["n_cores"]),
        **kwargs,
    )
    events = summary.attrs.get("event_study")
    if not isinstance(events, pd.DataFrame):
        events = pd.DataFrame(columns=["att", "se", "ci_low", "ci_high", "p_value", "n_units"])
    if "event_time" not in events.columns:
        events = events.reset_index()
    frames = summary.attrs.get("unit_effects") or {}
    unit_parts = []
    for unit, syn in frames.items():
        part = syn.reset_index()
        part.insert(0, "unit", unit)
        unit_parts.append(part)
    units_long = pd.concat(unit_parts, ignore_index=True) if unit_parts else pd.DataFrame()
    summary_path = _write_beside(path, "scm_staggered.csv", summary, index=False)
    events_path = _write_beside(path, "scm_staggered_events.csv", events, index=False)
    units_path = _write_beside(path, "scm_staggered_units.csv", units_long, index=False)

    def finite(value: Any) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    pooled_row = summary.loc[summary["unit"] == "mean"]
    median_row = summary.loc[summary["unit"] == "median"]
    points = [
        {
            "event_time": int(row.event_time),
            "att": finite(row.att),
            "ci_low": finite(row.ci_low),
            "ci_high": finite(row.ci_high),
            "p_value": finite(row.p_value),
            "n_units": int(row.n_units),
        }
        for row in events.itertuples()
    ]
    return {
        "path": summary_path,
        "table": _load({"path": summary_path}),
        "events_path": events_path,
        "events_table": _load({"path": events_path}),
        "units_path": units_path,
        "events": points,
        "n_units": len(treated),
        "effect": finite(pooled_row["effect"].iloc[0]) if not pooled_row.empty else None,
        "p_value": finite(pooled_row["p_value"].iloc[0]) if not pooled_row.empty else None,
        "median_effect": finite(median_row["effect"].iloc[0]) if not median_row.empty else None,
    }


def _scm_all(params: dict[str, Any]) -> dict[str, Any]:
    """Every unit fitted in turn as the treated unit: the Qt window's All Units batch.

    Each fit uses every other unit as its donor pool, so the treated unit's
    post-cutoff mean effect can be ranked against the pseudo-effects — the
    pseudo-p reading the Qt All Units tab shows. The long fits are written
    beside the panel for export; the ranked ATT summary is the table the app
    displays (its first rows are the largest |ATT|, which is the ranking).
    """
    import numpy as np
    import pandas as pd

    from normet.causal.batch import scm_all

    path = str(params["path"])
    frame = _read_table(path)
    unit_col = str(params.get("unit_col") or "ID")
    date_col = str(params.get("date_col") or "date")
    cutoff = str(params["cutoff"])
    donors = params.get("donors")
    if isinstance(donors, str):
        donors = [part.strip() for part in donors.split(",") if part.strip()]
    backend = str(params.get("backend") or "scm")
    jepa_kwargs: dict[str, Any] = {}
    if backend == "jepa":
        met_cols = _scm_met_cols(params)
        if not met_cols:
            raise ValueError("the jepa backend needs the panel's meteorological columns")
        jepa_kwargs["met_cols"] = met_cols
    all_units = scm_all(
        frame,
        date_col=date_col,
        unit_col=unit_col,
        outcome_col=str(params.get("outcome_col") or "value"),
        donors=[str(d) for d in donors] if donors else None,
        cutoff_date=cutoff,
        scm_backend=backend,
        n_cores=int(params["n_cores"]) if params.get("n_cores") else None,
        **jepa_kwargs,
        **_scm_ml_kwargs(params),
    )
    long_path = _write_beside(
        path, "scm_all_units.csv", all_units.reset_index(drop=True), index=False
    )
    post = all_units.loc[pd.to_datetime(all_units[date_col]) >= pd.Timestamp(cutoff)]
    att = post.groupby(unit_col)["effect"].mean()
    # Rank by size, not sign: a large negative pseudo-effect is as suspicious
    # as a large positive one. The first rows of the summary are the ranking.
    ranked = att.sort_values(key=np.abs, ascending=False)
    summary = ranked.rename("ATT").reset_index()
    summary_path = _write_beside(path, "scm_all_att.csv", summary, index=False)
    treated = str(params.get("treated") or "")
    labels = [str(u) for u in att.index]
    rank = pseudo_p = None
    in_batch = treated in labels
    if in_batch:
        value = float(att.iloc[labels.index(treated)])
        hits = int((np.abs(att.to_numpy(dtype=float)) >= abs(value)).sum())
        rank = hits
        pseudo_p = hits / len(att) if len(att) else None
    return {
        "path": long_path,
        "summary_path": summary_path,
        "table": _load({"path": summary_path}),
        "pseudo_p": pseudo_p,
        "rank": rank,
        "n_units": int(len(att)),
        "treated_in_batch": in_batch,
    }


def _scm_panel(
    params: dict[str, Any],
) -> tuple[str, Any, str, str, str, list[str], str, str]:
    """The panel, schema and donor pool a synthetic-control check reads.

    An empty donor pool means every non-treated unit, as the page promises.
    """
    import pandas as pd

    path = str(params["path"])
    frame = _read_table(path)
    date_col = str(params.get("date_col") or "date")
    unit_col = str(params.get("unit_col") or "ID")
    outcome_col = str(params.get("outcome_col") or "value")
    treated = str(params.get("treated") or "")
    donors = params.get("donors")
    if isinstance(donors, str):
        donors = [part.strip() for part in donors.split(",") if part.strip()]
    if donors:
        donors = [str(d) for d in donors]
    else:
        donors = [str(u) for u in sorted(pd.unique(frame[unit_col])) if str(u) != treated]
    return (
        path,
        frame,
        date_col,
        unit_col,
        outcome_col,
        donors,
        str(params["cutoff"]),
        str(params.get("backend") or "scm"),
    )


def _scm_conformal(params: dict[str, Any]) -> dict[str, Any]:
    """The ATT of a fitted result with its interval.

    The default reads the fit's CSV and holds the fitted weights: the effect
    path already holds everything the HAC (Newey-West) interval needs, and the
    pre/post split is the cutoff. With ``refit`` the handler instead runs the
    full Chernozhukov-Wüthrich-Zhu variant, re-estimating the synthetic control
    at every candidate null effect; that needs the panel, not the fit's CSV,
    and answers with the same keys plus ``refit: True``.
    """
    import pandas as pd

    if bool(params.get("refit")):
        from normet.causal import conformal_inference

        frame = _read_table(str(params.get("panel") or params["path"]))
        backend = str(params.get("backend") or "ascm")
        donors = params.get("donors")
        if isinstance(donors, str):
            donors = [part.strip() for part in donors.split(",") if part.strip()]
        kwargs = _scm_ml_kwargs(params)
        if backend == "jepa":
            met_cols = _scm_met_cols(params)
            if not met_cols:
                raise ValueError("the jepa backend needs the panel's meteorological columns")
            kwargs["met_cols"] = met_cols
        out = conformal_inference(
            frame,
            date_col=str(params.get("date_col") or "date"),
            unit_col=str(params.get("unit_col") or "ID"),
            outcome_col=str(params.get("outcome_col") or "value"),
            treated_unit=str(params["treated"]),
            cutoff_date=str(params["cutoff"]),
            donors=[str(d) for d in donors] if donors else None,
            scm_backend=backend,
            n_perm=int(params.get("n_perm") or 1000),
            **kwargs,
        )
        return {
            "att": float(out["att"]),
            "low": float(out["low"]),
            "high": float(out["high"]),
            "p_value": float(out["p_value"]),
            "n_post": int(out["n_post"]),
            "n_perm": int(out["n_perm"]),
            "refit": True,
        }

    from normet.causal import conformal_effect_interval

    frame = _read_table(str(params["path"]))
    date_col = str(params.get("date_col") or "date")
    if date_col in frame.columns:
        frame = frame.assign(**{date_col: pd.to_datetime(frame[date_col], errors="coerce")})
        frame = frame.set_index(date_col)
    out = conformal_effect_interval(
        {"synthetic": frame},
        str(params["cutoff"]),
        n_perm=int(params.get("n_perm") or 1000),
    )
    return {
        "att": float(out["att"]),
        "low": float(out["low"]),
        "high": float(out["high"]),
        "p_value": float(out["p_value"]),
        "n_post": int(out["n_post"]),
        "n_perm": int(out["n_perm"]),
        "refit": False,
    }


def _scm_event_study(params: dict[str, Any]) -> dict[str, Any]:
    """The fitted effect path shifted onto event time, as a drawable series.

    ``plot_event_study`` counts periods from the cutoff rather than plotting
    calendar dates, so a slow panel keeps a readable x axis and the picture
    lines up row by row with the placebo-in-time band. The chart only needs
    the numbers, so this answers the same series shape ``_series`` does —
    with the x labels rewritten to event time, which a CSV round trip would
    lose (there is no date column to infer them from).
    """
    import numpy as np
    import pandas as pd

    frame = _read_table(str(params["path"]))
    date_col = str(params.get("date_col") or "date")
    if date_col not in frame.columns:
        raise KeyError(f"no column {date_col!r} in {params['path']}")
    frame = frame.assign(**{date_col: pd.to_datetime(frame[date_col], errors="coerce")})
    frame = frame.loc[frame[date_col].notna()].sort_values(date_col)
    if "effect" not in frame.columns:
        raise KeyError(f"no column 'effect' in {params['path']}")
    cutoff = pd.Timestamp(str(params["cutoff"]))
    post = np.asarray(frame[date_col] >= cutoff, dtype=bool)
    n_pre = int((~post).sum())
    n_post = int(post.sum())
    event_time = np.arange(-n_pre, n_post)
    columns = [c for c in frame.columns if c != date_col]
    path = _write_beside(
        str(params["path"]),
        "scm_event_study.csv",
        frame.assign(event_time=event_time)[["event_time", *columns]],
        index=False,
    )
    arrays: dict[str, list[float | None]] = {}
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        arrays[str(column)] = [None if pd.isna(v) else float(v) for v in values]
    return {
        "path": path,
        "rows": int(len(frame)),
        "shown": int(len(frame)),
        "n_pre": n_pre,
        "n_post": n_post,
        "x": [str(int(t)) for t in event_time],
        "columns": arrays,
    }


def _scm_loo(params: dict[str, Any]) -> dict[str, Any]:
    """Leave-one-donor-out weight drift: the Qt Fit Checks tab's LOO table."""
    from normet.causal import loo_weight_stability

    path, frame, date_col, unit_col, outcome_col, donors, cutoff, _backend = _scm_panel(params)
    if len(donors) < 2:
        raise ValueError("leave-one-donor-out needs at least two donors")
    # Classic SCM only: `loo_weight_stability` forwards extra keywords to
    # `scm()`, which has no `scm_backend` parameter.
    table = loo_weight_stability(
        frame,
        date_col=date_col,
        unit_col=unit_col,
        outcome_col=outcome_col,
        treated_unit=str(params["treated"]),
        cutoff_date=cutoff,
        donors=donors,
    )
    written = _write_beside(path, "scm_loo.csv", table, index=False)
    return {"path": written, "table": _load({"path": written})}


def _scm_uncertainty(params: dict[str, Any]) -> dict[str, Any]:
    """Donor-resampling bands around the effect path: the Qt Uncertainty tab.

    ``method`` is "jackknife" (one refit per donor) or "bootstrap" (B donor
    subsamples). The returned share counts post-cutoff points whose band
    excludes zero, the same reading the Qt banner quotes.
    """
    import numpy as np
    import pandas as pd

    from normet.causal import uncertainty_bands

    path, frame, date_col, unit_col, outcome_col, donors, cutoff, backend = _scm_panel(params)
    jepa_kwargs: dict[str, Any] = {}
    if backend == "jepa":
        met_cols = _scm_met_cols(params)
        if not met_cols:
            raise ValueError("the jepa backend needs the panel's meteorological columns")
        jepa_kwargs["met_cols"] = met_cols
    method = str(params.get("method") or "jackknife")
    out = uncertainty_bands(
        frame,
        date_col=date_col,
        unit_col=unit_col,
        outcome_col=outcome_col,
        treated_unit=str(params["treated"]),
        cutoff_date=cutoff,
        donors=donors,
        scm_backend=backend,
        method=method,
        B=int(params.get("B") or 200),
        n_cores=int(params["n_cores"]) if params.get("n_cores") else None,
        **jepa_kwargs,
        **_scm_ml_kwargs(params),
    )
    treated = out["treated"]
    low = out.get("low")
    high = out.get("high")
    if low is None or high is None or len(low) == 0 or low.isna().all():
        return {
            "series": None,
            "path": None,
            "method": method,
            "att": None,
            "pct_excluded": None,
            "n_post": 0,
        }
    low = pd.Series(np.asarray(low, dtype=float), index=treated.index)
    high = pd.Series(np.asarray(high, dtype=float), index=treated.index)
    frame_out = pd.DataFrame(
        {
            "date": treated.index,
            "effect": treated["effect"].to_numpy(dtype=float),
            "low": low.to_numpy(dtype=float),
            "high": high.to_numpy(dtype=float),
        }
    )
    written = _write_beside(path, f"scm_uncertainty_{method}.csv", frame_out, index=False)
    post = treated.index >= pd.Timestamp(cutoff)
    att = float(treated.loc[post, "effect"].mean())
    pct = float(((low[post] > 0) | (high[post] < 0)).mean() * 100.0)
    return {
        "series": _series({"path": written}),
        "path": written,
        "method": method,
        "att": att,
        "pct_excluded": pct,
        "n_post": int(post.sum()),
    }


def _scm_similarity(params: dict[str, Any]) -> dict[str, Any]:
    """Every unit ranked by similarity to the treated one, pre-cutoff only.

    ``method="embedding"`` embeds the pre-period with Chronos (the Qt
    window's ranking); ``method="jepa"`` ranks donors by their deweathered
    JEPA latent dynamics (:func:`normet.jepa_select_donors`), which needs the
    meteorological columns both for the latent model and the deweathering.
    """
    method = str(params.get("method") or "embedding")
    path, frame, date_col, unit_col, outcome_col, donors, cutoff, _backend = _scm_panel(params)
    if method == "jepa":
        from normet import jepa_select_donors

        met_cols = [str(c) for c in (params.get("met_cols") or [])]
        if not met_cols:
            raise ValueError("the JEPA ranking needs met_cols (the meteorological columns)")
        table = jepa_select_donors(
            frame,
            date_col=date_col,
            unit_col=unit_col,
            outcome_col=outcome_col,
            met_cols=met_cols,
            treated_unit=str(params["treated"]),
            cutoff_date=cutoff,
            donors=donors,
        )
        # The estimator names its unit column "unit"; the reply keeps the
        # panel's own name, so the app's donor list and table agree.
        if unit_col != "unit" and "unit" in table.columns:
            table = table.rename(columns={"unit": unit_col})
        written = _write_beside(path, "scm_donor_similarity_jepa.csv", table, index=False)
        return {
            "path": written,
            "table": _load({"path": written}),
            "units": [str(u) for u in table[unit_col].tolist()],
            "method": method,
        }
    from normet.gui._chronos import donor_similarity

    table = donor_similarity(
        frame,
        date_col,
        unit_col,
        outcome_col,
        str(params["treated"]),
        cutoff,
        device=params.get("device") or None,
    )
    written = _write_beside(path, "scm_donor_similarity.csv", table, index=False)
    return {
        "path": written,
        "table": _load({"path": written}),
        "units": [str(u) for u in table[unit_col].tolist()],
    }


def _scm_donut(params: dict[str, Any]) -> dict[str, Any]:
    """Refit the estimator after excluding donors inside growing radii.

    Each specification drops every donor closer than its radius (0 keeps the
    full pool) and refits, so a counterfactual borrowed from a near neighbour
    shows how much of the effect the spatial scale carries. The reply's
    ``points`` are the per-specification ATTs the card plots against radius.
    """
    from normet import donut_hole_sensitivity
    import pandas as pd

    path, frame, date_col, unit_col, outcome_col, donors, cutoff, backend = _scm_panel(params)
    lat_col = str(params.get("lat_col") or "")
    lon_col = str(params.get("lon_col") or "")
    if not lat_col or not lon_col:
        raise ValueError("the donut-hole refits need the panel's latitude and longitude columns")
    radii = [
        float(r)
        for r in (params.get("radii_km") or params.get("radii") or [0.0, 25.0, 50.0, 100.0])
    ]
    table = donut_hole_sensitivity(
        frame,
        date_col=date_col,
        unit_col=unit_col,
        outcome_col=outcome_col,
        treated_unit=str(params["treated"]),
        cutoff_date=cutoff,
        donors=donors,
        lat_col=lat_col,
        lon_col=lon_col,
        radii_km=radii,
        min_donors=int(params.get("min_donors") or 3),
        scm_backend=backend or "ascm",
        **_scm_ml_kwargs(params),
    )
    written = _write_beside(path, "scm_donut_sensitivity.csv", table, index=False)
    points: list[dict[str, Any]] = []
    for _, row in table.iterrows():
        att = row.get("att")
        points.append(
            {
                "spec": str(row.get("spec", "")),
                "radius_km": float(row.get("radius_km", 0.0)),
                "att": None if att is None or pd.isna(att) else float(att),
                "n_donors": int(row.get("n_donors", 0)),
                "n_dropped": int(row.get("n_dropped", 0)),
            }
        )
    return {
        "path": written,
        "table": _load({"path": written}),
        "points": points,
        "n_specs": int(len(points)),
    }


def _scm_screen(params: dict[str, Any]) -> dict[str, Any]:
    """Screen the donor pool for spatial proximity and sector overlap.

    A donor inside ``min_distance_km`` (the donut), beyond
    ``max_distance_km`` or in an excluded compass sector is dropped with its
    reason, so the fit's pool honours SUTVA before the weights are trusted.
    The reply's ``kept`` list is what "Use as donors" adopts.
    """
    from normet import screen_donors

    path, frame, _date_col, unit_col, _outcome_col, donors, _cutoff, _backend = _scm_panel(params)
    lat_col = str(params.get("lat_col") or "")
    lon_col = str(params.get("lon_col") or "")
    if not lat_col or not lon_col:
        raise ValueError("the donor screen needs the panel's latitude and longitude columns")

    def _km(key: str) -> float | None:
        value = params.get(key)
        return None if value is None else float(value)

    sectors = [str(s) for s in (params.get("exclude_sectors") or [])]
    result = screen_donors(
        frame,
        donors,
        str(params["treated"]),
        unit_col=unit_col,
        lat_col=lat_col,
        lon_col=lon_col,
        min_distance_km=_km("min_distance_km"),
        max_distance_km=_km("max_distance_km"),
        exclude_sectors=sectors or None,
        n_sectors=int(params.get("n_sectors") or 8),
    )
    table = result["summary"].reset_index()
    written = _write_beside(path, "scm_donor_screen.csv", table, index=False)
    return {
        "path": written,
        "table": _load({"path": written}),
        "kept": result["kept_donors"],
        "dropped": result["dropped_donors"],
        "reasons": result["reasons"],
    }


def _panel_prepare(params: dict[str, Any]) -> dict[str, Any]:
    """Densify a ragged panel for the SCM fit.

    The ridge fit needs a dense pre-period, so this coverage-screens the
    donors, resamples onto a regular grid and interpolates the small gaps
    (split at the cutoff by default). The prepared long panel is written
    beside the source and its counts replied for the card.
    """
    from normet import prepare_panel

    path, frame, date_col, unit_col, outcome_col, _donors, cutoff, _backend = _scm_panel(params)
    kwargs: dict[str, Any] = {
        "date_col": date_col,
        "unit_col": unit_col,
        "outcome_col": outcome_col,
        "cutoff_date": cutoff,
        "treated_unit": str(params.get("treated") or "") or None,
        "freq": str(params.get("freq") or "D"),
        "split_interpolation": bool(params.get("split_interpolation", True)),
    }
    for key in ("min_coverage", "date_from", "date_to", "max_donor_ratio", "max_gap"):
        if params.get(key) is not None:
            kwargs[key] = params[key]
    panel = prepare_panel(frame, **kwargs)
    units = int(panel[unit_col].nunique())
    written = _write_beside(path, "scm_prepared_panel.csv", panel, index=False)
    return {
        "path": written,
        "table": _load({"path": written}),
        "units": units,
        "rows_per_unit": int(len(panel) // max(units, 1)),
        "donor_ratio": float(panel.attrs.get("donor_ratio", float("nan"))),
        "n_donors": int(panel.attrs.get("n_donors", 0)),
    }


def _scm_spatial(params: dict[str, Any]) -> dict[str, Any]:
    """Each donor's distance and bearing from the treated unit, and the pool's
    compass coverage — the Qt window's Spatial tab, as a table and a reading."""
    from normet.causal import donor_spatial_summary, spatial_summary

    path, frame, _date_col, unit_col, _outcome_col, donors, _cutoff, _backend = _scm_panel(params)
    lat_col = str(params.get("lat_col") or "")
    lon_col = str(params.get("lon_col") or "")
    if not lat_col or not lon_col:
        raise ValueError("name the panel's latitude and longitude columns first")
    table = donor_spatial_summary(
        frame,
        donors,
        str(params["treated"]),
        unit_col=unit_col,
        lat_col=lat_col,
        lon_col=lon_col,
    )
    summary = spatial_summary(table, n_donors=len(donors))
    written = _write_beside(path, "scm_donor_layout.csv", table.reset_index(), index=False)
    return {"path": written, "table": _load({"path": written}), "summary": summary}


def _region_file_entries(params: dict[str, Any]) -> list[dict[str, Any]]:
    """The source-region files a request names, as ``{name, path, legacy}`` rows.

    The Qt window lists region files in a table so several can be combined;
    the legacy single ``region_file`` parameter is one row that keeps its
    features' own names, exactly as it did before the table existed.
    """
    raw = params.get("region_files")
    entries: list[dict[str, Any]] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                path = str(item.get("path") or "").strip()
                name = str(item.get("name") or "").strip()
            else:
                path = str(item or "").strip()
                name = ""
            if path:
                stem = os.path.splitext(os.path.basename(path))[0]
                entries.append({"name": name or stem, "path": path, "legacy": False})
    if not entries and params.get("region_file"):
        path = str(params["region_file"]).strip()
        stem = os.path.splitext(os.path.basename(path))[0]
        entries.append({"name": stem, "path": path, "legacy": True})
    return entries


def _merged_source_regions(params: dict[str, Any]) -> dict[str, Any] | None:
    """Named regions from every file the request names.

    A table row's single-region file takes the row's name; a multi-region
    file keeps its per-feature names prefixed by the row's name, so two
    loaded files cannot collide (the Qt window's rule). The legacy
    ``region_file`` parameter keeps its features' names unprefixed, so an
    old request's region keys are unchanged. Overlapping polygons are the
    engine's to warn about.
    """
    from normet import load_source_regions

    entries = _region_file_entries(params)
    if not entries:
        return None
    regions: dict[str, Any] = {}
    for entry in entries:
        loaded = load_source_regions(entry["path"])
        if entry["legacy"]:
            regions.update(loaded)
        elif len(loaded) == 1:
            regions[entry["name"]] = next(iter(loaded.values()))
        else:
            for feature, geometry in loaded.items():
                regions[f"{entry['name']}_{feature}"] = geometry
    return regions or None


def _hysplit_physics(params: dict[str, Any], *, horizons: bool = True) -> dict[str, Any]:
    """The Layer-1 physical weighting dials a request names.

    One set is shared by generation, the feature build, the footprint
    matrix and the receptor grid, as the Qt window's single physics form
    is. A dial is passed only when the request names it, so an omission
    keeps the engine's own default (and old tables bit-identical). For a
    null ``fallback_height_m`` the caller deliberately disables the
    fallback height; the engine distinguishes that from an omission.
    """
    out: dict[str, Any] = {}
    if "blh_coupled" in params:
        out["blh_coupled"] = bool(params["blh_coupled"])
    for key in ("blh_factor", "min_blh_m"):
        if params.get(key) is not None:
            out[key] = float(params[key])
    if "fallback_height_m" in params:
        raw = params["fallback_height_m"]
        out["fallback_height_m"] = None if raw is None else float(raw)
    for key in ("decay_hours", "scavenging_coeff"):
        if params.get(key) is not None:
            out[key] = float(params[key])
    if horizons:
        raw_horizons = params.get("horizons_h")
        if isinstance(raw_horizons, list) and raw_horizons:
            pairs: list[tuple[float, float]] = []
            for pair in raw_horizons:
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ValueError("horizons_h wants [start, end] hour pairs")
                pairs.append((float(pair[0]), float(pair[1])))
            out["horizons_h"] = tuple(pairs)
    return out


def _trajectory_features(params: dict[str, Any]) -> dict[str, Any]:
    """Build a receptor-time feature table from HYSPLIT tdump files.

    The Qt trajectory window's Build step: each trajectory collapses to
    distance, path length, inflow bearing, along-path weather and per-region
    residence, one row per receptor timestamp.
    """
    from glob import glob

    from normet import build_trajectory_features

    pattern = str(params.get("tdumps") or "").strip()
    if not pattern:
        raise ValueError("name the tdump files or a glob first")
    paths = sorted(glob(pattern))
    if not paths:
        raise ValueError(f"no tdump files matched {pattern!r}")
    regions = _merged_source_regions(params)
    frame = build_trajectory_features(
        paths,
        source_regions=regions,
        prefix=str(params.get("prefix") or "traj_"),
        physics=bool(params.get("physics")),
        min_hours=float(params["min_hours"]) if params.get("min_hours") else None,
        **_hysplit_physics(params),
    )
    if frame.index.name is None:
        frame.index.name = "date"
    written = _write_beside(paths[0], "trajectory_features.csv", frame)
    return {
        "path": written,
        "table": _load({"path": written}),
        "rows": int(len(frame)),
        "features": int(frame.shape[1]),
    }


def _footprint_matrix(params: dict[str, Any]) -> dict[str, Any]:
    """A time × region footprint matrix from tdump endpoints and regions.

    The Qt trajectory window's Build → footprint step: every endpoint is
    weighted by boundary-layer contact and its residence in each named
    source region, averaged per trajectory release time. The matrix is what
    ``invert_source_footprints`` regresses a target series on.
    """
    from glob import glob

    from normet import build_footprint_matrix, read_trajectory_endpoints

    pattern = str(params.get("tdumps") or "").strip()
    if not pattern:
        raise ValueError("name the tdump files or a glob first")
    paths = sorted(glob(pattern))
    if not paths:
        raise ValueError(f"no tdump files matched {pattern!r}")
    entries = _region_file_entries(params)
    if not entries:
        raise ValueError("name the source-region file first")
    regions = _merged_source_regions(params)
    endpoints = read_trajectory_endpoints(
        paths,
        min_hours=float(params["min_hours"]) if params.get("min_hours") else None,
    )
    matrix = build_footprint_matrix(endpoints, regions, **_hysplit_physics(params, horizons=False))
    written = _write_beside(
        entries[0]["path"], "footprint_matrix.csv", matrix.reset_index(), index=False
    )
    return {
        "path": written,
        "table": _load({"path": written}),
        "times": int(len(matrix)),
        "regions": [str(c) for c in matrix.columns],
    }


def _source_inversion(params: dict[str, Any]) -> dict[str, Any]:
    """One receptor's source intensities, from a time × region footprint matrix.

    The matrix ``_footprint_matrix`` builds (or any table with a date and one
    column per named region) is regressed on the observed series, giving each
    region a unit intensity, its moving-block interval and its share of the
    transported total. The contributions frame -- observed, predicted,
    background and one column per region -- is what the app's chart draws;
    ``window_days`` adds the sliding-window intensities.
    """
    import pandas as pd

    from normet import invert_source_footprints

    matrix_path = str(params.get("footprints") or params.get("matrix") or "").strip()
    if not matrix_path:
        raise ValueError("build the footprint matrix first")
    series_path = str(params.get("series") or "").strip()
    if not series_path:
        raise ValueError("choose the observed series first")
    matrix = _read_table(matrix_path)
    series = _read_table(series_path)
    date_col = str(params.get("date_col") or "date")
    for frame in (matrix, series):
        if date_col in frame.columns:
            frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
    alpha = params.get("alpha")
    if isinstance(alpha, str):
        text = alpha.strip()
        if "," in text:
            alpha = [float(part) for part in text.split(",") if part.strip()]
        elif text and text.lower() != "auto":
            try:
                alpha = float(text)
            except ValueError:
                raise ValueError(
                    f"alpha must be 'auto', one value, or comma-separated candidates, got {text!r}"
                ) from None
        else:
            alpha = "auto"
    if alpha is None:
        alpha = "auto"
    kwargs: dict[str, Any] = {
        "value_col": str(params.get("value_col") or "") or None,
        "date_col": date_col,
        "alpha": alpha,
        "non_negative": bool(params.get("non_negative", True)),
        "n_bootstrap": (
            int(params["n_bootstrap"]) if params.get("n_bootstrap") is not None else 200
        ),
        "seed": int(params["seed"]) if params.get("seed") is not None else 7_654_321,
    }
    region_cols = params.get("region_cols")
    if isinstance(region_cols, str):
        region_cols = [c.strip() for c in region_cols.split(",") if c.strip()]
    if region_cols:
        kwargs["region_cols"] = [str(c) for c in region_cols]
    for key in ("block_length", "window_days", "step_days", "min_window_obs"):
        if params.get(key) is not None:
            kwargs[key] = params[key]

    result = invert_source_footprints(matrix, series, **kwargs)
    regions = result.regions.sort_values("mean_contribution", ascending=False)
    regions_path = _write_beside(series_path, "source_inversion_regions.csv", regions, index=False)
    contributions_path = _write_beside(
        series_path, "source_inversion_contributions.csv", result.contributions
    )
    rolling_path = None
    rolling_table = None
    if result.rolling_beta is not None:
        rolling_path = _write_beside(
            series_path, "source_inversion_rolling_beta.csv", result.rolling_beta
        )
        rolling_table = _load({"path": rolling_path})

    def finite(value: Any) -> float | None:
        number = float(value)
        return number if math.isfinite(number) else None

    top = regions.iloc[0] if len(regions) else None
    summary = {
        "intercept": finite(result.intercept),
        "alpha": finite(result.alpha),
        "r2": finite(result.r2),
        "rmse": finite(result.rmse),
        "n_obs": int(result.n_obs),
        "n_regions": int(len(result.regions)),
        "top_region": None if top is None else str(top["region"]),
        "top_share_of_transport": (None if top is None else finite(top["share_of_transport"])),
        "window_days": params.get("window_days"),
        "step_days": params.get("step_days"),
    }
    folder = os.path.dirname(os.path.abspath(series_path))
    summary_path = os.path.join(folder, "source_inversion_summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return {
        "path": regions_path,
        "table": _load({"path": regions_path}),
        "contributions_path": contributions_path,
        "contributions_table": _load({"path": contributions_path}),
        "rolling_path": rolling_path,
        "rolling_table": rolling_table,
        "series": _series({"path": contributions_path}),
        "summary_path": summary_path,
        "intercept": summary["intercept"],
        "alpha": summary["alpha"],
        "r2": summary["r2"],
        "rmse": summary["rmse"],
        "n_obs": summary["n_obs"],
        "n_regions": summary["n_regions"],
        "top_region": summary["top_region"],
        "top_share": summary["top_share_of_transport"],
        "rolling_rows": 0 if result.rolling_beta is None else int(len(result.rolling_beta)),
    }


def _world_benchmark(params: dict[str, Any]) -> dict[str, Any]:
    """The F1-F6 world-model benchmark, one row per family (or lambda) and method.

    No input table is needed: the harness synthesises each benchmark family
    with a known emission truth and compares the coordinate-fixed baselines
    against the separable latent model (and, on request, the GAM and torch
    variants). The score table and a summary naming each group's best method
    are written to the folder the app names, or the jobs home.
    """
    import pandas as pd

    from normet.utils._config import DEFAULT_SEED
    from normet.world_model.benchmarks import (
        benchmark_interaction_sweep,
        benchmark_world_models,
    )

    methods = params.get("methods")
    if isinstance(methods, str):
        methods = [m.strip() for m in methods.split(",") if m.strip()]
    methods = [
        str(method) for method in (methods or ["raw_linear", "log1p_linear", "separable_wm"])
    ]
    allowed = {
        "raw_linear",
        "log1p_linear",
        "raw_gam",
        "log1p_gam",
        "separable_wm",
        "torch_wm",
    }
    unknown = [method for method in methods if method not in allowed]
    if unknown:
        raise ValueError(f"unknown method(s): {', '.join(unknown)}")
    kwargs: dict[str, Any] = {
        "methods": methods,
        "n_days": int(params.get("n_days") or 45),
        "n_samples": int(params.get("n_samples") or 80),
        "seed": int(params["seed"]) if params.get("seed") is not None else DEFAULT_SEED,
        "normalise_method": str(params.get("normalise_method") or "auto"),
    }
    sweep = bool(params.get("sweep"))
    if sweep:
        lambdas = params.get("lambdas")
        if isinstance(lambdas, str):
            lambdas = [float(value) for value in lambdas.split(",") if value.strip()]
        lambdas = [float(value) for value in (lambdas or [0.0, 0.25, 0.5, 0.75, 1.0])]
        frame = benchmark_interaction_sweep(
            lambdas=lambdas,
            floor_clip_quantile=float(params.get("floor_clip_quantile") or 0.0),
            **kwargs,
        )
        group_col = "interaction_lambda"
    else:
        families = params.get("families")
        if isinstance(families, str):
            families = [value.strip() for value in families.split(",") if value.strip()]
        if families:
            kwargs["families"] = [str(value) for value in families]
        kwargs["noise_sd"] = (
            float(params["noise_sd"]) if params.get("noise_sd") is not None else 1.2
        )
        frame = benchmark_world_models(**kwargs)
        group_col = "family"
    folder = str(params.get("folder") or "").strip() or os.path.join(jobs().home, "world_benchmark")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "world_benchmark.csv")
    frame.to_csv(path, index=False)
    best: list[dict[str, Any]] = []
    for key, group in frame.groupby(group_col):
        row = group.loc[pd.to_numeric(group["nrmse_pct"], errors="coerce").idxmin()]
        best.append(
            {
                "group": str(key),
                "family": str(row["family"]),
                "method": str(row["method"]),
                "nrmse_pct": _finite_json(row["nrmse_pct"]),
                "event_recovery_pct": _finite_json(row["event_recovery_pct"]),
            }
        )
    summary = {
        "sweep": sweep,
        "rows": int(len(frame)),
        "families": [str(value) for value in frame["family"].unique()],
        "methods": methods,
        "n_days": kwargs["n_days"],
        "n_samples": kwargs["n_samples"],
        "seed": kwargs["seed"],
        "best": best,
    }
    summary_path = os.path.join(folder, "world_benchmark_summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return {
        "path": path,
        "table": _load({"path": path}),
        "summary_path": summary_path,
        "rows": int(len(frame)),
        "families": summary["families"],
        "methods": methods,
        "sweep": sweep,
        "best": best,
    }


def _receptor_grid(params: dict[str, Any]) -> dict[str, Any]:
    """A WCWT/WPSCF receptor map from tdump endpoints and one target series.

    The Qt trajectory window's receptor grid: each endpoint is weighted by its
    BLH contact, mapped onto a lat/lon grid and matched to the series at the
    trajectory's arrival time.
    """
    from glob import glob

    from normet import gridded_receptor_model, read_trajectory_endpoints

    pattern = str(params.get("tdumps") or "").strip()
    if not pattern:
        raise ValueError("name the tdump files or a glob first")
    paths = sorted(glob(pattern))
    if not paths:
        raise ValueError(f"no tdump files matched {pattern!r}")
    series_path = str(params["series"])
    endpoints = read_trajectory_endpoints(
        paths,
        min_hours=float(params["min_hours"]) if params.get("min_hours") else None,
    )
    frame = _read_table(series_path)
    grid = gridded_receptor_model(
        endpoints,
        frame,
        method=str(params.get("method") or "wcwt"),
        value_col=str(params.get("value_col") or "") or None,
        date_col=str(params.get("date_col") or "date"),
        grid_res=float(params.get("grid_res") or 0.5),
        min_count=int(params.get("min_count") or 1),
        **_hysplit_physics(params, horizons=False),
    )
    table = grid.to_dataframe()
    written = _write_beside(series_path, f"receptor_grid_{grid.method}.csv", table, index=False)
    # The map is a grid of numbers; the cells a figure needs (their spacing,
    # the receptor to mark, the method and how many trajectories matched)
    # are not in the long table, so a summary sits beside it. The print
    # figure reads it back without the app having to repeat the run's dials.
    summary = {
        "method": grid.method,
        "receptor_lat": float(grid.receptor_lat),
        "receptor_lon": float(grid.receptor_lon),
        "n_matched": int(grid.n_matched_trajectories),
        "grid_res": float(grid.lon_edges[1] - grid.lon_edges[0]),
    }
    summary_path = os.path.splitext(written)[0] + ".json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return {
        "path": written,
        "table": _load({"path": written}),
        "summary_path": summary_path,
        "method": grid.method,
        "n_matched": int(grid.n_matched_trajectories),
        "n_cells": int(len(table)),
        "receptor_lat": float(grid.receptor_lat),
        "receptor_lon": float(grid.receptor_lon),
    }


def _hysplit_met_files(params: dict[str, Any]) -> list[str]:
    """The ARL meteorology files a HYSPLIT card names, as an explicit list.

    The app lets the user point at the GDAS1 cache folder instead of picking
    files one by one; the CONTROL and output files that share the folder are
    skipped so a second run does not hand HYSPLIT its own leftovers.
    """
    from glob import glob

    explicit = params.get("met_files")
    if isinstance(explicit, list) and explicit:
        return [str(p) for p in explicit]
    folder = str(params.get("met_dir") or "").strip()
    if not folder:
        raise ValueError("name the meteorology folder or files")
    folder = os.path.expanduser(folder)
    skip = ("tdump", "CONTROL", "SETUP.CFG", "hysplit_features.csv")
    return sorted(
        path
        for path in glob(os.path.join(folder, "*"))
        if os.path.isfile(path) and not os.path.basename(path).startswith(skip)
    )


def _hysplit_missing(params: dict[str, Any]) -> dict[str, Any]:
    """The GDAS1 weeks a receptor window needs that the cache folder lacks."""
    import pandas as pd

    from normet.io.trajectory import _missing_gdas1_files

    met_files = _hysplit_met_files(params)
    start = pd.Timestamp(str(params["date_from"])) - pd.Timedelta(
        hours=int(params.get("hours_back") or 0)
    )
    end = pd.Timestamp(str(params["date_to"]))
    missing = _missing_gdas1_files(met_files, start, end)
    return {
        "missing": missing,
        "known": missing is not None,
        "have": len(met_files),
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
    }


def _gdas1_fetch(params: dict[str, Any]) -> dict[str, Any]:
    """Download the weekly GDAS1 files covering a range into the cache folder."""
    from normet import fetch_gdas1

    files = fetch_gdas1(
        str(params["date_from"]),
        str(params["date_to"]),
        str(params["cache_dir"]),
        overwrite=bool(params.get("overwrite")),
        on_missing=str(params.get("on_missing") or "warn"),
    )
    return {"files": files, "count": len(files)}


def _back_trajectories(params: dict[str, Any]) -> dict[str, Any]:
    """Run HYSPLIT back-trajectories and return their features.

    The Qt trajectory window's Generate step: for every receptor site and
    timestamp, one ``hyts_std`` run over the named ARL files, then the tdumps
    reduced to the same feature table the Build card produces. Each site gets
    its own subdirectory because tdump names are timestamp-only — a shared
    folder would let one site's files overwrite the previous site's.
    """
    from glob import glob

    import pandas as pd

    from normet import run_back_trajectories
    from normet.io.trajectory import _missing_gdas1_files

    exe = str(params.get("hysplit_exec") or "").strip()
    if not exe:
        raise ValueError("name the hyts_std executable")
    met_files = _hysplit_met_files(params)
    if not met_files:
        raise ValueError("no meteorology files found")
    times = params.get("times")
    if isinstance(times, list) and times:
        stamps = pd.to_datetime([str(t) for t in times])
    else:
        start = pd.Timestamp(str(params["date_from"])).floor("h")
        end = pd.Timestamp(str(params["date_to"])).ceil("h")
        step_h = max(1, int(params.get("step_h") or 1))
        stamps = pd.date_range(start, end, freq=f"{step_h}h")
    if len(stamps) == 0:
        raise ValueError("no receptor times")
    sites = params.get("sites")
    receptors: list[tuple[str, float, float]] = []
    if isinstance(sites, list) and sites:
        for i, site in enumerate(sites):
            receptors.append(
                (str(site.get("site") or f"site_{i + 1}"), float(site["lat"]), float(site["lon"]))
            )
    else:
        receptors.append(
            (str(params.get("site") or "receptor"), float(params["lat"]), float(params["lon"]))
        )
    work_root = str(params.get("work_dir") or "").strip()
    work_root = os.path.expanduser(work_root) if work_root else os.path.join(jobs().home, "hysplit")
    os.makedirs(work_root, exist_ok=True)
    hours_back = int(params.get("hours_back") or 72)
    heights = params.get("heights_m")
    heights_m = [float(h) for h in heights] if isinstance(heights, list) and heights else None
    source_regions = _merged_source_regions(params)
    common: dict[str, Any] = {
        "met_files": met_files,
        "hysplit_exec": exe,
        "height_m": float(params.get("height_m") or 500.0),
        "heights_m": heights_m,
        "hours_back": hours_back,
        "source_regions": source_regions,
        "prefix": str(params.get("prefix") or "traj_"),
        "physics": bool(params.get("physics", True)),
        "min_hours": float(params["min_hours"]) if params.get("min_hours") else None,
        "n_workers": max(1, int(params.get("n_workers") or 1)),
        "timeout": int(params.get("timeout") or 600),
        **_hysplit_physics(params),
    }
    diagnostics = params.get("diagnostics")
    if isinstance(diagnostics, list):
        # An explicit empty list means "no along-path diagnostics": the
        # engine writes SETUP.CFG with none, instead of its built-in set.
        common["diagnostics"] = [str(d) for d in diagnostics]
    frames = []
    for i, (name, lat, lon) in enumerate(receptors):
        safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name) or "site"
        folder = os.path.join(work_root, f"{i:02d}_{safe}")
        frame = run_back_trajectories(stamps, lat, lon, work_dir=folder, **common)
        if frame is not None and not frame.empty:
            frame = frame.copy()
            frame.insert(0, "site", name)
            frames.append(frame)
    if not frames:
        raise ValueError("HYSPLIT wrote no trajectories; check the executable and met files")
    table = pd.concat(frames) if len(frames) > 1 else frames[0]
    written = os.path.join(work_root, "hysplit_features.csv")
    table.to_csv(written)
    tdumps = sorted(glob(os.path.join(work_root, "**", "tdump_*"), recursive=True))
    missing = _missing_gdas1_files(
        met_files,
        pd.Timestamp(stamps.min()) - pd.Timedelta(hours=hours_back),
        pd.Timestamp(stamps.max()),
    )
    return {
        "path": written,
        "table": _load({"path": written}),
        "rows": int(len(table)),
        "features": int(len(table.columns)),
        "sites": len(frames),
        "tdumps": len(tdumps),
        "missing": missing,
    }


def _station_pollutants(params: dict[str, Any]) -> list[str]:
    """The ticked pollutants, in the Qt window's order, defaulting to its three."""
    from normet.io import stations as station_io

    raw = params.get("pollutants")
    if isinstance(raw, str):
        raw = [part.strip() for part in raw.split(",") if part.strip()]
    picked = [str(p) for p in (raw or [])]
    if not picked:
        return [p for p in station_io.POLLUTANTS if p in station_io.DEFAULT_POLLUTANTS]
    ordered = [p for p in station_io.POLLUTANTS if p in picked]
    unknown = [p for p in picked if p not in station_io.POLLUTANTS]
    return ordered + unknown


def _station_list(params: dict[str, Any]) -> dict[str, Any]:
    """The stations one network reports, in the Qt Data Studio's picker columns.

    ``find_stations`` normalises the three providers (six UK networks, EEA,
    OpenAQ) to one table -- ``site, code, site_type, pollutants, n, from,
    to, lat, lon`` -- so the app shows one list and the fetch resolves codes
    off the same file. The table is written under the app's jobs folder so a
    later fetch needs no second network round trip.
    """
    from normet.io import stations as station_io

    provider = str(params.get("provider") or "uk")
    source = params.get("source")
    country = str(params.get("country") or "")
    api_key = params.get("api_key")
    pollutants = _station_pollutants(params)
    frame = station_io.find_stations(
        provider,
        str(source) if source else None,
        country,
        pollutants,
        str(api_key) if api_key else None,
    )
    path = _beside_result(
        os.path.join(jobs().home, "stations"),
        "stations",
        frame,
        {
            "kind": "stations",
            "provider": provider,
            "source": source,
            "country": country,
            "pollutants": pollutants,
        },
    )
    return {
        "path": path,
        "table": _load({"path": path}),
        "rows": int(len(frame)),
        "provider": provider,
        "pollutants": pollutants,
    }


def _station_codes(params: dict[str, Any]) -> list[str]:
    raw = params.get("codes")
    if isinstance(raw, str):
        raw = raw.replace("\n", ",").split(",")
    return [str(code).strip() for code in (raw or []) if str(code).strip()]


def _station_fetch(params: dict[str, Any]) -> dict[str, Any]:
    """Download and merge the chosen stations' measurements with meteorology.

    The station list comes from ``station_list``'s written CSV: the picked
    codes are resolved there (site name, latitude and longitude included),
    one station at a time, and each station's hourly series is outer-joined
    with its own coordinates' meteorology -- Open-Meteo's ERA5 archive by
    default, Copernicus CDS optionally -- exactly as the Qt Data Studio's
    "Fetch & merge" does. The stack is the long-format panel the modelling
    steps expect (``site`` carried per row), sorted by site then date.
    """
    from normet.io import stations as station_io

    provider = str(params.get("provider") or "uk")
    source = params.get("source")
    country = str(params.get("country") or "")
    api_key = params.get("api_key")
    pollutants = _station_pollutants(params)
    stations_path = params.get("stations_path")
    sites: list[dict[str, Any]]
    if stations_path:
        frame = _read_table(str(stations_path))
        codes = _station_codes(params)
        if codes:
            frame = frame.loc[frame["code"].astype(str).isin(codes)]
        frame = frame.drop_duplicates("code")
        sites = frame[["site", "code", "lat", "lon"]].to_dict("records")
    elif params.get("stations"):
        sites = [dict(station) for station in params["stations"]]
    else:
        raise ValueError("give the station list written by `station_list` and its codes")
    if not sites:
        raise ValueError("no station in the list matches the chosen codes")
    met = str(params.get("met") or "openmeteo")
    met_source = station_io.MET_CDS if met == "cds" else station_io.MET_OPEN_METEO
    date_from = str(params["date_from"])
    date_to = str(params["date_to"])
    out = station_io.fetch_stations(
        sites,
        pollutants,
        date_from,
        date_to,
        met_source,
        provider,
        str(source) if source else None,
        country,
        str(api_key) if api_key else None,
    )
    path = _beside_result(
        os.path.join(jobs().home, "stations"),
        "station_data",
        out,
        {
            "kind": "station_data",
            "provider": provider,
            "source": source,
            "country": country,
            "pollutants": pollutants,
            "met": met,
            "from": date_from,
            "to": date_to,
            "stations": [str(s["site"]) for s in sites],
        },
    )
    present = [c for c in out.columns if c in station_io.POLLUTANTS]
    return {
        "path": path,
        "table": _load({"path": path}),
        "rows": int(len(out)),
        "stations": len({str(s["site"]) for s in sites}),
        "pollutants": present,
        "met": met,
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
    if kind in ("interactions", "shapley_interactions"):
        # The Grabisch-Roubens summary `decompose --interactions` writes beside its
        # decomposition; the same table the CLI's shapley-interactions command writes.
        return {"text": readings.shapley_interactions_reading(df)}
    if kind == "events":
        return {"text": readings.events_reading(df)}
    if kind == "cv":
        return {"text": readings.cv_reading(df)}
    if kind in ("scm", "scm_diagnostics"):
        # The fit's diagnostics need the cutoff to split pre- and post-period;
        # without one the reading would compare the wrong halves.
        cutoff = str(params.get("cutoff") or "")
        return {"text": readings.scm_reading(df, cutoff) if cutoff else ""}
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
    if fit is not None and fit.get("backend") != "world_model" and not fit.get("model_config"):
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
    if column == "long-term" and column not in df.columns:
        # The emission decomposition's separated long-term component
        # (date_unix + emi_base), the GUI's Trend (long-term) series. It is a
        # sum of two columns, not one, so the pseudo-column name is resolved
        # here rather than demanded from the table.
        from normet import long_term_series

        series = long_term_series(df).sort_index()
    else:
        if column not in df.columns:
            raise ValueError(f"no column {column!r} in {params['path']}")
        series = pd.to_numeric(df[column], errors="coerce").sort_index()
    if str(params.get("aggregate") or "none") == "monthly":
        if not isinstance(series.index, pd.DatetimeIndex):
            raise ValueError("monthly aggregation needs a datetime index")
        series = series.resample("ME").mean().dropna()
    kwargs: dict[str, Any] = {}
    if params.get("seasonal_period") is not None:
        kwargs["seasonal_period"] = int(params["seasonal_period"])
    if params.get("block_length") is not None:
        kwargs["block_length"] = int(params["block_length"])
    if params.get("n_bootstrap") is not None:
        kwargs["n_bootstrap"] = int(params["n_bootstrap"])
    if params.get("estimator"):
        kwargs["replicate_estimator"] = str(params["estimator"])
    if params.get("bootstrap_scheme"):
        kwargs["bootstrap_scheme"] = str(params["bootstrap_scheme"])
    if params.get("seed") is not None:
        kwargs["seed"] = int(params["seed"])
    result = trend(series, name=column, **kwargs)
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


def _anomaly_scores(params: dict[str, Any]) -> dict[str, Any]:
    """A column's per-timestamp anomaly scores: the Qt Events box's score strip.

    The score is ``normet.anomaly_scores``' on the series the events search
    scored -- the same date-indexed, sorted column -- so a bump on the strip
    and a row in the episodes table are the same stretch of the record.
    ``threshold``, when given, is written as a constant column: the chart's
    cut-off line travels with the file rather than living in the app's spin
    box, so a saved session reopens the strip exactly as it ran. The three
    classical methods only; Chronos's conditional surprise is the events
    job's own path, and its tail probability is not a k-scaled score.
    """
    import pandas as pd

    from normet import anomaly_scores

    path = str(params["path"])
    column = str(params.get("column") or "")
    method = str(params.get("method") or "iqr")
    if method not in ("iqr", "isolation", "stl_residual"):
        raise ValueError(f"the score strip draws the classical methods, not {method!r}")
    frame = _read_table(path)
    date_column = _time_column(frame)
    if date_column is not None:
        work = frame.drop(columns=[date_column])
        work.index = pd.to_datetime(frame[date_column], errors="coerce")
    elif isinstance(frame.index, pd.DatetimeIndex):
        work = frame.copy()
    else:
        raise ValueError("the table has no timestamp column to score")
    if column == "long-term" and column not in work.columns:
        # The score strip can score the separated long-term component too:
        # the episodes the Events box flags on it are the ones drawn there.
        from normet import long_term_series

        work["long-term"] = long_term_series(work).to_numpy()
    if not column or column not in work.columns:
        raise ValueError(f"no column {column!r} in {path}")
    work.index = pd.to_datetime(work.index, errors="coerce")
    work = work.loc[work.index.notna()].sort_index()
    seed = int(params["seed"]) if params.get("seed") is not None else 7_654_321
    scores = anomaly_scores(work, value_col=column, method=method, seed=seed)
    out = pd.DataFrame({"date": scores.index, "score": scores.to_numpy(dtype=float)})
    threshold = None
    if params.get("threshold") is not None:
        threshold = float(params["threshold"])
        out["threshold"] = threshold
    written = _beside_result(
        os.path.join(jobs().home, "anomaly_scores"),
        "anomaly_scores",
        out,
        {
            "kind": "anomaly_scores",
            "source": path,
            "column": column,
            "method": method,
            "seed": seed,
            "threshold": threshold,
        },
    )
    return {
        "path": written,
        "rows": int(len(out)),
        "method": method,
        "column": column,
        "series": _series({"path": written}),
    }


def _trend_breaks(params: dict[str, Any]) -> dict[str, Any]:
    """A segmented trend of one result column: where it changes regime, if it does."""
    import pandas as pd

    from normet import detect_trend_breaks
    from normet.agent.readings import trend_breaks_reading

    df = pd.read_csv(str(params["path"]), index_col=0, parse_dates=True)
    column = str(params.get("column", "normalised"))
    if column == "long-term" and column not in df.columns:
        from normet import long_term_series

        series = long_term_series(df).sort_index()
    else:
        if column not in df.columns:
            raise ValueError(f"no column {column!r} in {params['path']}")
        series = pd.to_numeric(df[column], errors="coerce").sort_index()
    result = detect_trend_breaks(
        series,
        name=column,
        max_segments=int(params.get("max_segments", 2)),
        n_bootstrap=int(params.get("n_bootstrap", 500)),
        seed=int(params.get("seed", 7_654_321)),
        alpha=float(params.get("alpha", 0.05)),
    )
    segments = []
    for start, end, seg in zip(result.starts, result.ends, result.segments, strict=True):
        segments.append(
            {
                "start": "" if start is None else str(start),
                "end": "" if end is None else str(end),
                "n": int(seg.n),
                "slope": float(seg.slope),
                "slope_per_year": (
                    None if seg.slope_per_year is None else float(seg.slope_per_year)
                ),
                "ci_low": float(seg.ci_low),
                "ci_high": float(seg.ci_high),
            }
        )
    return {
        "text": trend_breaks_reading(result, column),
        "n_segments": int(result.n_segments),
        "p_value": None if result.p_value is None else float(result.p_value),
        "significant": bool(result.significant),
        "best_break": "" if result.best_break is None else str(result.best_break),
        "segments": segments,
    }


def _met_features(params: dict[str, Any]) -> dict[str, Any]:
    """The working table with the physics and memory features the met columns allow.

    Written as a table of its own beside the source, like an attach, so every later
    step reads a file whose provenance is on disk.
    """
    from normet.utils.featureeng import add_met_physics_features

    path = str(params["path"])
    frame = _read_table(path)
    before = [str(c) for c in frame.columns]
    extra_kw: dict[str, Any] = {}
    if params.get("include_stability"):
        extra_kw["include_stability"] = True
    if params.get("upper_temp_col"):
        extra_kw["upper_temp_col"] = str(params["upper_temp_col"])
    if params.get("upper_height_m") is not None:
        extra_kw["upper_height_m"] = float(params["upper_height_m"])
    if params.get("net_lw_col"):
        extra_kw["net_lw_col"] = str(params["net_lw_col"])
    if params.get("heating_base_c") is not None:
        extra_kw["heating_base_c"] = float(params["heating_base_c"])
    if params.get("cooling_base_c") is not None:
        extra_kw["cooling_base_c"] = float(params["cooling_base_c"])
    enriched = add_met_physics_features(
        frame,
        include_memory=bool(params.get("include_memory")),
        residence_tau_hours=float(params.get("residence_tau_hours", 12.0)),
        group_col=(str(params["group_col"]) if params.get("group_col") else None),
        temp_unit=str(params.get("temp_unit") or "auto"),
        **extra_kw,
    )
    added = [str(c) for c in enriched.columns if str(c) not in before]
    stem = os.path.splitext(os.path.basename(path))[0]
    out = _beside_result(
        os.path.join(jobs().home, "features"),
        stem,
        enriched,
        {
            "source": os.path.abspath(path),
            "added": added,
            "include_memory": bool(params.get("include_memory")),
            "include_stability": bool(params.get("include_stability")),
            "residence_tau_hours": float(params.get("residence_tau_hours", 12.0)),
            "rows": int(len(enriched)),
        },
    )
    return {
        "path": out,
        "source": path,
        "rows": int(len(enriched)),
        "added": added,
    }


def _multiscale(params: dict[str, Any]) -> dict[str, Any]:
    """The fast/meso/slow rolling family and their differences against Y_inf."""
    import pandas as pd

    from normet.gui._multiscale import compute_multiscale

    run = _load_run(str(params["run"]))
    config = dict(run.metadata.get("config") or {})
    covariates = [
        str(c) for c in (params.get("covariates") or _split_list(config.get("covariates")))
    ]
    covariates = [c for c in covariates if c in run.df_prep.columns]
    if not covariates:
        raise ValueError("the run archive names no covariates present in its prepared table")
    result = pd.read_csv(str(params["result"]), index_col=0, parse_dates=True)
    column = str(params.get("normalised_col", "normalised"))
    if column not in result.columns and "value" in result.columns:
        column = "value"
    if column not in result.columns:
        raise ValueError(f"the result table has no {column!r} column to use as Y_inf")
    y_inf = pd.to_numeric(result[column], errors="coerce").dropna()
    variables = params.get("variables") or None
    bands = compute_multiscale(
        df_prep=run.df_prep,
        model=run.model,
        covariates=covariates,
        variables_resample=([str(v) for v in variables] if variables else None),
        y_inf=y_inf,
        fast_days=int(params.get("fast_days", 14)),
        meso_days=int(params.get("meso_days", 90)),
        slow_days=int(params.get("slow_days", 365)),
        n_samples=int(params.get("n_samples", 100)),
        n_cores=1,
        seed=int(params.get("seed", 7_654_321)),
    )
    drawn = pd.DataFrame(
        {
            key: bands[key]
            for key in ("Y_fast", "Y_meso", "Y_slow", "Y_inf", "D_fast", "D_meso", "D_slow")
            if bands.get(key) is not None
        }
    ).sort_index()
    drawn.index.name = "date"
    frame = drawn.reset_index()
    path = _write_beside(str(params["result"]), "multiscale.csv", frame)
    sigmas = {
        key: float(bands[key].std())
        for key in ("D_fast", "D_meso", "D_slow")
        if bands.get(key) is not None
    }
    dominant = max(sigmas, key=lambda key: sigmas[key]) if sigmas else None
    return {
        "path": path,
        "series": _series({"path": path}),
        "bands": [{"key": key, "sigma": value} for key, value in sigmas.items()],
        "dominant": dominant,
        "fast_days": int(bands["fast_days"]),
        "meso_days": int(bands["meso_days"]),
        "slow_days": int(bands["slow_days"]),
        "notes": [str(note) for note in bands.get("notes") or []],
    }


def _diagnose(params: dict[str, Any]) -> dict[str, Any]:
    """The separability certificate of a normalised series, as text and numbers."""
    import pandas as pd

    from normet import diagnose_normalisation
    from normet.agent.readings import separability_report

    run = _load_run(str(params["run"]))
    result = pd.read_csv(str(params["result"]), index_col=0, parse_dates=True)
    met_cols = [str(c) for c in (params.get("met_cols") or [])]
    diag = diagnose_normalisation(
        result,
        run.df_prep,
        met_cols=met_cols or None,
        normalised_col=str(params.get("normalised_col", "normalised")),
        observed_col=str(params.get("observed_col", "observed")),
        model=run.model,
        nonlinear_wrf=not bool(params.get("no_nonlinear")),
        audit_mediation=bool(params.get("audit_mediation", True)),
        audit_eiv=bool(params.get("audit_eiv", True)),
        temp_col=(str(params["temp_col"]) if params.get("temp_col") else None),
        seed=int(params.get("seed", 7_654_321)),
    )
    summary = diag.summary()

    def _clean_dict(d: dict[str, Any] | None) -> dict[str, Any] | None:
        if not isinstance(d, dict):
            return None
        return {k: (_finite_json(v) if isinstance(v, float) else v) for k, v in d.items()}

    return {
        "text": separability_report(diag, str(params.get("language") or "en")),
        "summary": [
            {"metric": str(row["metric"]), "value": str(row["value"])}
            for _, row in summary.iterrows()
        ],
        "wrf_linear": float(diag.wrf_linear),
        "wrf_nonlinear": None if diag.wrf_nonlinear is None else float(diag.wrf_nonlinear),
        "thermal_mediation": _clean_dict(getattr(diag, "thermal_mediation", None)),
        "diurnal_eiv": _clean_dict(getattr(diag, "diurnal_eiv", None)),
        "warnings": [str(w) for w in diag.warnings],
    }


def _audit_mediation(params: dict[str, Any]) -> dict[str, Any]:
    """RKD/HDD/RDD thermal mediation audit (T -> E -> Y over-adjustment risk)."""
    from normet import audit_thermal_mediation

    path = str(params["path"])
    frame = _read_table(path)
    target = str(params["target"])
    temp_col = str(params.get("temp_col") or "t2m")
    disp = _split_list(params.get("dispersion_vars")) or None
    switch_dates = _split_list(params.get("switch_dates")) or None
    res = audit_thermal_mediation(
        frame,
        target=target,
        temp_col=temp_col,
        dispersion_vars=disp,
        heating_base_c=(
            float(params["heating_base_c"]) if params.get("heating_base_c") is not None else None
        ),
        include_warm_kink=bool(params.get("include_warm_kink")),
        cooling_base_c=float(params.get("cooling_base_c", 24.0)),
        smooth_degree=int(params.get("smooth_degree", 1)),
        log_transform=bool(params.get("log_transform", True)),
        switch_dates=switch_dates,
        rdd_window_days=float(params.get("rdd_window_days", 14.0)),
    )
    data = {k: (_finite_json(v) if isinstance(v, float) else v) for k, v in res.to_dict().items()}
    return {
        "text": res.summary(),
        "risk": res.over_adjustment_risk,
        "heating_base_c": _finite_json(res.heating_base_c),
        "heating_kink_p_value": _finite_json(res.heating_kink_p_value),
        "hdd_variance_share": _finite_json(res.hdd_variance_share),
        "warnings": [str(w) for w in res.warnings],
        "data": data,
    }


def _audit_eiv(params: dict[str, Any]) -> dict[str, Any]:
    """Diurnal well-mixed layer EIV leakage audit (afternoon CBL vs. nocturnal SBL)."""
    import pandas as pd

    from normet import audit_diurnal_eiv

    result_path = str(params["result"])
    df_norm = pd.read_csv(result_path, index_col=0, parse_dates=True)
    met_path = params.get("met_path")
    df_met = _read_table(str(met_path)) if met_path else None
    proxies = _split_list(params.get("stability_proxy_cols")) or None
    res = audit_diurnal_eiv(
        df_norm,
        df_met,
        normalised_col=str(params.get("normalised_col") or "normalised"),
        observed_col=str(params.get("observed_col") or "observed"),
        stability_proxy_cols=proxies,
        blh_col=str(params.get("blh_col") or "blh"),
        ws_col=str(params.get("ws_col") or "ws"),
        temp_col=str(params.get("temp_col") or "t2m"),
    )
    data = {k: (_finite_json(v) if isinstance(v, float) else v) for k, v in res.to_dict().items()}
    return {
        "text": res.summary(),
        "severity": res.severity,
        "trend_day_anchor_per_year": _finite_json(res.trend_day_anchor_per_year),
        "trend_night_per_year": _finite_json(res.trend_night_per_year),
        "night_proxy_leakage_r2": _finite_json(res.night_proxy_leakage_r2),
        "day_proxy_leakage_r2": _finite_json(res.day_proxy_leakage_r2),
        "warnings": [str(w) for w in res.warnings],
        "data": data,
    }


def _calibrate_met(params: dict[str, Any]) -> dict[str, Any]:
    """External-validation Regression Calibration for noisy reanalysis covariates."""
    from normet import calibrate_met_errors

    path = str(params["path"])
    frame = _read_table(path)
    ref_path = params.get("reference_path")
    ref_df = _read_table(str(ref_path)) if ref_path else None
    cond_cols = _split_list(params.get("conditioning_cols")) or None
    res = calibrate_met_errors(
        frame,
        met_col=str(params.get("met_col") or "blh"),
        reference_col=(str(params["reference_col"]) if params.get("reference_col") else None),
        reference_df=ref_df,
        conditioning_cols=cond_cols,
        log_positive=bool(params.get("log_positive", True)),
        model_type=str(params.get("model_type") or "ridge"),
        output_col=(str(params["output_col"]) if params.get("output_col") else None),
        replace=bool(params.get("replace", False)),
    )
    stem = os.path.splitext(os.path.basename(path))[0]
    out = _beside_result(
        os.path.join(jobs().home, "calibrated"),
        stem,
        res.df,
        {
            "source": os.path.abspath(path),
            "met_col": res.met_col,
            "reference_col": res.reference_col,
            "output_col": res.output_col,
            "rows": int(len(res.df)),
        },
    )
    data = {k: (_finite_json(v) if isinstance(v, float) else v) for k, v in res.to_dict().items()}
    return {
        "path": out,
        "source": path,
        "output_col": res.output_col,
        "rows": int(len(res.df)),
        "text": res.summary(),
        "warnings": [str(w) for w in res.warnings],
        "data": data,
    }


def _fuse_blh(params: dict[str, Any]) -> dict[str, Any]:
    """Zero-sonde latent BLH RTS Kalman fusion using BLH-independent stability proxies."""
    from normet import fuse_latent_blh

    path = str(params["path"])
    frame = _read_table(path)
    proxies = _split_list(params.get("proxy_cols")) or None
    night_ratio = (
        float(params["night_noise_ratio"]) if params.get("night_noise_ratio") is not None else None
    )
    res = fuse_latent_blh(
        frame,
        blh_col=str(params.get("blh_col") or "blh"),
        proxy_cols=proxies,
        ws_col=str(params.get("ws_col") or "ws"),
        temp_col=str(params.get("temp_col") or "t2m"),
        model_type=str(params.get("model_type") or "ridge"),
        kalman_tau_hours=float(params.get("kalman_tau_hours", 4.0)),
        day_noise_fraction=float(params.get("day_noise_fraction", 0.15)),
        night_noise_ratio=night_ratio,
        output_col=(str(params["output_col"]) if params.get("output_col") else None),
        replace=bool(params.get("replace", False)),
    )
    stem = os.path.splitext(os.path.basename(path))[0]
    out = _beside_result(
        os.path.join(jobs().home, "fused_blh"),
        stem,
        res.df,
        {
            "source": os.path.abspath(path),
            "blh_col": res.blh_col,
            "output_col": res.output_col,
            "rows": int(len(res.df)),
        },
    )
    data = {k: (_finite_json(v) if isinstance(v, float) else v) for k, v in res.to_dict().items()}
    return {
        "path": out,
        "source": path,
        "output_col": res.output_col,
        "rows": int(len(res.df)),
        "text": res.summary(),
        "warnings": [str(w) for w in res.warnings],
        "data": data,
    }


def _split_list(value: Any) -> list[str]:
    """A config's covariates, however the run recorded them."""
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple)):
        return [str(part) for part in value]
    return []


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


def _write_beside(run_path: str, name: str, frame: Any, *, index: bool = True) -> str:
    folder = os.path.dirname(os.path.abspath(run_path))
    path = os.path.join(folder, name)
    frame.to_csv(path, index=index)
    return path


def _finite_json(value: Any) -> float | None:
    """A JSON-safe float: NaN and infinities become null."""
    number = float(value)
    return number if math.isfinite(number) else None


def _world_rollout(params: dict[str, Any]) -> dict[str, Any]:
    """A what-if window on a saved separable world model.

    The model is the archive ``world-model --model-out`` writes; the window's
    actual weather (or a whole ``scenario`` table) enters through the learnt
    action head. The actual/counterfactual/difference frames are written wide
    beside the record, one block of ``<species>_actual`` / ``_counterfactual``
    / ``_difference`` (and ``_p10``/``_p90`` when draws were made), so the
    app's series chart draws them; the reply carries the window, the primary
    species' mean difference and the model's separability certificate.
    """
    import math

    import pandas as pd

    from normet.world_model.latent_wm import SeparableWorldModel

    model_path = str(params.get("model") or "")
    if not model_path:
        raise ValueError("name the saved world model first")
    path = str(params.get("path") or "")
    if not path:
        raise ValueError("name the record table first")
    start = params.get("start")
    end = params.get("end")
    if not start or not end:
        raise ValueError("name the rollout window's start and end")

    def shift_spec(col: str, value: Any) -> float | tuple[str, float]:
        if isinstance(value, (list, tuple)) and len(value) == 2:
            op = str(value[0])
            if op not in {"*", "+"}:
                raise ValueError(f"unsupported met shift op {op!r} for {col!r}")
            return op, float(value[1])
        text = str(value).strip()
        if text[:1] in {"*", "+"}:
            return text[0], float(text[1:])
        return float(text)

    def shift_map(raw: Any) -> dict[str, Any] | None:
        if raw is None or raw == "":
            return None
        if isinstance(raw, str):
            out: dict[str, Any] = {}
            for entry in (part.strip() for part in raw.split(",")):
                if not entry:
                    continue
                if "=" not in entry:
                    raise ValueError(f"met shift expects COL=+VAL or COL=*VAL, got {entry!r}")
                col, rhs = (part.strip() for part in entry.split("=", 1))
                out[col] = shift_spec(col, rhs)
            return out or None
        if isinstance(raw, dict):
            return {str(col): shift_spec(str(col), value) for col, value in raw.items()}
        raise ValueError("met shifts must be a mapping or a 'col=value' string")

    def scale_map(raw: Any) -> dict[str, float] | None:
        if raw is None or raw == "":
            return None
        if isinstance(raw, str):
            out: dict[str, float] = {}
            for entry in (part.strip() for part in raw.split(",")):
                if not entry:
                    continue
                if "=" not in entry:
                    raise ValueError(f"species scale expects SPECIES=FACTOR, got {entry!r}")
                species, factor = (part.strip() for part in entry.split("=", 1))
                out[species] = float(factor)
            return out or None
        if isinstance(raw, dict):
            return {str(k): float(v) for k, v in raw.items()}
        raise ValueError("species scale must be a mapping or a 'species=factor' string")

    frame = _read_table(path)
    scenario = None
    if params.get("scenario"):
        scenario = _read_table(str(params["scenario"]))
        if not isinstance(scenario.index, pd.DatetimeIndex):
            date_col = "date" if "date" in scenario.columns else scenario.columns[0]
            scenario = scenario.set_index(pd.to_datetime(scenario[date_col]))
    model = SeparableWorldModel.load(model_path)
    rollout = model.counterfactual_rollout(
        frame,
        start=str(start),
        end=str(end),
        weather_scenario=scenario,
        met_shifts=shift_map(params.get("met_shifts")),
        disturbance_scale=float(params.get("disturbance_scale") or 1.0),
        species_scale=scale_map(params.get("species_scale")),
        ar_carryover=bool(params.get("ar_carryover", True)),
        n_boot=int(params.get("n_boot") or 0),
        block_hours=int(params.get("block_hours") or 24),
        seed=None if params.get("seed") is None else int(params["seed"]),
    )
    wide = rollout.actual.rename(columns=lambda column: f"{column}_actual")
    for species in rollout.species:
        wide[f"{species}_counterfactual"] = rollout.counterfactual[species]
        wide[f"{species}_difference"] = rollout.difference[species]
        if rollout.counterfactual_p10 is not None and rollout.counterfactual_p90 is not None:
            wide[f"{species}_p10"] = rollout.counterfactual_p10[species]
            wide[f"{species}_p90"] = rollout.counterfactual_p90[species]
    written = _write_beside(
        path, "world_rollout.csv", wide.rename_axis("date").reset_index(), index=False
    )

    def finite(value: float) -> float | None:
        number = float(value)
        return number if math.isfinite(number) else None

    metrics: dict[str, Any] = {"n_steps": int(rollout.summary_metrics["n_steps"])}
    metrics["primary_species"] = str(rollout.summary_metrics["primary_species"])
    for key, value in rollout.summary_metrics.items():
        if key not in metrics:
            metrics[key] = finite(float(value))
    certificate = {
        key: finite(float(value))
        for key, value in rollout.separability_certificate.items()
        if key != "reliable"
    }
    certificate["reliable"] = bool(rollout.separability_certificate.get("reliable", False))
    summary_path = os.path.join(
        os.path.dirname(os.path.abspath(path)), "world_rollout_summary.json"
    )
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "species": list(rollout.species),
                "start": pd.Timestamp(rollout.start).isoformat(),
                "end": pd.Timestamp(rollout.end).isoformat(),
                "summary_metrics": metrics,
                "separability_certificate": certificate,
            },
            handle,
            indent=2,
        )
        handle.write("\n")

    return {
        "path": written,
        "summary_path": summary_path,
        "table": _load({"path": written}),
        "series": _series({"path": written}),
        "species": list(rollout.species),
        "n_steps": int(metrics["n_steps"]),
        "start": pd.Timestamp(rollout.start).isoformat(),
        "end": pd.Timestamp(rollout.end).isoformat(),
        "primary_species": metrics["primary_species"],
        "mean_actual": metrics["mean_actual"],
        "mean_counterfactual": metrics["mean_counterfactual"],
        "mean_diff": metrics["mean_diff"],
        "pct_change": metrics["pct_change"],
        "peak_actual": metrics["peak_actual"],
        "peak_counterfactual": metrics["peak_counterfactual"],
        "certificate": certificate,
    }


def _rolling(params: dict[str, Any]) -> dict[str, Any]:
    """Rolling-window normalisation of a run archive, as a charted series."""
    from normet import rolling

    run = _load_run(str(params["run"]))
    # A prepared table calls the target ``value``. A world model archived by
    # do-all holds the record as it was read, under the pollutant's own name.
    species = getattr(run.model, "_species", None)
    target = "value"
    if species and "value" not in run.df_prep.columns:
        target = species[0]
    kwargs: dict[str, Any] = {}
    if params.get("seed") is not None:
        kwargs["seed"] = int(params["seed"])
    if params.get("n_cores") is not None:
        kwargs["n_cores"] = int(params["n_cores"])
    frame = rolling(
        run.df_prep,
        run.model,
        target=target,
        window_days=int(params.get("window_days", 14)),
        rolling_every=int(params.get("step_days", 7)),
        n_samples=int(params.get("n_samples", 100)),
        # The mean over the windows covering each time step: what the app charts.
        include_summary=True,
        **kwargs,
    )
    path = _write_beside(str(params["run"]), "rolling.csv", frame)
    return {"path": path, "series": _series({"path": path})}


def _pdp(params: dict[str, Any]) -> dict[str, Any]:
    """Partial dependence or ALE of the run's model on its own variables.

    ALE (``kind: "ale"``) integrates local finite differences within
    empirical quantile bins, so correlated covariates are evaluated
    on-manifold rather than extrapolated. Its table names the curve ``ale``
    and has no spread column, so the reply maps it onto the chart's
    ``pdp_mean``/``pdp_std`` shape with a zero-height band; the file written
    beside the run keeps the engine's own columns.
    """
    kind = str(params.get("kind") or "pdp")
    if kind not in ("pdp", "ale"):
        raise ValueError(f"kind must be 'pdp' or 'ale', got {kind!r}")
    from normet import ale, pdp

    run = _load_run(str(params["run"]))
    variables = [str(v) for v in (params.get("vars") or []) if str(v) in run.df_prep.columns]
    if kind == "ale":
        frame = ale(
            run.df_prep,
            run.model,
            var_list=variables or None,
            n_cores=1,
            n_bins=int(params.get("bins") or 20),
        )
    else:
        frame = pdp(
            run.df_prep,
            run.model,
            var_list=variables or None,
            n_cores=1,
            grid_points=int(params.get("grid_points", 50)),
        )
    path = _write_beside(str(params["run"]), f"{kind}.csv", frame)
    chart = frame
    if kind == "ale":
        chart = frame.rename(columns={"ale": "pdp_mean"})
        if "pdp_std" not in chart.columns:
            chart = chart.assign(pdp_std=0.0)
    return {
        "path": path,
        "series": _series({"path": path}),
        "curves": _curves(chart),
        "kind": kind,
    }


def _chronos_input(
    params: dict[str, Any], command: str, *, default_model: str | None = None
) -> tuple[Any, str, list[str], Any]:
    """The working table as Chronos takes it, and the estimator its pages name.

    The foundation API has no fitted archive: the display settings (device,
    window lengths, an optional saved checkpoint) describe the model, and the
    target and met-vars describe the frame. Missing timestamps are inserted
    as NaN so the regular-index contract holds, exactly as the CLI's chronos
    commands do.
    """
    import pandas as pd

    from normet.foundation import DEFAULT_MODEL, Chronos2Estimator, to_regular_index

    path = str(params["path"])
    target = str(params.get("target") or "").strip()
    if not target:
        raise ValueError(f"{command} needs a target column (target)")
    met = params.get("met_vars")
    if isinstance(met, str):
        met = [c.strip() for c in met.split(",") if c.strip()]
    met = [str(c) for c in (met or [])]
    df = _read_table(path)
    date_col = str(params.get("date_col") or "").strip()
    if not date_col or date_col not in df.columns:
        date_col = _time_column(df) or ""
    if not date_col:
        raise ValueError(f"{path} has no timestamp column; pass date_col")
    stamps = pd.to_datetime(df[date_col], errors="coerce")
    work = df.drop(columns=[date_col]).set_index(pd.DatetimeIndex(stamps)).sort_index()
    selected = list(dict.fromkeys([target, *met]))
    missing = [c for c in selected if c not in work.columns]
    if missing:
        raise ValueError(f"missing column(s): {', '.join(missing)}")
    work = to_regular_index(work[selected])
    device = params.get("device") or None
    model_path = params.get("model_path")
    context_length = params.get("context_length")
    prediction_length = params.get("prediction_length")
    if model_path:
        estimator = Chronos2Estimator.load(str(model_path), device=device)
        if met:
            estimator.met_covariates = met
        if context_length is not None:
            estimator.context_length = int(context_length)
        if prediction_length is not None:
            estimator.prediction_length = int(prediction_length)
    else:
        estimator = Chronos2Estimator(
            model_name=str(params.get("model_name") or default_model or DEFAULT_MODEL),
            met_covariates=met or None,
            device=device,
            context_length=int(context_length) if context_length else 2048,
            prediction_length=int(prediction_length) if prediction_length else 168,
        )
    estimator._load_pipeline()
    return work, target, met, estimator


def _chronos_range(value: Any, default: tuple[float, ...], name: str) -> tuple[float, ...]:
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    if isinstance(value, str):
        parts = [part for part in value.split(",") if part.strip()]
    else:
        parts = list(value)
    if len(parts) != len(default):
        raise ValueError(f"{name} needs {len(default)} values, got {value!r}")
    return tuple(float(part) for part in parts)


def _chronos_layers(value: Any) -> str | int | list[int]:
    if value is None or str(value).strip().lower() in {"", "all"}:
        return "all"
    text = str(value).strip()
    if "," in text:
        return [int(part) for part in text.split(",") if part.strip()]
    return int(text)


def _chronos_pdp(params: dict[str, Any]) -> dict[str, Any]:
    """Future-only in-context partial dependence from the live Chronos model.

    No run archive: the forecast model itself is the function under study.
    The grid is each covariate's own quantile range at a few evenly spaced
    forecast origins, with the historical context held fixed; the reply's
    curves are the median response and its lower/upper quantile envelope.
    """
    work, target, _met, estimator = _chronos_input(params, "chronos-pdp")
    experiment = params.get("vars")
    if isinstance(experiment, str):
        experiment = [c.strip() for c in experiment.split(",") if c.strip()]
    past_only = params.get("past_only")
    if isinstance(past_only, str):
        past_only = [c.strip() for c in past_only.split(",") if c.strip()]
    horizon = params.get("horizon")
    frame = estimator.pdp(
        work,
        target,
        var_list=[str(c) for c in (experiment or [])] or None,
        grid_points=int(params.get("grid_points") or 25),
        quantile_range=_chronos_range(params.get("quantile_range"), (0.01, 0.99), "quantile_range"),
        n_anchors=int(params.get("n_anchors") or 8),
        horizon=int(horizon) if horizon is not None else None,
        quantiles=_chronos_range(params.get("quantiles"), (0.1, 0.5, 0.9), "quantiles"),
        past_only_covariates=[str(c) for c in (past_only or [])] or None,
    )
    path = _write_beside(str(params["path"]), "chronos_pdp.csv", frame, index=False)
    return {
        "path": path,
        "table": _load({"path": path}),
        "curves": _curves(frame),
        "series": _series({"path": path}),
        "rows": int(len(frame)),
        "variables": [str(name) for name in frame["variable"].unique()] if len(frame) else [],
        "grid_points": int(params.get("grid_points") or 25),
        "n_anchors": int(params.get("n_anchors") or 8),
        "horizon": int(horizon) if horizon is not None else None,
    }


def _chronos_attention(params: dict[str, Any]) -> dict[str, Any]:
    """White-box group and temporal attention weights of the live model.

    One forward pass asks the encoder where the target's forecast patches
    look: how its share splits between the target itself, past-only and
    known-future covariates, and which context patches carry the history.
    The files stay on disk as the audit trail; the reply carries the same
    tables for the app's charts.
    """
    import json

    from normet.foundation import FINETUNE_MODEL

    # Attention is a white-box Chronos-2 diagnostic, so the card's built-in
    # checkpoint stays Chronos-2 even though de-weathering now defaults to
    # Chronos-3-small; a saved Chronos-3 folder raises the estimator's clear
    # error rather than silently returning nothing.
    work, target, met, estimator = _chronos_input(
        params, "chronos-attention", default_model=FINETUNE_MODEL
    )
    horizon = params.get("horizon")
    anchor = str(params.get("anchor") or "").strip()
    if not anchor:
        step = max(1, min(int(horizon or estimator.prediction_length), len(work) - 1))
        anchor = str(work.index[-step])
    past_only = params.get("past_only")
    if isinstance(past_only, str):
        past_only = [c.strip() for c in past_only.split(",") if c.strip()]
    result = estimator.attention_attribution(
        work,
        target,
        anchor,
        horizon=int(horizon) if horizon is not None else None,
        covariates=met or None,
        past_only_covariates=[str(c) for c in (past_only or [])] or None,
        layers=_chronos_layers(params.get("layers")),
    )
    folder = str(params.get("folder") or "").strip() or os.path.join(jobs().home, "attention")
    os.makedirs(folder, exist_ok=True)
    group_path = os.path.join(folder, "attention_groups.csv")
    time_path = os.path.join(folder, "attention_time.csv")
    summary_path = os.path.join(folder, "attention_summary.json")
    groups = result["group_weights"]
    times = result["time_weights"]
    groups.to_csv(group_path, index=False)
    times.to_csv(time_path, index=False)
    summary = {
        "target_self_share": float(result["target_self_share"]),
        "covariate_share": float(result["covariate_share"]),
        "n_layers": int(result["n_layers"]),
        "layers": [int(v) for v in result["layers"]],
        "num_context_patches": int(result["num_context_patches"]),
        "num_output_patches": int(result["num_output_patches"]),
        "anchor": anchor,
        "horizon": int(horizon) if horizon is not None else None,
    }
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return {
        "path": group_path,
        "table": _load({"path": group_path}),
        "groups": [
            {
                "variable": str(row["variable"]),
                "role": str(row["role"]),
                "attention": float(row["attention"]),
                "share": float(row["share"]),
                "context_attention": float(row["context_attention"]),
            }
            for _, row in groups.iterrows()
        ],
        "time_path": time_path,
        "time_series": _series({"path": time_path}),
        "summary_path": summary_path,
        **summary,
    }


def _calibration(params: dict[str, Any]) -> dict[str, Any]:
    """Binned reliability of a predictions table, for the backtest page's chart.

    Each row is a forecast and the observation it was scored against (a
    ``backtest --predictions-out`` file, or any table with an observation and
    a forecast column). The reply's points are the chart's series: the mean
    prediction against the mean observation per bin, with the observation's
    10th-90th percentile spread as the band.
    """
    import pandas as pd

    from normet import calibration_curve

    path = str(params["path"])
    frame = pd.read_csv(path)
    obs_col = str(params.get("observed") or "observed")
    pred_col = str(params.get("predicted") or "q50")
    for name in (obs_col, pred_col):
        if name not in frame.columns:
            raise ValueError(f"no column {name!r} in {path}")
    curve = calibration_curve(
        frame[pred_col],
        frame[obs_col],
        n_bins=int(params.get("bins") or 10),
        strategy=str(params.get("strategy") or "quantile"),
    )
    out = _write_beside(path, "calibration.csv", curve, index=False)
    points = [
        {
            "x": float(row["pred_mean"]),
            "y": float(row["obs_mean"]),
            "low": float(row["obs_p10"]),
            "high": float(row["obs_p90"]),
            "n": int(row["n"]),
            "bias": float(row["bias"]),
            "rmse": float(row["rmse"]),
        }
        for _, row in curve.iterrows()
    ]
    return {
        "path": out,
        "points": points,
        "rows": int(len(curve)),
        "bias_max": max((abs(point["bias"]) for point in points), default=0.0),
    }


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
    if type(run.model).__name__ == "SeparableWorldModel":
        raise ValueError(
            "uncertainty compares tree models with one another; train a LightGBM or "
            "FLAML model for it"
        )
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
    resample = params.get("variables_resample")
    if isinstance(resample, str):
        resample = [c.strip() for c in resample.split(",") if c.strip()]
    options: dict[str, Any] = {}
    if resample:
        options["variables_resample"] = [str(c) for c in resample]
    if params.get("seed") is not None:
        options["seed"] = int(params["seed"])
    model_config = params.get("model_config")
    if isinstance(model_config, str) and model_config.strip():
        try:
            model_config = json.loads(model_config)
        except json.JSONDecodeError as exc:
            raise ValueError(f"model_config is not valid JSON: {exc}") from exc
    if isinstance(model_config, dict) and model_config:
        options["model_config"] = model_config
    result = decompose_uncertainty(
        run.df_prep,
        target,
        backend=str(params.get("backend", "lightgbm")),
        covariates=covariates,
        n_models=int(params.get("n_models", 5)),
        n_samples=int(params.get("n_samples", 100)),
        # The page's core count; zero/absent keeps the single core the
        # handler used before, so an unconfigured run is unchanged.
        n_cores=int(params.get("n_cores") or 1),
        **options,
    )
    summary = result.summary() if hasattr(result, "summary") else result
    if hasattr(summary, "to_csv"):
        frame = summary if hasattr(summary, "index") else None
        text = frame.to_string() if frame is not None else str(summary)
    else:
        text = str(summary)
    return {"text": text}


def _save_estimator(params: dict[str, Any]) -> dict[str, Any]:
    """Write a Chronos checkpoint folder the page can reuse or archive.

    The app keeps no live estimator between jobs: every run loads the folder
    named on its pages (or the built-in checkpoint) afresh. Saving is
    therefore materialise-and-copy -- with ``path`` it re-saves that folder
    (a fine-tuned adapter keeps its ``normet_estimator.json`` sidecar);
    without, it loads the built-in checkpoint first and writes it out, so the
    weights can be archived or carried to another machine.
    """
    from normet.foundation import Chronos2Estimator

    out = params.get("out")
    if not out:
        raise ValueError("save_estimator needs an output folder (out)")
    source = params.get("path")
    device = params.get("device") or None
    if source:
        estimator = Chronos2Estimator.load(str(source), device=device)
    else:
        covariates = params.get("covariates")
        if isinstance(covariates, str):
            covariates = [c.strip() for c in covariates.split(",") if c.strip()]
        estimator = Chronos2Estimator(
            met_covariates=[str(c) for c in (covariates or [])] or None,
            device=device,
        )
        estimator._load_pipeline()
    dest = estimator.save(str(out))
    return {"path": str(dest), "source": "built-in" if not source else str(source)}


def _info(_params: dict[str, Any]) -> dict[str, Any]:
    import platform

    import normet

    return {
        "version": normet.__version__,
        "python": platform.python_version(),
        "repo": _REPO,
        "executable": _python(),
        "jobs": jobs().home,
        # Every CLI command the engine offers, so a client can name the whole
        # surface without probing. `_start` accepts any of them.
        "commands": [
            "do-all",
            "train",
            "normalise",
            "decompose",
            "deweather",
            "finetune",
            "normalise-ox",
            "normalise-regime",
            "world-model",
            "world-benchmark",
            "icn-decompose",
            "shapley-interactions",
            "met-features",
            "benchmark",
            "invert-footprints",
            "invert-source",
            "footprint-matrix",
            "cluster-trajectories",
            "scm",
            "scm-donut",
            "scm-staggered",
            "scm-screen",
            "prepare-panel",
            "select-donors",
            "honest-did",
            "cv",
            "impute",
            "backtest",
            "calibration",
            "events",
            "trend",
            "trend-breaks",
            "diagnose",
            "audit_mediation",
            "audit_eiv",
            "calibrate_met",
            "fuse_blh",
            "rolling",
            "pdp",
            "chronos-pdp",
            "chronos-attention",
            "embed-sites",
            "uncertainty",
            "screen-aq",
            "lag",
            "figure",
            "report",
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


def _script(params: dict[str, Any]) -> dict[str, Any]:
    """The job history as a bash script that repeats the analysis.

    Every job the app submitted is a ``normet`` call, and its ``job.json`` holds
    the argv; written out in submission order, they are the session as the
    command line runs it. A job that finished is a live command; one that failed
    or is still running is commented out, so the script records what was tried
    without a later ``set -e`` stopping halfway. The Qt window's "Save as
    Script" writes the same idea as Python from its in-memory log; this reads
    the folders on disk, so it survives an app restart.
    """
    path = params.get("path")
    if not isinstance(path, str) or not path:
        raise ValueError("`path` names the script file to write")
    entries = jobs().log()
    version = _info({}).get("version", "?")
    when = time.strftime("%Y-%m-%d %H:%M")
    lines = [
        "#!/usr/bin/env bash",
        "# A normet session, as the commands the app ran.",
        "#",
        f"# Written by normet {version} on {when} from the macOS app's job history.",
        "# Every live command is the normet CLI call behind one finished job, in the",
        "# order they were submitted; running this file repeats the analysis. A job",
        "# that failed or is still running is left commented out, so the script says",
        "# what was tried without stopping halfway.",
        "set -euo pipefail",
        "",
    ]
    commands = 0
    for meta in entries:
        argv = meta.get("argv") or []
        if not isinstance(argv, list) or not argv:
            continue
        label = str(meta.get("label") or "job")
        submitted = meta.get("submitted")
        stamp = (
            time.strftime("%Y-%m-%d %H:%M", time.localtime(float(submitted)))
            if isinstance(submitted, (int, float))
            else str(meta.get("id", ""))
        )
        state = str(meta.get("state", "unknown"))
        line = "normet " + " ".join(shlex.quote(str(a)) for a in argv)
        lines.append(f"# {label} · {stamp} · {state} · {meta.get('id', '')}")
        if state == "done":
            lines.append(line)
            commands += 1
        else:
            lines.append("# " + line)
        lines.append("")
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    os.chmod(path, 0o755)
    return {"path": path, "count": len(entries), "commands": commands}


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
        "anomaly_scores",
        "scm_placebo",
        "scm_all",
        "scm_staggered",
        "scm_loo",
        "scm_uncertainty",
        "scm_similarity",
        "scm_donut",
        "scm_screen",
        "scm_prepare",
        "trajectory_features",
        "footprint_matrix",
        "source_inversion",
        "world_benchmark",
        "chronos_pdp",
        "chronos_attention",
        "receptor_grid",
        "gdas1_fetch",
        "back_trajectories",
        "station_list",
        "station_fetch",
        "trend_breaks",
        "multiscale",
        "diagnose",
        "audit_mediation",
        "audit_eiv",
        "calibrate_met",
        "fuse_blh",
        "network",
        "embed_sites",
        "save_estimator",
        "fetch_meteo",
        "ask",
        "assistant_providers",
        "ask_stream",
        "assistant_models",
        # The conversation: starting one may bind a tool server, the settings and
        # the save card ask the Keychain, read tables and draw reports -- all of
        # which must not hold the read loop while the app polls.
        "assistant_start",
        "assistant_settings",
        "assistant_save_settings",
        "assistant_save_items",
        "assistant_apply_names",
        "assistant_apply_interpretation",
        "assistant_close",
        # The saved conversations: each reads or writes a file, and the panel asks
        # while a turn may be running.
        "assistant_history_list",
        "assistant_history_save",
        "assistant_history_load",
        "assistant_history_delete",
        "assistant_history_export",
        "assistant_history_export_bundle",
    }
)


HANDLERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "ping": lambda params: {"ok": True, "version": _info({})["version"]},
    "info": _info,
    "examples": _examples,
    "materialise": _materialise,
    "trend": _trend,
    "anomaly_scores": _anomaly_scores,
    "trend_breaks": _trend_breaks,
    "met_features": _met_features,
    "multiscale": _multiscale,
    "diagnose": _diagnose,
    "audit_mediation": _audit_mediation,
    "audit_eiv": _audit_eiv,
    "calibrate_met": _calibrate_met,
    "fuse_blh": _fuse_blh,
    "rolling": _rolling,
    "world_rollout": _world_rollout,
    "world_benchmark": _world_benchmark,
    "chronos_pdp": _chronos_pdp,
    "chronos_attention": _chronos_attention,
    "pdp": _pdp,
    "calibration": _calibration,
    "uncertainty": _uncertainty,
    "load": _load,
    "inspect": _inspect,
    "start": _start,
    "job": _job,
    "jobs": _jobs_list,
    "cancel": _cancel,
    "script": _script,
    "series": _series,
    "cycles": _cycles,
    "stats": _stats,
    "components": _components,
    "curate": _curate,
    "attach_met": _attach_met,
    "trajectory_join": _trajectory_join,
    "json": _read_json,
    "readings": _readings,
    "scm_placebo": _scm_placebo,
    "scm_all": _scm_all,
    "scm_staggered": _scm_staggered,
    "scm_conformal": _scm_conformal,
    "scm_event_study": _scm_event_study,
    "scm_pre_trend": _scm_pre_trend,
    "scm_honest_did": _scm_honest_did,
    "scm_loo": _scm_loo,
    "scm_uncertainty": _scm_uncertainty,
    "scm_similarity": _scm_similarity,
    "scm_donut": _scm_donut,
    "scm_screen": _scm_screen,
    "scm_prepare": _panel_prepare,
    "scm_spatial": _scm_spatial,
    "trajectory_features": _trajectory_features,
    "footprint_matrix": _footprint_matrix,
    "source_inversion": _source_inversion,
    "receptor_grid": _receptor_grid,
    "hysplit_missing": _hysplit_missing,
    "gdas1_fetch": _gdas1_fetch,
    "back_trajectories": _back_trajectories,
    "station_list": _station_list,
    "station_fetch": _station_fetch,
    "polar": _polar,
    "wind": _wind_view,
    "network": _network,
    "embed_sites": _embed_sites,
    "inversion": _inversion,
    "save_estimator": _save_estimator,
    "fetch_meteo": _fetch_meteo,
    "ask": _assistant_reply,
    "assistant_info": _assistant_info,
    "ask_stream": _assistant_stream,
    "ask_stop": _assistant_stop,
    "assistant_models": _assistant_models,
    "assistant_providers": _assistant_providers,
    "assistant_start": _assistant_start,
    "assistant_send": _assistant_send,
    "assistant_poll": _assistant_poll,
    "assistant_context": _assistant_context,
    "assistant_set_mode": _assistant_set_mode,
    "assistant_cancel": _assistant_cancel,
    "assistant_close": _assistant_close,
    "assistant_settings": _assistant_settings,
    "assistant_save_settings": _assistant_save_settings,
    "assistant_save_items": _assistant_save_items,
    "assistant_apply_names": _assistant_apply_names,
    "assistant_apply_interpretation": _assistant_apply_interpretation,
    "assistant_history_list": _assistant_history_list,
    "assistant_history_save": _assistant_history_save,
    "assistant_history_load": _assistant_history_load,
    "assistant_history_delete": _assistant_history_delete,
    "assistant_history_export": _assistant_history_export,
    "assistant_history_export_bundle": _assistant_history_export_bundle,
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
