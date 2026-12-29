#!/usr/bin/env python3
"""Line-oriented JSON-RPC bridge between the native macOS app and normet's engine.

Protocol: one UTF-8 JSON request/response per line over stdin/stdout (or TCP with ``--port``).
``stdout`` is duplicated for protocol traffic and process stdout redirected to stderr.
"""

from __future__ import annotations

import contextlib
import faulthandler
import importlib
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import sysconfig
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from glob import glob
from typing import Any

faulthandler.register(signal.SIGUSR1, all_threads=True)

_LOCK, _PROTOCOL, _MPL_LOCK = threading.Lock(), None, threading.Lock()
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PLOT_BUDGET, _COMPONENT_BUDGET = 1500, 1200
_TIME_HINTS = ("date", "time", "datetime", "timestamp")
_FLAML_SEARCH: dict[str, Any] = {"max_iter": 30, "estimator_list": ["lgbm"]}
_EMISSION_COMPONENTS = ("date_unix", "day_julian", "weekday", "hour", "emi_noise")
_NOT_CONTRIBUTIONS = frozenset({"observed", "predicted", "residual", "emi_total", "emi_base", "met_total", "met_base", "met_noise", "met_explained"} | set(_EMISSION_COMPONENTS))
WIND_SPEED_NAMES = ("ws", "wind_speed", "windspeed", "ws10", "wspd")
WIND_DIRECTION_NAMES = ("wd", "wind_direction", "winddir", "wd10", "wdir")
_CADENCES = {1800: ("half-hourly", "半小时"), 3600: ("hourly", "逐时"), 10800: ("3-hourly", "每 3 小时"), 21600: ("6-hourly", "每 6 小时"), 43200: ("12-hourly", "每 12 小时"), 86400: ("daily", "逐日"), 604800: ("weekly", "逐周")}


# ------------------------------------------------------------------ shared helpers & IO
def _mod(name: str) -> Any:
    return importlib.import_module(name)


def _mods(*names: str) -> tuple[Any, ...]:
    return tuple(importlib.import_module(n) for n in names)


def _own_stdout() -> None:
    """Duplicate fd 1 for the protocol and redirect process stdout to stderr."""
    global _PROTOCOL
    if _PROTOCOL is not None:
        return
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout, _PROTOCOL = sys.stderr, protocol


def _finite(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _finite_json(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _clean_dict(data: dict[str, Any] | None) -> dict[str, Any] | None:
    return {k: (_finite_json(v) if isinstance(v, float) else v) for k, v in data.items()} if isinstance(data, dict) else None


def _encode(payload: dict[str, Any]) -> str:
    """Serialise one reply line as strict JSON (no NaN/Infinity)."""
    try:
        return json.dumps(payload, default=str, allow_nan=False)
    except ValueError:
        return json.dumps(_finite(payload), default=str, allow_nan=False)


def _send(payload: dict[str, Any]) -> None:
    line = _encode(payload) + "\n"
    if _PROTOCOL is None:
        sys.stdout.write(line)
        sys.stdout.flush()
        return
    with _LOCK:
        _PROTOCOL.write(line)
        _PROTOCOL.flush()


def _python() -> str:
    return os.environ.get("NORMET_PYTHON") or sys.executable


def _normet_argv(args: list[str]) -> list[str]:
    """Build ``normet <args>`` invocation using ``-S`` and explicit ``PYTHONPATH``."""
    return [_python(), "-S", "-m", "normet.cli", *[str(a) for a in args]]


def _extract_cli_cores(command: list[str] | None) -> int | None:
    if not command:
        return None
    for idx, arg in enumerate(command):
        if arg in ("--n-cores", "--cores") and idx + 1 < len(command):
            try:
                val = int(command[idx + 1])
                if val > 0:
                    return val
            except ValueError:
                pass
        elif arg.startswith(("--n-cores=", "--cores=")):
            try:
                val = int(arg.split("=", 1)[1])
                if val > 0:
                    return val
            except ValueError:
                pass
    return None


def _env(command: list[str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    parts = [os.path.join(_REPO, "src"), sysconfig.get_path("purelib"), *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])]
    env.update({"PYTHONPATH": os.pathsep.join(parts), "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"})
    explicit_cores = _extract_cli_cores(command)
    if explicit_cores is not None:
        env["OMP_NUM_THREADS"] = str(explicit_cores)
    else:
        env.setdefault("OMP_NUM_THREADS", str(max(1, min(os.cpu_count() or 4, 8))))
    if sys.platform == "darwin":
        env.setdefault("OMP_WAIT_POLICY", "ACTIVE")
        env.setdefault("KMP_BLOCKTIME", "200")
    return env


def _read_object(path: str) -> dict[str, Any]:
    with contextlib.suppress(OSError, ValueError), open(path, encoding="utf-8") as fh:
        if isinstance(data := json.load(fh), dict):
            return data
    return {}


def _write_json(path: str, payload: Any, *, newline: bool = False) -> str:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
        if newline:
            fh.write("\n")
    return path


def _opt_str(params: dict[str, Any], key: str, default: str = "") -> str:
    return str(params.get(key) or default).strip()


def _opt_s(params: dict[str, Any], key: str) -> str | None:
    return str(params[key]) if params.get(key) else None


def _opt_int(params: dict[str, Any], key: str, default: int | None = None) -> int | None:
    return int(params[key]) if params.get(key) is not None else default


def _pos_int(params: dict[str, Any], key: str, default: int | None = None) -> int | None:
    return int(params[key]) if params.get(key) else default


def _opt_float(params: dict[str, Any], key: str, default: float | None = None) -> float | None:
    return float(params[key]) if params.get(key) is not None else default


def _opt_csv(value: Any) -> list[str]:
    if isinstance(value, str):
        return [p.strip() for p in value.split(",") if p.strip()]
    return [str(p).strip() for p in value if str(p).strip()] if isinstance(value, (list, tuple)) else []


_split_list = _opt_csv


def _pick_opts(params: dict[str, Any], specs: tuple[tuple[str, str | None, Callable[[Any], Any]], ...]) -> dict[str, Any]:
    return {dst or key: cast(params[key]) for key, dst, cast in specs if params.get(key) is not None}


def _parse_json_param(raw: Any, name: str) -> Any:
    if isinstance(raw, str) and raw.strip():
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{name} is not valid JSON: {exc}") from exc
    return raw


def _read_table(path: str) -> Any:
    return _mod("normet.io.tables").read_table(path)


def _load_run(path: str) -> Any:
    run = _mod("normet.utils.provenance").load_run(path)
    if run.model is None or run.df_prep is None:
        raise ValueError("this run archive holds no model and prepared table")
    return run


def _write_beside(ref_path: str, name: str, frame: Any, *, index: bool = True) -> str:
    path = os.path.join(os.path.dirname(os.path.abspath(ref_path)), name)
    frame.to_csv(path, index=index)
    return path


def _file_table(path: str, **extra: Any) -> dict[str, Any]:
    return {"path": path, "table": _load({"path": path}), **extra}


def _csv_table(ref_path: str, name: str, frame: Any, *, index: bool = False, **extra: Any) -> dict[str, Any]:
    return _file_table(_write_beside(ref_path, name, frame, index=index), **extra)


def _beside_result(subdir: str, stem_or_path: str, frame: Any, record: dict[str, Any]) -> str:
    """Write a derived CSV atomically under ``jobs().home/<subdir>`` alongside its provenance JSON."""
    folder = os.path.join(jobs().home, subdir)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{os.path.splitext(os.path.basename(stem_or_path))[0]}-{uuid.uuid4().hex[:8]}.csv")
    frame.to_csv(path + ".part", index=False)
    os.replace(path + ".part", path)
    _write_json(path + ".json", record)
    return path


def _time_column(df: Any) -> str | None:
    return next((c for c in df.columns if str(c).lower() in _TIME_HINTS), None)


def _parsed_dates(series: Any) -> Any:
    stamps = _mod("pandas").to_datetime(series, errors="coerce")
    return stamps.dt.tz_localize(None) if getattr(stamps.dt, "tz", None) is not None else stamps


def _df_to_arrays(df: Any, columns: list[Any]) -> dict[str, list[float | None]]:
    pd = _mod("pandas")
    return {str(c): [None if pd.isna(v) else float(v) for v in pd.to_numeric(df[c], errors="coerce")] for c in columns}


def _index_by_date(path: str, date_col: str) -> Any:
    pd, frame = _mod("pandas"), _read_table(path)
    if date_col not in frame.columns:
        raise KeyError(f"no column {date_col!r} in {path}")
    frame = frame.assign(**{date_col: pd.to_datetime(frame[date_col], errors="coerce")})
    return frame.loc[frame[date_col].notna()].set_index(date_col).sort_index()


def _load_dated_series(path: str, column: str) -> Any:
    pd = _mod("pandas")
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if column == "long-term" and column not in df.columns:
        return _mod("normet").long_term_series(df).sort_index()
    if column not in df.columns:
        raise ValueError(f"no column {column!r} in {path}")
    return pd.to_numeric(df[column], errors="coerce").sort_index()


# --------------------------------------------------------------------------------- jobs
CANCEL_MARKER = "cancelled.json"


class Jobs:
    """Manages ``normet`` CLI subprocesses, each isolated in its own folder."""

    def __init__(self, home: str) -> None:
        self.home, self._procs, self._lock = home, {}, threading.Lock()
        os.makedirs(home, exist_ok=True)

    def submit(self, command: list[str], label: str = "") -> dict[str, Any]:
        now = time.time()
        job_id = f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(now))}-{uuid.uuid4().hex[:4]}"
        folder = os.path.join(self.home, job_id)
        os.makedirs(folder, exist_ok=True)
        _write_json(os.path.join(folder, "job.json"), {"id": job_id, "label": label, "argv": command, "command": "normet " + " ".join(str(a) for a in command), "submitted": now})
        with open(os.path.join(folder, "stdout.txt"), "wb") as out, open(os.path.join(folder, "stderr.txt"), "wb") as err:
            # Its own session, so cancel reaches the run's worker processes (joblib/loky) too.
            proc = subprocess.Popen(_normet_argv(command), cwd=folder, env=_env(command), stdout=out, stderr=err, stdin=subprocess.DEVNULL, start_new_session=os.name == "posix")  # noqa: S603
        with self._lock:
            self._procs[job_id] = proc
        threading.Thread(target=lambda: self._record(job_id, proc.wait()), daemon=True).start()
        return self.status(job_id)

    def _record(self, job_id: str, code: int) -> dict[str, Any]:
        path = os.path.join(self.home, job_id, "exit.json")
        with self._lock:
            if not (marker := _read_object(path)):
                marker = {"code": code, "finished": time.time()}
                with contextlib.suppress(OSError):
                    _write_json(path, marker)
        return marker

    def _meta(self, job_id: str) -> dict[str, Any]:
        return _read_object(os.path.join(self.home, job_id, "job.json"))

    def _state(self, job_id: str) -> tuple[str, float | None]:
        submitted = float(self._meta(job_id).get("submitted", 0.0))
        with self._lock:
            proc = self._procs.get(job_id)
        if proc is not None:
            if (code := proc.poll()) is None:
                return "running", time.time() - submitted
            marker = self._record(job_id, code)
        else:
            marker = _read_object(os.path.join(self.home, job_id, "exit.json"))
        if "code" not in marker:
            return "unknown", None
        finished = marker.get("finished")
        code = int(marker["code"])
        state = "done" if code == 0 else ("cancelled" if os.path.isfile(os.path.join(self.home, job_id, CANCEL_MARKER)) else "failed")
        return state, (None if finished is None else float(finished) - submitted)

    def status(self, job_id: str) -> dict[str, Any]:
        folder, meta, (state, elapsed), tail = os.path.join(self.home, job_id), self._meta(job_id), self._state(job_id), ""
        skip = {"job.json", "exit.json", "stdout.txt", "stderr.txt", CANCEL_MARKER}
        files = sorted(os.path.join(folder, n) for n in os.listdir(folder) if n not in skip) if os.path.isdir(folder) else []
        for name in ("stderr.txt", "stdout.txt"):
            if os.path.isfile(p := os.path.join(folder, name)):
                with contextlib.suppress(OSError), open(p, "rb") as fh:
                    fh.seek(0, 2)
                    fh.seek(max(0, fh.tell() - 1200))
                    tail = fh.read().decode("utf-8", "replace").strip()
                if tail:
                    break
        return {"id": job_id, "state": state, "label": meta.get("label", ""), "command": meta.get("command", ""), "elapsed": None if elapsed is None else round(elapsed, 1), "folder": folder, "files": files, "tail": tail}

    def cancel(self, job_id: str) -> dict[str, Any]:
        """Stop a running job and every process it started; it then reads as ``cancelled``, not ``failed``."""
        with self._lock:
            proc = self._procs.get(job_id)
        if proc is not None and proc.poll() is None:
            _write_json(os.path.join(self.home, job_id, CANCEL_MARKER), {"cancelled": time.time()})
            try:
                if os.name != "posix":
                    raise ProcessLookupError
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                proc.terminate()
        return self.status(job_id)

    def ids(self) -> list[str]:
        return sorted((n for n in os.listdir(self.home) if os.path.isfile(os.path.join(self.home, n, "job.json"))), reverse=True) if os.path.isdir(self.home) else []

    def log(self) -> list[dict[str, Any]]:
        return [{**meta, "state": self._state(jid)[0]} for jid in reversed(self.ids()) if (meta := self._meta(jid))]


_JOBS: Jobs | None = None


def jobs() -> Jobs:
    global _JOBS
    if _JOBS is None:
        _JOBS = Jobs(os.environ.get("NORMET_JOBS") or os.path.join(os.path.expanduser("~"), ".normet", "native-jobs"))
    return _JOBS


# ------------------------------------------------------------------ tables & diagnostics
def _cadence(seconds: float) -> tuple[str, str]:
    if (exact := _CADENCES.get(round(seconds))) is not None:
        return exact
    if 28 * 86400 <= seconds <= 31 * 86400:
        return ("monthly", "逐月")
    if 365 * 86400 <= seconds <= 366 * 86400:
        return ("annual", "逐年")
    if seconds < 3600:
        m = round(seconds / 60)
        return (f"{m}-minute", f"每 {m} 分钟") if m >= 1 and abs(seconds - m * 60) < 1 else (f"{seconds:g}-second", f"每 {seconds:g} 秒")
    return (f"{seconds / 3600:g}-hourly", f"每 {seconds / 3600:g} 小时") if seconds < 86400 else (f"{seconds / 86400:g}-day", f"每 {seconds / 86400:g} 天")


def _load(params: dict[str, Any]) -> dict[str, Any]:
    """Load a table or bundled example and summarise columns, cadence, span, and preview."""
    if example := params.get("example"):
        if (spec := _mod("normet.gui._examples").EXAMPLES.get(str(example))) is None:
            raise ValueError(f"no example {example!r}")
        df, source = spec.load(), f"example:{example}"
    else:
        if not (path := params.get("path")):
            raise ValueError("give a path or an example")
        df, source = _read_table(str(path)), str(path)
    pd, cols_mod = _mods("pandas", "normet.utils.columns")
    if "date" in df.columns:
        df = df.assign(date=pd.to_datetime(df["date"], errors="coerce"))
    fields = []
    for col in df.columns:
        s, name, is_num = df[col], str(col), bool(pd.api.types.is_numeric_dtype(df[col]))
        role = ("target" if cols_mod.is_pollutant(name) or name.lower() == "value" else ("met" if cols_mod.is_met(name) else "other")) if is_num else ("time" if name.lower() in _TIME_HINTS else "other")
        fin = pd.to_numeric(s, errors="coerce").dropna() if is_num else s.dropna()
        fields.append({"name": name, "numeric": is_num, "role": role, "missing": int(s.isna().sum()), "min": float(fin.min()) if is_num and len(fin) else None, "max": float(fin.max()) if is_num and len(fin) else None})
    span = step = None
    if "date" in df.columns:
        dates = pd.to_datetime(df["date"], errors="coerce").dropna()
        span = [str(dates.min()), str(dates.max())] if len(dates) else None
        if len(gaps := pd.Series(dates.sort_values().unique()).diff().dropna()):
            step = list(_cadence(gaps.median().total_seconds()))
    return {"source": source, "rows": int(len(df)), "columns": [str(c) for c in df.columns], "span": span, "step": step, "fields": fields, "preview": json.loads(df.head(12).to_json(orient="records", date_format="iso"))}


def _series(params: dict[str, Any]) -> dict[str, Any]:
    """Read a result CSV as chart arrays, downsampled to PLOT_BUDGET bucket endpoints."""
    np, pd = _mods("numpy", "pandas")
    path = str(params["path"])
    df = pd.read_csv(path)
    date_col = _time_column(df)
    x = [("" if pd.isna(v) else v.isoformat()) for v in pd.to_datetime(df[date_col], errors="coerce")] if date_col is not None else []
    columns = [c for c in df.columns if c != date_col]
    if wanted := params.get("columns"):
        names = {str(c) for c in ([wanted] if isinstance(wanted, str) else wanted)}
        columns = [c for c in columns if str(c) in names]
    total = len(df)
    if total > PLOT_BUDGET:
        edges = np.linspace(0, total, PLOT_BUDGET + 1).astype(int)
        keep = sorted({i for a, b in zip(edges[:-1], edges[1:], strict=False) if b > a for i in (a, b - 1)})
        df, x = df.iloc[keep].reset_index(drop=True), ([x[i] for i in keep] if x else [])
    return {"path": path, "rows": int(total), "shown": int(len(df)), "x": x, "columns": _df_to_arrays(df, columns)}


def _cycles(params: dict[str, Any]) -> dict[str, Any]:
    """Compute hour/weekday/month mean profiles with 95% confidence bands."""
    np, pd, plotting = _mods("numpy", "pandas", "normet.viz.plotting")
    df = _read_table(str(params["path"]))
    if (date_col := _time_column(df)) is None:
        return {"cycles": []}
    frame = df.assign(**{date_col: pd.to_datetime(df[date_col], errors="coerce")})
    frame = frame.loc[frame[date_col].notna()].set_index(date_col)
    columns, out = [str(c) for c in (params.get("columns") or []) if str(c) in frame.columns], []
    for cycle in plotting.usable_cycles(frame.index):
        attr, bins, names, label = plotting.CYCLES[cycle]
        series = []
        for col in columns:
            if (vals := pd.to_numeric(frame[col], errors="coerce").dropna()).empty:
                continue
            groups = vals.groupby(getattr(vals.index, attr))
            prof = pd.DataFrame({"mean": groups.mean(), "n": groups.size()})
            se = groups.std() / np.sqrt(prof["n"].clip(lower=1))
            prof = prof.assign(low=prof["mean"] - 1.96 * se, high=prof["mean"] + 1.96 * se).reindex(bins)
            series.append({"name": col, **{k: [None if pd.isna(v) else float(v) for v in prof[k]] for k in ("mean", "low", "high")}})
        if series:
            out.append({"cycle": cycle, "label": label, "x": names if names is not None else [str(b) for b in bins], "series": series})
    return {"cycles": out}


def _stats(params: dict[str, Any]) -> dict[str, Any]:
    """Compute per-column counts, missing share, and distribution quantiles."""
    pd, df, rows = _mod("pandas"), _read_table(str(params["path"])), []
    for col in df.columns:
        if str(col).lower() in _TIME_HINTS:
            continue
        s, is_num = df[col], bool(pd.api.types.is_numeric_dtype(df[col]))
        smap: dict[str, float | None] = dict.fromkeys(("mean", "sd", "min", "q25", "median", "q75", "max"))
        if is_num:
            v = pd.to_numeric(s, errors="coerce")
            q = v.quantile([0.25, 0.5, 0.75])
            smap = {k: (None if pd.isna(x) else float(x)) for k, x in (("mean", v.mean()), ("sd", v.std()), ("min", v.min()), ("q25", q[0.25]), ("median", q[0.5]), ("q75", q[0.75]), ("max", v.max()))}
        rows.append({"name": str(col), "values": int(s.notna().sum()), "missing_pct": round(100.0 * float(s.isna().mean()), 1) if len(s) else 0.0, "numeric": is_num, **smap})
    return {"rows": int(len(df)), "columns": rows}


def _extreme_rows(values: Any, budget: int) -> Any:
    np = _mod("numpy")
    finite = np.flatnonzero(np.isfinite(values))
    if len(finite) <= budget:
        return finite
    keep = [finite[0], finite[-1]]
    for b in np.array_split(finite, (budget - 2) // 2):
        keep.extend((b[np.argmin(values[b])], b[np.argmax(values[b])]))
    return np.unique(keep)


def _curate(params: dict[str, Any]) -> dict[str, Any]:
    """Exclude date spans from a table and write the curated copy with provenance JSON."""
    cur, path, raw_ex = _mod("normet.io.curation"), str(params["path"]), params.get("exclude") or []
    lines, frame = (raw_ex.splitlines() if isinstance(raw_ex, str) else list(raw_ex)), _read_table(path)
    if (date_col := _time_column(frame)) is None:
        raise ValueError("the table has no timestamp column to exclude by")
    spans = cur.parse_exclusions(lines)
    mask, wspans = cur.excluded_mask(frame[date_col], spans), [{"start": s.isoformat(), "end": e.isoformat()} for s, e in spans]
    base = {"source": path, "source_rows": int(len(frame)), "spans": wspans, "lines": cur.exclusion_lines(spans)}
    if not mask.any():
        return {"path": path, "rows": int(len(frame)), "left_out": 0, **base}
    kept = frame.loc[~mask]
    out = _beside_result("curated", path, kept, {"source": os.path.abspath(path), "exclude": lines, "spans": wspans, "source_rows": int(len(frame)), "rows": int(len(kept))})
    return {"path": out, "rows": int(len(kept)), "left_out": int(mask.sum()), **base}


def _join_write(subdir: str, base_path: str, right_key: str, right_path: str, merged: Any, matched: int, added: list[str], extra_meta: dict[str, Any], extra_out: dict[str, Any]) -> dict[str, Any]:
    out = _beside_result(subdir, base_path, merged, {"source": os.path.abspath(base_path), right_key: os.path.abspath(right_path), "added": added, "rows": int(len(merged)), "matched": matched, **extra_meta})
    return {"path": out, "source": base_path, right_key: right_path, "rows": int(len(merged)), "matched": matched, "coverage": matched / len(merged) if len(merged) else 0.0, "added": added, **extra_out}


def _attach_met(params: dict[str, Any]) -> dict[str, Any]:
    """Left-join meteorology columns onto the working table by timestamp (many-to-one)."""
    base_path, met_path = str(params["base"]), str(params["met"])
    base, met = _read_table(base_path), _read_table(met_path)
    base_date, met_date = _time_column(base), _time_column(met)
    if base_date is None or met_date is None:
        raise ValueError(f"the {'working' if base_date is None else 'meteorology'} table has no timestamp column to join on")
    met = met.assign(**{met_date: _parsed_dates(met[met_date])}).dropna(subset=[met_date]).drop_duplicates(met_date).set_index(met_date)
    new_cols, skipped = [c for c in met.columns if c not in base.columns], [c for c in met.columns if c in base.columns]
    if not new_cols:
        raise ValueError("every column of the meteorology table is already in the working table: " + ", ".join(str(c) for c in skipped))
    merged = base.assign(**{base_date: _parsed_dates(base[base_date])}).merge(met[new_cols].reset_index().rename(columns={met_date: base_date}), on=base_date, how="left", validate="many_to_one")
    added_s, skipped_s = [str(c) for c in new_cols], [str(c) for c in skipped]
    return _join_write("attached", base_path, "met", met_path, merged, int(merged[base_date].isin(met.index).sum()), added_s, {"skipped": skipped_s}, {"skipped": skipped_s})


def _trajectory_join(params: dict[str, Any]) -> dict[str, Any]:
    """As-of join trajectory features to the working table within release tolerance."""
    base_path, feat_path = str(params["base"]), str(params["features"])
    base, features = _read_table(base_path), _read_table(feat_path)
    date_col = str(params.get("date_col") or "") or _time_column(base)
    if date_col is None or date_col not in base.columns:
        raise ValueError("the working table has no timestamp column to join on")
    feat_date = str(params.get("features_date_col") or "") or _time_column(features)
    if feat_date is None or feat_date not in features.columns:
        raise ValueError("the trajectory table has no timestamp column to join on")
    features = features.assign(**{feat_date: _parsed_dates(features[feat_date])}).dropna(subset=[feat_date]).set_index(feat_date).drop(columns=[feat_date], errors="ignore")
    site_col, kw = str(params.get("site_col") or "site"), {}
    if site_col in base.columns and site_col in features.columns:
        kw["site_col"] = site_col
    if tol := _opt_str(params, "tolerance"):
        kw["tolerance"] = tol
    merged = _mod("normet.io.trajectory").join_trajectory_features(base, features, date_col=date_col, **kw)
    added, replaced = [str(c) for c in features.columns if c not in base.columns], [str(c) for c in features.columns if c in base.columns]
    if not added:
        raise ValueError("every trajectory column is already in the working table: " + ", ".join(replaced))
    return _join_write("joined", base_path, "features", feat_path, merged, int(merged[added].notna().any(axis=1).sum()), added, {"date_col": date_col, "replaced": replaced}, {"replaced": replaced})


def _components(params: dict[str, Any]) -> dict[str, Any]:
    """Parse a decomposition CSV into per-component series and diurnal/weekly cycles."""
    np, pd = _mods("numpy", "pandas")
    path = str(params["path"])
    df = pd.read_csv(path)
    date_col = _time_column(df)
    stamps, cols_set = (pd.to_datetime(df[date_col], errors="coerce") if date_col is not None else None), set(df.columns)
    kind = "emission" if {"emi_total", "emi_noise"} <= cols_set else ("meteorology" if {"met_total", "met_base"} <= cols_set else "none")
    values_of = lambda c: np.where(np.isfinite(v := pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)), v, np.nan)  # noqa: E731
    spread = lambda v: float(f.std(ddof=1)) if len(f := v[np.isfinite(v)]) > 1 else 0.0  # noqa: E731

    def series(col: str, role: str, offset: float | None = None) -> dict[str, Any]:
        v = values_of(col)
        rows = _extreme_rows(v, _COMPONENT_BUDGET)
        return {"name": col, "role": role, "sigma": spread(v), "level": offset is not None, "index": [int(i) for i in rows], "value": [float(x) for x in (v[rows] + (offset or 0.0))], "time": ["" if pd.isna(t) else t.isoformat() for t in stamps.iloc[rows]] if stamps is not None else []}

    usable: set[str] = set()
    if stamps is not None and stamps.notna().sum() > 2:
        step = stamps.dropna().sort_values().diff().median()
        usable = ({u for u, d in (("hour", 0.99), ("weekday", 0.99 * 7)) if step < pd.Timedelta(days=d)})

    def cycle(col: str) -> dict[str, Any]:
        v = values_of(col)
        assert stamps is not None
        g = pd.DataFrame({"bin": stamps.dt.hour if col == "hour" else stamps.dt.dayofweek, "value": v}).dropna().groupby("bin")["value"]
        m = g.mean()
        return {"name": col, "sigma": spread(v), "bins": [int(b) for b in m.index], "mean": [float(x) for x in m], "low": [float(x) for x in g.quantile(0.25)], "high": [float(x) for x in g.quantile(0.75)]}

    components, cycles, confounded = [], [], False
    present = [c for c in df.columns if c != date_col and np.isfinite(values_of(c)).any()]
    if kind == "emission":
        base = values_of("emi_base") if "emi_base" in present else None
        if {"date_unix", "day_julian"} <= set(present):
            t_arr, s_arr = values_of("date_unix"), values_of("day_julian")
            if (paired := np.isfinite(t_arr) & np.isfinite(s_arr)).sum() > 2:
                confounded = bool(abs(np.corrcoef(t_arr[paired], s_arr[paired])[0, 1]) >= 0.95)
        for col in _EMISSION_COMPONENTS:
            if col not in present:
                continue
            if col in usable:
                cycles.append(cycle(col))
            else:
                components.append(series(col, "trend", float(base[np.isfinite(base)][0])) if col == "date_unix" and base is not None else series(col, "remainder" if col == "emi_noise" else "component"))
    elif kind == "meteorology":
        contribs = [series(c, "contribution") for c in present if c not in _NOT_CONTRIBUTIONS and not str(c).endswith(("_se", "_ci_low", "_ci_high", "_factor"))]
        components = [series("met_total", "total"), *sorted(contribs, key=lambda x: -x["sigma"]), *([series("met_noise", "remainder")] if "met_noise" in present else [])]
    return {"path": path, "kind": kind, "rows": int(len(df)), "confounded": confounded, "components": components, "cycles": cycles}


def _network(params: dict[str, Any]) -> dict[str, Any]:
    """Fit MultisiteWorldModel and return per-site regional/local variance shares."""
    np, wm = _mods("numpy", "normet.world_model")
    df, met = _read_table(str(params["path"])), [str(c) for c in (params.get("met_cols") or [])]
    if not met:
        raise ValueError("give the meteorological columns the per-site models fit on")
    model = wm.MultisiteWorldModel(n_regional_factors=int(params.get("factors", 1)), config=wm.WorldModelConfig(seed=int(params.get("seed", 7_654_321))))
    model.fit(df, date_col=str(params.get("date_col", "date")), unit_col=str(params.get("unit_col", "ID")), outcome_col=str(params.get("value_col", "value")), met_cols=met, n_samples=int(params.get("samples", 60)))
    dec = model.decompose()
    regional, local, sites = dec.regional_component, dec.local_component, []
    for site in regional.columns:
        r = np.asarray(regional[site], dtype=float)
        own = np.asarray(local[site], dtype=float) if site in local.columns else r * 0.0
        if bool((ok := np.isfinite(r) & np.isfinite(own)).any()):
            vr, vl = float(np.var(r[ok])), float(np.var(own[ok]))
            sites.append({"site": str(site), "regional_share": vr / (vr + vl) if (vr + vl) > 0 else None, "regional_var": vr, "local_var": vl})
    var = dec.variance_explained
    return {"sites": sites, "regional_factors": int(var.shape[0]), "variance_ratio": float(var["variance_ratio"].iloc[0]) if len(var) else None, "rows": int(len(df))}


def _embed_sites(params: dict[str, Any]) -> dict[str, Any]:
    """Embed per-site dynamics via Chronos, compute silhouette curve and projection."""
    np, pd, nm = _mods("numpy", "pandas", "normet")
    path = str(params["path"])
    df = _read_table(path)
    if not (date_col := _opt_str(params, "date_col") or _time_column(df) or ""):
        raise ValueError(f"{path} has no timestamp column; pass date_col")
    site_col, value_col = _opt_str(params, "site_col", "ID"), _opt_str(params, "value_col", "value")
    for name in (site_col, value_col):
        if name not in df.columns:
            raise ValueError(f"no column {name!r} in {path}")
    ctx, n_pts = params.get("context_length"), int(pd.to_datetime(df[date_col], errors="coerce").dropna().nunique())
    context_length, min_cov, batch_size = (min(2048, n_pts) if ctx in (None, 0, "0", "") else int(ctx)), float(params.get("min_coverage") if params.get("min_coverage") is not None else 0.1), int(params.get("batch_size") or 32)
    group_of: dict[str, str] = {}
    if gc := _opt_str(params, "group_col"):
        if gc not in df.columns:
            raise ValueError(f"no column {gc!r} in the table")
        for site, frame in df.groupby(site_col, dropna=False):
            vals = sorted({str(v) for v in frame[gc].dropna().unique()})
            if len(vals) != 1:
                raise ValueError(f"site {site!r} has no {gc!r} label" if not vals else f"site {site!r} carries several {gc!r} labels: {vals}")
            group_of[str(site)] = vals[0]
    vectors = nm.embed_multisite(df, site_col, value_col, date_col=date_col, context_length=context_length, batch_size=batch_size, device=params.get("device") or None, min_coverage=min_cov)
    if len(vectors) < 2:
        raise ValueError(f"embedding needs at least two sites; {path} has {len(vectors)}")
    raw_b = params.get("k_range")
    lo, hi = (2, 11) if raw_b is None or (isinstance(raw_b, str) and not raw_b.strip()) else tuple(int(p) for p in (_opt_csv(raw_b) if isinstance(raw_b, str) else list(raw_b))[:2])
    if lo < 2 or hi < lo:
        raise ValueError(f"k_range needs 2 <= LO <= HI, got {lo},{hi}")
    metric, method, components, seed = _opt_str(params, "metric", "euclidean"), _opt_str(params, "projection", "pca"), int(params.get("components") or 2), int(params.get("seed") or 0)
    curve = nm.silhouette_curve(vectors, k_range=range(lo, hi + 1), metric=metric, seed=seed)
    projected = np.asarray(nm.embedding_projection(vectors, method=method, n_components=components, seed=seed), dtype=float)
    matrix, sites = np.vstack([np.asarray(v, dtype=float) for v in vectors.values()]), [str(s) for s in vectors]
    groups = [group_of[s] for s in sites] if group_of else None
    folder = _opt_str(params, "folder") or os.path.join(jobs().home, "embedding")
    os.makedirs(folder, exist_ok=True)
    vec_p, proj_p, sil_p, sum_p = (os.path.join(folder, f) for f in ("embedding_vectors.csv", "embedding_projection.csv", "silhouette_curve.csv", "embedding_summary.json"))
    for arr, cols, dest in ((matrix, [f"dim_{i}" for i in range(matrix.shape[1])], vec_p), (projected, [f"component_{i + 1}" for i in range(projected.shape[1])], proj_p)):
        tbl = pd.DataFrame(arr, columns=cols)
        tbl.insert(0, "site", sites)
        if groups is not None:
            tbl.insert(1, "group", groups)
        tbl.to_csv(dest, index=False)
    curve.to_csv(sil_p, index=False)
    uniq_groups = sorted(set(groups)) if groups is not None else []
    _write_json(sum_p, {"sites": len(sites), "dims": int(matrix.shape[1]), "context_length": context_length, "batch_size": batch_size, "min_coverage": min_cov, "k_range": [lo, hi], "metric": metric, "projection": method, "components": components, "seed": seed, "groups": uniq_groups})
    points = [{"site": sites[i], "x": _finite_json(projected[i, 0]), "y": _finite_json(projected[i, 1]) if projected.shape[1] > 1 else 0.0, "group": groups[i] if groups is not None else None} for i in range(len(sites))]
    return {
        "path": vec_p, "silhouette_path": sil_p, "projection_path": proj_p, "summary_path": sum_p,
        "sites": len(sites), "dims": int(matrix.shape[1]), "context_length": context_length, "k_scores": int(len(curve)),
        "points": points, "groups": uniq_groups, "table": _load({"path": proj_p}),
        "silhouette": {"path": sil_p, "rows": int(len(curve)), "shown": int(len(curve)), "x": [str(int(k)) for k in curve["k"]], "columns": {"silhouette": [_finite_json(v) for v in curve["silhouette"]]}},
    }


# ------------------------------------------------------- assistant discovery & streaming
_FALLBACK_API_MODELS = ("anthropic:claude-sonnet-5-5", "anthropic:claude-opus-5-5", "anthropic:claude-haiku-5-5", "deepseek:deepseek-chat")
_STOP, _SESSIONS, _SESSIONS_LOCK = threading.Event(), {}, threading.Lock()


def _local_models(base: str, timeout: float = 1.5) -> list[str]:
    addr = base.rstrip("/")
    addr = addr if addr.endswith("/v1") else addr + "/v1"
    with contextlib.suppress(Exception), _mod("urllib.request").urlopen(addr + "/models", timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
        if isinstance(payload, dict) and isinstance(data := payload.get("data"), list):
            return [str(e["id"]) for e in data if isinstance(e, dict) and "id" in e]
    return []


def _api_models() -> tuple[str, ...]:
    try:
        return tuple(_mod("normet.gui.assistant").API_MODELS)
    except Exception:  # noqa: BLE001
        return _FALLBACK_API_MODELS


def _efforts(provider: str, model: str) -> list[str]:
    try:
        return list(_mod("normet.agent.llm").reasoning_efforts(provider, model))
    except Exception:  # noqa: BLE001
        return []


def _model_entry(name: str, label: str, efforts: list[str], *, alive: bool | None = None) -> dict[str, Any]:
    return {"name": name, "label": label, "efforts": efforts, **({} if alive is None else {"alive": alive})}


def _cli_agents() -> list[dict[str, Any]]:
    try:
        cli = _mod("normet.gui.assistant_cli")
    except Exception:  # noqa: BLE001
        return []
    return [{"id": a, "label": lbl, "binary": b, "installed": bool(cli.find_cli(b)), "models": [_model_entry(f"cli:{a}:{m}", m, list(cli.efforts(a, m))) for m in cli.models(a)]} for a, (b, lbl) in cli.AGENTS.items()]


def _assistant_providers(params: dict[str, Any]) -> dict[str, Any]:
    """List LLM providers, custom servers, HPC forwards, and installed CLI agents."""
    llm = _mod("normet.agent.llm")
    with contextlib.suppress(Exception):
        _assistant_module().load_servers()
    if params.get("fresh"):
        with contextlib.suppress(Exception):
            _mod("normet.gui.assistant_cli").forget_model_cache()
    clusters, by_cluster, api_by_prov, providers = set(llm.hpc_clusters()), {}, {}, []
    for e in llm.hpc_forwards():
        by_cluster.setdefault(e["cluster"], []).append({"model": e["model"], "full_name": f"{e['cluster']}:{e['model']}", "port": e["local"], "alive": bool(llm._listening(e["local"]))})
    for full in _api_models():
        prov, _, mdl = full.partition(":")
        api_by_prov.setdefault(prov, []).append(mdl)
    for name in llm.known_providers():
        if (spec := llm.provider_spec(name)) is None:
            continue
        _, base, key_env = spec
        is_cluster, is_local = name in clusters, ("127.0.0.1" in base or "localhost" in base)
        if is_cluster and not any(f["alive"] for f in by_cluster.get(name, [])):
            continue
        models = [_model_entry(f"{name}:{m}", m, _efforts(name, m)) for m in api_by_prov.get(name, [])]
        models += [_model_entry(f["full_name"], f["model"], _efforts(name, f["model"])) for f in by_cluster.get(name, [])]
        if (not models and not is_cluster and "127.0.0.1" in base) or "localhost" in base:
            models += [_model_entry(f"{name}:{m}", m, _efforts(name, m)) for m in _local_models(base)]
        providers.append({"id": name, "label": name.replace("_", " ").title(), "kind": "hpc" if is_cluster else ("local" if is_local else "api"), "address": base, "key_env": key_env, "key_set": bool(key_env and (os.environ.get(key_env) or llm._zshrc_key(key_env))), "models": models, "forwards": by_cluster.get(name, [])})
    return {"providers": providers, "agents": _cli_agents(), "selected": os.environ.get("NORMET_LLM", "")}


def _assistant_tools(params: dict[str, Any]) -> tuple[list[Any], str]:
    llm, tools_mod = _mods("normet.agent.llm", "normet.agent.tools")
    data_path, results_path, roots = str(params.get("data_path") or ""), str(params.get("results_path") or ""), [os.path.expanduser("~")]
    for p in (data_path, results_path):
        if p and (folder := os.path.dirname(os.path.abspath(p))) not in roots:
            roots.append(folder)
    tools = tools_mod.Tools(roots=roots)

    def inspect_data(data: str | None = None, target: str | None = None) -> str:
        """Inspect a table: size, span, cadence, gaps, numeric roles, missingness, and range."""
        return tools.inspect_data(data or data_path or None, target=target)

    specs = [llm.as_tool(inspect_data), *(llm.as_tool(fn) for m in ("list_examples", "read_result", "trend", "jobs") if callable(fn := getattr(tools, m, None)))]
    note = (f"The table loaded in the app is {data_path} (inspect_data uses it by default). " if data_path else "") + (f"The run whose results are open is {results_path}. " if results_path else "")
    return specs, note


def _turn_text(turn: Any) -> str:
    return next((str(e.get("text") or "") for e in reversed(getattr(turn, "events", None) or []) if isinstance(e, dict) and e.get("type") == "model"), "")


def _cli_answer(model: str, question: str, effort: str, stream: Any) -> dict[str, Any]:
    cli = _mod("normet.gui.assistant_cli")
    agent, _, name = model[4:].partition(":")
    if agent not in cli.AGENTS:
        raise ValueError(f"unknown command-line agent {agent!r}")
    command, label = cli.AGENTS[agent]
    if not (binary := cli.find_cli(command)):
        raise RuntimeError(f"{label} is not installed ({command} not on PATH)")
    _send({"event": {"type": "tool", "name": label, "arguments": {"model": name}, "output": "", "error": ""}, "stream": stream})
    argv = {
        "claude-code": [binary, "-p", question, "--model", name, *(["--effort", effort] if effort and effort != "auto" else [])],
        "codex": [binary, "exec", question],
        "agy": [binary, "-p", question, "--model", name],
    }.get(agent, [binary, "-p", question])
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        raise RuntimeError(f"{label} failed: {tail[-1] if tail else proc.returncode}")
    text = (proc.stdout or "").strip()
    _send({"event": {"type": "model", "text": text, "calls": []}, "stream": stream})
    return {"text": text, "events": 2, "stopped": False}


def _ask_common(params: dict[str, Any], *, streaming: bool) -> dict[str, Any]:
    llm = _mod("normet.agent.llm")
    if not (name := str(params.get("model") or os.environ.get("NORMET_LLM", "")).strip()):
        return {"text": "", "note": "No model configured: set NORMET_LLM=provider:model (and the provider's key) and try again."}
    if not (question := _opt_str(params, "question")):
        raise ValueError("ask a question")
    if streaming and name.startswith("cli:"):
        known_cli: set[str] = set()
        with contextlib.suppress(Exception):
            cli = _mod("normet.gui.assistant_cli")
            known_cli = {f"cli:{a}:{m}" for a in cli.AGENTS for m in cli.models(a)}
        if name not in known_cli:
            raise ValueError(f"{name} is not a model of a command-line agent")
        return _cli_answer(name, question, str(params.get("effort") or ""), params.get("stream"))
    specs, note = _assistant_tools(params)
    prompt, msgs = "You are normet's assistant. Answer from the tools' results; quote their numbers. Call a tool when the question needs one. " + note, [{"role": "user", "content": question}]
    if streaming:
        _STOP.clear()
        kw = {dst: v for src, dst in (("key", "api_key"), ("base_url", "base_url")) if (v := _opt_str(params, src))}
        if (eff := _opt_str(params, "effort")) and eff != "auto":
            kw["effort"] = eff
        stream = params.get("stream")
        turn = llm.converse(llm.Model(name, **kw), specs, prompt, msgs, max_turns=int(params.get("max_turns", 6)), on_event=lambda e: _send({"event": e, "stream": stream}), stop=_STOP)
        return {"text": _turn_text(turn), "events": len(turn.events), "stopped": bool(getattr(turn, "stopped", "") == "turns" or _STOP.is_set())}
    turn = llm.converse(llm.Model(name), specs, prompt, msgs, max_turns=int(params.get("max_turns", 6)))
    return {"text": _turn_text(turn), "events": len(turn.events)}


def _assistant_models(params: dict[str, Any]) -> dict[str, Any]:
    """List models available from one provider, cluster, local server, or CLI agent."""
    llm = _mod("normet.agent.llm")
    if not (provider := str(params.get("provider") or "")):
        raise ValueError("give a provider")
    if provider.startswith("cli:"):
        agent = provider[4:]
        try:
            cli = _mod("normet.gui.assistant_cli")
        except Exception as exc:  # noqa: BLE001
            return {"provider": provider, "ok": False, "error": str(exc), "models": []}
        if params.get("refresh"):
            cli.forget_model_cache()
        return {"provider": provider, "ok": True, "error": "", "models": [_model_entry(f"cli:{agent}:{m}", m, list(cli.efforts(agent, m)), alive=True) for m in cli.models(agent)]}
    if provider in llm.hpc_clusters():
        models = [_model_entry(f"{provider}:{e['model']}", e["model"], _efforts(provider, e["model"]), alive=bool(llm._listening(e["local"]))) for e in llm.hpc_forwards() if e["cluster"] == provider]
        return {"provider": provider, "ok": bool(models), "error": "" if models else f"hpc-agent forwards no model from {provider}: start one (hpc-agent --cluster {provider} start), then read again", "models": models}
    if (spec := llm.provider_spec(provider)) is None:
        return {"provider": provider, "ok": False, "error": f"unknown provider {provider!r}", "models": []}
    target_url = str(params.get("base_url") or "") or spec[1]
    if "localhost" in target_url or "127.0.0.1" in target_url:
        models = [_model_entry(f"{provider}:{m}", m, _efforts(provider, m), alive=True) for m in _local_models(target_url)]
        err = "" if models else "the server answers nothing at that address: check that it is running and that the address is its OpenAI-compatible /v1 endpoint"
    else:
        models = [_model_entry(m, m.partition(":")[2], _efforts(provider, m.partition(":")[2]), alive=True) for m in _api_models() if m.partition(":")[0] == provider]
        err = "" if models else f"the window offers no model for {provider}: name one yourself"
    return {"provider": provider, "ok": bool(models), "error": err, "models": models}


# --------------------------------------------------------- assistant sessions & history
def _assistant_module() -> Any:
    try:
        return importlib.import_module("normet_assistant")
    except ImportError:  # pragma: no cover
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "normet_assistant.py")
        spec = _mod("importlib.util").spec_from_file_location("normet_assistant", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"no assistant module at {path}") from None
        sys.modules["normet_assistant"] = module = _mod("importlib.util").module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def _session(params: dict[str, Any], *, required: bool = True) -> Any:
    sid = str(params.get("session_id") or "")
    with _SESSIONS_LOCK:
        sess = _SESSIONS.get(sid) if sid else None
    if required and sess is None:
        raise ValueError(f"no assistant session {sid!r}: start one first")
    return sess


def _assistant_start(params: dict[str, Any]) -> dict[str, Any]:
    push = lambda sid: _send({"event": "assistant", "session_id": sid}) if os.environ.get("NORMET_BRIDGE_EVENTS", "1") != "0" else None  # noqa: E731
    session = _assistant_module().Session(
        str(params.get("provider") or ""), model=str(params.get("model") or ""), effort=str(params.get("effort") or ""),
        context=params["context"] if isinstance(params.get("context"), dict) else {},
        base_url=str(params.get("base_url") or ""), api_key=str(params.get("api_key") or ""),
        auto=bool(params.get("auto")), arbiter=bool(params.get("arbiter")), on_event=push,
        history=params["history"] if isinstance(params.get("history"), list) else None,
    )
    with _SESSIONS_LOCK:
        _SESSIONS[session.id] = session
    return {"session_id": session.id}


def _assistant_send(params: dict[str, Any]) -> dict[str, Any]:
    session = _session(params)
    if isinstance(ctx := params.get("context"), dict) and ctx:
        session.set_context(ctx)
    notes, att = params.get("notes"), params.get("attachments")
    session.send(str(params.get("text") or ""), notes=[str(n) for n in notes] if isinstance(notes, list) else None, attachments=att if isinstance(att, list) else None)
    return {"ok": True}


def _assistant_close(params: dict[str, Any]) -> dict[str, Any]:
    with _SESSIONS_LOCK:
        session = _SESSIONS.pop(str(params.get("session_id") or ""), None)
    if session is not None:
        session.close()
    return {"ok": True}


def _assistant_save_items(params: dict[str, Any]) -> dict[str, Any]:
    store, items = jobs(), params.get("items")
    records = [{**m, "folder": os.path.join(store.home, str(m.get("id") or ""))} for m in store.log()]
    return _assistant_module().save_items(str(params.get("folder") or ""), [str(i) for i in items] if isinstance(items, list) else [], data_path=str(params.get("data_path") or ""), results_path=str(params.get("results_path") or ""), jobs=records, lang=str(params.get("lang") or "en"))


def _assistant_history(op: str, params: dict[str, Any]) -> dict[str, Any]:
    cs = _mod("normet.agent.chat_store")
    if op == "list":
        return {"sessions": cs.list_sessions(limit=int(params.get("limit") or 50))}
    if op == "save":
        return {"session": cs.save_session(session_id=params.get("id"), title=str(params.get("title") or ""), provider=str(params.get("provider") or ""), model=str(params.get("model") or ""), dataset=str(params.get("dataset") or ""), results=str(params.get("results") or ""), messages=params["messages"] if isinstance(params.get("messages"), list) else [], usage_in=int(params.get("usage_in") or 0), usage_out=int(params.get("usage_out") or 0))}
    if op == "load":
        return {"session": cs.rehydrate_figures(cs.load_session(str(params["id"])))}
    if op == "delete":
        return {"deleted": cs.delete_session(str(params["id"]))}
    rec = cs.load_session(str(params["id"])) if params.get("id") and (op == "export" or not params.get("record")) else dict(params.get("record") or {})
    return {"markdown": cs.export_markdown(rec)} if op == "export" else cs.export_bundle(rec, str(params["path"]))


# --------------------------------------------------------------- meteo, inversion & wind
def _fetch_meteo(params: dict[str, Any]) -> dict[str, Any]:
    """Fetch Open-Meteo meteorology for named sites and save as CSV."""
    mapping = {name: (float(i["lat"]), float(i["lon"])) for i in (params.get("sites") or []) if (name := str(i.get("site", "")).strip())}
    if not mapping:
        raise ValueError("give at least one site as {site, lat, lon}")
    frame = _mod("normet.io.openmeteo").fetch_openmeteo_timeseries(sites=mapping, date_from=str(params["date_from"]), date_to=str(params["date_to"]), variables=list(params.get("variables") or []) or None)
    folder = os.path.join(jobs().home, "meteo")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "openmeteo.csv")
    frame.to_csv(path, index=False)
    return {"path": path, "rows": int(len(frame))}


def _inversion(params: dict[str, Any]) -> dict[str, Any]:
    """Read a multi-receptor inversion folder's summary and optional CSVs."""
    pd, readings = _mods("pandas", "normet.agent.readings")
    folder = os.path.dirname(os.path.abspath(str(params["path"])))
    if not os.path.isfile(sp := os.path.join(folder, "summary.json")):
        raise FileNotFoundError(f"no summary.json beside {params['path']}")
    with open(sp, encoding="utf-8") as fh:
        if not isinstance(summary := json.load(fh), dict):
            raise ValueError("summary.json does not hold an object")
    mp, rp = os.path.join(folder, "site_metrics.csv"), os.path.join(folder, "regions.csv")
    return {"text": readings.inversion_reading(summary, site_metrics=pd.read_csv(mp) if os.path.isfile(mp) else None, regions=pd.read_csv(rp) if os.path.isfile(rp) else None)}


def _wind_frame(df: Any, ws_col: Any = None, wd_col: Any = None) -> tuple[Any, str | None, str | None, bool]:
    np, pd = _mods("numpy", "pandas")
    lower = {str(c).lower(): c for c in df.columns}
    u10, v10, ws_w, wd_w = lower.get("u10"), lower.get("v10"), (str(ws_col) if ws_col else ""), (str(wd_col) if wd_col else "")
    if ws_w in df.columns and wd_w in df.columns and not (u10 is not None and v10 is not None and {ws_w, wd_w} == {str(u10), str(v10)}):
        return df, ws_w, wd_w, False
    ws, wd = next((lower[n] for n in WIND_SPEED_NAMES if n in lower), None), next((lower[n] for n in WIND_DIRECTION_NAMES if n in lower), None)
    if ws is not None and wd is not None:
        return df, str(ws), str(wd), False
    if u10 is not None and v10 is not None:
        u, v = pd.to_numeric(df[u10], errors="coerce").astype(float), pd.to_numeric(df[v10], errors="coerce").astype(float)
        return df.assign(ws=np.hypot(u, v), wd=(np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0), "ws", "wd", True
    return df, None, None, False


def _polar_grid(df: Any, value_col: str, ws_col: str, wd_col: str, statistic: str, sectors: int, bins: int, ws_edges: Any = None) -> dict[str, Any]:
    np, pd = _mods("numpy", "pandas")
    wd, ws, vals = pd.to_numeric(df[wd_col], errors="coerce").to_numpy(dtype=float) % 360.0, pd.to_numeric(df[ws_col], errors="coerce").to_numpy(dtype=float), pd.to_numeric(df[value_col], errors="coerce").to_numpy(dtype=float)
    if not (ok := np.isfinite(wd) & np.isfinite(ws) & np.isfinite(vals)).any():
        return {"cells": [], "sectors": sectors, "speed_bins": bins, "statistic": statistic}
    wd, ws, vals, width = wd[ok], ws[ok], vals[ok], 360.0 / sectors
    sector = np.minimum((wd // width).astype(int), sectors - 1)
    edges = np.asarray(ws_edges, dtype=float) if ws_edges is not None else np.linspace(float(np.min(ws)), float(np.max(ws)) + 1e-9, bins + 1)
    band, agg_fn = np.clip(np.digitize(ws, edges) - 1, 0, bins - 1), {"mean": np.mean, "median": np.median, "p95": lambda a: np.percentile(a, 95), "max": np.max}[statistic]
    cells = [
        {"sector": si, "direction": round(si * width + width / 2.0, 1), "speed_band": bi, "speed": round(float((edges[bi] + edges[bi + 1]) / 2.0), 3), "mean": float(agg_fn(vals[m])) if (n := int((m := (sector == si) & (band == bi)).sum())) else None, "n": n}
        for si in range(sectors) for bi in range(bins)
    ]
    return {"cells": cells, "sectors": sectors, "speed_bins": bins, "speed_edges": [round(float(e), 3) for e in edges], "statistic": statistic}


def _polar(params: dict[str, Any]) -> dict[str, Any]:
    """Bin a pollutant by wind direction and speed into a polar grid."""
    df, ws_col, wd_col, derived = _wind_frame(_read_table(str(params["path"])), params.get("ws_col"), params.get("wd_col"))
    value_col, statistic = str(params.get("value_col", "value")), str(params.get("statistic") or "mean").lower()
    if statistic not in {"mean", "median", "p95", "max"}:
        raise ValueError(f"statistic must be mean, median, p95 or max, got {statistic!r}")
    if ws_col is None or wd_col is None:
        raise KeyError(f"no wind speed and direction in {params['path']} (ws and wd, or u10 and v10)")
    if value_col not in df.columns:
        raise KeyError(f"no column {value_col!r} in {params['path']}")
    return {**_polar_grid(df, value_col, ws_col, wd_col, statistic, max(4, int(params.get("sectors", 16))), max(2, int(params.get("speed_bins", 6)))), "ws_col": ws_col, "wd_col": wd_col, "derived": derived}


def _rose_share(direction: Any, values: Any, edges: Any, sectors: int) -> list[list[float]]:
    np, width = _mod("numpy"), 360.0 / sectors
    sector = (np.floor(((direction.to_numpy(dtype=float) % 360.0) + width / 2) / width).astype(int)) % sectors
    klass = np.clip(np.searchsorted(edges, values.to_numpy(dtype=float), side="right") - 1, 0, len(edges) - 2)
    counts = np.zeros((sectors, len(edges) - 1))
    np.add.at(counts, (sector, klass.astype(int)), 1)
    return [[round(float(v), 3) for v in row] for row in (100.0 * counts / max(1, counts.sum()))]


def _wind_view(params: dict[str, Any]) -> dict[str, Any]:
    """Compute wind rose, pollution rose, and polar plot grids for the Wind tab."""
    np, pd, plotting = _mods("numpy", "pandas", "normet.viz.plotting")
    frame, ws_col, wd_col, derived = _wind_frame(_read_table(str(params["path"])), params.get("ws_col"), params.get("wd_col"))
    if ws_col is None or wd_col is None:
        return {"has_wind": False, "derived": False}
    value_col, sectors = str(params.get("value_col") or "value"), max(4, int(params.get("sectors", 16)))
    ws, wd = pd.to_numeric(frame[ws_col], errors="coerce"), pd.to_numeric(frame[wd_col], errors="coerce")
    with_wind = ws.notna() & wd.notna()
    s_edges = plotting._class_edges(ws[with_wind], None)
    out: dict[str, Any] = {
        "has_wind": True, "ws_col": ws_col, "wd_col": wd_col, "derived": derived,
        "value_col": value_col if value_col in frame.columns else None, "sectors": sectors,
        "speed": {"sectors": sectors, "edges": [round(float(e), 3) for e in s_edges[:-1]], "share": _rose_share(wd[with_wind], ws[with_wind], s_edges, sectors)},
        "pollution": None, "polar": None,
    }
    if value_col in frame.columns and value_col not in (ws_col, wd_col):
        vals = pd.to_numeric(frame[value_col], errors="coerce")
        usable = with_wind & vals.notna()
        c_edges, ws_used = plotting._class_edges(vals[usable], None), ws[usable].to_numpy(dtype=float)
        p99 = float(np.nanpercentile(ws_used, 99)) if ws_used.size else 0.0
        out["pollution"] = {"sectors": sectors, "edges": [round(float(e), 3) for e in c_edges[:-1]], "share": _rose_share(wd[usable], vals[usable], c_edges, sectors)}
        out["polar"] = _polar_grid(frame, value_col, ws_col, wd_col, "mean", 36, 8, ws_edges=np.linspace(0.0, p99 if p99 > 0 else 1.0, 9))
    return out


# --------------------------------------------------------------- synthetic control (SCM)
def _scm_met_kwargs(params: dict[str, Any], backend: str) -> dict[str, Any]:
    """Give the deweathered backend the weather columns it should adjust for."""
    met_cols = _opt_csv(params.get("met_cols"))
    return {"covariates": met_cols} if backend == "deweathered" and met_cols else {}


def _scm_latlon(params: dict[str, Any], msg: str) -> tuple[str, str]:
    lat_col, lon_col = str(params.get("lat_col") or ""), str(params.get("lon_col") or "")
    if not lat_col or not lon_col:
        raise ValueError(msg)
    return lat_col, lon_col


def _scm_panel(params: dict[str, Any]) -> tuple[str, Any, str, str, str, list[str], str, str]:
    path, frame = str(params["path"]), _read_table(str(params["path"]))
    dc, uc, oc, treated = str(params.get("date_col") or "date"), str(params.get("unit_col") or "ID"), str(params.get("outcome_col") or "value"), str(params.get("treated") or "")
    donors = _opt_csv(params.get("donors")) or [str(u) for u in sorted(_mod("pandas").unique(frame[uc])) if str(u) != treated]
    return path, frame, dc, uc, oc, donors, str(params["cutoff"]), str(params.get("backend") or "ascm")


def _scm_common_kw(params: dict[str, Any], backend: str, *, donors: list[str] | None = None, include_treated: bool = True) -> dict[str, Any]:
    return {
        "date_col": str(params.get("date_col") or "date"), "unit_col": str(params.get("unit_col") or "ID"),
        "outcome_col": str(params.get("outcome_col") or "value"), "cutoff_date": str(params["cutoff"]),
        "donors": donors if donors is not None else (_opt_csv(params.get("donors")) or None),
        "scm_backend": backend, **({"treated_unit": str(params["treated"])} if include_treated else {}),
        **_scm_met_kwargs(params, backend),
    }


def _scm_placebo(params: dict[str, Any]) -> dict[str, Any]:
    """Run placebo-in-space or placebo-in-time reference distribution for SCM."""
    pd, causal, plac = _mods("pandas", "normet.causal", "normet.causal.placebo")
    path, cutoff, backend, place = str(params["path"]), str(params["cutoff"]), str(params.get("backend") or "ascm"), str(params.get("place") or "space")
    common = {**_scm_common_kw(params, backend), "post_agg": str(params.get("post_agg") or "mean"), "n_cores": _pos_int(params, "n_cores")}
    if place == "time":
        res = plac.placebo_in_time(_read_table(path), min_pre_period=int(params.get("min_pre_period") or 30), placebo_every=int(params.get("placebo_every") or 7), **common)
        band, treated, bands = res.get("ref_band_event_time"), res["treated"], None
        if res.get("placebos"):
            with contextlib.suppress(ValueError):
                bands = causal.effect_bands_time(res, level=0.95, method="quantile")["bands"]
        post = treated.loc[treated.index >= pd.Timestamp(cutoff)]
        if band is None or post.empty:
            out = post.reset_index()
        else:
            span = min(len(post), len(band))
            out = pd.DataFrame({"date": post.index[:span], "effect": post["effect"].to_numpy(dtype=float)[:span], **{d: band[s].to_numpy(dtype=float)[:span] for d, s in (("p10", "p10"), ("p90", "p90"), ("p2_5", "ci_lo"), ("p97_5", "ci_hi"))}})
            if bands is not None:
                for col in ("lower", "upper"):
                    out[col] = bands[col].reset_index(drop=True).reindex(range(span)).to_numpy(dtype=float)
        name = "scm_placebo_time.csv"
    else:
        res = plac.placebo_in_space(_read_table(path), max_pre_mspe_ratio=_opt_float(params, "max_pre_mspe_ratio"), **common)
        out = res["treated"].join(res["ref_band"][["mean", "p10", "p90", "p2_5", "p97_5"]], how="left").reset_index()
        out = out.rename(columns={out.columns[0]: "date"}) if str(out.columns[0]) != "date" else out
        extra = causal.effect_bands_space(res, level=0.95, method="quantile")[["lower", "upper"]].reset_index()
        out, name = out.merge(extra.rename(columns={str(extra.columns[0]): "date"}), on="date", how="left"), "scm_placebo_space.csv"
    written, rmspe = _write_beside(path, name, out), None
    if place == "space":
        with contextlib.suppress(Exception):
            test = causal.rmspe_ratio_test(res, cutoff)
            rank = _finite_json(test["rank"])
            rmspe = {"treated_ratio": _finite_json(test["treated_ratio"]), "p_value": _finite_json(test["p_value"]), "rank": int(rank) if rank is not None else None, "n_placebos": int(len(test["placebo_ratios"]))}
    return {"series": _series({"path": written}), "path": written, "p_value": _finite_json(res.get("p_value")), "n_placebos": len(res.get("placebos") or {}), "rmspe": rmspe}


def _scm_pre_trend(params: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the pre-trend test on a fitted SCM effect table."""
    out = _mod("normet.causal").pre_trend_test({"synthetic": _index_by_date(str(params["path"]), str(params.get("date_col") or "date"))}, str(params["cutoff"]), alpha=float(params.get("alpha") or 0.05), backend=params.get("backend"))
    return {"slope": _finite_json(out.slope), "p_value": _finite_json(out.p_slope), "drift": _finite_json(out.rmpe_drift), "n_pre": int(out.n_periods), "verdict": out.verdict, "se": _finite_json(out.se_slope), "se_type": out.se_type, "hac_lags": int(out.hac_lags)}


def _scm_honest_did(params: dict[str, Any]) -> dict[str, Any]:
    """Compute Rambachan-Roth HonestDiD sensitivity bounds on a fitted SCM path."""
    path = str(params["path"])
    out = _mod("normet.causal").honest_did_bounds(
        {"synthetic": _index_by_date(path, str(params.get("date_col") or "date"))}, str(params["cutoff"]),
        method=str(params.get("method") or "relative_magnitude"),
        m_grid=[float(v) for v in _opt_csv(params["m_grid"])] if params.get("m_grid") is not None else None,
        ci_level=float(params.get("ci_level") or 0.95), se=_opt_float(params, "se"), maxlags=_opt_int(params, "maxlags"), horizon=_opt_int(params, "horizon"),
    )
    points = [{"M": float(r.M), "id_low": float(r.id_low), "id_high": float(r.id_high), "ci_low": float(r.ci_low), "ci_high": float(r.ci_high), "contains_zero_id": bool(r.contains_zero_id), "contains_zero_ci": bool(r.contains_zero_ci)} for r in out.table.itertuples()]
    return _csv_table(path, "scm_honest_did.csv", out.table, points=points, method=out.method, ci_level=float(out.ci_level), n_pre=int(out.n_pre), n_post=int(out.n_post), **{k: _finite_json(getattr(out, k)) for k in ("att", "se", "breakdown_m", "breakdown_m_id", "reference_scale", "pre_slope")})


def _scm_staggered(params: dict[str, Any]) -> dict[str, Any]:
    """Run a staggered multi-unit synthetic control design and pooled event study."""
    pd, causal, path = _mod("pandas"), _mod("normet.causal"), str(params["path"])
    if not (treated := _opt_csv(params.get("treated"))):
        raise ValueError("name the staggered treated units first")
    cutoffs = params.get("cutoffs")
    if isinstance(cutoffs, str):
        entries = _opt_csv(cutoffs)
        cutoffs = dict(e.split("=", 1) for e in entries) if entries and all("=" in e for e in entries) else entries
    cutoffs = {str(k).strip(): str(v).strip() for k, v in cutoffs.items()} if isinstance(cutoffs, dict) else ([str(v) for v in cutoffs] if isinstance(cutoffs, (list, tuple)) else None)
    if not cutoffs:
        raise ValueError("name each treated unit's cutoff first")
    backend = str(params.get("backend") or "ascm")
    kw = _scm_met_kwargs(params, backend)
    summary = causal.run_scm_staggered(
        _read_table(path), treated_units=treated, cutoff_dates=cutoffs,
        date_col=str(params.get("date_col") or "date"), unit_col=str(params.get("unit_col") or "ID"),
        outcome_col=str(params.get("outcome_col") or "value"), donors=_opt_csv(params.get("donors")) or None,
        scm_backend=backend, post_agg=str(params.get("post_agg") or "mean"),
        include_not_yet_treated=bool(params.get("include_not_yet_treated", False)),
        horizon=_opt_int(params, "horizon"), max_permutations=int(params.get("max_permutations") or 2000),
        random_state=_opt_int(params, "random_state", 7_654_321), n_cores=_opt_int(params, "n_cores"), **kw,
    )
    ev = summary.attrs.get("event_study")
    ev = ev if isinstance(ev, pd.DataFrame) else pd.DataFrame(columns=["att", "se", "ci_low", "ci_high", "p_value", "n_units"])
    ev = ev if "event_time" in ev.columns else ev.reset_index()
    parts = [syn.reset_index().assign(unit=u)[["unit", *syn.reset_index().columns]] for u, syn in (summary.attrs.get("unit_effects") or {}).items()]
    evt_p = _write_beside(path, "scm_staggered_events.csv", ev, index=False)
    unit_p = _write_beside(path, "scm_staggered_units.csv", pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(), index=False)
    pooled, median = summary.loc[summary["unit"] == "mean"], summary.loc[summary["unit"] == "median"]
    points = [{"event_time": int(r.event_time), "att": _finite_json(r.att), "ci_low": _finite_json(r.ci_low), "ci_high": _finite_json(r.ci_high), "p_value": _finite_json(r.p_value), "n_units": int(r.n_units)} for r in ev.itertuples()]
    return _csv_table(path, "scm_staggered.csv", summary, events_path=evt_p, events_table=_load({"path": evt_p}), units_path=unit_p, events=points, n_units=len(treated), effect=_finite_json(pooled["effect"].iloc[0]) if not pooled.empty else None, p_value=_finite_json(pooled["p_value"].iloc[0]) if not pooled.empty else None, median_effect=_finite_json(median["effect"].iloc[0]) if not median.empty else None)


def _scm_all(params: dict[str, Any]) -> dict[str, Any]:
    """Fit every unit in turn as treated and rank post-cutoff ATT magnitudes."""
    np, pd = _mods("numpy", "pandas")
    path, uc, dc, cutoff, backend = str(params["path"]), str(params.get("unit_col") or "ID"), str(params.get("date_col") or "date"), str(params["cutoff"]), str(params.get("backend") or "ascm")
    all_units = _mod("normet.causal.batch").scm_all(_read_table(path), n_cores=_pos_int(params, "n_cores"), **_scm_common_kw(params, backend, include_treated=False))
    long_p = _write_beside(path, "scm_all_units.csv", all_units.reset_index(drop=True), index=False)
    att = all_units.loc[pd.to_datetime(all_units[dc]) >= pd.Timestamp(cutoff)].groupby(uc)["effect"].mean()
    sum_p = _write_beside(path, "scm_all_att.csv", att.sort_values(key=np.abs, ascending=False).rename("ATT").reset_index(), index=False)
    treated, labels, rank, pseudo_p = str(params.get("treated") or ""), [str(u) for u in att.index], None, None
    if in_batch := treated in labels:
        rank = int((np.abs(att.to_numpy(dtype=float)) >= abs(float(att.iloc[labels.index(treated)]))).sum())
        pseudo_p = rank / len(att) if len(att) else None
    return {"path": long_p, "summary_path": sum_p, "table": _load({"path": sum_p}), "pseudo_p": pseudo_p, "rank": rank, "n_units": int(len(att)), "treated_in_batch": in_batch}


def _scm_conformal(params: dict[str, Any]) -> dict[str, Any]:
    """Compute conformal ATT confidence interval (fixed weights or full refit)."""
    pd, causal = _mods("pandas", "normet.causal")
    refit = bool(params.get("refit"))
    if refit:
        out = causal.conformal_inference(_read_table(str(params.get("panel") or params["path"])), n_perm=int(params.get("n_perm") or 1000), **_scm_common_kw(params, str(params.get("backend") or "ascm")))
    else:
        frame, dc = _read_table(str(params["path"])), str(params.get("date_col") or "date")
        if dc in frame.columns:
            frame = frame.assign(**{dc: pd.to_datetime(frame[dc], errors="coerce")}).set_index(dc)
        out = causal.conformal_effect_interval({"synthetic": frame}, str(params["cutoff"]))
    return {**{k: float(out[k]) for k in ("att", "low", "high", "p_value")}, "n_post": int(out["n_post"]), **({"n_perm": int(out["n_perm"])} if refit else {}), "refit": refit}


def _scm_event_study(params: dict[str, Any]) -> dict[str, Any]:
    """Shift a fitted SCM effect path onto event time relative to cutoff."""
    np, pd = _mods("numpy", "pandas")
    path, dc = str(params["path"]), str(params.get("date_col") or "date")
    frame = _read_table(path)
    for req in (dc, "effect"):
        if req not in frame.columns:
            raise KeyError(f"no column {req!r} in {path}")
    frame = frame.assign(**{dc: pd.to_datetime(frame[dc], errors="coerce")})
    frame = frame.loc[frame[dc].notna()].sort_values(dc)
    post = np.asarray(frame[dc] >= pd.Timestamp(str(params["cutoff"])), dtype=bool)
    n_pre, n_post = int((~post).sum()), int(post.sum())
    et, cols = np.arange(-n_pre, n_post), [c for c in frame.columns if c != dc]
    written = _write_beside(path, "scm_event_study.csv", frame.assign(event_time=et)[["event_time", *cols]], index=False)
    return {"path": written, "rows": int(len(frame)), "shown": int(len(frame)), "n_pre": n_pre, "n_post": n_post, "x": [str(int(t)) for t in et], "columns": _df_to_arrays(frame, cols)}


def _scm_loo(params: dict[str, Any]) -> dict[str, Any]:
    """Compute leave-one-donor-out weight stability table."""
    path, frame, dc, uc, oc, donors, cutoff, _ = _scm_panel(params)
    if len(donors) < 2:
        raise ValueError("leave-one-donor-out needs at least two donors")
    return _csv_table(path, "scm_loo.csv", _mod("normet.causal").loo_weight_stability(frame, date_col=dc, unit_col=uc, outcome_col=oc, treated_unit=str(params["treated"]), cutoff_date=cutoff, donors=donors))


def _scm_uncertainty(params: dict[str, Any]) -> dict[str, Any]:
    """Compute jackknife or bootstrap donor-resampling bands around the SCM effect."""
    np, pd = _mods("numpy", "pandas")
    path, frame, _, _, _, donors, cutoff, backend = _scm_panel(params)
    method = str(params.get("method") or "jackknife")
    out = _mod("normet.causal").uncertainty_bands(frame, method=method, B=int(params.get("B") or 200), n_cores=_pos_int(params, "n_cores"), **_scm_common_kw(params, backend, donors=donors))
    treated, low, high = out["treated"], out.get("low"), out.get("high")
    if low is None or high is None or len(low) == 0 or low.isna().all():
        return {"series": None, "path": None, "method": method, "att": None, "pct_excluded": None, "n_post": 0}
    low_s, high_s = pd.Series(np.asarray(low, dtype=float), index=treated.index), pd.Series(np.asarray(high, dtype=float), index=treated.index)
    written = _write_beside(path, f"scm_uncertainty_{method}.csv", pd.DataFrame({"date": treated.index, "effect": treated["effect"].to_numpy(dtype=float), "low": low_s.to_numpy(dtype=float), "high": high_s.to_numpy(dtype=float)}), index=False)
    post = treated.index >= pd.Timestamp(cutoff)
    return {"series": _series({"path": written}), "path": written, "method": method, "att": float(treated.loc[post, "effect"].mean()), "pct_excluded": float(((low_s[post] > 0) | (high_s[post] < 0)).mean() * 100.0), "n_post": int(post.sum())}


def _scm_similarity(params: dict[str, Any]) -> dict[str, Any]:
    """Rank donor units by pre-cutoff correlation (weather removed when named) or Chronos embedding."""
    method, (path, frame, dc, uc, oc, donors, cutoff, _) = str(params.get("method") or "correlation"), _scm_panel(params)
    if method == "correlation":
        table = _mod("normet").select_donors(frame, date_col=dc, unit_col=uc, outcome_col=oc, met_cols=_opt_csv(params.get("met_cols")) or None, treated_unit=str(params["treated"]), cutoff_date=cutoff, donors=donors)
        table = table.rename(columns={"unit": uc}) if uc != "unit" else table
        return _csv_table(path, "scm_donor_similarity_correlation.csv", table, units=[str(u) for u in table[uc].tolist()], method=method)
    table = _mod("normet.gui._chronos").donor_similarity(frame, dc, uc, oc, str(params["treated"]), cutoff, device=params.get("device") or None)
    return _csv_table(path, "scm_donor_similarity.csv", table, units=[str(u) for u in table[uc].tolist()])


def _scm_donut(params: dict[str, Any]) -> dict[str, Any]:
    """Run donut-hole radius sensitivity refits excluding nearby donors."""
    pd, (path, frame, dc, uc, oc, donors, cutoff, backend) = _mod("pandas"), _scm_panel(params)
    lat_col, lon_col = _scm_latlon(params, "the donut-hole refits need the panel's latitude and longitude columns")
    radii = [float(r) for r in (params.get("radii_km") or params.get("radii") or [0.0, 25.0, 50.0, 100.0])]
    table = _mod("normet").donut_hole_sensitivity(frame, date_col=dc, unit_col=uc, outcome_col=oc, treated_unit=str(params["treated"]), cutoff_date=cutoff, donors=donors, lat_col=lat_col, lon_col=lon_col, radii_km=radii, min_donors=int(params.get("min_donors") or 3), scm_backend=backend or "ascm")
    points = [{"spec": str(r.get("spec", "")), "radius_km": float(r.get("radius_km", 0.0)), "att": None if (att := r.get("att")) is None or pd.isna(att) else float(att), "n_donors": int(r.get("n_donors", 0)), "n_dropped": int(r.get("n_dropped", 0))} for _, r in table.iterrows()]
    return _csv_table(path, "scm_donut_sensitivity.csv", table, points=points, n_specs=int(len(points)))


def _scm_screen(params: dict[str, Any]) -> dict[str, Any]:
    """Screen donors by spatial distance band and excluded compass sectors."""
    path, frame, _, uc, _, donors, _, _ = _scm_panel(params)
    lat_col, lon_col = _scm_latlon(params, "the donor screen needs the panel's latitude and longitude columns")
    res = _mod("normet").screen_donors(frame, donors, str(params["treated"]), unit_col=uc, lat_col=lat_col, lon_col=lon_col, min_distance_km=_opt_float(params, "min_distance_km"), max_distance_km=_opt_float(params, "max_distance_km"), exclude_sectors=[str(s) for s in (params.get("exclude_sectors") or [])] or None, n_sectors=int(params.get("n_sectors") or 8))
    return _csv_table(path, "scm_donor_screen.csv", res["summary"].reset_index(), kept=res["kept_donors"], dropped=res["dropped_donors"], reasons=res["reasons"])


def _panel_prepare(params: dict[str, Any]) -> dict[str, Any]:
    """Densify and coverage-screen a ragged panel for SCM fitting."""
    path, frame, dc, uc, oc, _, cutoff, _ = _scm_panel(params)
    panel = _mod("normet").prepare_panel(frame, date_col=dc, unit_col=uc, outcome_col=oc, cutoff_date=cutoff, treated_unit=_opt_s(params, "treated"), freq=str(params.get("freq") or "D"), split_interpolation=bool(params.get("split_interpolation", True)), **{k: params[k] for k in ("min_coverage", "date_from", "date_to", "max_donor_ratio", "max_gap") if params.get(k) is not None})
    units = int(panel[uc].nunique())
    return _csv_table(path, "scm_prepared_panel.csv", panel, units=units, rows_per_unit=int(len(panel) // max(units, 1)), donor_ratio=float(panel.attrs.get("donor_ratio", float("nan"))), n_donors=int(panel.attrs.get("n_donors", 0)))


def _scm_spatial(params: dict[str, Any]) -> dict[str, Any]:
    """Summarise each donor's distance, bearing, and compass coverage."""
    causal, (path, frame, _, uc, _, donors, _, _) = _mod("normet.causal"), _scm_panel(params)
    lat_col, lon_col = _scm_latlon(params, "name the panel's latitude and longitude columns first")
    table = causal.donor_spatial_summary(frame, donors, str(params["treated"]), unit_col=uc, lat_col=lat_col, lon_col=lon_col)
    return _csv_table(path, "scm_donor_layout.csv", table.reset_index(), summary=causal.spatial_summary(table, n_donors=len(donors)))


# ------------------------------------------------------- trajectory, HYSPLIT & stations
def _glob_tdumps(params: dict[str, Any]) -> list[str]:
    if not (pattern := _opt_str(params, "tdumps")):
        raise ValueError("name the tdump files or a glob first")
    if not (paths := sorted(glob(pattern))):
        raise ValueError(f"no tdump files matched {pattern!r}")
    return paths


def _region_file_entries(params: dict[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if isinstance(raw := params.get("region_files"), list):
        for item in raw:
            path = str((item.get("path") if isinstance(item, dict) else item) or "").strip()
            name = str(item.get("name") or "").strip() if isinstance(item, dict) else ""
            if path:
                entries.append({"name": name or os.path.splitext(os.path.basename(path))[0], "path": path, "legacy": False})
    if not entries and params.get("region_file"):
        path = str(params["region_file"]).strip()
        entries.append({"name": os.path.splitext(os.path.basename(path))[0], "path": path, "legacy": True})
    return entries


def _merged_source_regions(params: dict[str, Any]) -> dict[str, Any] | None:
    if not (entries := _region_file_entries(params)):
        return None
    load_sr, regions = _mod("normet").load_source_regions, {}
    for e in entries:
        loaded = load_sr(e["path"])
        if e["legacy"]:
            regions.update(loaded)
        elif len(loaded) == 1:
            regions[e["name"]] = next(iter(loaded.values()))
        else:
            regions.update({f"{e['name']}_{feat}": geom for feat, geom in loaded.items()})
    return regions or None


def _hysplit_physics(params: dict[str, Any], *, horizons: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = _pick_opts(params, (("blh_factor", None, float), ("min_blh_m", None, float), ("decay_hours", None, float), ("scavenging_coeff", None, float)))
    if "blh_coupled" in params:
        out["blh_coupled"] = bool(params["blh_coupled"])
    if "fallback_height_m" in params:
        out["fallback_height_m"] = None if params["fallback_height_m"] is None else float(params["fallback_height_m"])
    if horizons and isinstance(raw_h := params.get("horizons_h"), list) and raw_h:
        if any(not isinstance(p, list) or len(p) != 2 for p in raw_h):
            raise ValueError("horizons_h wants [start, end] hour pairs")
        out["horizons_h"] = tuple((float(p[0]), float(p[1])) for p in raw_h)
    return out


def _tdump_endpoints(params: dict[str, Any]) -> Any:
    return _mod("normet").read_trajectory_endpoints(_glob_tdumps(params), min_hours=float(params["min_hours"]) if params.get("min_hours") else None)


def _trajectory_features(params: dict[str, Any]) -> dict[str, Any]:
    """Build a receptor-time trajectory feature table from HYSPLIT tdumps."""
    paths = _glob_tdumps(params)
    frame = _mod("normet").build_trajectory_features(paths, source_regions=_merged_source_regions(params), prefix=str(params.get("prefix") or "traj_"), physics=bool(params.get("physics")), min_hours=float(params["min_hours"]) if params.get("min_hours") else None, **_hysplit_physics(params))
    frame.index.name = frame.index.name or "date"
    return _csv_table(paths[0], "trajectory_features.csv", frame, index=True, rows=int(len(frame)), features=int(frame.shape[1]))


def _footprint_matrix(params: dict[str, Any]) -> dict[str, Any]:
    """Build a time x region footprint matrix from tdump endpoints and source regions."""
    if not (entries := _region_file_entries(params)):
        _glob_tdumps(params)
        raise ValueError("name the source-region file first")
    matrix = _mod("normet").build_footprint_matrix(_tdump_endpoints(params), _merged_source_regions(params), **_hysplit_physics(params, horizons=False))
    return _csv_table(entries[0]["path"], "footprint_matrix.csv", matrix.reset_index(), times=int(len(matrix)), regions=[str(c) for c in matrix.columns])


def _source_inversion(params: dict[str, Any]) -> dict[str, Any]:
    """Invert a time x region footprint matrix against an observed series."""
    pd, nm = _mods("pandas", "normet")
    if not (matrix_path := str(params.get("footprints") or params.get("matrix") or "").strip()):
        raise ValueError("build the footprint matrix first")
    if not (series_path := _opt_str(params, "series")):
        raise ValueError("choose the observed series first")
    matrix, series, dc = _read_table(matrix_path), _read_table(series_path), str(params.get("date_col") or "date")
    for frame in (matrix, series):
        if dc in frame.columns:
            frame[dc] = pd.to_datetime(frame[dc], errors="coerce")
    alpha = params.get("alpha")
    if isinstance(alpha, str):
        t = alpha.strip()
        if "," in t:
            alpha = [float(p) for p in t.split(",") if p.strip()]
        elif t and t.lower() != "auto":
            try:
                alpha = float(t)
            except ValueError:
                raise ValueError(f"alpha must be 'auto', one value, or comma-separated candidates, got {t!r}") from None
        else:
            alpha = "auto"
    kw: dict[str, Any] = {
        "value_col": _opt_s(params, "value_col"), "date_col": dc, "alpha": "auto" if alpha is None else alpha,
        "non_negative": bool(params.get("non_negative", True)), "n_bootstrap": _opt_int(params, "n_bootstrap", 200),
        "seed": _opt_int(params, "seed", 7_654_321),
        **{k: params[k] for k in ("block_length", "window_days", "step_days", "min_window_obs") if params.get(k) is not None},
        **({"region_cols": rc} if (rc := _opt_csv(params.get("region_cols"))) else {}),
    }
    res = nm.invert_source_footprints(matrix, series, **kw)
    regions = res.regions.sort_values("mean_contribution", ascending=False)
    reg_p = _write_beside(series_path, "source_inversion_regions.csv", regions, index=False)
    con_p = _write_beside(series_path, "source_inversion_contributions.csv", res.contributions)
    roll_p = _write_beside(series_path, "source_inversion_rolling_beta.csv", res.rolling_beta) if res.rolling_beta is not None else None
    top = regions.iloc[0] if len(regions) else None
    summary = {**{k: _finite_json(getattr(res, k)) for k in ("intercept", "alpha", "r2", "rmse")}, "n_obs": int(res.n_obs), "n_regions": int(len(res.regions)), "top_region": None if top is None else str(top["region"]), "top_share_of_transport": None if top is None else _finite_json(top["share_of_transport"]), "window_days": params.get("window_days"), "step_days": params.get("step_days")}
    sum_p = _write_json(os.path.join(os.path.dirname(os.path.abspath(series_path)), "source_inversion_summary.json"), summary)
    return _file_table(reg_p, contributions_path=con_p, contributions_table=_load({"path": con_p}), rolling_path=roll_p, rolling_table=_load({"path": roll_p}) if roll_p else None, series=_series({"path": con_p}), summary_path=sum_p, top_share=summary["top_share_of_transport"], rolling_rows=0 if res.rolling_beta is None else int(len(res.rolling_beta)), **{k: summary[k] for k in ("intercept", "alpha", "r2", "rmse", "n_obs", "n_regions", "top_region")})


def _world_benchmark(params: dict[str, Any]) -> dict[str, Any]:
    """Run synthetic F1-F6 world-model benchmark or interaction sweep."""
    pd, cfg, bm = _mods("pandas", "normet.utils._config", "normet.world_model.benchmarks")
    methods = _opt_csv(params.get("methods")) or ["raw_linear", "log1p_linear", "separable_wm"]
    if unknown := [m for m in methods if m not in {"raw_linear", "log1p_linear", "raw_gam", "log1p_gam", "separable_wm", "torch_wm"}]:
        raise ValueError(f"unknown method(s): {', '.join(unknown)}")
    kw: dict[str, Any] = {"methods": methods, "n_days": int(params.get("n_days") or 45), "n_samples": int(params.get("n_samples") or 80), "seed": _opt_int(params, "seed", cfg.DEFAULT_SEED), "normalise_method": str(params.get("normalise_method") or "auto")}
    sweep = bool(params.get("sweep"))
    if sweep:
        frame, group_col = bm.benchmark_interaction_sweep(lambdas=[float(v) for v in (_opt_csv(params.get("lambdas")) or [0.0, 0.25, 0.5, 0.75, 1.0])], floor_clip_quantile=float(params.get("floor_clip_quantile") or 0.0), **kw), "interaction_lambda"
    else:
        frame, group_col = bm.benchmark_world_models(noise_sd=_opt_float(params, "noise_sd", 1.2), **({"families": fam} if (fam := _opt_csv(params.get("families"))) else {}), **kw), "family"
    folder = _opt_str(params, "folder") or os.path.join(jobs().home, "world_benchmark")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "world_benchmark.csv")
    frame.to_csv(path, index=False)
    best = [{"group": str(k), "family": str(r["family"]), "method": str(r["method"]), "nrmse_pct": _finite_json(r["nrmse_pct"]), "event_recovery_pct": _finite_json(r["event_recovery_pct"])} for k, g in frame.groupby(group_col) for r in [g.loc[pd.to_numeric(g["nrmse_pct"], errors="coerce").idxmin()]]]
    families_out = [str(v) for v in frame["family"].unique()]
    sum_p = _write_json(os.path.join(folder, "world_benchmark_summary.json"), {"sweep": sweep, "rows": int(len(frame)), "families": families_out, "methods": methods, "n_days": kw["n_days"], "n_samples": kw["n_samples"], "seed": kw["seed"], "best": best})
    return _file_table(path, summary_path=sum_p, rows=int(len(frame)), families=families_out, methods=methods, sweep=sweep, best=best)


def _receptor_grid(params: dict[str, Any]) -> dict[str, Any]:
    """Compute a WCWT/WPSCF gridded receptor map from tdump endpoints and one series."""
    series_path = str(params["series"])
    grid = _mod("normet").gridded_receptor_model(_tdump_endpoints(params), _read_table(series_path), method=str(params.get("method") or "wcwt"), value_col=_opt_s(params, "value_col"), date_col=str(params.get("date_col") or "date"), grid_res=float(params.get("grid_res") or 0.5), min_count=int(params.get("min_count") or 1), **_hysplit_physics(params, horizons=False))
    table = grid.to_dataframe()
    written = _write_beside(series_path, f"receptor_grid_{grid.method}.csv", table, index=False)
    meta = {"method": grid.method, "receptor_lat": float(grid.receptor_lat), "receptor_lon": float(grid.receptor_lon), "n_matched": int(grid.n_matched_trajectories)}
    sum_p = _write_json(os.path.splitext(written)[0] + ".json", {**meta, "grid_res": float(grid.lon_edges[1] - grid.lon_edges[0])})
    return _file_table(written, summary_path=sum_p, n_cells=int(len(table)), **meta)


def _hysplit_met_files(params: dict[str, Any]) -> list[str]:
    if isinstance(explicit := params.get("met_files"), list) and explicit:
        return [str(p) for p in explicit]
    if not (folder := _opt_str(params, "met_dir")):
        raise ValueError("name the meteorology folder or files")
    skip = ("tdump", "CONTROL", "SETUP.CFG", "hysplit_features.csv")
    return sorted(p for p in glob(os.path.join(os.path.expanduser(folder), "*")) if os.path.isfile(p) and not os.path.basename(p).startswith(skip))


def _hysplit_missing(params: dict[str, Any]) -> dict[str, Any]:
    """List GDAS1 weekly files missing for the requested HYSPLIT window."""
    pd, traj = _mods("pandas", "normet.io.trajectory")
    met_files, start, end = _hysplit_met_files(params), pd.Timestamp(str(params["date_from"])) - pd.Timedelta(hours=int(params.get("hours_back") or 0)), pd.Timestamp(str(params["date_to"]))
    missing = traj._missing_gdas1_files(met_files, start, end)
    return {"missing": missing, "known": missing is not None, "have": len(met_files), "window_start": start.isoformat(), "window_end": end.isoformat()}


def _gdas1_fetch(params: dict[str, Any]) -> dict[str, Any]:
    files = _mod("normet").fetch_gdas1(str(params["date_from"]), str(params["date_to"]), str(params["cache_dir"]), overwrite=bool(params.get("overwrite")), on_missing=str(params.get("on_missing") or "warn"))
    return {"files": files, "count": len(files)}


def _back_trajectories(params: dict[str, Any]) -> dict[str, Any]:
    """Run HYSPLIT back-trajectories per site and write aggregated trajectory features."""
    pd, nm, traj = _mods("pandas", "normet", "normet.io.trajectory")
    if not (exe := _opt_str(params, "hysplit_exec")):
        raise ValueError("name the hyts_std executable")
    if not (met_files := _hysplit_met_files(params)):
        raise ValueError("no meteorology files found")
    stamps = pd.to_datetime([str(t) for t in times]) if isinstance(times := params.get("times"), list) and times else pd.date_range(pd.Timestamp(str(params["date_from"])).floor("h"), pd.Timestamp(str(params["date_to"])).ceil("h"), freq=f"{max(1, int(params.get('step_h') or 1))}h")
    if len(stamps) == 0:
        raise ValueError("no receptor times")
    receptors = [(str(s.get("site") or f"site_{i + 1}"), float(s["lat"]), float(s["lon"])) for i, s in enumerate(sites)] if isinstance(sites := params.get("sites"), list) and sites else [(str(params.get("site") or "receptor"), float(params["lat"]), float(params["lon"]))]
    work_root = os.path.expanduser(wd) if (wd := _opt_str(params, "work_dir")) else os.path.join(jobs().home, "hysplit")
    os.makedirs(work_root, exist_ok=True)
    hours_back, heights = int(params.get("hours_back") or 72), params.get("heights_m")
    common: dict[str, Any] = {
        "met_files": met_files, "hysplit_exec": exe, "height_m": float(params.get("height_m") or 500.0),
        "heights_m": [float(h) for h in heights] if isinstance(heights, list) and heights else None,
        "hours_back": hours_back, "source_regions": _merged_source_regions(params),
        "prefix": str(params.get("prefix") or "traj_"), "physics": bool(params.get("physics", True)),
        "min_hours": float(params["min_hours"]) if params.get("min_hours") else None,
        "n_workers": max(1, int(params.get("n_workers") or 1)), "timeout": int(params.get("timeout") or 600),
        **({"diagnostics": [str(d) for d in diag]} if isinstance(diag := params.get("diagnostics"), list) else {}),
        **_hysplit_physics(params),
    }
    frames = []
    for i, (name, lat, lon) in enumerate(receptors):
        safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name) or "site"
        if (frame := nm.run_back_trajectories(stamps, lat, lon, work_dir=os.path.join(work_root, f"{i:02d}_{safe}"), **common)) is not None and not frame.empty:
            frame = frame.copy()
            frame.insert(0, "site", name)
            frames.append(frame)
    if not frames:
        raise ValueError("HYSPLIT wrote no trajectories; check the executable and met files")
    table, written = (pd.concat(frames) if len(frames) > 1 else frames[0]), os.path.join(work_root, "hysplit_features.csv")
    table.to_csv(written)
    missing = traj._missing_gdas1_files(met_files, pd.Timestamp(stamps.min()) - pd.Timedelta(hours=hours_back), pd.Timestamp(stamps.max()))
    return _file_table(written, rows=int(len(table)), features=int(len(table.columns)), sites=len(frames), tdumps=len(sorted(glob(os.path.join(work_root, "**", "tdump_*"), recursive=True))), missing=missing)


def _station_args(params: dict[str, Any]) -> tuple[Any, str, Any, str, Any, list[str]]:
    sio, picked = _mod("normet.io.stations"), _opt_csv(params.get("pollutants"))
    pollutants = ([p for p in sio.POLLUTANTS if p in picked] + [p for p in picked if p not in sio.POLLUTANTS]) if picked else [p for p in sio.POLLUTANTS if p in sio.DEFAULT_POLLUTANTS]
    return sio, str(params.get("provider") or "uk"), params.get("source"), str(params.get("country") or ""), params.get("api_key"), pollutants


def _station_list(params: dict[str, Any]) -> dict[str, Any]:
    """Query monitoring stations for a provider and cache the picker table."""
    sio, prov, src, ctry, key, pols = _station_args(params)
    frame = sio.find_stations(prov, str(src) if src else None, ctry, pols, str(key) if key else None)
    return _file_table(_beside_result("stations", "stations", frame, {"kind": "stations", "provider": prov, "source": src, "country": ctry, "pollutants": pols}), rows=int(len(frame)), provider=prov, pollutants=pols)


def _station_fetch(params: dict[str, Any]) -> dict[str, Any]:
    """Download station observations and merge with Open-Meteo or CDS meteorology."""
    sio, prov, src, ctry, key, pols = _station_args(params)
    if st_path := params.get("stations_path"):
        frame, raw_codes = _read_table(str(st_path)), params.get("codes")
        if codes := _opt_csv(raw_codes.replace("\n", ",") if isinstance(raw_codes, str) else raw_codes):
            frame = frame.loc[frame["code"].astype(str).isin(codes)]
        sites = frame.drop_duplicates("code")[["site", "code", "lat", "lon"]].to_dict("records")
    elif params.get("stations"):
        sites = [dict(s) for s in params["stations"]]
    else:
        raise ValueError("give the station list written by `station_list` and its codes")
    if not sites:
        raise ValueError("no station in the list matches the chosen codes")
    met, d_from, d_to = str(params.get("met") or "openmeteo"), str(params["date_from"]), str(params["date_to"])
    out = sio.fetch_stations(sites, pols, d_from, d_to, sio.MET_CDS if met == "cds" else sio.MET_OPEN_METEO, prov, str(src) if src else None, ctry, str(key) if key else None)
    path = _beside_result("stations", "station_data", out, {"kind": "station_data", "provider": prov, "source": src, "country": ctry, "pollutants": pols, "met": met, "from": d_from, "to": d_to, "stations": [str(s["site"]) for s in sites]})
    return _file_table(path, rows=int(len(out)), stations=len({str(s["site"]) for s in sites}), pollutants=[c for c in out.columns if c in sio.POLLUTANTS], met=met)


# ----------------------------------------- readings, trend, causal physics & world model
def _readings(params: dict[str, Any]) -> dict[str, Any]:
    """Generate the engine's textual reading of a result CSV according to *kind*."""
    pd, R = _mods("pandas", "normet.agent.readings")
    kind, path = str(params.get("kind", "normalised")), str(params["path"])
    df = pd.read_csv(path)
    direct = {"normalised": R.normalised_reading, "do_all": R.normalised_reading, "deweather": R.normalised_reading, "decomposition": R.decomposition_reading, "decompose": R.decomposition_reading, "interactions": R.shapley_interactions_reading, "shapley_interactions": R.shapley_interactions_reading, "events": R.events_reading, "cv": R.cv_reading}
    if fn := direct.get(kind):
        return {"text": fn(df)}
    if kind in ("scm", "scm_diagnostics"):
        return {"text": R.scm_reading(df, cutoff) if (cutoff := str(params.get("cutoff") or "")) else ""}
    if kind == "world_model":
        sp = os.path.join(os.path.dirname(os.path.abspath(path)), "world_model_summary.json")
        return {"text": R.world_model_reading(df, _read_object(sp) if os.path.isfile(sp) else None)}
    return {"text": R.data_reading(df, name=path.rsplit("/", 1)[-1])}


def _methods(params: dict[str, Any]) -> dict[str, Any]:
    info = dict(params.get("info") or {})
    ran = {step: dict(call) for step, call in (info.get("ran") or {}).items()}
    if (fit := ran.get("build_model")) is not None and fit.get("backend") != "world_model" and not fit.get("model_config"):
        fit["model_config"] = {"n_trials": _mod("normet.backends.lgb_backend")._DEFAULT_CONFIG["n_trials"]} if fit.get("backend") == "lightgbm" else dict(_FLAML_SEARCH)
    if (dml := ran.get("dml_normalise_frame")) is not None:
        sc = _mod("normet.pipeline.do_all").SingleConfig
        dml.setdefault("cutoff_days", sc.dml_cutoff_days)
        dml.setdefault("n_splits", sc.cv_folds)
    return {"text": _mod("normet.gui.methods").methods_paragraph({**info, "ran": ran}, str(params.get("lang", "en"))) or ""}


def _materialise(params: dict[str, Any]) -> dict[str, Any]:
    """Write a bundled example table once as CSV under the jobs folder."""
    key = str(params.get("example"))
    if (spec := _mod("normet.gui._examples").EXAMPLES.get(key)) is None:
        raise ValueError(f"no example {key!r}")
    folder = os.path.join(jobs().home, "examples")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{key}.csv")
    if not os.path.exists(path):
        spec.load().to_csv(path + ".part", index=False)
        os.replace(path + ".part", path)
    return {"path": path, "rows": int(len(spec.load()))}


def _trend(params: dict[str, Any]) -> dict[str, Any]:
    """Run Mann-Kendall / Theil-Sen trend test with optional block bootstrap."""
    pd, nm = _mods("pandas", "normet")
    column = str(params.get("column", "normalised"))
    series = _load_dated_series(str(params["path"]), column)
    if str(params.get("aggregate") or "none") == "monthly":
        if not isinstance(series.index, pd.DatetimeIndex):
            raise ValueError("monthly aggregation needs a datetime index")
        series = series.resample("ME").mean().dropna()
    kw = {**_pick_opts(params, (("seasonal_period", None, lambda v: "auto" if str(v).strip().lower() == "auto" else int(v)), ("block_length", None, int), ("n_bootstrap", None, int), ("seed", None, int))), **({"replicate_estimator": str(params["estimator"])} if params.get("estimator") else {}), **({"bootstrap_scheme": str(params["bootstrap_scheme"])} if params.get("bootstrap_scheme") else {})}
    res = nm.trend(series, name=column, **kw)
    slope, bl, bh = res.slope, res.boot_ci_low, res.boot_ci_high
    low, high, src = (bl * 365.25, bh * 365.25, "bootstrap") if slope.slope_per_year is not None and bl is not None and bh is not None else (slope.ci_low_per_year, slope.ci_high_per_year, "theil-sen")
    return {"text": str(res), "slope_per_year": slope.slope_per_year, "p_value": res.test.p, "autocorrelated": bool(res.ar_autocorrelated), "boot_ci_low": bl, "boot_ci_high": bh, "ci_low_per_year": low, "ci_high_per_year": high, "ci_source": src}


def _anomaly_scores(params: dict[str, Any]) -> dict[str, Any]:
    """Compute classical per-timestamp anomaly scores and save as a chartable strip."""
    pd, nm = _mods("pandas", "normet")
    path, column, method = str(params["path"]), str(params.get("column") or ""), str(params.get("method") or "iqr")
    if method not in ("iqr", "isolation", "stl_residual"):
        raise ValueError(f"the score strip draws the classical methods, not {method!r}")
    frame = _read_table(path)
    if (dc := _time_column(frame)) is not None:
        work = frame.drop(columns=[dc]).set_index(pd.to_datetime(frame[dc], errors="coerce"))
    elif isinstance(frame.index, pd.DatetimeIndex):
        work = frame.copy()
    else:
        raise ValueError("the table has no timestamp column to score")
    if column == "long-term" and column not in work.columns:
        work["long-term"] = nm.long_term_series(work).to_numpy()
    if not column or column not in work.columns:
        raise ValueError(f"no column {column!r} in {path}")
    work.index = pd.to_datetime(work.index, errors="coerce")
    work, seed = work.loc[work.index.notna()].sort_index(), int(params["seed"]) if params.get("seed") is not None else 7_654_321
    scores = nm.anomaly_scores(work, value_col=column, method=method, seed=seed)
    out, threshold = pd.DataFrame({"date": scores.index, "score": scores.to_numpy(dtype=float)}), _opt_float(params, "threshold")
    if threshold is not None:
        out["threshold"] = threshold
    written = _beside_result("anomaly_scores", "anomaly_scores", out, {"kind": "anomaly_scores", "source": path, "column": column, "method": method, "seed": seed, "threshold": threshold})
    return {"path": written, "rows": int(len(out)), "method": method, "column": column, "series": _series({"path": written})}


def _trend_breaks(params: dict[str, Any]) -> dict[str, Any]:
    """Detect piecewise-linear trend regime breaks on one result column."""
    nm, readings, column = _mod("normet"), _mod("normet.agent.readings"), str(params.get("column", "normalised"))
    res = nm.detect_trend_breaks(_load_dated_series(str(params["path"]), column), name=column, max_segments=int(params.get("max_segments", 2)), n_bootstrap=int(params.get("n_bootstrap", 500)), seed=int(params.get("seed", 7_654_321)), alpha=float(params.get("alpha", 0.05)))
    segments = [{"start": "" if s is None else str(s), "end": "" if e is None else str(e), "n": int(seg.n), "slope": float(seg.slope), "slope_per_year": None if seg.slope_per_year is None else float(seg.slope_per_year), "ci_low": float(seg.ci_low), "ci_high": float(seg.ci_high)} for s, e, seg in zip(res.starts, res.ends, res.segments, strict=True)]
    return {"text": readings.trend_breaks_reading(res, column), "n_segments": int(res.n_segments), "p_value": None if res.p_value is None else float(res.p_value), "significant": bool(res.significant), "best_break": "" if res.best_break is None else str(res.best_break), "segments": segments}


def _met_features(params: dict[str, Any]) -> dict[str, Any]:
    """Add physics, memory, and nocturnal stability / HDD-CDD features to a table."""
    path, frame, tau = str(params["path"]), _read_table(str(params["path"])), float(params.get("residence_tau_hours", 12.0))
    before = [str(c) for c in frame.columns]
    extra: dict[str, Any] = {**_pick_opts(params, (("upper_height_m", None, float), ("heating_base_c", None, float), ("cooling_base_c", None, float))), **({"include_stability": True} if params.get("include_stability") else {}), **{k: str(params[k]) for k in ("upper_temp_col", "net_lw_col") if params.get(k)}}
    enriched = _mod("normet.utils.featureeng").add_met_physics_features(frame, include_memory=bool(params.get("include_memory")), residence_tau_hours=tau, group_col=_opt_s(params, "group_col"), temp_unit=str(params.get("temp_unit") or "auto"), **extra)
    added = [str(c) for c in enriched.columns if str(c) not in before]
    out = _beside_result("features", path, enriched, {"source": os.path.abspath(path), "added": added, "include_memory": bool(params.get("include_memory")), "include_stability": bool(params.get("include_stability")), "residence_tau_hours": tau, "rows": int(len(enriched))})
    return {"path": out, "source": path, "rows": int(len(enriched)), "added": added}


def _multiscale(params: dict[str, Any]) -> dict[str, Any]:
    """Compute fast/meso/slow rolling normalisation bands and differences against Y_inf."""
    pd, ms, run = _mod("pandas"), _mod("normet.gui._multiscale"), _load_run(str(params["run"]))
    covariates = [c for c in [str(x) for x in (params.get("covariates") or _opt_csv((run.metadata.get("config") or {}).get("covariates")))] if c in run.df_prep.columns]
    if not covariates:
        raise ValueError("the run archive names no covariates present in its prepared table")
    result = pd.read_csv(str(params["result"]), index_col=0, parse_dates=True)
    col = str(params.get("normalised_col", "normalised"))
    col = "value" if col not in result.columns and "value" in result.columns else col
    if col not in result.columns:
        raise ValueError(f"the result table has no {col!r} column to use as Y_inf")
    bands = ms.compute_multiscale(df_prep=run.df_prep, model=run.model, covariates=covariates, variables_resample=[str(v) for v in params["variables"]] if params.get("variables") else None, y_inf=pd.to_numeric(result[col], errors="coerce").dropna(), fast_days=int(params.get("fast_days", 14)), meso_days=int(params.get("meso_days", 90)), slow_days=int(params.get("slow_days", 365)), n_samples=int(params.get("n_samples", 100)), n_cores=1, seed=int(params.get("seed", 7_654_321)))
    drawn = pd.DataFrame({k: bands[k] for k in ("Y_fast", "Y_meso", "Y_slow", "Y_inf", "D_fast", "D_meso", "D_slow") if bands.get(k) is not None}).sort_index()
    drawn.index.name = "date"
    path = _write_beside(str(params["result"]), "multiscale.csv", drawn.reset_index())
    sigmas = {k: float(bands[k].std()) for k in ("D_fast", "D_meso", "D_slow") if bands.get(k) is not None}
    return {"path": path, "series": _series({"path": path}), "bands": [{"key": k, "sigma": v} for k, v in sigmas.items()], "dominant": max(sigmas, key=lambda k: sigmas[k]) if sigmas else None, "fast_days": int(bands["fast_days"]), "meso_days": int(bands["meso_days"]), "slow_days": int(bands["slow_days"]), "notes": [str(n) for n in bands.get("notes") or []]}


def _diagnose(params: dict[str, Any]) -> dict[str, Any]:
    """Compute the separability certificate plus directional support, Trap 1 mediation, and Trap 3 EIV audits."""
    pd, nm, readings, run = _mod("pandas"), _mod("normet"), _mod("normet.agent.readings"), _load_run(str(params["run"]))
    run_prep = run.df_prep if isinstance(getattr(run, "df_prep", None), pd.DataFrame) else None
    meta = getattr(run, "metadata", None)
    extra = meta.get("extra") if isinstance(meta, dict) and isinstance(meta.get("extra"), dict) else {}
    saved_pool = extra.get("resample_data")
    df_met = _read_table(str(params["met_path"])) if params.get("met_path") else run_prep
    if df_met is None:
        raise ValueError("diagnose requires run.df_prep or met_path")
    resample_df = _read_table(str(params["resample_path"])) if params.get("resample_path") else (_read_table(str(saved_pool)) if saved_pool and os.path.isfile(str(saved_pool)) else None)
    met_cols = [str(c) for c in (params.get("met_cols") or [])] or None
    train_df = _read_table(str(params["train_path"])) if params.get("train_path") else None
    if train_df is None and run_prep is not None and (params.get("met_path") or resample_df is not None):
        tr_cand = run_prep
        if "set" in run_prep.columns:
            tr_m = run_prep["set"].astype(str).str.strip().str.lower() == "training"
            if bool(tr_m.any()):
                tr_cand = run_prep.loc[tr_m]
        probe_cols = met_cols or [c for c in df_met.columns if pd.api.types.is_numeric_dtype(df_met[c])]
        if len(tr_cand) > 0 and any(c in tr_cand.columns and pd.api.types.is_numeric_dtype(tr_cand[c]) for c in probe_cols):
            train_df = tr_cand
    diag = nm.diagnose_normalisation(pd.read_csv(str(params["result"]), index_col=0, parse_dates=True), df_met, met_cols=met_cols, normalised_col=str(params.get("normalised_col", "normalised")), observed_col=str(params.get("observed_col", "observed")), resample_df=resample_df, train_df=train_df, model=getattr(run, "model", None), nonlinear_mrf=not bool(params.get("no_nonlinear")), audit_mediation=bool(params.get("audit_mediation", True)), audit_eiv=bool(params.get("audit_eiv", True)), temp_col=_opt_s(params, "temp_col"), seed=int(params.get("seed", 7_654_321)))
    return {"text": readings.separability_report(diag, str(params.get("language") or "en")), "summary": [{"metric": str(r["metric"]), "value": str(r["value"])} for _, r in diag.summary().iterrows()], "mrf_linear": float(diag.mrf_linear), "mrf_nonlinear": None if diag.mrf_nonlinear is None else float(diag.mrf_nonlinear), "pool_support_fraction": _finite_json(diag.pool_support_fraction), "pool_extrapolation_rate": _finite_json(diag.pool_extrapolation_rate), "train_support": _finite(_clean_dict(diag.train_support)), "thermal_mediation": _clean_dict(getattr(diag, "thermal_mediation", None)), "diurnal_eiv": _clean_dict(getattr(diag, "diurnal_eiv", None)), "warnings": [str(w) for w in diag.warnings]}


def _audit_reply(res: Any, grade_key: str, grade_attr: str, metrics: tuple[str, ...]) -> dict[str, Any]:
    return {"text": res.summary(), grade_key: getattr(res, grade_attr), **{m: _finite_json(getattr(res, m)) for m in metrics}, "warnings": [str(w) for w in res.warnings], "data": _clean_dict(res.to_dict())}


def _audit_mediation(params: dict[str, Any]) -> dict[str, Any]:
    """Run RKD/HDD/RDD thermal bidirectional causality audit (T -> E -> Y)."""
    res = _mod("normet").audit_thermal_mediation(_read_table(str(params["path"])), target=str(params["target"]), temp_col=str(params.get("temp_col") or "t2m"), dispersion_vars=_opt_csv(params.get("dispersion_vars")) or None, heating_base_c=_opt_float(params, "heating_base_c"), include_warm_kink=bool(params.get("include_warm_kink")), cooling_base_c=float(params.get("cooling_base_c", 24.0)), smooth_degree=(int(params["smooth_degree"]) if params.get("smooth_degree") is not None else None), log_transform=bool(params.get("log_transform", True)), switch_dates=_opt_csv(params.get("switch_dates")) or None, rdd_window_days=float(params.get("rdd_window_days", 14.0)))
    return _audit_reply(res, "risk", "over_adjustment_risk", ("heating_base_c", "heating_kink_p_value", "hdd_variance_share"))


def _audit_eiv(params: dict[str, Any]) -> dict[str, Any]:
    """Run diurnal well-mixed layer EIV leakage audit."""
    pd, nm = _mods("pandas", "normet")
    res = nm.audit_diurnal_eiv(pd.read_csv(str(params["result"]), index_col=0, parse_dates=True), _read_table(str(params["met_path"])) if params.get("met_path") else None, normalised_col=str(params.get("normalised_col") or "normalised"), observed_col=str(params.get("observed_col") or "observed"), stability_proxy_cols=_opt_csv(params.get("stability_proxy_cols")) or None, blh_col=str(params.get("blh_col") or "blh"), ws_col=str(params.get("ws_col") or "ws"), temp_col=str(params.get("temp_col") or "t2m"))
    return _audit_reply(res, "severity", "severity", ("trend_day_anchor_per_year", "trend_night_per_year", "night_proxy_leakage_r2", "day_proxy_leakage_r2"))


def _persist_met_result(subdir: str, path: str, res: Any, extra_meta: dict[str, Any]) -> dict[str, Any]:
    out = _beside_result(subdir, path, res.df, {"source": os.path.abspath(path), "output_col": res.output_col, "rows": int(len(res.df)), **extra_meta})
    return {"path": out, "source": path, "output_col": res.output_col, "rows": int(len(res.df)), "text": res.summary(), "warnings": [str(w) for w in res.warnings], "data": _clean_dict(res.to_dict())}


def _calibrate_met(params: dict[str, Any]) -> dict[str, Any]:
    """Run external-validation Regression Calibration for noisy reanalysis covariates."""
    path = str(params["path"])
    res = _mod("normet").calibrate_met_errors(_read_table(path), met_col=str(params.get("met_col") or "blh"), reference_col=_opt_s(params, "reference_col"), reference_df=_read_table(str(params["reference_path"])) if params.get("reference_path") else None, conditioning_cols=_opt_csv(params.get("conditioning_cols")) or None, log_positive=bool(params.get("log_positive", True)), model_type=str(params.get("model_type") or "ridge"), output_col=_opt_s(params, "output_col"), replace=bool(params.get("replace", False)))
    return _persist_met_result("calibrated", path, res, {"met_col": res.met_col, "reference_col": res.reference_col})


def _fuse_blh(params: dict[str, Any]) -> dict[str, Any]:
    """Run zero-sonde latent BLH RTS Kalman fusion using stability proxies."""
    path = str(params["path"])
    res = _mod("normet").fuse_latent_blh(_read_table(path), blh_col=str(params.get("blh_col") or "blh"), proxy_cols=_opt_csv(params.get("proxy_cols")) or None, ws_col=str(params.get("ws_col") or "ws"), temp_col=str(params.get("temp_col") or "t2m"), model_type=str(params.get("model_type") or "ridge"), kalman_tau_hours=float(params.get("kalman_tau_hours", 4.0)), day_noise_fraction=float(params.get("day_noise_fraction", 0.15)), night_noise_ratio=_opt_float(params, "night_noise_ratio"), output_col=_opt_s(params, "output_col"), replace=bool(params.get("replace", False)))
    return _persist_met_result("fused_blh", path, res, {"blh_col": res.blh_col})


def _parse_kv_map(raw: Any, value_fn: Callable[[str, Any], Any], fmt_err: str, type_err: str) -> dict[str, Any] | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, str):
        out: dict[str, Any] = {}
        for entry in (p.strip() for p in raw.split(",") if p.strip()):
            if "=" not in entry:
                raise ValueError(f"{fmt_err}, got {entry!r}")
            k, rhs = (p.strip() for p in entry.split("=", 1))
            out[k] = value_fn(k, rhs)
        return out or None
    if isinstance(raw, dict):
        return {str(k): value_fn(str(k), v) for k, v in raw.items()}
    raise ValueError(type_err)


def _world_rollout(params: dict[str, Any]) -> dict[str, Any]:
    """Run a counterfactual rollout on a saved SeparableWorldModel archive."""
    pd, wm = _mods("pandas", "normet.world_model.latent_wm")
    if not (model_path := str(params.get("model") or "")):
        raise ValueError("name the saved world model first")
    if not (path := str(params.get("path") or "")):
        raise ValueError("name the record table first")
    if not (start := params.get("start")) or not (end := params.get("end")):
        raise ValueError("name the rollout window's start and end")

    def shift_val(col: str, val: Any) -> float | tuple[str, float]:
        if isinstance(val, (list, tuple)) and len(val) == 2:
            if (op := str(val[0])) not in {"*", "+"}:
                raise ValueError(f"unsupported met shift op {op!r} for {col!r}")
            return op, float(val[1])
        txt = str(val).strip()
        return (txt[0], float(txt[1:])) if txt[:1] in {"*", "+"} else float(txt)

    scenario = _read_table(str(params["scenario"])) if params.get("scenario") else None
    if scenario is not None and not isinstance(scenario.index, pd.DatetimeIndex):
        scenario = scenario.set_index(pd.to_datetime(scenario["date" if "date" in scenario.columns else scenario.columns[0]]))
    rollout = wm.SeparableWorldModel.load(model_path).counterfactual_rollout(
        _read_table(path), start=str(start), end=str(end), weather_scenario=scenario,
        met_shifts=_parse_kv_map(params.get("met_shifts"), shift_val, "met shift expects COL=+VAL or COL=*VAL", "met shifts must be a mapping or a 'col=value' string"),
        disturbance_scale=float(params.get("disturbance_scale") or 1.0),
        species_scale=_parse_kv_map(params.get("species_scale"), lambda _k, v: float(v), "species scale expects SPECIES=FACTOR", "species scale must be a mapping or a 'species=factor' string"),
        ar_carryover=bool(params.get("ar_carryover", True)), n_boot=int(params.get("n_boot") or 0), block_hours=int(params.get("block_hours") or 24), seed=_opt_int(params, "seed"),
    )
    wide = rollout.actual.rename(columns=lambda c: f"{c}_actual")
    for sp in rollout.species:
        wide[f"{sp}_counterfactual"], wide[f"{sp}_difference"] = rollout.counterfactual[sp], rollout.difference[sp]
        if rollout.counterfactual_p10 is not None and rollout.counterfactual_p90 is not None:
            wide[f"{sp}_p10"], wide[f"{sp}_p90"] = rollout.counterfactual_p10[sp], rollout.counterfactual_p90[sp]
    written = _write_beside(path, "world_rollout.csv", wide.rename_axis("date").reset_index(), index=False)
    metrics = {"n_steps": int(rollout.summary_metrics["n_steps"]), "primary_species": str(rollout.summary_metrics["primary_species"]), **{k: _finite_json(v) for k, v in rollout.summary_metrics.items() if k not in ("n_steps", "primary_species")}}
    cert = {**{k: _finite_json(v) for k, v in rollout.separability_certificate.items() if k != "reliable"}, "reliable": bool(rollout.separability_certificate.get("reliable", False))}
    start_iso, end_iso, sp_list = pd.Timestamp(rollout.start).isoformat(), pd.Timestamp(rollout.end).isoformat(), list(rollout.species)
    sum_p = _write_json(os.path.join(os.path.dirname(os.path.abspath(path)), "world_rollout_summary.json"), {"species": sp_list, "start": start_iso, "end": end_iso, "summary_metrics": metrics, "separability_certificate": cert}, newline=True)
    return _file_table(written, summary_path=sum_p, series=_series({"path": written}), species=sp_list, n_steps=int(metrics["n_steps"]), start=start_iso, end=end_iso, primary_species=metrics["primary_species"], certificate=cert, **{k: metrics[k] for k in ("mean_actual", "mean_counterfactual", "mean_diff", "pct_change", "peak_actual", "peak_counterfactual")})


def _rolling(params: dict[str, Any]) -> dict[str, Any]:
    """Run rolling-window normalisation on a saved run archive."""
    run = _load_run(str(params["run"]))
    species = getattr(run.model, "_species", None)
    target = species[0] if species and "value" not in run.df_prep.columns else "value"
    frame = _mod("normet").rolling(run.df_prep, run.model, target=target, window_days=int(params.get("window_days", 14)), rolling_every=int(params.get("step_days", 7)), n_samples=int(params.get("n_samples", 100)), include_summary=True, **_pick_opts(params, (("seed", None, int), ("n_cores", None, int))))
    path = _write_beside(str(params["run"]), "rolling.csv", frame)
    return {"path": path, "series": _series({"path": path})}


def _curves(frame: Any) -> list[dict[str, Any]]:
    return [{"variable": str(n), "x": [float(v) for v in p["value"]], "mean": [float(v) for v in p["pdp_mean"]], "std": [float(v) for v in p["pdp_std"]]} for n, p in frame.groupby("variable", sort=False)]


def _pdp(params: dict[str, Any]) -> dict[str, Any]:
    """Compute partial dependence (PDP) or accumulated local effects (ALE) for a run."""
    if (kind := str(params.get("kind") or "pdp")) not in ("pdp", "ale"):
        raise ValueError(f"kind must be 'pdp' or 'ale', got {kind!r}")
    nm, run = _mod("normet"), _load_run(str(params["run"]))
    variables = [str(v) for v in (params.get("vars") or []) if str(v) in run.df_prep.columns] or None
    frame = nm.ale(run.df_prep, run.model, var_list=variables, n_cores=1, n_bins=int(params.get("bins") or 20)) if kind == "ale" else nm.pdp(run.df_prep, run.model, var_list=variables, n_cores=1, grid_points=int(params.get("grid_points", 50)))
    path = _write_beside(str(params["run"]), f"{kind}.csv", frame)
    chart = frame.rename(columns={"ale": "pdp_mean"}) if kind == "ale" else frame
    chart = chart.assign(pdp_std=0.0) if kind == "ale" and "pdp_std" not in chart.columns else chart
    return {"path": path, "series": _series({"path": path}), "curves": _curves(chart), "kind": kind}


def _chronos_input(params: dict[str, Any], command: str, *, default_model: str | None = None) -> tuple[Any, str, list[str], Any]:
    pd, fnd = _mods("pandas", "normet.foundation")
    path, target, met = str(params["path"]), _opt_str(params, "target"), _opt_csv(params.get("met_vars"))
    if not target:
        raise ValueError(f"{command} needs a target column (target)")
    df, dc = _read_table(path), _opt_str(params, "date_col")
    if not (dc := dc if dc and dc in df.columns else (_time_column(df) or "")):
        raise ValueError(f"{path} has no timestamp column; pass date_col")
    work = df.drop(columns=[dc]).set_index(pd.DatetimeIndex(pd.to_datetime(df[dc], errors="coerce"))).sort_index()
    selected = list(dict.fromkeys([target, *met]))
    if missing := [c for c in selected if c not in work.columns]:
        raise ValueError(f"missing column(s): {', '.join(missing)}")
    work = fnd.to_regular_index(work[selected])
    device, ctx_len, pred_len = params.get("device") or None, params.get("context_length"), params.get("prediction_length")
    if model_path := params.get("model_path"):
        est = fnd.ChronosEstimator.load(str(model_path), device=device)
        if met:
            est.met_covariates = met
        if ctx_len is not None:
            est.context_length = int(ctx_len)
        if pred_len is not None:
            est.prediction_length = int(pred_len)
    else:
        est = fnd.ChronosEstimator(model_name=str(params.get("model_name") or default_model or fnd.DEFAULT_MODEL), met_covariates=met or None, device=device, context_length=int(ctx_len) if ctx_len else 2048, prediction_length=int(pred_len) if pred_len else 168)
    est._load_pipeline()
    return work, target, met, est


def _chronos_range(value: Any, default: tuple[float, ...], name: str) -> tuple[float, ...]:
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    parts = _opt_csv(value) if isinstance(value, str) else list(value)
    if len(parts) != len(default):
        raise ValueError(f"{name} needs {len(default)} values, got {value!r}")
    return tuple(float(p) for p in parts)


def _chronos_pdp(params: dict[str, Any]) -> dict[str, Any]:
    """Compute future-only in-context partial dependence from the live Chronos model."""
    work, target, _, est = _chronos_input(params, "chronos-pdp")
    horizon, grid_points, n_anchors = _opt_int(params, "horizon"), int(params.get("grid_points") or 25), int(params.get("n_anchors") or 8)
    frame = est.pdp(work, target, var_list=_opt_csv(params.get("vars")) or None, grid_points=grid_points, quantile_range=_chronos_range(params.get("quantile_range"), (0.01, 0.99), "quantile_range"), n_anchors=n_anchors, horizon=horizon, quantiles=_chronos_range(params.get("quantiles"), (0.1, 0.5, 0.9), "quantiles"), past_only_covariates=_opt_csv(params.get("past_only")) or None)
    path = _write_beside(str(params["path"]), "chronos_pdp.csv", frame, index=False)
    return _file_table(path, curves=_curves(frame), series=_series({"path": path}), rows=int(len(frame)), variables=[str(n) for n in frame["variable"].unique()] if len(frame) else [], grid_points=grid_points, n_anchors=n_anchors, horizon=horizon)


def _chronos_attention(params: dict[str, Any]) -> dict[str, Any]:
    """Extract white-box Chronos-2 group and temporal attention attribution."""
    work, target, met, est = _chronos_input(params, "chronos-attention", default_model=_mod("normet.foundation").FINETUNE_MODEL)
    horizon, raw_l = _opt_int(params, "horizon"), params.get("layers")
    layers: str | int | list[int] = "all" if raw_l is None or str(raw_l).strip().lower() in {"", "all"} else ([int(p) for p in str(raw_l).split(",") if p.strip()] if "," in str(raw_l) else int(str(raw_l).strip()))
    anchor = _opt_str(params, "anchor") or str(work.index[-max(1, min(int(horizon or est.prediction_length), len(work) - 1))])
    res = est.attention_attribution(work, target, anchor, horizon=horizon, covariates=met or None, past_only_covariates=_opt_csv(params.get("past_only")) or None, layers=layers)
    folder = _opt_str(params, "folder") or os.path.join(jobs().home, "attention")
    os.makedirs(folder, exist_ok=True)
    grp_p, time_p, sum_p = (os.path.join(folder, f) for f in ("attention_groups.csv", "attention_time.csv", "attention_summary.json"))
    groups = res["group_weights"]
    groups.to_csv(grp_p, index=False)
    res["time_weights"].to_csv(time_p, index=False)
    summary = {"target_self_share": float(res["target_self_share"]), "covariate_share": float(res["covariate_share"]), "n_layers": int(res["n_layers"]), "layers": [int(v) for v in res["layers"]], "num_context_patches": int(res["num_context_patches"]), "num_output_patches": int(res["num_output_patches"]), "anchor": anchor, "horizon": horizon}
    _write_json(sum_p, summary)
    return _file_table(grp_p, time_path=time_p, time_series=_series({"path": time_p}), summary_path=sum_p, groups=[{"variable": str(r["variable"]), "role": str(r["role"]), "attention": float(r["attention"]), "share": float(r["share"]), "context_attention": float(r["context_attention"])} for _, r in groups.iterrows()], **summary)


def _calibration(params: dict[str, Any]) -> dict[str, Any]:
    """Compute binned forecast reliability curve from a predictions CSV."""
    pd, nm = _mods("pandas", "normet")
    path, obs_col, pred_col = str(params["path"]), str(params.get("observed") or "observed"), str(params.get("predicted") or "q50")
    frame = pd.read_csv(path)
    for name in (obs_col, pred_col):
        if name not in frame.columns:
            raise ValueError(f"no column {name!r} in {path}")
    curve = nm.calibration_curve(frame[pred_col], frame[obs_col], n_bins=int(params.get("bins") or 10), strategy=str(params.get("strategy") or "quantile"))
    out = _write_beside(path, "calibration.csv", curve, index=False)
    points = [{"x": float(r["pred_mean"]), "y": float(r["obs_mean"]), "low": float(r["obs_p10"]), "high": float(r["obs_p90"]), "n": int(r["n"]), "bias": float(r["bias"]), "rmse": float(r["rmse"])} for _, r in curve.iterrows()]
    return {"path": out, "points": points, "rows": int(len(curve)), "bias_max": max((abs(p["bias"]) for p in points), default=0.0)}


def _uncertainty(params: dict[str, Any]) -> dict[str, Any]:
    """Decompose model-form vs weather-resampling uncertainty for a tree run."""
    run = _load_run(str(params["run"]))
    if type(run.model).__name__ == "SeparableWorldModel":
        raise ValueError("uncertainty compares tree models with one another; train a LightGBM or FLAML model for it")
    target = str(params.get("target") or "value")
    target = "value" if target not in run.df_prep.columns and "value" in run.df_prep.columns else target
    if not (covariates := _opt_csv(params.get("covariates") or (run.metadata.get("config") or {}).get("covariates"))):
        raise ValueError("this run archive records no covariates; pass them explicitly")
    opts: dict[str, Any] = {**_pick_opts(params, (("seed", None, int),)), **({"variables_resample": rs} if (rs := _opt_csv(params.get("variables_resample"))) else {})}
    if isinstance(mc := _parse_json_param(params.get("model_config"), "model_config"), dict) and mc:
        opts["model_config"] = mc
    res = _mod("normet").decompose_uncertainty(run.df_prep, target, backend=str(params.get("backend", "lightgbm")), covariates=covariates, n_models=int(params.get("n_models", 5)), n_samples=int(params.get("n_samples", 100)), n_cores=int(params.get("n_cores") or 1), **opts)
    summary = res.summary() if hasattr(res, "summary") else res
    return {"text": summary.to_string() if hasattr(summary, "to_csv") and hasattr(summary, "index") else str(summary)}


def _save_estimator(params: dict[str, Any]) -> dict[str, Any]:
    """Save a built-in or loaded Chronos checkpoint folder to *out*."""
    if not (out := params.get("out")):
        raise ValueError("save_estimator needs an output folder (out)")
    cls, source, device = _mod("normet.foundation").ChronosEstimator, params.get("path"), params.get("device") or None
    if source:
        est = cls.load(str(source), device=device)
    else:
        est = cls(met_covariates=_opt_csv(params.get("covariates")) or None, device=device)
        est._load_pipeline()
    return {"path": str(est.save(str(out))), "source": str(source) if source else "built-in"}


def _print_presets(_params: dict[str, Any]) -> dict[str, Any]:
    """Return publisher figure specifications (Elsevier, Nature, Copernicus, ACS)."""
    from normet.viz.figstyle import PRESETS

    return {
        "presets": [
            {
                "key": key,
                "title": spec.name,
                "source": spec.source,
                "widths": {str(k): float(v) for k, v in spec.widths.items()},
                "min_width": spec.min_width,
                "max_width": spec.max_width,
                "max_height": spec.max_height,
                "text": spec.text,
                "ticks": spec.ticks,
                "title_size": spec.title,
                "label": spec.label,
                "label_bold": spec.label_bold,
                "label_size": spec.label_size,
                "dpi": spec.dpi,
                "formats": list(spec.formats),
                "notes": list(spec.notes),
            }
            for key, spec in PRESETS.items()
        ]
    }


def _print_figure(params: dict[str, Any]) -> dict[str, Any]:
    """Lay out a normet figure at journal print dimensions, run preflight, and preview or save."""
    import base64
    import io
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    from normet.app.cli import _render_figure
    from normet.viz.figstyle import (
        MM,
        PRESETS,
        colorbar_side,
        colorbar_size,
        preflight,
        restyle,
        save_for_print,
        to_print,
    )

    key = _opt_str(params, "preset", "elsevier").lower()
    if key not in PRESETS:
        raise ValueError(f"unknown print preset {key!r}; choose from {', '.join(sorted(PRESETS))}")
    preset = PRESETS[key]
    inp = _opt_str(params, "input") or _opt_str(params, "results")
    if not inp:
        raise ValueError("`input` path is required to render a publication figure")
    kind = _opt_str(params, "kind", "series")

    width_mm = _opt_float(params, "width_mm")
    if width_mm is not None and width_mm <= 0:
        width_mm = None
    column = _opt_s(params, "column")
    if width_mm is None and column:
        if column not in preset.widths:
            raise ValueError(f"{key} has columns {', '.join(preset.widths)}, not {column!r}")
        width_mm = float(preset.widths[column])
    height_mm = _opt_float(params, "height_mm")
    if height_mm is not None and height_mm <= 0:
        height_mm = None

    cfg: dict[str, Any] = {
        "input": inp,
        "kind": kind,
        "title": _opt_s(params, "custom_title") or _opt_s(params, "title_text"),
        "value_col": _opt_s(params, "value_col"),
        "wd_col": _opt_s(params, "wd_col"),
        "ws_col": _opt_s(params, "ws_col"),
        "statistic": _opt_s(params, "statistic"),
        "columns": _opt_s(params, "columns"),
        "cycles": _opt_s(params, "cycles"),
        "ci_low": _opt_s(params, "ci_low"),
        "ci_high": _opt_s(params, "ci_high"),
        "resample": _opt_s(params, "resample"),
        "cutoff": _opt_s(params, "cutoff"),
        "summary_path": _opt_s(params, "summary"),
        "labels_path": _opt_s(params, "labels_path"),
        "time_path": _opt_s(params, "time"),
        "tsv_path": _opt_s(params, "tsv"),
        "show_tsv": bool(params.get("show_tsv", False)),
        "did_method": _opt_s(params, "method"),
        "ci_level": _opt_float(params, "ci_level"),
        "breakdown_m": _opt_float(params, "breakdown_m"),
        "grid_method": _opt_s(params, "grid_method"),
        "grid_res": _opt_float(params, "grid_res"),
        "receptor_lat": _opt_float(params, "receptor_lat"),
        "receptor_lon": _opt_float(params, "receptor_lon"),
        "n_matched": _opt_int(params, "n_matched"),
        "region_files": list(params.get("region_files") or ()),
        "contributions_path": _opt_s(params, "contributions"),
        "rolling_path": _opt_s(params, "rolling"),
        "model_path": _opt_s(params, "model"),
        "species": _opt_s(params, "species"),
        "gammas": _opt_s(params, "gammas"),
        "stat": _opt_s(params, "stat"),
        "std_matrix_path": _opt_s(params, "std_matrix"),
        "mean_matrix_path": _opt_s(params, "mean_matrix"),
        "band_path": _opt_s(params, "band"),
        "score_path": _opt_s(params, "score"),
        "events_path": _opt_s(params, "events"),
        "threshold": _opt_float(params, "threshold"),
    }

    class _ClickShim:
        UsageError = ValueError

    pd = _mod("pandas")
    df = _read_table(inp)
    if "date" in df.columns:
        df = df.assign(date=pd.to_datetime(df["date"], errors="coerce")).set_index("date")
    elif kind in {
        "normalise", "decomposition", "imputation", "world-rollout",
        "scm", "scm-event-study", "scm-placebo", "scm-uncertainty",
        "anomalies", "polar", "roses", "cycles", "series",
    } and (dc := _time_column(df)) is not None:
        parsed_dt = pd.to_datetime(df[dc], errors="coerce")
        if parsed_dt.notna().mean() > 0.5:
            df = df.assign(**{dc: parsed_dt}).set_index(dc)

    labels = _opt_s(params, "labels")
    if labels in ("none", "guide"):
        labels = None
    label_bold = params.get("label_bold")
    label_start = _opt_str(params, "label_start", "a")
    if len(label_start) != 1 or not label_start.isalpha():
        label_start = "a"
    formulas = bool(params.get("formulas", True))
    show_title = bool(params.get("title", False)) or bool(cfg.get("title"))
    text_scale = float(params.get("text_scale") or 1.0)
    legend_loc = _opt_s(params, "legend")
    if legend_loc in ("keep", "as-drawn"):
        legend_loc = None
    legend_columns = _pos_int(params, "legend_columns")
    legend_size = _opt_float(params, "legend_size")
    if legend_size is not None and legend_size <= 0:
        legend_size = None
    legend_frame_raw = params.get("legend_frame")
    legend_frame = (
        True if legend_frame_raw in (True, "on")
        else False if legend_frame_raw in (False, "off")
        else None
    )
    line_width = _opt_float(params, "line_width")
    if line_width is not None and line_width <= 0:
        line_width = None
    marker_size = _opt_float(params, "marker_size")
    if marker_size is not None and marker_size <= 0:
        marker_size = None
    tick_size = _opt_float(params, "tick_size")
    if tick_size is not None and tick_size <= 0:
        tick_size = None
    tick_rotation = _opt_float(params, "tick_rotation")
    cb_loc = _opt_s(params, "colorbar_loc")
    if cb_loc in ("keep", "as-drawn"):
        cb_loc = None
    cb_w = _opt_float(params, "colorbar_width_mm")
    cb_h = _opt_float(params, "colorbar_height_mm")
    preview_dpi = max(72, min(300, int(params.get("preview_dpi") or 160)))
    out_path = _opt_s(params, "out")
    out_dpi = _pos_int(params, "dpi") or preset.dpi

    with _MPL_LOCK:
        fig = _render_figure(df, cfg, _ClickShim)
        undo: Callable[[], None] | None = None
        try:
            colorbar_side(fig, cb_loc)
            undo = to_print(
                fig,
                preset,
                width=width_mm,
                height=height_mm,
                labels=labels,
                label_bold=None if label_bold is None else bool(label_bold),
                start=label_start,
                formulas=formulas,
                title=show_title,
                text_scale=text_scale,
            )
            restyle(
                fig,
                legend_loc=legend_loc,
                legend_columns=legend_columns,
                legend_size=legend_size,
                legend_frame=legend_frame,
                line_width=line_width,
                marker_size=marker_size,
                tick_size=tick_size,
                tick_rotation=tick_rotation,
            )
            if cb_w and cb_h:
                colorbar_size(fig, cb_w, cb_h)
            findings = preflight(fig, preset)
            actual_w_mm, actual_h_mm = (round(float(v) * MM, 1) for v in fig.get_size_inches())
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=preview_dpi, pad_inches=0, facecolor="#FFFFFF")
            written: str | None = None
            if out_path:
                target = Path(out_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                ext = target.suffix.lstrip(".").lower() or "pdf"
                save_for_print(fig, target, preset, fmt=ext, dpi=out_dpi)
                written = str(target)
        finally:
            if undo is not None:
                with contextlib.suppress(Exception):
                    undo()
            plt.close(fig)

    failed = [f for f in findings if not f.ok]
    summary = (
        f"{kind} laid out for {preset.name} ({actual_w_mm:g} × {actual_h_mm:g} mm): "
        f"{len(findings)} check(s), {len(failed)} to look at."
        + (f" Written to {written}." if written else "")
    )
    return {
        "kind": "print_figure",
        "figure_kind": kind,
        "input": inp,
        "preset": key,
        "preset_title": preset.name,
        "column": column,
        "width_mm": actual_w_mm,
        "height_mm": actual_h_mm,
        "out": written,
        "format": os.path.splitext(written)[1].lstrip(".").lower() if written else None,
        "data_url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
        "findings": [{"ok": bool(f.ok), "about": str(f.about), "said": str(f.said)} for f in findings],
        "text": summary,
    }


# ----------------------------------------------------------- info, job RPCs & dispatch
_COMMANDS = [
    "do-all", "train", "normalise", "decompose", "deweather", "finetune", "normalise-ox",
    "normalise-regime", "world-model", "world-benchmark", "icn-decompose", "shapley-interactions",
    "met-features", "benchmark", "invert-footprints", "invert-source", "footprint-matrix",
    "cluster-trajectories", "scm", "scm-donut", "scm-staggered", "scm-screen", "prepare-panel",
    "select-donors", "honest-did", "cv", "impute", "backtest", "calibration", "events", "trend",
    "trend-breaks", "diagnose", "audit_mediation", "audit_eiv", "calibrate_met", "fuse_blh",
    "rolling", "pdp", "chronos-pdp", "chronos-attention", "embed-sites", "uncertainty",
    "screen-aq", "lag", "figure", "report",
]


def _info(_params: dict[str, Any]) -> dict[str, Any]:
    return {"version": _mod("normet").__version__, "python": _mod("platform").python_version(), "repo": _REPO, "executable": _python(), "jobs": jobs().home, "commands": list(_COMMANDS)}


_LEGACY_SUBCOMMAND_MAP: dict[str, tuple[str, ...]] = {
    "decompose": ("analyse", "decompose"),
    "shapley-interactions": ("analyse", "shapley"),
    "trend": ("analyse", "trend"),
    "trend-breaks": ("analyse", "trend-breaks"),
    "rolling": ("analyse", "rolling"),
    "events": ("analyse", "events"),
    "tail-extremes": ("analyse", "tails"),
    "pdp": ("analyse", "pdp"),
    "uncertainty": ("analyse", "uncertainty"),
    "diagnose": ("audit", "diagnose"),
    "audit-mediation": ("audit", "mediation"),
    "audit-eiv": ("audit", "eiv"),
    "audit-feedback": ("audit", "feedback"),
    "screen-aq": ("audit", "screen"),
    "lag": ("audit", "lag"),
    "cv": ("audit", "cv"),
    "backtest": ("audit", "backtest"),
    "calibration": ("audit", "calibration"),
    "normalise-ox": ("physics", "ox"),
    "normalise-regime": ("physics", "regime"),
    "normalise-path": ("physics", "path"),
    "normalise-tracer": ("physics", "tracer"),
    "calibrate-met": ("physics", "calibrate-met"),
    "fuse-blh": ("physics", "fuse-blh"),
    "simex-deweather": ("physics", "simex"),
    "met-features": ("physics", "features"),
    "world-rollout": ("physics", "rollout"),
    "scm": ("scm", "run"),
    "select-donors": ("scm", "select-donors"),
    "scm-donut": ("scm", "donut"),
    "honest-did": ("scm", "honest-did"),
    "scm-staggered": ("scm", "staggered"),
    "scm-screen": ("scm", "screen"),
    "prepare-panel": ("scm", "prepare-panel"),
    "cluster-trajectories": ("transport", "cluster"),
    "footprint-matrix": ("transport", "footprint"),
    "invert-source": ("transport", "invert"),
    "invert-footprints": ("transport", "invert-multisite"),
    "finetune": ("chronos", "finetune"),
    "icn-decompose": ("chronos", "decompose"),
    "impute": ("chronos", "impute"),
    "chronos-pdp": ("chronos", "pdp"),
    "chronos-attention": ("chronos", "attention"),
    "embed-sites": ("chronos", "embed-sites"),
    "inspect-run": ("lab", "inspect-run"),
    "autopilot": ("lab", "autopilot"),
    "lab": ("lab", "study"),
    "monitor": ("lab", "monitor"),
    "verify-capsule": ("lab", "verify-capsule"),
    "benchmark": ("lab", "benchmark"),
    "world-benchmark": ("lab", "world-benchmark"),
}


def _translate_cli_argv(raw: list[str]) -> list[str]:
    """Map legacy flat CLI arrays from the Swift app onto the grouped v1.0 CLI."""
    if not raw:
        return raw
    head, rest = raw[0], list(raw[1:])
    if head in _LEGACY_SUBCOMMAND_MAP:
        if head == "scm" and rest and rest[0] in ("run", "select-donors", "donut", "honest-did", "staggered", "screen", "prepare-panel"):
            return raw
        if head == "lab" and rest and rest[0] in ("inspect-run", "autopilot", "study", "monitor", "verify-capsule", "benchmark", "world-benchmark"):
            return raw
        return [*_LEGACY_SUBCOMMAND_MAP[head], *rest]
    if head == "deweather":
        mapped = [
            "--covariates" if tok == "--met-vars" else ("--chronos-mode" if tok == "--method" else tok)
            for tok in rest
        ]
        return ["do-all", "--engine", "chronos", *mapped]
    if head == "world-model":
        mapped = [
            "--covariates"
            if tok == "--met"
            else (
                "--wm-backend"
                if tok == "--model-backend"
                else (
                    "--integration"
                    if tok == "--method"
                    else ("--no-paired" if tok == "--unpaired" else tok)
                )
            )
            for tok in rest
        ]
        return ["do-all", "--engine", "world_model", *mapped]
    if head == "normalise":
        return ["normalise", *("--integration" if t == "--method" else t for t in rest)]
    if head == "do-all" and any(t in ("--backend", "--normalise-method", "--cross-fit", "--no-cross-fit", "--method") for t in rest):
        out = ["do-all"]
        engine: str | None = None
        i = 0
        while i < len(rest):
            tok = rest[i]
            if tok == "--backend" and i + 1 < len(rest):
                val = rest[i + 1]
                if val in ("world_model", "chronos"):
                    engine = val
                elif val in ("chronos-2", "chronos-3"):
                    engine = "chronos"
                else:
                    out.extend(["--tree-backend", val])
                i += 2
            elif tok == "--normalise-method" and i + 1 < len(rest):
                if rest[i + 1] == "dml":
                    engine = "dml"
                i += 2
            elif tok == "--cross-fit":
                engine = "crossfit"
                i += 1
            elif tok == "--no-cross-fit":
                i += 1
            elif tok == "--method":
                out.append("--integration")
                i += 1
            else:
                out.append(tok)
                i += 1
        if engine is not None and "--engine" not in out:
            out.extend(["--engine", engine])
        return out
    return raw


def _start(params: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(cmd := params.get("command"), list) or not cmd:
        raise ValueError("`command` is the CLI subcommand and its arguments")
    return {"job": jobs().submit(_translate_cli_argv([str(a) for a in cmd]), label=str(params.get("label", "")))}


def _script(params: dict[str, Any]) -> dict[str, Any]:
    """Export the job history on disk as a reproducible bash script, oldest first."""
    if not isinstance(path := params.get("path"), str) or not path:
        raise ValueError("`path` names the script file to write")
    entries, commands = jobs().log(), 0
    lines = ["#!/usr/bin/env bash", "# A normet session, as the commands the app ran.", "#", f"# Written by normet {_info({}).get('version', '?')} on {time.strftime('%Y-%m-%d %H:%M')} from the macOS app's job history.", "set -euo pipefail", ""]
    for meta in entries:
        if not isinstance(argv := meta.get("argv") or [], list) or not argv:
            continue
        sub, state = meta.get("submitted"), str(meta.get("state", "unknown"))
        stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(float(sub))) if isinstance(sub, (int, float)) else str(meta.get("id", ""))
        cmd = "normet " + " ".join(shlex.quote(str(a)) for a in argv)
        lines += [f"# {meta.get('label') or 'job'} · {stamp} · {state} · {meta.get('id', '')}", cmd if state == "done" else f"# {cmd}", ""]
        commands += int(state == "done")
    if directory := os.path.dirname(path):
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    os.chmod(path, 0o755)
    return {"path": path, "count": len(entries), "commands": commands}


ASYNC_METHODS = frozenset({
    "rolling", "pdp", "uncertainty", "trend", "anomaly_scores", "scm_placebo", "scm_all",
    "scm_staggered", "scm_loo", "scm_uncertainty", "scm_similarity", "scm_donut", "scm_screen",
    "scm_prepare", "trajectory_features", "footprint_matrix", "source_inversion",
    "world_benchmark", "chronos_pdp", "chronos_attention", "receptor_grid", "gdas1_fetch",
    "back_trajectories", "station_list", "station_fetch", "trend_breaks", "multiscale",
    "diagnose", "audit_mediation", "audit_eiv", "calibrate_met", "fuse_blh", "network",
    "embed_sites", "save_estimator", "fetch_meteo", "ask", "assistant_providers", "ask_stream",
    "assistant_models", "assistant_start", "assistant_settings", "assistant_save_settings",
    "assistant_save_items", "assistant_apply_names", "assistant_apply_interpretation",
    "assistant_close", "assistant_history_list", "assistant_history_save",
    "assistant_history_load", "assistant_history_delete", "assistant_history_export",
    "assistant_history_export_bundle", "print_figure",
})


def _read_json_file(params: dict[str, Any]) -> dict[str, Any]:
    with open(path := str(params["path"]), encoding="utf-8") as fh:
        return {"path": path, "data": json.load(fh)}


_DIRECT_RPCS = (
    "info", "materialise", "trend", "anomaly_scores", "trend_breaks", "met_features",
    "multiscale", "diagnose", "audit_mediation", "audit_eiv", "calibrate_met", "fuse_blh",
    "rolling", "world_rollout", "world_benchmark", "chronos_pdp", "chronos_attention", "pdp",
    "calibration", "uncertainty", "load", "start", "script", "series", "cycles", "stats",
    "components", "curate", "attach_met", "trajectory_join", "readings", "scm_placebo",
    "scm_all", "scm_staggered", "scm_conformal", "scm_event_study", "scm_pre_trend",
    "scm_honest_did", "scm_loo", "scm_uncertainty", "scm_similarity", "scm_donut", "scm_screen",
    "scm_spatial", "trajectory_features", "footprint_matrix", "source_inversion", "receptor_grid",
    "hysplit_missing", "gdas1_fetch", "back_trajectories", "station_list", "station_fetch",
    "polar", "network", "embed_sites", "inversion", "save_estimator", "fetch_meteo",
    "assistant_models", "assistant_providers", "assistant_start", "assistant_send",
    "assistant_close", "assistant_save_items", "methods", "print_presets", "print_figure",
)

HANDLERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    **{m: globals()[f"_{m}"] for m in _DIRECT_RPCS},
    "ping": lambda _p: {"ok": True, "version": _info({})["version"]},
    "examples": lambda _p: [{"key": k, "title": s.title, "about": s.description} for k, s in _mod("normet.gui._examples").EXAMPLES.items()],
    "inspect": lambda p: {"text": _mod("normet.agent.readings").data_reading(_read_table(str(p["path"])), target=p.get("target"))},
    "job": lambda p: jobs().status(str(p.get("id"))),
    "jobs": lambda _p: [jobs().status(j) for j in jobs().ids()[:30]],
    "cancel": lambda p: jobs().cancel(str(p.get("id"))),
    "json": _read_json_file, "scm_prepare": _panel_prepare, "wind": _wind_view,
    "ask": lambda p: _ask_common(p, streaming=False), "ask_stream": lambda p: _ask_common(p, streaming=True),
    "ask_stop": lambda _p: (_STOP.set() or {"stopped": True}),
    "assistant_info": lambda _p: {"model": (n := str(os.environ.get("NORMET_LLM", "")).strip()), "provider": n.partition(":")[0] if n else "", "configured": bool(n)},
    "assistant_poll": lambda p: _session(p).poll(),
    "assistant_context": lambda p: (_session(p).set_context(ctx) if isinstance(ctx := p.get("context"), dict) else None) or {"ok": True},
    "assistant_set_mode": lambda p: _session(p).set_mode(p.get("auto"), p.get("arbiter")),
    "assistant_cancel": lambda p: _session(p).cancel(),
    "assistant_settings": lambda _p: _assistant_module().get_settings(),
    "assistant_save_settings": lambda p: _assistant_module().update_settings(dict(p or {})),
    "assistant_apply_names": lambda p: _assistant_module().apply_names(str(p.get("results") or ""), [str(n) for n in p["names"]] if isinstance(p.get("names"), list) else [], session=_session(p, required=False)),
    "assistant_apply_interpretation": lambda p: _assistant_module().apply_interpretation(str(p.get("results") or ""), str(p.get("text") or ""), lang=str(p.get("lang") or "en"), model=str(p.get("model") or ""), provider=str(p.get("provider") or ""), session=_session(p, required=False)),
    **{f"assistant_history_{op}": (lambda p, _op=op: _assistant_history(_op, p)) for op in ("list", "save", "load", "delete", "export", "export_bundle")},
}


# ------------------------------------------------------------------------------ server
def handle(request: dict[str, Any]) -> dict[str, Any]:
    request_id, method = request.get("id"), str(request.get("method"))
    if (handler := HANDLERS.get(method)) is None:
        return {"id": request_id, "ok": False, "error": f"unknown method {method!r}"}
    try:
        return {"id": request_id, "ok": True, "result": handler(dict(request.get("params") or {}))}
    except Exception as exc:
        traceback.print_exc()
        return {"id": request_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"}


def serve(stdin: Any = None) -> None:
    global _PROTOCOL
    _own_stdout()
    if stdin is not None:
        _PROTOCOL = stdin
    trace = os.environ.get("NORMET_BRIDGE_TRACE")
    if trace:
        with open(trace, "a", encoding="utf-8") as fh:
            fh.write(f"started pid={os.getpid()}\n")
    for raw in stdin or sys.stdin:
        if trace:
            with open(trace, "a", encoding="utf-8") as fh:
                fh.write(f"read {raw[:60]!r}\n")
        if not (line := raw.strip()):
            continue
        try:
            req = json.loads(line)
        except ValueError as exc:
            _send({"id": None, "ok": False, "error": f"bad JSON: {exc}"})
            continue
        if req.get("method") in ASYNC_METHODS:
            threading.Thread(target=lambda r=req: _send(handle(r)), daemon=True).start()
        else:
            _send(handle(req))


def _serve_socket(port: int) -> None:
    sock = _mod("socket")
    server = sock.socket(sock.AF_INET, sock.SOCK_STREAM)
    server.setsockopt(sock.SOL_SOCKET, sock.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", port))
    server.listen(1)
    print("listening", port, file=sys.stderr, flush=True)
    conn, _ = server.accept()
    serve(conn.makefile("rw", encoding="utf-8", buffering=1))
    try:
        conn.close()
    finally:
        server.close()


def main() -> int:
    if "--selftest" in sys.argv:
        print(json.dumps(_info({}), indent=2))
    elif "--port" in sys.argv:
        _serve_socket(int(sys.argv[sys.argv.index("--port") + 1]))
    else:
        serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
