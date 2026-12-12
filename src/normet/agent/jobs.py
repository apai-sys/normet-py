"""Background job queue running ``normet`` commands sequentially in per-job folders."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from typing import Any

from .runner import LOCK_NAME

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

CANCEL_GRACE = 10.0
LAUNCH_GRACE = 15.0
STATES = ("queued", "running", "done", "failed", "cancelled")
_HIDDEN = {
    "job.json",
    "started.json",
    "exit.json",
    "cancel",
    "launched",
    LOCK_NAME,
    LOCK_NAME + ".part",
}


def default_home() -> str:
    return os.path.abspath(
        os.path.expanduser(os.environ.get("NORMET_MCP_HOME") or os.path.join("~", ".normet", "mcp"))
    )


def _read_json(path: str) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as fh:
            value = json.load(fh)
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _write_json(path: str, value: dict[str, Any]) -> None:
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(value, fh, indent=1)
    os.replace(tmp, path)


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    if os.name == "nt":  # pragma: no cover
        return (
            str(pid)
            in subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True
            ).stdout
        )
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        return os.waitpid(pid, os.WNOHANG)[0] == 0
    except ChildProcessError:
        return True


def _runner_lock_held(folder: str) -> bool | None:
    """Whether the job's runner still holds its lock: ``None`` where there is no lock to read.

    The runner (:func:`normet.agent.runner.hold_lock`) holds it for as long as it
    lives, so this -- unlike a pid, which the system hands to another process once
    the run is gone -- cannot report a run killed without its exit record (SIGKILL,
    the OOM killer, a reboot) as still running.
    """
    path = os.path.join(folder, LOCK_NAME)
    if fcntl is None or not os.path.exists(path):
        return None
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return None
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def _folder_pid_alive(folder: str) -> bool:
    if (held := _runner_lock_held(folder)) is not None:
        return held
    return any(
        (meta := _read_json(os.path.join(folder, name))) and _alive(meta.get("pid"))
        for name in ("started.json", "launched")
    )


def _child_env() -> dict[str, str]:
    import normet

    here = os.path.dirname(os.path.dirname(os.path.abspath(normet.__file__)))
    paths = [
        here,
        *(os.path.abspath(p) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p),
    ]
    return dict(os.environ, PYTHONUNBUFFERED="1", PYTHONPATH=os.pathsep.join(dict.fromkeys(paths)))


def command_line(argv: list[str]) -> str:
    return "normet " + " ".join(shlex.quote(a) for a in argv)


def _folder_mtime(folder: str) -> float:
    for path in (os.path.join(folder, "job.json"), folder):
        try:
            return os.path.getmtime(path)
        except OSError:
            continue
    return 0.0


def _dir_size(folder: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(folder):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


class JobStore:
    """Sequential job store backed by ``home/jobs``."""

    def __init__(self, home: str | None = None, python: str | None = None) -> None:
        self.home = os.path.abspath(home or default_home())
        self.root = os.path.join(self.home, "jobs")
        os.makedirs(self.root, exist_ok=True)
        self.python = python or sys.executable
        self._procs: dict[str, subprocess.Popen[bytes]] = {}
        self._lock = threading.RLock()

    def submit(self, kind: str, argv: list[str], label: str = "") -> dict[str, Any]:
        now = time.time()
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
        job_id = f"{stamp}.{int(now * 1e6) % 1_000_000:06d}-{uuid.uuid4().hex[:4]}"
        folder = os.path.join(self.root, job_id)
        os.makedirs(folder)
        argv = [str(a) for a in argv]
        _write_json(
            os.path.join(folder, "job.json"),
            {
                "id": job_id,
                "kind": kind,
                "label": label,
                "argv": argv,
                "command": command_line(argv),
                "folder": folder,
                "submitted": now,
            },
        )
        self.pump()
        return self.status(job_id)

    def cancel(self, job_id: str) -> dict[str, Any]:
        folder = self._folder(job_id)
        with self._lock:
            open(os.path.join(folder, "cancel"), "w").close()
            started = _read_json(os.path.join(folder, "started.json")) or {}
            launched = _read_json(os.path.join(folder, "launched")) or {}
            proc = self._procs.get(job_id)
            pid = proc.pid if proc is not None else (started.get("pid") or launched.get("pid"))

            def running() -> bool:
                return (
                    proc.poll() is None
                    if proc is not None
                    else _folder_pid_alive(folder) and _alive(pid)
                )

            # Without the child in hand, a pid is only signalled while the run's lock
            # says it lives: a recorded pid can since have been given to an unrelated
            # process, whose whole process group the signal would otherwise reach.
            if pid and running():
                self._signal(pid, proc, signal.SIGTERM)
                deadline = time.time() + CANCEL_GRACE
                while time.time() < deadline and running():
                    time.sleep(0.1)
                if running():
                    self._signal(pid, proc, getattr(signal, "SIGKILL", signal.SIGTERM))
                if proc is not None:
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:  # pragma: no cover
                        pass
        self.pump()
        return self.status(job_id)

    @staticmethod
    def _signal(pid: int, proc: subprocess.Popen[bytes] | None, sig: int) -> None:
        try:
            if os.name == "nt":  # pragma: no cover
                proc.terminate() if proc is not None else os.kill(pid, sig)
            else:
                os.killpg(os.getpgid(pid), sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    def ids(self) -> list[str]:
        return sorted(
            d
            for d in os.listdir(self.root)
            if os.path.isfile(os.path.join(self.root, d, "job.json"))
        )

    def _folder(self, job_id: str) -> str:
        job_id = str(job_id).strip()
        folder = os.path.join(self.root, job_id)
        if os.path.dirname(os.path.abspath(folder)) != self.root or not os.path.isfile(
            os.path.join(folder, "job.json")
        ):
            raise KeyError(f"no job {job_id!r}")
        return folder

    def state(self, job_id: str) -> str:
        folder = self._folder(job_id)
        if ended := _read_json(os.path.join(folder, "exit.json")):
            return str(ended["state"])
        proc = self._procs.get(job_id)
        if proc is not None:
            if proc.poll() is None:
                return "running"
        else:
            if _folder_pid_alive(folder):
                return "running"
            if not _read_json(os.path.join(folder, "started.json")):
                launched_path = os.path.join(folder, "launched")
                if not os.path.exists(launched_path):
                    return (
                        "cancelled" if os.path.exists(os.path.join(folder, "cancel")) else "queued"
                    )
                launched = _read_json(launched_path)
                if not (launched and launched.get("pid") is not None):
                    try:
                        age = time.time() - os.path.getmtime(launched_path)
                    except OSError:
                        age = 0.0
                    if age < LAUNCH_GRACE:
                        return "running"
        if ended := _read_json(os.path.join(folder, "exit.json")):
            return str(ended["state"])
        return "cancelled" if os.path.exists(os.path.join(folder, "cancel")) else "failed"

    def status(self, job_id: str) -> dict[str, Any]:
        folder = self._folder(job_id)
        job = _read_json(os.path.join(folder, "job.json")) or {}
        state = self.state(job_id)
        started = _read_json(os.path.join(folder, "started.json")) or {}
        ended = _read_json(os.path.join(folder, "exit.json")) or {}
        t0, t1 = (
            started.get("started"),
            ended.get("finished") or (time.time() if state == "running" else None),
        )
        out = dict(
            job,
            state=state,
            exit_code=ended.get("code"),
            elapsed_s=round(t1 - t0, 1) if t0 and t1 else None,
        )
        files = sorted(
            f for f in os.listdir(folder) if not f.endswith(".part") and f not in _HIDDEN
        )
        out["files"] = [os.path.join(folder, f) for f in files]
        if state == "queued":
            out["ahead"] = sum(
                1 for j in self.ids() if j < job_id and self.state(j) in ("queued", "running")
            )
        return out

    def text(self, job_id: str, name: str = "stdout.txt", tail: int | None = None) -> str:
        try:
            with open(
                os.path.join(self._folder(job_id), name), encoding="utf-8", errors="replace"
            ) as fh:
                text = fh.read()
        except OSError:
            return ""
        return text[-tail:] if tail and len(text) > tail else text

    def prune(
        self,
        *,
        max_age_days: float | None = None,
        states: list[str] | tuple[str, ...] | None = None,
        keep_latest: int | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        if states is not None:
            target_states = {str(s) for s in states} - {"queued", "running"}
        elif max_age_days is not None or keep_latest is not None:
            target_states = {"done", "failed", "cancelled"}
        else:
            target_states = {"failed", "cancelled"}
        cutoff = None if max_age_days is None else time.time() - float(max_age_days) * 86400.0
        keep_n = max(0, int(keep_latest)) if keep_latest is not None else 0
        removed: list[str] = []
        kept: list[str] = []
        reclaimed = 0
        with self._lock:
            ids = self.ids()
            protected = set(ids[-keep_n:]) if keep_n else set()
            for jid in ids:
                state, folder, proc = self.state(jid), self._folder(jid), self._procs.get(jid)
                alive = (proc is not None and proc.poll() is None) or (
                    not _read_json(os.path.join(folder, "exit.json")) and _folder_pid_alive(folder)
                )
                if (
                    state in ("queued", "running")
                    or alive
                    or jid in protected
                    or state not in target_states
                ):
                    kept.append(jid)
                    continue
                if cutoff is not None and _folder_mtime(folder) > cutoff:
                    kept.append(jid)
                    continue
                reclaimed += _dir_size(folder)
                if not dry_run:
                    shutil.rmtree(folder, ignore_errors=True)
                removed.append(jid)
        return {
            "removed": removed,
            "kept": kept,
            "reclaimed_bytes": int(reclaimed),
            "dry_run": bool(dry_run),
        }

    def pump(self) -> None:
        with self._lock:
            for jid, proc in list(self._procs.items()):
                if proc.poll() is not None:
                    del self._procs[jid]
            ids = self.ids()
            if any(self.state(j) == "running" for j in ids):
                return
            for jid in ids:
                if self.state(jid) == "queued":
                    self._launch(jid)
                    return

    def _launch(self, job_id: str) -> None:
        folder = self._folder(job_id)
        launched_path = os.path.join(folder, "launched")
        _write_json(launched_path, {"launched": time.time()})
        kw: dict[str, Any] = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}  # type: ignore[attr-defined]
            if os.name == "nt"
            else {"start_new_session": True}
        )
        with (
            open(os.path.join(folder, "stdout.txt"), "wb") as out,
            open(os.path.join(folder, "stderr.txt"), "wb") as err,
        ):
            try:
                proc = subprocess.Popen(
                    [self.python, "-m", "normet.agent.runner", folder],
                    cwd=folder,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    env=_child_env(),
                    **kw,
                )
            except OSError:
                _write_json(
                    os.path.join(folder, "exit.json"),
                    {"state": "failed", "code": 1, "finished": time.time()},
                )
                raise
            self._procs[job_id] = proc
            _write_json(launched_path, {"pid": proc.pid, "launched": time.time()})

    def wait(self, job_id: str, timeout: float | None = None, poll: float = 0.2) -> dict[str, Any]:
        deadline = None if timeout is None else time.time() + timeout
        while self.state(job_id) in ("queued", "running"):
            self.pump()
            if deadline is not None and time.time() > deadline:
                raise TimeoutError(f"job {job_id} still {self.state(job_id)}")
            time.sleep(poll)
        self.pump()
        return self.status(job_id)

    def start_pumping(self, every: float = 2.0) -> threading.Thread:
        def loop() -> None:
            while True:
                try:
                    self.pump()
                except Exception:  # pragma: no cover
                    pass
                time.sleep(every)

        thread = threading.Thread(target=loop, name="normet-jobs", daemon=True)
        thread.start()
        return thread
