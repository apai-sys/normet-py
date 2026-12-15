"""Background QThread execution helpers (FunctionWorker, TaskRunner, QtLogHandler)."""

from __future__ import annotations

import logging
import traceback
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal

log = logging.getLogger(__name__)
WORKER_STACK_BYTES = 8 * 1024 * 1024


class QtLogHandler(logging.Handler, QObject):
    """Logging handler forwarding formatted records to a Qt signal."""

    message = Signal(str)

    def __init__(self) -> None:
        logging.Handler.__init__(self)
        QObject.__init__(self)
        self.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:  # noqa: D102
        try:
            self.message.emit(self.format(record))
        except RuntimeError:
            pass


class FunctionWorker(QObject):
    """Execute ``fn(*args, **kwargs)`` on a worker QThread."""

    finished, failed, done, progress = Signal(object), Signal(str), Signal(), Signal(float)

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self._fn, self._args, self._kwargs = fn, args, kwargs

    def run(self) -> None:
        from normet.utils import progress

        try:
            with progress.listening(self.progress.emit):
                result = self._fn(*self._args, **self._kwargs)
        except Exception:
            log.exception("Background task failed")
            self.failed.emit(traceback.format_exc(limit=8))
        else:
            self.finished.emit(result)
        finally:
            self.done.emit()


class TaskRunner(QObject):
    """Single-active-task QThread manager with detach-on-cancel ("abandon") semantics."""

    started, finished, progress, settled = Signal(str), Signal(), Signal(float), Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._active: tuple[QThread, FunctionWorker] | None = None
        self._zombies: list[tuple[QThread, FunctionWorker]] = []
        self.task_name = ""
        self.record: Callable[[Callable[..., Any], tuple[Any, ...], dict[str, Any]], Any] | None = (
            None
        )
        self._commit: Callable[[], None] | None = None

    @property
    def busy(self) -> bool:
        return self._active is not None

    def submit(
        self,
        name: str,
        fn: Callable[..., Any],
        on_result: Callable[[Any], None],
        on_error: Callable[[str], None],
        *args: Any,
        **kwargs: Any,
    ) -> bool:
        if self.busy:
            return False
        self._commit = self.record(fn, args, kwargs) if self.record is not None else None
        thread, worker = QThread(), FunctionWorker(fn, *args, **kwargs)
        thread.setStackSize(WORKER_STACK_BYTES)
        worker.moveToThread(thread)
        for sig, slot in (
            (thread.started, worker.run),
            (worker.finished, self._committed),
            (worker.finished, on_result),
            (worker.failed, self._failed),
            (worker.failed, on_error),
            (worker.progress, self.progress),
            (worker.done, thread.quit),
            (thread.finished, self._on_thread_finished),
        ):
            sig.connect(slot)
        self._active, self.task_name = (thread, worker), name
        self.started.emit(name)
        thread.start()
        return True

    def _committed(self, result: Any) -> None:
        self.settled.emit()
        commit, self._commit = self._commit, None
        if commit is not None:
            commit(result)

    def _failed(self, _tb: str) -> None:
        self.settled.emit()

    def abandon(self) -> None:
        if self._active is None:
            return
        _thread, worker = self._active
        for sig in (worker.finished, worker.failed, worker.progress):
            try:
                sig.disconnect()
            except RuntimeError:
                pass
        self._zombies.append(self._active)
        self._active = None
        log.info(
            "Abandoned task %r — it will finish in the background and be discarded.", self.task_name
        )
        self.finished.emit()

    def _on_thread_finished(self) -> None:
        thread = self.sender()
        for t, worker in ([self._active] if self._active else []) + self._zombies:
            if t is thread:
                worker.deleteLater()
                break
        thread.deleteLater()
        if self._active is not None and self._active[0] is thread:
            self._active = None
            self.finished.emit()
        else:
            self._zombies = [z for z in self._zombies if z[0] is not thread]

    def shutdown(self, wait_ms: int = 500) -> None:
        for thread, _ in ([self._active] if self._active else []) + self._zombies:
            if thread.isRunning():
                thread.quit()
                thread.wait(wait_ms)
