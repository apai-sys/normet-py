"""Elapsed time and ETA tracker on the status bar beside SmoothProgress."""

from __future__ import annotations

import time

from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import QMainWindow

from ._widgets import cfg
from .workers import TaskRunner

_LEFT_FROM_SHARE, _LEFT_FROM_SECONDS = 0.02, 10.0


def format_duration(seconds: float) -> str:
    if (seconds := max(0, int(round(seconds)))) < 60:
        return f"{seconds} s"
    minutes = int(round(seconds / 60))
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60} min"


class TaskClock(QObject):
    """Updates *window*'s status bar and progress bar with live task timing."""

    def __init__(self, window: QMainWindow, runner: TaskRunner) -> None:
        super().__init__(window)
        self._window, self._name, self._t0, self._line = window, "", 0.0, ""
        self._share = self._budget = self._took = None
        self._timer = cfg(QTimer(self), interval=1000, on={"timeout": self._show})
        cfg(
            runner,
            on={
                "started": self.start,
                "progress": self.report,
                "settled": self.settle,
                "finished": self.stop,
            },
        )

    def elapsed(self) -> float:
        return time.monotonic() - self._t0

    def start(self, name: str) -> None:
        self._name, self._t0 = name, time.monotonic()
        self._share = self._budget = self._took = None
        self._window.progress.start()
        self._timer.start()
        self._show()

    def expect(self, seconds: float) -> None:
        if self._timer.isActive():
            self._budget = seconds if seconds > 0 else None
            self._show()

    def report(self, share: float) -> None:
        if self._timer.isActive():
            self._share = max(self._share or 0.0, min(share, 1.0))
            self._show()

    def _done_share(self) -> float | None:
        return (
            self._share
            if self._share is not None
            else (min(self.elapsed() / self._budget, 0.99) if self._budget else None)
        )

    def _show(self) -> None:
        elapsed, share, parts = self.elapsed(), self._done_share(), [f"Running: {self._name}…"]
        if share is not None:
            parts.append(f"{100 * share:.0f} %")
            self._window.progress.report(int(100 * share))
        parts.append(f"{format_duration(elapsed)} so far")
        over = self._share is None and self._budget is not None and elapsed >= self._budget
        if (
            share is not None
            and not over
            and share >= _LEFT_FROM_SHARE
            and elapsed >= _LEFT_FROM_SECONDS
        ):
            parts.append(f"~{format_duration(elapsed * (1 - share) / share)} left")
        self._line = " · ".join(parts)
        self._window.statusBar().showMessage(self._line)

    def settle(self) -> None:
        if self._timer.isActive():
            self._timer.stop()
            self._took = self.elapsed()

    def stop(self) -> None:
        if self._took is None:
            if not self._timer.isActive():
                return
            self.settle()
        took, self._took = f"took {format_duration(self._took or 0.0)}", None
        self._window.progress.finish(done=True)
        status = self._window.statusBar()
        line = status.currentMessage()
        status.showMessage(
            f"Ended: {self._name} · {took}"
            if not line or line == self._line
            else f"{line} · {took}"
        )
