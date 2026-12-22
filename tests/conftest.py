"""Shared fixtures for the normet test suite."""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest


def pytest_configure(config):
    """Keep tests off native user preferences, even on failure or interruption.

    macOS QSettings ignores HOME for native storage. Redirect only the app's
    organisation/domain pair before test collection, leaving explicit INI
    settings untouched. No preference daemon or user plist is involved.

    OpenMP is pinned to one thread. ``torch`` ships
    its own ``libomp.dylib`` and ``lib_lightgbm.dylib`` links the conda one, so
    a process that imports torch first and lightgbm second loads **two OpenMP
    runtimes**; the second one's setup segfaults the moment it forms a team.
    Measured on macOS arm64: ``import torch; import lightgbm; train`` exits 139,
    while the reverse import order is fine. ``KMP_DUPLICATE_LIB_OK`` and
    ``torch.set_num_threads(1)`` do not help (the first is Intel-OpenMP only,
    the second runs after the second runtime is already loaded);
    ``OMP_NUM_THREADS=1`` does, because it stops either runtime from forming a
    team at all. It also has to be set *before* the runtimes load, which is
    what this hook runs ahead of -- a ``conftest`` module-level assignment
    would be too late once a test module imports torch at collection time.
    """
    # Set the OpenMP pin on every platform, ahead of any import below.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if sys.platform != "darwin" or importlib.util.find_spec("PySide6") is None:
        return
    from PySide6 import QtCore

    folder = tempfile.TemporaryDirectory(prefix="normet-test-settings-")
    config.add_cleanup(folder.cleanup)
    original = QtCore.QSettings
    ini = os.path.join(folder.name, "normet.ini")

    class TestSettings(original):
        __test__ = False

        def __init__(self, *args, **kwargs):
            if args[:2] == ("apai-sys", "normet-gui"):
                args = (ini, original.Format.IniFormat, *args[2:])
            super().__init__(*args, **kwargs)

    QtCore.QSettings = TestSettings
    config.add_cleanup(lambda: setattr(QtCore, "QSettings", original))


@pytest.fixture(autouse=True)
def _config_dir_of_its_own(request, monkeypatch, tmp_path_factory):
    """No test writes into the user's ``~/.normet``: the recent files, the run history and
    the last session (which the end of every step rewrites) are the user's own, and a test
    that runs a step would append to the first and overwrite the last. Each test gets a
    folder of its own for them. The tests that make a home of their own (``home``) keep
    it: there ``config_dir`` follows ``$HOME``."""
    if "home" in request.fixturenames:
        return
    try:
        from normet.gui import _settings
    except Exception:  # noqa: BLE001 - not the window's tests
        return
    config = str(tmp_path_factory.mktemp("config"))
    monkeypatch.setattr(_settings, "config_dir", lambda: config)


@pytest.fixture(autouse=True)
def _close_figures():
    """Release every matplotlib figure a test leaves behind.

    pyplot keeps each figure it creates alive until something closes it, and
    normet's plotting helpers hand back an Axes or a Figure for the caller to
    own. Across a full run that accumulated past matplotlib's 20-figure alarm
    and reported it as a RuntimeWarning against whichever test happened to
    cross the threshold -- a number that moves whenever tests are reordered.
    """
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


@pytest.fixture(autouse=True)
def _restore_normet_logger():
    """Put the shared "normet" logger back the way each test found it.

    ``enable_default_logging`` -- reached directly from test_logging.py and
    through the CLI in test_cli.py -- sets ``propagate = False`` and a level on
    that logger. Left in place, every later test that reads a warning through
    ``caplog`` (whose handler sits on the root logger) saw nothing and failed,
    but only when run after those modules, never on its own.
    """
    logger = logging.getLogger("normet")
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    yield
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate


_QT_FOCUS_KEEPER = None


class _QtFocusKeeper:
    """Hold Qt's focus on one window that lives until the session ends.

    Closing or hiding the window Qt holds as ``QGuiApplicationPrivate::focus_window``
    leaves the focus on it on the offscreen platform: a hidden ``QDialog`` opened with
    ``open()`` keeps it (probed 2026-12-10: a hidden "About Normet" dialog was still
    ``QGuiApplication.focusWindow()`` many tests later). When that widget is destroyed,
    the queued focus event still names the freed ``QWindow`` and the next
    ``processEvents`` dereferences it inside
    ``QApplicationPrivate::notifyActiveWindowChange`` -- a native SIGSEGV with no Python
    frame, deterministic in the full suite at ``tests/test_gui_saved.py`` on the
    refactor/halve-code branch while the same suite passed at its base commit.
    Re-activating this one-pixel window when the window that holds the focus hides or
    closes moves the focus, while that window is still alive, to one that outlives
    every test.
    """

    def __init__(self, app) -> None:
        from PySide6.QtCore import QEvent, QObject
        from PySide6.QtWidgets import QWidget

        self.app = app
        self.busy = False
        self.stopped = False
        self.anchor = QWidget()
        self.anchor.setWindowTitle("normet test focus anchor")
        self.anchor.resize(1, 1)
        self.anchor.show()
        keeper = self

        class _Filter(QObject):
            def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt's name
                if keeper.busy or event.type() not in (QEvent.Type.Hide, QEvent.Type.Close):
                    return False
                if (
                    isinstance(obj, QWidget)
                    and obj is not keeper.anchor
                    and obj.isWindow()
                    and keeper.holds_focus(obj)
                ):
                    keeper.settle()
                return False

        self._filter = _Filter()  # held here: Qt does not own a plain event filter
        app.installEventFilter(self._filter)

    def holds_focus(self, window) -> bool:
        """Whether Qt's focus sits on *window*, so that losing it would leave a stub.

        Only then may the anchor take the focus: activating it on every hide stole the
        active window from a test that had just shown its own (measured: the
        ``Ctrl+E``-reaches-the-menu test stopped firing its shortcut after any earlier
        GUI module had run).
        """
        from PySide6.QtWidgets import QApplication

        focus = QApplication.focusWindow()
        return focus is not None and focus is window.windowHandle()

    def settle(self) -> None:
        """Move the focus to the anchor and dispatch what that queues."""
        if self.busy or self.stopped:
            return
        self.busy = True
        try:
            self.anchor.show()
            self.anchor.activateWindow()
            self.app.processEvents()
        finally:
            self.busy = False

    def stop(self) -> None:
        """Stop interfering before the windows are closed and deleted in one sweep.

        Settling on a close inside that sweep re-showed an anchor already booked for
        deletion, and the resulting PySide error escaped through every stacked event
        filter until the run died (exit 137 after the last test on 2026-12-10).
        """
        self.stopped = True
        self.app.removeEventFilter(self._filter)


_QT_FOCUS_KEEPER_STOPPED = False


def _settle_qt_focus() -> None:
    """Keep Qt's focus window alive across tests (see :class:`_QtFocusKeeper`)."""
    global _QT_FOCUS_KEEPER
    if _QT_FOCUS_KEEPER_STOPPED or "PySide6.QtWidgets" not in sys.modules:
        return
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    if _QT_FOCUS_KEEPER is None:
        _QT_FOCUS_KEEPER = _QtFocusKeeper(app)
    _QT_FOCUS_KEEPER.settle()


@pytest.fixture(autouse=True)
def _qt_focus_anchor():
    """Settle Qt's focus after every test; a no-op until a QApplication exists."""
    yield
    try:
        _settle_qt_focus()
    except RuntimeError:  # the application is already gone (Qt's own teardown)
        pass


def _close_windows() -> None:
    if "PySide6.QtWidgets" not in sys.modules:
        return
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    global _QT_FOCUS_KEEPER_STOPPED
    if _QT_FOCUS_KEEPER is not None:
        _QT_FOCUS_KEEPER.stop()
    _QT_FOCUS_KEEPER_STOPPED = True
    for w in QApplication.topLevelWidgets():
        w.close()
        w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QCoreApplication.processEvents()


def pytest_sessionfinish(session, exitstatus):
    """Delete the windows the GUI tests left open while the QApplication still runs.

    Left to the interpreter's exit, Python's wrappers and Qt's parents freed the same
    windows in no fixed order: on Linux CI the run passed every test and then aborted
    ("shared QObject was deleted directly", "corrupted double-linked list"). Closed
    and deleted here, Qt frees each child before its parent.

    """
    _close_windows()


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    return np.random.default_rng(20240101)


@pytest.fixture(scope="session")
def synthetic_aq(rng) -> pd.DataFrame:
    """Hourly synthetic air-quality panel with a clear weather signal."""
    n = 24 * 60  # 60 days hourly
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    t2m = 10 + 8 * np.sin(2 * np.pi * np.arange(n) / (24 * 30)) + rng.normal(0, 1, n)
    blh = 800 + 400 * np.sin(2 * np.pi * np.arange(n) / 24) + rng.normal(0, 50, n)
    u10 = rng.normal(0, 3, n)
    v10 = rng.normal(0, 3, n)
    # Concentration: increases when blh is low and temperature deviates from mean.
    pm = 20 - 0.01 * blh + 0.3 * (t2m - t2m.mean()) ** 2 + 0.5 * u10 + rng.normal(0, 2, n)
    pm = np.clip(pm, 0, None)
    return pd.DataFrame(
        {"date": dates, "PM2.5": pm, "t2m": t2m, "blh": blh, "u10": u10, "v10": v10}
    )


@pytest.fixture(scope="session")
def scm_panel(rng) -> pd.DataFrame:
    """
    Toy panel: one treated unit + 6 donors. Treated unit equals 0.5*D1 + 0.5*D2
    in the pre-period, then gets a shock of +10 after cutoff.

    Each donor carries a *distinct* deterministic signal (a different sinusoid
    frequency and phase), so the donors are not mutually collinear and the true
    0.5/0.5 weight identity on D1+D2 is actually recoverable. (If every donor
    shared the same signal — as in a naive construction — the synthetic-control
    weights would be unidentifiable: many donor combinations fit equally well,
    so only the *effect* would be recoverable, not the weights. Note the
    augmented SCM balances ridge *residuals*, so the donor signals must also be
    cleanly predictable — a large independent random-walk component would
    dominate the residuals and again wash out weight identity.)
    """
    n_days = 200
    t = np.arange(n_days)
    dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
    cutoff = pd.Timestamp("2023-05-01")

    # Distinct deterministic signal per donor: different period + phase so no
    # donor is a linear combination of the others.
    periods = {"D1": 30, "D2": 17, "D3": 45, "D4": 11, "D5": 60, "D6": 23}
    donors_data = {}
    for j, name in enumerate(["D1", "D2", "D3", "D4", "D5", "D6"]):
        donors_data[name] = 5 + j + 3 * np.sin(2 * np.pi * t / periods[name] + j)

    treated = 0.5 * donors_data["D1"] + 0.5 * donors_data["D2"] + rng.normal(0, 0.05, n_days)
    treated = treated + np.where(dates >= cutoff, 10.0, 0.0)

    rows = []
    for d, val in zip(dates, treated, strict=False):
        rows.append({"date": d, "ID": "T", "value": val})
    for name, arr in donors_data.items():
        for d, val in zip(dates, arr, strict=False):
            rows.append({"date": d, "ID": name, "value": val})
    return pd.DataFrame(rows)


def _has(pkg: str) -> bool:
    return importlib.util.find_spec(pkg) is not None


needs_flaml = pytest.mark.skipif(not _has("flaml"), reason="flaml not installed")
needs_lgb = pytest.mark.skipif(not _has("lightgbm"), reason="lightgbm not installed")


@pytest.fixture(scope="session")
def chronos_device() -> str:
    """Where the foundation tests put the checkpoint.

    The CPU by default, so the suite runs anywhere and gives the same numbers on
    every machine. ``NORMET_TEST_DEVICE=cuda`` (or ``mps``) re-runs the same tests on a GPU,
    which is worth doing after touching the shared forward pass: batching sends
    several inputs through one call, and a device can disagree with the CPU
    about a batched op in a way no CPU-only run would ever show.
    """
    return os.environ.get("NORMET_TEST_DEVICE", "cpu")


@pytest.fixture(scope="session")
def chronos2_pipeline(chronos_device):
    """Load ``amazon/chronos-2`` once for the whole session when requested.

    Only used by tests that specifically require ``FINETUNE_MODEL``
    (``amazon/chronos-2``), since upstream ``Chronos3Pipeline.fit`` is not
    implemented. Zero-shot inference and embedding tests share
    :func:`chronos3_pipeline` instead.
    """
    from chronos import Chronos2Pipeline

    return Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=chronos_device)


@pytest.fixture(scope="session")
def chronos3_pipeline(chronos_device):
    """Load ``amazon/chronos-3-small`` (``DEFAULT_MODEL``) once for the session.

    Shared across the foundation estimator and embedder inference suites so the
    ~500 MB default checkpoint is read from disk at most once per test run.
    """
    from chronos import BaseChronosPipeline

    if str(chronos_device).startswith("mps"):
        from normet.foundation.estimator import _install_chronos_mps_shims

        _install_chronos_mps_shims()
    return BaseChronosPipeline.from_pretrained("amazon/chronos-3-small", device_map=chronos_device)
