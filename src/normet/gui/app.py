"""Application entry point for the normet Qt GUI."""

from __future__ import annotations

import sys


def _install_excepthook() -> None:
    """Surface uncaught GUI-thread exceptions in a dialog instead of aborting Qt."""
    import os
    import threading
    import time
    import traceback

    from PySide6.QtWidgets import QMessageBox

    from .uilang import tr

    def _log_to_file(msg: str) -> str | None:
        path = os.path.join(os.path.expanduser("~"), ".normet", "error.log")
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n{msg}\n")
            return path
        except OSError:
            return None

    def hook(exc_type, exc, tb) -> None:
        msg = "".join(traceback.format_exception(exc_type, exc, tb))
        path = _log_to_file(msg)
        if sys.stderr is not None:
            try:
                sys.stderr.write(msg)
            except Exception:
                pass
        if threading.current_thread() is not threading.main_thread():
            return
        where = tr(f"Details were saved to {path}.") if path else tr("Details could not be saved.")
        try:
            box = QMessageBox()
            box.setIcon(QMessageBox.Critical)
            box.setWindowTitle("Unexpected error")
            box.setText(f"{exc_type.__name__}: {exc}")
            box.setInformativeText(tr("The app stayed open; your results are unaffected.") + " " + where)
            box.setDetailedText(msg)
            box.exec()
        except Exception:
            pass

    sys.excepthook = hook

def _skip_qt_import_scan() -> None:
    """Bypass PySide6's __feature__ source scan for non-Qt modules to speed up startup."""
    try:
        import importlib

        feature = importlib.import_module("shibokensupport.feature")
    except Exception:  # pragma: no cover
        return

    class _NotQtModules(dict):
        def __contains__(self, name: object) -> bool:
            return True if isinstance(name, str) and not name.startswith(("PySide6", "shiboken6")) else dict.__contains__(self, name)

    try:
        feature.pyside_feature_dict = _NotQtModules(feature.pyside_feature_dict)  # type: ignore[attr-defined]
    except Exception:  # pragma: no cover
        return

def _configure_frozen_runtime() -> None:
    """Use joblib's threading backend inside PyInstaller bundles."""
    if getattr(sys, "frozen", False):
        try:
            import joblib.parallel

            joblib.parallel.DEFAULT_BACKEND = "threading"
        except Exception:  # pragma: no cover
            pass

def _warm_up() -> None:
    import threading

    def load() -> None:
        for name in ("scipy.stats", "sklearn.linear_model", "flaml.automl"):
            try:
                __import__(name)
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=load, name="normet-warm-up", daemon=True).start()

def main(argv: list[str] | None = None, *, splash: object | None = None) -> int:
    """Start the Qt GUI application."""
    if sys.platform == "darwin":
        import os

        os.environ.setdefault("OMP_WAIT_POLICY", "ACTIVE")
        os.environ.setdefault("KMP_BLOCKTIME", "200")
    argv = list(sys.argv if argv is None else argv)
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("PySide6 is required for the GUI. Install it with:\n    pip install 'normet[gui]'") from exc
    _skip_qt_import_scan()
    _configure_frozen_runtime()
    import matplotlib

    matplotlib.use("QtAgg")
    from normet.viz.style import apply_style

    apply_style()
    app = existing if isinstance(existing := QApplication.instance(), QApplication) else QApplication(argv)
    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QIcon

    from . import uilang
    from ._widgets import app_icon_path, cfg
    from .theme import apply_stored_appearance, theme_manager

    cfg(app, style="Fusion", application_name="Normet", application_display_name="Normet", organization_name="apai-sys", window_icon=QIcon(app_icon_path()))
    _install_excepthook()
    uilang.install(app)
    apply_stored_appearance()
    theme_manager()
    from .main_window import MainWindow

    window = MainWindow()
    window.start_layout()
    window.show()
    if splash is not None:
        splash.finish(window)  # type: ignore[attr-defined]
    QTimer.singleShot(0, _warm_up)
    for arg in argv[1:]:
        if arg.lower().endswith((".csv", ".csv.gz")):
            window.load_csv(arg, remember=True)
            break
    return app.exec()

if __name__ == "__main__":
    raise SystemExit(main())
