# tests/test_gui_causal_physics.py
"""Offscreen Qt GUI tests for Trap 1 (mediation/tracer) and Trap 3 (EIV/SIMEX) surfaces."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _sample_df(n_days: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(9)
    n = n_days * 24
    dates = pd.date_range("2023-01-01", periods=n, freq="h")
    hour = dates.hour.to_numpy(dtype=float)
    t2m = 12.0 - 5.0 * np.cos(2.0 * np.pi * hour / 24.0) + rng.normal(0.0, 1.5, n)
    ws = np.clip(3.0 + rng.normal(0.0, 0.7, n), 0.5, 8.0)
    blh = np.clip(
        500.0 - 200.0 * np.cos(2.0 * np.pi * hour / 24.0) + rng.normal(0.0, 60.0, n), 60.0, 1400.0
    )
    co = np.maximum(0.2, 1.0 + 4000.0 / (ws * blh) + rng.normal(0.0, 0.1, n))
    val = np.maximum(1.0, 5.0 + (20.0 + 1.5 * np.maximum(0.0, 16.0 - t2m)) * 1000.0 / (ws * blh))
    return pd.DataFrame(
        {
            "date": dates,
            "value": val,
            "CO": co,
            "ws": ws,
            "blh": blh,
            "t2m": t2m,
        }
    )


def test_qt_new_engines_visibility_and_helpers() -> None:
    from PySide6.QtWidgets import QApplication

    from normet.gui._run_analyse import (
        diurnal_eiv_audit_call,
        fuse_blh_call,
        mediation_audit_call,
        normalise_path_frame,
        normalise_tracer_frame,
        simex_deweather_frame,
        world_model_frame,
    )
    from normet.gui.commandlog import _KNOWN
    from normet.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    try:
        df = _sample_df(n_days=12)
        win._ingest(df, "sample.csv")

        engines = [win.norm_engine.itemText(i) for i in range(win.norm_engine.count())]
        assert {"path_conditional", "tracer_ratio", "simex_eiv", "world_model"} <= set(engines)

        win.norm_engine.setCurrentText("world_model")
        assert not win._wm_box.isHidden()
        assert [win.wm_bg_combo.itemText(i) for i in range(win.wm_bg_combo.count())] == [
            "none",
            "auto",
            "quantile",
        ]

        win.norm_engine.setCurrentText("path_conditional")
        assert not win._path_box.isHidden()
        assert win._tracer_box.isHidden() and win._simex_box.isHidden() and win._wm_box.isHidden()
        assert not win.path_decouple_chk.isChecked()
        assert not win.path_heating_base_spin.isEnabled()
        win.path_decouple_chk.setChecked(True)
        assert win.path_heating_base_spin.isEnabled()

        win.norm_engine.setCurrentText("tracer_ratio")
        assert not win._tracer_box.isHidden()
        assert win.tracer_col_combo.currentText() == "CO"

        win.norm_engine.setCurrentText("simex_eiv")
        assert not win._simex_box.isHidden()
        assert win.simex_var_combo.currentText() == "blh"
        assert win.simex_autocorr_spin.value() == 0.0

        # Worker helpers run end to end and are registered in commandlog._SPECS.
        for key in (
            "normet.gui._run_analyse.normalise_path_frame",
            "normet.gui._run_analyse.normalise_tracer_frame",
            "normet.gui._run_analyse.simex_deweather_frame",
            "normet.gui._run_analyse.mediation_audit_call",
            "normet.gui._run_analyse.diurnal_eiv_audit_call",
            "normet.gui._run_analyse.fuse_blh_call",
        ):
            assert key in _KNOWN

        f_tr = normalise_tracer_frame(df, "value", "CO", dispersion_vars=["ws", "blh"])
        assert {"observed", "normalised", "ratio"} <= set(f_tr.columns)

        f_path = normalise_path_frame(
            df,
            "value",
            ["ws", "blh"],
            ["t2m"],
            n_samples=10,
            conditional_k=20,
            decouple_direct_thermal=True,
            heating_base_c=16.0,
        )
        assert {
            "observed",
            "normalised",
            "full_normalised",
            "thermal_divergence",
            "mediated_normalised",
            "direct_thermal_effect",
        } <= set(f_path.columns)

        f_sim = simex_deweather_frame(
            df, "value", ["ws", "blh"], "blh", 0.3, error_autocorr=0.6, n_sim=2
        )
        assert {"observed", "normalised", "naive_normalised"} <= set(f_sim.columns)

        f_wm = world_model_frame(df, "value", ["ws", "blh"], background="auto", n_samples=10)
        assert {"observed", "normalised"} <= set(f_wm.columns)

        fused = fuse_blh_call(df, blh_col="blh", ws_col="ws", temp_col="t2m")
        assert "blh_latent" in fused.df.columns

        med = mediation_audit_call(df, "value", temp_col="t2m", dispersion_vars=["ws", "blh"])
        assert "Thermal Mediation Audit" in med.summary()

        eiv = diurnal_eiv_audit_call(f_sim, df)
        assert "Diurnal Well-Mixed Layer EIV Audit" in eiv.summary()
    finally:
        win.close()
        app.processEvents()
