"""Deterministic offline integration and adversarial correction tests."""

import json
import zipfile
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import normet.pipeline.autopilot as ap
from normet.agent import DiagnosticSignals, JobStore, Tools, verify_scientific_capsule
from normet.core.exceptions import ConfigError, DataError
from normet.eval.benchmarks import make_synthetic_benchmark
from normet.pipeline import AutopilotConfig, run_autopilot

PLAIN = AutopilotConfig(
    backend="world_model",
    n_cores=1,
    allow_world_model_challenger=False,
    allow_dml_challenger=False,
    model_config={"met_head": "linear", "met_interactions": False},
    normalise_config={"n_samples": 12},
)


def weather(n=240):
    rng = np.random.default_rng(222)
    ws = rng.uniform(1, 6, n)
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2022", periods=n, freq="h"),
            "ws": ws,
            "value": 20 * np.exp(-0.15 * ws) + rng.normal(0, 0.5, n),
            "blh": rng.uniform(100, 900, n),
            "temp": np.nan,
        }
    )


def test_f2_real_log_correction_and_challengers(tmp_path):
    pytest.importorskip("lightgbm")
    b = make_synthetic_benchmark("F2_multiplicative", n_days=70, seed=42)
    cfg = AutopilotConfig(
        n_cores=1,
        normalise_config={"n_samples": 20},
        max_correction_rounds=1,
        model_config={"n_trials": 50, "cv_folds": 5, "n_estimators": 60},
        output_dir=tmp_path,
    )
    r = run_autopilot(b.df, config=cfg)
    initial = next(b for b in r.branches if b.stage == "primary")
    corrections = [b for b in r.branches if b.stage == "correction"]
    assert initial.metrics["recommended_coordinate"] == "log1p"
    assert len(corrections) == 1 and corrections[0].accepted
    assert r.signals.log_transform and r.selected_route == "lightgbm_log1p"
    assert r.signals.interaction_rho_lb_log < initial.metrics["interaction_rho_lb_raw"]
    assert r.signals.test_rmse <= initial.metrics["test_rmse"]
    assert r.signals.cv_r2 >= initial.metrics["cv_r2"]
    assert {"paired", "normalised"} <= set(r.normalised)
    assert r.signals.challenger_routes == ["world_model", "dml"]
    assert len(r.arbitration["daily_correlations"]) == 2
    assert verify_scientific_capsule(r.capsule_path).ok
    with zipfile.ZipFile(r.capsule_path) as z:
        assert z.read("artifacts/normalised.csv") == (tmp_path / "normalised.csv").read_bytes()
        assert json.loads(z.read("artifacts/autopilot_summary.json")) == r.to_dict()
        assert len(json.loads(z.read("research_graph.json"))["nodes"]) == len(r.branches)


@pytest.mark.parametrize(("budget", "worse"), [(0, False), (1, True), (1, False)])
def test_never_replace_with_inferior_or_unverified_fit(monkeypatch, budget, worse):
    calls = []

    def fit(study, backend, logged=False):
        calls.append(logged)
        frame = study.frame.set_index("date")[["value"]].rename(columns={"value": "normalised"})
        s = DiagnosticSignals(
            backend=backend,
            log_transform=logged,
            recommended_coordinate="log1p",
            test_r2=0.45 if logged and worse else 0.9,
            rc_score_linear=0.1,
            interaction_rho_lb_raw=0.4,
            interaction_rho_lb_log=0.05 if worse else None,
        )
        return frame + (10 if logged else 0), s, {}

    monkeypatch.setattr(ap, "_fit", fit)
    df = weather()
    r = run_autopilot(df, config=replace(PLAIN, backend="lightgbm", max_correction_rounds=budget))
    assert calls == ([False, True] if budget else [False])
    np.testing.assert_allclose(r.normalised.normalised, df.value)
    assert not r.signals.log_transform


def test_thermal_and_conserved_ox():
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(11)
    n = 500
    temp = rng.uniform(-4, 30, n)
    ws = rng.uniform(1, 8, n)
    value = np.exp(3.2 + 0.055 * np.maximum(16 - temp, 0) - 0.08 * ws + rng.normal(0, 0.03, n))
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020", periods=n, freq="D"),
            "t2m": temp,
            "ws": ws,
            "O3": value,
            "no2": 50 - value * 0.3,
        }
    )
    r = run_autopilot(
        df,
        "O3",
        config=AutopilotConfig(
            n_cores=1,
            model_config={"n_trials": 1, "n_estimators": 30},
            normalise_config={"n_samples": 10},
            allow_log_correction=False,
            allow_dml_challenger=False,
        ),
    )
    assert r.signals.thermal_mediation_detected and r.signals.recommended_estimand == "C"
    assert all(r.facts.get("estimand_" + k) for k in "ABC")
    assert next(b for b in r.branches if b.route == "ox").metrics["conservation_max_err"] < 1e-10
    assert r.signals.challenger_routes == ["world_model"]


@pytest.mark.parametrize("artifact", [True, False])
def test_eiv_sensitivity_uses_actual_diurnal_audit(monkeypatch, artifact):
    # Supply a controlled normalised level to isolate the physical diagnostic and fusion.
    df = weather(120 * 24).rename(columns={"timestamp": "date"})
    t = np.arange(len(df)) / len(df)
    day = df.date.dt.hour.between(13, 16)
    df["value"] = np.where(day, 60.0, 30.0) * np.exp(-0.35 * t)
    if not artifact:
        # Inject a changing nocturnal bias and wind-dependent leakage. A perfectly
        # linear noiseless log ratio has zero variance for its slope test.
        df.loc[~day, "value"] *= np.exp(0.6 * t[~day] - 0.03 * df.loc[~day, "ws"])

    def controlled(frame, **kwargs):
        y = frame.set_index("date").value
        return (
            pd.DataFrame({"normalised": y, "paired": y, "observed": y, "factual": y}),
            None,
            frame,
        )

    monkeypatch.setattr(ap, "do_all", controlled)
    r = run_autopilot(df, config=PLAIN)
    branch = next(b for b in r.branches if b.route == "eiv")
    assert r.signals.eiv_scale_artifact_suspected is artifact
    assert ("W_DIURNAL_EIV" in r.summary()) is not artifact
    if artifact:
        assert "I_EIV_SCALE_ARTIFACT" in r.summary() and not branch.accepted
    else:
        assert branch.metrics["mean_absolute_blh_change"] > 0


def test_world_model_profile_and_ood(tmp_path):
    df = weather()
    r = run_autopilot(df, config=PLAIN, covariates=["value", "ws", "blh", "temp"])
    assert r.signals.test_r2 is not None and r.signals.step_hours == 1
    assert r.branches[0].metrics["met"] == ["ws", "blh"]
    cfg = replace(PLAIN, counterfactual_met_shifts={"ws": 100}, output_dir=tmp_path)
    r = run_autopilot(df, config=cfg)
    assert r.epistemic_audit.verdict == "REFUSED" and not r.epistemic_audit.reliable
    assert "REFUSED" in r.summary() and "E_OOD_SCENARIO" in r.summary()
    assert r.signals.scenario_in_support is False and "ws" in r.signals.scenario_out_of_range_cols
    assert (
        r.signals.scenario_extrapolation_rate
        == r.world_model_rollout.separability_certificate["scenario_extrapolation_rate"]
    )
    assert verify_scientific_capsule(r.capsule_path).ok
    with pytest.raises(ConfigError):
        run_autopilot(df, config=replace(cfg, counterfactual_met_shifts={"value": 2}))
    with pytest.raises(DataError):
        run_autopilot(df[["timestamp", "value", "temp"]], config=PLAIN)


def test_panel_arbitration_uses_holdout_and_refuses_small_pool(tmp_path):
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=55, freq="D")
    shared = rng.normal(size=55) * 4
    df = pd.concat(
        [
            pd.DataFrame(
                dict(
                    date=dates,
                    unit=str(i),
                    value=30
                    + i
                    + shared
                    + rng.normal(0, 0.2, 55)
                    - 5 * ((i == 0) & (np.arange(55) >= 40)),
                    ws=rng.normal(size=55),
                )
            )
            for i in range(7)
        ]
    )
    cfg = AutopilotConfig(
        unit_col="unit", treated_unit="0", cutoff=dates[40], n_cores=1, output_dir=tmp_path
    )
    r = run_autopilot(df, config=cfg)
    assert r.selected_route == "ascm" and r.signals.scm_backend == "mcnnm"
    assert set(r.arbitration["estimates"]) == {"ascm", "sdid", "mcnnm"}
    assert r.signals.challenger_sign_consistent and r.signals.scm_pre_holdout_used
    m = r.scm_result["estimators"]["mcnnm"]
    held = m.loc[m.index < dates[40], "effect_holdout"]
    obs = m.loc[held.index, "observed"]
    rmse = np.sqrt(np.mean(held**2))
    assert r.signals.scm_pre_rmse == pytest.approx(rmse)
    assert r.signals.scm_pre_r2 == pytest.approx(
        1 - (held**2).sum() / ((obs - obs.mean()) ** 2).sum()
    )
    assert r.signals.scm_rmspe_ratio == pytest.approx(
        np.sqrt(np.mean(m.loc[m.index >= dates[40], "effect"] ** 2)) / rmse
    )
    assert r.signals.scm_placebo_p_value is not None
    replayed = ap.extract_diagnostic_signals(scm_result=r.scm_result)
    assert replayed.scm_pre_holdout_used and replayed.scm_pre_rmse == pytest.approx(rmse)
    assert verify_scientific_capsule(r.capsule_path).ok
    weak = run_autopilot(df[df.unit.isin(["0", "1"])], config=replace(cfg, output_dir=None))
    assert weak.epistemic_audit.verdict == "REFUSED" and "E_SCM_UNIDENTIFIED" in weak.summary()


def test_tools_paths_and_mcp(tmp_path, monkeypatch):
    from normet.app import mcp_server as m

    root = tmp_path / "permitted"
    monkeypatch.setenv("NORMET_MCP_ROOTS", str(root))
    tools = Tools(JobStore(str(root / "store")))
    outside = str(tmp_path / "outside.csv")
    for invoke in (
        lambda: tools.start_autopilot(data=outside),
        lambda: tools.verify_capsule(outside),
        lambda: tools.export_capsule(str(root / "a.zip"), {}, artifacts=[outside]),
        lambda: tools.export_capsule(outside, {}),
    ):
        with pytest.raises(PermissionError):
            invoke()
    assert json.loads(tools.epistemic_audit({}))["verdict"] == "CAVEATED"
    path = tools.export_capsule(str(root / "a.zip"), {"test_r2": 0.9})
    assert json.loads(tools.verify_capsule(path))["ok"]
    source = root / "input.csv"
    weather().to_csv(source, index=False)
    monkeypatch.setattr(tools, "_start", lambda kind, argv, label: argv)
    argv = tools.start_autopilot(data=str(source), backend="world_model")
    assert argv[:3] == ["lab", "autopilot", str(source)]
    assert len(m.CORE_TOOLS) == 14 and len(m._MCP_METHODS) + 1 == 46
    assert {"epistemic_audit", "start_autopilot", "export_capsule", "verify_capsule"} <= dict(
        m._MCP_METHODS
    ).keys()


def test_cli(tmp_path):
    pytest.importorskip("click")
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    source = tmp_path / "input.csv"
    weather().to_csv(source, index=False)
    runner = CliRunner()
    cli = _build_cli()
    result = runner.invoke(
        cli,
        [
            "lab",
            "autopilot",
            str(source),
            "--backend",
            "world_model",
            "--met-shifts",
            '{"ws":100}',
            "--out",
            str(tmp_path),
            "--model-config",
            json.dumps(PLAIN.model_config),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "REFUSED" in result.output
    capsule = tmp_path / "capsule.zip"
    assert runner.invoke(cli, ["lab", "verify-capsule", str(capsule)]).exit_code == 0
    capsule.write_bytes(b"corrupt")
    assert runner.invoke(cli, ["lab", "verify-capsule", str(capsule)]).exit_code != 0


def test_auto_short_record_uses_injected_icn_and_disables_debias(monkeypatch):
    seen = {}

    def icn(df, **kwargs):
        seen.update(kwargs)
        y = df.set_index("date").value
        return pd.DataFrame({"normalised": y, "observed": y, "paired": y, "factual": y}), None, df

    monkeypatch.setattr(ap, "do_all", icn)
    result = run_autopilot(
        weather(),
        config=replace(PLAIN, backend="auto", model_config={"pipeline": object(), "debias": True}),
    )
    assert seen["backend"] == "chronos" and seen["chronos_mode"] == "icn"
    assert seen["model_config"]["debias"] is False
    assert "W_SHORT_RECORD_DEBIAS" in result.summary()
    assert result.signals.test_r2 is None


def test_no_identifiable_trend_is_refused():
    result = run_autopilot(weather().assign(value=1.0), config=PLAIN)
    assert result.epistemic_audit.verdict == "REFUSED" and result.normalised is None
    assert result.signals.test_r2 is None and "E_UNIDENTIFIED_TREND" in result.summary()


@pytest.mark.parametrize("days", [14, 15, 70])
def test_primary_trend_inference(monkeypatch, days):
    from normet.analysis.trend import trend

    rng = np.random.default_rng(19)
    dates = pd.date_range("2023", periods=days)
    y = pd.Series(np.cumsum(rng.normal(size=days)) + np.arange(days) * 2, index=dates)
    if days == 15:
        y = pd.Series(2 * np.arange(days) + rng.normal(size=days), index=dates)
    df = pd.DataFrame({"date": dates, "value": y.values, "ws": rng.random(days)})
    monkeypatch.setattr(
        ap,
        "_fit",
        lambda *args: (y.to_frame("normalised"), DiagnosticSignals(backend="world_model"), {}),
    )
    r = run_autopilot(df, config=PLAIN)
    f = r.facts.get("trend")
    assert next(b for b in r.branches if b.stage == "trend").metrics["p_value"] == f.p_value
    if days < 15:
        assert f.p_value is None
    else:
        tr = trend(y, n_bootstrap=200, seed=PLAIN.seed)
        assert tr.ar_autocorrelated == (days == 70)
        assert f.p_value == (tr.p_wald_boot if tr.ar_autocorrelated else tr.test.p)
        assert f.ci_low == (tr.boot_ci_low if tr.boot_ci_low is not None else tr.slope.ci_low)
        assert f.ci_high == (tr.boot_ci_high if tr.boot_ci_high is not None else tr.slope.ci_high)


def test_ascm_diagnostics_survive_mcnnm_failure(monkeypatch):
    import normet.causal as causal

    original = causal.run_scm

    def run(*args, **kwargs):
        if kwargs.get("scm_backend") == "mcnnm":
            raise DataError("Insufficient holdout")
        return original(*args, **kwargs)

    monkeypatch.setattr(causal, "run_scm", run)
    rng = np.random.default_rng(7)
    dates = pd.date_range("2020", periods=50)
    shared = rng.normal(size=50)
    df = pd.concat(
        [
            pd.DataFrame(dict(date=dates, unit=str(i), value=shared + rng.normal(0, 0.1, 50)))
            for i in range(6)
        ]
    )
    result = run_autopilot(
        df, config=AutopilotConfig(unit_col="unit", treated_unit="0", cutoff=dates[35], n_cores=1)
    )
    assert result.signals.scm_backend == "ascm"
    for key in ("pre_r2", "pre_rmse", "rmspe_ratio"):
        value = getattr(result.signals, "scm_" + key)
        assert value is not None and value == result.arbitration["estimators"]["ascm"][key]
    assert result.epistemic_audit.verdict == "REFUSED"
