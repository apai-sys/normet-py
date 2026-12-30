"""Offline scientific evidence, claim and ZIP integrity regressions."""

import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from normet.agent import (
    ClaimLedger,
    DiagnosticSignals,
    FactRecord,
    FactStore,
    audit_claims,
    default_deweather_graph,
    evaluate_epistemic_audit,
    export_scientific_capsule,
    extract_diagnostic_signals,
    verify_scientific_capsule,
)
from normet.core.exceptions import DataError
from normet.utils.provenance import NormetRun


def codes(audit):
    return {f.code for f in audit.findings}


@pytest.mark.parametrize("kind", ["trend", "general", "event", "policy_scm", "counterfactual"])
def test_zero_evidence(kind):
    audit = evaluate_epistemic_audit(
        DiagnosticSignals(n_rows=100, test_r2=np.nan, span_days=300), claim_kind=kind
    )
    assert audit.verdict == "CAVEATED"
    assert "W_INSUFFICIENT_EVIDENCE" in codes(audit)


@pytest.mark.parametrize(
    ("signals", "code", "verdict"),
    [
        ({"cv_r2": 0.399}, "E_POOR_FIT", "REFUSED"),
        ({"test_r2": 0.4}, "W_MODERATE_FIT", "CAVEATED"),
        ({"extrapolation_rate": 0.36}, "E_EXTREME_EXTRAP", "REFUSED"),
        ({"rc_score_linear": 0.2501}, "E_HIGH_RESIDUAL_WEATHER", "REFUSED"),
        ({"rc_score_nonlinear": 0.301}, "E_HIGH_RESIDUAL_WEATHER", "REFUSED"),
        ({"recommended_coordinate": "log1p"}, "W_SCALE_MISMATCH", "CAVEATED"),
        (
            {"thermal_mediation_detected": True, "recommended_estimand": "C"},
            "W_THERMAL_MEDIATION",
            "CAVEATED",
        ),
        ({"eiv_severity": "high"}, "W_DIURNAL_EIV", "CAVEATED"),
        ({"challenger_sign_consistent": False}, "W_CHALLENGER_DISAGREE", "CAVEATED"),
        ({"span_days": 44.9}, "W_SHORT_RECORD_DEBIAS", "CAVEATED"),
    ],
)
def test_thresholds(signals, code, verdict):
    a = evaluate_epistemic_audit(DiagnosticSignals(**signals))
    assert a.verdict == verdict and code in codes(a)
    assert not a.reliable


def test_extraction_scale_artifact_and_held_out_only():
    run = NormetRun(
        pd.DataFrame({"normalised": [4], "paired": [5]}),
        metadata={"config": {"backend": "lightgbm", "log_transform": True}},
    )
    diag = SimpleNamespace(
        counterfactual_diagnostics={"rc_score_linear": 0.25, "recommended_coordinate": "log1p"},
        mrf_linear=0.6,
        diurnal_eiv={
            "severity": "high",
            "scale_artifact_suspected": True,
            "log_ratio_p_value": 0.8,
            "stagnation_divergence_p_value": np.nan,
        },
    )
    stats = pd.DataFrame({"set": ["training", "testing"], "R2": [1, 0.65], "RMSE": [0, 2]})
    s = extract_diagnostic_signals(diag, run=run, stats=stats, support={"extrapolation_rate": 0.35})
    assert s.wrf_linear == 0.6 and s.test_r2 == 0.65 and s.test_rmse == 2 and s.test_fac2 is None
    assert s.eiv_log_ratio_p_value == 0.8 and s.eiv_stagnation_p_value is None
    assert s.normalised_series_kind == "both"
    assert DiagnosticSignals.from_dict(json.loads(json.dumps(s.to_dict(), allow_nan=False))) == s
    audit = evaluate_epistemic_audit(s)
    assert audit.verdict == "CERTIFIED" and codes(audit) == {"I_EIV_SCALE_ARTIFACT"}
    assert audit.findings[0].severity == "info"
    assert extract_diagnostic_signals(stats=stats.iloc[:1]).test_r2 is None


@pytest.mark.parametrize("key", ["scenario_in_support", "model_separable", "reliable"])
def test_scenario_certificate(key):
    cert = {
        "scenario_in_support": True,
        "model_separable": True,
        "reliable": True,
        "scenario_extrapolation_rate": 0.01,
    }
    cert[key] = False
    signals = extract_diagnostic_signals(rollout=SimpleNamespace(separability_certificate=cert))
    audit = evaluate_epistemic_audit(signals, claim_kind="counterfactual")
    assert "E_OOD_SCENARIO" in codes(audit) and audit.verdict == "REFUSED" and not audit.reliable


def test_scm_holdout_and_no_fallback():
    frame = pd.DataFrame(
        {
            "observed": [1.0, 4.0, 7.0, 5.0],
            "synthetic": [1.0, 4.0, 7.0, 2.0],
            "effect": [0.0, 0.0, 0.0, 3.0],
            "effect_holdout": [1.0, -1.0, 1.0, np.nan],
        },
        index=pd.date_range("2020", periods=4),
    )

    def read():
        return extract_diagnostic_signals(
            scm_result={
                "synthetic": frame,
                "pre_holdout": True,
                "placebo": {"p_value": 0.05},
                "n_donors": 4,
            },
            cutoff="2020-01-04",
            scm_backend="mcnnm",
            test_r2=0.01,
        )

    s = read()
    assert s.scm_pre_holdout_used and s.scm_pre_r2 == pytest.approx(1 - 3 / 18)
    assert s.scm_pre_rmse == 1 and s.scm_rmspe_ratio == 3
    audit = evaluate_epistemic_audit(s, claim_kind="policy_scm")
    assert codes(audit) == {"W_SCM_INSIGNIFICANT"}
    s.scm_pre_r2 = 0.29
    assert evaluate_epistemic_audit(s, claim_kind="policy_scm").verdict == "REFUSED"
    frame["effect_holdout"] = np.nan
    s = read()
    assert (
        not s.scm_pre_holdout_used and s.scm_pre_rmse is s.scm_pre_r2 is s.scm_rmspe_ratio is None
    )
    table = pd.DataFrame({"pre_rmse": [2, 4], "rmspe_ratio": [3, 5]}, index=["ascm", "mcnnm"])
    s = extract_diagnostic_signals(scm_result=table, scm_backend="mcnnm")
    assert s.scm_pre_rmse == 4 and s.scm_pre_r2 is None and s.scm_pre_holdout_used is None


def test_claim_ledger():
    store = FactStore(
        [
            FactRecord("main", "slope", -1.4, series_kind="normalised", p_value=0.05),
            FactRecord("event", "effect", 2.1, series_kind="paired", p_value=0.01),
        ]
    )
    store.merge(FactStore([FactRecord("test", "test_r2", 0.82, series_kind="diagnostic")]))
    assert FactStore.from_dict(json.loads(json.dumps(store.to_dict()))).query() == store.query()
    with pytest.raises(DataError):
        store.add(FactRecord("main", "slope", 0))
    ledger = ClaimLedger(store, evaluate_epistemic_audit(DiagnosticSignals(test_r2=0.1)))
    bad = ledger.audit(
        "R2=2.1. The paired long-term trend shows a statistically significant increase. "
        "The normalised event shows an increase. This reliably shows a causal effect."
    )
    assert not bad.ok and bad.blocking_violation
    assert {v.code for v in bad.violations} >= {
        "UNGROUNDED_NUMBER",
        "SERIES_KIND_MISMATCH",
        "SIGNIFICANCE_MISMATCH",
        "DIRECTION_MISMATCH",
        "CERTIFICATE_REFUSED",
    }
    assert ledger.audit("可靠证明政策有效，趋势明确上升。").blocking_violation
    assert ledger.audit(
        "REFUSED. Cannot confirm causal effects. R²=0.82. "
        "Normalised trend slope=-1.4, not statistically significant. "
        "Paired event effect=2.1, a significant rise."
    ).ok
    assert len(ledger.entries) == 3
    assert not audit_claims("Trend slope=+1.4", store).ok
    assert not audit_claims("Event effect=-2.1", store).ok
    assert not audit_claims("p=0.001", store).ok
    assert not audit_claims("Trend p < 0.05", store).ok
    assert audit_claims("Normalised trend declined by 1.4, p >= 0.05", store).ok
    assert not audit_claims("Normalised trend declined by 7.2", store).ok
    assert not audit_claims("Event effect=2.1", store).ok
    assert not audit_claims("RMSE=1", FactStore()).ok


@pytest.fixture
def capsule(tmp_path):
    artifact = tmp_path / "output.csv"
    artifact.write_bytes(b"abc")
    s = DiagnosticSignals(test_r2=0.9)
    return export_scientific_capsule(
        tmp_path / "capsule.zip",
        signals=s,
        epistemic_audit=evaluate_epistemic_audit(s),
        facts=FactStore(),
        commands=["example"],
        research_graph=default_deweather_graph("NO2"),
        artifacts=[artifact],
    )


def test_capsule_atomicity_and_roundtrip(capsule):
    check = verify_scientific_capsule(capsule)
    assert check.ok and check.checked_files == 6 and len(check.manifest["manifest_sha256"]) == 64
    before = capsule.read_bytes()
    s = DiagnosticSignals()
    with pytest.raises(FileNotFoundError):
        export_scientific_capsule(
            capsule,
            signals=s,
            epistemic_audit=evaluate_epistemic_audit(s),
            facts=FactStore(),
            artifacts=[capsule.with_suffix(".missing")],
        )
    assert before == capsule.read_bytes()


@pytest.mark.parametrize(
    "member", ["artifacts/output.csv", "signals.json", "manifest.json", "whitespace"]
)
def test_tamper(capsule, member):
    with zipfile.ZipFile(capsule) as src:
        data = {name: src.read(name) for name in src.namelist()}
    if member == "whitespace":
        data["manifest.json"] += b" "
    else:
        body = bytearray(data[member])
        pos = (
            body.index(b"0.9") + 2
            if member == "signals.json"
            else body.index(b"created_utc")
            if member == "manifest.json"
            else 0
        )
        body[pos] ^= 1
        data[member] = bytes(body)
    with zipfile.ZipFile(capsule, "w") as dst:
        for name, raw in data.items():
            dst.writestr(name, raw)
    assert not verify_scientific_capsule(capsule).ok


@pytest.mark.parametrize(
    "name", ["../escape", "artifacts/../../file", "/etc/tmp", r"..\escape", r"C:\absolute"]
)
def test_path_and_malformed(capsule, name):
    with zipfile.ZipFile(capsule, "a") as dst:
        dst.writestr(name, b"")
    check = verify_scientific_capsule(capsule)
    assert not check.ok and "Unsafe" in check.errors[0]
    capsule.write_bytes(b"not a zip")
    assert not verify_scientific_capsule(capsule).ok


def test_diagnostic_direction_is_local():
    facts = FactStore(
        [
            FactRecord("trend", "slope", -1, series_kind="normalised"),
            FactRecord("fit", "test_r2", 0.85, series_kind="diagnostic"),
            FactRecord("error", "test_rmse", 2, series_kind="diagnostic"),
        ]
    )
    for text in ("Model fit significantly increased to R2 = 0.85", "Test RMSE decreased to 2.0"):
        audit = audit_claims(text, facts)
        assert audit.ok and audit.checked == 1
    assert not audit_claims("Test RMSE decreased to 1.0", facts).ok
    mixed = audit_claims("R2 = 0.85 and the trend significantly increased", facts)
    assert {v.code for v in mixed.violations} == {"SIGNIFICANCE_MISMATCH", "DIRECTION_MISMATCH"}


def test_capsule_rejects_directory(tmp_path):
    signals = DiagnosticSignals()
    with pytest.raises(DataError, match="not a regular file"):
        export_scientific_capsule(
            tmp_path / "bad.zip",
            signals=signals,
            epistemic_audit=evaluate_epistemic_audit(signals),
            facts=FactStore(),
            artifacts=[tmp_path],
        )
    assert not (tmp_path / "bad.zip").exists()


def test_epistemic_tools_sandbox_mcp_and_cli_verify_capsule(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from normet.agent import JobStore, Tools
    from normet.app import mcp_server as m
    from normet.app.cli import _build_cli

    root = tmp_path / "permitted"
    root.mkdir()
    monkeypatch.setenv("NORMET_MCP_ROOTS", str(root))
    tools = Tools(JobStore(str(root / "store")))
    outside = str(tmp_path / "outside.csv")
    for invoke in (
        lambda: tools.verify_capsule(outside),
        lambda: tools.export_capsule(str(root / "a.zip"), {}, artifacts=[outside]),
        lambda: tools.export_capsule(outside, {}),
    ):
        with pytest.raises(PermissionError):
            invoke()

    assert json.loads(tools.epistemic_audit({}))["verdict"] == "CAVEATED"
    path = tools.export_capsule(str(root / "a.zip"), {"test_r2": 0.9})
    assert json.loads(tools.verify_capsule(path))["ok"]
    assert len(m.CORE_TOOLS) == 14 and len(m._MCP_METHODS) + 1 == 37
    registered = dict(m._MCP_METHODS).keys()
    assert {"epistemic_audit", "export_capsule", "verify_capsule"} <= registered
    for removed in ("start_autopilot", "start_lab_study", "memory_priors", "monitor_check"):
        assert removed not in registered
        assert not hasattr(tools, removed)

    runner = CliRunner()
    cli = _build_cli()
    assert runner.invoke(cli, ["lab", "verify-capsule", path]).exit_code == 0
    (root / "a.zip").write_bytes(b"corrupt")
    assert runner.invoke(cli, ["lab", "verify-capsule", path]).exit_code != 0
