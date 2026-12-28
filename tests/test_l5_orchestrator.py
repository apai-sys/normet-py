"""The lab runs on generated observations and local adapters only."""

import json
import zipfile
from dataclasses import FrozenInstanceError, asdict, fields, replace

import numpy as np
import pandas as pd
import pytest

from normet.agent import verify_scientific_capsule
from normet.agent.orchestrator import (
    AcquisitionRegistry,
    AutonomyBudget,
    ComputeExecutor,
    DiagnosticSignals,
    EpisodicMemoryStore,
    FactStore,
    LabConfig,
    PreRegistrationSpec,
    ScientificLabOrchestrator,
    SkepticBrief,
    SkepticReviewer,
    _enforce_role_tool,
)
from normet.core.exceptions import DataError
from normet.eval.benchmarks import make_synthetic_benchmark


def weather():
    rng = np.random.default_rng(14)
    ws = rng.uniform(1, 7, 480)
    return pd.DataFrame(
        {
            "date": pd.date_range("2021", periods=len(ws), freq="h"),
            "ws": ws,
            "value": 30 - 2 * ws + rng.normal(size=len(ws)),
        }
    )


def local(**overrides):
    return replace(
        LabConfig(
            backend="world_model",
            model_config={"met_head": "linear", "met_interactions": False},
            normalise_config={"n_samples": 8},
            allow_dml_challenger=False,
        ),
        **overrides,
    )


def test_freeze_integrity():
    spec = PreRegistrationSpec(
        "test",
        "deweather_trend",
        "value",
        "slope",
        required_falsifications=["shuffle_control"],
        acceptance_thresholds={"fit": 0.4},
    )
    assert not spec.verify_integrity()
    spec.freeze()
    original = spec.spec_sha256
    assert spec.verify_integrity() and len(original) == 64
    with pytest.raises(FrozenInstanceError):
        spec.target = "new"
    with pytest.raises(TypeError):
        spec.acceptance_thresholds["fit"] = 0.1
    with pytest.raises(TypeError):
        spec.required_falsifications.clear()
    change = spec.amend("coordinate", "issue", {"allow_log_correction": True})
    assert change.timestamp and spec.amendments == [change] and spec.spec_sha256 == original
    with pytest.raises(TypeError):
        change.changes.clear()
    assert spec.verify_integrity()
    object.__setattr__(spec, "primary_estimand", "different")
    assert not spec.verify_integrity()
    with pytest.raises(DataError, match="pre-registration digest"):
        spec.freeze()


@pytest.mark.parametrize(
    ("role", "tool"),
    [
        ("architect", "run_autopilot"),
        ("skeptic", "export_scientific_capsule"),
        ("executor", "amend"),
        ("publisher", "openmeteo"),
        ("acquisition", "audit_claims"),
    ],
)
def test_role_boundaries(role, tool):
    with pytest.raises(PermissionError):
        _enforce_role_tool(role, tool)


def test_review_isolated(monkeypatch):
    assert {f.name for f in fields(SkepticBrief)} == {
        "spec",
        "signals",
        "facts",
        "df",
        "execution_metrics",
        "result_frames",
    }
    run = ComputeExecutor.execute
    review = SkepticReviewer.review
    seen = []

    def poisoned(self, *args):
        b = run(self, *args)
        b.narrative_summary = "SECRET_NARRATIVE"
        return b

    def inspect(self, brief):
        assert "SECRET_NARRATIVE" not in repr(brief)
        seen.append(brief)
        return review(self, brief)

    monkeypatch.setattr(ComputeExecutor, "execute", poisoned)
    monkeypatch.setattr(SkepticReviewer, "review", inspect)
    result = ScientificLabOrchestrator(local()).run(weather(), "Trend")
    assert seen and "SECRET_NARRATIVE" not in result.report_markdown
    assert "shuffle_control" in seen[0].spec.required_falsifications
    assert "shuffle_control" in result.redteam_history[0].falsification_metrics


def test_multiplicative_revision_capsule(tmp_path):
    pytest.importorskip("lightgbm")
    b = make_synthetic_benchmark("F2_multiplicative", n_days=70, seed=42)
    with EpisodicMemoryStore() as store:
        cfg = LabConfig(
            allow_log_correction=False,
            allow_dml_challenger=False,
            output_dir=tmp_path,
            memory_store=store,
            model_config={"n_trials": 25, "cv_folds": 5, "n_estimators": 60},
            normalise_config={"n_samples": 20},
        )
        r = ScientificLabOrchestrator(cfg).run(b.df, "Trend")
        assert r.revision_count == 1, r.to_dict()
        initial, final = r.redteam_history
        assert initial.blocking_issues[0].code == "COORDINATE_MISMATCH"
        assert r.spec.amendments[0].triggered_by_issue_id == initial.blocking_issues[0].issue_id
        assert r.spec.verify_integrity() and r.execution.signals.log_transform
        assert final.passed and r.final_audit.verdict != "REFUSED"
        assert r.research_graph.nodes["study-0"].status == "refuted"
        assert r.research_graph.nodes["study-1"].depends_on == ["study-0"]
        assert r.research_graph.is_complete()
        assert r.claim_audit.ok and r.claim_audit.checked and not r.claim_audit.blocking_violation
        assert store.list_episodes()[0]["spec_sha256"] == r.spec.spec_sha256
        assert verify_scientific_capsule(r.capsule_path).ok
        with zipfile.ZipFile(r.capsule_path) as archive:
            assert archive.read("artifacts/report.md").decode() == r.report_markdown
            assert json.loads(archive.read("artifacts/preregistration.json")) == asdict(r.spec)
            assert json.loads(archive.read("artifacts/redteam_report.json"))["passed"]
        json.dumps(r.to_dict(), allow_nan=False)


def test_ood_refusal(tmp_path):
    cfg = local(counterfactual_met_shifts={"ws": 100}, output_dir=tmp_path)
    r = ScientificLabOrchestrator(cfg).run(weather(), "Scenario")
    assert (
        r.revision_count == 0 and r.final_audit.verdict == "REFUSED" and not r.final_audit.reliable
    )
    assert not r.redteam_history[-1].passed and r.claim_audit.ok
    assert "OUT_OF_SUPPORT" in r.report_markdown and "REFUSED" in r.report_markdown
    assert verify_scientific_capsule(r.capsule_path).ok


def test_holdout_loo_and_backdating():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020", periods=55)
    common = 4 * rng.normal(size=55)
    df = pd.concat(
        [
            pd.DataFrame(
                dict(
                    date=dates,
                    unit=str(i),
                    value=30
                    + i
                    + common
                    + rng.normal(0, 0.2, 55)
                    - 5 * ((i == 0) & (np.arange(55) >= 40)),
                    ws=rng.normal(size=55),
                )
            )
            for i in range(7)
        ]
    )
    cfg = LabConfig(unit_col="unit", treated_unit="0", cutoff=dates[40])
    lab = ScientificLabOrchestrator(cfg)
    r = lab.run(df, "Policy")
    rt = r.redteam_history[0]
    assert {"pre_holdout", "placebo_in_time", "loo_donors", "placebo_in_space"} <= set(
        rt.checked_falsifications
    )
    assert rt.passed and r.claim_audit.ok
    metrics = rt.falsification_metrics
    assert metrics["scm_pre_holdout_used"] and abs(metrics["placebo_in_time"]) < 2
    assert metrics["loo_donors"] >= 2 and metrics["loo_max"] < 0
    small = lab.run(df[df.unit.isin(["0", "1"])], "Policy")
    assert (
        small.final_audit.verdict == "REFUSED"
        and "small_donor_pool" in small.acquisition.offline_blocked
    )


def test_multisite_failure_and_budget():
    df = pd.concat([weather().assign(site="ok"), weather().assign(site="bad", value="corrupt")])
    cfg = local(site_col="site")
    r = ScientificLabOrchestrator(cfg).run(df, "Study")
    assert set(r.execution.site_failures) == {"bad"} and set(r.execution.site_results) == {"ok"}
    assert r.final_audit.verdict == "REFUSED"
    cfg = local(autonomy_budget=AutonomyBudget(max_jobs=0))
    r = ScientificLabOrchestrator(cfg).run(weather(), "Study")
    assert not r.execution.autopilot_result and r.final_audit.verdict == "REFUSED"


def test_offline_registry():
    registry = AcquisitionRegistry()
    registry.register("openmeteo", lambda: pytest.fail("external request"))
    df = weather()
    cfg = local(acquisition_registry=registry)
    bare = df.drop(columns="ws")
    r = ScientificLabOrchestrator(cfg).run(bare, "Trend")
    assert "missing_meteorology" in r.acquisition.offline_blocked
    assert r.final_audit.verdict == "REFUSED"
    registry.register("openmeteo", lambda: df[["date", "ws"]], requires_network=False)
    r = ScientificLabOrchestrator(cfg).run(bare, "Trend")
    assert r.acquisition.acquired_sources == ["openmeteo"] and r.execution.autopilot_result


def test_unresolved_sign_disagreement():
    spec = PreRegistrationSpec(
        "test",
        "deweather_trend",
        "value",
        "slope",
        required_falsifications=["challenger_consistency"],
    ).freeze()
    brief = SkepticBrief(
        spec, DiagnosticSignals(challenger_sign_consistent=False), FactStore(), weather(), {}, {}
    )
    assert not SkepticReviewer().review(brief).passed


def test_failed_revision_overrides_a_passing_l4_verdict(monkeypatch):
    from normet.agent import RedTeamReport

    def blocked(self, brief):
        review = RedTeamReport()
        review.block("WEAK_FIT", "fit_check", "Review failed.", action="make_met_features")
        return review

    monkeypatch.setattr(SkepticReviewer, "review", blocked)
    config = local(max_revisions=1)
    r = ScientificLabOrchestrator(config).run(weather(), "Trend")
    assert r.revision_count == 1 and len(r.redteam_history) == 2
    assert r.execution.autopilot_result.epistemic_audit.verdict != "REFUSED"
    assert r.final_audit.verdict == "REFUSED" and not r.final_audit.reliable
    assert r.claim_audit.ok and "WEAK_FIT" in r.report_markdown
    assert config.autonomy_budget.consumed_corrections == 1
    assert all(node.status == "refuted" for node in r.research_graph.nodes.values())


def test_holdout_claim_requires_actual_held_out_rows():
    spec = PreRegistrationSpec(
        "policy",
        "policy_scm",
        "value",
        "ATT",
        required_falsifications=["pre_holdout"],
        design={"unit_col": "unit", "cutoff": "2020-02-01"},
    ).freeze()
    signals = DiagnosticSignals(scm_pre_holdout_used=True, scm_pre_r2=0.95, scm_n_donors=4)
    frame = pd.DataFrame(
        {"date": pd.date_range("2020", periods=35), "observed": np.arange(35.0), "effect": 0.0}
    )
    report = SkepticReviewer().review(
        SkepticBrief(spec, signals, FactStore(), frame, {}, {"mcnnm": frame.set_index("date")})
    )
    assert not report.passed and report.blocking_issues[0].code == "PRE_HOLDOUT"


def test_acquired_columns_enter_execution_and_charge_budget():
    df = weather()
    blh = pd.DataFrame({"date": df["date"], "blh": np.linspace(200.0, 900.0, len(df))})
    registry = AcquisitionRegistry()
    registry.register("era5", lambda: blh, requires_network=False)
    budget = AutonomyBudget(max_jobs=5)
    cfg = local(acquisition_registry=registry, autonomy_budget=budget)
    r = ScientificLabOrchestrator(cfg).run(df, "Check diurnal BLH trend", met_cols=["ws"])
    assert "era5" in r.acquisition.acquired_sources
    assert "blh" in r.acquisition.acquired_columns
    assert "blh" in r.execution.met_cols
    assert budget.consumed_jobs >= 2


def test_shuffle_control_detects_weather_leakage_under_constant_residual_offset():
    df = weather()
    spec = PreRegistrationSpec(
        "test",
        "deweather_trend",
        "value",
        "slope",
        required_falsifications=["shuffle_control"],
        acceptance_thresholds={"residual_weather": 0.25},
        design={"met": ["ws"]},
    ).freeze()
    # Add a large constant residual offset (+500) alongside strong linear weather leakage (4 * ws).
    norm = pd.DataFrame(
        {
            "observed": 500.0 + 4.0 * df["ws"].to_numpy(),
            "factual": np.zeros(len(df)),
        },
        index=df["date"],
    )
    brief = SkepticBrief(
        spec, DiagnosticSignals(), FactStore(), df, {"met_cols": ["ws"]}, {"normalised": norm}
    )
    report = SkepticReviewer().review(brief)
    assert not report.passed and report.blocking_issues[0].code == "WEATHER_LEAKAGE"
    assert report.falsification_metrics["residual_weather_r2"] > 0.95
