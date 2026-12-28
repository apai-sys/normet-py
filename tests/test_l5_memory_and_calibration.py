"""Privacy, deterministic advisory retrieval and paired synthetic calibration."""

import json
from dataclasses import FrozenInstanceError, asdict, replace

import pandas as pd
import pytest

from normet.agent import (
    EpisodicMemoryStore,
    StrategyCalibrationGate,
    evaluate_strategy_promotion,
    fingerprint_dataframe,
)
from normet.pipeline import AutopilotConfig


def fingerprint():
    frame = pd.DataFrame(
        dict(
            date=pd.date_range("2020", periods=60, freq="D"),
            t2m=4.0,
            blh=549.0,
            site="Alice",
            credential="token-abc",
            path="/raw/Alice",
        )
    )
    frame["PM2.5"] = 3847.916
    return fingerprint_dataframe(frame, "PM2.5", ["t2m", "blh"], unit_col="site")


def test_summary_privacy_and_storage(tmp_path):
    fp = fingerprint()
    assert fp.species_family == "pm25" and fp.span_bucket == "45-180d" and fp.step_hours == 24
    assert fp.has_blh and fp.has_temp and not fp.is_panel
    assert fp.missing_bucket == "low"
    path = tmp_path / "memory.sqlite"
    with EpisodicMemoryStore(path) as store:
        for item, route in [
            (fp, "world_model"),
            (fp, "world_model"),
            (replace(fp, species_family="o3"), "lightgbm"),
        ]:
            store.record_episode(
                item,
                traps_detected=["W_SCALE_MISMATCH"],
                winning_route=route,
                verdict="CAVEATED",
                metrics={
                    "test_r2": 0.74,
                    "raw": 3847.916,
                    "credential": "token-abc",
                    "path": "/raw/Alice",
                },
                redteam_issues=["COORDINATE_MISMATCH"],
                spec_sha256="a" * 64,
            )
        assert len(store.list_episodes(limit=2)) == 2
        with pytest.raises(ValueError):
            store.record_episode(
                fp,
                traps_detected=["/raw/Alice"],
                winning_route="world_model",
                verdict="CERTIFIED",
                metrics={},
                redteam_issues=[],
                spec_sha256="b" * 64,
            )
    with EpisodicMemoryStore(path) as store:
        rows = store.list_episodes()
        assert len(rows) == 3 and rows[0]["metrics"] == {"test_r2": 0.74}
        for raw in ("3847.916", "token-abc", "Alice", "/raw", "2020-01"):
            assert raw not in json.dumps([asdict(fp), rows])
        first, second = store.recommend_priors(fp)
        assert first.route == "world_model" and first.support_count == 2
        assert first.advisory_only and first.similarity == 1 > second.similarity >= 0
        assert store.recommend_priors(fp, top_k=1) == [first]
        with pytest.raises(FrozenInstanceError):
            first.advisory_only = False


CFG = AutopilotConfig(
    backend="world_model",
    model_config={"met_head": "linear", "met_interactions": False},
    normalise_config={"n_samples": 8},
    allow_mediation_branch=False,
    allow_eiv_branch=False,
    allow_dml_challenger=False,
)


def test_real_calibration_paired_and_offline():
    gate = StrategyCalibrationGate().evaluate_strategy_promotion(CFG, replace(CFG), n_days=20)
    assert gate.promoted and not gate.regressions
    assert gate.baseline_summary == gate.candidate_summary
    assert gate.candidate_summary["ood_refusal_accuracy"] == 1
    assert len(gate.case_results) == 3
    assert gate.candidate_summary["F1_additive"]["weekly_rmse"] > 0


def test_real_error_regression_is_not_offset_by_better_weekly_rmse():
    candidate = replace(CFG, model_config={**CFG.model_config, "alphas": (1e12,)})
    gate = evaluate_strategy_promotion(CFG, candidate, n_days=15, cases=["F1_additive"])
    assert not gate.promoted and "F1_additive: rmse" in gate.regressions
    assert "F1_additive: weekly_rmse" in gate.improvements


@pytest.mark.parametrize("fault", ["ood_refusal_accuracy", "clean refusal"])
def test_gate_veto(monkeypatch, fault):
    import normet.agent.memory as memory

    real = memory.run_autopilot

    def faulty(*args, **kwargs):
        result = real(*args, **kwargs)
        config = kwargs["config"]
        if not config.allow_log_correction:
            if config.counterfactual_met_shifts and fault == "ood_refusal_accuracy":
                result.epistemic_audit.verdict = "CERTIFIED"
            elif result.normalised is not None and fault == "clean refusal":
                result.epistemic_audit.verdict = "REFUSED"
        return result

    monkeypatch.setattr(memory, "run_autopilot", faulty)
    gate = evaluate_strategy_promotion(
        CFG, replace(CFG, allow_log_correction=False), n_days=15, cases=["F1_additive"]
    )
    assert not gate.promoted and any(fault in msg for msg in gate.regressions)
