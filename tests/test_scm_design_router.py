"""Tests for outcome-blind pre-cutoff SCM design routing, ResearchGraph gating, and epistemic concordance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.agent import (
    AutonomyBudget,
    AutonomyLevel,
    HypothesisNode,
    default_deweather_graph,
    evaluate_epistemic_audit,
    extract_diagnostic_signals,
)
from normet.agent.assistant_kernel import AssistantPolicyGate
from normet.causal import (
    SCMDesignRecommendation,
    compare_scm_estimators,
    recommend_scm_design,
    run_scm,
)


def _make_panel(
    n_pre: int = 36,
    n_post: int = 12,
    n_donors: int = 5,
    *,
    treated_offset: float = 0.0,
    post_shock: float = -8.0,
    int_ids: bool = False,
    seed: int = 0,
) -> tuple[pd.DataFrame, str]:
    rng = np.random.default_rng(seed)
    n_tot = n_pre + n_post
    dates = pd.date_range("2020-01-01", periods=n_tot, freq="MS")
    cutoff = dates[n_pre].strftime("%Y-%m-%d")
    t = np.arange(n_tot, dtype=float)
    factor = 20.0 + 4.0 * np.sin(2.0 * np.pi * t / 12.0) - 0.1 * t
    rows: list[dict[str, object]] = []
    for j in range(1, n_donors + 1):
        uid: object = j + 1 if int_ids else f"D{j}"
        y = (2.0 * j) + (0.8 + 0.05 * j) * factor + rng.normal(0.0, 0.25, n_tot)
        for d, val in zip(dates, y, strict=True):
            rows.append({"date": d, "ID": uid, "value": float(val)})
    tid: object = 1 if int_ids else "T"
    y_tr = treated_offset + 5.0 + 0.95 * factor + rng.normal(0.0, 0.25, n_tot)
    y_tr[n_pre:] += post_shock
    for d, val in zip(dates, y_tr, strict=True):
        rows.append({"date": d, "ID": tid, "value": float(val)})
    return pd.DataFrame(rows), cutoff


def test_recommend_scm_design_is_strictly_outcome_blind() -> None:
    """Mutating post-cutoff outcomes, exposures, or NaNs must leave the pre-registered design bit-identical."""
    df_a, cutoff = _make_panel(post_shock=-15.0, treated_offset=35.0)
    df_a["exp"] = 0.2
    df_b = df_a.copy()
    post_mask = pd.to_datetime(df_b["date"]) >= pd.Timestamp(cutoff)
    df_b.loc[post_mask, "value"] = np.where(df_b.loc[post_mask, "ID"] == "T", 9999.0, -500.0)
    df_b.loc[post_mask, "exp"] = 1e6

    rec_a = recommend_scm_design(df_a, treated_unit="T", cutoff_date=cutoff)
    rec_b = recommend_scm_design(df_b, treated_unit="T", cutoff_date=cutoff)
    assert isinstance(rec_a, SCMDesignRecommendation)
    assert rec_a == rec_b
    assert rec_a.backend == "ascm"
    assert rec_a.backend_kwargs == {"demean": True}
    assert rec_a.convex_hull_outside is True

    # Lazy top-level symbol resolution also works.
    assert nm.recommend_scm_design is recommend_scm_design
    assert nm.SCMDesignRecommendation is SCMDesignRecommendation


def test_recommend_scm_design_structural_branches_and_short_panel_guard() -> None:
    """Routes gappy panels to mcnnm, spillover panels to transport, and donor-free panels to harmonic."""
    df, cutoff = _make_panel(n_pre=30, n_post=10)

    # 1. Staggered/gappy donor missingness collapsing complete cases -> mcnnm(pre_holdout=True)
    gappy = df.copy()
    pre_dates = sorted(pd.unique(gappy.loc[gappy["date"] < pd.Timestamp(cutoff), "date"]))
    for j, u in enumerate(("D1", "D2", "D3", "D4", "D5")):
        drop_slice = pre_dates[j * 6 : (j + 1) * 6]
        gappy.loc[(gappy["ID"] == u) & gappy["date"].isin(drop_slice), "value"] = np.nan
    rec_gappy = recommend_scm_design(gappy, treated_unit="T", cutoff_date=cutoff)
    assert rec_gappy.backend == "mcnnm"
    assert rec_gappy.backend_kwargs == {"pre_holdout": True}
    assert rec_gappy.n_pre_complete == 0
    assert rec_gappy.complete_case_loss == pytest.approx(1.0)

    # 2. Gappy panel WITH spillover_exposure -> transport(scm_backend='mcnnm')
    gappy["footprint"] = np.linspace(0.0, 1.0, len(gappy))
    rec_gt = recommend_scm_design(
        gappy, treated_unit="T", cutoff_date=cutoff, spillover_exposure="footprint"
    )
    assert rec_gt.backend == "transport"
    assert rec_gt.backend_kwargs == {"scm_backend": "mcnnm"}

    # 3. Balanced panel WITH spillover_exposure -> transport(scm_backend='ascm')
    df_exp = df.copy()
    df_exp["footprint"] = 0.5
    rec_tr = recommend_scm_design(
        df_exp, treated_unit="T", cutoff_date=cutoff, spillover_exposure="footprint"
    )
    assert rec_tr.backend == "transport"
    assert rec_tr.backend_kwargs == {"scm_backend": "ascm"}

    # Regression for Audit Finding 3b: wide spillover_exposure with numeric RangeIndex must raise, not parse as 1970.
    bad_wide = pd.DataFrame({"D1": [0.1, 0.2, 0.3]})
    with pytest.raises(ValueError, match="DatetimeIndex or date column"):
        recommend_scm_design(df, treated_unit="T", cutoff_date=cutoff, spillover_exposure=bad_wide)

    # 4. Regression for Audit Finding 2: short 8-period pre-panel with 1 missing row (12.5% loss) stays ascm.
    short_df, short_cut = _make_panel(n_pre=8, n_post=4)
    first_pre = short_df["date"].min()
    short_df.loc[(short_df["ID"] == "D1") & (short_df["date"] == first_pre), "value"] = np.nan
    rec_short = recommend_scm_design(short_df, treated_unit="T", cutoff_date=short_cut)
    assert rec_short.backend == "ascm"
    assert rec_short.n_pre_complete == 7

    # 5. Zero donors -> harmonic ITS fallback
    rec_its = recommend_scm_design(df, treated_unit="T", cutoff_date=cutoff, donors=[])
    assert rec_its.backend == "harmonic"
    assert rec_its.donors == ()
    assert rec_its.comparison_estimators == ()


def test_run_scm_auto_forwards_spatial_screening_and_supports_integer_unit_ids() -> None:
    """run_scm(scm_backend='auto') preserves native integer IDs and falls back cleanly when spatial donut drops all donors."""
    # Integer unit IDs (Audit Finding 4 regression)
    int_df, cutoff = _make_panel(int_ids=True, post_shock=-10.0)
    out_int = run_scm(
        df=int_df,
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit=1,
        cutoff_date=cutoff,
        donors=None,
        scm_backend="auto",
    )
    assert out_int.attrs["scm_design"]["backend"] == "ascm"
    assert out_int.attrs["scm_design"]["donors"] == [2, 3, 4, 5, 6]
    post_eff = out_int.loc[out_int.index >= pd.Timestamp(cutoff), "effect"].mean()
    assert -12.0 < float(post_eff) < -8.0

    # Spatial donut screening dropping all close donors + warning on ignored spillover_exposure in ITS fallback (Audit Finding 1)
    sp_df, sp_cut = _make_panel(n_pre=24, n_post=6, n_donors=2, post_shock=-6.0)
    coords = {"T": (51.50, -0.12), "D1": (51.51, -0.11), "D2": (51.49, -0.13)}
    sp_df["lat"] = sp_df["ID"].map(lambda u: coords[str(u)][0])
    sp_df["lon"] = sp_df["ID"].map(lambda u: coords[str(u)][1])
    sp_df["exp"] = 0.1
    with pytest.warns(UserWarning, match="spillover_exposure is ignored"):
        out_its = run_scm(
            df=sp_df,
            date_col="date",
            unit_col="ID",
            outcome_col="value",
            treated_unit="T",
            cutoff_date=sp_cut,
            donors=None,
            scm_backend="auto",
            min_distance_km=50.0,
            spillover_exposure="exp",
        )
    assert out_its.attrs["scm_design"]["backend"] == "harmonic"
    assert {"observed", "synthetic", "effect", "lower", "upper"} <= set(out_its.columns)


def test_research_graph_commit_scm_design_and_epistemic_concordance() -> None:
    """ResearchGraph gates commit_scm_design and epistemic audit flags challenger sign flips while ignoring naive DiD alone."""
    df, cutoff = _make_panel(treated_offset=25.0, post_shock=-9.0)
    rec = recommend_scm_design(df, treated_unit="T", cutoff_date=cutoff)

    graph = default_deweather_graph("NO2", has_panel=True)
    for step in ("data", "setup", "train", "normalise", "decompose"):
        graph.mark_supported(step, "ok")

    sup_gate = AssistantPolicyGate()
    with pytest.raises(PermissionError, match="commit_scm_design"):
        graph.commit_scm_design(rec, gate=sup_gate, target_id="NO2")

    auto_gate = AssistantPolicyGate(
        autonomy_level=AutonomyLevel.L4_AUTONOMOUS_BUDGETED,
        budget=AutonomyBudget(max_jobs=4).to_dict(),
    )
    node = graph.commit_scm_design(rec, gate=auto_gate, target_id="NO2")
    assert node.status == "supported"
    assert len(node.artifact_sha256) == 64
    assert [n.node_id for n in graph.ready_nodes()] == ["scm"]

    # Refutation branching when donor-free ITS fallback is disallowed for strict panel study
    g2 = default_deweather_graph("NO2", has_panel=True)
    for step in ("data", "setup", "train", "normalise", "decompose"):
        g2.mark_supported(step, "ok")
    rec_empty = recommend_scm_design(df, treated_unit="T", cutoff_date=cutoff, donors=[])
    refuted = g2.commit_scm_design(rec_empty, allow_its_fallback=False)
    assert refuted.status == "refuted"
    g2.branch_on_refutation(
        "design", [HypothesisNode("its_design", "ITS fallback", "Use harmonic ITS", "run_its")]
    )
    assert [n.node_id for n in g2.ready_nodes()] == ["its_design"]

    # Real comparison table concordance -> CERTIFIED / consistent
    comp = compare_scm_estimators(
        df,
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="T",
        cutoff_date=cutoff,
        donors=list(rec.donors),
        estimators=rec.comparison_estimators,
    )
    sig_ok = extract_diagnostic_signals(scm_result=comp, scm_backend=rec.backend, scm_n_donors=5)
    assert sig_ok.challenger_sign_consistent is True
    assert sig_ok.challenger_agreement == 1.0
    assert set(sig_ok.challenger_routes) == {"sdid", "mcnnm"}

    # Synthetic-control challenger sign flip -> W_CHALLENGER_DISAGREE (CAVEATED), while naive did flip alone does not
    comp_did_flip = comp.copy()
    comp_did_flip.loc["did", "post_att"] = 5.0
    sig_did = extract_diagnostic_signals(scm_result=comp_did_flip, scm_backend="ascm")
    assert sig_did.challenger_sign_consistent is True

    comp_sc_flip = comp.copy()
    comp_sc_flip.loc["sdid", "post_att"] = 4.5
    sig_flip = extract_diagnostic_signals(scm_result=comp_sc_flip, scm_backend="ascm")
    assert sig_flip.challenger_sign_consistent is False
    assert sig_flip.challenger_agreement == pytest.approx(0.5)
    audit = evaluate_epistemic_audit(sig_flip, claim_kind="policy_scm")
    assert audit.verdict == "CAVEATED"
    assert "W_CHALLENGER_DISAGREE" in {f.code for f in audit.findings}


def test_cli_scm_run_supports_auto_and_harmonic_backends(tmp_path) -> None:
    """CLI `normet scm run --backend auto` and `--backend harmonic` execute cleanly."""
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    df, cutoff = _make_panel(n_pre=24, n_post=6, post_shock=-7.0)
    in_csv = tmp_path / "panel.csv"
    out_auto = tmp_path / "out_auto.csv"
    out_harm = tmp_path / "out_harm.csv"
    df.to_csv(in_csv, index=False)

    runner = CliRunner()
    cli = _build_cli()
    r1 = runner.invoke(
        cli,
        [
            "scm",
            "run",
            str(in_csv),
            "--treated",
            "T",
            "--cutoff",
            cutoff,
            "--backend",
            "auto",
            "--out",
            str(out_auto),
        ],
    )
    assert r1.exit_code == 0, r1.output
    res_auto = pd.read_csv(out_auto)
    assert {"observed", "synthetic", "effect"} <= set(res_auto.columns)

    r2 = runner.invoke(
        cli,
        [
            "scm",
            "run",
            str(in_csv),
            "--treated",
            "T",
            "--cutoff",
            cutoff,
            "--backend",
            "harmonic",
            "--out",
            str(out_harm),
        ],
    )
    assert r2.exit_code == 0, r2.output
    res_harm = pd.read_csv(out_harm)
    assert {"observed", "synthetic", "effect", "lower", "upper"} <= set(res_harm.columns)
