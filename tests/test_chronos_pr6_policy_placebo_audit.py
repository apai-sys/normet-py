"""Fast weightless CI contract tests for Chronos PR 6 (pre-intervention placebo & policy intervals)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.eval.benchmarks import make_synthetic_benchmark
from normet.foundation import (
    ChronosEstimator,
    ICNDesign,
    PlaceboAuditResult,
    PolicyEffectSummary,
    add_calendar_covariates,
    frozen_policy_effect_interval,
    normalise_in_context,
    run_pre_intervention_placebo_audit,
)

LEVELS = np.asarray([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95], dtype=float)


class _PolicyStubPipe:
    """Fast deterministic Chronos stub responding to recent pre-cutoff level and meteorology."""

    quantiles = list(LEVELS)

    def predict(
        self,
        inputs: list[dict[str, Any]],
        prediction_length: int = 24,
        *,
        cross_learning: bool = False,
        **kwargs: Any,
    ) -> list[np.ndarray]:
        assert cross_learning is False, "PR 6 invariant: cross_learning must stay False"
        out: list[np.ndarray] = []
        for item in inputs:
            hist = np.asarray(item["target"], dtype=float)
            fin = hist[np.isfinite(hist)]
            base = float(np.mean(fin[-48:])) if fin.size > 0 else 40.0
            pc = item.get("past_covariates") or {}
            fc = item["future_covariates"]

            def _w_eff(covs: dict[str, Any], length: int) -> np.ndarray:
                ws = np.asarray(covs["ws"], dtype=float) if "ws" in covs else np.full(length, 4.0)
                blh = (
                    np.asarray(covs["blh"], dtype=float)
                    if "blh" in covs
                    else np.full(length, 600.0)
                )
                t2m = (
                    np.asarray(covs["t2m"], dtype=float) if "t2m" in covs else np.full(length, 12.0)
                )
                return (
                    18.0 * np.exp(-np.maximum(ws, 0.3) / 3.2)
                    + 12.0 * (350.0 / np.maximum(blh, 80.0))
                    + 0.35 * (t2m - 12.0)
                )

            w_fut = _w_eff(fc, prediction_length)
            if pc:
                w_past_all = _w_eff(pc, len(hist))
                w_past_m = float(np.nanmean(w_past_all[-48:])) if len(w_past_all) > 0 else 12.0
            else:
                w_past_m = 12.0
            med = np.maximum(0.5, base + (w_fut - w_past_m))
            block = np.vstack([med + 3.0 * (q - 0.5) for q in LEVELS])
            out.append(block[None, ...])
        return out


def _stub_est(*, context_length: int = 96) -> ChronosEstimator:
    est = ChronosEstimator(
        model_name="amazon/chronos-3-small",
        context_length=context_length,
        prediction_length=24,
        device="cpu",
    )
    est._pipeline = _PolicyStubPipe()
    est._quantiles = np.asarray(LEVELS, dtype=float)
    return est


def test_pr6_placebo_freeze_invariance_and_conformal_sample_size_guard(tmp_path: Path) -> None:
    """P2: Mutating post-freeze data gives 0.0 diff; conformal_valid=False at n=4 and True at n>=10."""
    bm = make_synthetic_benchmark(
        "F1_additive",
        n_days=45,
        event_start_day=37,
        event_duration_hours=72,
        event_reduction_pct=-35.0,
        seed=401,
    )
    met = ["ws", "blh", "t2m"]
    df = add_calendar_covariates(bm.df.set_index("date")[["value", *met]])
    freeze_ts = bm.event_start
    est = _stub_est(context_length=96)

    # 1. Exact post-freeze mutation invariance (0.0 diff across all placebo outputs)
    df_mut = df.copy()
    df_mut.loc[df_mut.index >= freeze_ts, "value"] = (
        df_mut.loc[df_mut.index >= freeze_ts, "value"].to_numpy(dtype=float) + 999.0
    )
    pa_orig = run_pre_intervention_placebo_audit(
        est,
        df,
        "value",
        freeze_at=freeze_ts,
        n_placebos=10,
        horizon_hours=72,
        mode="factual",
        met_features=met,
        alpha=0.10,
        seed=401,
    )
    pa_mut = run_pre_intervention_placebo_audit(
        est,
        df_mut,
        "value",
        freeze_at=freeze_ts,
        n_placebos=10,
        horizon_hours=72,
        mode="factual",
        met_features=met,
        alpha=0.10,
        seed=401,
    )
    assert isinstance(pa_orig, PlaceboAuditResult)
    pd.testing.assert_frame_equal(pa_orig.windows, pa_mut.windows)
    pd.testing.assert_frame_equal(pa_orig.horizon_residuals, pa_mut.horizon_residuals)
    assert pa_orig.conformal_valid is True
    assert pa_orig.conformal_invalid_reason is None
    assert np.isfinite(pa_orig.conformal_radius)

    # 2. Explicit finite-sample conformal guard: n_placebos=4 at alpha=0.10 -> conformal_valid=False
    pa_small = run_pre_intervention_placebo_audit(
        est,
        df,
        "value",
        freeze_at=freeze_ts,
        n_placebos=4,
        horizon_hours=72,
        mode="factual",
        met_features=met,
        alpha=0.10,
        seed=401,
    )
    assert pa_small.conformal_valid is False
    assert pa_small.min_placebos_for_conformal == 9
    assert pa_small.conformal_invalid_reason is not None
    assert "insufficient_placebo_windows" in pa_small.conformal_invalid_reason
    assert np.isnan(pa_small.conformal_radius)

    # 3. Reject any explicit placebo cutoff whose window crosses freeze_at
    with pytest.raises(ValueError, match="exceeds freeze_at"):
        run_pre_intervention_placebo_audit(
            est,
            df,
            "value",
            freeze_at=freeze_ts,
            placebo_cutoffs=[freeze_ts - pd.Timedelta(hours=24)],
            horizon_hours=72,
            met_features=met,
        )

    # 4. Run frozen baseline and compute policy effect summary + save JSON & Markdown certificates
    design = ICNDesign(
        task_mode="pre_intervention_frozen",
        freeze_at=str(freeze_ts),
        direction="forward",
        block_h=72,
        stride=72,
        context_length=96,
        n_resamples=4,
        pool="record_pointwise",
        aggregate="mean",
        point_estimate="quantile_mean",
        seed=401,
    )
    res_ev = normalise_in_context(est, df, "value", design=design, met_features=met)
    eff_ev = frozen_policy_effect_interval(res_ev, pa_orig, mode="factual", seed=401)
    assert isinstance(eff_ev, PolicyEffectSummary)
    assert eff_ev.mean_effect < -8.0
    assert eff_ev.effect_exceeds_hac is True
    assert eff_ev.effect_exceeds_bootstrap is True
    assert eff_ev.effect_exceeds_placebo is True
    assert eff_ev.conformal_valid is True
    assert eff_ev.conformal_ci_high < 0.0
    assert eff_ev.placebo_p_value <= 0.10
    assert len(eff_ev.horizon_bands) == 72

    # Matched zero-intervention null control must NOT falsely reject
    bm_null = make_synthetic_benchmark(
        "F1_additive",
        n_days=45,
        event_start_day=37,
        event_duration_hours=72,
        null_control=True,
        seed=401,
    )
    df_null = add_calendar_covariates(bm_null.df.set_index("date")[["value", *met]])
    res_null = normalise_in_context(est, df_null, "value", design=design, met_features=met)
    eff_null = frozen_policy_effect_interval(res_null, pa_orig, mode="factual", seed=401)
    assert eff_null.effect_exceeds_placebo is False
    assert eff_null.conformal_ci_low <= 0.0 <= eff_null.conformal_ci_high
    assert eff_null.placebo_p_value > 0.10

    # Save & verify checksummed certificate + markdown output
    cert_json = eff_ev.save(tmp_path / "cert.json")
    assert cert_json.is_file()
    assert Path(str(cert_json) + ".provenance.json").is_file()
    loaded = json.loads(cert_json.read_text(encoding="utf-8"))
    assert loaded["kind"] == "chronos_policy_placebo_certificate"
    assert len(loaded["certificate_hash"]) == 12
    assert loaded["placebo"]["horizon_matched"] is True
    assert loaded["placebo"]["windows_non_overlapping"] is True
    cert_md = eff_ev.save(tmp_path / "cert.md")
    assert "Policy Falsification Certificate" in cert_md.read_text(encoding="utf-8")
    assert nm.run_pre_intervention_placebo_audit is run_pre_intervention_placebo_audit
    assert nm.frozen_policy_effect_interval is frozen_policy_effect_interval


def test_pr6_audit_regressions_alignment_causality_and_guards() -> None:
    """Lock PR 6 line-by-line audit fixes: level anchor alignment, pool isolation, log/gap parity, guards."""
    from normet.foundation.policy_audit import _split_conformal_rank

    # 1. Exact finite-sample split-conformal boundary + float precision hygiene
    assert _split_conformal_rank(8, 0.10) == (9, 9, False)
    assert _split_conformal_rank(9, 0.10) == (9, 9, True)
    # (1 - 0.14) * 50 = 43.00000000000001 in IEEE 754 float64; must yield rank 43, not 44
    assert _split_conformal_rank(49, 0.14) == (7, 43, True)

    bm = make_synthetic_benchmark(
        "F1_additive", n_days=24, event_start_day=18, event_duration_hours=72, seed=403
    )
    met = ["ws", "blh", "t2m"]
    df = add_calendar_covariates(bm.df.set_index("date")[["value", *met]])
    freeze_ts = bm.event_start
    est = _stub_est(context_length=96)

    # 2. mode="level": non-multiple cutoff pos must produce FULL h_steps coverage (zero NaN tail)
    #    AND external pool containing post-freeze mutations must yield 0.0 difference
    df_mut = df.copy()
    df_mut.loc[df_mut.index >= freeze_ts, ["value", *met]] = 999.0
    non_multiple_cutoff = df.index[131]  # 131 - 96 = 35, not a multiple of 48
    lvl_design = ICNDesign(
        block_h=48,
        stride=48,
        context_length=96,
        n_resamples=3,
        pool="record_trajectory",
        point_estimate="quantile_mean",
        seed=403,
    )
    pa_lvl_a = run_pre_intervention_placebo_audit(
        est,
        df,
        "value",
        freeze_at=freeze_ts,
        placebo_cutoffs=[non_multiple_cutoff],
        horizon_hours=48,
        mode="level",
        met_features=met,
        design=lvl_design,
        pool=df,
        seed=403,
    )
    pa_lvl_b = run_pre_intervention_placebo_audit(
        est,
        df_mut,
        "value",
        freeze_at=freeze_ts,
        placebo_cutoffs=[non_multiple_cutoff],
        horizon_hours=48,
        mode="level",
        met_features=met,
        design=lvl_design,
        pool=df_mut,
        seed=403,
    )
    assert int(pa_lvl_a.windows["n_hours"].iloc[0]) == 48
    pd.testing.assert_frame_equal(pa_lvl_a.windows, pa_lvl_b.windows)

    # 3. mode="factual": log_transform=True + gap_h=12 parity with normalise_in_context
    cut_ts = df.index[160]
    d_lg = ICNDesign(
        task_mode="pre_intervention_frozen",
        freeze_at=str(cut_ts),
        direction="forward",
        block_h=48,
        stride=48,
        context_length=96,
        min_context=160,
        gap_h=12,
        n_resamples=2,
        log_transform=True,
        point_estimate="quantile_mean",
        seed=403,
    )
    res_lg = normalise_in_context(est, df.iloc[: 160 + 48], "value", design=d_lg, met_features=met)
    d_lg_pa = ICNDesign(
        task_mode="pre_intervention_frozen",
        freeze_at=str(freeze_ts),
        direction="forward",
        block_h=48,
        stride=48,
        context_length=96,
        gap_h=12,
        n_resamples=2,
        log_transform=True,
        point_estimate="quantile_mean",
        seed=403,
    )
    pa_lg = run_pre_intervention_placebo_audit(
        est,
        df,
        "value",
        freeze_at=freeze_ts,
        placebo_cutoffs=[cut_ts],
        horizon_hours=48,
        mode="factual",
        met_features=met,
        design=d_lg_pa,
        seed=403,
    )
    assert res_lg.factual is not None
    expected_fact = res_lg.factual.iloc[160 : 160 + 48].to_numpy(dtype=float)
    got_fact = pa_lg.residuals_by_hour["baseline"].to_numpy(dtype=float)
    assert np.allclose(got_fact, expected_fact, atol=1e-6, rtol=1e-6)

    # 4. frozen_policy_effect_interval guards: non-frozen ICNResult, freeze_at mismatch,
    #    post_start < freeze_at, and no silent extrapolation beyond placebo_audit.horizon_hours
    d_nonfrozen = ICNDesign(
        task_mode="historical_deweather",
        direction="forward",
        block_h=48,
        stride=48,
        context_length=96,
        n_resamples=2,
        seed=403,
    )
    res_nonfrozen = normalise_in_context(est, df, "value", design=d_nonfrozen, met_features=met)
    pa_base = run_pre_intervention_placebo_audit(
        est, df, "value", freeze_at=freeze_ts, n_placebos=4, horizon_hours=48, met_features=met
    )
    with pytest.raises(ValueError, match="pre_intervention_frozen"):
        frozen_policy_effect_interval(res_nonfrozen, pa_base)

    d_wrong_freeze = ICNDesign(
        task_mode="pre_intervention_frozen",
        freeze_at=str(freeze_ts - pd.Timedelta(hours=24)),
        direction="forward",
        block_h=48,
        stride=48,
        context_length=96,
        n_resamples=2,
        seed=403,
    )
    res_wrong = normalise_in_context(est, df, "value", design=d_wrong_freeze, met_features=met)
    with pytest.raises(ValueError, match="does not match"):
        frozen_policy_effect_interval(res_wrong, pa_base)

    d_ok = ICNDesign(
        task_mode="pre_intervention_frozen",
        freeze_at=str(freeze_ts),
        direction="forward",
        block_h=72,
        stride=72,
        context_length=96,
        n_resamples=2,
        seed=403,
    )
    res_ok = normalise_in_context(est, df, "value", design=d_ok, met_features=met)
    with pytest.raises(ValueError, match="cannot precede freeze_at"):
        frozen_policy_effect_interval(
            res_ok, pa_base, post_start=freeze_ts - pd.Timedelta(hours=12)
        )

    eff_long = frozen_policy_effect_interval(
        res_ok,
        pa_base,
        post_start=freeze_ts,
        post_end=freeze_ts + pd.Timedelta(hours=72),
    )
    assert eff_long.to_dict()["placebo"]["horizon_matched"] is False
    # First 48h covered by placebo horizon bands; remaining 24h must remain NaN (no extrapolation)
    assert np.isfinite(eff_long.horizon_bands["pointwise_low"].iloc[:48]).all()
    assert eff_long.horizon_bands["pointwise_low"].iloc[48:].isna().all()
    assert eff_long.horizon_bands["pointwise_high"].iloc[48:].isna().all()


def test_pr6_level_mode_and_cli_agent_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify mode='level' placebo path + CLI/Agent --placebo-audit validation, guards & execution."""
    from click.testing import CliRunner

    from normet.agent.jobs import JobStore
    from normet.agent.tools import Tools
    from normet.app.cli import _build_cli

    bm = make_synthetic_benchmark(
        "F1_additive", n_days=22, event_start_day=16, event_duration_hours=48, seed=402
    )
    met = ["ws", "blh", "t2m"]
    df = add_calendar_covariates(bm.df.set_index("date")[["value", *met]])
    est = _stub_est(context_length=96)

    pa_lvl = run_pre_intervention_placebo_audit(
        est,
        df,
        "value",
        freeze_at=bm.event_start,
        n_placebos=3,
        horizon_hours=48,
        mode="level",
        met_features=met,
        design=ICNDesign(
            block_h=48,
            stride=48,
            context_length=96,
            n_resamples=3,
            pool="record_pointwise",
            point_estimate="quantile_mean",
            seed=402,
        ),
        seed=402,
    )
    assert pa_lvl.mode == "level"
    assert len(pa_lvl.windows) == 3
    assert (pa_lvl.windows["n_hours"] == 48).all()
    assert pa_lvl.conformal_valid is False

    # CLI validation: --placebo-audit / --placebo-mode without pre_intervention_frozen must fail
    data_csv = tmp_path / "site.csv"
    bm.df[["date", "value", *met]].to_csv(data_csv, index=False)
    runner = CliRunner()
    for extra in (
        ["--placebo-audit"],
        ["--placebo-mode", "level"],
        ["--placebo-plot", str(tmp_path / "bad.png")],
    ):
        bad_res = runner.invoke(
            _build_cli(),
            [
                "deweather",
                str(data_csv),
                "--target",
                "value",
                "--met-vars",
                "ws,blh,t2m",
                "--method",
                "icn",
                *extra,
                "--out",
                str(tmp_path / "out.csv"),
            ],
        )
        assert bad_res.exit_code != 0
        assert "pre_intervention_frozen" in bad_res.output

    # CLI validation: --placebo-audit combined with --bank must fail cleanly
    fake_bank = tmp_path / "fake.npz"
    fake_bank.write_bytes(b"placeholder")
    bank_res = runner.invoke(
        _build_cli(),
        [
            "deweather",
            str(data_csv),
            "--target",
            "value",
            "--met-vars",
            "ws,blh,t2m",
            "--method",
            "icn",
            "--task-mode",
            "pre_intervention_frozen",
            "--freeze-at",
            str(bm.event_start),
            "--bank",
            str(fake_bank),
            "--placebo-audit",
            "--out",
            str(tmp_path / "out_bank.csv"),
        ],
    )
    assert bank_res.exit_code != 0
    assert "--bank" in bank_res.output

    # End-to-end CLI execution with mocked Chronos pipeline (exercises real CLI + ChronosEstimator path)
    def _fake_load_pipe(self: ChronosEstimator) -> _PolicyStubPipe:
        if self._pipeline is None:
            self._pipeline = _PolicyStubPipe()
            self._quantiles = np.asarray(LEVELS, dtype=float)
        return self._pipeline  # type: ignore[return-value]

    monkeypatch.setattr(ChronosEstimator, "_load_pipeline", _fake_load_pipe)
    cli_out = tmp_path / "deweather_out.csv"
    cert_out = tmp_path / "policy_cert.json"
    plot_out = tmp_path / "policy_cert.png"
    ok_res = runner.invoke(
        _build_cli(),
        [
            "deweather",
            str(data_csv),
            "--target",
            "value",
            "--met-vars",
            "ws,blh,t2m",
            "--method",
            "icn",
            "--task-mode",
            "pre_intervention_frozen",
            "--freeze-at",
            str(bm.event_start),
            "--context-length",
            "96",
            "--prediction-length",
            "48",
            "--n-samples",
            "3",
            "--placebo-audit",
            "--placebo-horizon",
            "48",
            "--placebo-out",
            str(cert_out),
            "--placebo-plot",
            str(plot_out),
            "--out",
            str(cli_out),
        ],
    )
    assert ok_res.exit_code == 0, ok_res.output
    assert cli_out.is_file()
    assert cert_out.is_file()
    assert plot_out.is_file() and plot_out.stat().st_size > 1000
    assert Path(str(cert_out) + ".provenance.json").is_file()
    cert_payload = json.loads(cert_out.read_text(encoding="utf-8"))
    assert cert_payload["kind"] == "chronos_policy_placebo_certificate"
    assert cert_payload["mode"] == "factual"
    assert len(cert_payload["certificate_hash"]) == 12

    # Agent Tools.start_deweather validates & forwards placebo flags (including non-existent output plot path)
    tools = Tools(JobStore(str(tmp_path / "jobs")), roots=[str(tmp_path)])
    with pytest.raises(ValueError, match="pre_intervention_frozen"):
        tools.start_deweather(
            target="value",
            met_vars=["ws", "blh", "t2m"],
            data=str(data_csv),
            placebo_audit=True,
        )
    with pytest.raises(ValueError, match="bank_path"):
        tools.start_deweather(
            target="value",
            met_vars=["ws", "blh", "t2m"],
            data=str(data_csv),
            task_mode="pre_intervention_frozen",
            freeze_at=str(bm.event_start),
            bank_path=str(fake_bank),
            placebo_audit=True,
        )

    captured: list[str] = []

    def _cap(self: Any, kind: str, cmd: str, **kw: Any) -> str:
        captured.append(cmd)
        captured.extend(f"{k}={v}" for k, v in sorted(kw.items()) if v is not None)
        return "job-pr6"

    tools._start_cli = _cap.__get__(tools, Tools)  # type: ignore[method-assign]
    new_plot_out = tmp_path / "future_policy_plot.png"
    assert not new_plot_out.exists()
    tools.start_deweather(
        target="value",
        met_vars=["ws", "blh", "t2m"],
        data=str(data_csv),
        task_mode="pre_intervention_frozen",
        freeze_at=str(bm.event_start),
        placebo_audit=True,
        placebo_mode="factual",
        placebo_horizon=48,
        placebo_plot=str(new_plot_out),
    )
    joined = " ".join(captured)
    assert "--placebo-audit" in joined
    assert "placebo_mode=factual" in joined
    assert "placebo_horizon=48" in joined
    assert "placebo_plot=" in joined


def test_pr6_plot_policy_placebo_audit_contracts(tmp_path: Path) -> None:
    """Verify two-panel plot_policy_placebo_audit / PolicyEffectSummary.plot() contracts."""
    import matplotlib.pyplot as plt

    bm = make_synthetic_benchmark(
        "F1_additive",
        n_days=45,
        event_start_day=37,
        event_duration_hours=72,
        event_reduction_pct=-35.0,
        seed=405,
    )
    met = ["ws", "blh", "t2m"]
    df = add_calendar_covariates(bm.df.set_index("date")[["value", *met]])
    freeze_ts = bm.event_start
    est = _stub_est(context_length=96)

    pa_valid = run_pre_intervention_placebo_audit(
        est, df, "value", freeze_at=freeze_ts, n_placebos=10, horizon_hours=72, met_features=met
    )
    pa_small = run_pre_intervention_placebo_audit(
        est, df, "value", freeze_at=freeze_ts, n_placebos=4, horizon_hours=72, met_features=met
    )
    design = ICNDesign(
        task_mode="pre_intervention_frozen",
        freeze_at=str(freeze_ts),
        direction="forward",
        block_h=72,
        stride=72,
        context_length=96,
        n_resamples=3,
        pool="record_pointwise",
        aggregate="mean",
        point_estimate="quantile_mean",
        seed=405,
    )
    res_ev = normalise_in_context(est, df, "value", design=design, met_features=met)
    eff_valid = frozen_policy_effect_interval(res_ev, pa_valid, mode="factual", seed=405)

    # 1. Valid conformal + passing full df["value"] as pre_observed must clip strictly < freeze_at
    fig1 = nm.plot_policy_placebo_audit(
        eff_valid,
        pre_observed=df["value"],
        title="Test audit",
        ylabel="NO₂",
        unit="µg/m³",
    )
    try:
        assert len(fig1.axes) == 2
        pre_lines = [ln for ln in fig1.axes[0].lines if ln.get_label() == "Pre-freeze observed"]
        assert len(pre_lines) == 1
        x_pre = pd.to_datetime(pre_lines[0].get_xdata())
        assert (x_pre < freeze_ts).all()
        png_path = tmp_path / "audit.png"
        fig1.savefig(png_path, dpi=120)
        assert png_path.is_file() and png_path.stat().st_size > 1000
    finally:
        plt.close(fig1)

    # 2. Invalid conformal (n=4 < 9) renders explicit n/a annotation + custom axes + lagged post_start
    eff_lag = frozen_policy_effect_interval(
        res_ev,
        pa_small,
        post_start=freeze_ts + pd.Timedelta(hours=24),
        post_end=freeze_ts + pd.Timedelta(hours=72),
        mode="factual",
        seed=405,
    )
    fig2, (ax1, ax2) = plt.subplots(1, 2)
    try:
        ret = eff_lag.plot(axes=(ax1, ax2))
        assert ret is fig2
        texts = [t.get_text() for t in ax2.texts]
        assert any("n/a (n=4 < 9)" in t for t in texts)
        na_text = next(t for t in ax2.texts if "n/a (n=4 < 9)" in t.get_text())
        assert np.isclose(float(na_text.get_position()[0]), eff_lag.mean_effect)
    finally:
        plt.close(fig2)

    # 3. Clean validation on bad summary or bad axes tuple
    with pytest.raises(TypeError, match="PolicyEffectSummary"):
        nm.plot_policy_placebo_audit(object())
    fig3, ax_single = plt.subplots()
    try:
        with pytest.raises(ValueError, match="2-tuple"):
            eff_valid.plot(axes=(ax_single,))  # type: ignore[arg-type]
    finally:
        plt.close(fig3)


def _null_record(n_days: int = 90) -> tuple[pd.DataFrame, list[str], pd.Timestamp]:
    bm = make_synthetic_benchmark(
        "F1_additive",
        n_days=n_days,
        event_start_day=n_days - 8,
        event_duration_hours=72,
        null_control=True,
        seed=17,
    )
    met = ["ws", "blh", "t2m"]
    return add_calendar_covariates(bm.df.set_index("date")[["value", *met]]), met, bm.event_start


def test_default_placebo_count_reaches_conformal_validity_at_five_percent() -> None:
    """alpha=0.05 needs 19 windows: a fixed cap of 12 could never give an interval."""
    df, met, freeze = _null_record()
    est = _stub_est(context_length=96)
    kw = dict(freeze_at=freeze, horizon_hours=72, met_features=met)
    at_05 = run_pre_intervention_placebo_audit(est, df, "value", alpha=0.05, **kw)
    assert len(at_05.windows) == 19 and at_05.conformal_valid
    assert len(run_pre_intervention_placebo_audit(est, df, "value", alpha=0.10, **kw).windows) == 12


def test_conformal_interval_needs_disjoint_windows_over_the_same_leads(tmp_path: Path) -> None:
    df, met, freeze = _null_record()
    est = _stub_est(context_length=96)
    kw = dict(freeze_at=freeze, horizon_hours=72, met_features=met)

    overlapping = run_pre_intervention_placebo_audit(est, df, "value", n_placebos=40, **kw)
    assert overlapping.metadata["windows_non_overlapping"] is False
    assert overlapping.conformal_valid is False and np.isnan(overlapping.conformal_radius)
    assert "overlapping" in overlapping.conformal_invalid_reason

    disjoint = run_pre_intervention_placebo_audit(est, df, "value", **kw)
    design = ICNDesign(
        task_mode="pre_intervention_frozen",
        freeze_at=str(freeze),
        direction="forward",
        block_h=24,
        stride=24,
        context_length=96,
        n_resamples=2,
        seed=3,
    )
    res = normalise_in_context(est, df, "value", design=design, met_features=met)

    matched = frozen_policy_effect_interval(res, disjoint)
    assert matched.conformal_valid and matched.conformal_invalid_reason is None
    assert not frozen_policy_effect_interval(res, overlapping).conformal_valid

    longer = frozen_policy_effect_interval(res, disjoint, post_end=freeze + pd.Timedelta(hours=144))
    assert not longer.conformal_valid and np.isnan(longer.conformal_ci_low)
    assert "horizon_mismatch" in longer.to_markdown()

    later = frozen_policy_effect_interval(res, disjoint, post_start=freeze + pd.Timedelta(hours=24))
    assert "lead_mismatch" in later.conformal_invalid_reason
    assert later.to_dict()["placebo"]["starts_at_freeze"] is False
    # leads run from the freeze, so the last day lies past the placebo horizon
    assert later.horizon_bands["lead_hour"].iloc[0] == 24.0
    assert np.isfinite(later.horizon_bands["pointwise_low"].iloc[:48]).all()
    assert later.horizon_bands["pointwise_low"].iloc[48:].isna().all()
    import matplotlib.pyplot as plt

    plt.close(later.plot())


def test_placebo_t_interval_covers_a_zero_effect_with_few_windows() -> None:
    """HAC sees only variation inside the window; the placebo spread also sees a shared error."""
    from normet.foundation.policy_audit import _placebo_t_halfwidth

    rng = np.random.default_rng(0)
    for n in (3, 5, 8):
        draws = rng.normal(0.0, 2.0, (4000, n + 1))
        missed = [abs(d[-1]) > _placebo_t_halfwidth(d[:-1], 0.10) for d in draws]
        assert 0.05 < np.mean(missed) < 0.115
    assert np.isnan(_placebo_t_halfwidth(np.array([1.0, -1.0]), 0.10))


def test_placebo_flag_is_the_rank_test_of_comparable_windows() -> None:
    df, met, freeze = _null_record()
    est = _stub_est()
    design = ICNDesign(
        block_h=72,
        stride=72,
        context_length=96,
        n_resamples=2,
        direction="forward",
        task_mode="pre_intervention_frozen",
        freeze_at=str(freeze),
    )
    res = normalise_in_context(est, df, "value", design=design, met_features=met)

    def audit_with(n: int):
        return run_pre_intervention_placebo_audit(
            est, df, "value", freeze_at=freeze, n_placebos=n, horizon_hours=72, met_features=met
        )

    full = audit_with(12)
    ranked = np.sort(np.abs(full.windows["mean_effect"].to_numpy()))
    base = frozen_policy_effect_interval(res, full)
    assert base.conformal_valid
    # ceil(0.9 * 13) = 12: the largest of twelve, not the interpolated 90% quantile
    assert base.placebo_band_halfwidth == pytest.approx(ranked[-1])
    assert base.placebo_band_halfwidth > np.quantile(ranked, 0.9)

    # Shift the observations so that the effect falls on either side of the critical value
    for target, expected in ((0.5 * (ranked[-2] + ranked[-1]), False), (1.01 * ranked[-1], True)):
        shifted = replace(res, observed=res.observed + (target - base.mean_effect))
        out = frozen_policy_effect_interval(shifted, full)
        assert out.effect_exceeds_placebo is expected
        assert (out.placebo_p_value <= out.alpha) is expected
        assert (out.conformal_ci_low > 0.0 or out.conformal_ci_high < 0.0) is expected

    # Too few windows, or a window of another length: no test, however large the effect
    huge = replace(res, observed=res.observed + 1000.0)
    for out in (
        frozen_policy_effect_interval(huge, audit_with(4)),
        frozen_policy_effect_interval(huge, full, post_end=freeze + pd.Timedelta(hours=48)),
    ):
        assert out.effect_exceeds_placebo is False and np.isnan(out.placebo_band_halfwidth)
        assert "not testable" in out.to_markdown()
        assert out.to_dict()["placebo"]["band_halfwidth"] is None


def test_placebo_t_interval_is_reported_when_conformal_is_not(tmp_path: Path) -> None:
    df, met, freeze = _null_record()
    est = _stub_est()
    design = ICNDesign(
        block_h=72,
        stride=72,
        context_length=96,
        n_resamples=2,
        direction="forward",
        task_mode="pre_intervention_frozen",
        freeze_at=str(freeze),
    )
    res = normalise_in_context(est, df, "value", design=design, met_features=met)
    audit = run_pre_intervention_placebo_audit(
        est, df, "value", freeze_at=freeze, n_placebos=4, horizon_hours=72, met_features=met
    )
    out = frozen_policy_effect_interval(res, audit)
    assert not out.conformal_valid
    assert out.placebo_t_ci_low < out.mean_effect < out.placebo_t_ci_high
    assert out.to_dict()["placebo"]["t_ci_low"] == pytest.approx(out.placebo_t_ci_low)
    assert "variation within the window only" in out.to_markdown()
    assert "includes the weather of this window" not in out.to_markdown()
    assert "includes the weather of this window" in replace(out, mode="level").to_markdown()

    # Another length or start is not what the placebo windows measured
    for kw in (
        {"post_end": freeze + pd.Timedelta(hours=48)},
        {"post_start": freeze + pd.Timedelta(hours=24)},
    ):
        other = frozen_policy_effect_interval(res, audit, **kw)
        assert np.isnan(other.placebo_t_ci_low) and not other.effect_exceeds_placebo_t
        assert other.to_dict()["placebo"]["t_ci_high"] is None
