import normet as nm


def test_top_level_symbols_present():
    must_have = {
        "do_all",
        "do_all_unc",
        "run_workflow",
        "normalise",
        "rolling",
        "pdp",
        "plot_attention_attribution",
        "plot_imputation",
        "decompose",
        "scm",
        "mlscm",
        "run_scm",
        "placebo_in_space",
        "placebo_in_time",
        "uncertainty_bands",
        "effect_bands_space",
        "effect_bands_time",
        "build_model",
        "train_model",
        "ml_predict",
        "load_model",
        "save_model",
        "modStats",
        "prepare_data",
        "process_date",
        "add_lag_features",
        "add_rolling_features",
        "cyclical_encode",
        "wind_to_uv",
        "time_series_cv",
        "cv_score",
        "trend",
        "mann_kendall",
        "theil_sen",
        "detect_trend_breaks",
        "TrendBreaks",
        "normalise_in_context",
        "normalise_in_context_multivariate",
        "normalise_in_context_multisite",
        "ICNDrawBank",
        "build_icn_draw_bank",
        "debias_icn_residuals",
        "AdaptiveConformalCalibrator",
        "select_donors_by_embedding",
        "chronos_scm",
        "chronos_anomaly_scores",
        "chronos_attention_attribution",
        "chronos_backtest",
        "chronos_pdp",
        "chronos_impute",
        "CovariateSensitivityCallback",
        "decompose_icn_uncertainty",
        "detect_chronos_events",
        "read_trajectory_endpoints",
        "trajectory_endpoint_weights",
        "is_trajectory_qc_column",
        "TRAJ_QC_SUFFIXES",
        "ReceptorGridResult",
        "FootprintInversionResult",
        "TrajectoryClusterResult",
        "gridded_receptor_model",
        "wpscf",
        "wcwt",
        "build_footprint_matrix",
        "invert_source_footprints",
        "cluster_trajectories",
        "screen_donor_transport",
        "plot_receptor_grid",
        "plot_trajectory_clusters",
        "plot_footprint_inversion",
        "MET_PHYSICAL_GROUPS",
        "ShapleyInteractionResult",
        "suggest_met_groups",
        "shapley_interactions",
        "decom_emi_shapley",
        "decom_met_treeshap",
        "cross_fit_decompose",
        "compare_attributions",
        "plot_shapley_interactions",
        "scm_ascm",
        "sdid",
        "conformal_inference",
        "HonestDiDResult",
        "honest_did_bounds",
        "screen_donors",
        "donut_hole_sensitivity",
        "plot_honest_did",
        "plot_policy_placebo_audit",
        "blocked_time_cv",
        "compute_duan_smearing",
        "CrossFitNormaliseResult",
        "crossfit_normalise",
        "NormalisationDiagnostics",
        "counterfactual_separability_audit",
        "diagnose_normalisation",
        "support_audit",
        "ale",
        "screen_aq_data",
        "add_met_physics_features",
        "model_feature_names",
        "permutation_importance",
        "exceedance_stats",
        "compare_models",
        "load_model_metadata",
        "fair_crps_from_samples",
        "crps_skill_score",
        "interval_score",
        "interval_coverage",
        "pit_diagnostics",
        "calibration_curve",
        "DMLNormaliseResult",
        "dml_normalise",
        "ConservedOxResult",
        "RegimeConditionedResult",
        "normalise_ox_invariant",
        "normalise_regime_conditioned",
        "icn_decompose",
        "DeweatheredSCMResult",
        "TransportSCMResult",
        "deweathered_scm",
        "transport_adjusted_scm",
        "MultisiteInversionResult",
        "invert_multisite_footprints",
        "SyntheticBenchmark",
        "make_synthetic_benchmark",
        "benchmark_interaction_diagnostics",
        "evaluate_benchmark",
        "HindsightEpisodeResult",
        "hindsight_episode_counterfactual",
        "JEPAResult",
        "JEPASCMResult",
        "LatentJEPA",
        "fit_latent_jepa",
        "jepa_anomaly_scores",
        "detect_jepa_events",
        "jepa_select_donors",
        "jepa_scm",
        "WorldModelConfig",
        "WorldModelNormaliseResult",
        "TrajectoryRolloutResult",
        "SeparableWorldModel",
        "fit_world_model",
        "MultisiteDecompositionResult",
        "MultisiteWorldModel",
        "fit_multisite_world_model",
        "plot_separability_landscape",
        "plot_rollout",
        "plot_jepa_anomalies",
        "benchmark_world_models",
        "benchmark_interaction_sweep",
    }
    # Historical and subpackage symbols remain 100% accessible via lazy top-level
    # attribute lookup, while ``__all__`` stays curated to first-class workflows.
    missing_lazy = [sym for sym in must_have if not hasattr(nm, sym)]
    assert not missing_lazy, f"Missing lazy top-level exports: {sorted(missing_lazy)}"

    primary = set(nm.__all__)
    assert 50 <= len(primary) <= 95, f"Expected curated __all__ (50..95), got {len(primary)}"
    demoted_or_deprecated = {
        "mlscm",
        "ml_predict_dask",
        "normalise_auto",
        "Chronos2Estimator",
        "ARL_GDAS1_BASE_URL",
        "TRAJ_QC_SUFFIXES",
        "is_trajectory_qc_column",
        "window_columns",
        "jepa_scm",
        "LatentJEPA",
        "HarmonicCounterfactual",
        "simex_deweather",
        "fuse_latent_blh",
    }
    assert not (primary & demoted_or_deprecated), (
        f"Deprecated or second-tier symbols leaked into primary __all__: {primary & demoted_or_deprecated}"
    )


def test_all_is_actually_importable():
    """Every name in ``__all__`` must resolve; a typo there is a broken star-import."""
    unresolved = [name for name in nm.__all__ if not hasattr(nm, name)]
    assert not unresolved, f"Names in __all__ with no attribute: {unresolved}"


def test_imports_without_the_heavy_optional_extras():
    """``import normet`` must survive with torch, chronos and PySide6 absent.

    ``normet.foundation`` is re-exported at the top level, so a module-level
    import of any of the three in it would make the whole library unimportable
    for anyone who skipped the extra.
    Run in a subprocess with those names blocked, because the rest of the suite
    has already imported them into this one.
    """
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent("""
        import sys

        BLOCKED = ("torch", "chronos", "transformers", "PySide6")

        class Blocker:
            def find_module(self, name, path=None):
                if name.split(".")[0] in BLOCKED:
                    raise ImportError(f"{name} blocked for this test")

        sys.meta_path.insert(0, Blocker())

        import normet
        import normet.foundation
        import normet.causal.harmonic

        leaked = [n for n in BLOCKED if n in sys.modules]
        assert not leaked, f"imported despite being optional: {leaked}"
    """)

    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_first_tier_api_groups_live_in_curated_all() -> None:
    from normet.core.stability import API_GROUPS

    primary = set(nm.__all__)
    for group in (
        "core_normalisation",
        "eiv_and_mediation",
        "trend_and_transport",
        "causal_inference",
    ):
        missing = set(API_GROUPS[group]) - primary
        assert not missing, f"First-tier API group {group!r} missing from normet.__all__: {missing}"


def test_legacy_flat_shims_warn_and_alias_canonical_modules() -> None:
    import importlib
    import sys
    import warnings

    import pytest

    # Attribute access ``nm.datasets`` resolves directly without triggering shim deprecation.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        ds = nm.datasets
        assert hasattr(ds, "load_my1_pm25")
    assert not [w for w in caught if "normet.datasets" in str(w.message)]

    pairs = (
        ("normet.exceptions", "normet.core.exceptions"),
        ("normet.benchmarks", "normet.eval.benchmarks"),
        ("normet.i18n", "normet.core.i18n"),
        ("normet.report", "normet.reporting.report"),
        ("normet.style", "normet.viz.style"),
        ("normet.figstyle", "normet.viz.figstyle"),
        ("normet.plotting", "normet.viz.plotting"),
    )
    for shim_name, canonical_name in pairs:
        sys.modules.pop(shim_name, None)
        with pytest.warns(DeprecationWarning, match=shim_name):
            mod = importlib.import_module(shim_name)
        assert mod is importlib.import_module(canonical_name)

    # Deprecated normet.counterfactual subpackage shim warns and aliases normet.causal.harmonic.
    assert "counterfactual" not in nm._SUBPACKAGES
    assert "counterfactual" not in dir(nm)
    for mod_name in ("normet.counterfactual", "normet.counterfactual.harmonic"):
        sys.modules.pop(mod_name, None)
    with pytest.warns(DeprecationWarning, match="normet.counterfactual"):
        cf_pkg = importlib.import_module("normet.counterfactual")
    assert cf_pkg.HarmonicCounterfactual is nm.causal.HarmonicCounterfactual
    with pytest.warns(DeprecationWarning, match="normet.counterfactual.harmonic"):
        cf_mod = importlib.import_module("normet.counterfactual.harmonic")
    assert cf_mod is importlib.import_module("normet.causal.harmonic")
    assert "counterfactual" not in dir(nm)
