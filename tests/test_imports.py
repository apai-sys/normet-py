import normet as nm


def test_top_level_symbols_present():
    must_have = {
        "do_all",
        "do_all_unc",
        "normalise",
        "rolling",
        "pdp",
        "plot_attention_attribution",
        "plot_imputation",
        "decompose",
        "scm_ascm",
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
        "suggest_met_groups",
        "shapley_interactions",
        "decom_emi_shapley",
        "decom_met_treeshap",
        "cross_fit_decompose",
        "compare_attributions",
        "plot_shapley_interactions",
        "sdid",
        "conformal_inference",
        "honest_did_bounds",
        "screen_donors",
        "donut_hole_sensitivity",
        "plot_honest_did",
        "plot_policy_placebo_audit",
        "blocked_time_cv",
        "compute_duan_smearing",
        "CrossFitNormaliseResult",
        "crossfit_normalise",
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
        "WorldModelConfig",
        "SeparableWorldModel",
        "fit_world_model",
        "MultisiteWorldModel",
        "fit_multisite_world_model",
        "plot_separability_landscape",
        "plot_rollout",
        "benchmark_world_models",
        "benchmark_interaction_sweep",
    }
    # Curated primary workflows live in ``__all__``; secondary workflows stay lazily
    # accessible on ``normet``, while internal constants and subpackage-only types
    # live exclusively on their canonical subpackages.
    missing_lazy = [sym for sym in must_have if not hasattr(nm, sym)]
    assert not missing_lazy, f"Missing lazy top-level exports: {sorted(missing_lazy)}"

    primary = set(nm.__all__)
    assert 55 <= len(primary) <= 75, f"Expected curated __all__ (55..75), got {len(primary)}"
    assert {"audit_aerosol_feedback", "normalise_exogenous_iv"} <= primary
    second_tier = {
        "normalise_auto",
        "window_columns",
        "simex_deweather",
        "fuse_latent_blh",
    }
    assert not (primary & second_tier), f"Second-tier symbols in __all__: {primary & second_tier}"
    # Internal constants, low-level helpers, and subpackage-only types are pruned
    # from the root namespace while remaining importable from their canonical subpackage.
    pruned_root = {
        "ARL_GDAS1_BASE_URL": nm.io,
        "ERA5_SYNOPTIC_LEVELS_DEFAULT": nm.io,
        "parse_era5_synoptic_dataset": nm.io,
        "read_blh_profiler": nm.io,
        "TRAJ_QC_SUFFIXES": nm.io,
        "is_trajectory_qc_column": nm.io,
        "OSSEBundle": nm.eval,
        "OSSEMetrics": nm.eval,
        "benchmark_engines_matrix": nm.eval,
        "bearing": nm.causal,
        "haversine": nm.causal,
        "HonestDiDResult": nm.causal,
        "HarmonicCounterfactual": nm.causal,
        "ReceptorGridResult": nm.analysis,
        "ShapleyInteractionResult": nm.analysis,
        "NormalisationDiagnostics": nm.analysis,
        "WorldModelNormaliseResult": nm.world_model,
        "TrajectoryRolloutResult": nm.world_model,
        "MultisiteDecompositionResult": nm.world_model,
        "TreeEngineSpec": nm.core.specs,
    }
    for sym, subpkg in pruned_root.items():
        assert not hasattr(nm, sym), f"Expected {sym} to be pruned from root normet"
        assert hasattr(subpkg, sym), f"Expected {sym} on canonical subpackage {subpkg.__name__}"
    assert not hasattr(nm, "Chronos2Estimator")
    assert not hasattr(nm.foundation, "Chronos2Estimator")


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
