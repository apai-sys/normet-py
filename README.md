# normet

**Meteorological Normalisation, Decomposition, and Counterfactual Modelling for Air Quality Time Series**

[![PyPI version](https://badge.fury.io/py/normet.svg)](https://pypi.org/project/normet/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/apai-sys/normet-py/actions/workflows/ci.yml/badge.svg)](https://github.com/apai-sys/normet-py/actions)
[![Build GUI](https://github.com/apai-sys/normet-py/actions/workflows/build-gui.yml/badge.svg)](https://github.com/apai-sys/normet-py/actions/workflows/build-gui.yml)
[![Docs](https://img.shields.io/badge/docs-docs%2F-blue)](https://github.com/apai-sys/normet-py/tree/main/docs)

`normet` is a Python package for **deweathering**, **causal inference**, and **policy evaluation** on environmental time-series data. It wraps AutoML model training, exact / deterministic meteorological normalisation (with Monte Carlo fallback for stochastic options), and Synthetic Control Methods behind a clean, high-level API — so you spend time on science, not boilerplate.

`normet` brings together three ideas behind one API:

1. **AutoML model training** (FLAML or LightGBM) learns how a pollutant
   concentration depends on meteorology, time, and other predictors.
2. **Exact & deterministic meteorological normalisation ("deweathering")** integrates
   the fitted model directly over the empirical meteorological distribution (including
   stratified pools and on-manifold `conditional_k` neighbourhoods via Safe-Rust tree
   kernels, with response-guided quadrature and Monte Carlo resampling where needed)
   to cancel out day-to-day meteorological noise and reveal the emission-driven trend.
3. **Synthetic Control Methods (SCM)** answer "what would have happened
   without this policy?" by building a counterfactual from untreated donor
   units, with placebo tests and uncertainty bands.

Zero-shot de-weathering with the Chronos-3 foundation model, data adapters, a CLI, an
MCP server for AI assistants and a desktop app build on the same API.

![The normet desktop app after a normalisation run](https://raw.githubusercontent.com/apai-sys/normet-py/main/docs/manual/figures/ui_normalise.png)

---

## Core capabilities

| Module | What it does |
|---|---|
| `nm.prepare_data` | Imputation, date-feature engineering, train/test splitting — deduplication, strict covariates, split-local interpolation, UTC (default) or `local_time=` calendar features, and `freq=`-aligned lags/rollings via `nm.add_lag_features` / `nm.add_rolling_features` |
| `nm.train_model` / `nm.build_model` | AutoML via FLAML or tuned LightGBM — `nm.model_feature_names` pins the training feature order, `nm.permutation_importance` scores importance on held-out rows, LightGBM takes native categoricals, objectives/metrics, `sample_weight` and a deterministic mode, and `nm.save_model(metadata=)` / `nm.load_model_metadata` round-trip a `*.meta.json` sidecar |
| `nm.normalise` / `nm.dml_normalise` | Exact empirical & deterministic meteorological normalisation (`stratify_by`, exact `conditional_k` on-manifold integration, Monte Carlo fallback for `control_variates` / Markov-bridge `block_mode="markov"` / raw draw tables) and orthogonal Double-ML deweathering (`nm.dml_normalise`, Robinson 1988) |
| `nm.normalise_ox_invariant` / `nm.normalise_regime_conditioned` | Stoichiometrically conserved $\mathrm{O_x\text{–}NO_x}$ photochemical deweathering (LightGBM/DML engines, or Chronos-3 in-context with `method="icn"`) and precursor-regime-conditioned normalisation for secondary pollutants |
| `nm.wpscf` / `nm.wcwt` / `nm.build_footprint_matrix` / `nm.invert_source_footprints` / `nm.invert_multisite_footprints` / `nm.cluster_trajectories` / `nm.screen_donor_transport` | Physical BLH-coupled Lagrangian receptor mapping, time x region footprint matrices, single- and multi-receptor regularized source-footprint inversion, TSV trajectory clustering (angle metric accepts the optional `backend="rust"` kernel), and SCM spillover screening; with `normet_rust` built, the inversions' CV, bootstrap and rolling-window solves run as one parallel Rust batch |
| `nm.decompose` / `nm.decom_emi_shapley` / `nm.shapley_interactions` / `nm.cross_fit_decompose` / `nm.decom_met_treeshap` | Emission, meteorological, order-independent time-Shapley, 2nd-order Shapley interaction, multiplicative LMDI, temporally blocked cross-fitted, and TreeSHAP decompositions (`suggest_met_groups`, `compare_attributions`) |
| `nm.rolling` | Rolling-window normalisation for trend analysis |
| `nm.run_scm` / `nm.compare_scm_estimators` / `nm.scm_ascm` / `nm.sdid` / `nm.scm_mcnnm` / `nm.did_baseline` | Canonical panel Synthetic Control estimators (`ascm` Ben-Michael et al. 2021 de-meaned Ridge ASCM — default, includes classical simplex SCM at `ridge_lambda=np.inf, demean=False`; `sdid` Synthetic DiD; `mcnnm` block-CV matrix completion; and `did` parallel-trends baseline), multi-estimator sensitivity table `nm.compare_scm_estimators`, and staggered adoption `nm.run_scm_staggered`; accelerated in Safe Rust on Apple Accelerate / AMX when `normet_rust` is built |
| `nm.causal.HarmonicCounterfactual` / `nm.select_donors` | Econometric single-unit harmonic/calendar counterfactual (168-D day-of-week × hour, trend, Fourier harmonics, optional met covariates, blocked Ridge CV, parametric or block-bootstrap bands) and unified pre-cutoff donor screening (`method="correlation" \| "chronos"`; with `met_cols` the correlation is taken after each site's own weather response is removed) |
| `nm.placebo_in_space` / `nm.placebo_in_time` / `nm.rmspe_ratio_test` | Placebo significance tests (with pre-MSPE screening & strict pre-cutoff slicing) and Abadie's RMSPE-ratio test |
| `nm.uncertainty_bands` | Rescaled subsampling / cloned replacement / moving-block bootstrap and jackknife bands that add the treated unit's out-of-sample shock to the donor refits' spread (Cattaneo, Feng & Titiunik 2021), plus an ATT interval |
| `nm.do_all` | Unified three-axis pipeline (`engine`, `integration`, `climate`) in one call across tree, cross-fit, DML, world-model, Chronos, shock-SSM, and exogenous-IV engines; on the command line, `normet do-all` plus two-step `normet train` / `normet normalise` and 7 grouped subcommands (`analyse`, `audit`, `physics`, `scm`, `transport`, `chronos`, `lab`) |
| `nm.CausalMetSchema` / `nm.ReferenceClimateSpec` / `nm.EngineSpec` | Declare predictor roles, reference weather and engine settings for `do_all`, or convert an existing `SingleConfig` with `to_specs()` (concrete subclasses live in `normet.core.specs`) |
| `nm.AtmosphericDataset` | Multi-site atmospheric observation container (`normet.core.dataset`) with unit conversions (`ug_m3`, `ppb`, `mol_m3`), footprints, vertical profiles, and optional xarray bridge |
| `nm.decompose_climate_penalty` / `nm.normalise_distributional_tails` | Dual-baseline static vs trailing-window climate-penalty separation (`normet do-all --climate dual_penalty`) and distributional tail / WHO & NAAQS exceedance standardisation (`normet analyse tails`) |
| `nm.audit_aerosol_feedback` / `nm.normalise_exogenous_iv` | Trap 3 aerosol–BLH radiative feedback auditing (`normet audit feedback`) and exogenous-synoptic IV normalisation (`normet do-all --engine iv`) with weak-IV & partial-identification bounds |
| `nm.ShockSSMWorldModel` / `nm.ShockSSMConfig` | Sparse emission-shock state-space world model (`normet do-all --engine shock_ssm`) separating meteorology, smooth trend, and step/pulse emission shocks via banded ADMM |
| `nm.do_all_unc` | End-to-end pipeline with model-ensemble uncertainty bands |
| `nm.do_all_multisite` | Parallel per-site pipelines |
| `nm.pdp` / `nm.pdp_grid` | Partial-dependence values (`nm.pdp`, including Chronos quantile envelopes) and their plot grid (`nm.pdp_grid`) |
| `nm.plot_attention_attribution` / `nm.plot_imputation` | Two-panel Chronos-2 variable & temporal attention plots (the white-box diagnostic needs a Chronos-2 checkpoint) and gap-imputation band plots |
| `nm.modStats` | Model performance metrics (R², RMSE, MGE [mean absolute error], …) with extended skill scores and `effective_n`; `nm.exceedance_stats` summarises threshold exceedances |
| `nm.compare_models` / `nm.cv_score` / `nm.blocked_time_cv` | Model comparison with a circular moving-block bootstrap interval and a Newey–West Diebold–Mariano test for `score_b − score_a` (explicit `y_scale`), and blocked/embargoed cross-validation with out-of-fold predictions |
| `nm.screen_aq_data` / `nm.add_met_physics_features` / `nm.analyze_lag` | Per-station QA/QC (flatline, Tukey-IQR, met bounds), meteorological physics features (ventilation, BLH, dew point, ODE memory, nocturnal stability proxies `dtheta_dz`/`bulk_richardson`/`nocturnal_cooling_rate`/`diurnal_temp_range` and `hdd`/`cdd`), and prewhitened cross-correlation for choosing lags |
| `nm.trend` / `nm.detect_trend_breaks` | Trend analyses with the block-bootstrap correction for autocorrelated records, plus the segmented (piecewise) trend for records whose level or slope changes part-way through |
| `nm.mann_kendall` / `nm.theil_sen` | Classical Mann-Kendall test and Theil-Sen slope with its analytic interval — uncorrected for autocorrelation; the block-bootstrap versions are in `nm.trend`; `theil_sen(..., backend="rust")` runs the same numbers through the optional `normet_rust` extension |
| `nm.crps_from_quantiles` / `nm.crps_from_samples` / `nm.pinball_loss` / `nm.crps_observed` | Probabilistic skill scores (Gneiting & Raftery 2005): CRPS for quantile and ensemble forecasts, the pinball loss, and a point forecast's CRPS reference |
| `nm.fair_crps_from_samples` / `nm.interval_score` / `nm.interval_coverage` / `nm.pit_diagnostics` / `nm.calibration_curve` | Finite-ensemble-corrected CRPS, interval score and coverage, PIT histograms, and calibration curves for probabilistic forecasts |
| `nm.decompose_uncertainty` | Attribute a de-weathered estimate's total spread to its source — weather (met resampling) vs model form vs their interaction — via an additive per-date variance decomposition |
| `nm.detect_events` / `nm.anomaly_scores` | Event detection on normalised residuals (plus weather-conditioned `method="chronos"`) |
| `nm.normalise_plot` / `nm.decomposition_stack` / `nm.plot_shapley_interactions` / `nm.plot_honest_did` / `nm.scm_dashboard` / `nm.plot_receptor_grid` / `nm.plot_trajectory_clusters` / `nm.plot_footprint_inversion` | Plotting helpers for normalisation, diverging decomposition stacks, Shapley interactions, HonestDiD sensitivity, SCM, and back-trajectory receptor / inversion / cluster results |
| `nm.bayesian_scm` / `nm.plot_bayesian_scm` | Bayesian (PyMC) posterior SCM with optional intercept, AR(1) residuals, full posterior predictive credible bands, and ArviZ MCMC diagnostics — **optional**, needs `normet[bayes]` |
| `nm.scm_diagnostics` / `nm.pre_trend_test` / `nm.honest_did_bounds` / `nm.plot_event_study` / `nm.loo_weight_stability` / `nm.conformal_effect_interval` / `nm.conformal_inference` / `nm.deweathered_scm` / `nm.transport_adjusted_scm` | SCM fit diagnostics, HAC parallel-trends test, Rambachan–Roth HonestDiD sensitivity bounds, event-study figure, donor-weight stability, an ATT interval from the effect path (equal-weighted cosine HAC) & full refitting CWZ conformal intervals, two-stage uncertainty-propagated `deweathered_scm`, and downwind plume spillover-corrected `transport_adjusted_scm` |
| `nm.donor_spatial_summary` / `nm.spatial_summary` / `nm.screen_donors` / `nm.donut_hole_sensitivity` | Donor spatial diagnostics plus geometric donut-hole & BLH-trajectory transport spillover screening and sensitivity sweeps |
| `nm.ChronosEstimator` | Zero-shot de-weathering (future-only weather resampling that keeps the context's real meteorology, a backcast head, and the mean over the weather draws), `past_only_covariates`, quantile-unrolled or Monte-Carlo path (`rollout="paths"`) counterfactuals, LoRA/full fine-tuning (`finetune` / `finetune_multisite`) and `save` / `load` with the Chronos foundation model — `amazon/chronos-3-small` by default, `model_name=` selects another checkpoint; fine-tuning adapts `amazon/chronos-2` because Chronos-3 has no `fit`. **Optional**, needs `normet[foundation]`; fine-tuning needs `normet[finetune]` |
| `nm.normalise_in_context` / `nm.normalise_in_context_multivariate` / `nm.normalise_in_context_multisite` / `nm.icn_decompose` | In-Context Normalisation (ICN): batched future-only intervention (D1) over internal or external meteorology pools (`ICNDesign.v1()`, `surprise_tau`, `ICNDrawBank` `.save()`/`.load()`, zero-inference `nm.decompose_icn_uncertainty`, log-space additive pairing, `paired_quantiles`, factual baseline `ICNResult.factual`, `paired_mode` including rank transport, `point_estimate="quantile_mean"`, `past_only_covariates`), batched group Shapley `nm.icn_decompose`, joint multi-pollutant ICN, and cross-learning network ICN — **optional**, needs `normet[foundation]` |
| `nm.counterfactual_separability_audit` / `nm.debias_icn_residuals` | Factual-only audit of whether a normalisation can reuse its residual structure (Eq. 66 RC-score, interaction lower bound, floor saturation, recommended coordinate; also run inside `nm.diagnose_normalisation`) and out-of-fold residual debiasing of ICN outputs from the ICN result plus the meteorological frame, so an action-contrast bias is removed without refitting the foundation model |
| `nm.normalise_path_conditional` / `nm.audit_thermal_mediation` / `nm.normalise_tracer_ratio` | First-principles remedies for bidirectional temperature over-adjustment (`T -> E -> Y`): on-manifold conditional dispersion resampling `P(M_disp \| M_dual)` reporting Estimand A vs. B divergence, RKD/HDD/RDD screen for a heating-type temperature kink (unit-free log scale, HAC SEs, nonlinear dilution controls; a kink is also compatible with nitrate partitioning), and algebraic dispersion/EIV elimination via a co-emitted conservative tracer (CO, NOx, Rn-222) |
| `nm.calibrate_met_errors` / `nm.simex_deweather` / `nm.audit_diurnal_eiv` | First-principles remedies for reanalysis boundary-layer measurement error (EIV): external-validation Regression Calibration (Classical → Berkson error), model-agnostic SIMEX debiasing (quadratic/rational/linear extrapolants, multiplicative/diurnal error, multi-reanalysis ensemble spread), and zero-external-data afternoon CBL vs. nocturnal SBL EIV leakage auditing |
| `nm.chronos_scm` / `nm.select_donors_by_embedding` | Zero-shot covariate-conditioned Synthetic Control (also available via `nm.run_scm(..., scm_backend="chronos")`) plus pre-cutoff embedding donor screening — **optional**, needs `normet[foundation]` |
| `nm.chronos_anomaly_scores` / `nm.detect_chronos_events` | Weather-conditioned probabilistic anomaly and event detection scored via PIT and tail surprise (plus causal `AdaptiveConformalCalibrator`) — **optional**, needs `normet[foundation]` |
| `nm.chronos_attention_attribution` / `nm.chronos_pdp` / `nm.chronos_impute` / `nm.chronos_backtest` | White-box Chronos-2 group & temporal attention inspection, future-only in-context partial dependence (`nm.pdp`), calibrated bidirectional gap imputation, and rolling probabilistic backtesting (`CRPS`/`PIT`/coverage calibration) — **optional**, needs `normet[foundation]` |
| `nm.calibrate_quantiles` / `nm.AdaptiveConformalCalibrator` | Quantile calibration for the zero-shot band (per-level conformal half-width thresholds on a rolling hold-out of forecast blocks, with a cross-validated coverage table; `counterfactual(..., calibrated=True)` takes the band through it; `tails="separate"` calibrates each tail on its own) plus causal Gibbs & Candès Adaptive Conformal Inference — duck-typed on any estimator; the Chronos estimator it usually calibrates needs `normet[foundation]` |
| `nm.ChronosEmbedder` / `nm.embed_multisite` | 768-D station embeddings (`pooling="mean"|"reg"`), joint `embed_multivariate()`, patch-level latent trajectories (`embed_patches` / `patch_regime_shifts`), and one-batch network embedding — **optional**, needs `normet[foundation]` |
| `nm.silhouette_curve` / `nm.embedding_projection` / `nm.plot_embedding_diagnostics` | Diagnostics for choosing how to use site embeddings — the silhouette against the number of groups, a 2-D projection, and the two-panel figure. No cluster labels, no recommended k — the UMAP projection needs `umap-learn`; the rest uses core dependencies |
| `nm.make_synthetic_benchmark` / `nm.evaluate_benchmark` | Built-in synthetic ground-truth benchmarks (`F1_additive`, `F2_multiplicative`, `F3_titration`, `F4_nonstationary`, `F5_transport`) and standardised recovery/NRMSE/MRF scoring |
| `nm.SeparableWorldModel` / `nm.fit_world_model` / `nm.WorldModelConfig` | Separable latent atmospheric world model (invertible above background; an hour's below-background deficit is carried additively via `shortfall`) — monotone quantile-spline GAM (`met_head="gam"`, or `linear` / `poly` / `tree`) meteorological action head whose response may vary with the season (`met_season="auto"`, checked by the audit's `mean_rc_season_latent`) and include met x met interactions (`met_interactions="auto"` picks none, physical products or tensor-product splines by out-of-fold variance; checked by the nonlinear audit in the rollout certificate), automatic `warp_then_mix` vs `mix_then_warp` multi-species conservation discovery, optional differentiable PyTorch backend, moving-block bootstrap p10/p90 rollout bands for a fresh disturbance, lead-horizon `operating_window`, gzip-JSON `save()`/`load()` and the `counterfactual_rollout` what-if window with weather shifts/scenarios, emission scaling of the excess over background (`species_scale`), disturbance ablation and bootstrap bands (`normet physics rollout`), and the `F1`–`F6` ablation harnesses (`nm.benchmark_world_models`, `nm.benchmark_interaction_sweep`, `normet lab world-benchmark`), also via `normet do-all --engine world_model` and the MCP `normet_start_do_all(..., engine="world_model")` tool, and as `engine="world_model"` / `backend="world_model"` of `do_all`, `normalise`, `decompose` and `rolling`, of `normet train` / `normalise` / `do-all` / `analyse decompose` / `analyse rolling`, and of the macOS app. `decompose` splits its normalised series into trend, annual, weekly and diurnal components and the weather's part into one contribution per variable, in the tree decompositions' columns |
| `nm.MultisiteWorldModel` | A hierarchical multi-station decomposition into local weather, a shared regional plume and station-local emission bursts (`local_anomaly_scores`; `regional_what_if`, whose regional level must be supplied, since the components are zero-mean anomalies: as `regional_level`, or as a footprint inversion's per-site contribution via `nm.regional_contribution_from_inversion`) |
| `nm.make_run` / `nm.save_run` / `nm.generate_html_report` / `nm.report_to_markdown` | Provenance tracking and auto-generated HTML/Markdown run reports |
| `nm.make_memory` | On-disk caching for expensive pipelines |
| `normet.foundation` CLI (`do-all --engine chronos`, `chronos ...`, `audit backtest`, `analyse events`) | `normet do-all --engine chronos --chronos-mode icn --model-path ...`, `normet chronos finetune --mode lora --out ...` (add `--model-name amazon/chronos-2` to pin the adapted checkpoint), `normet chronos impute`, `normet chronos decompose --groups ...`, `normet chronos pdp`, `normet chronos attention`, `normet chronos embed-sites`, `normet audit backtest`, and `normet analyse events --method chronos` |
| `normet-plugin` / `normet.agent.plugin` | Installs the normet MCP server, guardrails and four skills into Antigravity, Claude Code, DeepSeek Harness, OpenCode and OpenAI Codex (`install`, `status`, `doctor`, `prune`, `uninstall`); `normet-mcp --toolset core` exposes the 14 workflow tools, and `--transport streamable-http` serves a remote endpoint with bearer auth |
| `normet.io` | Data adapters for ERA5 (surface + pressure-level synoptic instruments via `fetch_era5_synoptic` / `parse_era5_synoptic_dataset`), measured BLH profilers (`read_blh_profiler` / `align_profiler_to_station`), EEA, OpenAQ, Open-Meteo and the UK air-quality networks; NOAA GDAS1 downloads; HYSPLIT back-trajectory endpoints, BLH-coupled physical footprint features, and parallel runs (`read_trajectory_tdump`, `read_trajectory_endpoints`, `trajectory_endpoint_weights`, `build_trajectory_features`, `join_trajectory_features`, `run_back_trajectories`, `load_source_regions`); table-file readers |

---

## Installation

```bash
pip install "normet[flaml]"     # with the recommended AutoML backend
```

`normet` needs at least one model backend; the core package installs only `numpy`,
`pandas`, `scipy`, `scikit-learn`, `joblib`, `filelock` and `matplotlib`. Other optional features
come as extras, which combine (`pip install "normet[gui,flaml]"`):

| Extra | For |
|---|---|
| `flaml` / `lgb` | AutoML (FLAML, recommended) or the lightweight LightGBM tuner |
| `data` | ERA5 / EEA / OpenAQ / Open-Meteo / UK air quality (ukaq) data adapters |
| `geo` | Shapely/pyshp polygon and shapefile source regions for the trajectory features |
| `stats` | `statsmodels`-based features: STL event detection and the AR/ADF lag diagnostics |
| `foundation` | Chronos-3 foundation model (zero-shot de-weathering, station embeddings) |
| `finetune` | Fine-tuning a Chronos-2 checkpoint (`ChronosEstimator.finetune`; `model_name` defaults to `amazon/chronos-2`) — adds `accelerate` and `peft` to `foundation` |
| `bayes` | Bayesian SCM (`nm.bayesian_scm`) — `pymc` and `arviz` |
| `cli` | The `normet` command-line tool |
| `mcp` | MCP server for AI assistants (Claude Code, Claude Desktop, ...) and its streamable-HTTP transport |
| `gui` | The desktop app (`normet-gui`) |
| `all` | Everything |

The development version, which the documentation tracks:

```bash
pip install git+https://github.com/apai-sys/normet-py.git
```

**Desktop apps.** Cross-platform Qt desktop app: `pip install "normet[gui,flaml]"`, then run
`normet-gui` (ready-made `.dmg`, `.exe`, and `.AppImage` installers are built by
[`build-gui.yml`](.github/workflows/build-gui.yml); see [`packaging/README.md`](packaging/README.md)
to build locally). On macOS 14.4+, a native SwiftUI front end with Swift Charts also drives the
unchanged Python engine over a JSON-RPC bridge without requiring Qt (see
[`native-mac/README.md`](native-mac/README.md) to build `Normet.app` and `dist/Normet-0.4.0.dmg`).

The [installation guide](https://github.com/apai-sys/normet-py/blob/main/docs/getting_started/installation.md)
lists every extra and its dependencies.

---

## Quick start

`nm.do_all` runs the full pipeline — prepare → train → normalise — in a single
call. The example uses `normet`'s bundled real-world dataset: hourly NO2 and
ERA5 meteorology at London Marylebone Road (MY1), January–August 2020 — a
window spanning the UK COVID-19 lockdown:

```python
import normet as nm

df = nm.datasets.load_my1()

# Meteorological predictors + time features the model will see
met_vars = ["ws", "wd", "temp", "RH", "atmos_pres", "blh", "tcc", "tp", "ssrd"]
predictors = met_vars + ["date_unix", "day_julian", "weekday", "hour"]

out, model, df_prep = nm.do_all(
    df=df,
    target="NO2",
    backend="flaml",          # or "lightgbm"
    covariates=predictors,
    variables_resample=met_vars,  # resample met only — not time features
    n_samples=300,
    n_cores=4,                # parallelise resampling
)

print(out.head())
nm.modStats(df_prep, model)
```

`do_all` returns a 3-tuple: `(normalised_df, model, prepared_df)`. The
[step-by-step workflow](https://github.com/apai-sys/normet-py/blob/main/docs/guide/workflow.md)
takes it apart and continues into decomposition and synthetic control.

---

## Documentation

The full documentation lives in **[`docs/`](https://github.com/apai-sys/normet-py/tree/main/docs)**:

- **Getting started** — [installation](https://github.com/apai-sys/normet-py/blob/main/docs/getting_started/installation.md)
  and [quick start](https://github.com/apai-sys/normet-py/blob/main/docs/getting_started/quickstart.md),
  including the bundled example datasets.
- **User guide** — the [step-by-step workflow](https://github.com/apai-sys/normet-py/blob/main/docs/guide/workflow.md),
  then [meteorological normalisation](https://github.com/apai-sys/normet-py/blob/main/docs/guide/examples_normalisation.md),
  [zero-shot de-weathering with Chronos-3](https://github.com/apai-sys/normet-py/blob/main/docs/guide/examples_foundation.md),
  [decomposition](https://github.com/apai-sys/normet-py/blob/main/docs/guide/examples_decomposition.md),
  [trend analysis](https://github.com/apai-sys/normet-py/blob/main/docs/guide/examples_trend.md),
  [synthetic control](https://github.com/apai-sys/normet-py/blob/main/docs/guide/examples_scm_guide.md),
  [multisite pipelines](https://github.com/apai-sys/normet-py/blob/main/docs/guide/examples_multisite.md),
  [caching](https://github.com/apai-sys/normet-py/blob/main/docs/guide/examples_caching.md),
  [data adapters](https://github.com/apai-sys/normet-py/blob/main/docs/guide/examples_data_adapters.md)
  and more.
- **Interfaces** — the [desktop GUI](https://github.com/apai-sys/normet-py/blob/main/docs/guide/gui.md),
  the [command-line interface](https://github.com/apai-sys/normet-py/blob/main/docs/guide/cli.md)
  and the [MCP server for AI assistants](https://github.com/apai-sys/normet-py/blob/main/docs/guide/mcp.md).
- **[API reference](https://github.com/apai-sys/normet-py/blob/main/docs/api.rst)**, generated
  from the docstrings.
- **PDF user manuals** for the desktop app, in [English](docs/manual/normet_manual.pdf)
  and [Chinese](docs/manual/normet_manual_zh.pdf).
- **Notebooks** — [`notebooks/`](notebooks) reproduces each case study of the normet
  model-description paper end-to-end on the bundled data
  ([list](https://github.com/apai-sys/normet-py/blob/main/docs/guide/notebooks.md)).

What changed in each release is in [CHANGELOG.md](CHANGELOG.md), and planned work in
the [roadmap](https://github.com/apai-sys/normet-py/blob/main/docs/roadmap.md).

---

## How to cite

```bibtex
@Manual{normet-pkg,
  title        = {normet: Meteorological Normalisation, Decomposition, and
                  Counterfactual Modelling for Air Quality Time Series},
  author       = {Congbo Song},
  year         = {2026},
  note         = {Python package version 0.4.0},
  organization = {University of Manchester},
  url          = {https://github.com/apai-sys/normet-py},
}
```

The same metadata is in [CITATION.cff](CITATION.cff), which GitHub's **Cite this
repository** button reads.

---

## Contributing

Contributions are welcome. Please open an issue or pull request on [GitHub](https://github.com/apai-sys/normet-py/issues), and see [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and guidelines. Report security problems privately, as described in [SECURITY.md](SECURITY.md). Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

MIT — see [LICENSE](LICENSE).
