# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] — 2026-12-30

### Added

- **Unified three-axis `do_all` interface (Python, CLI, MCP).** `do_all` now
  dispatches over three orthogonal axes: `engine` (`tree | crossfit | dml |
  world_model | chronos | shock_ssm | iv`, with `tree_backend` `lightgbm |
  flaml`, CLI default `tree` + `lightgbm`), `integration` (`auto | exact |
  fast | mc`), and `climate` (`record | static | shifting | dual_penalty`),
  rejecting conflicting cross-engine or config arguments cleanly instead of
  falling back silently.
- **Aerosol–BLH feedback audit & exogenous IV normalisation (`normet.analysis.feedback`).**
  Added `audit_aerosol_feedback` and `normalise_exogenous_iv` (`normet audit
  feedback`, `normet do-all --engine iv`, MCP `normet_audit_feedback`) with weak-IV,
  exclusion, and partial-identification bounds for Trap 3 aerosol–boundary-layer
  coupling.
- **Dual-baseline climate penalty & distributional tail standardisation (`normet.analysis.climate_extremes`).**
  Added `decompose_climate_penalty` (folded into `normet do-all --climate
  dual_penalty`) and `normalise_distributional_tails` (`normet analyse tails`,
  MCP `normet_tail_extremes`) for static vs shifting reference climates and
  WHO/NAAQS exceedance probabilities.
- **Sparse emission-shock state-space world model (`normet.world_model.shock_ssm`).**
  Added `ShockSSMWorldModel` with banded ADMM inversion (`normet do-all --engine
  shock_ssm`, MCP `normet_start_do_all(engine="shock_ssm")`) separating meteorology,
  smooth drift, and sparse step/pulse shocks.
- **Mechanism benchmarks F7–F10 & paired CTM OSSE scoring (`normet.eval.osse`).**
  Extended synthetic benchmarks to cover aerosol feedback, shifting climate
  penalties, sparse shocks, and coupled-physics OSSE scoring.
- **ERA5 synoptic instruments & measured BLH profiler loaders (`normet.io.era5_synoptic`,
  `normet.io.profilers`) and `AtmosphericDataset` (`normet.core.dataset`).**
  Added synoptic instrument / radiosonde / ceilometer loaders and an optional
  xarray bridge for multi-site atmospheric panels.
- **Acyclic architecture DAG & unified counterfactual engine protocol.**
  Eliminated nine subpackage import cycles (enforced by CI DAG tests), split
  monolithic CLI and ICN modules into bounded units, and unified counterfactual
  dispatch behind `CounterfactualEngine`.
- **Normalisation specifications.** `do_all` accepts independent column roles,
  reference climate and engine settings. `SingleConfig.to_specs()` preserves
  predictor order and marks inferred roles. Conflicting options and unsupported
  climate modes raise `ConfigError` before a run.
- **Unified Chronos run specification (`ChronosRunSpec`).** Python (`do_all`,
  `do_all_multisite`, `decompose`), CLI (`normet do-all --engine chronos`),
  Qt GUI, and MCP (`normet_start_do_all(..., engine="chronos")`) now resolve
  Chronos/ICN settings through `normet.foundation.resolve_chronos_run_spec`,
  enforcing explicit task regimes (`historical_deweather`, `origin_forecast`,
  `pre_intervention_frozen` with `freeze_at`) and rejecting conflicting method,
  pool or transform options with `ConfigError`.
- **Chronos & draw-bank provenance manifests.** Chronos
  `normet do-all --engine chronos` and `ICNDrawBank.save` now publish atomic,
  SHA-256 checksummed `.provenance.json` manifests (recording model
  identity/revision, input roles, pool metadata, design, and anchor/support
  diagnostics) verified by `ICNDrawBank.load` and `normet lab inspect-run`.
- **Recoverable outputs.** Run archives and CLI normalisation tables now
  have checksummed manifests. Use `normet lab inspect-run` or `nm.inspect_run`
  to verify them without unpickling. Writers stage files locally, serialize
  publication and recover interrupted replacements.
- **Station retries.** A trusted `checkpoint_dir` enables verified per-site
  reuse and attempt logs for independent `do_all_multisite` fits.
- **Regression benchmarks.** Compare normalisation routes against analytic
  expectations and previous source trees with `tools/benchmark_normalise.py`.
  CI records run time, peak RSS and numerical errors.

### Changed

- **Breaking: 13-entry grouped CLI hierarchy.** Collapsed 62 flat top-level CLI
  commands into 6 direct commands (`do-all`, `train`, `normalise`, `figure`,
  `report`, `info`) and 7 domain groups (`analyse`, `audit`, `physics`, `scm`,
  `transport`, `chronos`, `lab`). Removed redundant top-level `deweather`,
  `world-model`, `shock-ssm`, `normalise-iv`, and `climate-penalty` commands
  (now `normet do-all --engine ...` / `--climate dual_penalty`) and dropped the
  `quantized` integration alias from CLI and MCP.
- **Native macOS Swift app & bridge aligned to the 0.4.0 CLI and decoupled from Qt.**
  Migrated the Swift app (`AppModel`, `CommandPalette`, `SelfTest`,
  `WorkflowPanels`) to emit native grouped CLI commands directly, removed the
  legacy translation shim from `native-mac/bridge/normet_bridge.py`, aligned
  `info.commands` 1:1 with the Click CLI (54 leaf commands), and decoupled
  `native-mac/bridge/normet_assistant.py` from `normet.gui` and `PySide6` by
  moving headless CLI-agent orchestration to `normet.agent.assistant_cli` and
  pure-Python command-log/session helpers to `normet.reporting.commandlog`.
- **Tightened public API, MCP surface, and module architecture.** Curated
  top-level exports (`__all__`: 93 → 67; lazy `_EXPORTS`: 324 → 251), unified
  five redundant `start_*` MCP tools into `normet_start_do_all` (37 registered
  MCP tools; 14 core tools), dropped the experimental L5 autonomous-lab
  orchestrator and `pipeline.autopilot` (keeping deterministic
  `normet_epistemic_audit`, `normet_export_capsule`, and
  `normet_verify_capsule`), relocated `foundation.forecast_replay` to
  `eval.forecast_replay`, `eval.vintage`, and `core.conformal`, and split four
  >2,000-line modules (`foundation/operators.py`, `world_model/latent_wm.py`,
  `foundation/estimator.py`, `gui/assistant.py`) into focused internal
  submodules with zero API breakage.
- **LightGBM tunes on folds that are contiguous in time.** `cv_strategy` defaults to `"auto"`:
  blocked folds one day apart where the rows carry dates, random ones otherwise. Neighbouring
  hours used to sit on both sides of a fold, so the search favoured trees that memorise the
  hour. On twelve simulated records with known emissions (50 trials) the weekly RMSE of
  `normalised` fell from 3.87 to 3.31 and the mean run time from 417 to 62 s. The error of a
  45-day event did not change in `paired` (0.08) and rose from 0.08 to 0.12 in `normalised`;
  hourly RMSE of `paired` rose from 6.3 to 9.0. Cross-fitted and DML runs took 240 and 592 s
  instead of 1595 and 2676 s and their event errors moved by about 0.01 or less. `cv_embargo`
  defaults to one day, at most a quarter of a fold (was 0). For the former folds pass
  `model_config={"cv_strategy": "random"}`.
- **FLAML tunes on the same folds as LightGBM.** `cv_strategy="auto"` now means blocked folds one
  day apart where the rows carry dates, and `cv_embargo` sets the gap. On the same twelve records
  (30 iterations) the weekly RMSE of `normalised` fell from 3.51 to 3.13 and the mean run time
  from 437 to 37 s. The error of a 45-day event fell from 0.09 to 0.07 in `paired` and rose from
  0.10 to 0.14 in `normalised`; hourly RMSE of `paired` rose from 6.1 to 9.2. Cross-fitted and
  DML runs took 136 and 177 s instead of 994 and 2313 s; their weekly RMSE and event errors did
  not change by more than the noise between records. A run with a short `time_budget` is scored
  on these folds too, where FLAML may have held out one random part. `"random"` restores FLAML's
  own choice, which also stands if `split_type`, `groups` or `eval_method="holdout"` is given.
- **Breaking: one meaning for `normalised` and `paired` in every backend.** A world model's
  `normalised` used to hold the paired estimate when `paired=True` and the level otherwise. It
  is now always the level with the weather averaged out, as for trees, and `paired=True` adds a
  `paired` column with each hour's own residual put back. `qNNN` belong to `normalised` and
  `paired_qNNN` to `paired`. An hour without its own weather keeps `normalised`.
- **Breaking: ICN results always hold both estimates.** `estimate="paired"` used to put the
  paired estimate in `normalised` and `qNNN`, and the command line and the GUI wrote no other
  sign of it. `normalised` is now always the level and `paired`, with `paired_qNNN`, the
  event-preserving estimate, in `do_all`, `do_all_multisite`,
  `normet do-all --engine chronos`, the MCP tool
  and both desktop apps. The option is gone from all of them, and from
  `ICNResult.to_normet_frame`: passing it to the first three is an error that names the
  `paired` column. Runs that did not set it keep their numbers and gain columns. In a
  decomposition `estimate` still chooses which of the two is attributed.
- **`do_all` returns `paired` by default** for tree and world models, as the cross-fitted and
  DML routes already did (`paired=False` leaves it out). Read an event from it: on twelve
  simulated records with a 45-day event of -30%, the mean absolute error of the estimated change
  was 0.20 in `normalised` against 0.04 in `paired` for the world model. For LightGBM it was
  0.12 against 0.08. The GUI's paired world-model option is now on by default.
- **CRPS scores are computed on whole arrays.** `crps_from_quantiles` and `crps_from_samples`
  scored row by row; 20,000 rows of 11 quantiles took 1.24 s and now take about 0.02 s. The
  integral is unchanged: scores agree with the former ones to rounding (about 1e-15).
- **`debias_icn_residuals` leaves short records alone.** On a year of Chronos residuals at
  three UK stations, a correction fitted on less than about 45 days predicted the residuals of
  nearby days worse than none: their variance grew 25% after a week, 8% after two and 3% after
  30 days. Records shorter than `min_days=45` are now returned unchanged, with a warning and a
  `reason` in the diagnostics. The ridge penalty is chosen on the folds, and the gate counts
  what weather explains beyond the mean residual (`min_rc_score` is 0.02, was 0). On 45 to 180
  days the variance falls 1.5-4% on average, nearly all of it at the shortest context (168 h).
- **Placebo t interval.** `frozen_policy_effect_interval` reports
  `placebo_t_ci_low`/`placebo_t_ci_high` and `effect_exceeds_placebo_t`, a policy
  interval that includes the baseline's own error and needs three placebo windows
  (split-conformal needs nine at `alpha=0.10`). With no effect it excluded zero in 6-11%
  of simulated windows. It replaces the HAC and bootstrap intervals (see Removed).
- **`placebo_p_value` is NaN when the placebo windows are not comparable** with the policy
  window (overlapping, of another length, or starting later than the freeze), as the
  intervals already were. `None` in certificates, `n/a` in the CLI and figures.
- **`crps_skill` in the Chronos backtest and aggregate replay is measured against
  climatology**: the quantiles of what had been observed before each origin (in the replay,
  the same reference for every model). `crps_reference` is the CRPS of that reference. The
  former reference was the absolute error of the forecast's own median, so a forecast 15
  units too high scored +0.30; it now scores -0.86. Values are not comparable with earlier
  ones.
- **`do_all_unc` bands are wider and closer to nominal by default.** `unc_method="auto"`
  trains each member on resampled time blocks (`"block_bootstrap"`) where the backend allows
  it, and `ci_method` defaults to `"student_t"`. In simulations with a known level, nominal
  95% bands covered 80-93% of hourly values instead of 23-49%, for about 1.3 times the run
  time. Pass `unc_method="legacy", ci_method="quantile"` for the former bands. Chronos,
  world-model, DML and cross-fitted runs still repeat `do_all`, now with Student-t bands;
  a single member has no band (NaN) instead of a zero-width one.
- **AURN replay table in the method guide** re-run with the corrected forecast issue times
  and all of 2025 (221 test origins instead of 44). Chronos-3 has 16-26% lower RMSE than
  LightGBM with 7-30 days of history and 8% lower with 90; the guide no longer says that
  LightGBM draws level at 90 days.
- **`effect_exceeds_placebo` is now a rank test at level `alpha`.** It is `True` when
  `placebo_p_value <= alpha` and the placebo windows are disjoint and match the policy
  window's length and start. `placebo_band_halfwidth` is the matching critical value, and
  NaN when the test cannot be made (for example with fewer than nine windows at
  `alpha=0.10`). The former interpolated quantile flagged 13-32% of simulated windows
  without an effect at a nominal 10%; the new one flags 5-10% where it
  can be made. Earlier `True` flags may change.
- **Aggregate replay speed.** `evaluate_aggregate_forecast` reuses training windows between
  origins, and no longer traces Python allocations by default: tracing slowed the tree models
  up to 2.7 times and counted towards their reported latency. `peak_tracemalloc_mb` is NaN
  unless `trace_memory=True`; `peak_rss_mb` is still reported.
- **Normalisation interfaces.** CLI, Qt and MCP accept the same integration
  methods as Python. Qt uses the unpaired pipeline default for world models.
  Qt and macOS retain the chosen anchor count. DML and cross-fitting now
  respect explicit `paired=False` while keeping the omitted-option default.

### Removed

These have no deprecation period: before 1.0 the public API may change in any release.

- **`Chronos2Estimator` and `CHRONOS_BACKEND_ALIASES` (`"chronos-2"`, `"chronos-3"`).**
  Use `ChronosEstimator` and `engine="chronos"` (or `backend="chronos"` in legacy
  Python calls); checkpoint selection remains explicit via `model_name=`.
- **Legacy `do-all` CLI flags** `--backend`, `--normalise-method`, `--cross-fit`,
  `--no-cross-fit`, and `--method`, replaced by `--engine`, `--tree-backend`,
  `--integration`, and `--climate`.
- **The `backend` argument of `crps_from_quantiles` and `crps_from_samples`**, and the Rust
  kernel behind `backend="rust"`. The array version is faster than the kernel was.
- **SCM backends `scm`, `abadie` and `mlscm`**, with `scm_abadie` and `mlscm()`. The default
  is now `ascm`; `scm_ascm(ridge_lambda=np.inf, demean=False)` is the classical simplex
  synthetic control and equals `scm_abadie` bit for bit on 20 panels.
- **The JEPA latent model** (`LatentJEPA`, `fit_latent_jepa`, `jepa_anomaly_scores`,
  `detect_jepa_events`, `jepa_select_donors`, `jepa_scm`). `select_donors(met_cols=...)`
  ranks donors on the correlation left after each site's own weather response is removed.
  On synthetic panels with decoys that share only the weather it chose the right four donors
  in 96-100% of cases, against 11-56% for JEPA.
- **The Chronos control-variate experiment and `crossfit_ensemble`**, whose nominal
  intervals covered 25-52% in simulation.
- **Old module paths**: `normet.plotting`, `style`, `figstyle` (now under `normet.viz`),
  `exceptions`, `i18n` (`normet.core`), `report` (`normet.reporting.report`), `benchmarks`
  (`normet.eval.benchmarks`), `counterfactual` (`normet.causal.harmonic`) and
  `import normet.datasets` (`normet.data.datasets`, or `nm.datasets`).
- **`ml_predict_dask` and the `dask` extra.** Use `ml_predict` or `multisite_apply`.
- **Parameters**: `dml_normalise(partialling=)`, `variables=` in the training backends
  (use `covariates=`), `intervene=` and `legacy_spec=` for Chronos, `aggregate="quantile_mean"`
  in `ICNDesign` (use `"trimmed"`), and `n_perm`, `circular` and `random_state` of
  `conformal_effect_interval`, which did not affect its interval. A saved draw bank built
  with the default `intervene="future_only"` still loads.
- **HAC and block-bootstrap intervals of policy effects** (`hac_*`, `bootstrap_*`,
  `effect_exceeds_hac`, `effect_exceeds_bootstrap`; `block_hours`, `n_boot` and `seed` of
  `frozen_policy_effect_interval`). They measure variation inside the window and take the
  baseline as known: with no effect, nominal 90% intervals excluded zero in 35-74% of
  simulated windows. Certificates have `schema_version` 2.
- **`mode="level"` in the policy placebo audit** (`mode`, `pool` and `seed` of
  `run_pre_intervention_placebo_audit`, `--placebo-mode`, `placebo_mode`). Its effect
  included the weather of the evaluation window: without any policy it differed from the
  factual effect by the window's weather anomaly (r = 0.97).

### Fixed

- **SCM pre-period summaries and placebo screening now read `effect_holdout` when present.**
  `compare_scm_estimators`, `scm_diagnostics` (and `donut_hole_sensitivity`), `placebo_in_space`
  (`max_pre_mspe_ratio`), `rmspe_ratio_test`, and `run_scm_staggered` (`pre_r2`) used to score
  only in-sample `effect`, so passing `("mcnnm", {"pre_holdout": True})` produced identical
  `pre_rmse`, `rmspe_ratio`, and `pre_r2` to `pre_holdout=False` (on bundled MY1 observed NO₂:
  in-sample `pre_rmse = 0.95` / `rmspe_ratio = 21.7` vs held-out `8.58` / `2.39`).
  - `compare_scm_estimators` keeps its default `pre_holdout=False` for `mcnnm`, uses paired
    finite `effect_holdout` whenever returned (falling back to `effect` if all-NaN), and strips
    `pre_holdout` from `backdate` refits.
  - `placebo_in_space` returns held-out donor series separately under `placebo_holdout` (keeping
    each `placebos[u]` single-column) and both `max_pre_mspe_ratio` and `rmspe_ratio_test`
    switch to held-out pre-period errors only symmetrically across treated and donors to preserve
    permutation exchangeability; `placebo_in_time` and `run_scm_staggered` strip `pre_holdout`
    from placebo refits.
  - `run_scm_staggered` now applies a finite paired mask when computing `pre_r2` so a single
    missing pre-period observation no longer turns `pre_r2` to `NaN`.
- **An ICN quantile no longer depends on which others were requested.** Each draw's predictive law
  was rebuilt from the requested levels alone, so `q900` differed between a run asking for three
  quantiles and one asking for five, as `do_all` and the GUI do. Every draw is now described at
  fixed levels: all 21 of Chronos-2, and 29 of the 103 of Chronos-3, closer together in the tails.
  On two simulated records the quantiles of a run asking for three or five move by up to 5% of the
  half width of the 10-90% band, and by up to 17% where 0.025 and 0.975 were among them. A level the
  model does not forecast is interpolated instead of taken from its neighbour.
  `spread_by_source["model"]` is read off the same levels. `normalised` and `paired` keep their
  numbers. Draw bank files grow, two to four times with Chronos-2; older ones still load and give
  the quantiles they gave.
- **Chronos runs the same way from every entry point.** `do_all`, `do_all_multisite`,
  `decompose`, `normet deweather` and the GUI each had their own copy of the steps that load
  the model, build the weather pool and call it, and the copies had drifted. They now share
  `normet.foundation.ChronosRunner`. What changes:
  - `do_all_multisite(backend="chronos")` applies `impute`, `max_gap` and `embargo`,
    refuses `normalise_method="dml"` and warns about unknown options, as `do_all` does. It used
    to ignore all of them without a word.
  - `decompose_multisite` accepts the ICN options in `model_config` (`surprise_tau`,
    `direction`, `task_mode` and the rest); they raised a `TypeError`.
  - `decompose` and `decompose_multisite` refuse `debias=True`, which `decompose` ignored.
  - `normet deweather --method icn --resample-data` keeps the gaps of the weather pool. Rows on
    either side of a gap were joined, so a block of weather could run from one season into the
    next.
- **macOS: LightGBM no longer crashes or hangs in a process that has loaded PyTorch.** Each
  brings its own OpenMP runtime, and a second LightGBM thread (`n_cores=2` after a Chronos run,
  say) ended the process. Tree models now use one thread there, and say so in the log.
- **GUI: the trained model decides what later steps run on.** Normalisation, uncertainty,
  decomposition and cross-validation followed the backend box, so changing it after training
  ran a tree model through the Chronos steps or the reverse.
- **GUI: walk-forward validation scores the model that was trained**: its backend, model
  configuration and seed, with the calendar features among the covariates. They were missing,
  which made the folds look worse than the model. The verdict names the split it compares with.
- **GUI: results stay with the settings that made them.** Training or fine-tuning clears the
  results of the previous model. Titles, reports and methods text use the target and settings
  a run was submitted with, not the panel as it stands when the run ends. A refused run
  changes nothing.
- **GUI: a model without held-out rows** is scored as in-sample, with a warning, instead of as
  a test score.
- **GUI trends on monthly means** keep months without data in place and take a 12-month cycle;
  dropping those months shifted every later one in the seasonal cycle. Months with under half
  of their values are left out, with a note.
- **GUI multiscale decomposition** reuses the normalised series only if the standard engine made
  it with the same resampled variables; otherwise it computes its own.
- **GUI draw banks.** A Chronos draw bank made from another record is refused, and a loaded
  bank is used once instead of silently for every later run.
- **GUI: adding columns** (attached meteorology, calibration, fusion, physics features,
  trajectory features) keeps the excluded rows, target and ticked features. Changing the time
  zone re-attaches the attached files on the new clock.
- **GUI sessions** save and restore the settings of every normalisation engine.
- **GUI Synthetic Control Studio.** Placebo tests, bands and leave-one-out refit the design of
  the fit on screen, with the arguments its backend needs. Leave-one-out used `ascm` whatever
  the backend; it now does so only for backends without donor weights, and says so. Loading
  another panel clears the earlier results.
- **GUI Network and Data Studios.** The value column can no longer be ticked as its own
  covariate, and a multi-station download is labelled with all its stations.
- **Resumable `do_all_multisite` works with joblib 1.6**, which no longer carries its own copy
  of cloudpickle. Checkpoint keys may change, in which case finished sites are run once more.
- **Normalisation cache.** With `conditional_k`, the cache key now covers
  `conditional_cols` and the data in them. Another matching column, or other
  values in it, used to return the earlier result.
- **World-model weather with missing values.** `SeparableWorldModel.normalise`,
  `sample_normalised_draws`, `decompose`, PDP/ALE and permutation importance no longer
  draw from rows whose weather is missing. Those rows were filled with the training mean
  (with zero for `met_head="tree"`). An hour whose own weather is missing now gets NaN
  from paired normalisation instead of a level that kept its weather effect; the share is
  in `metadata["missing_met_fraction"]`.
- **World-model archives.** `SeparableWorldModel.load` restores whether targets may be
  negative. A model of a signed target was clamped at zero after reloading. Archives
  written by earlier versions still load as non-negative; refit them if the target is signed.
- **World-model persistence.** The disturbance persistence is estimated from hours one step
  apart. Pairs across dropped rows biased it low (0.65 instead of 0.78 with half the rows
  missing). `operating_window` and the rollout carry-over also count elapsed time.
- **Weather scenarios.** A `weather_scenario` that overlaps the window but misses an hour
  stays aligned by time, with NaN and a warning for that hour. It was read from its first
  row, so a full-year scenario supplied January weather.
- **Integer station ids.** `MultisiteWorldModel.fit` accepts them; it reported too few observations. `MultisiteWorldModel(config=..., **kwargs)`
  applies the keyword overrides it used to ignore.
- **`normalise` and `decompose` with gaps in `resample_df` or `resample_pools`.** Pool rows
  that lack a variable which `df` always has are no longer drawn. A tree model fitted to
  complete (or imputed) weather sends a missing value down a default branch, so a pool with
  40% of its wind missing gave 43.8 instead of 35.8 (truth 35.7). The default pool (the
  record itself) is unchanged: where `df` has gaps the model may have learnt them. With
  `replace=False` the rows stay if the pool would otherwise be too small, with a warning.
- **Chronos options that were ignored without a word.** `freeze_at` without
  `task_mode="pre_intervention_frozen"`, and `n_samples` next to an `ICNDesign` with another
  `n_resamples`, now warn. Without the task mode the contexts include observations made
  after the intervention.
- **Failed refits in `uncertainty_bands` and `placebo_in_time`** are now always reported.
  They were logged only at debug level unless more than half failed (bands), or not counted
  at all (placebo cutoffs), although the interval or p-value rested on fewer runs.
- **Chronos weather pools with gaps.** Draws come from hours that have weather, and
  trajectories lack it in at most a tenth of their hours. `do_all`, `do_all_multisite`,
  `decompose` and the GUI put `resample_df` on an hourly grid, so a pool of three winters was
  70% empty rows and those were drawn too: a July record normalised to winter weather came
  out at 42.6 instead of 32.1 (observed 46.7). Results change for pools with separate seasons
  or missing weather; complete pools give the same draws.
- **Silent row loss and false alarms in Chronos.** Rows off the hourly grid are still
  dropped but now with a count: a first stamp of 00:01 discarded every other row unannounced.
  `detect_chronos_events` warns when `alpha` is finer than the checkpoint's outermost quantiles.
- **Nearest-neighbour ties.** `conditional_k` on a discrete column such as hour
  now draws its tied neighbours from the whole pool. They were the first rows
  of the pool, so a year matched on hour used only January weather. Results
  with tied neighbours change; others do not.
- **Open-Meteo forecast vintages.** `issue_time` is `valid_time - 24 h * d`, as
  Open-Meteo defines `previous_day{d}`. It was 00:00 UTC, which offered values
  up to 17 h before they existed. A 24 h window needs `lead_days=(1, 2)`.
- **Jackknife ATT error.** A missing post-intervention day no longer drops the
  donor term from `att_se`. Without any spread estimate the ATT interval is NaN
  instead of zero-width.
- **Refitted models.** A scikit-learn, LightGBM or XGBoost estimator fitted again in
  place is recompiled for the Rust kernels. The compiled trees were cached by object
  identity, so `normalise` with a refitted random forest silently returned the result of
  the first fit.
- **Missing weather with `native_nan=True`.** Where the training data had no missing
  value in a feature, the Rust kernels now send a missing one down the branch LightGBM
  uses (it reads it as 0). Models trained with `zero_as_missing` use LightGBM's own
  predictions.
- **Calibrated ensemble aggregates.** `predict_aggregate_quantiles` pools weather
  members before applying a calibration, as the backtest that fits it does.
  Rescaling each member first left the pooled band 25% too wide in a four-member
  check. Single-member and uncalibrated forecasts are unchanged.
- **Chronos run specification.** `freeze_at` or `task_mode` given both as an argument
  and inside `icn_design` must agree. Before, the design's date was used silently, the
  manifest could record the other one, and a frozen design passed as a mapping skipped
  the ban on `debias=True`. The manifest also records the design's own draw count and
  seed.
- **Difference-in-differences baseline.** A donor missing on some days no longer
  shifts the counterfactual by its level: with 15 of 40 post days missing at one
  donor, a zero effect was estimated as 5.6. Complete panels are unchanged.
- **Policy placebo audit.** `conformal_valid` now also requires disjoint placebo
  windows and a post window with the same length and start as theirs. The
  default window count reaches what `alpha` needs (19 at 0.05, formerly capped
  at 12). `lead_hour` counts from the freeze, also with a later `post_start`.
- **Frozen baselines.** A window starts exactly at `freeze_at` when it lies off
  the stride grid. The hours after it used a context ending up to a stride early.
- **Residual debiasing.** `debias_icn_residuals` leaves a record with fewer than 15
  complete rows unchanged. It used to test the correction on the rows it was fitted to,
  so it always applied one, which raised the error with and without a weather signal.
- **Weather trajectories.** A block drawn from a pool with time gaps, such as several
  summers, no longer runs across a gap (28% of 30-day blocks did). Pools without gaps give the same draws.
- **Hourly replay input.** `evaluate_aggregate_forecast` rejects a record that is not
  hourly or has gaps in its index. It counted rows as hours, so `history_days=7` on
  3-hourly data meant 21 days.
- **Aggregate forecast replay.** A `site` column in `vintage_df` is matched to
  the sites of `data`; one site's weather could serve another. A blank newer
  cycle falls back to a complete older one, and calibration origins are never
  scored as test origins. The foundation models import on Windows again.
- **Chronos/ICN contract and scientific correctness (PR 1).**
  - Unified `do_all(..., chronos_mode="icn")` and `model_config={"method": "icn"}`
    (and `do_all_multisite`) onto a single ICN path honouring `resample_df`,
    `estimate` (`level` vs `paired`), `log_transform`, and `factual` output.
  - Rejected target columns passed as explicit known-future covariates or
    `met_features` across `predict_quantiles`, `predict_quantiles_multivariate`,
    `counterfactual`, and ICN.
  - Aligned `ICNDesign(gap_h>0)` across univariate, multivariate, multisite, and
    `icn_decompose` by forecasting `gap_h + block_h` steps on the continuous time
    axis and slicing the target block, with explicit `gap_covariates` policy
    (`"require"` vs `"impute_past_mean"`).
  - Separated `diagnostics["n_anchors"]` (anchor origins actually used) from
    `covered_hours`, adding `n_anchors_candidate`, `n_anchors_skipped`,
    `anchor_skip_reasons`, `overlap_summary`, and `valid_timestamps`.
  - Upgraded `MetPool.support_check` / `MetPool.support_audit` to evaluate both
    marginal (circular-wind aware) and multivariate joint support, never report
    100% support on empty pools, record sampled draw source dates and context
    continuity, and support `climatology_empty_policy` (`fallback`/`skip`/`raise`).
  - Computed `ICNResult.quantiles` and `paired_quantiles` as weighted predictive
    mixture quantiles via `mixture_quantiles(..., weights=...)`, while exposing
    the conditional-quantile summary separately (`conditional_quantiles`,
    `paired_conditional_quantiles`) and separating `anchor`, `weather`, `model`,
    and finite-resample `mc_se` spreads.
- **Effect-path inference.** A noiseless zero ATT now has a two-sided p-value
  of one. When the calibration variance cannot be estimated, the interval
  and p-value are unavailable. The SCM window reports this explicitly.
- **World-model normalisation.** Single-call and archived-model paths now
  apply the same reference-pool conditions as `normalise`. Explicit
  train/test splits and blocked cross-fitting use training-only weather
  unless a reference pool is supplied. The default remains a full-record
  fit. Unsupported resampling options raise `ConfigError`.
- **Multi-site results.** Strict mode propagates station failures, including
  Chronos prediction errors and missing ICN outputs. Partial results list
  successful, failed and empty sites alongside the expected site IDs.
- **Support diagnostics.** Empty or incomplete references no longer imply
  full coverage. Marginal and joint checks report when evidence is missing.
- **Verification.** Rust CI requires the entire exact-engine test module to
  run without skips. Python-only tests in that module run without the
  extension. macOS tests use temporary Qt settings instead of rewriting
  desktop preferences.
- **Resolved two `mypy` type-check errors in `normet.backends._shared` and
  `normet.analysis.eiv`.** Rewrote the macOS platform branch in
  `auto_train_threads` as an explicit `if`/`else` so `mypy` no longer flags
  the non-macOS return as unreachable on Darwin, and widened `simex_deweather`'s
  `deweather_fn` annotation to `Callable[..., pd.Series | pd.DataFrame]` to
  match its optional `n_cores` keyword dispatch.
- **Chronos-3 runs natively on Apple Silicon Metal (`mps`), and
  `resolve_device("auto")` matches `device=None`.** Upstream
  `chronos.chronos3` executes its transformer backbone in `float32` (supported
  by `mps`) but invokes four tiny 1-D preprocessing helpers that call `float64`,
  `int64` `scatter_reduce(..., reduce="amin")`, or CPU-default index tensors MPS
  rejects, so loading Chronos-3 on `mps` previously downgraded to the CPU or
  raised `ValueError`. `_load_pipeline_on` now installs idempotent CPU-offload
  shims for those four 1-D helpers while keeping every encoder/decoder pass on
  the Metal GPU (~2.4x faster `deweather` than CPU on Apple M1 Pro with
  `float32` parity within `~5e-5`). Passing `device="auto"` to
  `resolve_device`, `ChronosEstimator` (including `load` and `finetune`), or
  `ChronosEmbedder` is now treated identically to `device=None`.
- **`audit_diurnal_eiv`, `normalise_path_conditional`, and
  `audit_thermal_mediation` close three P2 consistency and inference gaps.**
  - `audit_diurnal_eiv` tested the daily stagnation-divergence Spearman rank
    correlation with an Andrews Bartlett HAC variance and a normal critical
    value, rejecting 13.8-14.4% of independent persistent daily series
    (`phi = 0.75`, 120 days) at the 5% level. It now evaluates the rank
    regression score with gap-aware equal-weighted cosine long-run variance
    (`ewc_lrv(..., days=...)`) and a `t_nu` distribution, bringing the 120-day
    size down to 7.9-8.2% on both contiguous and 20%-gapped series.
  - In `normalise_path_conditional(..., decouple_direct_thermal=True)`,
    non-temperature thermal controls (`other_therm`, such as `ssrd` or `rh`) are
    now centred on the reference pool `resample_df` just like temperature
    (eliminating a +7.6 ug/m3 baseline gap against Estimand B when an external
    pool shifts solar radiation), and `PathConditionalResult.mediation_audit` is
    computed directly from the fitted `(HDD, HDD^2)` decomposition model with
    full searched-grid Davies p-values rather than a separate linear-HDD refit
    at the pre-selected threshold.
  - `_build_mediation_nuisance` now encodes circular wind-direction columns
    (`wd`, `wind_dir`, `wind_direction`, `wind_deg`) as 1st- and 2nd-order
    sine/cosine harmonics instead of `log(wd)` and `1/wd`, avoiding the 360x
    discontinuity across due north and keeping `wd` from crowding out
    `1 / (ws * blh)` when five positive dispersion columns are present.
  - `normalise_tracer_ratio` documents its exact dilution-cancellation conditions
    under reactive or wet-scavenged loss (`Phi = 1 / (1 + q L / u)` and
    time-varying `C0`).
- **`simex_deweather` verifies derived physics columns at zero noise before
  rebuilding them, and `fuse_latent_blh` documents its white-noise assumption.**
  SIMEX previously refreshed `ventilation_coef`, `mechanical_mixing_scale`,
  `u_wind` / `v_wind`, `stagnation_memory`, `shear_stability_proxy`, and
  `bulk_richardson` only under fixed input column names and default
  `add_met_physics_features` parameters: renaming `blh` to `pbl_height` left
  `ventilation_coef` frozen and erased the correction (-2.05/yr instead of
  -3.26/yr against a -4.0/yr truth), while building `stagnation_memory` with a
  48 h time constant shifted SIMEX away from the naive estimate by +0.43/yr even
  at near-zero added noise (`1e-6`). Before perturbing anything, SIMEX now checks
  which inputs reproduce each stored derived column on the unperturbed table,
  searching the usual names and the perturbed columns so non-standard names such
  as `pbl_height` are recognised by identity. Columns the estimator reads that
  depend on a perturbed role (`ws`, `blh`, `u_star`, `wd`) but cannot be
  reproduced now raise `ConfigError` instead of drifting or staying silently
  frozen; a new `derive_fn` callback lets callers supply their own derivation
  (checked to leave the unperturbed table unchanged), and `SimexResult` reports
  `refreshed_columns`. In `fuse_latent_blh`, the docstring now states that the
  stage-3 RTS smoother assumes temporally white reanalysis errors (unlike the
  persistent AR(1)/OU errors in `simex_deweather`) and that `latent_sd` omits
  stage-1 prediction uncertainty and error persistence, pointing to
  `day_noise_fraction` and `night_noise_ratio` for sensitivity checks.
- **`calibrate_met_errors` evaluates its hour dependence only at validated
  hours.** The diurnal harmonics of the calibration are identified only at the
  hours the reference samples, yet they were evaluated at every hour. With
  launches at fixed hours (4x daily at 00/06/12/18 local, 2x daily at 00/12, a
  3-hourly grid) the never-sounded nocturnal hours came out worse than the raw
  reanalysis: on a synthetic record with a known truth, log RMSE 0.71-1.41
  against 0.83 uncalibrated, while the out-of-fold errors, computed at launch
  hours, showed 0.1-0.3. An hour with fewer than three reference rows now takes
  the calibration of the validated hours beside it: interpolated between them
  when both lie in its group, nocturnal (`night_hours`) or not, otherwise the
  nearest validated hour of its group, so the nocturnal calibration is never
  applied outside the night. Across 40 schedule, model and error-shape cases
  none is worse than the raw reanalysis (17 were). Records whose reference
  covers every hour are unchanged. The result reports `validated_hours` and
  `unvalidated_hour_fraction`, and warns that the out-of-fold errors describe
  validated hours only.
- **`audit_thermal_mediation` fits a unit-free scale and calls a kink a kink,
  not heating.** Its log option was `log1p(Y)`, log-like on ug/m3 records and
  nearly linear on mg/m3 ones, so one record could pass or fail with its
  units: on a synthetic box model with a heating kink at 16 C it was found in
  100% of runs in ug/m3 and 32.5% in mg/m3. With a linear smooth term the log
  scale also turned an additive direct temperature term into a false kink
  (52.5% of runs with no heating). `log_transform` now defaults to `"auto"`:
  a non-negative target is fitted as `log(Y + 0.03 median(Y))`, any other as
  it is; `smooth_degree` defaults to a cubic on that scale and a straight line
  on the raw one. A kink keeps its location under the transform, while
  multiplicative dilution, which made the raw scale place the threshold near
  8-10 C instead of 16 C, becomes additive. Across 13 synthetic designs the
  default flags every heating case at the right threshold and none of the
  designs with no temperature path; strongly curved, nearly noise-free
  quadratic responses are flagged in 5-20% of runs and smooth (aqueous)
  nitrate partitioning in 90%, which no temperature-only test can tell from
  heating. The check that a higher-order polynomial fits as well as the
  kink now applies at every degree; `smooth_degree=3` is accepted.
  `diagnose_normalisation` calls this default directly instead of auditing on
  the raw scale and falling back to `log1p`. The result reports
  `working_scale` and `smooth_degree`. The warning and the GUI descriptions
  no longer present a kink as heating: semi-volatile partitioning gives the
  same signal (solid ammonium nitrate evaporates completely above a threshold
  temperature, a genuine kink), so attribution needs independent evidence.
  `normet audit-mediation` gains `--raw-scale`; the assistant tool and the
  native bridge leave the scale and degree to the audit.
- **The window disables Multi-scale on Chronos, like Rolling, and `rolling`
  refuses a `ChronosEstimator`.** Multi-scale runs three rolling
  normalisations, which evaluate a fitted model's response surface; Chronos
  has none. Once a Chronos normalisation existed the Multi-scale button became
  enabled, every window failed on `ml_predict`'s "Unsupported model backend
  'None'", the errors were swallowed per window and the tab reported "only 0
  window(s) fit in the record" with no bands. The button is disabled with a
  tooltip that says why, direct and assistant calls refuse with the reason,
  and `rolling()` raises `ConfigError` for a `ChronosEstimator`.
- **The manuals and guides no longer say Chronos disables partial dependence.**
  Chronos has a future-only in-context PDP (`chronos_pdp`, also dispatched by
  `pdp` / `nm.pdp` when the model is a `ChronosEstimator`), varying
  meteorological covariates over a grid at selected anchors with the context
  observed and reporting the median forecast with its native quantile
  envelope. Both manuals describe that path in the theory and GUI chapters,
  the run-button table and troubleshooting; `docs/guide/workflow.md` and
  `examples_foundation.md` stop listing `pdp` among the steps with no Chronos
  equivalent (only emission decomposition, rolling and multi-scale lack one).
- **The Python fast normalisation track anchors its quadrature at rows
  averaged exactly over the pool (`n_anchors`, default 24).** The strata are
  cut on one reference row's response and every row is evaluated at the same
  representatives, so a row whose fixed covariates change its weather
  response carried a systematic error: -0.07% to -0.25% of the mean, and
  0.09-0.27% RMSE on daily means, on a year of hourly LightGBM fits with
  weather x traffic interactions. 640 strata did not remove it. Rows are now
  clustered on their responses across the strata; each cluster's medoid is
  averaged over the whole pool, and every row takes its anchor's exact mean
  plus the quadrature's difference from it. The mean error fell to
  0.006-0.04% and the daily RMSE to 0.04-0.08%, at most a quarter more
  predictions (anchors are skipped when the pool is too large for that). On
  the MY1 example (FLAML's LightGBM, nine weather variables, against the exact
  pool mean) the worst monthly error fell from 0.45 to 0.06 µg m⁻³ and the
  row RMSE from 1.0% to 0.44%; the mean error stayed near 0.1%, its sign
  changing with the number of anchors.
  `discretisation_band` now measures the error left relative to the anchor.
  `n_anchors=0` restores the plain quadrature. The Rust exact path, which a
  tree model takes when no quantiles, band or arithmetic log back-transform
  are requested, was already exact and is unchanged.
- **The window's Methods paragraph described strata where the average was
  exact.** With a LightGBM, random-forest or extra-trees model and the Rust
  extension, the default fast track averages over every pool row; the
  window's default run (quantiles off) on its example data takes that route.
  The paragraph said the rows were split into 160 strata, one representative
  each. It now reports the route `normalise` recorded, with the quadrature's
  anchors. Sessions saved
  before this keep the old wording. The DML, cross-fitted, decomposition and
  rolling sentences no longer claim strata, which they cannot see.
- **The manual's screenshots and the numbers quoted beside them are this
  session's again.** All 23 were regenerated in both languages, and every
  caption and passage that quotes the session was checked against the run.
  Many had drifted from it:
  - the segmented trend: slopes +0.0537 and −0.0053 per day, not +0.0792 and
    +0.0028; the SSE down 95.4%, not 91.2%; p 0.005, not 0.001;
  - the model's held-out fit: R² 0.896 and RMSE 8.16, not 0.900 and 8.00;
  - the σ of both decompositions, the normalised monthly means, and the
    multi-scale band's σ;
  - the events: 42 windows, all weekday working hours before the lockdown,
    with a maximum of 2.45, not 7 windows with a maximum of 2.17;
  - the AR(1) acf, the command log's last entries, and the saved session
    script.

  The captions said the decompositions and the rolling windows took 100 and 50
  draws. They now say these averaged the weather deterministically, as they do
  by default. The manual also says why the emission decomposition's
  short-term panel is flat: `emi_noise` is zero when nothing is drawn. The
  SCM, uncertainty, data, transport, polar and print captions were already
  current.
- **The Normalise tab says how the weather was averaged.** Its first line read
  "300 Monte-Carlo samples", the panel's count, even when the run took the
  exact or the quadrature route and drew nothing. It now reads the route the
  result records, for example "the weather averaged over 160 strata and 24
  anchor rows".
- **The Methods paragraph no longer says a meteorological decomposition drew
  its weather** ("each normalisation of 100 draws") when its normalisations
  averaged it exactly or by quadrature. Like the emission decomposition's
  sentence, it names draws only for Monte Carlo or when the draws are kept
  (`return_uncertainty`).

### Added
- **Safe-Rust `method="exact"` analytical normalisation, stratified exact pools,
  weather-only `resample_df` padding, and XGBoost `gbtree` compilation.**
  `normalise(..., method="exact")` routes explicitly through the zero-variance
  Safe-Rust tree marginalisation engine (raising `ConfigError` when an
  incompatible option or unsupported model is requested). A new single-pass
  stratified kernel (`exact_tree_normalise_stratified`) extends exact tree
  integration to `stratify_by=...`; external weather-only `resample_df` pools
  lacking unresampled covariates are automatically padded before matrix
  encoding; and `extract_tree_ensemble` compiles numeric XGBoost `gbtree`
  regressors while honouring early-stopping `best_iteration` truncation.
- **`deweathered_scm(..., deweather_method="exact", fit_period="pre_cutoff")`
  and `compare_scm_estimators`.** `deweathered_scm` now supports zero-MC-error
  exact de-weathering and strictly pre-policy model fitting, imputation, and
  reference pooling (`fit_period="pre_cutoff"`), while `compare_scm_estimators`
  fits multiple SCM backends (with optional pre-cutoff backdating) in a single
  sensitivity table.
- **Probabilistic verification extensions (`diebold_mariano_test`, per-row CRPS,
  autocorrelation-adjusted PIT `n_eff`, and quantile-envelope calibration).**
  Added `diebold_mariano_test` / `DieboldMarianoResult` (Bartlett HAC / HLN
  loss-differential testing), `return_rows=True` per-timestamp CRPS vectors in
  Python and Safe-Rust (`crps_rows_vec`), Andrews Bartlett-HAC effective sample
  size (`n_eff`, `ks_pvalue_eff`, `chisq_pvalue_eff`) in `pit_diagnostics`, and
  optional `pred_quantiles` envelopes in `calibration_curve`.
- **`summarize_attribution`, OLS segment fits & `at_min_segment` flags in
  `detect_trend_breaks`, and `decompose_uncertainty(models_dir=...)`.**
  `summarize_attribution` reports timescale- and coverage-controlled attribution
  shares with an explicit interpretation note; `TrendBreaks` now populates
  `fitted_ols`, `fitted_theil_sen`, `ols_slopes`, `boundary_constrained`, and
  `time_unit` / `at_min_segment` / `ols_slope` summary columns; and
  `decompose_uncertainty` can persist individual ensemble members to
  `models_dir`.
- **Directional resampling-pool and training-support audits in
  `diagnose_normalisation` (plus CLI `--resample-data` / `--train-data` and
  macOS bridge parity).** When an external `resample_df` is supplied,
  `diagnose_normalisation` now audits both target-in-pool (`support_fraction`,
  `extrapolation_rate`) and pool-in-target (`pool_support_fraction`,
  `pool_support_per_col`, `pool_extrapolation_rate`), catching cases where a
  broader external climate pool forces counterfactual extrapolation outside a
  narrower target record. An optional `train_df` (or the `set == "training"`
  split of `df_met` when present) populates `train_support` and scopes support
  warnings against the actual training domain so intentional sub-regime pools
  inside a broader training set do not raise false alarms. `normet diagnose`
  and the macOS bridge `diagnose` method also accept external pool/training
  paths and reuse `df_prep` and saved `resample_data` provenance from
  `NormetRun` archives; `separability_report` renders the new lines in English
  and Chinese.
- **`n_anchors` wherever `n_strata` is taken, and the result says how the
  weather was averaged.** `do_all`, `do_all_unc`, `crossfit_normalise` and
  `dml_normalise` take `n_anchors`; `decompose` takes `normalise_n_anchors`;
  `normet do-all` and `normet normalise` take `--n-anchors`, which the run
  archive keeps. Before, only `normalise` took it, so `n_anchors=0` (the plain
  quadrature) could not be asked of the pipeline. `normalise`'s result carries
  `attrs["normalise_integration"]`: `exact`, `quadrature` with its strata and
  the anchors it used, `monte_carlo` with its draws, or `single_pass`. The
  window and the assistant keep the default: nobody needs to tune it there,
  and the Methods paragraph reports what ran.
- **`detect_trend_breaks(seasonal_period=...)` removes a cycle before the
  search** (also `normet trend-breaks --seasonal-period` and the assistant's
  `trend_breaks(seasonal=...)`). A strong cycle left in hid breaks rather than
  inventing them: it set the block length and swamped a real break's SSE gain.
  With a cycle of three noise SDs, the search found 2% of real slope changes
  and no steps on 10 monthly years, and neither on 3 daily years. With the
  cycle removed it found 55% and 22% (monthly), and 95% and 70% (daily). The
  no-break rate stayed at 0.04-0.05. An integer or `"auto"` takes slot means,
  as `trend()` does. `"annual"` takes three harmonics of 365.25 days, for
  daily records of two years or more. The cycle is fitted jointly with one
  line, the no-break model: raw slot means would turn a trend into a
  staircase. The default (`None`) is the test as before.
- **The window's Trend analysis applies the Seasonal period to the segmented
  fit.** With Segments above 1 the choice was ignored and breaks were searched
  on the cycled series. The cycle is now removed before the search. Under
  `auto` the separated long-term trend, which carries no calendar cycle, is
  searched as it is, as is a record shorter than two cycles.
- **`normalise_ox_invariant` reports NOx "as NO2" in µg m⁻³
  (`NOx_as_NO2_observed`, `NOx_as_NO2_normalised`).** The `NOx_*` columns are
  mass sums, NO + NO2. Titration turns 30 g of NO into 46 g of NO2, so a mass
  sum is not the conserved quantity the method deweathers. It is also not the
  NOx that UK AURN and the EEA publish: those report NO2 + NO × 46/30, which is
  0.53 × NO higher (32-43 µg m⁻³ at a roadside site with 60-80 µg m⁻³ of NO). The new
  columns are the molar total in NO2's mass. The existing columns are
  unchanged, and `ppb` input, where the plain sum is already the molar total,
  gets no new column.
- **Tensor-product spline interactions for the world model
  (`met_interactions="tensor"`, and a candidate of `"auto"`).** The physical
  products exist only for a few column names, and only approximate a
  threshold that needs two variables at once. The new terms are every product
  of one variable's spline-basis column with another's: piecewise-bilinear
  surfaces that need no particular names.

  On a stagnation build-up the hourly error was 3.71 additive, 1.85 with the
  physical products and 0.58 with the tensor terms. On a cold-and-humid
  build-up that no physical product covers, it was 2.75 additive and 0.78
  tensor.

  `"auto"` now scores off, physical and tensor at their own best ridge penalty
  and keeps the best if it beats off by the usual margin. Without an
  interaction it stays off: forced tensor terms would raise the error from
  0.41 to 0.49. `fit_metadata_["met_interactions"]` is now `"off"`,
  `"physical"` or `"tensor"`.

  The products are restricted to the region the data support. Each factor is
  clipped to its training 1-99% range before the multiplication, and products
  that are non-zero on fewer than 5% of rows are dropped. Without the second
  rule one held-out fold of a 120-day record missed by 26 sd. Tensor terms are
  used for gam and linear heads with 2-6 met variables, and they rule out
  per-variable met attribution.
- **Zero-shot `deweather` projects the early rows forwards from the history
  they have (`min_context`, default one week).** #33's backcast head covered
  the first `context_length` rows, 2048 by default, by projecting them on the
  time-reversed record. Reversal turns a response's lags into leads.

  On a series that responds to a 12 h moving average of its driver, rows
  168-1024 scored an RMSE of 9.58 when backcast. Projected forwards from their
  short history they score 2.13, and the rest of the record improves too
  (2.18 to 1.94). With an instantaneous response the forward head matched or
  beat the backcast (5.98 against 6.24).

  Only the first `min_context` rows are now left to `head`.
  `min_context=context_length` restores the former head.
- **The world model adds physical met x met interaction terms where the data
  carry them (`met_interactions="auto"`, the new default).** The met head is
  additive across variables, but a stagnation build-up needs both a low wind
  and a shallow boundary layer, so it is not a sum of single-variable effects.

  On a synthetic record with such a build-up, the hourly error of the
  normalised series reached 4.00 against a truth sd of 5.5. The linear RC
  scored 0.000 and rho_lb 0.048, so the rollout certificate called the split
  reliable.

  `"auto"` adds the physical products (ventilation `ws * blh`, the wind vector,
  `temp * ssrd`) when they cut the out-of-fold unexplained variance by more
  than 0.005. That halves the error (2.00), and without an interaction the
  choice stays off with results unchanged. `fit_metadata_` records the choice
  and the two variances. The CLI's `--met-interactions` flag still forces the
  terms on.

  The rollout certificate now also runs the nonlinear (ExtraTrees) audit,
  reports `latent_rc_nonlinear`, and requires it to be at most 0.05. The
  unmodelled build-up scored 0.08 and 0.23 at the two strengths tested.
- **The regional what-if can take a physically identified regional
  contribution.** A network factor model works on de-weathered anomalies, so
  the level of regional transport is not identified from it. A source-receptor
  inversion does identify it: back-trajectory footprints times fitted regional
  emissions.

  `nm.regional_contribution_from_inversion(inv, site, local_regions=...)`
  turns an `invert_multisite_footprints` result into the site's regional
  contribution, level and fluctuation together. The background is added only
  if asked for. `MultisiteWorldModel.regional_what_if(..., regional_contribution=...)`
  removes it without adding the factor model's anomaly on top, and
  `attrs["removes"]` is `"transport_contribution"`.

  On a synthetic three-site network built from footprints, the true regional
  mean at one site was 3.52. The anomaly-only default removed 0.00, and
  `"network_floor"` removed 8.28, since it folds in background and local
  sources. The inversion removed 3.52, with its counterfactual within 0.01
  RMSE of the true one.
- **Zero-shot `deweather` redraws the weather just before each block as well
  (`burn_in`, default 24 h or `context_length / 4`).** A concentration that
  responds to accumulated weather, such as a stagnation build-up, starts each
  block from the state the real recent weather left, and the estimand needs
  that recent weather counterfactual too. The context now ends `burn_in`
  hours early. Those hours are forecast under the redrawn weather and then
  dropped.

  On a synthetic series that responds to a 12 h moving average of its driver
  (`chronos-3-small`), the hourly RMSE after the head falls from 4.99 to 2.18,
  and the 30-day error's spread from 1.17 to 0.50. With an instantaneous
  response the longer horizon costs about 2% of hourly RMSE.

  `burn_in=0` restores the former behaviour. The docstring also states that a
  backcast head is poorer where the response has memory, because reversal
  turns lags into leads: its RMSE was twice the forward part's there, though
  still below copying the observations.
- **The world model's met response can vary with the season
  (`WorldModelConfig(met_season="auto")`).** An additive latent model writes the
  weather's effect as `g(W)`, but the effect is often seasonal: a shallow winter
  boundary layer traps more than a summer one. A fixed `g(W)` cannot represent
  that, so the fit split the difference between the calendar term and the
  residual. On a two-year synthetic record whose boundary-layer exponent is 50%
  larger in winter, the monthly normalised series was off by 34% of the
  monthly weather effect, and only 80% of the emissions' own seasonality was
  kept.

  The met design now gains `B cos(tau)` and `B sin(tau)` terms, with `tau` the
  annual phase. `"auto"` switches them on when the record spans at least 180
  days and they cut the out-of-fold unexplained variance by more than 0.005;
  `"on"` and `"off"` force the choice. On the same record the error falls to
  13% and the kept seasonality rises to 99%. Where there is no interaction the
  choice stays off, and the fit is unchanged.

  `normalise`, both `decompose` methods, ALE and permutation importance
  integrate the record's weather at each row's own phase. `fit_metadata_`
  records `met_season` and the two variances it was chosen on.
- **The separability audit sees a seasonal met response.**
  `separability_gain["mean_rc_season_latent"]` is the out-of-fold share of
  latent residual variance that met x season products explain beyond met
  alone. The linear RC cannot see such a residual, because the product is
  uncorrelated with met itself: on the record above it scored 0.000 while the
  new score was 0.115. The rollout certificate now also requires this score to
  be at most 0.02, and reports it as `latent_rc_season`.
- **Zero-shot counterfactuals can roll out Monte-Carlo paths.**
  `ChronosEstimator.counterfactual(rollout="paths", n_paths=16)` extends each
  path by a draw from its own predictive law and reads every block's band from
  the mixture over paths. The default `rollout="median"` feeds back the median
  path, so its later bands leave out the earlier blocks' uncertainty.
- **`calibrate_quantiles(tails="separate")`** fits each band edge as a
  one-sided conformal quantile (CQR-style), so a skewed record's two tails each
  get their own coverage. A level the hold-out cannot certify, where
  `ceil((n+1)*level) > n`, is now named in `calibration.warnings` instead of
  being silently capped at the largest error.
- **`MultisiteWorldModel.regional_what_if(regional_level=...)`.** The regional
  component is a zero-mean anomaly, so the what-if removed only the
  *fluctuations* of regional transport, and its difference averaged to zero
  whatever the site's actual regional load. A level can now be supplied: a
  number, a Series, or `"network_floor"`, the urban-increment floor across the
  network. `attrs["removes"]` records which was removed.
- **`SeparableWorldModel.shortfall(Y)`** returns the below-background deficit
  that the latent coordinates cannot hold. Paired `normalise` and
  `counterfactual_rollout` carry it additively, so an hour below background is
  no longer raised to background: `decode(encode(y)) + shortfall(y) == y`.
  `normalise(...).metadata["below_background_fraction"]` reports how many
  hours this affects.
- **Exact world-model mean under `mix_then_warp` for several species.**
  Decoding is linear in the warped coordinates, so the mean needs only
  marginals. `method="auto"` now integrates it exactly, and falls back to
  Monte Carlo only when quantiles are requested.
- **First-principles remedies for bidirectional temperature over-adjustment (Trap 1) and
  covariate measurement-error attenuation (Trap 3) across Python, CLI, MCP, Qt GUI and
  the macOS native app.**
  - `normet.analysis.mediation` adds `normalise_path_conditional` (fits all covariates,
    resamples only pure dispersion variables from the on-manifold conditional distribution
    `P(M_disp | M_dual)`, and reports both Estimand A preserving `T -> E -> Y` and
    structural Estimand B with A2 kNN support diagnostics), `audit_thermal_mediation`
    (Regression Kink Design for HDD/CDD thresholds with physical inverse-ventilation
    nuisance controls, Andrews/Newey–West HAC inference, and optional heating-season
    switch-date RDD), and `normalise_tracer_ratio` (algebraic elimination of physical
    dispersion and BLH EIV via a co-emitted conservative tracer such as CO, traffic NOx,
    or Rn-222).
  - `normet.analysis.eiv` adds `calibrate_met_errors` (external-validation Regression
    Calibration converting classical EIV into zero-attenuation Berkson error with daytime
    vs. nocturnal reliability ratios and out-of-fold RMSE), `simex_deweather`
    (model-agnostic Simulation–Extrapolation supporting additive/multiplicative errors,
    diurnal noise multipliers, multi-reanalysis ensemble spread estimation, and linear,
    quadratic, or Cook–Stefanski rational extrapolants), and `audit_diurnal_eiv`
    (zero-external-data afternoon well-mixed CBL vs. nocturnal SBL trend-drift and
    stability-proxy leakage audit).
  - `add_met_physics_features` gains opt-in nocturnal stability and thermal-emission
    proxies (`include_stability=True`: `nocturnal_cooling_rate`, `diurnal_temp_range`,
    `shear_stability_proxy`, `hdd`, `cdd`; plus optional `upper_temp_col` -> `dtheta_dz`
    and `bulk_richardson`, `net_lw_col` -> `radiative_cooling_flux`, and
    `friction_velocity_col` -> `mechanical_mixing_scale`), leaving default outputs
    bit-identical.
  - Exposed via CLI (`normalise-path`, `normalise-tracer`, `audit-mediation`,
    `calibrate-met`, `simex-deweather`, `audit-eiv`, and extended `met-features`), 6 new
    agent/MCP tools (33 total in `toolset="all"`), Qt GUI (`path_conditional`,
    `tracer_ratio`, `simex_eiv` engines plus File-menu mediation/EIV audits and met
    calibration), and the macOS native app + bridge (`path`, `tracer`, `simex` engines,
    `audit_mediation`, `audit_eiv`, and `calibrate_met`).
- **The print view's tick labels and colour-bar size reach the CLI and
  the app.** `normet figure` gains `--tick-size` and `--tick-rotation`
  (every axis's labels, a bar's included) and `--colorbar-width-mm` /
  `--colorbar-height-mm` (both needed; the bar keeps its edge by the
  panel and is centred along the side, as the dialog's pinned bars do).
  `normet.viz.figstyle.restyle` carries the tick settings and
  `colorbar_size` pins a bar's box; the page keeps the margin it was
  laid out with, so a bar taller than that margin pushes its labels
  over the page's edge — give it a taller `--height-mm`. The app's
  Figure card gains *Ticks* (size, rotation; empty keeps) and width
  and height fields on its *Colour bar* row, kept in the session.
- **The Qt print view's legend, line and colour-bar adjustments
  reach the CLI and the app.** `normet figure` gains `--legend-loc`
  (best, a corner, or as drawn), `--legend-columns`, `--legend-size`,
  `--legend-frame/--no-legend-frame`, `--line-width`, `--marker-size`
  and `--colorbar-loc` (right, left, top, bottom, or as drawn;
  `normet.viz.figstyle.restyle` and `colorbar_side` carry them, the
  bar moved before the layout so the page is laid out around it).
  Data lines only: reference lines and grids keep their stroke, and
  a line drawn without markers takes round ones when the size is
  raised. The app's Figure card gains *Legend* (place, columns, text
  size, frame), *Lines* and *Colour bar* rows, kept in the session.
- **The print layout takes the Qt dialog's remaining switches.**
  `normet figure` gains `--height-mm` (omit for the height the panels
  need) and `--formulas/--no-formulas`; `--title` now draws the
  figure's and the panels' titles — the layout pass had been leaving
  them to the caption even when one was named — and
  `--titles/--no-titles` chooses independently, as the Qt print view's
  Titles switch does. The app's Figure card gains *Height* and
  *Formulas* (SO₄²⁻ or plain), both kept in the session.
- **Figures can letter their panels.** `normet figure --panel-letters
  {a,(a),A,(A)}` letters the panels after the print layout, as the Qt
  print view does; `--panel-start` continues a composite (a figure that
  is panels c and d), `--panel-bold/--panel-plain` and `--panel-size`
  set the weight and size (`--panel-start` takes one letter).
  The app's Figure card gains the same row: an on/off chip, the
  lettering style, bold or plain and the first letter, kept in the
  session.
- **The Data page shows the record itself.** A *The record* card draws
  the chosen variable over the whole table (the Qt data tab's Overview),
  reduced to the points a chart can show; the `series` bridge method now
  takes a `columns` list so only the chosen column is carried.
- **The Data page draws the wind, as the Qt page does.** Its new *Wind*
  card reads the table once and draws the wind rose (percent of rows per
  direction sector, cut into speed classes), the pollution rose (the same
  cut into the chosen value's concentration classes) and the polar plot.
  Both polar surfaces now find the wind the way the Qt window does: under
  `ws`/`wd` and their other names (case ignored), and, where the table
  holds only `u10`/`v10`, by making the speed and the direction the wind
  blows from out of the components. A table with no wind says what to add
  instead of failing the request.
- **Transport maps reach the print panel.** `normet figure --kind
  receptor-grid` redraws a `receptor_grid_*.csv` at a journal's size;
  the spacing, receptor, method and match count come from the JSON
  summary the receptor step now writes beside the table (or from
  `--grid-method`/`--grid-res`/`--receptor-lat`/`--receptor-lon`/
  `--n-matched`), and `--region-file` outlines named source regions.
  `--kind footprints` redraws a source-footprint inversion from its
  region table, reading the contributions, sliding intensities and fit
  statistics beside it (or `--contributions`/`--rolling`/`--r2`/
  `--rmse`). The app's Figure panel offers both kinds when the transport
  pages hold those results, and the receptor map outlines whichever
  region files the transport card names (files no longer on disk are
  skipped).
- **World-model figures reach the print panel.** `normet figure --kind
  world-rollout` redraws a rollout's wide `<species>_actual` block (the
  summary adds the window and the certificate badge, `--species` picks
  one), and `--kind separability-landscape --model ARCHIVE` re-scores the
  shifted-power landscape on the record, marking the archive's selected
  γ (`--gammas`/`--species` optional). The app's Figure panel offers
  both when the World-model page holds the fit and the rollout.
- **Shapley interaction heatmaps.** `shapley-interactions`, `decompose
  --interactions` and `icn-decompose --interactions` now write the
  temporal-σ and signed-mean interaction matrices beside their summary
  (`<stem>_std_matrix.csv`, `<stem>_mean_matrix.csv`, feature-labelled),
  and `normet figure --kind shapley SUMMARY` draws them — `--stat mean`
  for the signed average, `--std-matrix`/`--mean-matrix` to override
  the `feature`-labelled files beside the summary. The app offers the
  kind when both matrices exist and gains a *Matrix* chip to switch.
- **Reports can embed the figures laid out for print.** `normet report
  RUN --extra-image FILE` (repeatable) embeds PNG/JPEG/SVG/GIF/WebP
  files in the HTML report through the new `extra_images` parameter of
  `generate_html`; a PDF or TIFF is skipped with a warning rather than
  breaking the page, and Markdown output refuses the option (it carries
  no image bytes). The app's Report card gains an opt-in *Print figure*
  switch, offered when the last figure's format is displayable, that
  attaches it to the report.
- **Model-check figures reach the print panel.** The app's Figure panel
  now lays out the four model-check results its pages already draw:
  partial-dependence grids (`pdp` and `chronos-pdp`), the
  synthetic-control fit (`scm`, the posterior-band drawing when the
  table carries `synthetic_low`/`synthetic_high`, the three-panel
  dashboard otherwise) and the HonestDiD bounds (`honest-did`). The
  CLI's `figure --kind` gains those four kinds with `--cutoff` (SCM),
  and `--method`/`--ci-level`/`--breakdown-m` (HonestDiD), so a table
  made outside the app re-draws with the same labels. The app records
  the restriction class and level the bounds were fitted with and
  labels the print figure from them, not from dials edited since.
- **Causal fit checks and JEPA anomalies reach the print panel.** The
  app's Figure panel now lays out the event study (`scm-event-study`,
  shading the placebo band the placebo card wrote), the placebo effect
  bands (`scm-placebo`, reading the pivotal `lower`/`upper` columns or
  the older `p2_5`/`p97_5` pair) and the donor-resampling bands
  (`scm-uncertainty`); each marks the cutoff. `--kind jepa-anomalies
  --score FILE --events FILE` draws the record against the innovation
  z-score strip and shades the episodes the JEPA events run found
  (`--value-col` names the observed column, `--threshold` defaults to
  the value the score file recorded). The placebo result's path now
  rides in the session, so `scm-placebo` survives a reopen.
- **The table's own views reach the print panel.** `normet figure --kind
  polar` redraws the Data page's wind-direction × wind-speed statistic
  (`--value-col`/`--wd-col`/`--ws-col`, `--statistic mean|median|p95|max`),
  `--kind roses` pairs the wind rose with the pollution rose (as the
  window's polar view does), and `--kind cycles` lays out the diurnal,
  weekly and seasonal profiles of one or more columns
  (`--columns pm25,no2`, `--cycles hour,weekday,month`; by default the
  cycles the record can show), and `--kind series` redraws one numeric
  column of a record, shading the interval columns a run wrote beside it
  (`--value-col`, `--ci-low`/`--ci-high`) and honouring an optional
  `--resample`. The app offers the table kinds when a table is loaded
  (the cycle kind once the Data page charts a column; series for the
  fitting target), passing the polar card's own column and statistic
  choices.
- **HYSPLIT trajectories expose the full physical model.** The Transport
  page's back-trajectory card now runs several receptors (one `NAME, lat,
  lon` per line, each tagged in the features table), several start
  heights, and any subset of the tdump diagnostics (pressure, rainfall,
  BLH, RH, temperature; none ticked writes no diagnostics). A shared
  *Trajectory physics* card carries one set of Layer-1 dials into
  generation, the feature build, the footprint matrix and the receptor
  grid alike: boundary-layer coupling with its factor and minimum mixing
  depth, the fallback height (switched off it is sent as null), decay,
  wet scavenging and the fixed 0–12 / 12–36 / 36–72 h multi-scale
  horizons. Source-region files combine like the Qt window's table — any
  number of `NAME=path` (or bare path) rows beside the single picker,
  with a single-region file taking its row's name and a multi-region
  file prefixing its feature names with it; the legacy single file keeps
  its unprefixed names, so an old session's tables are unchanged. The
  bridge forwards every dial only when named, preserving the engine's
  defaults for callers that omit them. Settings persist in sessions.
- **Site embedding diagnostics reach every surface.** `normet embed-sites
  INPUT --out DIR` embeds each site's target series with Chronos
  (`nm.embed_multisite`), scores the silhouette against the number of
  groups (`nm.silhouette_curve`) and projects the vectors for the eye
  (`nm.embedding_projection`): `--site-col`/`--value-col`/`--date-col`,
  auto or explicit `--context-length`, `--group-col`, `--k-range`,
  `--metric`, `--projection pca|umap`, `--components`, `--seed`, and an
  optional `--figure`. It writes the vectors, the projection, the curve
  and a JSON summary, and chooses no grouping (memberships are discarded
  before scoring). `normet figure INPUT --kind embedding` re-draws the
  vectors at a journal's print size, reading the run's settings from the
  summary beside them. The app's Network page gains the Site embedding
  diagnostics card over the same pooled table: the dials, the projection
  scatter (grouped when a column is named), the silhouette curve and the
  result paths; results persist in sessions and the vectors CSV appears
  in the Figure panel.
- **White-box Chronos-2 inspection reaches every surface.** `normet
  chronos-pdp INPUT --target T` computes future-only in-context partial
  dependence from the live forecast model (`nm.chronos_pdp`): `--vars`,
  `--grid-points`, `--n-anchors`, `--quantile-range`, `--horizon`,
  `--quantiles`, `--past-only`, and the display's `--model-path` /
  `--context-length` / `--prediction-length` / `--device`.
  `normet chronos-attention INPUT --target T --out DIR` runs one forward
  pass with `output_attentions=True`
  (`nm.chronos_attention_attribution`): `--anchor` (empty takes the last
  horizon rows), `--horizon`, `--layers`, `--past-only` and the same
  display settings; it writes the variable group table, the context-patch
  time table and a JSON summary. The app's PDP page gains two cards over
  the working table: the dependence curves with their quantile band, and
  the attention shares (target self against covariates), the variable
  bars and the context-patch curve. Both results persist in sessions.
  `normet figure attention_groups.csv --kind attention` re-draws the
  two-panel attention figure at a journal's print size, reading the
  `attention_time.csv` lag profile and `attention_summary.json` beside
  the groups table (or `--time`/`--summary`); the app's Figure panel
  offers the attention result once it exists.
- **The world-model benchmark reaches every surface.** `normet
  world-benchmark` runs `normet.world_model.benchmark_world_models` over the
  six synthesised families (or, with `--sweep`, F6's coupling strengths via
  `benchmark_interaction_sweep`) across `--methods` (`raw_linear`,
  `log1p_linear`, `raw_gam`, `log1p_gam`, `separable_wm`, `torch_wm`), at a
  chosen `--n-days` / `--n-samples` / `--noise-sd` / `--seed`. It writes the
  long table (NRMSE, bias, event recovery, weather removed and the
  separability ρ_b reduction, one row per group and method) and a JSON
  summary whose `best` names the lowest-NRMSE method in every group. The
  app's Benchmark page gains a World-model benchmark card: the families or
  the interaction sweep, the method list, the days/samples/noise/seed dials,
  the best-per-group lines and the table preview.
- **Single-receptor source inversion reaches every surface.** `normet
  invert-source MATRIX --series SERIES` regresses an observed series on a
  time × region footprint matrix (`normet footprint-matrix`) with
  `normet.invert_source_footprints`: the ridge penalty is `--alpha auto`
  (blocked CV), one value or a candidate grid, `--signed` relaxes the
  non-negative constraint, `--n-bootstrap`/`--block-length`/`--seed` draw
  the moving-block intervals, and `--window-days`/`--step-days`/
  `--min-window-obs` add the sliding intensities. It writes the region
  table (intensity, interval, mean contribution and transport share), the
  observed/predicted/background contributions, the rolling table and a JSON
  summary. The app's Transport page gains a Source inversion card over the
  built matrix and an observed series: the ridge and non-negative fit, the
  bootstrap and rolling window, an observed-vs-predicted chart with the
  background dashed, R²/RMSE and share tiles, the region table and the
  rolling preview.
- **World-model counterfactual rollouts reach every surface.** `normet
  world-model --model-out ARCHIVE` saves the fitted separable model, and
  `normet world-rollout INPUT --model ARCHIVE --start ... --end ...` rolls one
  window as a what-if through its learnt meteorological action: keep or remove
  the fitted disturbance (`--disturbance-scale`), shift one variable
  (`--shift ws=*1.2`), supply a counterfactual weather table
  (`--scenario`), scale a precursor (`--species-scale`), and draw a
  moving-block bootstrap band (`--n-boot`, `--block-hours`). The output is
  the wide actual / counterfactual / difference block (plus `_p10`/`_p90`)
  with the primary species' mean difference and the separability
  certificate. The app's World model page gains a Counterfactual rollout
  card over the saved archive: the window, an optional scenario CSV, the
  disturbance scale, shift and species-scale fields, the bootstrap and its
  block length, an actual-vs-counterfactual chart with the dashed 10–90 %
  band, the certificate and the table.
- **Staggered adoption reaches every surface.** `normet scm-staggered PANEL
  --treated ... --cutoffs T1=DATE,T2=DATE` fits one synthetic control per
  treated unit, optionally admitting later-treated units as donors while
  still untreated (`--include-not-yet-treated`, `--horizon`), and writes the
  unit/mean/median summary plus the cross-unit permutation event study
  (`--events-out`) from `normet.run_scm_staggered`. The app's SCM page gains
  a Staggered adoption card over the open panel: the treated units and their
  cutoffs, the classic-family engine, the not-yet-treated donor switch and
  horizon, a pooled event-study chart with its permutation band, the pooled
  effect, permutation p-value and median, and the summary table.
- **HonestDiD trend-sensitivity bounds reach every surface.** `normet
  honest-did RESULT --cutoff ... --out ...` runs `normet.honest_did_bounds`
  on a fitted synthetic-control result and writes the sensitivity grid — the
  identified set and the Imbens–Manski robust interval at each departure
  magnitude M — echoing the baseline ATT and both breakdown magnitudes. The
  app's SCM page gains a Trend-sensitivity bounds card over the same fitted
  path: the three Rambachan–Roth restriction classes, the robust CI level,
  an optional horizon and M grid, a chart of the interval band, identified
  set and zero line, and the table for export.
- **The footprint matrix reaches every surface.** `normet footprint-matrix
  --tdumps ... --region-file ... --out ...` turns the HYSPLIT endpoints into
  a time × region weight matrix (`normet.build_footprint_matrix`) with the
  boundary-layer coupling and optional first-order decay/scavenging dials —
  the regressor a source inversion fits. The app's Transport page gains a
  Footprint matrix card over the clustering card's tdump glob and region
  file, showing the release times, the named regions and a table preview.
- **Ragged panels and donor SUTVA checks reach every surface.**
  `normet prepare-panel` coverage-screens donors, resamples onto a regular
  grid and interpolates the small gaps (split at the cutoff), writing the
  densified long panel; `normet scm-screen` drops donors inside a minimum
  distance, beyond a maximum distance or in excluded compass sectors and
  reports each drop reason. The app's SCM page gains a Panel preparation
  card (`normet.prepare_panel`) that can adopt the densified file as the
  fit's panel, and a Donor screen card (`normet.screen_donors`) whose kept
  pool becomes the donor list in one action.
- **Donor ranking and donut-hole sensitivity reach every surface.** The app's
  Donor similarity card can rank units by the deweathered JEPA latent dynamics
  (`normet.jepa_select_donors`) as well as Chronos embeddings — the JEPA
  ranking needs the named meteorological covariates — and a new Donut-hole
  sensitivity card refits the classic SCM family after excluding every donor
  inside each radius, plotting the ATT against radius with
  `scm_donut_sensitivity.csv` beside the table. The same analyses run from the
  CLI as `normet select-donors` (`--method embedding|jepa`, `--met-vars`) and
  `normet scm-donut` (`--radii`, `--lat-col`/`--lon-col`, `--min-donors`),
  over `normet.jepa_select_donors` and `normet.donut_hole_sensitivity`.
- **The Bayesian simplex SCM reaches the CLI and the app.** `normet scm
  --backend bayes` runs `normet.causal.bayesian_scm` with a Dirichlet simplex
  prior and a half-normal noise prior, returns its posterior predictive bands
  beside the mean synthetic path, and quotes the MCMC convergence check
  (r_hat, divergences) beside the file; `--draws` sets the posterior draws.
  The app's SCM estimator picker gains the engine with its draws stepper,
  charts the credible band around the synthetic path, and keeps its refit
  cards (placebo, All units, leave-one-out, uncertainty) off — each would
  re-run the sampler — while the embedding ranking and donor layout still work.
- **Backtest forecasts turn into a reliability curve.** `normet calibration`
  bins a predictions table (as `normet backtest --predictions-out` writes)
  through `normet.calibration_curve`: per bin, the mean prediction against
  the mean outcome, the bias and RMSE, and the observations' 10-90 % spread.
  The app bins the per-anchor table the backtest wrote and draws the curve
  against the perfect-calibration diagonal, with `calibration.csv` beside the
  table as the record.
- **Cross-fitted normalisation is one option away.** `normet do-all
  --cross-fit --cv-folds N` runs `normet.crossfit_normalise`: contiguous
  temporal blocks are each predicted by a model fitted outside them (with an
  embargo buffer on both sides), so short emission events are not absorbed by
  their own fold. The app's Normalise page gains a Cross-fit engine with its
  fold count, and the Methods paragraph describes it.
- **Normalisation can stop when it has converged.** `normet normalise --auto`
  draws in batches and stops when the Monte-Carlo criterion holds
  (`normet.normalise_auto`): by default the 95th percentile of the per-date
  relative standard error stays below 3 % for three checks, and
  `--convergence-metric global`, `--convergence-tol`, `--stability-streak`,
  `--batch-size`, `--max-samples` and `--history-out` tune the rule and record
  its per-check history. The app's Normalise page has the same switch with
  its dials, so the draw count no longer has to be guessed.
- **The app draws accumulated local effects as well as partial dependence.**
  The PDP page's "Curves" choice runs `normet.ale` instead of partial
  dependence; ALE integrates local finite differences within quantile bins,
  so correlated covariates (temperature and boundary-layer height, say) are
  evaluated on-manifold instead of extrapolated. Both tables carry the same
  `pdp_mean`/`pdp_std` columns, so the chart is unchanged. The CLI's
  `normet pdp` gains `--kind {pdp,ale}` and `--bins` (default 20).
- **The app can save the checkpoint and trend the separated long-term series.**
  A "Save checkpoint" row on the Normalise page writes the page's Chronos
  checkpoint -- the built-in weights, or the folder named as the page's
  checkpoint -- into a chosen folder through the new `save_estimator` bridge
  call, sidecar included, so the weights can be archived or reused. The Trend
  and Events pages offer a `long-term` column on an emission decomposition:
  the separated component `date_unix + emi_base`, now computed by
  `normet.long_term_series` and accepted as `--value-col long-term` by
  `normet trend`, `normet trend-breaks` and `normet events`.
- **The macOS app exposes the remaining analysis dials.** The Trend page's
  seed reaches both the straight and segmented fits; the Polar page chooses
  its per-cell mean, median, 95th percentile or maximum; the Network page
  names its pooled table's date, unit and value columns; and the Uncertainty
  page sets the resampled variables (empty keeps every non-calendar
  covariate), seed, core count and its members' JSON settings. The defaults
  leave every engine's own choice, so the existing results are unchanged.
- **The macOS app exposes the synthetic-control inference dials.**
  `normet scm --backend mlscm` gains `--ml-backend flaml|lightgbm` and
  `--model-config` for the AutoML settings, and the app's SCM page sends
  them; the placebo, All Units and uncertainty refits reuse the same settings.
  A time placebo takes the page's minimum pre-period (the engine's default is
  30), the placebo table and chart carry the pivotal-inversion interval from
  `effect_bands_space`/`effect_bands_time` beside the raw placebo quantiles,
  and the conformal check can re-estimate the counterfactual at every
  candidate null instead of holding the fitted weights. Defaults keep the
  existing output.
- **The macOS app exposes the ICN design axes.** `normet deweather --method
  icn` gains `--pairing auto|additive|ratio|log_ratio|rank`,
  `--point-estimate median|quantile_mean` and `--debias/--no-debias`
  (out-of-fold residual debiasing), and the app's ICN controls send them;
  a draw bank re-aggregation refuses the two design axes it cannot change and
  applies the residual corrector. The defaults keep the frozen ICN-v1 output.
- **The macOS app sends the last command-line dials.** A YAML config chosen
  in Settings is passed to every job whose `normet` command reads one (the
  page's own flags still win); the Data page names the working table's
  timestamp column, and the jobs that read that table send `--date-col` when
  it is not `date` (deweather, fine-tune, ICN decomposition, imputation,
  backtest, JEPA events, screening and the lag scan). The chemistry engines
  gain the DML / cross-fit / standard engine picker, a saved model's
  normalisation sends the Model page's draw seed, `--interactions-out` names
  the decomposition's summary file, and the lag scan sends the explicit
  positive `--prewhiten` as well as its off switch.
- **The macOS app exposes the engine dials its panels used to hide.** Every
  option the `normet` commands accept now has a control: the Q/C screen's
  minimum and per-column bounds, the lag scan's AR order, significance and
  reindex step, the imputer's interval levels and calibration, the DML
  engine's control variates, block resampling mode and hours, and seasonal
  cutoff and harmonics, the Ox–NOx / regime pairing folds, cutoff, log
  space, unpaired mode and pair tables, the Chronos window, interval levels
  and raw draw bank, the fine-tune batch size and learning rate, the
  backtest's per-anchor forecast table, the world model's species, method,
  draws and seed, the synthetic-control panel's twelve backends and its
  panel schema (donors, date/unit/outcome columns, covariates, resample
  variables, deweathering stage and transport exposure), the benchmark
  generator's F6 interaction dial, event, trend, noise and seed, the PDP
  variables and grid, the uncertainty ensemble's member count and backend,
  the rolling step's draw count, and the print figure's title, resolution
  and cluster table. The footprint inversion names its panel's date, unit,
  value and region columns and takes its spatial penalty and bootstrap; the
  trajectory clustering takes a site tag, the resampling shape, an explicit
  cluster ceiling and the target table's date column and match tolerance;
  the met-feature step takes a group column, residence time and temperature
  unit; the rolling step takes its parallel core count; the benchmark
  generator takes the record's start date and sampling frequency; and the
  separability check reports a nonlinear bound with its own seed. Event
  detection keeps its own Chronos window and gains
  adaptive conformal inference. Every setting reaches the job's argv,
  survives Save Session, and the Swift request-builder and session tests
  cover them. A saved session also re-reads the results it was showing —
  the imputed series, the screening summary and cleaned copy, the lag
  diagnosis, the air-mass clusters, the backtest coverage, the generated
  benchmark, the SCM series with its inference checks and all-units ATT
  ranking, the trajectory feature table and receptor grid, and the print
  figure — through the same readers a finished job uses, leaving a card empty
  when its file has since been deleted. A Markdown report now records its own path as an HTML one did.
- **The macOS app reads a synthetic-control fit's diagnostics.** When
  `normet scm` finishes, the SCM page now shows the engine's own reading of
  the fit (`normet.scm_diagnostics` through the bridge's `readings` method):
  pre-period points, RMSE, MAE and R², the ATT and cumulative effect,
  post-period RMSE, the number and concentration of weighted donors, the
  treated unit's pre-period mean, and the pre-trend verdict — the same text
  the agent writes, and the numbers the Qt window's Fit Checks tab shows.
  A *Placebo test* card refits the panel as placebos through the bridge's
  `scm_placebo` method — in space, every donor in turn as a pseudo-treated
  unit (`placebo_in_space`); in time, earlier pseudo-cutoffs before the real
  one (`placebo_in_time`, at a chosen spacing) — and charts the true effect
  beside the placebo band's percentiles, with the permutation p-value and
  the number of placebos that ran; a space run also reports Abadie's
  RMSPE-ratio test (`rmspe_ratio_test`: post/pre RMSPE, its rank among
  the placebos and its p-value). An *All units* card runs the Qt window's
  All Units batch (`normet.causal.scm_all` through the bridge's `scm_all`):
  every unit is fitted in turn as if treated, the post-cutoff ATT is ranked
  by size, and the treated unit's pseudo-p and rank are shown over the
  ranked table. Both result tables are written beside the panel
  (`scm_all_att.csv`, `scm_all_units.csv`). Four more cards run the Qt Fit
  Checks tab's checks: the HAC (Newey-West) conformal interval for the ATT
  (`scm_conformal`, read from the fit's effect path), the event study
  (`scm_event_study`: the same path regraphed on event time, pre-period
  below zero and post-period above, as `plot_event_study` draws it), the
  pre-trend slope test at the analyst's significance level
  (`scm_pre_trend`, with the same verdict wording; the diagnostics
  reading quotes it only at the engine default of 0.05),
  leave-one-donor-out
  weight drift (`scm_loo`), donor-resampling uncertainty bands by jackknife
  or bootstrap (`scm_uncertainty`, with the share of post-cutoff points
  whose band excludes zero), and the donor layout by great-circle distance
  and compass bearing when the panel names latitude and longitude columns
  (`scm_spatial`). A *Donor similarity* card ranks every unit by Chronos
  embedding similarity to the treated unit over the pre-period and can
  adopt the top N as the donor pool. Their tables and series are written
  beside the panel, and the section's settings and results survive Save
  Session.
- **The macOS app builds trajectory features and receptor grids.** The
  Transport page now runs the Qt trajectory window's two analysis steps on
  the tdump files its cluster card already names: *Trajectory features*
  (`build_trajectory_features`) writes one row per receptor timestamp with
  distance, path length, inflow bearing, along-path meteorology and
  per-region residence, with the physics column set, a prefix, a
  shortest-path filter and an optional GeoJSON/Shapefile of named source
  regions; *Receptor grid* (`gridded_receptor_model` over
  `read_trajectory_endpoints`) maps the endpoints onto a WCWT/WPSCF lat/lon
  grid matched to a target series, with the cell size and minimum
  trajectory count. Both are bridge methods (`trajectory_features`,
  `receptor_grid`), write their tables beside the inputs, survive Save
  Session, and preview their rows on the page.
- **The macOS app can run HYSPLIT itself.** A *HYSPLIT back-trajectories*
  card on the Transport page covers the Qt trajectory window's Generate
  step: it checks the meteorology folder for the GDAS1 weeks a receptor
  window needs (`hysplit_missing` over `_missing_gdas1_files`, naming the
  missing weeks or saying the names hide their dates), downloads them
  (`gdas1_fetch` over `fetch_gdas1`, with a warn/error choice for weeks the
  archive lacks), and runs `hyts_std` for one receptor over every
  step-hour between two dates (`back_trajectories` over
  `run_back_trajectories`, one subfolder per run site so the timestamp-only
  tdump names cannot overwrite each other). It takes the executable, the
  ARL/GDAS1 folder, a work folder, height, backward hours, workers, a
  shortest-path filter and the shared physics/prefix settings; the feature
  table and tdump count are previewed, written as `hysplit_features.csv`
  in the work folder, and survive Save Session. The Data page's *Join
  trajectory features…* action then merges such a table onto the working
  table (`trajectory_join` over `join_trajectory_features`), each row
  taking the latest trajectory that arrived before it within one release
  interval — the Qt window's "Send to main" — and ticks the added columns
  as predictors.
- **The macOS app downloads air-quality stations.** The Data Studio page now
  runs the Qt Data Studio's search-and-download flow through two bridge
  methods. `station_list` normalises the six UK openair networks, the EEA
  reporting network and OpenAQ to one picker table — site, code, site type,
  pollutants, coverage, coordinates — written under the app's jobs folder;
  it comes from `normet.io.stations`, the Qt-free module the Qt window now
  imports too. `station_fetch` resolves the picked codes off that file and
  downloads each station's hourly series, outer-joining it with the
  station's own coordinates' meteorology — Open-Meteo ERA5 by default or
  Copernicus CDS — then stacks the stations into one `date + pollutants +
  met` panel, exactly as Qt's "Fetch & merge". The card carries the network
  and source picks, the EEA/OpenAQ country, the OpenAQ key, the pollutant
  list, codes, dates (blank takes Qt's three-years-to-three-days default)
  and the meteorology source, previews both tables, and can open the merged
  panel as the working table. The page's settings and both result tables
  survive Save Session.
- **The macOS app draws the events page's score strip.** The bridge's new
  `anomaly_scores` method exposes `normet.anomaly_scores`: it scores the
  same date-indexed, sorted column the events search scored, so a bump on
  the strip and a row in the episodes table are the same stretch of the
  record, and writes the per-timestamp scores beside the app's other
  results. A `threshold` is written as a constant column, so the chart's
  cut-off line travels with the file. The Events page shows the strip under
  the episodes table — the score in the series colour, the threshold
  dashed — for the classical methods; Chronos's conditional surprise is
  not a k-scaled score, so its runs leave the strip out. The strip's path
  survives Save Session and is re-read on restore.
- **The JEPA latent-space SCM is exposed end to end.** `run_scm(...,
  scm_backend="jepa", met_cols=[...])` routes to `jepa_scm` — donors ranked
  by weather-invariant latent similarity before the weights are solved, each
  unit deweather-then-weighted — and returns its
  `observed`/`deweathered`/`synthetic`/`effect` frame. `normet scm --backend
  jepa --covariates …` reaches it from the CLI, refusing a missing or
  misspelt covariate the estimator would otherwise drop silently. The macOS
  SCM page's estimator picker gains `jepa`, its covariates row serves the
  backend, and the Placebo / All units / Uncertainty cards forward the same
  meteorological columns, so each check refits with jepa instead of failing
  on an unknown backend. `met_cols` is required: with none the fit would
  silently become a raw-outcome SCM.
- **The macOS app detects events with the JEPA latent model.** `normet events
  --method jepa --covariates …` fits the action-conditioned latent model of
  the target and its weather and flags the stretches whose innovation
  exceeds k, writing the episodes and a `date/score/threshold` strip beside
  `events.csv` from the same fit. The Events page offers `JEPA` beside the
  classical and Chronos methods, runs it on the working table (the
  normalised series carries no weather), shows the ticked covariates
  read-only and reads the threshold as an innovation z-score. After the job
  the page draws the job's own strip instead of refitting JEPA in the
  bridge, so the strip and the episodes are one scoring pass; its path still
  survives Save Session. Its command refuses a missing or misspelt covariate
  and a record shorter than six patches.
- **The macOS app's Swift package is named `Normet`.** The package, target,
  module and executable are `Normet` (was `NormetNative`), and
  `CFBundleExecutable` matches, so the bundle's binary is
  `Contents/MacOS/Normet`. `native-mac/Normet/` replaces
  `native-mac/NormetNative/`; the build and test scripts, the `@testable
  import Normet` lines and the README follow. No behaviour changes.
- **The macOS app exports what it shows.** *Export Current Result…* (⌘E)
  copies the file behind the current page's result — the normalised series,
  decomposition, events, rolling or PDP table, SCM series, benchmark record
  or scores, screening or imputation output, cluster labels or the report —
  to a chosen path, and *Export the Working Table…* copies the working table
  with the exclusions, attached meteorology and added features applied. Both
  are also ⌘K palette actions.
- **The macOS app lays a finished result out for print.** The Report page's
  *Figure for print* card re-draws the normalised series, the decomposition,
  a gap-imputation chart or an air-mass cluster map through the new
  `normet figure` command at a publisher's print size — Elsevier, Nature,
  Copernicus or ACS — with a width in millimetres (0 takes the guide's
  suggested column) and a PDF, PNG, SVG or TIFF output. The page presets come
  from `normet.viz.figstyle`: `to_print` re-styles the live figure at the
  guide's column width, `preflight` reports every label below its type floor,
  and `save_for_print` writes the file, so the preflight findings appear
  under the button before the vector file is saved. The QA/QC screen, lag
  diagnosis, trajectory clustering and this print figure are also actions in
  the ⌘K command palette.
- **The macOS app de-weathers zero-shot with Chronos.** The Normalise page's
  engine list gains *Chronos zero-shot*: nothing is trained — `normet
  deweather` marginalises the meteorology out through the checkpoint's
  covariate channel, or runs in-context normalisation (ICN, with a level or
  paired estimate, the log transform and the anchor-error gate) with a chosen
  draw count, device and optional saved checkpoint. The Decompose page's
  meteorology method gains a *Chronos ICN* engine that attributes the split
  in context through `normet icn-decompose` — groups, pairwise interactions,
  estimate and diagnostics — again with nothing fitted. Both engines need only
  the table and the ticked meteorological covariates, are saved in the
  session, and the Methods paragraph describes the zero-shot model and the
  call that ran. *Fine-tune* on the same card adapts the checkpoint to the
  record through the new `normet finetune` command (LoRA or full, a step count
  and an output folder) and, when the job finishes, reads the adapted folder
  back as the page's checkpoint.
- **The macOS app saves, reopens and scripts a session.** *Save Session…* (⌘S)
  writes the table's path, every step's settings and the result files on
  screen as JSON; *Open Session…* reads one back and restores the table, the
  settings and the results that still exist, and *Reopen Last Session* reads
  the copy the app keeps after each finished step
  (`~/.normet/last_native_session.json`). A session file decodes missing keys
  to their defaults, so one written by an older app version still opens. On the
  Jobs page, *Save as Script…* writes the job history as a runnable bash
  script — one shlex-quoted `normet` call per finished job in submission
  order, with failed or running ones left commented out — through the bridge's
  `script` method, which reads each job's `job.json` and so survives an app
  restart.
- **The macOS app backtests the checkpoint's quantiles.** Under the Chronos
  controls the Normalise page runs `normet backtest` — the checkpoint rolled
  over the record and scored as a distribution — with a horizon, stride and an
  optional split-conformal calibration on the earlier half. The console's CRPS,
  skill, MAE and PIT KS summary is shown with a chart of the 80 % interval's
  coverage by forecast lead against the nominal level.
- **The macOS app fills a column's gaps with Chronos.** The Data page gains
  *Gap imputation*: choose a numeric column, the roll direction, a longest gap
  to fill, and whether the fill conditions on the ticked meteorology; `normet
  impute` runs as a job, and the page charts the imputed series with its
  interval beside what was observed and counts the rows filled. The working
  table itself is left as it is.
- **The macOS app clusters back-trajectories into air masses.** The Transport
  page gains *Air-mass clusters*: a HYSPLIT tdump file or glob, Ward linkage
  over tangent-plane km or Sirois–Bottenheim directional angles (with the
  optional Rust kernel), an explicit cluster count or the TSV elbow, a
  shortest-path filter, and the working table's target summarised within each
  group. The new `normet cluster-trajectories` command reads the tdumps
  (`read_trajectory_endpoints`), writes `cluster_labels.csv`,
  `cluster_centroids.csv`, `cluster_summary.csv` and `cluster_tsv.csv`, and
  the page charts each cluster's mean path from the receptor back to the air's
  origin beside its share, mean distance, inflow direction and mean height.
- **The macOS app screens the table and reads its lag structure.** The Data
  page adds a *QA/QC screen* — the target's negative and above-maximum
  values, stuck-sensor plateaus, robust IQR outliers and out-of-range
  meteorology, with the below-bound action (NaN, clip, keep or drop), an
  optional group column, a cleaned copy and a count per check (`normet
  screen-aq`) — and a *Lag structure* card: the target's ACF/PACF and, with a
  chosen driver, the pre-whitened cross-correlation with its white-noise band
  and suggested lags (`normet lag`). Both run as jobs and leave the working
  table alone; the cards chart the curves and name the candidate lags.
- **The macOS app shows the data's cycles and spread.** The Data page averages
  a chosen variable by hour of day, weekday and month with the mean's 95 %
  confidence band (the library's `cycle_profiles`/`profile_axes` bins, the Qt
  Data tab's Cycles), and lists every column's count, missing share and spread
  — mean, SD, min, quartiles, median, max — over the rows kept (its
  Statistics). The bridge answers both as arrays (`cycles`, `stats`), so the
  charts draw without a matplotlib round trip.
- **The macOS app attributes a meteorological decomposition the library's way.**
  The Decompose page chooses the attribution (auto, sequential or Shapley),
  names groups (`name=col1,col2;…`; *Suggest groups* puts the recognised
  variables in their physical group — wind, temperature and humidity, boundary
  layer and pressure, sky and rain — and *Each alone* clears them), and computes
  the pairwise Grabisch–Roubens interactions beside the decomposition; the
  summary table and the engine's reading of it appear under the components.
  `normet decompose` takes `--groups`, `--attribution`, `--n-permutations` and
  `--interactions` for this (`--interactions-out` names the summary), and the
  bridge's `readings` handler reads the interactions summary.
- **The macOS app normalises with the chemistry engines.** The Normalise page
  offers the conserved Ox–NOx engine — the O3, NO2 and optional NO columns and
  their unit; Ox = O3 + NO2 is de-weathered and repartitioned by the
  meteorology-marginalised NO2 fraction — and the regime-conditioned engine,
  which de-weathers the target with the de-weathered trajectories of the ticked
  precursors held fixed (`normet normalise-ox`, `normet normalise-regime`).
  `normalise-ox --out` also writes the generic `observed` / `normalised`
  columns beside the species ones, so the result charts and the later steps
  read it like any other result. Both chemistry commands take
  `--model-config` for the backend's search settings, and `normet normalise`
  takes `--n-strata` beside `--method` for the fast track.
- **The macOS app curates the table before any fit.** The Data page carries a
  working table: meteorology is attached by timestamp (left join, many-to-one,
  columns already present are kept), meteorological physics features are added
  (`normet met-features`, optionally with the causal residence-memory
  integrals), and exclusion spans (`a .. b`; a date alone means its whole day;
  `#` comments) are left out of every later step. Applying a change writes a
  copy and every later step reads the copy, so the opened file is untouched.
- **The macOS app validates the model the way the future behaves.** The Model
  page's Walk-forward validation card refits the same model fold by fold on the
  past and tests the block that follows (`normet cv`), and compares its R² with
  the random split's; a gap over 0.1 says the random split flatters the model.
- **The macOS app detects events with four methods.** The Events page chooses
  IQR, isolation forest, STL residual or Chronos weather-conditioned
  detection, with the method's k or alpha, a minimum episode length, and for
  Chronos the covariates and direction (`normet events`).
- **The macOS app scores a normalisation against a known emission.** The
  Benchmark page scores the normalised column of a synthetic record
  (`normet benchmark --evaluate --shuffle-control`): NRMSE, bias, event
  recovery, weather removed, the linear-fidelity bound and the shuffled-weather
  null.
- **The macOS app's trend step is the CLI's, in full.** The Trend page chooses
  the seasonal pairing, the bootstrap replicates and scheme (moving blocks or
  residuals), the replicate slope estimator, the block length and monthly
  aggregation; two or more segments run the new `normet trend-breaks` and list
  where the slope breaks. `normet trend` gains `--bootstrap-scheme` and
  `--aggregate`.
- **The macOS app audits a normalisation before its trend is quoted.** The
  Normalise page's Counterfactual separability card runs `normet diagnose` on a
  run archive: how much weather was removed, whether the meteorology still
  explains what is left, and the residual separability bounds, with warnings.
- **The macOS app reads normalisation at three further scales.** The Rolling
  page chooses the window and step, and a multi-scale card splits the record
  with the same model at fast, meso and slow timescales and names the scale
  that carries the most residual variance.

### Performance
- **Synthetic-control algebra on Apple Accelerate (AMX) from Safe Rust.** The
  optional `normet_rust` extension gains a DGEMM/DGEMV layer
  (`rust/normet-core/src/blas.rs`) that goes through
  `ndarray::linalg::general_mat_mul`; on macOS, `ndarray/blas` plus
  `accelerate-src` send it to Accelerate's `cblas_dgemm`, which runs on the
  AMX matrix coprocessor on Apple Silicon (`matrixmultiply` elsewhere). The
  crate stays `#![forbid(unsafe_code)]`: the only FFI call is inside ndarray.
  A safe Householder + implicit-QL symmetric eigensolver (`symeig.rs`)
  diagonalises the small Gram matrices. Three kernels (`scm.rs`) port numpy
  routines step for step, and `normet.core.rust_accel.blas_backend()` reports
  the backend:
  - `mcnnm_core`: the whole Soft-Impute MC-NNM loop. Singular-value
    soft-thresholding of the `T x N` panel goes through its `N x N` Gram
    matrix (one row-blocked DGEMM, an eigendecomposition, two thin DGEMMs)
    instead of a LAPACK SVD per iteration. The fixed-effect and target sweeps
    are fused. Forming the Gram matrix costs accuracy of order
    `eps * (sigma_max / lam)^2`, so the kernel declines when
    `lam < 1e-3 * sigma_max` and the numpy loop runs instead (the default CV
    grid starts at `1e-3 * sigma_max` of the observed panel).
  - `ridge_loo_augment`: exact LOO alpha selection and augmented-ridge
    predictions for every timestamp (`scm._ridge_augment`). The fits for all
    100 alphas of a block of timestamps come from one stacked DGEMM, with the
    LOO reduction fused into it.
  - `simplex_weights_fista`: FISTA with adaptive restart on the simplex
    (`solve_simplex_weights_fast`, used by `ascm`, `sdid` and SDID conformal
    inference), with the Gram matrix and matrix-vector products on BLAS. The
    projection finds the same threshold through Michelot's support search
    instead of a full sort.
  End to end on a 2-year hourly panel (T = 17,520, 31 units), timed in the
  project environment (numpy 2.4 already on Accelerate, pandas 2.3, M1 Pro
  under a load average of 10-40, minimum of warm repeats):
  `run_scm(scm_backend="mcnnm")` with its default 3-fold x 8-lambda CV
  42.7 s -> 4.6 s (9.3x), `sdid` 1.47 s -> 0.47 s (3.1x), `scm`
  0.46 s -> 0.18 s (2.6x), `ascm` 0.39 s -> 0.19 s (2.0x), and
  `placebo_in_space(scm_backend="scm")` 6.6 s -> 3.6 s (1.9x), where pandas
  reshaping and the scipy simplex solve now dominate. Against a numpy built on
  OpenBLAS the margins are larger (MC-NNM 25x, `scm` 10x), since there the
  products themselves move from OpenBLAS to AMX. Results
  match the numpy paths: MC-NNM fits to 1e-12, FISTA weights to 1e-16, and
  ridge predictions to 1e-10, except at timestamps where two alphas' LOO
  scores tie to about 5e-13 relative and summation order picks the other
  one (1 of 17,520 in the benchmark). Every call site falls back to numpy
  when the extension is absent or declines. Parity tests:
  `tests/test_rust_amx_scm.py`.
- **Footprint inversions solve their resampled ridge problems in one Rust
  batch.** `invert_source_footprints` and `invert_multisite_footprints` used to
  call `scipy.optimize.nnls` on the stacked `[Fc; sqrt(alpha) I; S]` system
  once per CV fold and alpha (65 solves), once per bootstrap replicate (200)
  and once per rolling window. `ridge_batch` (`rust/normet-core/src/ridge.rs`)
  now forms each task's `p x p` normal equations with one DGEMM, solves the
  non-negative problem by Lawson-Hanson on the Gram matrix (Cholesky for
  `non_negative=False`), refines twice against the task's rows, and runs the
  tasks in parallel. With `alpha > 0` the problem is strictly convex, so this
  is the solution scipy finds. A task whose Gram matrix has a condition number
  past `1e10`, or that does not converge, is flagged and solved by scipy
  instead. The bootstrap draws the same block indices from the same RNG
  stream, and the point estimate is still scipy's. On 8,760 hourly rows x 16
  regions, in the same environment: non-negative inversion 1.30 s -> 0.06 s
  (21x), and a 3-site spatially regularised inversion 1.04 s -> 0.10 s
  (10x); 48 rolling windows drop from 0.68 s to 0.05 s. Betas are unchanged
  and bootstrap CIs agree to 4e-13. Tests: `tests/test_rust_transport_ridge.py`.
- **Conformal inference scores its permutations in Rust, and ASCM drops its
  per-fold SVDs.** `conformal_inference` gathered a `(shifts x n_post)` block
  for every null effect; with the default all-`T` circular shifts that was 19
  million reads per `tau` on a year of hourly data. `perm_stats`
  (`perm.rs`) reads each shift's window in place across the cores, with the
  same finite-entry rule and the same `q = 1, 2` fast paths as
  `_stat_values_2d`. `scm_ascm` now computes
  `delta(lam) = (Xc Xc^T + lam I)^{-1} Xc b`, identical to its
  `U diag(s / (s^2 + lam)) V^T b` for `lam > 0`, from one eigendecomposition of
  the shorter-side Gram matrix (`gram_eigh`) for the whole lambda grid, in
  place of an SVD of the pre-period design per CV fold. It keeps the SVD when
  some `lam < 1e-8 * s_max^2`. A year of hourly data (21 units, all 8,760
  shifts), same environment: `conformal_inference(scm_backend="sdid")`
  5.7 s -> 0.96 s (5.9x) and `scm_backend="ascm"` 17.6 s -> 2.6 s (6.7x).
  P-values match exactly, and ASCM fits agree to 5e-11.
- **Every SCM backend pivots its panel without `pivot_table`.**
  `pivot_panel` (behind `_parse_and_pivot`, so every backend, placebo,
  conformal refit and staggered fit) reshaped the long panel through
  `pivot_table(aggfunc="mean")`, a groupby and an unstack. `_pivot_mean_fast`
  builds the same frame, bit for bit, from `pd.factorize(sort=True)` codes
  (the factorisation groupby uses) and one scatter. It drops NaN values and
  keys the way `dropna=True` does, infers object key levels as unstack does,
  and maps `-0.0` to `0.0` as the group mean's zero-initialised sum does.
  It falls back to `pivot_table` for repeated (date, unit) cells (pandas
  averages those with Kahan summation), categorical keys and nullable
  values. `_parse_and_pivot` also skips `to_datetime` on columns that are
  already datetime, and `pivot_panel` no longer copies a frame it does not
  modify. On 31 units x 17,520 hours: 69 ms -> 34 ms per pivot on pandas 2.3
  (object string keys), 132 ms -> 49 ms on pandas 3.0. Bitwise tests against
  `pivot_table` on both versions: `tests/test_fast_pivot.py`.
- **Internal Theil-Sen slopes use the Rust kernel.** `theil_sen()` keeps its
  explicit `backend="python"` default, but the slopes normet takes for itself
  (`_safe_theil_sen_per_year` behind `simex_deweather` and the mediation and
  thermal audits, and `detect_trend_breaks`'s segments) now run through the
  `normet_rust` order-statistic kernel when it loads, as `trend()` already did.
  The kernel returns the same bits as scipy below the large-n switch and as
  `_theil_sen_large` above it. On an hourly year a slope takes 67 ms instead of
  395 ms, so `simex_deweather` drops from 31.7 s to 10.4 s with identical
  results.
- **Coalition decompositions evaluate all their masks in one kernel call.**
  `exact_tree_normalise_multi` (behind `decom_emi`) called the single-mask
  kernel once per mask. It now marginalises each tree once per distinct
  restriction of the masks to the features that tree splits on, evaluates each
  collapsed tree once per row, and adds the value to every mask that shares it.
  The additions keep the single-mask order, so the output is bit-identical.
  `decom_met` and `shapley_interactions` prefetch the coalitions they will visit
  (the nested prefixes for sequential attribution, all `2**k` subsets for exact
  Shapley) through it, in four progress-reporting batches for large plans.
  `shapley_interactions` on a year of hourly data with 8 meteorological
  players drops from 62.9 s to 10.5 s (6x), with every output frame
  bit-identical.
- **`ml_predict` predicts LightGBM ensembles with the Rust tree kernel.** For
  2,000+ rows, a model whose extracted ensemble sums leaf values as LightGBM
  does (gbdt, dart) is evaluated by `batch_tree_predict`. Each call first checks
  a probe of rows (the first 128 and up to 128 with missing values) against the
  model's own `predict` and falls back on any difference. `permutation_importance`
  9.3 s -> 4.0 s, `ale` 4.4 s -> 1.5 s, and a 52,560-row predict
  0.96 s -> 0.55 s, all with identical output.

### Changed
- **The window offers a Samples box only where its step draws the weather.**
  Under the default method a trained model's normalisation averages the
  weather exactly or over strata, and so do its decompositions, rolling
  windows and multi-scale runs. Their Samples boxes changed nothing, yet read
  as if raising them bought precision. Now:
  - Normalise greys Samples (with a tooltip saying why) unless Method is `mc`,
    control variates or block resampling are on, the engine is another one,
    or the model is Chronos.
  - Decompose shows Samples only on Chronos's standard engine, the one
    decomposition that draws.
  - Rolling and Multi-scale no longer show it.

  These steps no longer pass the hidden values, so the command log and the
  saved scripts stop showing an `n_samples` nothing used. Saved sessions,
  configs and scripts that carry one still restore it. The *Formal Shapley
  preset* no longer sets 10 draws its coalitions never took, and its tooltip
  says they are averaged deterministically.
- **`ml_predict` refuses `newdata` that lacks a model feature
  (`strict_features=True` is now the default, also in `ml_predict_dask`).** It used
  to log a warning and pass the other columns on. The LightGBM wrapper then
  reindexed to its features and read the absent column as 0 in every row, unless
  the model was trained with `native_nan`. On synthetic hourly data (noise SD 3)
  dropping wind speed moved the mean prediction by +16, temperature by -8 and
  hour by -6. FLAML raised a bare `KeyError`. The `DataError` now names the
  missing and the expected columns. `strict_features=False` keeps the old
  behaviour, with a warning that says what those predictions are.
- **`build_footprint_matrix` and physics trajectory features add the footprint
  outside every region** (`other`, or `traj_footprint_other` and its horizon
  bands). Emissions from the rest of the domain still reach the receptor. Their
  footprint scales with 1/BLH like the regions' footprints, so leaving it out
  biased every region's inverted flux and folded the rest of the domain into the
  intercept. In a test it took the background from 5 to 23 and pushed region
  betas up 10-18%, with bootstrap intervals that excluded the truth.
  `invert_source_footprints` and `invert_multisite_footprints` take the column
  like any other region. Pass `remainder=None` to keep the old columns, which is
  right only when the regions cover every endpoint. Overlapping regions now warn
  here as well.
- **`pre_trend_test` gives an `sdid` fit a note, not a parallel-trends
  verdict.** `sdid` does not assume a flat pre-period gap. Its unit weights
  are shrunk towards uniform, and its level is set by time weights on the
  periods whose donor outcomes match the post period's, so a gap that
  wanders through the early pre period does not bias it.
  - On AR(0.7) null panels 0.25 of `sdid` fits had a significant slope, and
    they had no larger ATT error: mean squared 0.32 against 0.38 unflagged.
    The slope carried forward explained none of it (R² 0.00).
  - Testing only the stretch the time weights cover did no better: 0.41
    against 0.36.
  - `sdid`'s own placebo in time read the error's size. With the cutoff moved
    `n_post` periods earlier, the fake-ATT RMSE was 0.67 against the ATT's
    0.60. On the bundled NO2 panel's placebo sites it was 1.43-1.94 against
    1.51-1.90, where the sites with the largest fake effects had 1.4-2.5
    times the mean squared error of the rest.
  - An `sdid` result (recognised by its `time_weights`, or `backend="sdid"`)
    keeps the slope, p-value and drift, with a verdict reading "note: sdid
    does not assume a flat pre-period gap ... judge sdid by Placebo in time".
    `scm_diagnostics` now passes the whole result, so the note reaches the
    SCM Studio. The native bridge forwards a `backend` field.
- **`honest_did_bounds` takes the ATT's error from both periods, with t
  critical values.** Its standard error was Newey-West on the post-period
  mean alone, with normal critical values. That is the construction
  `conformal_effect_interval` dropped for covering 0.59-0.68: it misses the
  pre-period level error that every post-period effect inherits, and its
  bandwidth under-reads persistent noise. The default now uses
  `conformal_effect_interval`'s error:
  - the post-period noise and the pre-period level error, each from its
    equal-weighted cosine long-run variance;
  - held-out pre-period effects where the result has them;
  - Welch-Satterthwaite degrees of freedom, with the Imbens-Manski critical
    values taken from `t_dof`.
  - Under `smoothness`, which carries the pre-period line forward, the error
    also adds that slope's low-frequency error times the distance carried.
  - At `M = 0` the bound is now exactly `conformal_effect_interval`'s
    interval. Coverage of the truth on null panels, old -> new:
    - AR(0.7) factor panels (100), relative magnitude: `scm` 0.58 -> 0.83,
      `ascm` 0.65 -> 0.80, `sdid` 0.40 -> 0.73;
    - the same panels, smoothness: `scm` 0.53 -> 0.88, `ascm` 0.58 -> 0.88,
      `sdid` 0.36 -> 0.73;
    - the bundled NO2 panel, each site a placebo unit under `scm`: 0.39 ->
      0.85 deweathered and 0.62 -> 0.92 observed.
  - The rest of the shortfall from 0.95 is the donor weights' own error,
    which only a refit of the panel sees (`conformal_inference`,
    `uncertainty_bands`).
  - A given `se` keeps normal critical values. `maxlags` (CLI `--maxlags`)
    asks for the former Newey-West error with that many lags.
- **`pre_trend_test` allows for autocorrelated residuals
  (`se_type="lowfreq"`, the new default).** The gap between a unit and its
  synthetic persists from one period to the next, and the classical slope
  standard error treats it as independent. On trend-free AR(1) gaps of 27
  points, a 5 % test called a trend 0.25 of the time at phi = 0.5, 0.41 at
  0.7 and 0.63 at 0.9; Newey-West (`se_type="hac"`) 0.21, 0.32 and 0.52. The
  SCM Studio shows that verdict in red ("significant pre-trend").
  - The slope's standard error is now read off the residuals' projections on
    `q = floor(0.4 n^(2/3))` cosines orthogonalised against the constant and
    the trend, and the t statistic is referred to `t_q` (Mueller & Watson
    2008; Lazarus, Lewis, Stock & Watson 2018). Its size on 27 points was
    0.072, 0.086 and 0.19 at phi = 0.5, 0.7 and 0.9; on 365 points 0.055,
    0.064 and 0.117. `normet.core.hac.low_frequency_slope` computes it, and
    `PreTrend.dof` records `q`.
  - Its power against a drift of one residual standard deviation across 27
    points was 0.15 at phi = 0.7. Part of OLS's 0.53 there is its false
    alarms; 27 persistent points cannot tell a gentle trend from persistence.
  - On fitted synthetic controls the false alarms fell from 0.27 to 0.00 for
    `scm`, 0.08 to 0.00 for `ascm` and 0.63 to 0.28 for `sdid` on AR(0.7)
    null panels. On the bundled NO2 panel, with each site a placebo unit,
    `sdid` went from 0.17-0.27 to 0.03-0.08 and `scm` from 0.06-0.12 to
    0.04-0.08.
  - An equal-weighted cosine estimate of the slope score's long-run variance
    was tried first. It rejected 0.11 of white-noise series of 27 points.
  - The drift ratio is tested the same way. That is the RMS gap of the pre
    period's last third over its first two thirds. The verdict's "fit
    deteriorates toward the cutoff" caution needed a ratio above 1.25, which
    flagged 0.22 of trend-free white-noise gaps of 27 points and 0.27 at
    phi = 0.7. The ratio is now compared with its distribution in 500 AR(1)
    series as persistent as the gap. The lag-1 autocorrelation is
    Kendall-corrected and the seed fixed. The caution needs `p_drift < alpha`,
    and `PreTrend.p_drift` carries it. It flagged 0.03-0.05 at every length
    and persistence tried. Against a last third 1.5 times as variable, it
    caught 0.23 of 27-point gaps at phi = 0.7 and 0.93 of 365-point ones. The
    fixed ratio caught 0.64 and 0.91, much of it false alarms.
  - MY1's pre-trend line in the ULEZ design goes from "caution: the
    pre-period fit deteriorates toward the cutoff (p=0.524, drift=1.40)" to
    "ok: no significant pre-trend (p=0.758, drift=1.40)".
- **`ascm` de-means by default (`demean=True`).** Each unit's pre-period path
  is taken about its own mean, and the treated unit's level is carried as an
  intercept, the de-meaned ASCM of Ben-Michael, Feller and Rothstein (2021).
  Simplex weights alone cannot reach a treated unit whose level lies outside
  the donors', and the raw fit's estimate moved when a constant was added to
  the treated unit; the de-meaned one does not. `demean=False` keeps the raw
  fit.
  - Placebo backtest on the bundled monthly NO2 panel (each non-London site
    treated in turn, 2019-04 cutoff, true effect zero). ATT RMSE:
    - as observed: 1.84 -> 1.67 deweathered, 1.82 -> 1.85 observed, and
      1.77 -> 1.54 with 39 pre-period months;
    - with 20 ug/m3 added to the treated unit: 2.79 -> 1.67, 2.99 -> 1.85
      and 2.60 -> 1.54, all beyond noise;
    - scaled by 1.5 or 2, as MY1 is to a typical traffic site: lower on 5 of
      6 designs, beyond noise with 39 pre-period months (3.05 -> 2.53 and
      4.04 -> 3.49).
  - It was never worse beyond noise. On synthetic factor panels the error
    fell where the treated unit's level or loadings lay outside the donors'
    range (0.84 -> 0.47, 2.34 -> 1.55) and held inside it (0.48 -> 0.47).
  - `conformal_inference`, whose default backend is `ascm`, rejected the
    truth at 0.050 and covered 0.950 on 60 null factor panels (raw 0.033 and
    0.967), at the same width. With the treated unit's level above every
    donor's, the raw interval had been 2.6 times as wide.
  - In the ULEZ design, `ascm`'s ATT for MY1 moves from -12.46 to
    -21.25 ug/m3, and its pre-period R² from -0.58 to 0.13.
  - The same option was tried on the `scm` backend and left out. Its
    cross-sectional ridge already learns how a unit's level carries forward;
    NO2 falls in proportion to its level, and forcing that coefficient to 1
    raised the ordinary placebo error on all three designs (beyond noise with
    39 pre-period months).
- **The `scm` backend predicts its pre period from held-out blocks
  (`pre_fit="held_out"`, the new default), with a ridge grid scaled to the
  data.** At each period a ridge regression across the donors predicts the
  outcome from their pre-period path. A pre-period period's own value was one
  of those features, and with more donors than pre-period rows the ridge
  copied it. On the bundled monthly NO2 panel (about 100 donors, 27
  pre-period months) the pre-period RMSE was 0.002-0.006 ug/m3 against 1.9-3.0
  after the cutoff. Every check that reads the pre-period fit passed
  whatever the fit: noise unrelated to the donors fitted the ULEZ design with
  R² 1.00 from 53 donors. Those checks are `pre_r2`, the shuffled-series
  check, RMSPE ratios and `pre_trend_test`.
  - Each block of the pre period, about a quarter of the post period long, is
    now predicted from the other blocks' columns, as the post period is
    predicted from columns it is not among. `pre_fit="in_sample"` predicts every
    period from all pre-period columns; with `alphas` from 0.1 to 10 it is the
    former fit. `conformal_inference` refits `scm` in sample: its test needs a
    fit that treats every period alike.
  - The default `alphas` is `s_max**2 * geomspace(1e-3, 1e2, 26)`, where
    `s_max` is the largest singular value of the centred donor features. The
    former grid of 0.1 to 10 was in outcome units: it sat at its floor before
    the cutoff and mostly at its ceiling after it. The new grid makes the fit
    scale-equivariant.
  - The grid's floor is `ascm`'s. The penalty is chosen at each period by the
    donors' leave-one-out error, which measures interpolation, and the
    treated unit is then often predicted by extrapolation. On a floor of
    `1e-6 * s_max**2` (near least squares), 13 % of the rows predicted out
    of sample took the floor on the deweathered design. MY1, which is above
    every donor, overshot by 35 ug/m3 in one held-out block. The raised floor
    took that to 13. It lowered the placebo ATT RMSE on all three designs
    below, and changed nothing on synthetic factor panels. Three other rules
    did no better: one penalty for the whole fit, a one-SE rule, and a
    penalty chosen by the treated unit's held-out error.
  - Placebo backtest on that panel, each non-London site in turn treated with
    a 2019-04 cutoff (true effect zero; 78-102 sites per design). ATT RMSE:
    1.94 -> 1.75 on deweathered NO2, 2.31 -> 1.66 on observed NO2 (the only
    change beyond noise) and 1.61 -> 1.58 with 39 pre-period months. The
    pre-period RMSE went to 0.6-1.5 (0.4-0.7 in sample on the new grid). Most
    of the ATT's change comes from the grid; the blocks make the pre-period
    fit a check.
  - Noise in MY1's place on the ULEZ design fits with a median R² of -0.22
    from 5 donors, -0.10 from 20 and -0.07 from 53 (10 draws each). The
    former fit gave 0.08, 0.77 and 1.00.
  - Blocks as long as the post period were tried first. Two blocks split the
    pre period in halves, each with its own ridge fit and its own level, and
    `pre_trend_test` read the step as a trend. It did so on 16 % of clean toy
    panels (3 % in sample) and 48 % of AR(0.7) daily panels (25 %). With a
    quarter of the post period the rates were 8 % and 27 %, and 7 % with HAC
    errors (5 % in sample). Shorter blocks let a block's neighbours carry its
    slow error: with AR(0.95) noise the pre-period RMSE was 0.93 against 1.23
    after the cutoff (1.05 with the longer blocks, 0.81 in sample). The ATT
    did not change with the block length.
  - MY1 in the ULEZ design lies above every donor, and the honest fit shows
    it. Pre-period R² was 0.999 and is now -0.01. The ATT was -18.14 ug/m3,
    the paper's figure, and is now -12.37. Notebook 03 prints both.
- **`mlscm` fits a linear donor base and trains its learner on what the base
  leaves (`base="simplex"`, the new default).** A tree learner cannot
  extrapolate: where the donors leave the range they held before the cutoff,
  its prediction stays flat. The base, an intercept plus simplex donor weights
  as in synthetic control, carries the donors' common path there, and the
  learner adds the departures from it. `base=None` trains the learner on the
  treated unit's outcome itself, as before.
  - ATT RMSE on null panels (60 each): on linear panels `scm` 0.30, learner
    alone 0.63, with the base 0.31; where the treated unit is a strongly
    nonlinear function of a donor combination, `scm` 1.08, learner alone 0.37,
    with the base 0.55. Neither wins everywhere, and held-out pre-period error
    (by blocks or forward chaining) picked the base on 78-82 % of the
    nonlinear panels too, so it cannot choose. The base is the default because
    its worst case is smaller. On 100 linear panels it took the ATT's RMSE
    from 0.57 to 0.30.
  - The held-out effects of `pre_holdout=True` refit base and learner without
    each block. Their RMSE was 1.17, against 1.16 after the cutoff and 0.63
    in sample. `conformal_effect_interval` with them covered 0.88 (0.80 with
    the in-sample effects); the bands covered 0.944 pointwise and 0.967 for
    the ATT by jackknife (60 panels), 0.933 for the ATT by bootstrap
    (B = 40). `conformal_inference`'s
    test rejected a true null at 0.05 with either base (120 panels).
- **`conformal_inference` calibrates its p-values to the residuals' persistence.**
  The circular permutation test is exact for circularly stationary residuals.
  On persistent ones over a short record it rejects a true null too often: for
  AR(1) noise on 365 periods with 91 after the cutoff, 0.073 at phi = 0.95 and
  0.097 at phi = 0.98, against 0.052 at phi = 0.7 (10,000 series each).
  - With `calibrate=True` (the default), an AR(p) sieve (p by BIC) is fitted
    to the residuals refitted at the point estimate. `n_calib` series (1000)
    are simulated from it with the residuals' gaps, and each p-value becomes
    the share of their circular p-values at or below it: a calibrated
    bootstrap (Beran 1988). The interval and `p_value` use it. It costs no
    refit. The circular test is valid as the record grows, so the calibration
    fades out there.
  - The result adds `p_value_raw`, `calibration` (the AR coefficients and
    `level`, the raw p-value at which the test now rejects) and a
    `p_value_raw` column in `grid`. Circular permutations only. With `n_perm`
    below the number of periods, each batch of simulated series draws its own
    random subset of shifts, as the test's validity rests on the subset being
    random.
  - Coverage on null panels (300 per setting), raw -> calibrated: at
    phi = 0.95 on 365 periods `ascm` 0.920 -> 0.943 and `sdid` 0.933 -> 0.950,
    with intervals 3-4 % wider; at phi = 0.7 on 730 periods `ascm` 0.960 ->
    0.963, `sdid` 0.950 -> 0.953, `scm` 0.970 and `mcnnm` 0.953 (0.973 and
    0.957 raw), with widths about 1.5 % larger.
  - Prewhitening the residuals was tried and dropped. Its AR estimate is
    biased low on short records, so it corrected only part of the size
    (0.121 -> 0.077 at phi = 0.98 on 200 periods) and cost 20-30 % of power
    everywhere.
- **`uncertainty_bands` takes the ATT's level term from held-out pre-period
  effects on every standard backend.** The ATT interval adds the refits'
  spread to two noise parts, the post-period noise and the level calibration.
  The level part came from the in-sample pre-period residuals. An in-sample
  fit absorbs the persistent part of the error, the weights' error times the
  donors' drift, and the jackknife misses it where the weights are sparse:
  dropping a donor whose weight is zero changes nothing.
  - On `scm`, `ascm`, `sdid`, `abadie`, `did` and `robust`, each block of the
    treated unit's pre-period record, about as long as the post period, is
    dropped and the backend refitted without it. The refit predicts the block
    as it predicts the post period, and those effects set the level term. The
    cost is one refit per block, about `n_pre / n_post` blocks.
    `pre_holdout=False` skips them; it no longer reaches the backend except on
    `mcnnm` and `mlscm`, which hold out natively.
  - Jackknife ATT coverage on null panels (200 per backend, 60 for `abadie`),
    before -> after: `scm` 0.925 -> 0.945, `ascm` 0.94 -> 0.965, `sdid`
    0.95 -> 0.96, `robust` 0.92 -> 0.94, `abadie` 0.933 -> 0.967, `did`
    0.77 -> 0.84 (its parallel trends do not hold there). By bootstrap
    (B = 60, 100 panels): 0.94 / 0.93 / 0.97 on `scm` / `ascm` / `sdid`.
  - The pointwise bands of these backends are unchanged. Their refits'
    spread follows the error over time, which a flat held-out term would
    lose: on `abadie`, held-out effects alone covered 0.935 pointwise,
    against 0.961.
  - `treated` carries the held-out effects as `effect_holdout`. Passed to
    `conformal_effect_interval`, they raised its coverage from 0.86 / 0.855 /
    0.80 to 0.895 / 0.87 / 0.82 on `scm` / `ascm` / `sdid`.
  - Held-out blocks are now near-equal, at least two, with no short tail
    (548 pre-period rows over a 182-row post period: 183 / 183 / 182, not
    182 / 182 / 182 / 2). `mcnnm` and `mlscm` use the same split.
- **`mlscm` takes its out-of-sample error from held-out pre-period effects, and
  held-out bands add no refit spread.** `mlscm` trains its learner on the
  treated unit's pre-period outcomes and fits them closely. On null panels the
  in-sample pre-period RMSE was 0.40 (0.04-0.65), against 1.27 after the
  cutoff, so its in-sample residuals understated the error variance about
  tenfold.
  - `mlscm(pre_holdout=True)` adds an `effect_holdout` column, as
    `scm_mcnnm(pre_holdout=True)` does. Each pre-period block, as long as the
    post period, is predicted by a model trained without it. Its RMSE was 1.51,
    a slight overstatement.
  - `uncertainty_bands` asks for it on `mlscm` as on `mcnnm`, for the base fit
    only. A `pre_holdout` passed in no longer reaches the refits, which do not
    use it.
  - Held-out errors are out of sample, as the post period's are, so they hold
    the fit's own error at a new time as well as the treated unit's shock. The
    pointwise half-width is now that term alone. Adding the refits' spread
    counted the fit's error twice: on `mlscm` the bands covered 0.98 and were
    30 % wider than needed. Pointwise coverage is now 0.95 on `mlscm` (0.92
    before, by jackknife; 60 panels) and 0.97 on `mcnnm` (120 panels), by
    either method. The ATT keeps the refits' spread, which the held-out term
    does not replace. On `mlscm` it covered 0.98 by jackknife and 0.92 by
    bootstrap.
  - `conformal_effect_interval` on `mlscm` results with `effect_holdout`
    covered 0.90, against 0.76 (100 panels).
  - `mlscm` has a docstring with the Notes its warning points to.
- **`mcnnm` bands take the out-of-sample error from held-out pre-period
  effects.** MC-NNM fits the treated unit's observed pre-period cells through
  its low-rank term. On null panels the in-sample pre-period RMSE was 0.71,
  against 1.12 after the cutoff; the other backends sit at a ratio of
  0.99-1.15. So the bands' out-of-sample term, the pre-period residual mean
  square with an `n / (n - k)` correction, was about 2.4 times too small in
  variance, and the jackknife bands covered 0.82 of the post-cutoff points.
  - `scm_mcnnm(pre_holdout=True)` adds an `effect_holdout` column. It holds the
    treated unit's pre-period effects, each predicted at the fitted `lam` with
    its block hidden; a block is as long as the post period.
  - `uncertainty_bands` asks for it on `mcnnm` and takes the out-of-sample term
    from it, with no degrees-of-freedom correction. Pointwise coverage is now
    0.97 by jackknife and 0.97 by bootstrap (60 panels).
  - `conformal_effect_interval` uses `effect_holdout` for its pre-period part
    when the frame has one.
  - On `mcnnm` the ATT error is mostly a persistent prediction error: the
    loadings' error times the factors over the post period. It was 0.22 in
    variance, against 0.07 for the noise terms. Bootstrap subsets of the donors
    move the loadings enough to see it, and the ATT interval covers 0.97. The
    jackknife barely moves them, and its interval rose only from 0.68 to 0.78.
    The docstring sends `mcnnm`'s ATT to the bootstrap or to
    `conformal_inference` (0.96).
- **`conformal_inference` on `mcnnm` refits MC-NNM's model as gsynth does, and
  reports the hull of the accepted set.**
  - **Refit.** Each refit called `scm_mcnnm`, which chose `lam` again by CV.
    With the treated path observed, the CV `lam` sat below every singular
    value of the noise. The treated column's residual was then `lam * (U V')`,
    a shrinkage remnant, not the unit's noise. In-sample it was 0.55 of the
    noise, and the test rejected a true null at a rate of 0.093. The refit is
    now MC-NNM's model, two-way fixed effects plus a low-rank term, fitted as
    in gsynth (Xu 2017). The donors' time effect and leading factors are
    estimated from the donors alone, with the rank cut at the noise floor
    (Gavish & Donoho 2014), and the treated path is regressed on them. On
    null panels (300 per setting) it covers 0.95-0.96 at phi = 0.3 / 0.7 /
    0.9, with intervals as wide as `scm`'s and `sdid`'s. A rank-k refit of the
    whole panel was rejected: the treated column turns a factor towards any
    shift imposed on it, and its intervals were 9-19 noise standard
    deviations wide on persistent or short panels. Leaving out the donors'
    time effect was rejected too, at 0.095 at phi = 0.3. New helpers
    `causal.variants._lowrank_fe_fit` and `_donor_factor_basis`. Missing
    donor cells are filled by hard impute at the noise-floor rank.
  - **Interval.** The interval is the hull of the accepted set. Before, it was
    the run of accepted grid points that held the point estimate, so a gap
    could cut off a value the test accepted. Gaps come from p-values stepping
    around alpha near the edges. `ci_connected` still flags them.
  - **Other backends.** `robust` (0.037), `mlscm` (0.05, 60 panels) and
    `abadie` (0.048, 400 panels) reject at about the nominal rate. `did` rejects at
    0.11 on panels whose units load differently on common factors, because its
    model assumes parallel trends. The docstring says so.
- **`conformal_inference` on `sdid` refits without sdid's ridge, and its
  interval always holds an unrejected null.**
  - **Refit.** The `sdid` refit was the intercept-plus-simplex fit under sdid's
    ridge `T * zeta_omega**2`. That ridge grows with the record as the
    residual sum does, so the refit never reached the donor combination. It
    left part of the factor path in the residuals that the test permutes.
    On null panels with AR(1) noise and persistent factors (300 per setting),
    the nominal 95 % interval covered 0.89 / 0.91 / 0.93 at phi = 0.3 / 0.7 /
    0.9. Refitted without the ridge it covers 0.93 / 0.95 / 0.96, and it is
    29 % / 7 % narrower at phi = 0.3 / 0.7 (6 % wider at phi = 0.9).
    `zeta_omega` and `zeta_lambda` still shape the point estimate. `scm` and
    `ascm` cover 0.97 and 0.96 on the same panels.
  - **Interval.** The tested `null_effect` is now a grid point whenever it
    lies inside the grid, so the interval holds it exactly when `p_value`
    does not reject it. Before, a near-exact fit could accept a set narrower
    than the grid step, and the interval collapsed onto a grid point that
    excluded the null even with `p_value` 0.51.
- **SCM bands count the treated unit's own shock, and there is an ATT interval
  that covers.** The setting is null panels with AR(1) noise (phi = 0.7),
  persistent common factors and 20 donors, 100 per backend, at nominal 95 %.
  - **Bands.** The jackknife and bootstrap bands of `uncertainty_bands`
    covered only 0.48-0.61 and 0.42-0.55 of the post-cutoff points. A refit
    of the donors measures the weights' error. It cannot see the treated
    unit's shock at each time, which is the second error of a synthetic
    control's effect (Cattaneo, Feng & Titiunik 2021).
    `out_of_sample=True`, the new default, adds that shock's variance in
    quadrature: the pre-cutoff residual mean square, corrected for the fit's
    degrees of freedom, plus the level-calibration error. Coverage is now
    0.95-0.97. `out_of_sample=False` gives the former bands.
  - **ATT interval from the bands.** `uncertainty_bands` also returns
    `att`, `att_se`, `att_low`, `att_high`, `att_p_value` and
    `out_of_sample_sd`. The ATT interval covers 0.88-0.94; the refits
    undercount the weights' error of a sparse simplex fit.
  - **`conformal_effect_interval`.** Despite its name, this was a
    Newey-West t interval on the post period alone, and covered 0.59-0.68. It
    now adds the error of the level calibrated on the pre period, and
    estimates both variances by the equal-weighted cosine estimator (new
    `core.hac.ewc_lrv`, Lazarus, Lewis, Stock & Watson 2018). It refers them
    to Student t with Welch-Satterthwaite degrees of freedom, and covers
    0.83-0.87. It reads only the effect path, so it cannot see the weights'
    error; its docstring says so and points to the two intervals that can.
    `n_perm`, `circular` and `random_state` no longer change the interval.
  - **GUI.** The *Conformal interval* button now runs the refitting
    `conformal_inference` (0.95-0.97), as its label and tooltip always said.
    The Bayesian backend is too slow to refit; for it the button shows the
    effect-path interval, labelled "HAC". The bands tab reports the ATT
    interval and its p-value.
- **`dml_normalise` partials the time term on the weather (Robinson 1988).**
  The model is `y = m(t) + g(W) + e`. Before, `m` was fitted to `y` on time
  alone and then refitted on `y - g`, so it absorbed the seasonal mean of the
  weather effect.

  On two-year synthetic records with seasonal weather, the monthly normalised
  series kept 30%, 65% and 40% of the monthly weather effect, for emission
  seasonality in phase, in anti-phase and absent. More than half the time
  that was worse than the plain LightGBM path.

  The new `partialling="robinson"` default residualises `y` and the time basis
  on the weather, with one cross-fitted multi-output ExtraTrees on interleaved
  14-day blocks. It then regresses residual on residual, and keeps those
  coefficients instead of refitting them. The same records now give 28%, 34%
  and 36%, and the emission seasonality kept moves from 1.14 / 0.73 to
  0.89 / 1.09. The run time is unchanged. `partialling="time"` restores the
  former fit.

  Along the way: re-centring the time term per fold would give each fold's
  model its own intercept, which shows up as seasonal steps, so it is not
  re-centred.
- **`trend()`'s block bootstrap lengthens its block to fit the residuals'
  persistence.** The default length was `3 n^(1/3)` (or a week for sub-daily
  records), a rule in `n` alone: 31 days on three years of daily means,
  whatever the dependence.

  On such records with AR(1) residuals, the nominal 95% interval of the slope
  covered 94%, 88% and 70% at daily phi = 0.5, 0.89 and 0.97 (correlation times
  of 1.4, 8.6 and 33 days). The block is now the longer of that rule and the
  Politis & White (2004) automatic length, estimated from the detrended
  residuals with the lag search extended to `n / 5`. Coverage becomes 94%, 91%
  and 84%. The notes record both lengths.

  The classical Theil-Sen interval, which assumes independent errors, covered
  73%, 33% and 14% on the same records. Read the bootstrap interval whenever
  the AR(1) check fires, as the notes already say.

  `detect_trend_breaks` uses the same longer block, with the Politis-White
  length estimated from the segmented fit's residuals. On three daily years
  with no break, the n-rule had declared a significant break in 10% of
  replicates at an 8.6-day correlation time and 55% at 33 days. The new block
  cuts these to 7% and 18%, while a real +2/yr slope change is still found
  88% of the time (90% before).

  One line's residuals would have controlled the size better (3% at 33 days),
  but they read a real break as persistence. On a 50 -> 120 -> 130 staircase
  they stretched the block to n/3 and hid both breaks.

  Found by checking trend intervals on a world-model de-weathered series. The
  model's own error was negligible there (the de-weathered slope matched the
  true de-weathered series'), and all of the under-coverage came from the
  trend interval.
- **`jepa_scm` inference no longer understates its uncertainty.** The ATT is a
  post-cutoff mean of the gap minus a pre-cutoff mean, because the level shift
  is fitted before the cutoff. `att_hac_se` counted only the post-cutoff part,
  with a Newey-West bandwidth too short for strong persistence.

  On a null synthetic panel whose gap is AR(1) with phi = 0.9 (30 replicates),
  its nominal 95% interval covered 50% of them. It now adds the pre-cutoff
  term and uses the Andrews bandwidth, which covers 80%.

  `inference="conformal"` (the default) also runs Chernozhukov, Wuethrich and
  Zhu's refitting conformal inference and reports `att_ci_low`, `att_ci_high`
  and `att_p_value`. It covered 87%, rejecting 13% at the nominal 5%, for about
  `conformal_grid_points` extra fits. `run_scm(scm_backend="jepa")` and the GUI
  keep the fast `inference="hac"`, since they do not show the interval.

  `conformal_inference` keeps an intraday cutoff instead of moving it to
  midnight in every refit.
- **Zero-shot `deweather` keeps the context's real meteorology.** Each resample
  used to redraw the *context's* meteorology as well as the block's. A
  zero-shot Chronos learns the met effect from the `(y, met)` pairs in its
  context, so the redraw hid that effect, and the model fell back to
  extrapolating the observed history.

  On an additive synthetic series (`chronos-3-small`), the output kept a
  correlation of 0.58 with the driver and an RMSE of 10.4 against the known
  de-weathered truth. Redrawing only the block's meteorology gives 0.04 and
  4.4. That is now the default: `intervene="future_only"`. The old behaviour
  is `intervene="past_future"`.

  Two further defaults change:

  - The first `context_length` rows are backcast on the time-reversed record
    (`head="backcast"`) instead of being copied from the observations.
    On the same series the backcast head scores 0.01 and 4.3. It costs
    `ceil(context_length / prediction_length)` extra blocks. `head="observed"`
    restores the copy, and `attrs["seeded_rows"]` says how many rows were
    copied. The GUI, CLI and `do_all` read that count instead
    of assuming the head is seeded.
  - `normalised` is the mean over the weather draws (`point_estimate="mean"`),
    integrated from each draw's quantile grid with exponential tails, so it
    estimates the same `E_W'[E[Y|W']]` as the ML backends. The new `dew_mean`
    column holds it. Before, `normalised` was the average of the draws'
    medians, which for a lognormal level is 8-27% low.

  `dew_pNN` are now quantiles of the weather mixture, rather than averages of
  the draws' quantiles, which come out narrower.
- **ICN's `paired_mode="auto"` no longer resolves to `ratio`.** It resolves to
  `log_ratio` for a non-negative anchor and to `additive` otherwise. `ratio`
  divides by the factual forecast and diverges as that forecast nears zero.
  On the additive synthetic series the paired RMSE falls from 8.7 to 4.7,
  against 4.7 for the level estimate in the same run.
- **`point_estimate="quantile_mean"` (ICN) adds the tails beyond the quantile
  grid.** The integral used to stop at the outer knots, which gives a
  truncated mean: -10% for a lognormal with sigma 0.8 on the default 0.05-0.95
  grid. The tails are now extended exponentially from the outer knot slopes.
  The remaining error is -1.8% on that grid and under 0.6% on Chronos-2's
  0.01-0.99 grid.
- **World-model rollout bands replace the disturbance rather than add to it.**
  `counterfactual_rollout(n_boot=...)` drew its block-bootstrap residuals on
  top of a state that already held the realised disturbance
  (`disturbance_scale=1`). A nominal 80% band in the no-change scenario
  covered 100% of the record. The band is now the predictive band for a
  fresh disturbance under the scenario's weather (83%). Under the AR(1)
  carry-over, it is shrunk to the conditional scale `sqrt(1 - phi^(2k))`.
- **World-model `species_scale` scales the excess over background in physical
  space.** It used to be a latent shift taken at the fitted values, which is
  exact only in log coordinates. Halving a multiplicative series came out 34%
  off at `gamma=1`, with negative concentrations, and 14% off at `gamma=0.5`.
  The new scaling is exact for every gamma.
- **`jepa_scm` fits its weights to the de-weathered outcome.** It used to fit
  them to standardised latent features, which carry no outcome units or
  amplitudes. `weights="outcome"` (the default) fits a demeaned simplex
  control to the pre-cutoff outcome, with the latent ranking used only to
  choose donors. `weights="latent"` keeps the former fit.

  Two more changes in the same function:

  - Missing outcome hours stay missing. They were filled forward, which turned
    a post-cutoff gap into a constant run counted in the ATT.
  - A placebo-in-space p-value is added (`placebo_p_value`,
    `diagnostics["placebo"]`). `donor_table["weight"]` now holds the weights
    actually used, and `latent_weight` keeps the latent ones.
- **`trend(..., seasonal_period=...)` reports the seasonal Kendall slope.** The
  seasonal test now comes with its own slope: the median of slopes between
  values in the same slot of the cycle, with the interval ranked by the
  seasonal variance (`theil_sen(..., seasonal_period=...)`; the result's
  `seasonal_period` says which slope it is). On six monthly years that begin
  and end mid-cycle the classical slope was biased by -45% with a 100%-covering
  interval; the seasonal one is unbiased with 95.5% coverage. Past 50 million
  within-slot pairs (multi-year hourly records, where the cycle's end effect is
  negligible) the classical slope is kept and `trend` says so in its notes.
- **With a seasonal test, `trend` checks and bootstraps the residuals with the
  cycle removed.** The AR(1) check fitted a straight line, so the cycle itself
  read as autocorrelation: it fired on every simulated monthly record with
  independent noise (now 4% at the 5% level), and the bootstrap SE it then
  reported was 4x the slope's true spread, so the "corrected" p found a clear
  trend in only 25% of records (now 100%). The cycle is estimated as slot means
  about the seasonal slope; with real AR(1) noise the check still fires and the
  bootstrap SE is within 8% of the true spread.
- **The tree passes `ruff format --check` and `mypy` again.** Formatting and
  annotations only.
- **A test checks that every call to normet's own functions binds to its
  signature.** Both keyword-only mismatches fixed above (`run_scm`,
  `register_provider`) failed only at run time, inside broad `except` blocks; the
  AST check finds that class of bug before it ships.

- **The zero-shot default is now `amazon/chronos-3-small`.** On the
  DeWeatherBench Tier-1 dev stage-1 set (48 series, frozen ICN-v1 design) it
  cut paired NRMSE by a median 2.58 points against Chronos-2 (46/48 series)
  and lifted weather removal by 4.47 points (45/48), at a comparable per-call
  cost. The backend identifier is the model-agnostic `chronos`; the old
  `chronos-2` and the natural `chronos-3` spellings remain accepted aliases
  and select the same path. `Chronos2Estimator` is now `ChronosEstimator`
  (the old name is an alias), and `ChronosEmbedder` defaults to the
  Chronos-3-small checkpoint (both families are 768 wide). Pass
  `model_name="amazon/chronos-2"` to reproduce pre-switch numbers; a backend
  value spelled `chronos-2` no longer pins the checkpoint. `finetune` /
  `finetune_multisite` and `normet finetune` take a `model_name` /
  `--model-name` and default to `amazon/chronos-2`, because
  `Chronos3Pipeline.fit` is not implemented; the app's fine-tune box gains a
  *Base checkpoint* field. Chronos-3 emits 103 native
  quantile levels (Chronos-2 emitted 21); both are read through the same
  nearest-level index. White-box attention attribution remains a Chronos-2
  diagnostic and raises a clear `ValueError` on a Chronos-3 pipeline.
- **The `foundation`, `finetune` and `all` extras need chronos-forecasting
  3.0.** The floor moves from 2.3 to 3.0 (torch from 2.0 to 2.7, accelerate
  from 0.26 to 1.3), which brings numpy>=2 and transformers>=5 with it. Fresh
  installs had already resolved to 3.0 since its release on 2026-12-04, so
  the old floor named versions CI no longer tested. Configurations pinned to
  `amazon/chronos-2` keep their results: on CPU its forecasts (with and
  without cross-learning), embeddings and loc/scale under 3.0 match 2.3.2 bit
  for bit. 3.0 is also the first release with Chronos-3.
- **The macOS app charts every component of a decomposition.** The Decompose
  page draws an emission split as one panel per time scale — the trend on its
  baseline, the annual cycle, the weekly and diurnal cycles as their mean and
  25th–75th percentiles, and the short-term remainder — with a warning when the
  record is under a year and the trend and annual cycle cannot be told apart.
  A meteorological split adds an influence ranking (the spread of every
  contribution; click a row to show or hide its panel) and the chosen
  contributions as panels on one shared scale, beside the total. Each line keeps
  its bucket's lowest and highest row, so a spike survives the 1,200-point
  budget. `--snapshot` takes `--decomposition` (a result to draw on the page)
  and `--snapshot-size`.
- **The macOS app is redesigned** in the style of its sibling apps: centred
  pages of cards, an accent-wash sidebar with the open table and Settings pinned
  at its foot, a new Overview page, empty states that lead to the next step,
  stat tiles, a job card and a status bar, a restyled command palette and
  assistant column, and a Settings window, in light and dark, English and
  Chinese. The polar bins are drawn as a wind rose and partial dependence as one
  chart a variable on a shared y axis. World model is listed under Workflow,
  after Events. `--snapshot` renders the whole window and takes `--appearance`,
  `--language` and `--assistant`.
- **Fits from the macOS app include the calendar.** `date_unix`, `day_julian`,
  `weekday` and `hour` join the ticked covariates and by default only the
  covariates are resampled, as in the Qt window, so the app's results differ from
  earlier ones. Each of the four can be unticked under the covariates; an emission
  decomposition needs at least one, and the Methods paragraph names only those the
  model saw.
- **The macOS app trains on Model and normalises on Normalise.** Model fits and
  saves the model and shows its held-out R², RMSE and bias. Normalise chooses the
  method (fast track, Monte Carlo or Double-ML), the variables to resample and
  whether they are taken from the open table or from a dataset of your own. The
  fast track, the library's default, draws nothing at random and was formerly
  labelled "Monte Carlo"; the number of draws is now asked for only where it changes
  the result (Monte Carlo normalisation, a tree model's meteorological
  decomposition and uncertainty). "Weather draws" is now "Resample draws" and
  "De-weathering" is "Normalisation".
- **The macOS app shows the backend's parameters** under the backend selector:
  LightGBM's search trials, folds, boosting rounds, early stopping, learning-rate
  and leaf ranges and fold type; FLAML's search trials, learners, metric and
  validation; and the data split, training share and seed. Decompose and
  Double-ML use the same settings. The defaults are the library's.
- **World-model decompositions use the tree decompositions' columns, split by
  variable.** The emission split gives `observed`, `date_unix`, `day_julian` (records
  of 180 days or more), `weekday`, `hour`, `emi_total`, `emi_noise` and `emi_base`;
  the meteorological split gives `observed`, `emi_total`, one column per variable,
  `met_total`, `met_base` and `met_noise`, and takes `groups`, `attribution`,
  `variable_order` and `n_permutations`. Breaking: `emi_base` is now the constant
  baseline (it was the time-varying calendar signal, whose parts it and the four time
  columns now add up to), `base` is gone, the emission table no longer repeats
  `met_total`, `normalised` is `emi_total`, and `factual` is gone. `emi_total`,
  `emi_noise` and `met_total` keep their values. On a record shorter than a year the
  trend and the annual cycle cannot be told apart, and a warning says to read their
  sum. Tree or quadratic heads and `met_interactions` still report the weather's total
  only. A model of several species is refused with a message.
- **A world model resamples all of its meteorology together, and says so.** Naming
  only some of its weather variables (`variables_resample` in `normalise`,
  `rolling`, `normalise_regime_conditioned` and the de-weathered synthetic control),
  combining it with `normalise_method="dml"` in `do_all`, or passing it an unknown
  `model_config` key to `do_all` now raises `ConfigError`; the choice used to be
  ignored without a word.

### Fixed
- **`normalise` with `log_transform=True`: one rule for rows that share a date,
  and output floored at 0 on every path.** On a date with several rows, in
  geometric mode, `observed` was the arithmetic mean on the fast, Rust and
  batched paths but `expm1` of the log1p mean on the others. `factual` was
  arithmetic while `normalised` was geometric. In arithmetic and smearing mode,
  `aggregate=False` and `normalise_auto` still took the log1p mean of
  `observed`. With two sites at 10 and 40 stacked on one index, `observed` was
  28.1 or 21.9 depending on the path, and `weather_effect` was off by the gap
  between the two means. Rows are now
  averaged on the scale `back_transform` names, the same way for `observed`,
  `factual` and `normalised`: log1p for `"geometric"`, concentrations for
  `"arithmetic"` and `"smearing"`. In arithmetic mode the `aggregate=False`
  columns back-transformed the mean log1p of a date's rows; they now average the
  back-transformed rows. The geometric back-transform and the quantile columns
  were not floored on several paths, so a mean a little below 0 on the log1p
  scale came out negative. The guide promises non-negative output, and the Rust
  kernels already floored it. Dates with one row are unchanged apart from that
  floor.
- **`transport_adjusted_scm` estimates the spillover as the change in transport,
  not its level.** Regressing post-cutoff donor outcomes on exposure returned
  `kappa * E_post`: the transport of all of the treated site's air after the
  cutoff, not the part the treatment changed. With physical exposure, which is
  nonzero before the cutoff too, it reported a significant "spillover" when there
  was none (gamma = +5.0 in every draw with no change at the treated site), and
  missed a real one. `gamma` is now the change at the cutoff in the slope of donor
  outcomes on exposure. It is estimated by two-way fixed effects over the whole
  record (alternating projections for unbalanced panels), with a Newey-West SE
  over per-time score sums. The result adds `pre_transport_coef` (the slope that
  predates the treatment) and `spillover_bias_se`. With exposure zero before the
  cutoff, the two slopes cannot be told apart, and a warning says what `gamma`
  then is.
- **Trajectory ages must be hours before arrival (`age_h <= 0`).** The weights
  order endpoints receptor-first by `-age_h`. Positive "hours back" therefore
  reversed rain scavenging (rain 2 h before arrival washed out the endpoint 1 h
  back, and left the oldest endpoints untouched). Clustering and trajectory
  features also took the oldest endpoint as the receptor. HYSPLIT's reader was
  never affected. Such tables now raise a `ValueError` that says how to convert
  them.
- **`scm`, the default backend, takes a gap in the treated unit's pre-period
  record.** Its weights were fitted on the pre-period rows where every donor
  was observed, with no check on the treated unit. A gap there, as rows absent
  or values NaN, put NaN into the fit's target, and the simplex solver raised
  `ValueError: array must not contain infs or NaNs`. The other backends
  already took such a gap. The fit now also leaves out the rows where the
  treated unit is missing, and its synthetic stays defined there.
- **FLAML-trained LightGBM models reach the Rust tree kernels.**
  `extract_tree_ensemble` chained `feature_names_in_ or ...`. On a numpy array
  that raises, the surrounding `except` swallowed it, and every model from the
  default `flaml` backend was treated as unsupported. Without notice it fell
  back to the Python paths. The lookup now tests for `None`, takes feature names
  from the booster (FLAML reorders columns), and encodes frames as LightGBM's
  own `predict` does: categorical columns become codes over the booster's
  stored `pandas_categorical`, and unseen levels become NaN, after FLAML's
  transform. Because that encoding is reproduced rather than owned by the
  model, `prepare_matrix` checks a probe of rows against the model's `predict`
  on every call, and declines (Python fallback) on any difference, as it does
  for frames holding infinities. On a year of hourly data a FLAML model's
  `normalise` takes 0.10 s instead of 15.4 s and `pdp` (8 variables) 0.23 s
  instead of 11.9 s. `pdp` returns the same numbers, while `normalise` now
  returns the exact expectation over the weather pool, as for
  `backend="lightgbm"`, in place of the Monte Carlo estimate: up to 0.4%
  apart on that record.
- **The tree extractor no longer accepts LightGBM models it cannot reproduce.**
  Random-forest boosting (`average_output`) and linear trees (`leaf_coeff`)
  compiled as plain sums of leaf values. Their Rust predictions, and with them
  the exact normalise, rolling, PDP and decomposition paths, were wrong by up
  to 169 and 2.9 on a test model. Both are now declined, so those models use
  the Python paths.
- **The Rust extension loads on macOS 26+ from every build path.** A
  maturin-built `normet_rust` (`pip install ./rust/normet-python`) failed to
  load ("mis-aligned LINKEDIT string pool"), and only `tools/build_rust.py`'s
  binary patch made a build usable. The cause was not Xcode's `ld`, which lays
  out `__LINKEDIT` aligned, but Cargo's release default
  `strip = "debuginfo"`: rustc then rewrites the library with
  `rust-objcopy --strip-debug` (LLVM objcopy), which packs the string table
  straight after an odd-length indirect symbol table at 4 mod 8, and dyld
  refuses that. `[profile.release]` now sets `strip = false`, so cargo, maturin
  and `build_rust.py` all ship the linker's layout, for about 80 KB of standard
  library debug symbols. `fix_macos_linkedit.py` stays as a no-op safety net,
  and CI checks that the wheel loads on its own.
- **CRPS scores no longer depend on the Python version.** `crps_from_samples`
  and `crps_from_quantiles` averaged their per-row scores with the built-in
  `sum`, which Python 3.12 made Neumaier-compensated (gh-100425) where 3.10 and
  3.11 add in order. The same forecasts therefore scored a last-bit different
  mean depending on the interpreter. The Rust kernel added in order, so its
  bit-parity tests held only on 3.10/3.11 and failed on 3.12+, Linux included.
  Both backends now spell out the same compensated sum (CPython 3.12+'s
  rule), so 3.12+ results are unchanged, 3.10/3.11 results move by at most a
  few ulps, and Python and Rust agree bit for bit on every interpreter.
- **The Rust angle-kernel test holds on Linux.** Its golden distances were
  printed on macOS, whose libm `acos` differs from glibc's by an ulp on one of
  them. The test now computes the expected bits on the platform under test,
  operation for operation, and keeps the macOS values as a 4-ulp bound.
- **`trend()` works with a source-tree build of the extension.** It picked the
  Rust Theil-Sen backend whenever `load_rust()` found `normet.normet_rust`, but
  the kernel call imported only a top-level `normet_rust` and raised
  `ImportError` without one. `rust_core()` now resolves both locations.
- **The seasonal Mann-Kendall test no longer misreads a record with gaps.**
  Slots were taken by row position after dropping missing values, so one
  missing hour shifted every later value into the wrong slot of the cycle: a
  trendless diurnal series with a few gaps read as "increasing" at p=3e-4
  (now p=0.19). Slots are now read off the time grid, and the variance is
  summed per slot (Hirsch, Slack & Smith 1982), so a record that is not a whole
  number of cycles is tested rather than refused. `seasonal_period="auto"`
  (new `infer_seasonal_period`) now works in the Qt and macOS trend pages,
  where "Auto" used to run the classical test.
- **The Andrews (1991) HAC bandwidth had the wrong AR(1) constant.**
  `alpha(1)` lacked the `(1 + rho)^2` factor, so for persistent residuals the
  mediation and EIV HAC intervals used up to (1 + rho)^(2/3) (about 1.6x) too
  many lags, and too few for anti-persistent ones.
- **The fast normalisation track corrects its strata on the concentration
  scale.** With `log_transform` and an arithmetic or smearing back-transform
  the control-variate correction was applied in log space and then
  back-transformed. The discretisation band on repeated dates no longer applies
  `expm1` twice, and a cached `normalise` keys on `return_discretisation_band`.
- **`rolling` with a gappy target no longer fails.** With no model given and the
  Rust kernel present, a target with missing values raised a length mismatch:
  training drops those rows, and the windows were joined to the observed frame by
  position instead of by date.
- **The MCP `start_do_all` tool works.** Its hand-written wrapper passed
  arguments the job runner does not take, so every call failed; all MCP tools
  now take their `Tools` method's own signature.
- **Saved custom LLM servers are registered again on launch** (Qt assistant and
  the macOS app); a positional `key_env` raised a swallowed `TypeError`.
- **The Qt SCM window's Chronos fit runs** (it called the keyword-only
  `run_scm` positionally).
- **A job's liveness no longer trusts a reused PID.** The runner holds an
  advisory lock for its lifetime, and `cancel` signals a process group only
  when the lock (or the recorded PID) shows the run is still alive.
- **A FLAML search whose clock ends before its first trial still returns a
  model.** FLAML then held no estimator and its `predict` answered `None`, which
  surfaced far downstream as a reshape error (seen with `time_budget=5` on a
  busy machine). The search's low-cost starting configuration is now fitted once,
  untimed, and `ModelError` is raised only if even that trains nothing.
- **Smoothness honest bounds extrapolate the pre-period gap from where it ends.**
  `honest_did_bounds(method="smoothness")` carried the pre-period slope on from
  zero at the cutoff, though the fitted line is centred mid-pre-period. A gap
  that only followed its pre-trend therefore read as an effect of
  slope x (n_pre - 1) / 2: with 60 pre-periods at slope 0.1 and no true
  effect, M = 0 identified 2.93 and the robust interval excluded zero. Now it
  identifies -0.03, and the interval covers the true zero.
- **Donor compass sectors are centred on their points.** A sector ran clockwise
  from its point (N = 0-45 degrees), so a donor due east read "NE", one at 350
  degrees read "NW", and `exclude_sectors=["N"]` (`--exclude-sectors N`) dropped
  donors towards the north-east while keeping those just west of north. N is now
  337.5-22.5, as in the wind rose.
- **Mediation and EIV trends are per year or NaN.** On a series without a time
  axis the shared Theil-Sen helper returned the per-step slope, which the
  `trend_*_per_year` outputs then reported as a rate per year.
- **`HarmonicCounterfactual` fits on the observed hours only.** It interpolated
  the target and fitted the interpolation as data: on a year with three week-long
  gaps and 10% missing hours the diurnal profile came out 6% flatter and
  `res_std` (and the parametric band) 25% wider than on the gap-free record; it
  now matches it. A target with no observed value is refused, and the validation
  window never reaches back into the training rows (a `val_start_date` at or
  before `train_end_date` is warned about).
- **The assistant reads a FLAML model's feature importance.** The reader tested
  an array for truth inside a broad `except`, so for every FLAML model (the
  default backend) the model reading left importance out and the importance
  figure refused to draw.
- **Fitting a torch world model no longer reseeds NumPy's global random state.**
  Nothing in the fit drew from it, but the reseed made a caller's loop of
  `x = np.random.normal(); fit(...)` draw the same `x` every time.
- **The Python and Rust normalisation tracks return the same estimate near
  zero.** The Rust kernel floors each back-transformed draw at zero (a
  concentration cannot be negative); the Python track did not, so a log-target
  model of a near-zero species gave a result that depended on whether the
  extension was installed (up to 0.002 apart). Both floor now.
- **Cancelling a job in the macOS app stops its worker processes and reads as
  "cancelled".** The run now gets its own session and cancel signals the whole
  group; before, joblib workers outlived it and the job showed as "failed".

- **`aurn_live` station latitudes and longitudes are no longer swapped.**
  DEFRA's SOS API emits `[lat, lon, "NaN"]` despite calling its features
  GeoJSON (measured on `/stations` and `/timeseries` on 2026-12-10), and
  the adapter read `[lon, lat]`: every live station came back with a
  valid-looking but mirrored position (London at latitude -0.213). The
  order is now latitude first, and `list_ukaq_stations("aurn_live")`
  agrees with the archive sources.
- **A Chronos-3 checkpoint on an auto-selected MPS device falls back to
  the CPU at load.** Chronos-3 keeps float64 tensors that MPS cannot
  serve; the pipeline loaded and then raised `Cannot convert a MPS Tensor
  to float64 dtype` at the first forecast, which inside a Monte-Carlo run
  surfaced far from its cause. `_load_pipeline_on` now detects the pair
  after loading and reloads on the CPU with a warning; an explicitly
  named `device="mps"` raises a clear `ValueError` at load instead.
  `normet chronos-attention` and the macOS attention card load
  `amazon/chronos-2` by default, because attention attribution is a
  Chronos-2 diagnostic.
- **The Rust CRPS and trajectory-angle backends stay bit-identical on
  numpy 2.** numpy 1.26 sums a long contiguous array in 8192-term buffer
  chunks; numpy 2.4 runs one pairwise tree over it, so a sum of more than
  8192 terms (a CRPS row with that many distinct forecast values, a
  trajectory pair with that many valid steps) came back an ulp away from
  the Python backend. `normet.utils._rust.numpy_reduce_chunk` tells the
  two orders apart with one `np.sum` and the kernels follow it through a
  new `reduce_chunk` keyword (default 8192, so numpy 1.x results and older
  callers are unchanged); an extension built without it is reported as
  stale on numpy 2, and an unknown order refuses the Rust backend.
- **The macOS app no longer hangs at start-up when its checkout is on an
  external volume.** Python lists every `sys.path` folder on each import, and on
  the exFAT repository volume a listing blocks for tens of seconds in a launchd
  context (`ls`, `find` and `ditto` too) while reading files works. The build now
  stages `src/` and `bridge/` under `~/.normet/engine`, the app launched from an
  external checkout uses that copy, and the bridge and every job run with `-S`
  and take the package directories on `PYTHONPATH` (the editable install's
  `.pth` names the checkout). A checkout on the boot volume still runs live.
- The Methods paragraph (the window and the macOS app) no longer reports "the mean
  of N predictions" for a normalisation that ran the deterministic fast track.
- `rolling` with `backend="world_model"` reads dates given as text, and accepts a
  saved single-species model whose target the table calls `value`.
- `do_all` with `backend="world_model"` draws from `resample_df` when one is given.
- macOS app: the normalised series was constant. The model was fitted on the
  weather alone and all of it was resampled, so no trend or event could be read.
- macOS app: the trend step never showed a result. The bridge read a missing
  p-value attribute and wrote `NaN`, which the app cannot decode; replies are now
  strict JSON (`null` for an undefined number), and the slope's 95 % interval per
  year is shown (block bootstrap when it ran, else Theil–Sen's).
- macOS app: decompose now reads the data table rather than `normalised.csv`;
  the benchmark and multi-receptor inversion results are read from where the
  engine writes them; a later job no longer replaces the normalised series; the
  target cannot remain a covariate; the trend and polar pickers stay on columns
  that exist; the Jobs list no longer shows the exported examples as a job; and
  partial dependence is charted per variable instead of as one line.
- macOS app: the Methods paragraph no longer reports a search of "None" trials,
  describes the Double-ML engine when it is chosen (fitted fold by fold, with no
  held-out split to claim), says when the draws came from another dataset, names
  the record's time step and follows the interface language.
- macOS app: the Rolling page drew only the first two windows and said each was
  fitted on its own. It now says what runs (one model, each window resampled from
  its own period) and charts the mean of the windows covering each time step.
- macOS app: the sidebar keeps the selected page in view, and a failed job's long
  error lines wrap instead of running off the card.
- macOS app: a finished job's time kept growing on the Jobs page, and every earlier
  job read as "unknown" after the app restarted. The bridge now records each job's
  end.
- macOS app: reopening the window, or reconnecting, left the earlier engine
  process running. The app now starts once, keeps one engine and stops the one it
  replaces; reconnecting waits until a running job or answer has finished.
- `native-mac/tools/build_app.sh` failed to sign the app bundle on an exFAT volume:
  `codesign` rejected the `._*` sidecar beside the executable. The script now removes
  the sidecars inside the assembled bundle before signing.
- **`atmos_pres` and other meteorology under longer names are preselected.** The
  macOS app, the window and the assistant's readings now share one list of column
  names (`normet.utils.columns`), matched as whole names: it adds `atmos_pres`,
  `air_temp`, `dew_point`, `wind_speed`, `cloud_cover` and the like, and `*_era5`
  columns. The window and the app therefore tick, and resample, more columns by
  default than before, so default results on such tables differ. The app matched
  name fragments, which also offered `cloud_cover`, `count` or `concentration` as
  the target and took `species` for meteorology.

### Added
- **The world model joins the fast track.** `normet train`, `do-all`, `decompose`
  and `rolling` accept `--backend world_model`, and `normet normalise` applies a saved
  world-model archive with the same numbers as `do-all`. `train` reports training and
  testing statistics from a second fit to the training rows; the saved model is
  fitted to all rows. In the macOS app "World model (fast track)" is a third backend
  on Model, beside LightGBM and FLAML: Normalise, Decompose, Rolling and PDP follow
  it, and Uncertainty, which compares tree models, says why it is unavailable.
  `SeparableWorldModel.normalise` accepts a resample pool without timestamps.
- **`normet train` and `normet normalise`** run the two steps of `do-all` on their
  own: `train` fits one model and saves it as a run archive, and `normalise`
  applies a saved model, with the same numbers as `do-all` under the same
  settings. `normalise` and `do-all` accept `--resample-data`, a table to draw the
  resampled variables from instead of the record.
- **`--model-config`** on `do-all`, `train` and `decompose` passes the backend's
  settings as a JSON object, and `decompose` gains `--split-method` and
  `--train-fraction`.
- **Optional Rust kernels for Theil–Sen, CRPS and trajectory angles**:
  `nm.theil_sen(..., backend="rust")` runs the same estimator through the
  `normet_rust` extension built from `rust/normet-python` on top of the pure
  `normet-core` crate (shared with the R wrapper via extendr), returning
  bit-identical slopes and Sen intervals without scipy's quadratic
  temporaries at any record length; `nm.crps_from_quantiles(...,
  backend="rust")` and `nm.crps_from_samples(..., backend="rust")` move the
  exact per-row CRPS integration (about twenty temporary arrays per row in
  Python) into the same kernel, with bit-identical scores;
  `nm.cluster_trajectories(..., metric="angle", backend="rust")` computes
  the Sirois–Bottenheim pairwise angle matrix in the kernel and returns
  bit-identical distances, cluster labels, centroids and TSV (numpy may
  dispatch SIMD `acos` on x86 builds, so parity is pinned per target). The
  default `backend="python"` paths are untouched, and the extension is
  imported only when a caller opts in.
- **Agent plugin and remote MCP transport**: `normet-plugin`
  (`normet.agent.plugin`) installs the normet MCP server, guardrails and four
  skills (`deweather-workflow`, `deweather-model-choice`, `scm-intervention`,
  `transport-receptor`) into Antigravity, Claude Code, DeepSeek Harness
  (`dsh`), OpenCode and OpenAI Codex, in user or project scope, with `--uvx`,
  `--roots`, `--env`, `--toolset core`, and remote `--url` / `--auth-token`
  options; `validate`, `status`, `doctor`, `print-config`, `prune` and
  `uninstall` manage the installations. A ready-made DeepSeek Harness bundle
  (`plugin/dsh/`, with its manifest, locales, icon and detail page) presents
  the server as one entry in DSH's **Plugins**. `normet-mcp` gains
  `--toolset core`
  (the 14 tools of the standard workflow, out of 26) and
  `--transport streamable-http` with the `--host`, `--port`, `--path`,
  `--auth-token` and `--stateless` options for a remote GPU or HPC server,
  backed by the new `JobStore.prune()` for retiring old job folders.
- **First-principles normalisation, chemical conservation, causal-transport coupling, and benchmarking**:
  - Orthogonal partially linear Double-ML meteorological normalisation (`nm.dml_normalise`, `nm.DMLNormaliseResult`) separating low-frequency emission trajectories from nonlinear meteorological effects while excluding `date_unix`/`year` from tree split features.
  - Variance-reduced Monte Carlo control variates (`NormaliseConfig(control_variates=True)`) and seam-free Markov-bridge trajectory block resampling (`NormaliseConfig(block_mode="markov")`).
  - Edge-preserving surprise-weighted anchor aggregation (`ICNDesign(surprise_tau=...)` keeping `ICNDesign.v1()` hash unchanged), offline `ICNDrawBank.save()` / `ICNDrawBank.load()`, and batched in-context group Shapley decomposition (`nm.icn_decompose`).
  - Photochemically conserved $\mathrm{O_x\text{–}NO_x}$ deweathering (`nm.normalise_ox_invariant`, `nm.ConservedOxResult`), precursor-regime-conditioned deweathering (`nm.normalise_regime_conditioned`, `nm.RegimeConditionedResult`), and causal ODE residence-time accumulation features (`add_met_physics_features(..., include_memory=True)`).
  - Multi-coalition fused resampling in `decom_met` / `shapley_interactions` eliminating repeated data prep and RNG sampling across $2^k$ coalitions with bit-identical results.
  - Two-stage uncertainty-propagated SCM (`nm.deweathered_scm`, `nm.DeweatheredSCMResult`), dynamic downwind plume spillover-adjusted SCM (`nm.transport_adjusted_scm`, `nm.TransportSCMResult`), and joint multi-receptor footprint inversion (`nm.invert_multisite_footprints`, `nm.MultisiteInversionResult`).
  - Built-in synthetic ground-truth benchmarks (`nm.make_synthetic_benchmark`, `nm.evaluate_benchmark`, `nm.SyntheticBenchmark`) covering `F1_additive`, `F2_multiplicative`, `F3_titration`, `F4_nonstationary`, and `F5_transport`, plus a macOS `KMP_DUPLICATE_LIB_OK` OpenMP coexistence guard between LightGBM and PyTorch.
- **Counterfactual separability audit and ICN exactness upgrades**:
  - `nm.counterfactual_separability_audit` reports the factual-only residual-correction score (Appendix I Eq. 66, out-of-fold), an interaction lower bound in raw and `log1p` coordinates, floor-saturation rate and a recommended coordinate; `nm.diagnose_normalisation` runs it whenever a factual series is available and warns on high RC-score, meteorology–emission interaction and boundary saturation.
  - `ICNDesign(paired_mode="auto|additive|ratio|log_ratio|rank")` and `point_estimate="median|quantile_mean"`: rank transport moves the observed value through each anchor's factual and counterfactual quantile fans, keeping multiplicative shocks without clipping; the quantile-mean point estimate removes the median's downward bias under skewed predictive fans. Both default to the pre-existing behaviour, and the `ICNDesign.v1()` hash is unchanged.
  - `ICNResult.factual` (aggregated factual baseline, also via `to_normet_frame(..., include_factual=True)`) and `nm.debias_icn_residuals`, an out-of-fold residual corrector (ridge or ExtraTrees, RC-score gated) that shifts `level`/`paired`/`factual` by the estimated action contrast without re-running the foundation model.
  - `past_only_covariates` on `normalise_in_context`, `normalise_in_context_multivariate`, `normalise_in_context_multisite` and `icn_decompose`, and `normalise_ox_invariant(..., method="icn")` with optional `icn_estimator` / `icn_design` / `icn_pipeline` to run the conserved Ox–NOx deweathering on Chronos in-context predictions (the default ICN design shortens `min_context` for records under `context_length + block_h`).
  - Deepened counterfactual world-model diagnostics and evaluation:
    - Extended `nm.counterfactual_separability_audit` and `nm.diagnose_normalisation` with 1D Wasserstein-2 interaction bounds (`interaction_w2_lb_raw`, `interaction_w2_lb_log`), moving-block bootstrap 95% RC upper bound (`rc_score_linear_upper95`), chronological last-block RC score (`rc_score_last_block`), continuous shifted-power coordinate scan (`optimal_power_gamma`, `interaction_rho_lb_optimal_power`), residual non-persistence share (`residual_fresh_share`), ceiling saturation rate (`ceiling_saturation_rate`), and single-feature RC/interaction attributions (`rc_by_feature`, `rho_lb_by_feature`, `top_rc_feature`, `top_interaction_feature`).
    - Unified `nm.icn_decompose` to honor `ICNDesign.paired_mode` and `ICNDesign.point_estimate`, and added `ICNDrawBank.operating_window(...)` to score factual separability across horizon lead-time bins.
    - Added paired action-contrast variance decomposition (`estimate="paired"`, `paired_mode="auto"`) to `nm.decompose_uncertainty` / `UncDecomposition`.
    - Added `F6_interaction_dial` (`interaction_lambda`, `floor_clip_quantile`) and `nm.benchmark_interaction_diagnostics` to `normet.eval.benchmarks`, plus `cf_r2`, `factual_copy_r2`, and optional `shuffle_control` in `nm.evaluate_benchmark`.
    - Added hindsight episode counterfactuals (`nm.hindsight_episode_counterfactual`, `nm.HindsightEpisodeResult`) and persistence-gated AR(1) residual carryover (`residual_carryover=True`) plus pre-period separability checks in `HarmonicCounterfactual.evaluate_intervention`.
  - **World-Model `normet` (`normet.world_model`)**:
    - Added Action-Conditioned JEPA (`LatentJEPA`, `JEPAResult`, `fit_latent_jepa`, `jepa_anomaly_scores`, `detect_jepa_events`, `jepa_select_donors`) supporting both a zero-dependency multi-scale spectral/lag patch encoder and Chronos `.embed_patches()` encoders for meteorology-invariant anomaly detection and leak-free latent synthetic-control donor selection, plus the full pre-cutoff GAM-deweathered `jepa_scm` causal estimator (`JEPASCMResult`).
    - Added bijective Separable Latent Atmospheric World Model (`SeparableWorldModel`, `WorldModelConfig`, `WorldModelNormaliseResult`, `TrajectoryRolloutResult`, `fit_world_model`) with monotone quantile-spline GAM (`met_head="gam"`), `"linear"`, `"poly"`, and `"tree"` meteorological action heads, automatic `warp_then_mix` vs `mix_then_warp` multi-species conservation discovery, differentiable PyTorch (`backend="torch"`) training, rollout moving-block bootstrap UQ bands (`p10`/`p90`), lead-horizon `operating_window(...)`, gzip-JSON `save()`/`load()`, and `F1`–`F6` ablation harnesses (`benchmark_world_models`, `benchmark_interaction_sweep`).
    - Added hierarchical multi-station network decomposition (`MultisiteWorldModel`, `MultisiteDecompositionResult`, `fit_multisite_world_model`) separating local weather, shared regional transport plumes, and station-local emission bursts (`local_anomaly_scores`, `regional_what_if`), alongside diagnostic plotting (`plot_separability_landscape`, `plot_rollout`, `plot_jepa_anomalies`).
- **First-principles surfaces in the CLI, MCP server, and desktop GUI**:
  `normet do-all` accepts `--normalise-method dml` (with `--dml-cutoff-days`,
  `--dml-n-harmonics`), `--control-variates`, and `--block-mode markov`
  (`--block-hours`), and a YAML config now forwards every key that names a
  `SingleConfig` field instead of the previous fixed handful; `nm.do_all` /
  `nm.do_all_unc` forward the same settings. New `normet normalise-ox`,
  `normalise-regime`, `icn-decompose`, `shapley-interactions`, `benchmark`,
  `invert-footprints`, and `met-features` subcommands, mirrored by MCP tools
  (`normet_start_normalise_ox`, `normet_start_normalise_regime`,
  `normet_start_icn_decompose`, `normet_start_shapley_interactions`,
  `normet_make_benchmark`, `normet_invert_multisite`,
  `normet_make_met_features`). `normet deweather`
  gains `--surprise-tau`, `--save-bank`, and `--bank`, and `normet scm` routes
  `--backend deweathered|transport` with `--covariates`, `--deweather-method`,
  and `--spillover-exposure`. The GUI gains a Normalise engine selector
  (standard / DML / conserved Ox / regime-conditioned), control-variate and
  block-mode toggles, ICN surprise weighting and draw-bank Save/Load (the raw
  draws outlive the GPU run), an ICN decomposition engine with
  pairwise-interaction readout, synthetic-benchmark load/score menu actions,
  File → Add met physics features… (ventilation, VPD, wind, optional causal ODE
  memory per panel unit), the two staged SCM backends in SCM Studio, and
  multi-receptor joint inversion in Transport Studio.
- **Chronos core primitives and first-principles operators** (`normet.foundation`):
  - `past_only_covariates` on `ChronosEstimator` (constructor, `predict`,
    `predict_quantiles*`, `counterfactual`, `finetune`, `finetune_multisite`)
    so historical co-pollutants and activity series condition the context
    without appearing in `future_covariates` (and are masked post-intervention
    during counterfactual rollouts to prevent leakage).
  - `counterfactual(..., rollout="quantile")` using Chronos's native
    multi-patch forecast and 9-path quantile unrolling instead of median-only
    feedback, plus `CounterfactualResult.to_scm_frame()`.
  - `ChronosEstimator.save()` / `load()` (pipeline weights or PEFT LoRA
    adapter + `normet_estimator.json` metadata sidecar) and multi-site domain
    adaptation via `ChronosEstimator.finetune_multisite()`.
  - Batched `BatchICLPipeline` execution in `Chronos2ICLPipeline` and
    `normalise_in_context()`, `ICNDesign.v1()` frozen preset, external/reversed
    `MetPool.from_frame()` / `.reversed()` support via `pool=`, aggregated
    counterfactual `quantiles=` output, and `ICNResult.to_normet_frame()`.
  - Zero-shot covariate-conditioned Synthetic Control (`nm.chronos_scm` /
    `ChronosEstimator.synthetic_control()`) using untreated donors and optional
    meteorology without pre-period parameter fitting.
  - Meteorology-conditioned probabilistic anomaly detection
    (`nm.chronos_anomaly_scores`, `nm.detect_chronos_events` /
    `ChronosEstimator.anomaly_scores()`, `.detect_events()`, plus `method="chronos"`
    in `nm.anomaly_scores` / `nm.detect_events`) scored by PIT and tail
    surprise, supporting optional static split-conformal calibration and causal
    `AdaptiveConformalCalibrator` (ACI).
  - Log-space additive pairing (`ICNDesign(log_transform=True)`), empty-`met_cols`
    identity fast path, `ICNResult.paired_quantiles`, reusable zero-inference
    `nm.ICNDrawBank` / `nm.build_icn_draw_bank()`, joint multivariate ICN
    (`nm.normalise_in_context_multivariate`), and cross-learning multi-site ICN
    (`nm.normalise_in_context_multisite`).
  - Patch-level latent trajectory inspection (`ChronosEmbedder.embed_patches()`
    with exact context-patch special-token trimming, `.patch_regime_shifts()`,
    `pooling="mean"|"reg"`, and joint `embed_multivariate()`), plus
    pre-cutoff embedding donor ranking (`nm.select_donors_by_embedding()`).
  - White-box attention attribution (`nm.chronos_attention_attribution` /
    `ChronosEstimator.attention_attribution()`), future-only in-context Partial
    Dependence (`nm.chronos_pdp` / `ChronosEstimator.pdp()`, dispatched via
    `nm.pdp()`), and covariate-conditioned bidirectional gap imputation
    (`nm.chronos_impute` / `ChronosEstimator.impute()` with optional
    conformal `calibration=`).
  - Rolling probabilistic verification and causal calibration closure
    (`nm.chronos_backtest` / `ChronosEstimator.backtest()` scoring CRPS,
    pinball loss, PIT uniformity, and coverage by lead with optional prefix
    conformal calibration), zero-inference ICN variance partitioning
    (`nm.decompose_icn_uncertainty` / `ICNDrawBank.decompose_uncertainty()`),
    joint multivariate counterfactual BAU projections
    (`ChronosEstimator.counterfactual_multivariate()`), and
    `nm.CovariateSensitivityCallback` to guard fine-tuning against covariate
    collapse.
  - Single-checkpoint in-process fast paths across `nm.do_all_multisite`,
    `nm.decompose_multisite`, `nm.do_all_unc(..., backend="chronos")`,
    `nm.placebo_in_space`, `nm.placebo_in_time`, `nm.scm_all`, and
    `nm.run_scm_staggered(..., scm_backend="chronos")` (eliminating duplicate
    per-worker checkpoint loads), explicit validated `min_past` / `callbacks` on
    `finetune()` / `finetune_multisite()`, and GUI helpers
    (`normet.gui._chronos.deweather` `method="icn"`, `save_estimator`,
    `load_saved_estimator`).
  - Full-stack Chronos integration across `nm.run_scm(..., scm_backend="chronos")`,
    `nm.do_all(..., backend="chronos", model_config={"method": "icn", ...})`,
    `nm.decompose(..., backend="chronos", model_config={"method": "icn"}, resample_df=...)`,
    `normet deweather --log-transform`, `normet scm --backend chronos`, and
    MCP/agent tool `normet_start_deweather` (`Tools.start_deweather`).
  - CLI: `normet deweather --method icn --estimate level|paired` exposes ICN-v1,
    and `normet do-all` / `normet decompose` preserve `resolve_n_samples()`
    defaults (`8` for `chronos`, `300` for AutoML) when `--n-samples` is
    omitted.
  - Plotting, reporting, CLI, Agent/MCP, and GUI closure:
    `nm.pdp_grid()` renders native `[pdp_lower, pdp_upper]` quantile envelopes
    (with `pdp_mean ± pdp_std` fallback); added `nm.plot_attention_attribution()`
    and `nm.plot_imputation()`; `report._auto_plot()` automatically renders
    imputation, PDP, and backtest lead profiles; added `normet impute`,
    `normet backtest`, `normet events`, and `--model-path` on `deweather` /
    `scm`; added `Tools.start_impute`, `Tools.start_backtest`,
    `Tools.start_events`, their readings and `imputation` figure, plus MCP
    tools `normet_start_impute`, `normet_start_backtest`, `normet_start_events`;
    wired Chronos PDP, Normalise ICN options (`deweather|icn`,
    `level|paired`, `log1p`), checkpoint Save/Load, and SCM Studio `chronos`
    backend in the desktop GUI.
- **Causal inference & counterfactual scientific upgrade (`normet.causal`, `normet.counterfactual`, `normet.plotting`)**:
  - Correctness & identification fixes: cutoff-split pre/post interpolation and
    `max_gap` in `prepare_panel`, pre-cutoff truncation (`< cutoff_date`) in
    `placebo_in_time`, optional `max_pre_mspe_ratio` screening in
    `placebo_in_space`, zero-LAPACK Newey–West HAC standard errors in
    `pre_trend_test`, pivotal test inversion in `effect_bands_space`, exact
    subsampling rescaling / donor-cloned replacement bootstrap and true
    moving-block pre-period resampling in `uncertainty_bands`, and $G$-tuple
    cross-unit permutation tests with not-yet-treated donor support and
    dynamic event-study tables in `run_scm_staggered`.
  - Econometric estimators & finite-sample inference: leak-free Ben-Michael et al.
    (2021) Ridge ASCM (`nm.scm_ascm`, `scm_backend="ascm"`), Synthetic
    Difference-in-Differences (`nm.sdid`, `scm_backend="sdid"`), demeaned and
    Elastic-Net options in `scm_abadie`, contiguous block-CV default in
    `scm_mcnnm`, circular shift option in `conformal_effect_interval`, full
    refitting Chernozhukov–Wüthrich–Zhu (2021) `nm.conformal_inference`, and
    Rambachan–Roth (2023) `nm.honest_did_bounds` + `nm.plot_honest_did`.
  - Atmospheric domain & probabilistic enhancements: donut-hole and
    Lagrangian transport spillover screening (`nm.screen_donors`,
    `nm.donut_hole_sensitivity`), intercept + AR(1) residuals + full posterior
    predictive intervals + ArviZ convergence diagnostics in `nm.bayesian_scm`,
    and held-out validation, time-blocked `alpha_ridge="auto"` CV, optional
    meteorological covariates, HAC SE, and moving-block bootstrap uncertainty
    in `nm.HarmonicCounterfactual`.
- **Scientific attribution & decomposition upgrade (`normet.analysis.decomposition`,
  `normet.analysis.normalise`, `normet.backends.lgb_backend`, `normet.plotting`)**:
  - Zero-resampling single-pass fast path (`variables_resample=[]`) in `normalise`
    and `ChronosEstimator.deweather`; explicit residual separation
    (`include_diagnostics=True`: `predicted`, `met_explained`, `residual`);
    calendar-aware `stratify_by` + `exact_base=True` in `decom_emi`; forwarded
    `n_cores` in `decom_met`, Chronos `stratify_by`/`conditional_k` rejection,
    multi-anchor sensitivity ranking, and diverging/double-count-free
    `decomposition_stack()`.
  - Second-order Shapley interaction analysis (`nm.shapley_interactions`,
    `ShapleyInteractionResult`, `nm.plot_shapley_interactions`), order-independent
    calendar Shapley (`nm.decom_emi_shapley`), atmospheric-physics group builder
    (`nm.suggest_met_groups`, `MET_PHYSICAL_GROUPS`), paired MC/permutation
    standard errors (`return_uncertainty=True`), and multiplicative LMDI log-scale
    closure (`scale="multiplicative"`).
  - Out-of-fold temporally blocked decomposition (`nm.cross_fit_decompose` with
    `embargo_hours`), kNN on-manifold conditional resampling (`conditional_k`),
    path-dependent TreeSHAP (`nm.decom_met_treeshap` + `LgbModel.predict_contrib`),
    and interventional-vs-conditional comparison (`nm.compare_attributions`).
- **Cross-regional transport physics & Lagrangian receptor attribution**
  (`normet.io.trajectory`, `normet.analysis.transport`, `normet.analysis.normalise`,
  `normet.plotting`):
  - BLH-coupled endpoint weights (`nm.trajectory_endpoint_weights`:
    boundary-layer gating, inverse mixing-depth sensitivity `1000 / max(BLH, min_blh_m)`,
    exponential chemical decay, and strictly causal downstream wet scavenging),
    continuous vector inflow (`inflow_sin/cos`, `mean_bearing_sin/cos`,
    `straightness`), `blh_contact_frac`, time-integrated `rain_mm`, physical
    per-region `traj_footprint_*` exposure, optional `horizons_h` bands, and
    multi-height / `n_workers` parallel HYSPLIT execution in
    `run_back_trajectories()`.
  - Quality-control column classification (`nm.is_trajectory_qc_column` /
    `TRAJ_QC_SUFFIXES`) so Transport Studio auto-ticks physical descriptors
    without ticking `traj_n_endpoints` / `traj_age_max_h` as predictors.
  - Stratified conditional resampling (`stratify_by=` in `NormaliseConfig` /
    `DecomposeConfig` / `normalise` / `decom_met`) to eliminate cross-season or
    cross-regime OOD extrapolation across local weather and transport pools.
  - Physical BLH-weighted gridded receptor models (`nm.wpscf`, `nm.wcwt`,
    `nm.gridded_receptor_model`), regularized non-negative source footprint
    inversion with moving-block bootstrap CIs and sliding-window intensity tracking
    (`nm.build_footprint_matrix`, `nm.invert_source_footprints`), Ward & angular
    trajectory clustering with TSV elbow selection (`nm.cluster_trajectories`),
    and SCM donor spillover / upwind coupling screening
    (`nm.screen_donor_transport`).
  - Transport visualisations (`nm.plot_receptor_grid`, `nm.plot_trajectory_clusters`,
    `nm.plot_footprint_inversion`) and Transport Studio `Analysis` workflow tabs.
- **Conda recipe.** `packaging/conda/meta.yaml` packages the 0.3.0 PyPI sdist
  as a `noarch: python` conda package (core dependencies; the CLI/MCP/GUI
  entry points), with local-build, personal-channel and conda-forge steps in
  `packaging/conda/README.md`. The root `packaging/README.md` points to it.
- **Data preparation, modelling and evaluation v2 (`normet.utils.prepare`,
  `normet.utils.featureeng`, `normet.utils.metrics`, `normet.utils.cv`,
  `normet.analysis.verification`, `normet.model`,
  `normet.backends.lgb_backend`)**:
  - `prepare_data` gains `deduplicate` (`"mean"`/`"first"`/`"last"`/`"raise"`),
    `strict_covariates` (a missing requested covariate raises instead of being
    dropped) and `local_time` (calendar features from the frame's civil time for
    tz-aware input; the default keeps the historical UTC encoding); its
    `time_interp` fills within each set for the time-ordered splits, so a
    value is not interpolated across the train/test boundary there, while a
    random split keeps the legacy whole-series interpolation.
    `impute_values` takes `within_split` to choose either behaviour, and
    `add_lag_features` / `add_rolling_features` accept `freq=` to align rows
    on a calendar grid (missing hours included) rather than on row counts.
  - `screen_aq_data` (flatline, Tukey-IQR and met-bound QC, now per station
    with `group_col=`), `add_met_physics_features` (ventilation index, BLH,
    Magnus dew point and related physics) and `analyze_lag` (prewhitened CCF
    with ACF/PACF diagnostics for choosing lags).
  - Model layer: `model_feature_names` freezes the training column order so
    prediction cannot silently reorder features, `permutation_importance`
    computes model-agnostic importance on a held-out split, `ml_predict` /
    `ml_predict_dask` take `strict_features`, LightGBM gains native
    categoricals, alternative objectives/metrics, `sample_weight` and a
    `deterministic` mode, and FLAML gains blocked/time CV. `save_model`
    accepts `metadata=` and writes a `*.meta.json` sidecar that
    `load_model_metadata` reads back; training-cache keys include the dates,
    covariate order and weights.
  - Evaluation: `modStats` gains extended skill scores and `effective_n`,
    `exceedance_stats`, `compare_models` (circular moving-block bootstrap
    interval and Newey–West Diebold–Mariano test for `score_b - score_a`, with
    an explicit `y_scale` for the truth), `cv_score` and `blocked_time_cv`
    (blocked/embargoed folds with out-of-fold predictions), and
    `fair_crps_from_samples`, `interval_score`, `interval_coverage`,
    `pit_diagnostics` and `calibration_curve` for probabilistic diagnostics.

### Performance
- **Time-interpolation imputation is several times cheaper, bit for bit.**
  `_interp_segment_1d` built one or two temporary `pd.Series` per column per
  contiguous split slice to call `Series.interpolate`; it now reads the same
  line off one `np.interp` over the present positions (pandas uses exactly
  that) and takes the eligible-run mask from one `diff` instead of a Python
  scan. Measured on 400 segments x 20 columns: 1.10 s -> 0.32 s (3.5x);
  `impute_values(strategy="time_interp")` end-to-end on 24 000 rows x 14
  numeric columns with alternating split runs: 0.09 s -> 0.04 s (2.6x),
  identical frames (verified value-by-value, including NaN/inf and the
  circular-column path).
- **Flat-array endpoint weights across the transport family.**
  `wcwt`/`wpscf`, `build_footprint_matrix` and `screen_donor_transport`
  called `trajectory_endpoint_weights` once per trajectory, and about two
  thirds of that loop was pandas column extraction rather than arithmetic.
  They now convert each column once and run a flat numpy kernel over every
  row (`_endpoint_weights_flat` / `_endpoint_weights_flat_frame`),
  keeping per-group loops only where
  sequential order matters (decay `exp`, causal rainfall cumsum, and each
  region/hit `np.sum`). Results are bit-identical on the tested targets —
  the parity suite compares `uint64` views and replays every public
  function against its pre-flat scalar reference (numpy may dispatch SIMD
  transcendentals on x86 builds). Measured on a 147k-endpoint table
  (3,000 trajectories × 49 steps, macOS arm64, best-of-2): weight loop
  468 → 58 ms (8.0×), `wcwt` 534 → 127 ms (4.2×), `build_footprint_matrix`
  630 → 182 ms (3.5×), `screen_donor_transport` `donor_back` 605 → 170 ms
  (3.6×) and `treated_back` 1245 → 459 ms (2.7×).
- **Bounded-memory Theil–Sen selection for long records (Rust backend).**
  `theil_sen(..., backend="rust")` no longer materialises the O(n²)
  pairwise-slope key array above 4 194 304 pairs (~2 900 points with
  distinct x). A deterministic pilot of 131 072 stratified pairs places a
  key window; one exact pass counts the keys below and inside it and copies
  at most 128 MiB of in-window keys; a 16-bit radix histogram with bounded
  collection is the exact fallback when a rank is missed or the window
  overflows. Every stage selects the same order statistics as the
  materialised path, so slope and interval values stay bit-identical, and
  the small path is the old code verbatim. Measured on macOS arm64
  (release, interleaved A/B against the materialised kernel): n=8 760
  0.063 s / 14.9 MB vs 0.150 s / 309.6 MB (2.4×); n=26 280 0.542 s /
  87.4 MB vs 2.058 s / 2 763.9 MB (3.8×, 31.6× lower peak); n=52 400
  5.4 s where the old path would need ~11 GB. Near-noiseless linear and
  alternating ±1e308 records take the four-level fallback and cost up to
  ~1.5× the old path. The default Python backend and the public `backend`
  switch are unchanged.

### Changed
- **Meteorological normalisation is deterministic and much more accurate by
  default** — and the numbers move, so re-read any result you cached before.
  `NormaliseConfig.method` is new and defaults to `"auto"`, which takes a
  deterministic fast track wherever it applies and falls back to Monte Carlo
  only for the options that track cannot express (`aggregate=False`,
  `return_mc_se=True`, `memory_save=True`, `replace=False`,
  `sampling="balanced"`, `control_variates=True`, `block_hours`,
  `conditional_k`, `resample_pools`, `stratify_by`, an explicit
  `batch_size`). `"mc"` restores the old engine exactly; `"fast"` /
  `"quantized"` force the fast track and raise rather than silently ignore an
  incompatible option.
  - **The fast track** selects `n_strata` representative real weather states
    (default **160**, denser in the tails), predicts every row under each,
    and takes weighted quantiles. It has **zero Monte Carlo variance**, so
    repeated runs and different seeds give identical results.
  - **Measured accuracy** against a model with an analytic answer
    (`y = 2 + 3 sin w + 0.1 w²`, 8 760 hourly rows), error of the mean versus
    the exact pool expectation: **0.056 % on a skew gamma pool, 0.0057 % on
    a lognormal one, 0.00095 % on a uniform one**. The mean is invariant to
    the strata count to machine precision — `n_strata=40` and `160` agree to
    15 significant figures — so the knob buys quantile resolution only.
  - **`n_strata` default changed from 40 to 160.** With the representative
    correction, 40 and 160 give the same mean but 160 resolves the quantiles
    far better (`q010`/`q990`), for 2.5–4.2× the runtime of 40 — still faster
    than the 300-draw Monte Carlo it replaced: measured on 8 760 hourly rows
    with a single resampled covariate, the default takes **24 ms against
    91 ms** for `method="mc", n_samples=300`.
- **`--method` and `--n-strata` on `do-all`, plus the same two on the MCP
  tool, the agent tools and the Qt panel.** These are a different axis from
  the existing `--normalise-method`: that one picks the engine
  (`standard`/`dml`), `--method` picks the integration method inside it
  (`auto`/`fast`/`exact`/`mc`). The native macOS app needed no change — its
  bridge forwards CLI argv.
- **Architectural centralisation & first-principles inference hardening**:
  - Zero-LAPACK Newey–West / Andrews (1991) AR(1) adaptive HAC variance
    estimators (`normet.core.hac`) and `stable` / `experimental` module
    classification (`normet.core.stability`) are now centralised in `normet.core`
    (with backward-compatible re-exports from `normet.causal._common`), and
    `normet.analysis._normalise_fast` isolates the pure-NumPy fast-track
    discretisation kernel alongside AST architectural boundary tests enforcing
    that core scientific packages never import GUI, CLI/MCP, or agent shells.
  - `calibrate_quantiles` now enforces a minimum independent forecast-origin
    block count (`_MIN_INDEPENDENT_BLOCKS = 3`) before smoothing with isotonic
    PAVA and logs warnings when error dispersion drifts >= 2× across held-out
    blocks.
  - `SeparableWorldModel` now runs 24 h block cross-validation with a 6-step
    embargo gap (`_day_interleaved_folds(..., embargo=6)`), guards mixing
    matrices `W` with condition number > 1e6, exposes
    `audit(..., nonlinear=...)`, reports `decode_clamp_fraction` in rollout
    summaries, and records `base_met_collinearity_r2` in `fit_metadata_`.
  - `conformal_inference` vectorizes permutation statistic evaluation across
    chunked shifts, reuses cached `p(tau)` points during interval expansion,
    and selects a contiguous accepted interval covering the point estimate
    (`ci_connected` flag in result).
  - `deweathered_scm` records `uncertainty_basis` in `unit_diagnostics`, and
    `transport_adjusted_scm` preserves missing donor exposure as `NaN` rather
    than treating gaps as zero exposure or zero-padding HAC score sequences.
  - `jepa_select_donors` aligns candidate donors on overlapping calendar patch
    timestamps before similarity scoring and simplex donor weighting.

### Added
- **`normalise()` returns every fitted pollutant when the world model covers
  several.** A `SeparableWorldModel` fitted over two pollutants previously
  exported only the first; a joint fit now produces a wide frame
  (`O3_normalised`, `NO2_normalised`, …) *and* keeps the documented
  `observed`/`normalised`/`factual` columns for the first species, so code
  written before multi-species support still works. `to_normet_frame()` with
  no argument returns all species; one name keeps the historical unprefixed
  schema; a list selects a subset.
- **`do_all(target=[...])`** fits one joint world model over several
  pollutants. Measured on a synthetic panel with one shared latent emission,
  separate per-pollutant fits left `corr(O3, NO2)` at −0.3147 and the joint
  fit at −0.3431, against −0.7664 observed. A list on any other backend
  raises `ConfigError` rather than silently fitting one column.
- **`NormaliseConfig.return_discretisation_band`** adds a
  `discretisation_band` column: the standard error of the weighted mean of
  the per-stratum means, built from contributions the fast track already
  computes (no second pass). It is a **sensitivity diagnostic, not an error
  estimate** — measured against the analytic answer it exceeds the actual
  error by 12× on the gamma pool, 300–430× on lognormal, up to 2 600× on
  uniform, because a fine stratification cancels much of its own error. Its
  reliable reading is comparison: it roughly halves from 40 strata to 160.
  Off by default; when the pool is no larger than `n_strata` it is 0.
- **`pdp()`, `ale()` and `permutation_importance()` accept a
  `SeparableWorldModel`.** They route through the model's own
  `decode(calendar + met)` split, re-running only the meteorological head
  when a column is permuted. `ale()` gained a `target` argument for the
  species to explain.
- **`_causal_ema(..., exact_order=True)`** walks a segment one element at a
  time in the original evaluation order, reproducing a pre-2026-11-30
  `photochemical_dose` / `wet_scavenging_memory` value **bit for bit**. The
  default fast path (`scipy.signal.lfilter` on a constant-decay segment) is
  the same filter but rounds differently: over 400 randomised segments it
  differs on 285 by at most **4.5e-13** absolute. It is ~45× faster at
  100 000 rows (0.55 ms vs 24.5 ms) and ~39× at 1 000 000 (6.2 ms vs
  245 ms).

### Fixed
- **Two OpenMP runtimes no longer segfault a process that imports torch and
  then LightGBM.** `torch` ships its own `libomp.dylib` while
  `lib_lightgbm.dylib` links the conda one; the second runtime's setup
  segfaults the moment it forms a team (macOS arm64: exit 139), which took
  whole merged pytest runs with it and read as a mystery regression.
  `tests/conftest.py` pins `OMP_NUM_THREADS=1` ahead of any import, which
  stops either runtime forming a team at all.
  `KMP_DUPLICATE_LIB_OK` does not help (Intel-OpenMP only) and
  `torch.set_num_threads(1)` runs after the second runtime is loaded.
- **The fast track's strata jitter is gone, and its bias with it.** The fast
  track's error used to wander rather than converge (10 local increases over
  24 steps of a dense `n_strata` sweep). Two causes: the edge grid was
  redrawn at every `k` (`k_tail = max(2, k // 5)` moved every edge when `k`
  crossed a multiple of 5, and the midpoint rounding moved representative
  rows by ~26 positions on average between consecutive `k`), and the
  representative row sat at the stratum's row-count midpoint rather than its
  mass midpoint, which is a first-order bias wherever the pool is unevenly
  dense. Edges now come from one fixed tail-weighted density (the `k` set is
  a subset of the `2k` set), the row is picked at the mass midpoint, and a
  free first-order correction aligns it with the stratum's mean score. On the
  gamma / lognormal / uniform pools the error went from `0.741 → 0.087 %` /
  `0.293 → 0.016 %` / `0.069 → 0.014 %` (wandering) to a flat
  `0.056393 %` / `0.005732 %` / `0.000946 %`.
- **`normalise()` keeps its documented columns on a joint fit.** A world
  model fitted over several pollutants exported only prefixed columns, so
  every reader that predates multi-species support — `rolling`,
  `decomposition`, `chemistry`, the GUI — raised `KeyError` on
  `["normalised"]`.
- **The Qt assistant reads `agy models` as agy spells it.** The catalogue
  stripped only a `-` effort suffix, but the current CLI writes
  `model:high`; the colon left a phantom model beside the real one whose own
  effort list came out empty, so the effort dropdown could be blank.
  `agy_model()` now consults the live catalogue before the static table, so a
  model agy has dropped no longer produces a name it never took.
- **`MainWindow.closeEvent` survives a half-built window.** It called
  `self.assistant.shutdown()` unguarded; a window whose construction stopped
  before the assistant dock still reaches `close()`, and the `AttributeError`
  fired inside a Qt override during teardown, masking the real test failure.

### Performance
- **`prepare.py` copies the frame far less.** `prepare_data` runs
  `dropna(...).reset_index()` only when the target actually has an NA and
  `reset_index()` only when the index is not already a clean `RangeIndex`;
  `split_into_sets` works in `uint8` state codes and maps them to strings
  once at the exit (the old code wrote an object column per (year, month)
  group); `_contiguous_runs` and the `time_interp` segmentation are
  vectorised; `add_date_variables`, `impute_values` and `split_into_sets`
  take a private `_copy=False` so the pipeline stops copying the whole table
  between stages. RNG consumption order is unchanged, so a split is
  identical to before.
- **`featureeng` builds lag/rolling columns in one `concat`** instead of
  assigning into the frame per column (which reallocated the block manager
  once per assignment), and writes through preallocated float arrays keyed by
  row position rather than `.loc` per group.
- **`screen_aq_data` flatline detection is vectorised.** One `diff` over the
  adjacent-pair mask finds candidate spans; only those run the exact anchor
  check, so slow drift stays bit-identical (0 mismatches over 200 randomised
  panels).
- **`_causal_ema` routes a constant-decay segment through
  `scipy.signal.lfilter`.** 0.55 ms vs 24.5 ms at 100 000 rows, 6.2 ms vs
  245 ms at 1 000 000; the value differs from the loop by at most 4.5e-13
  (see `exact_order` above).
- **`pdp`/`ale`/`permutation_importance` stop paying per-grid-point
  overhead on a world model.** The calendar basis and its latent term are
  built once and reused; `ale` evaluates both interval endpoints in one
  stacked call; `permutation_importance` stacks repeats into one prediction
  (capped at ~1e6 rows) instead of one call per (variable, repeat).
- **`do_all_multisite` / `decompose_multisite` run `backend="world_model"`
  in-process** instead of through a loky pool, skipping the process spawn and
  per-site frame pickling. Both also group the panel once
  (`df.groupby(site_col, sort=False)`) instead of re-scanning the frame per
  site.
- **`multisite_apply` groups once** for the same reason.

### Changed
- **`decompose_uncertainty` gives each ensemble member a short search.** It trains
  `n_models` fits; with `model_config` left at `None` each took the backend's own
  default, which is LightGBM's 50-trial search — **141 s a fit** on 1,440 rows,
  so the default call (10 members) ran about 20 minutes. Left at `None` the
  config is now `{"n_trials": 6}` for LightGBM (10.8 s a fit) or
  `{"time_budget": 20}` for FLAML: the ensemble varies model *form*, not tuning,
  and the same call with 3 members × 20 draws now takes 40 s. Pass
  `model_config` for the full search.
### Changed
- **`crps_observed` returns the point forecast's own CRPS — its MAE, about
  20 % lower than before.** It used to return `sqrt(pi/2) * MAE` (1.253x): the
  *sigma* of the Gaussian whose MAE equals the forecast's error, documented as
  a normal-scale convention. A point forecast is a point mass, whose CRPS is
  the absolute error, so the reference is now the MAE itself, on the same scale
  as `crps_from_quantiles` / `crps_from_samples`. Skill tables built against
  the old value shift by that factor, and an interval score can now be
  negative — a spread forecast scoring above the point forecast is worse than
  forecasting the median alone. The GUI's `crps_reference` follows.
- **`normalise_ox_invariant` reports its Ox and NOx totals as constituent sums.**
  `Ox_observed`/`Ox_normalised` are now `O3 + NO2` and
  `NOx_observed`/`NOx_normalised` are `NO2 + NO` in the frame's own unit,
  where they were O3-/NO2-*equivalent* masses (a constant molar-mass
  rescaling: about -1.4 % for Ox and -15 % for NOx at typical mixes). The
  columns now add up, so `Ox - O3 - NO2` is round-off rather than ~1.7
  ug m^-3, and the molar law is recoverable with each species' own molar
  mass. `ox_result`/`nox_result` are unchanged (molar, umol m^-3), so the
  O3-equivalent Ox remains available from them.
- **User manual rebuilt for 0.3.0** (`docs/manual/normet_manual.tex` and
  `normet_manual_zh.tex`, both PDFs): the books now document the v3 engines
  (DML, conserved Ox–NOx, regime-conditioned, ICN and its draw bank), the
  synthetic benchmarks, the meteorological physics features, the new SCM
  backends (ASCM, SDID, Chronos, de-weathered, transport), the Transport
  Studio's receptor maps, clustering and footprint inversion, the 17 CLI
  subcommands and 26 MCP tools; the screenshots and the example numbers are
  regenerated from the current package. A post-publication audit corrected the
  FLAML trial-bounded search text and defaults, the result-tab order, the model
  screenshot caption, the ICN design defaults, the SCM placebo RMSPE
  explanation and the Chinese 保形 term, in both books.
- **Package layout (`normet`)**: the loose top-level modules now live in
  subpackages — `normet.viz` (`plotting`, `style`, `figstyle`),
  `normet.reporting` (`report`), `normet.app` (`cli`, `mcp_server`),
  `normet.core` (`exceptions`, `i18n`), `normet.eval` (`benchmarks`) and
  `normet.data` (`datasets`, beside the CSV.GZ assets). The old module
  paths remain as aliases of the same module objects, so
  `from normet.plotting import ...`, the `normet.cli:main` /
  `normet.mcp_server:main` entry points and
  `normet.datasets.load_my1_pm25()` keep working unchanged.
- **De-weathering defaults restored (`normet.analysis.normalise`, `nm.pdp` /
  `nm.ale`, `nm.rolling`, `nm.decompose_uncertainty`, `nm.do_all`,
  `nm.do_all_multisite`, `nm.prepare_data`, `nm.train_lgb`)**:
  - `back_transform` defaults back to `"geometric"` (average the draws on the
    `log1p` scale, one `expm1` at the end) everywhere the option appears, so
    `log_transform=True` output from earlier releases stays bit-identical;
    `"arithmetic"` (per-draw `expm1` before averaging) and Duan's `"smearing"`
    remain opt-in.
  - `SingleConfig.embargo` is now `int | None = None`, meaning "not chosen":
    no purge for the ordinary split, and `crossfit_normalise`'s 24-row
    default when `cross_fit=True`; an explicit value (including 0) is used
    as given. `prepare_data` / `impute_values` default to the whole-frame
    `"median"` strategy, the pre-option behaviour; `"train_median"` stays
    available for a leak-free test block.
  - `do_all(chronos_mode="icn", log_transform=True)` rescales the ICN
    `anchor_spread` / `mc_spread` columns with the delta method (`1 + level`),
    so the uncertainty columns share `normalised`'s units instead of being
    log-scale SDs.
  - `train_lgb(..., native_nan=False)` (or `model_config={"native_nan": True}`)
    opts into LightGBM's native missing-value routing; the default keeps
    replacing every non-finite predictor by 0.0. `do_all_multisite` accepts a
    DataFrame `reference_pool` again (the `"pooled"` string test no longer
    evaluates a frame's truth value). `trajectory_features` /
    `build_trajectory_features` / `run_back_trajectories` emit the Layer-1
    physical descriptors (straightness, inflow/bearing components, BLH contact,
    integrated rain, physical footprints) only with the new `physics=True`, so
    the default `traj_*` column set is unchanged; Transport Studio passes it.

### Added
- **Four CLI commands for the steps that only the window and the MCP server could run**:
  `normet trend INPUT` (Mann–Kendall, Theil–Sen and the moving-block bootstrap
  interval, written as the engine's summary), `normet rolling INPUT` (rolling-window
  normalisation), and `normet pdp RUN` / `normet uncertainty RUN`, which read a run
  archive — what `do-all --run-path` writes — and compute partial dependence or the
  weather/model-form spread without refitting by hand. The manual's command table now
  lists 22. `normet benchmark` gains `F6_interaction_dial` with its
  `--interaction-lambda` and `--floor-clip-quantile`, so the interaction dial the
  library and the window already offered is reachable from a script.
### Added
- **The native app's AI assistant, laid out as cume's is.** It is the column on the
  right of every panel (⌥⌘A, or the toolbar button), not a step in the sidebar:
  a header naming the model and what the answers are given, a transcript of
  answers rendered as Markdown in bubbles — the user's right-aligned on the accent
  colour, the assistant's left-aligned on the window background — with each
  answer's tool events as chips above it, and a composer that grows to five lines
  and keeps its shape while a question is being answered. The renderer is cume's
  own `MarkdownText` (paragraphs, lists, fenced code, headings, inline
  emphasis). The model is named in the header (or by `NORMET_LLM`), and the
  bridge's new `assistant_info` says what the engine will answer with.
### Added
- **The native app's assistant chooses its agent from a catalogue, as cume's
  does.** The bridge's new `assistant_providers` lists what the engine can
  answer with — the providers `normet.agent.llm` ships, the servers an analyst
  named, and the models hpc-agent forwards — each with the models it offers now
  (a cluster's live forwards, a local server's `/v1/models`) and whether its key
  variable is set, never the key. The assistant's header draws that as two
  pickers, a chip naming the agent and a warning when a cloud provider has no
  key; the default is the agent that can answer at once (a live forward, then a
  cluster, then a local server, then a keyed provider). The list is re-read with
  the header's refresh button.
### Added
- **The native app's assistant streams its answer, and can be stopped.** A question
  goes out as `ask_stream`; the bridge writes each model turn and each tool call
  on the connection as an event while the request is still open, so the column
  fills in — the tool chips appear as they run and the text as each turn lands —
  instead of showing a spinner until the end. `ask_stop` (the composer's stop
  button) sets the flag the engine checks between turns, and is answered from the
  read loop, so it reaches a running answer. The events carry the turn's text and
  the tool's name/arguments/output/error; the final reply carries the finished
  text and whether it stopped early.
- **The native app wears the Qt app's icon.** `dist/Normet.app` now carries
  `packaging/assets/normet.icns` (the file the window, the installers and the
  conda recipe use) as `Contents/Resources/AppIcon.icns`, with
  `CFBundleIconFile` naming it, so the Dock and Finder show the same mark as
  the Qt build.
### Added
- **The native app's assistant names the same models as the Qt window.** The
  bridge's `assistant_providers` now lists, for every API provider, the models
  `normet.gui.assistant.API_MODELS` offers — read from that module, so the two
  lists cannot drift — and, for the command-line agents the window also offers
  (Claude Code, Codex, Antigravity agy, GitHub Copilot), each model with the
  reasoning efforts the agent accepts. `assistant_models` then reads what one
  agent serves *now*, as the window's model box does: a cluster's live
  hpc-agent forwards (`alive` per entry), a local server's `/v1/models`, or the
  window's own list for an API provider, with the reason when nothing answers.
- **The assistant's header carries the window's three controls**: agent, model
  and reasoning effort (every effort the chosen model accepts, `auto` first), an
  API-key field and a base-URL field for a provider the environment does not
  key (at the top of the transcript, as cume places them), and the resolved
  `provider:model` beside them. A command-line agent runs through its own
  binary (`claude -p`, `codex exec`, `agy -p`), marked `not installed` when it
  is absent; its answer is the agent's own reading, the window's tools not
  being attached to it.
### Added
- **A standalone macOS app.** `native-mac/tools/build_app.sh --embed-engine --dest
  ~/Applications/Normet.app` writes a 2.5 GB app that carries its own engine — a
  copy of `src/`, the bridge and a whole Python environment under
  `Contents/Resources/engine/`, with `engine-manifest.json` marking it
  self-contained — so it needs no checkout, no `NORMET_REPO` and no conda
  environment: it starts that interpreter, runs every `normet` job with it, and
  works on a machine that has neither this repository nor Python. The `--dest`
  flag puts the bundle where the installer would (the default stays
  `dist/Normet.app`, the small app that refers to the checkout).
- **A disk image for handing the app over.** `native-mac/tools/build_dmg.sh`
  stages the built app with an `/Applications` link on the boot volume (hdiutil
  copies file-by-file from exFAT and would drop the link) and writes a compressed
  UDZO image, 2.5 GB → 1.4 GB, named after the app and its
  `CFBundleShortVersionString`; it verifies the image, mounts it and checks that
  the copy inside has a runnable executable. The app is ad-hoc signed, so the
  first open of a downloaded image still asks to be allowed — a Developer ID and
  notarization are a separate step.
### Added
- **A disk image to hand the app over.** `native-mac/tools/build_dmg.sh` stages the
  built app with a link to /Applications on the boot volume, writes
  `dist/Normet-<version>.dmg` (UDZO: 2.5 GB → **1.3 GB**), and verifies it — the
  checksum, then the app inside, mounted again for its signature and executable.
  `dist/Normet-standalone.app` links to the built app rather than copying it: a
  copy on exFAT is 21 GB, because conda's package cache is a hardlink farm and
  exFAT has no hardlinks (measured; the copy took 44 minutes).
### Fixed
- **The assistant's answer, and the table it answers about.** `llm.Turn` carries
  the events, the usage and why it stopped — not the answer, which is the text of
  its last `model` event — so reading `turn.text` raised `AttributeError` the
  moment a model replied in the native app. It reads the event now. The tests'
  stubs had invented that attribute, which is why they passed; they build a real
  `llm.Turn` now.
- **The app's assistant is given the table and the run on screen**, as the window
  gives its assistant: the question carries their paths, `inspect_data` is bound
  to the loaded table so the model need not guess it, and the system prompt names
  the two files. Measured end to end: "how many rows… how many timestamps are
  missing" called `inspect_data` and answered **5,793 rows, 63 timestamps
  missing**.
- **A command-line agent's model list is read from the agent, so it no longer goes
  stale.** agy's models were a hand-written table pinned to `agy models` of
  2026-10, so a model the plan gained afterwards (Neon, Carbon, Hydrogen) never
  appeared — in the window or in the native app, since both read that table. The
  list now comes from `agy models` itself, with its one line per (model, effort)
  grouped back into a model and the efforts it takes, cached per process and
  re-read by the model list's refresh (the window rebuilds its agent entries with
  it; the bridge re-reads when the app's refresh button asks). Codex was already
  read from its own cache; Claude Code's and Copilot's lists are aliases, and stay
  as they are.
- **The native app's bridge link, and its sidebar.** Three defects found by
  running the shipped bundle rather than the debug binary: the reply reader ran
  on a task that was never scheduled under `open`, so the app connected, wrote its
  first request and waited for an answer already in the pipe (the reply is now
  read in the caller, one request at a time); the sidebar's rows highlighted but
  never switched the panel, because `List(selection:)` matches rows by their
  `Identifiable` id and a `String` id cannot equal a `Panel?` selection; and the
  window opened at a size that clipped the longer panels.
- **A design pass over the native app**: a sidebar in four sections (workflow,
  models, tools, session) instead of 21 flat rows, cards for a panel's parts, one
  empty state per panel with its action, and a status bar carrying the engine,
  the table, the target and the job — the pieces each panel used to invent for
  itself. `--snapshot <folder>` renders every panel offscreen with
  `ImageRenderer`, so a layout change can be checked without a window.
### Added
- **A macOS-native app** (`native-mac/`, SwiftUI + Swift Charts), the system's own
  windows and menus over the unchanged engine. The app is a SwiftPM executable that
  talks to `native-mac/bridge/normet_bridge.py`, a line-oriented JSON-RPC daemon:
  every fit is a real `normet` CLI subprocess in its own folder, so the bridge never
  blocks, the app polls a job's state, and the job's `job.json` is the command that
  reproduces it. Panels cover the workflow — Data (open a table or an example; the
  columns' roles, missing values and ranges, and the engine's reading), Model
  (target, covariates, backend, draws, de-weathering engine), Normalise (the series
  charted natively, with the engine's readings), Decompose, Trend (the engine's
  Mann–Kendall/Theil–Sen result), Events, World model (with its separability
  certificate), Jobs, Methods and Settings, in English and Chinese.
  Three steps that have no CLI command -- rolling normalisation, partial
  dependence and the weather/model-form uncertainty decomposition -- load a run
  archive (`do-all --run-path`) through the bridge and run as library calls on
  their own thread, so the app still answers while they work.
  `native-mac/tools/build_app.sh` assembles `dist/Normet.app`, `--embed-engine`
  makes it self-contained; `tools/test_app.sh` builds, strips the AppleDouble
  sidecars a checkout on exFAT leaves in the test bundle, and runs the Swift
  tests, which pin the wire vocabulary and the drawing reduction.
  `tests/test_native_bridge.py` covers the bridge in the pytest suite.
### Added
- **The rest of the new methods are in the window.** Five gaps closed, each where the
  question it answers is already asked:
  - **File → Check separability…** runs `nm.diagnose_normalisation` on the current
    normalisation and shows the certificate: the weather-removal fraction, whether the
    meteorology still explains the residual, the RC score and its bootstrap and
    last-block variants, the raw/log interaction bounds, the recommended power,
    boundary saturation and the non-persistent residual share, with the engine's own
    warnings and a verdict. A high RC score or a wide interaction bound is the reason
    a de-weathered trend may be biased; it is now readable without a notebook.
  - **ICN pairing and point estimate**: the Normalise page's ICN branch gains
    `paired_mode` (`auto`/`additive`/`ratio`/`log_ratio`/`rank`) and
    `point_estimate` (`median`/`quantile_mean`), forwarded to `ICNDesign` as overrides
    of the frozen v1 preset, plus a **debias** checkbox that applies
    `nm.debias_icn_residuals` to the result before it is plotted.
  - **JEPA events**: the Events tab's method list gains `jepa`, the latent-innovation
    detector (`nm.LatentJEPA` + `detect_jepa_events`), scored on the meteorology
    ticked on the Model page. Its scores are in-sample, like the STL and isolation
    methods already offered.
  - **F6 and the shuffle control**: the benchmark dialog offers
    `F6_interaction_dial` with its `interaction_lambda` and `floor_clip_quantile`, and
    scoring asks whether to run the shuffle control, so a method's score is read
    against what it reaches with no weather signal. `cf_r2` and `factual_copy_r2`
    appear in the score list when the result carries them.
  - **`jepa` in SCM Studio**: the latent synthetic control (`nm.jepa_scm`), with the
    covariates it needs, reporting its ATT, HAC standard error and pre-period RMSPE
    through the same dashboard as the other backends.
  - **Analysis → Network Studio…**: a pooled table of stations in, the multisite world
    model out (`nm.MultisiteWorldModel`). It maps date/site/value and the meteorology,
    fits one separable model per site and splits the de-weathered panel into a
    rank-``k`` shared regional plume and station-local residuals; the three panels
    show the network mean, each site's share of de-weathered variance and the shared
    factor, and the components export as one long CSV. The window had no panel-unit
    view at all before this, so a network analysis was reachable only from Python.

### Fixed
- **The window's command log and `Save as Script` now record every de-weathering
  and decomposition engine.** The Ox–NOx, regime-conditioned, DML and world-model
  normalisers and the ICN / Shapley-interaction decomposers ran as closures, and
  `commandlog` names a task by its function, so each was silently left out: the
  log stopped after the standard call and the saved script repeated a different
  engine from the one that produced the result. They are module-level calls now
  (`normalise_ox_frame`, `normalise_regime_frame`, `dml_normalise_frame`,
  `world_model_frame`, `icn_decompose_frame`, `shapley_interactions_frame`),
  registered like the Chronos helpers, and the Methods paragraph names the
  engine that ran with its settings.
- **The window's worker thread gets an 8 MB stack.** Qt's default on macOS is
  the 512 KB pthread stack; the world model's fold projector solves a
  (96, 7000) system through LAPACK, which overflowed it and killed the process
  with SIGBUS part-way through the fit (Qt's default and 2 MB crash; 4 MB and
  8 MB complete — measured 2026-11-28). 8 MB is what a Python thread gets, so a
  fit no longer depends on which thread it is handed.

  (agent/MCP, CLI, GUI session, reporting, io adapters, event and trend
  statistics, harmonic counterfactual, world model). Defects fixed:
  - **The world model rebuilt its calendar design from the window being
    evaluated.** The separable model's Fourier/trend basis (epoch, span, and
    so the 90 d / 180 d width bucket) was computed from whatever slice it was
    handed, so a rollout, a normalisation subset or a persistence pre-window
    could be scored on a different design than its coefficients were fitted on.
    The basis is now pinned at fit time and carried by `save()`; an archive
    written before the spec existed falls back to the width implied by its
    stored column count.
  - **AC-JEPA dropped the tail patch** when a record was not a whole number of
    strides, so the last, often most recent, part of a series was never
    scored; `jepa_scm` likewise changed design width when a station spanned
    the 90 d / 180 d calendar thresholds.
  - **A job launched but not yet started** was reported as neither running nor
    finished, and could be pruned underneath the caller. `JobStore` now counts
    it as running and keeps it.
  - **The MCP result readers** knew only the original job kinds: all seven
    extended kinds now read, an ICN decomposition follows its
    `icn_interactions.csv`, `invert_multisite` summarises its JSON and side
    tables, and a header-only CSV reads as empty instead of crashing.
  - **`normet-plugin --url` with a non-default `--toolset`** ignored the
    option; it now refuses with a message naming the conflict.
  - **A missing `--target`, or a `--config` that is malformed or not a
    mapping**, failed deep inside the pipeline or was accepted silently; both
    now raise a click usage error naming the flag.
  - **`theil_sen` kept infinities and `-0.0`**, which corrupted the order
    statistics (and made the Rust backend disagree with the Python one); both
    are canonicalised on every backend, and the two agree on positional grids.
    `mann_kendall`, `trend` and `detect_trend_breaks` drop infinities too.
  - **Event isolation** mis-read a constant record and a single spike, and the
    k sensitivity of the isolation statistic was unpinned; both are fixed and
    tested.
  - **The harmonic counterfactual** divided a subunit series' relative impact
    by the parent's level, so its percentage did not equal the net impact's,
    and accepted empty or overlapping evaluation windows.
  - **GUI**: the method paragraph hard-coded its time step instead of reading
    the data's frequency; plot scripts dropped `trend`/`events` calls on
    export; the synthetic example wrote wind direction as degrees from north
    rather than a compass bearing; multi-scale and rolling runs reused the
    parent's sample count and `n_cores`; a dock action lost its mnemonic after
    a language switch.
  - **Data adapters**: an EEA station with no NOx column (and lower-case
    pollutant names) failed to fetch; date parsing mistook early epoch seconds
    for Excel serials and crashed on an unusable numeric column; the polar plot
    failed on empty bins, a short record or a coarse direction grid and leaked
    its figure when the draw failed; `resample` ignored numeric series that sit
    beside label columns.
  - **Reports** crashed on a non-DataFrame result, and HTML and Markdown
    export printed missing values differently.
- **`scm_mcnnm`'s default lambda was the arbitrary `0.1 * sigma_max` heuristic.**
  On a clean rank-2 null panel that left a pre-period RMSE of 0.41 and a
  spurious post-period ATT of +0.34 (the bias adds symmetrically to a real
  effect, so it does not cancel: +5.34 for a true 5.0). The default is now
  three-fold cross-validation over the same grid (pre-RMSE 0.05, ATT +0.005,
  lambda selected from the data), seeded by `random_state` — the package
  default seed when it is `None`, so a default run is reproducible. `cv=0`
  keeps the old heuristic for callers who want speed over calibration, and an
  explicit `lam=` still wins.
- **A first-principles audit of the numeric surface** (five parallel reviews, each
  finding reproduced by execution). Defects fixed:
  - **macOS: the two OpenMP runtimes no longer crash Chronos.** PyTorch,
    LightGBM and scikit-learn each link their own libomp; LLVM's runtime
    tolerates the second copy only under `KMP_DUPLICATE_LIB_OK`, which warns it
    "may cause crashes". It did -- a LightGBM fit followed by a torch forward
    pass segfaulted, taking the full test suite (and any user combining
    `do_all` with `nm.ChronosEmbedder`) down with it. `normet` now imports torch
    through `normet.utils._omp.import_torch`, which caps torch's intra-op pool
    at one thread when a second OpenMP runtime is already loaded
    (`NORMET_TORCH_THREADS` overrides, `0` disables); the whole suite runs in
    one process again, and `CONTRIBUTING.md`'s two-process workaround is gone.
  - **`theil_sen` read a plain integer index as nanoseconds.** Any non-datetime
    numeric index -- what a boolean mask, a `.loc`, a `dropna` or a `concat`
    leaves behind -- was converted to `DatetimeIndex` (integers as ns since the
    epoch), so a 0.5-per-step ramp reported a slope of 4.3e13 "per day" and a
    fabricated `slope_per_year`, while `mann_kendall` on the same series stayed
    right. A numeric index is now a step grid (its own values, gaps
    preserved), and date-like text keeps its calendar. `detect_trend_breaks`
    also documents that `p_value` is `None` when the BIC gate is what rejected
    a record.
  - **An embargo could purge the training set and fail inside LightGBM.**
    With the default `split_method="random"` every test row purges its
    neighbours, and the purges overlap: `embargo=6` on 300 rows left 11
    training rows and the run died with LightGBM's "range() arg 3 must not be
    zero". `split_into_sets` now refuses a purge that leaves fewer than
    `max(20, n/20)` training rows (naming the embargo and the split) and warns
    when a random split loses more than half the record.
  - **`cv_score(impute="median")` imputed from the whole frame**, not the
    fold, contradicting its docstring: validation rows set the fill values.
    The fold call now uses the training-only fill (`"train_median"`), as
    `do_all_unc` already did.
  - **`dataframe_hash` ignored column names and dtypes**, so a renamed frame
    (or a bool column against an int one) reused another frame's cache entry
    and provenance `data_hash`. The digest now folds in the column names and
    dtypes. Cache keys change once.
  - **`do_all(normalise_method="dml")` returned a frame on the wrong scale**:
    the third tuple item was not `log1p`-scaled under `log_transform=True`
    and ignored `impute`/`max_gap`, unlike every other engine's.
  - **`cluster_trajectories` died on one coordinate-less endpoint** (HYSPLIT
    writes NaN where a path leaves the domain) with scipy's "condensed
    distance matrix must contain only finite values", naming nothing; the
    located rows are now used, as the footprint path already did.
  - **A source region given as a numpy box was not recognised as a bbox** and
    failed inside shapely with a broadcast error; `(lon_min, lat_min,
    lon_max, lat_max)` arrays are accepted.
  - **`normalise_ox_invariant`'s `conservation_max_err` was a tautology**
    (O3 was defined as `Ox - NO2`, so the residual it measured was zero by
    algebra) **and its Ox/NOx totals mixed molar masses**, leaving
    `O3_normalised + NO2_normalised - Ox_normalised` up to 1.7 ug m^-3.
    `conservation_max_err` is now the largest *molar* residual of
    `Ox = O3 + NO2` / `NOx = NO + NO2` on the returned frame, computed with
    each species' own IUPAC molar mass in mol m^-3 (ppb-equivalent for
    `unit='ppb'`); the new `nm.ox_conservation_error` recomputes it, and a
    perturbed column grows it linearly. See **Changed** for the redefined
    totals.
  - **Two quantiles that format to the same column name silently collapsed**
    into one (`return_quantiles=[0.05, 0.0501]` produced just `q050`). They
    now raise a `ValueError` naming both values and the shared column, before
    any resampling, keeping the documented `q025`/`q500`/`q975` names.
  - **`conditional_on` could not filter on a `df` column that is not a
    covariate** (`conditional_on={"site": ...}` died with a pool-column
    error); the column is now carried into the default resampling pool (and
    into the cache key), and the error names the pool.
  - **`replace=False` with a pool smaller than the frame** raised numpy's bare
    "Cannot take a larger sample than population"; a `ConfigError` now names
    `replace`, the pool size and the drawn size.
  - **`make_synthetic_benchmark` dropped a whole day for any `freq` other
    than "h"/"D"** (a fixed 24 h was subtracted; 10 days of 6-hourly data
    produced 37 rows instead of 40, while `metadata["n_days"]` said 10); the
    record now ends one sampling step early, so rows, span and metadata
    agree at every frequency.
  - **`load_model(<dir>)` could not reload a model saved under another
    filename** (it pinned `automl.joblib`): the directory's single
    `*.joblib`/`*.pkl` is now loaded, several candidates raise unless
    `filename` names one, and none falls back to the backend's own default.
  - **Non-finite `sample_weight` was silently median-imputed on the array
    path** while `train_model` raised and the docstring promised "warn and
    drop". Both paths now warn and enter the fit as weight 0.
  - **A short record with the default `cv_folds=5` died inside LightGBM**
    ("range() arg 3 must not be zero"); a `ValueError` now names the row
    count, `cv_folds` and the minimum.
  - **`permutation_importance(metric=None)` escaped as `AttributeError`**;
    it is the documented `ValueError` now. `native_nan` is no longer logged
    as an unsupported `model_config` key although the backend honours it.
  - **`modStats(subset=..., by=...)` ignored `subset`** and reported metrics
    over every row; the grouped path now evaluates the requested rows only.
  - Documentation: `build_model`/`train_model` now state the real `verbose`
    default (`False`), that `covariates` is required, and what a non-finite
    `sample_weight` does; `back_transform="geometric"` is documented as
    coinciding with `"arithmetic"` for per-row predictions; the DML basis is
    described as the half-range cosine series it is, not "DCT-II".
- **Packaging docs and the Windows installer fallback**: `packaging/README.md`
  names the macOS bundle `Normet.app`, as `build_dmg.sh` produces it, and
  `installer.iss` falls back to version 0.3.0 (not 1.0.0) when compiled by
  hand without `/DAppVersion`.
- **Surface defects found by the remaining-todo audit**:
  - SCM Studio's `deweathered` / `transport` backends now see their
    meteorological covariates and the spillover-exposure column in the design
    frame (`_design` selected only date/unit/outcome, so the staged fits
    failed on missing columns although the controls were filled in).
  - `normet invert-footprints` parses a named `date` column for CSV input;
    `read_csv(parse_dates=True)` only parses the index, so a wide table
    reached the estimator with a string index.
  - `normalise-ox` / MCP: `no_col=None` is sent as the explicit
    `--no-col none` sentinel instead of being dropped by `_options` (which
    made Click fall back to `"NO"`); the GUI's NO selector gains an explicit
    `"(none)"` entry instead of silently using the first numeric column.
  - `deweather --bank` and the GUI's draw-bank Load pass `surprise_tau`
    into `ICNDrawBank.aggregate`; the re-aggregation path had ignored it, and
    the GUI's `0` now keeps the bank's stored value.
  - `block_mode="markov"` requires `block_hours > 1` in `normalise`,
    `do_all`, the CLI, the MCP tool and the GUI; the previous fallback was
    silent independent resampling.
- **First-principles review of the v3 additions (`nm.dml_normalise`,
  `nm.normalise`, `nm.decom_met`, `nm.shapley_interactions`,
  `nm.add_met_physics_features`, `nm.normalise_ox_invariant`,
  `nm.deweathered_scm`, `nm.transport_adjusted_scm`,
  `nm.make_synthetic_benchmark`, `nm.ICNDrawBank`, `nm.icn_decompose`)**:
  - `add_met_physics_features` takes `group_col` and accumulates the causal
    memory features per group (a panel no longer feeds one site's air mass
    into the next), with decay applied per elapsed hour
    (`exp(-dt/tau)`) so hourly, daily and irregular records share the same
    physical kernel.
  - `dml_normalise` aggregates the fold draws on the requested
    `back_transform` scale (arithmetic and smearing had been no-ops that
    silently returned the geometric level), combines the fold with the slow
    trend in log space, and scales `mc_se`/quantiles from the same adjusted
    draws; `day_julian` joins `date_unix`/`year` outside the tree's split
    space.
  - Control-variate adjusted `normalise` quantiles (all aggregation paths)
    are built from the adjusted draws, so the bands share the central
    line's level.
  - `ICN` surprise weighting is computed in log space, so an anchor set
    whose Gaussian gates all underflow keeps its peaked weights instead of
    reverting to a uniform average; `ICNDrawBank.load` restores the saved
    timezone; `icn_decompose` rejects default player names that collide
    with result columns.
  - The `standard` branch of `normalise_ox_invariant` and
    `deweathered_scm` forwards `log_transform` (and `paired="log_ratio"`),
    matching the dml/cross-fit branches; `normalise_ox_invariant` coerces a
    string `date` column instead of grouping on raw labels and returning
    all-NaN `observed` columns.
  - `transport_adjusted_scm` centres outcomes and exposure over the same
    donor set and falls back to equal weights when a backend reports
    non-finite/all-zero weights (previously filled with 0, zeroing the
    spillover correction); it reports the weights actually used.
  - The fused coalition evaluator stores draw indices rather than a full
    panel tile per batch, keeping peak memory within the batch budget.
  - `make_synthetic_benchmark` honours `noise_sd` in `F3_titration` (the
    old branch hard-coded 0.5 ppb) and reports the pool expectation
    `E[O3 | emissions]` as ground truth, the quantity Monte Carlo
    normalisation actually estimates.
  - `load_lgb` applies the macOS OpenMP coexistence guard before
    unpickling a booster.
- **Cache, conditioning and aggregation defects (`nm.normalise`,
  `nm.decom_emi_shapley`, `nm.decom_met`, `nm.shapley_interactions`,
  `nm.cross_fit_decompose`, `nm.cluster_trajectories`,
  `nm.gridded_receptor_model`, `normet.io.trajectory`, `normet.causal`)**:
  - `normalise` cache keys include the `set` column when the Duan smearing
    factor is estimated from test rows, and the pool's `date` column when
    `month`/`season` strata are requested; the zero-resample fast path
    reproduces the resampling path's quantiles by replicating each row
    `n_samples` times before grouping; `conditional_on` filtering applies one
    positional mask to the pool and its strata source, so a non-unique index
    no longer raises `IndexError`.
  - `decom_emi_shapley` handles a model with no time feature itself (the
    delegation to `decom_emi` re-derived log space and double-transformed the
    observations under `scale="multiplicative"`), and its analytic base
    aggregates before `log1p`, matching the Monte Carlo estimand;
    `decom_met(return_uncertainty=True)` shifts each coalition's draws so
    their mean equals the aggregate-path point estimate (the per-seed
    back-transform added a Jensen gap of ~7 % on `emi_total`);
    `shapley_interactions` returns its standard summary columns for a
    calendar-only model; `cross_fit_decompose` imputes each fold from its
    training rows only.
  - `cluster_trajectories` reports the clusters `fcluster` actually returned
    instead of padding to the requested K with NaN centroids;
    `gridded_receptor_model` uses the published Polissar tiers
    (1.0/0.7/0.42/0.05, strict boundaries) and, like the WCWT/WPSCF entry
    points, prefers a de-weathered `normalised`/`emi_total` column over raw
    `observed`; `read_trajectory_endpoints` deduplicates on start location and
    `traj_id` as well, so trajectories from several start locations survive.
  - `uncertainty_bands` with the three-donor minimum falls back to
    moving-block time resampling (a donor bootstrap cannot vary a design that
    must contain all three) and applies the finite-population rescaling
    whenever it subsamples; `run_scm_staggered` measures event time and the
    requested horizon in panel periods rather than rows, and its placebo
    tasks refit the same donor pool as the real slot (the pool is now part of
    the deduplication key); `conformal_inference` treats an explicit
    `zeta_omega=None` as sdid's documented "auto" rule; `pre_trend_test`
    defaults back to OLS standard errors (`se_type="hac"` opts in);
    `cv_score` keeps missing validation targets as `NaN` and excludes them
    from metrics instead of scoring synthesized values; `compare_models`
    follows the explicit `y_scale` instead of guessing the truth's scale;
    `modStats(weekday_start=0)` keeps the historical 0–6 weekday labels by
    default; `ml_predict_dask` accepts the `strict_features` it documents.

## [0.3.0] — 2026-11-19

First PyPI upload since 0.2.4 (2025-10-29). This section covers everything
merged since then — the APIs the 0.3.0 wheel ships. The two June 2026
development snapshots, previously headed 0.3.0 and 0.4.0 in this file, were
never published; their entries are reproduced at the end of this section.

### Added
- **`nm.normalise_in_context` at the top level.** The ICN orchestrator was
  reachable only as `normet.foundation.normalise_in_context` although the
  README and every other foundation entry use `nm.*`; it is now exported from
  `normet` and pinned by `tests/test_imports.py`.
- **In-Context Normalisation (ICN) for Chronos-2** — `normet.foundation.in_context`
  with `ICNDesign` (D1–D9 axes), `MetPool` (record-pointwise / record-trajectory /
  climatology sampling with calendar alignment and the A2 support check), `ICNResult`
  (level, paired, weather effect, per-source spread, per-hour anchor contribution,
  diagnostics) and `Chronos2ICLPipeline`. `Chronos2Estimator.normalise_in_context`
  is the thin delegate; the heavy forward pass sits behind the `ICLPipeline` protocol,
  so the orchestration runs torch-free in CI via a `FakeICLPipeline`. ICN intervenes on
  the future only (D1) and draws the counterfactual weather from a pool (D2), so short
  emission events that `deweather` absorbs survive. `deweather` is untouched.
  Tests in `tests/test_in_context.py` assert the headline property: future-only
  intervention recovers the weather response, past+future intervention collapses it.
- **ICN: short records, honest aggregation names, separated uncertainty.** Four fixes
  found while setting up the ICN design scan (2026-11-11):
  - `ICNDesign.min_context` — an anchor used to need a full `context_length` of
    history, so a record shorter than that produced **no output at all** (under 85.3
    days at C=2048) and a three-month record yielded one partial anchor over its last
    136 hours (6 % of the record). With `min_context` anchors may start earlier and
    the first one uses whatever history exists. `None` keeps the old behaviour.
  - `ICNDesign.aggregate`: `"median"` was a (lead-weighted) **mean** and
    `"quantile_mean"` was the same code path as `"trimmed"`, so the three names were
    two estimators. `"mean"`, `"median"` (weighted median) and `"trimmed"` are now
    three, and `"quantile_mean"` is kept as a deprecated alias of `"trimmed"`. The
    default is unchanged in value (`"trimmed"`).
  - `ICNDesign.support_min_frac` was declared and never used; the A2 gate now drops
    anchors whose observed future lies outside the pool's range and records them in
    `diagnostics["low_support"]` (a no-op for record pools, which contain their own
    blocks; it matters for the external climatology pool of PR-2).
  - `ICNResult.spread_by_source["anchor"]` and `["mc"]` were both the std over every
    draw of an hour. `mc` is now the within-anchor resample spread (pooled over
    anchors) and `anchor` the across-anchor spread, i.e. two distinguishable
    sources.
  Tests in `tests/test_in_context.py` cover all four; `mean`/`median`/`trimmed` are
  asserted to differ on a skewed draw set.
- **Assistant: models forwarded by hpc-agent, and servers of your own.** A model that
  hpc-agent forwards from a cluster job is named `cluster:model`
  (`bede:hf.co/unsloth/GLM-5.3-Flash-GGUF:UD-Q4_K_XL`, or any unique part of the name,
  `bede:glm-5.3`). Its address is the forward's port, read from hpc-agent's registry
  (`~/.config/hpc-agent/forwards.json`, or `$NORMET_HPC_FORWARDS`) each time a message is
  sent, so a restarted job (new port) still answers; the model list offers those that
  accept a connection now and refreshes when opened. The cluster's llama.cpp key comes
  from **Key…** (keychain), `BEDE_API_KEY` / `CSF3_API_KEY`, or, failing both, the copy
  hpc-agent keeps in OpenCode's config for that port; it is read, never written or
  printed. Any other OpenAI-compatible server is added by typing `name:model` and
  clicking **Key…**, which asks for its address (kept in the settings; emptying the
  address removes it). In the library: `normet.agent.llm.hpc_forwards`, `hpc_models`,
  `hpc_forward`, `register_provider`, `forget_provider`, `provider_spec`,
  `known_providers`. The built-in providers, their names and addresses are unchanged.
- **Trend analysis (`normet.trend`)** — honest trends on autocorrelated
  environmental records. Three entry points:
  - `mann_kendall` : Mann-Kendall S with tie correction (Hirsch et al. 1982)
    and the seasonal variant of Sen (1968) for records that carry a repeating
    calendar structure (e.g. `seasonal_period=24` for hourly).
  - `theil_sen` : robust median pair-wise slope with the analytic Sen (1968)
    95 % interval, reported per day for timestamped series and with a
    per-year conversion.
  - `trend` : the combined entry point. Runs both, diagnoses AR(1) serial
    correlation of the OLS-residual ACF, and -- when it finds the
    autocorrelation that hourly normalised records almost always have --
    replaces the slope's error estimate with a moving-block bootstrap
    (deterministic under `seed`) plus a Wald p-value. The classical
    Mann-Kendall p-value is always reported *unadjusted* and labelled as
    such: the result carries an explicit note that it is the anti-conservative
    one under the detected autocorrelation, so a report can say which number
    was quoted and why.
  `res.summary()` returns a tidy two-column frame for reports. Nothing here
  resamples the weather; it is statistics on a series you already have
  (typically the emission component from `decompose` or a deweathered
  `normalised` column). User guide: `guide/examples_trend.md`.

- **Segmented trend: `detect_trend_breaks`** (`normet.analysis.trend`,
  exported at the top level). A single-slope record whose level or slope
  changes part-way through a policy year or a lockdown shows the change
  diluted into a muddier trend; the honest question is *where* the regime
  changes and how the slopes differ. `detect_trend_breaks` splits the record
  into at most `max_segments` (default 2) linear segments, each reported with
  its own Theil-Sen slope and Sen (1968) interval. The split comes from a
  full O(n) grid search (the two-segment SSE of every candidate position is
  O(1) from prefix sums) and is reported only under a two-part gate, because
  a grid searched over n-1 positions *always* finds something: the split must
  improve the BIC, and the SSE improvement of the final fit over the
  single-segment fit must beat the same search re-run on moved-block
  resamples of the series (the multiple-testing-corrected, autocorrelation-
  aware p-value). A record that fails either gate is reported as one regime,
  with the best candidate cut and its p kept in `best_break`,
  `best_split_pct` and `notes` so a report can say what was looked at.
  Deterministic under `seed`; `summary()` returns one row per segment
  (start, end, n, slope, CI, per-year when timestamps are present).

- **Uncertainty decomposition: `decompose_uncertainty`**
  (`normet.analysis.uncertainty`, exported at the top level, with the
  `UncDecomposition` result). A de-weathered estimate carries a Monte-Carlo
  spread and an ensemble of models (`do_all_unc`) a wider, model-form spread,
  but neither says *why* the band is wide. `decompose_uncertainty` attributes
  the total per-date variance to its source by an orthogonal (two-way)
  decomposition of the full model-by-weather prediction matrix, exploiting the
  package's common-random-number discipline rather than adding a new source of
  randomness: every ensemble member is trained on its own seed (so the members
  differ in *form*) but predicts on the *same* `n_samples` met resamples shared
  across the ensemble. At one timestamp the response is a
  `n_models x n_samples` matrix whose total variance splits orthogonally into
  the *model-form* term (variance across members, over the draws), the
  *weather* term (variance across met draws, over the members) and the
  interaction (what is not additive). The total per-date variance is exactly the
  three summands (pinned by a test), every term non-negative. The cost is one
  prediction per `(member, draw, timestamp)` -- the same total count as one
  `do_all_unc` run -- and the whole thing is reproducible under `seed`. The
  result's `frame()` is the per-date rows (`var_weather`, `var_model`,
  `var_interaction`, `var_total` and their `pct_*` shares), `summary()` the
  median share per source, and `plot()` the stacked-variance-band figure --
  the policy-evaluation deliverable that answers "of the band, which part is
  weather and which part is model form?" -- the question a policy effect
  smaller than its band reduces to: which error dominates decides whether it is
  separable.

- **GUI: the trend is a step of the window.** The Decompose page gains a
  *Trend test* box (the series -- the decomposition's emission part, its
  separated long-term trend, its weather part or the observed target; the
  seasonal period, `auto` or named; the number of segments; the bootstrap's
  replicates) and a *Run* button; a finished emission decomposition
  starts the test of its emission part under the box's settings (`Run after
  each emission decomposition`, on by default).

  **Segment 1 is the single-slope test** (`mann_kendall` + `theil_sen`, as
  `normet.trend`). **Segments 2 to 4 run the segmented fit**
  (`detect_trend_breaks`) on the chosen series: where the trend breaks, each
  segment with its own Theil-Sen slope and Sen interval, and the block-bootstrap
  p of the search. The separated *long-term trend* is a Series choice (and the
  default once Segments is raised above 1): the emission decomposition's
  `date_unix` contribution plus its base, the recurring calendar cycles already
  taken into their own component columns, so the segmentation runs on the drift
  plus one-off structural breaks rather than on the full, cycled `emi_total`.

  Its result is a Trend tab: the series with its single robust line (one
  segment) or its piecewise Theil-Sen lines with a marked break (two or more),
  a traffic-light verdict that says which p stands (the classical MK or
  Wald p for one segment, the block-bootstrap p of the search for the
  segmented fit), the test's notes and its tidy summary -- one metric row per
  segment (the tab's light, its CSV export and its command-log entry are the
  step's own; the Methods paragraph says of the trend what it ran). The
  window's Assistant gained the `trend` tool (series, seasonal; the single
  slope) and the `trend_breaks` tool (series, segments; the segmented fit);
  each runs the step as its button does and returns the reading
  (`readings.trend_reading`, `readings.trend_breaks_reading`). The headless MCP
  server gained `normet_trend` (a table's column, run in place) and
  `normet_trend_breaks` (a table's column; `'long-term'` is the separated
  component, the default).

- **GUI: the uncertainty decomposition is a step of the window.** The Decompose
  page gains an *Uncertainty decomposition* box under the Trend box (the number
  of ensemble members, the met draws they all share, and the members' backend)
  and a *Run* button; it needs an AutoML model -- it trains its own members
  from the table as loaded, the button greys for chronos-2, whose zero-shot
  forecasts carry no model form to vary -- and reuses the trained feature set
  and the variables ticked on the Normalise page. Its result is an
  Uncertainty tab: the per-date variance stacked by source (met resampling,
  model form, the interaction), a verdict that says which source carries the
  larger median share of the total spread, and the median share and median
  variance per source as the table, with the tab's light, CSV export,
  command-log entry (`decompose_uncertainty`) and Methods paragraph of its
  own; a saved session brings the run back whole, its figure re-drawn.

- **Skill scores: CRPS and the pinball loss** (`normet.analysis.verification`,
  exported at the top level). Point forecasts are verified by `modStats`, but a
  comparison with a baseline needs the spread's score. `pinball_loss` is the
  quantile loss at one level (`max(q r, (q-1) r)`, half the MAE at `q=0.5`);
  `crps_from_quantiles` scores a quantile forecast as the exact integral of the
  CDF's squared distance from the observation's -- the continuous form the
  pinball sum is a numerical rule for (Gneiting and Raftery 2005) -- and reads
  `normalise`'s `qNNN` columns (or the sample table) directly; `crps_from_samples`
  scores an ensemble, each sample at its rank; `crps_observed` is the point
  forecast's reference -- its MAE read as a normal's own MAE and returned as
  the sigma that would carry it, so the MAE times `sqrt(pi/2)` (a point mass's
  own CRPS is its MAE exactly: the factor is the normal-scale convention, not
  the degenerate integral) -- so model and baseline read on one scale.
  Non-finite rows are dropped and rows meaned, as the package scores them.
- **Notebook 06: the skill benchmark, on the bundled MY1 NO2 record.**
  The lightgbm model trained through `do_all` on a `month_ts` split keeps
  its quantiles (`return_quantiles`), so its spread is scored as the CRPS of
  those five levels; persistence and three climatologies are scored as point
  forecasts' references, and a Chronos-2 zero-shot row -- where the
  `foundation` extra is installed -- joins them. The zero-shot model has no
  forecast for its leading context (those rows carry the observed values),
  and a third of the held-out hours fall there, so the final table is
  re-scored on the hours the zero-shot model actually predicts and every
  method is read on that one set: how many hours that excludes, and where the
  window starts, is printed above the table rather than footnoted. The
  expensive calls are memoised with `nm.make_memory`.
- **GUI: window and figures refined.**
  - *Cycles*: `normet.cycle_profiles` (and `plotting.profile_axes`) draws a
    record's mean by hour of day, day of week and month with 95 % confidence
    intervals, as openair's `timeVariation`. The Normalise tab shows observed
    and normalised cycles under the series; the emission decomposition draws its
    diurnal and weekly components as cycles beside the stack.
  - *Readable time series*: a sub-daily record of more than 2,000 points opens
    as daily means; every series is drawn broken at a gap (`style.line`,
    `style.break_at_gaps`), time zones kept.
  - *Polar plot* (Analysis → Polar Plot…): a variable by wind direction and
    speed, wind columns found by name or made from u10/v10.
  - *For print* reads the figure against the journal's guide (width, height,
    smallest and largest text, overlapping tick labels, face), zooms to fit or
    to actual size, and keeps its choices for the next figure.
  - *PDP* panels mark each variable's deciles; whole-valued variables are steps.
    The parity plot becomes a hexbin density past 2,000 points, with n, slope
    and bias in its corner.
  - Hidden tabs draw when shown (`FullWidthCanvas`), covering the
    widget exactly.
  - *Notices* above the results replace "do this first" dialogs, with the step
    on a button; the status bar has a light per step.
  - *Save Results / Load Results / Reopen Last Session*: a whole session (table,
    settings, model, results, command log) in one `.normet` file, drawn again by
    each step's own handler; the last session is kept after every step.
  - *Load Session Script*: a script the command log wrote, run (after asking)
    and brought back into the window, the panel set from its calls.
  - *Methods Paragraph*: what the session ran, written as a paper's Methods in
    the window's language, from each step's call as it ran, with references.
  - *Report Language* (File menu) and `generate_html(..., lang="zh")` /
    `normet report --lang zh`: the HTML report and its figure in Chinese.
  - *Help → User Manual* (F1) opens the bundled manual in the window's
    language; *Keyboard Shortcuts* lists them from the menus.
  - The Assistant's conversation (`chatview`): colours mixed from
    the palette (readable in dark mode), Markdown with shaded code and ruled
    tables, tool calls as one line whose result opens with a click, Ctrl/Cmd ±
    to size the text.
- **GUI in Chinese** (View → Language: Follow System / English / 中文): every
  label, button, menu, tab, tooltip and dialog is translated
  as it is set, figures' texts as they are drawn, while the code still reads
  the English back. Data's own words (column names, backends, file names) and
  the Assistant conversation stay as written.
- **GUI: a Resolution selector** on the Data preview, Normalise, Decompose and
  Rolling tabs (as recorded / hourly / daily / weekly / monthly / yearly):
  the figure is redrawn from period means; the result and its export do not
  change. Steps finer than the record's own are disabled.
- **GUI opens ready to work**: the parameter panel folded (◀ Collapse /
  ▶ Expand Panel, Ctrl+B) and the Assistant open beside the results.
- **Figures in a journal style** (`normet.style`): 7–8.5 pt text, 0.6 pt axes with ticks
  outward, frameless legends, slim colour bars, Okabe–Ito colours with one
  meaning each (observed blue, normalised/synthetic vermilion, context grey),
  formulas set as chemistry writes them (`formula`: NO₂, PM₂.₅, SO₄²⁻), and
  concise date axes (the year once, then the months; panels stacked on one
  time axis dated on the bottom one only). The window applies it at start;
  every plotting function in `normet.plotting`, `normet.causal`'s band plots,
  the HTML report and the MCP figures draw in it whatever the session's
  rcParams. A canvas re-solves its margins at every draw (constrained layout),
  so titles no longer run into the panel above. The parity plot is square with
  a 1:1 line, PDP panels share one y label, and figure texts carry their
  Chinese translations (a formula in a Chinese title is written NO₂).
- **The user manual in Chinese** (`docs/manual/normet_manual_zh.pdf`), beside
  the English one: `normet_manual_zh.tex` is the English book
  translated label for label (tests/test_manual.py holds the two to the same
  chapters, sections, labels and screenshots), built by XeLaTeX with ctex, its
  screenshots of the window in Chinese in `figures_zh/`
  (`NORMET_UI_LANGUAGE=zh make_figures.py`). `build.sh` builds both (`en` or
  `zh` for one). The English book follows the window: the folded panel and the
  open Assistant, Ctrl+B, Resolution, the toolbar's For print…, View →
  Language, and the `data` extra Find stations needs.

- **`join_trajectory_features`** (`normet.io`, `normet`): joins a trajectory
  feature table onto a panel the way the module docstring recommends, so
  scripts and the GUI no longer each write their own `merge_asof`. A row takes
  the latest trajectory to have arrived, less than one release interval before
  it (inferred: the commonest step between one site's successive
  trajectories), so a window whose run is missing stays empty. With a `site`
  column in both frames each row takes only its own site's trajectories and
  other sites' rows are left alone, so sites can be joined one batch at a time;
  a column sent again is replaced. Rows without a time are kept, and times are
  compared as UTC, tz-aware or not.
- **GUI: the rest of Chronos-2.**
  - **Step 3 meteorological decomposition** on the chronos-2 backend, through
    the library's zero-shot path. The emission method stays unavailable there,
    with the reason in its tooltip. Step 3 also gains **Attribution**
    (auto/sequential/Shapley) and **Groups** (`local: t2m, blh; wind: u10, v10`)
    on either backend. The sample count follows the backend, as Step 2's
    already did.
  - **Fine-tuning**: LoRA when peft is installed, else full, with a step count.
    It runs on a worker; upstream's ~500 MB checkpoint copy goes to a
    temporary folder that is removed, not the current one.
  - **SCM Studio ranks donors by similarity**: the cosine of Chronos-2
    embeddings of each unit's pre-cutoff record only, so the effect cannot
    steer the choice. A Similarity tab shows the ranking, and the top N can be
    ticked as the donor pool.
  - **The Assistant reads Chronos-2's covariate-sensitivity check** as its
    model fit, and explains rather than runs an emission decomposition.
- **GUI: Antigravity agy and GitHub Copilot in the Assistant; finishing a
  figure for print.**
  - The Assistant now offers four command-line agents signed in to the
    user's own plan -- Claude Code, Codex, agy and Copilot -- each at the
    models it lists and with an effort to choose.
  - agy's entry for the window is added to its configuration for the
    conversation, enabled only while it answers, and removed when the
    conversation closes. Hooks in its empty workspace deny it any tool but the
    window's. A reply its stream broke off is asked once more on its own.
  - Copilot gets the window's tools alone, with its built-in servers off.
  - Export for Publication now shows the figure itself at its printed size,
    and it can be finished there: the legend placed in a corner or dragged,
    sized, put in columns, framed or not; data lines' width and marker size
    set; panels lettered; a title, label or tick's numbers edited by
    double-clicking. Every change is undone when the dialog closes.

- **Quantile calibration for zero-shot forecasters: `calibrate_quantiles`**
  (`normet.foundation`, exported at the top level, with the
  `CalibratedEstimator` wrapper and the `QuantileCalibration` record, and
  `CalibrationWarning` in `normet.exceptions`). A zero-shot Chronos-2 band is
  only as honest as the weather in its training data -- a record from a
  climate or regime the training set never saw earns a nominal coverage it
  did not buy, and the band is the number a policy question is compared
  against, so it should be checked, not assumed. `calibrate_quantiles`
  works for any estimator that scores with `predict_quantiles` (the
  duck-typed contract plus `prediction_length` / `context_length`, the
  chronos-2 estimator first among them): it lays whole forecast blocks of
  `prediction_length` steps back from `anchor` (up to seven, each with its
  context of rows behind it), so every forecast the model makes is one it
  could actually have made, and scores the held-out errors in the band's own
  5th–95th percentile half-width, so the correction is scale-free across
  heteroscedastic horizons. Each band level's threshold is the
  split-conformal order statistic of the held-out error multiples -- the
  `ceil((n+1) x nominal)`-th smallest, the extra step being the honesty
  margin for a fit made on hold-out data -- passed through a hand-rolled PAVA
  leg so corrected edges cannot cross, and the fit degrades to one constant
  threshold, named `method="constant"` in the result, where the record gives
  fewer than 30 error multiples per level and a per-level quantile is not a
  split. The wrapper's `predict_quantiles` rescales each requested band edge
  about the median to median x threshold x span and returns only the levels
  asked for; the median and every other method delegate to the base model
  unchanged, so nothing existing moves. `coverage` is the cross-validated
  scorecard -- per level the nominal, the uncalibrated and the calibrated
  empirical coverage, each scoring pass fitting its thresholds without the
  blocks it scores -- and `CalibrationWarning` names the level still off
  target by more than `tolerance` (10 points by default, either direction);
  the fit is returned, corrected and labelled, not suppressed, because a
  regime jump the hold-out cannot see is information, not failure.
  Deterministic; numpy/pandas only.

- **`counterfactual(..., calibrated=True)`** (the chronos-2 estimator). The
  counterfactual's p10/p90 are the model's own quantiles, whose nominal
  coverage is only as honest as the weather in the model's training data --
  and the band is what the effect is compared against, so it should be the
  checked band, not the claimed one. `calibrated=True` runs the record's own
  pre-intervention history through `calibrate_quantiles` -- the fit and its
  hold-out both end at the intervention date, the same conditioning the
  projection is made under -- and takes the band through the fitted
  thresholds block by block, the placebo run through the same fit. The
  default stays off and the default path bit-identical: the median is a
  centre quantity the correction never touches, so the roll-forward
  trajectory and `pre_intervention_bias_pct` are unchanged in either mode;
  what changes is the band (`counterfactual_p10` / `counterfactual_p90` and
  `fraction_outside_interval`), and the fit rides along on
  `result.calibration` with its cross-validated coverage table and the
  levels a `CalibrationWarning` names as still off target.
- **Pre-trend diagnostics for synthetic controls: `pre_trend_test`**
  (`normet.causal`, exported at the top level, with the `PreTrend` result).
  The first question a reviewer asks of an SCM is whether the pre-period was
  parallel, and nothing in the diagnostics answered it: `scm_diagnostics`
  reports how close the fit is on average before the cutoff, but not whether
  it is *getting* closer or further as the intervention approaches -- which
  is what a violation looks like when it is about to happen.
  `pre_trend_test(result, cutoff_date)` reads the pre-period residuals
  (`observed - synthetic`) two complementary ways: the OLS slope against the
  period index with its classical t-test (a slow linear drift shows up here
  even when nothing else is alarming), and the RMSPE of the final third of
  the pre-period over that of the first two thirds -- 1 is a stable fit,
  above 1 the residuals grow toward the cutoff (a late fit breakdown shows
  up here while the slope test, diluted over the whole span, stays quiet).
  The `verdict` is a traffic light that reads them together, with the
  numbers in the text: `fail` when the slope is significant at the 1 %
  level (a pre-period that is trending is not parallel), `caution` when the
  slope is borderline or the drift ratio exceeds 1.25, `ok` otherwise, and
  `insufficient` when the record has too few pre-period points for a test.
  `scm_diagnostics` now carries the fit's verdict under a new `pre_trend`
  key (everything it returned before is unchanged), so the assistant's
  SCM reading reports the pre-trend line as well.
- **Event-study plot: `plot_event_study`** (`normet.causal`, exported at the
  top level). The visual half of the pre-trend check: the treated effect drawn
  against *periods since the cutoff* — grey before the intervention, red after
  — so the pre-period points that a credible fit should scatter about zero sit
  in their own colour, and any slope in them is visible before the step that
  is read as the effect. Event time counts panel periods, so a monthly panel
  and a daily one read the same and the points line up row by row with
  `placebo_in_time(...)["ref_band_event_time"]`; pass that frame as `band=` to
  shade the post-period with the placebo band (`ci_lo`/`ci_hi`, or
  `low`/`high`, or `p10`/`p90`). No band is drawn over the pre-period, because
  placebo cutoffs have no pre-period of their own to estimate one from.
- **Spatial diagnostics for the donor pool: `donor_spatial_summary` /
  `spatial_summary`** (`normet.causal.spatial`, exported at the top level,
  with the pure-numpy `haversine` / `bearing` primitives the (since-removed)
  `normet.physics` graph builder used). The weights say how much each donor
  contributes to the synthetic control, not where the donors sit relative to
  the treated unit — and for a policy that acts through local or regional
  processes, a pool clustered on one side of the treated site is a different
  object from one that surrounds it, at the same weights.
  `donor_spatial_summary(panel, donors, treated_unit, *, unit_col, lat_col,
  lon_col, n_sectors=8, weights=None)` places each donor: great-circle
  distance to the treated unit, compass bearing (0 = north, forward azimuth)
  and compass sector, plus the fit's weight when given. A donor with no
  coordinate in the panel gets a row of NaNs and sector `"?"` rather than
  being dropped — a missing fix is itself information.
  `spatial_summary(table, *, n_donors=None, n_sectors=8)` reads the pool:
  the centroid offset and bearing (the donors' (east, north) offset vectors
  averaged — the honest way to average directions, since a mean of angles
  wraps), the per-sector donor counts, and the share of the compass the pool
  actually spans. `scm_diagnostics` now appends the section under a `spatial`
  key when called with `panel=`, `treated_unit=` and the coordinate columns
  present (donors default to the fit's weights' index); without them the
  result is exactly what it was before. It is a diagnostic, not a fitter:
  nothing here changes the weights, and no distance or bearing is fed back
  into the fit. The SCM Studio window gains the matching readout: Latitude /
  Longitude column pickers, a "▶ Show donor layout" button, and a Spatial tab
  with the donors scattered around the treated unit, compass spokes, the
  pool's centroid and sector coverage.
- **Staggered adoption: `run_scm_staggered`** (`normet.causal.batch`,
  exported at the top level). For an intervention that rolls out unit by unit
  (the UK ULEZ 2021 expansion, staggered driving restrictions across cities),
  several treated units each get their own cutoff and their own `run_scm` fit,
  with the *other treated units excluded from every run's donor pool* so one
  unit's intervention cannot leak into another unit's synthetic control. The
  runs (real and placebo) share the one joblib pool `scm_all` uses.
  The result is one row per treated unit — `cutoff_date`, `n_pre`, `n_post`,
  `pre_r2`, `effect` (post-cutoff mean or `sum` of the effect path) and
  `p_value` (that unit's placebo-in-space test at its own cutoff) — followed
  by `mean` / `median` summary rows of the units' effects. The `mean` row's
  `p_value` is the cross-unit permutation test: each donor in turn takes every
  treated unit's role (the full set of cutoffs) and its pseudo-effects are
  averaged the same way the real units' are. The real treated units are
  deliberately not permuted into the reference — their data already carries
  the intervention, and permuting treated identities in a staggered design is
  contaminated by it; the donor-only reference keeps the null honest.
  `cutoff_dates` takes a list aligned with `treated_units` or a dict keyed by
  unit. A unit whose cutoff falls after its last observation is an error, as
  is a treated unit inside `donors`.
- **User manual: a Staggered adoption section** in the synthetic-control
  chapter of both books (`normet_manual.tex` / `normet_manual_zh.tex`, PDFs
  rebuilt). It sets out the staggered reading — each treated unit fitted on its
  own pre- and post-period with the other treated units kept out of every
  donor pool — and, in full, why the cross-unit permutation test's reference is
  donor-only: a treated unit's data already carry the intervention, so a
  staggered design's permuted treated identities are contaminated by the true
  effect (and with two treated units the single non-identity permutation is
  contaminated), while a donor never intervened on draws from the null.
 - **Data Studio: the found stations on a map, picked and fetched together.**
  After *Find stations* the Stations tab draws the sites at their coordinates
  above the table, on a basemap: OpenStreetMap's standard style, Esri's muted
  Light Gray Canvas or Esri satellite imagery --- all key-free, chosen on the
  map's own row and credited under it as their terms ask. A click selects the
  station under the pointer, a drag selects every station inside the drawn box,
  and Command/Control-click adds or removes one; the table mirrors the
  selection and a table selection rings the points, while the search field
  narrows both views. The wheel and the +/− buttons zoom about the pointer,
  the hand toggle (or a middle-button drag) pans, and *Fit map* brings the
  stations back; *Deselect* or Esc empties the selection. A count above the
  map says how many stations the search found and how many are picked (or
  how many a box holds, while it is drawn), double-clicking a station zooms
  to its streets, and a right-click menu selects what the view holds, zooms
  to a station or copies its coordinates. Latitude ticks carry as many
  decimals as the zoom needs. Fetch & merge now takes *every*
  selected station, downloads each with its own meteorology and stacks them
  into one panel-shaped table (``date``, ``site``, the pollutants, the met
  columns), skipping a station that returns nothing and failing only if all
  do; the preview draws one line per station. Points and tiles are in Web
  Mercator, the tiles fetched after the points for the view shown and cached
  under ``~/.normet/osm_tiles``; offline (or without ``requests``) the map is
  the same points on a plain grid. Every network works: all three providers
  carry station coordinates.

- **Data Studio is no longer UK-only**: the Network picker now also offers
   the **EEA** reporting network (all of Europe) and **OpenAQ** (most of the
   world, free API key), and the entry point is renamed accordingly — the
   toolbar button is "🌐 Get data" and the menu is File → Get &Data
   (AQ networks + met)… The window gains a *Source settings* group, shown
   only for the non-UK networks: an ISO-2 country code (both) and an OpenAQ
   key field falling back to `OPENAQ_API_KEY`. EEA stations come from the
   agency's own keyless ArcGIS layer (new `normet.io.eea.list_eea_stations`),
   whose per-station popup names one public Parquet blob per pollutant with
   its year range — the picker prefills from/to from those years and the
   fetch downloads exactly that blob (`fetch_eea_station`), two GETs per
   station. The EEA layer serves the E1a validated dataset, whose UK record
   ends in 2019; the up-to-date country-level bulk path (`fetch_eea_data`)
   is unchanged. OpenAQ finds send the ticked pollutants to the server as one
   union filter (paginated past the 1000-per-call cap). Only the six mass
   pollutants OpenAQ registers (PM2.5/PM10/NO2/O3/SO2/CO) are offered; NO and
   NOx are ticked away for OpenAQ as the adapter's set does not include them.
   The met join is shared: every provider carries coordinates.
- **SCM Studio: the fit's own inference** — five library analyses now run from
  the window. The Fit tab runs the fit's pre-trend test (`pre_trend_test`)
  alongside `scm_diagnostics` and shows its slope, p-value and RMPE drift. The
  new *Fit Checks* tab hosts the checks that act on a finished fit:
  ▶ Pre-trend + event study (the pre-trend verdict with the effect path on the
  event-time axis, `plot_event_study`), ▶ Conformal interval (a finite-sample
  95 % interval for the post-cutoff ATT, `conformal_effect_interval`, with a
  sub-sample control) and ▶ Leave-one-donor-out (`loo_weight_stability`, how
  far the weights and the effect move when each donor is dropped). 'Placebo in
  space' also reports Abadie's RMSPE-ratio test (`rmspe_ratio_test`): the
  treated unit's post/pre RMSPE ratio, its rank and its p-value.
- **Model tab: the holdout on the probabilistic scale** — every trained model's tab now
  carries the point forecast's CRPS reference, `sqrt(pi/2) x MAE` on the held-out rows
  (`crps_observed`): the score a spread forecast must beat to be worth its spread. The
  Chronos-2 tab adds a quantile backtest — one anchored forecast of the last horizon at
  the 10/50/90 levels, scored with `crps_from_quantiles` against the observed tail, the
  median's point reference and the pinball loss at each level (`pinball_loss`), with a
  line saying whether the band beats its own median's reference.
- **Model tab: walk-forward CV** — a `Walk-forward CV` button (with a `CV folds` spin,
  5 by default) retrains the current backend on expanding windows and scores each
  future block with `cv_score`, the honest check on a random split's R²: every test
  hour's neighbours sit in the training rows. The tab gains a `View` selector between
  the split's figures and the folds — an R² bar per fold with the split's value drawn
  across them, a table of each fold's test window and its R²/RMSE/MB, and a verdict
  that says plainly when the split flatters the model. Unavailable for Chronos-2,
  whose check is the quantile backtest above.
- **Events & anomalies box, Events tab** — the library's event detection
  (`anomaly_scores`, `detect_events`) reaches the window: a box under the Trend
  test scores a series — the emission part, the separated long-term trend, the
  weather part or the observed target — with `iqr`, an IsolationForest on lags
  (`isolation`), or the STL residual (`stl_residual`), flags the consecutive
  stretches above `Threshold k` (in IQRs; the forest's own boundary when it
  runs) of at least `Min length` steps, and the new Events tab shows the
  score strip with each flagged window shaded beside a table of the windows:
  start, end, steps, max and mean score, ranked by the maximum.
- **Assistant: cached API prefixes and a reasoning effort for API models** — an
  Anthropic round now marks its tools, system prompt and history end with
  `cache_control`, so a later round of a tool loop reads the prefix at 0.1× the price
  instead of buying it again (measured 43,446 → 15,609 billed-equivalent input tokens
  over a 6-round loop), and the token count adds the cache's write and read back to
  input. The Effort selector, until now the command-line agents', is offered for API
  models too: `auto` (nothing sent) first, then the provider's values — DeepSeek's
  `low`/`high`/`xhigh`/`max`, the others' `low`/`medium`/`high` — sent as
  `reasoning_effort` or `output_config.effort`.
- **Assistant: Up/Down recalls what was sent from the box** — at the first line, Up
  walks back through the last 50 messages sent from it (a repeat after itself kept
  once), and past the newest Down puts back the draft as it was left. Inside a longer
  text the arrows move the caret first, as Qt's own. The history travels in the
  settings; New chat forgets the conversation, not it.
- **Assistant: "Add a server…" names a server of your own in one dialog** — the model
  list's last item asks for the name, the OpenAI-compatible address, the model it
  serves and a key if it wants one, checks them while the dialog is still open, and
  selects `name:model` once they are kept. It writes the same settings **Key…** does,
  so a server added here is edited, or removed, there; Cancel goes back to the model
  chosen before.

### Changed
- **FLAML's default search is trial-bounded, not wall-clock.** `train_flaml`
  (hence `build_model`/`train_model(backend="flaml")`) now defaults to
  `max_iter=30` with `time_budget=-1`, so model selection is reproducible
  for a given seed and data; the old 90 s wall-clock budget returned a
  different model on a loaded node, with nothing in the result saying the
  search was cut short. 30 trials of the default LightGBM search took 14 s
  on a 1,440-row synthetic frame and 64 s on 50,000 rows — at or under the
  budget it replaces on those sizes. Passing `time_budget` explicitly still
  asks for wall-clock search (the default trial cap is dropped); passing
  both applies both, whichever is reached first. The GUI's budget box now
  reads **Search trials** for both trained backends (it was seconds for
  flaml), and the SCM window's per-fit box likewise; saved sessions and
  scripts that carry `time_budget` are read as trials.
- **`multisite_apply` takes `inner_n_cores`.** The model-based multi-site
  drivers already pin each site's own pool single-threaded, but a caller's
  own `func` that resolves `n_cores=None` to the job allocation still opens
  one full pool per site (P × (C − 1) threads on C cores). The new keyword
  is forwarded to `func` as `n_cores`; it is opt-in rather than injected,
  because a generic `func` need not accept that keyword.
- **Theil–Sen on a long record no longer builds n × n matrices.**
  `scipy.stats.theilslopes` materialises two `n × n` difference arrays, their
  boolean mask and the `n(n-1)/2` pairwise slopes: ~11 GB of temporaries at
  n = 20,000 (28 s, measured) and ~19 GB at a three-year hourly record — an
  out-of-memory on a laptop — for a median it could select from the slopes
  alone. `theil_sen` above 4,000 points now builds the same slope multiset row
  by row and selects from it in place: **0.9 s at n = 20,000** and 6.8 s at
  n = 26,280, with the slopes vector (1.6 GB at 20,000) the only large array.
  The slope, the Sen (1968) interval and their rounding are **bit-identical**
  to scipy's, including tied x and an even-sized pairwise set (pinned by
  tests); below the threshold scipy's own path is kept unchanged. The
  residual block-bootstrap's full-record Theil–Sen fit -- run for its
  ``bootstrap_scheme="residual"`` base line -- takes the same path, and so do
  the per-segment reporting fits of ``detect_trend_breaks``, whose segments
  on a multi-year hourly record are far above the threshold. Neither scheme
  now allocates the matrix the per-replicate guard never covered.
- **Documentation reorganised.** The README is now a short overview (capabilities
  table, installation, quick start, links); the material it carried moved to the
  documentation site, which gains Getting started (installation with every extra,
  quick start), a step-by-step workflow page, pages for the desktop GUI, the CLI and
  the MCP server, a notebooks index, and an About section that includes the
  changelog, contributing guide, code of conduct, security policy, citing page and
  roadmap. The README's CLI examples (`normet do-all --config config.yaml`) omitted
  the required input file and `--out`; the CLI page gives the working form. Snippets
  for `wind_to_uv`, `cv_score`, `do_all_multisite`, `make_run` and the `resample_df`
  reference period now match the functions' signatures. New `CITATION.cff` and
  `SECURITY.md`; `CONTRIBUTING.md` documents the CI checks, the 70 % coverage gate,
  the macOS libomp hang, the docs build and the commit conventions; `pyproject.toml`
  lists the Documentation, Repository and Changelog URLs.
- **Opening a large table is ~4× faster.** `read_table`'s blank-row check
  converted every column to text and stripped each cell, so a 1M-row,
  six-column CSV spent 3.1 s of its 9.0 s read proving that five numeric
  columns held no blanks. The mask now asks `isna()` of numeric and datetime
  columns and strips only text columns (3.1 s → 0.36 s on the same frame,
  identical rows), and `parse_dates` skips its day-first probes for a column
  that is entirely year-first (a full-column match; ~0.7 s per million rows).
  Opening that file in the window: **10.9 s → 2.6 s** (the read 9.0 → 2.0 s).
- **`import normet` no longer imports matplotlib's plotting layer.** `normet.causal.bands`
  imported `matplotlib.pyplot` at module level, though only its three plotting helpers
  use it, so every import paid ~0.35 s for the figure stack. The import moved into
  those helpers: a cold `import normet` is **1.53 s → 1.12 s** (median of 7 starts;
  GUI import 1.80 s → 1.65 s), and `sys.modules` after the import no longer holds
  matplotlib. Results are unchanged; matplotlib arrives when a figure is drawn.
- **`import normet` no longer imports joblib.** The four modules that run work in
  parallel imported `Parallel`/`delayed` at module level, pulling joblib's loky and
  cloudpickle stack into every import (~0.28 s of the start-up path once matplotlib was
  gone too). The imports moved into the parallel branches; `import normet` is now
  **0.84 s** cold (from 1.53 s; GUI import 1.80 s → 1.16 s), and PDP/SCM calls import
  joblib when they first parallelise.
- **`normalise` uses `n_cores` on every in-process path.** The batch-reduce path
  (the default with `aggregate=True`) and the vectorised path (quantiles or the wide
  seed table) have no worker pool of their own, so `n_cores` — which sizes the
  per-seed joblib pool on the memory-saving path — was accepted and ignored. It now
  sizes LightGBM's prediction threads (other backends ignore it). 300 resamples of
  the bundled MY1 record take **23.6 s at one thread, 6.4 s at four, 4.5 s at the
  default**; 60 resamples with quantiles **4.9 s → 1.3 s** at four. Output is
  bit-identical (prediction is per-row). This matters on HPC harnesses that pin
  `OMP_NUM_THREADS=1`, where LightGBM would otherwise never use more than one.
- **`ml_predict`'s default chunk size scales with the frame's width.** The fixed
  200,000-row default split a 13-feature, 1.74M-row normalise batch into nine
  predict calls, where one call is 12% faster at eight threads (4.28 s vs
  4.85 s) — the per-call setup is paid nine times and the tail chunk is small.
  The default now derives the row count from the frame's width for a ~256 MB
  float64 payload: ~2.4M rows at 13 features (an ordinary batch predicts in
  one call), ~33k rows at 1,000 features, so a wide frame still chunks. An
  explicit `chunk_size` is unchanged; predictions are per-row and identical.
- **Importing the GUI no longer imports matplotlib.** The figure toolbar
  subclassed `NavigationToolbar2QT`, which pulled in
  `matplotlib.backends.backend_qtagg` — ~1.2 s of a cold start — at
  `import normet.gui.main_window`, before any figure exists. The class moved to
  `normet.gui._toolbar` (still importable from `_widgets`, which loads it when
  a figure widget is built): the window import drops
  **1.51 s → ~1.06 s** and `matplotlib` is absent from `sys.modules` until a
  figure is created. The GUI app itself still sets the Qt backend at launch.
- **The window's start no longer pays PySide6's source scan.** `import PySide6`
  replaces `builtins.__import__` with a hook that reads every later module's
  source to look for `from __feature__ import ...`; a name already in
  `pyside_feature_dict` is skipped. Normet is hundreds of files, pandas and
  numpy among them: importing it after PySide6 measured **6.2 s against 1.1 s**
  in the other order (warm), and the window's own modules added ~1 s more when
  first imported. The GUI entry now gives the hook a mapping that answers
  "known" for every non-Qt module — none of normet's uses the feature switch,
  and PySide6's own modules keep their handling — so the read is skipped. In
  the app's order (Qt → library → window) the start measured **7.4 s → 2.4 s**
  to the constructed window (offscreen, warm); `packaging/launcher.py` applies
  the same patch before its own `import normet`. These are PySide6 internals,
  so the patch is guarded and pinned by `tests/test_startup_imports.py`.
- **`pdp` scores each variable's whole grid in one stacked prediction.** The
  per-feature loop predicted once per grid point, so all 50 points re-paid the
  frame-to-matrix conversion and the backend dispatch. One copy of the frame is
  now stacked per point (blocks capped at ~1e6 rows, so a large training set is
  not inflated by the full grid) and each point's mean/SD is read off the
  result. Three features at one worker **2.6 s → 1.8 s**, all 13 features
  **11.9 s → 7.2 s**; values are bit-identical to the per-point loop. The
  dispatch also moved from loky processes to threads, which share the frame
  and let LightGBM score while holding no lock: three features at
  `n_cores=4` **6.9 s → 1.5 s** — the process pool was slower than serial —
  and the 13-feature panel takes 5.6 s on the default pool. The R package's
  `nm_pdp()` carries the same change (its NEWS).
- **Every export lives in the action bar's Export menu.** The bar carried two export
  buttons and the File menu repeated both, so a command had three homes. One
  **⬇ Export** menu now holds **Result table as CSV…** (Ctrl+E) and the **HTML
  report** submenu of languages, each entry on while the window has what it writes;
  File keeps none of them. The command palette indexes the Export menu too.
- **Ollama is no longer a shipped provider.** LM Studio remains the local one
  (`lmstudio:...`); a server on another port — llama.cpp, vLLM, or an Ollama left
  running — is named with **Add a server…** on the model list, which keeps its
  address in the settings. A model still named `ollama:...` says that no server is
  named `ollama` and points at **Key…** to give its address.
- **The packaged app's start-up card follows the window's theme and language.** It
  was drawn dark and in English whatever View → Appearance and View → Language said.
  The card now reads the stored `appearance` and `ui_language` with Qt alone, before
  `import normet`, and takes the dark or light palette and the Chinese or English
  line — the same two choices the window applies when it starts.
- **`rolling` names its windows `window_01`, `window_02`, …** (was
  `rolling_0`, `rolling_1`, …): counted from 1 and zero-padded, to three
  digits past 99 windows, so the names sort in the windows' order. Code that
  picks the windows with `startswith("rolling_")` needs `window_` now, or
  `normet.window_columns(result)`, new, which lists them in order. Its log
  lines count windows from 1 too. Sessions saved by the GUI with the old names
  are renamed as they are loaded.
- **GUI start-up**: the packaged app keeps matplotlib's font cache between
  launches (PyInstaller's runtime hook rebuilt it every time, ~20 s on
  macOS), shows a splash before loading normet, and `import normet` no longer
  loads scipy.stats or scikit-learn (~1 s); they and flaml are imported in the
  background once the window is up.
- **GUI: the figure toolbar** — 16 pt icons tinted for the theme,
  the bar in the window's colours, and *For print…* (was *Export for
  Publication…*) before the pointer's read-out.
- **GUI: the window can be narrowed** — the result tabs' minimum width no
  longer held it at ~1050 px (~1570 px with the Assistant open): the action
  buttons wrap, the welcome text and cards reflow, and the Assistant's top row
  shrinks. Tabs are named without ①②③ numbers.
- **GUI: the *Trend test* box is now *Trend analysis*** — the box title, its
  button, the status-bar line, the command-log entries, the Assistant's and
  the agent's wording, and the manual's tables and captions all follow. Its
  *Run after each emission decomposition* tick is unticked by default: the
  decomposition's figure answers the question it was run for, and the trend
  is the next question — it starts on purpose, or with the tick on.
- **Packaging: the installers carry the Events step's model methods** —
  IsolationForest (`sklearn.ensemble`) and STL (`statsmodels.tsa.seasonal`),
  plus the AR/ADF submodules the feature engineering imports by name. The
  PyInstaller scan cannot see the `require()` imports, so the frozen app said
  *"'statsmodels.tsa.seasonal' is required but not installed"* although the
  build env had statsmodels; the submodules are named in the spec now, and
  the CI installer builds install the `stats` extra.
- **GUI: the left panel's step bar follows the window's theme** — its local
  tab rule made Qt draw the tab faces with fixed light colours, so the bar
  sat white on a dark window; the rule now takes its colours from the
  palette (`palette(window)`, `palette(base)`), so the six step names stay
  compact and theme-correct in both appearances.
- **GUI: the Decompose page's boxes read shorter** — the description sentence
  under each box title (Multi-scale decomposition, Trend analysis, Events &
  anomalies, Uncertainty decomposition) moved into the title's hover tooltip.
  The Trend and Uncertainty descriptions gain Chinese translations (they had
  shown in English).
- **GUI: the result tabs follow the workflow** — the questions the
  decomposition invites (Multi-scale, Trend, Events, Uncertainty) now sit
  directly after Decompose, with the separate steps Rolling and PDP after
  them: Data, Model, Normalise, Decompose, Multi-scale, Trend, Events,
  Uncertainty, Rolling, PDP. The status bar's step lights follow the same
  order and gain the Events light they were missing (its result existed; the
  light did not).
- **GUI: the multi-scale "Energy by band (σ)" reads per band** — the three
  bars drew in one colour and read as a single block; each band now takes
  the cascade's light-to-dark colour (D_fast the lightest blue, D_slow the
  darkest), and the band panels above the ranking use the same colours.
- **The `gui` extra asks for `PySide6-Essentials`.** The window imports only
  `QtCore`, `QtGui` and `QtWidgets`, but the `PySide6` metapackage also
  installs the add-ons (3D, WebEngine, Multimedia, ...) — hundreds of
  megabytes it never loads. `normet[gui]` and `normet[all]` now depend on the
  Essentials subset; import paths and code are unchanged.

### Internal
- **Start-up guard tests** — `tests/test_startup_imports.py` runs the window's import
  and the layout it opens in (`MainWindow().start_layout()`) in a subprocess and
  asserts that torch, sklearn, flaml and chronos stay out of the wait before the
  window shows. The packaged app draws its splash before `import normet`, so a
  heavy import creeping back into either path would only lengthen that wait.
- **CI: two non-blocking probe jobs for the version upgrades.**
  `probe: numpy 2.x (py3.12)` installs the suite's dependencies and then forces
  `numpy>=2.0` on top of the deliberate `numpy<2.0` pin; `probe: python 3.13`
  runs the same suite on 3.13. Both have `continue-on-error`, so they can
  never block a merge — a failure is the breakage list for the upgrade, to be
  fixed before the matrix widens.
- **CI: Python 3.13 joins the blocking test matrix.** Its non-blocking probe
  job is retired: the probe's first run (the full suite with every extra
  installed, 2026-10-23) passed, so per the execution plan the version
  graduates from probe to a first-class matrix row. `pyproject.toml` gains the
  `Programming Language :: Python :: 3.13` classifier.
- **numpy 2.x support: the `numpy<2.0` pin is lifted** and the matrix now
  resolves numpy 2.x. Two things stood in the way. The probe's breakage list
  (issue #69) held exactly one failure: this test's own CRPS reference
  integral called `np.trapz`, removed in numpy 2.0; it now reads
  `getattr(np, "trapezoid", None) or np.trapz`, which works on both (the
  naively suggested `getattr(np, "trapezoid", np.trapz)` is itself broken on
  numpy 2 — the default is evaluated eagerly). Separately, strict mypy fails
  on three reassignments whose declared shape comes from the pandas stubs
  while the new value comes from numpy stubs that disagree on the shape
  parameter (different pairs fail under 2.2.x and 2.5.x; 2.4.x is clean); the
  three variables now carry an explicit `np.ndarray` annotation, stable
  across every numpy 2.x stub generation. With the pin gone, `pyarrow<26`
  goes with it (it existed only because pyarrow 26 needs NumPy 2, which the
  old pin ruled out), and the `probe: numpy 2.x` job retires. The "generic
  unit" timedelta DeprecationWarnings the probe showed under numpy 2.5 come
  from pandas' own Timestamp/Timedelta arithmetic, not from normet call sites
  — issue #69 carries the attribution.
- **The `[all]` extra kept a `pyarrow<26` cap the NumPy pin's lift had
  already made redundant**: the same workaround existed in both extras and
  only `[gui]` was cleared. `normet[all]` now resolves pyarrow 26+ (and,
  with it, whatever NumPy the rest of the tree wants).
- **The GUI's left panel is built one workflow step at a time.**
  `_build_param_panel` had grown to 420 lines, one straight run of layout from
  Data to PDP; each step is now its own `_build_*_box()` returning the group
  box, and the panel method only lists them in the order the workflow runs in.
  The widgets and their attribute names are unchanged, so nothing that reads
  them had to change: this is a move, not a rewrite.
- **The window's shared names and tick-list helpers moved out of it.**
  `TIME_VARS`, `MET_DEFAULTS` and `DOCS_URL` now live in `normet.gui._constants`,
  and `_checked_items`, `_fill_checklist`, `_set_all` and `parse_groups` in
  `normet.gui._lists`. Both are imported back into `main_window`, so code that
  reads them from there -- the tests do -- is unaffected. They move so a panel
  split out of the window can import them without importing the window itself.
- **The window is assembled from mixins.** The chrome -- menu, tabs, docks,
  status bar, command palette, appearance menu, About -- is
  `normet.gui._shell.ShellMixin`; the left panel is `_panel_inputs` (Data,
  Columns, the CSV loader, the series preview), `_panel_train` (Step 1 and
  fine-tuning) and `_panel_analyse` (Steps 2-5 and multi-scale). `main_window`
  keeps the assembly, the state, the run handlers and `closeEvent`:
  2329 -> 1238 lines. Every method moved verbatim, and every widget is still an
  attribute of the window, so the run handlers and the tests are untouched.
  A mixin inherits `QMainWindow`, so `self.statusBar()` still means something
  when one module is read on its own. `normet.gui` is excluded from mypy
  (`ignore_errors = true` in `pyproject.toml`), so none of this is type-checked,
  and the mixins do not carry a hand-maintained mirror of the window's names
  pretending otherwise.
- **`_wrap_row` became `_widgets.wrap_row`.** The normalise box and the
  trajectory window each had their own copy, identical down to the margins.

### Performance
- **Nested thread pools in the multi-site drivers.** `do_all_multisite` and
  `decompose_multisite` run a process pool across sites, and each worker
  resolved `n_cores=None` to the whole allocation: P concurrent sites opened
  P full LightGBM/resampling pools inside one allocation, i.e. P × (C − 1)
  threads on C cores, with nothing in the call to signal it. With more than
  one site each site now runs its model training, resampling and
  normalisation calls single-threaded, so the outer pool is the parallelism;
  a one-site call keeps the callee's own default.
- **One predictor thread per parallel worker.** `pdp` and
  `normalise(memory_save=True)` run one Python thread per variable/seed, and
  each prediction then opened its own LightGBM pool sized from the OpenMP
  defaults (three variables × eight cores = 24 threads). They now pass
  `num_threads=1`; LightGBM prediction is bit-identical across thread
  counts, so only the contention goes.
- **Batched process-pool dispatch in the causal bootstraps and the multi-site
  drivers.** joblib's process backend pickles the callable *and what it
  closes over* once per task; every bootstrap replicate, placebo, SCM unit and
  per-site run closed over the whole panel and shipped its own copy — on a
  48 MB frame over 40 tasks, ~1.9 GB of pickling. All eight `Parallel` call
  sites now pass a `batch_size` equal to the per-worker task count, so a
  batch's tasks share one pickled closure. Measured on that frame with four
  workers: 2.0 s → 0.20 s.

### Fixed
- **A dateline-crossing source box matched nothing.** The bbox test was
  `lon >= lon_min & lon <= lon_max`, so a region written the natural way for
  the Pacific -- `(170, -10, -170, 10)`, meaning 170°E to 170°W -- covered
  no longitude and every residence fraction over it was silently 0. A box
  whose `lon_min` exceeds `lon_max` now wraps (both sides match), and the
  overlapping-region warning treats its two sides as one region too.
- **Residence fractions counted endpoints, not trajectory time.** The
  docstring promised the fraction of time inside a source region, but a
  tdump written every 3 h gave a 1-h step the same weight as a 3-h one (a
  synthetic 1-h + 3-h path: 0.17 by endpoint count against 0.067 by time).
  Uneven spacing is now weighted by the time each endpoint represents
  (trapezoid); evenly spaced output -- including the hourly default that
  `hyts_std` writes -- keeps its numbers exactly. `traj_inflow_deg` is also
  documented as the bearing from the receptor toward the air's origin, not
  the local arrival direction.
- **`join_trajectory_features` used one release interval for every site.**
  The default tolerance was the commonest step across all sites' successive
  trajectories: with a 3-hourly and a 6-hourly site the mode is 3 h, so
  every second 6-hourly window stayed empty and its hours took no
  trajectory. When both frames carry a `site_col`, each site now stands on
  its own release interval (a site with a single trajectory still matches
  only its exact time).
- **`analyze_lag` kept ±inf and warned on tiny series.** `pd.to_numeric`
  passes ±inf through though the docstring promises non-finite values are
  dropped, and one inf turns every ACF/PACF/CCF value into NaN; inf is now
  read as missing. A target with fewer than 3 finite observations raised
  NumPy divide warnings from `acf`/`pacf` rather than saying what was wrong;
  it now raises `ValueError`. The `driver_lags` docstring warns that the
  bands are per-lag: with `2 * max_lag + 1` lags tested, a few exceed them
  by chance on unrelated series (about 3 of 50 at `alpha=0.05`).
- **`add_lag_features` silently truncated a fractional lag.** `int(1.9) ==
  1` turned `lags=[1.9]` into a one-row shift; non-whole lags now raise
  (integer-valued floats such as `2.0` are still accepted).
- **`make_memory(bytes_limit=...)` raised `TypeError` on joblib 1.5.** The
  size cap has never been a `Memory` constructor argument; the handle now
  applies it through `Memory.reduce_size`, which deletes the oldest entries
  until the store fits (a single item larger than the cap leaves the store
  slightly above it).
- **The on-disk caches served results written by an older release.**
  `normalise(cache=...)` and `train_model(cache=...)` keyed on data and
  config only, so after an upgrade the same script silently reused what the
  previous code wrote. The installed package version now joins both keys,
  together with the installed versions of the packages whose code can change
  a result (`dependency_versions`: LightGBM, FLAML, XGBoost, scikit-learn,
  numpy, pandas, scipy), so a backend or numeric-library upgrade also
  retrains rather than serving the old result. A source change that keeps
  the version (an editable checkout) is still not covered; the `cache`
  docstrings say to clear the directory for one.
- **A `conditional_on` callable joined the `normalise` cache key by its
  `repr`.** `repr` names the function object's address: a fresh run never
  hit the entry, and — the silent direction — a closure whose captured
  value moved kept the same key, so the cache served the draws of the old
  filter. Callables are now fingerprinted with `callable_hash`
  (cloudpickle bytes of the code and captured state, plus the source text;
  `repr` only when cloudpickle cannot serialise the object). The same
  defect covered long iterables (an ndarray or Series `repr` abbreviates
  its middle: two filters differing only there shared a key) and sets
  (their `repr` order follows the per-process string hash, so the same
  condition missed after a restart). Conditions are now hashed by content.
- **Two resample pools differing only in a served non-covariate column
  shared a cache entry.** The `normalise` cache key hashed only the pool
  columns that were also covariates, but a pool serves whichever of its
  columns are in `variables_resample`, and that list is not validated
  against `covariates`. Served columns now join the hashed set.
- **Overlapping autosaves corrupted the kept session.** Each step's autosave
  wrote through the same `<last_session>.part` path before replacing it. Two
  steps finishing inside one dump (a large session takes seconds) let the
  second write truncate and keep writing the file the first had already
  renamed into place, so the session the window opens on its next start was
  a mix of two dumps. Each write now owns a temporary file; the last
  completed one lands whole.
- **The multi-scale decomposition was not reproducible across processes.**
  Its three scales were seeded with `seed + hash(name) % 1000`, and Python
  salts str hashes per process: the same seed drew different weather for
  the same run after a restart, so the logged `compute_multiscale` command
  replayed to different numbers (and two scale names could share one
  offset). The offsets are positional now (`seed`, `seed + 1`, `seed + 2`).
- **A `conditional_on` filter column outside the resampled set was invisible
  to the `normalise` cache key.** The key hashed only the resampled columns
  of the pool, but the filter selects rows by its own column's values, and a
  caller's `resample_df` may carry that column ("season", a wind sector)
  without it being resampled. Two pools differing only there shared a cache
  entry, so the second call returned the first pool's draws. The filter
  columns now join the hashed set.
- **`resolve_config` handed the caller's own config back.** When no keyword
  overrode a field, the function returned the instance it was given, and
  callers resolve derived values onto that result: `normalise` writes the
  features auto-detected from the model into `_cfg.covariates`, and
  `do_all`/`decompose` write the backend-dependent `n_samples`. Those values
  leaked into a config the caller may reuse -- with another model the stale
  feature list was wrong, with another backend the stale sample count skipped
  the per-backend default. The result is now always a fresh dataclass.
- **A NaT index entry entered the Theil–Sen time grid as int64's minimum.**
  `trend`, `theil_sen` and `detect_trend_breaks` converted the datetime
  index to nanoseconds; NaT became about −2.5e14 days, tilting every
  pairwise slope. A row with no timestamp is now dropped and counted in
  `n_dropped`, like a missing value.
- **An undefined placebo statistic read as maximal significance.** In
  `rmspe_ratio_test` a treated ratio of NaN (zero pre-RMSPE, an empty
  period) made every `>=` comparison False and returned `p = 1/(n+1)`;
  `placebo_in_space`/`placebo_in_time` did the same for a NaN observed or
  placebo statistic and counted all-missing placebos in the denominator.
  All three now return NaN when the test cannot run and count only finite
  statistics otherwise.
- **`rolling` and `decompose` had the same config-override defect.** Both
  accepted real-valued keyword defaults (`n_samples=1000`, `window_days=30`,
  `rolling_every=1`, `seed`, `n_cores`, `method="emission"`, ...) and passed
  them to `resolve_config`, which treats every non-`None` keyword as an
  override -- so a `RollingConfig` or `DecomposeConfig` handed in by the
  caller was silently reset to those values. Every such parameter now defaults
  to `None`; `rolling` resolves it against an empty `RollingConfig` when none
  is given, and `decompose` keeps the old unfiltered construction in that
  case, so an explicit `target=None` still raises. Tests drive a config
  whose `n_samples`, seeds and `method` differ from the defaults and assert
  the config wins.
- **`do_all` / `do_all_unc`: a config was silently ignored.** Their keyword
  parameters defaulted to real values (`backend="flaml"`, `split_method="random"`,
  `train_fraction=0.75`, `seed=7654321`, `n_models=10`, `confidence_level=0.95`),
  and `resolve_config` treats any non-`None` keyword as an override. A caller who
  put `backend="lightgbm", split_method="ts", train_fraction=0.6, seed=1` in a
  `SingleConfig` actually ran flaml on a random 0.75 split; `do_all_unc`
  likewise reset `n_models`/`confidence_level`. The parameters now default to
  `None` ("not given"), which leaves the config -- or the dataclass default --
  in place (`do_all`/`do_all_unc` hand `resolve_config` an empty config when
  none was given, so a `None` keyword never reaches the dataclass). A call
  that names neither a target nor a config still raises, rather than silently
  fitting a column called `"value"`. The
  ensemble's weights also came from the **training** row of `modStats` (its
  first row) rather than the held-out test split, so members were weighted by
  their resubstitution R²; they now use `set == "testing"`, falling back to
  `"all"` when no test split exists.
- **`decom_emi` built the emission series from the observations.** `emi_total`
  was `result.get("hour", observed)`, so a supported model without an `hour`
  feature (a subset of the calendar variables) returned the raw concentrations
  as the emission part, and a trend on it described the observations. It is now
  the fit with the last *present* calendar variable held observed. The
  components are likewise differenced against the previous present variable:
  the hardcoded `hour->weekday->day_julian->date_unix->base` pairs skipped
  every step whose neighbour was absent, leaving `hour` at the whole nested
  prediction and the named parts unable to reconstruct `emi_total`.
  `decom_met` with a pre-trained model and no `covariates` now generates the
  model's calendar features before filtering its feature list, as `decom_emi`
  already did; otherwise they were dropped from the resampling list and an
  AutoML backend predicted them as zero. The components are true increments:
  each is the next nested fit minus the previous fit (kept aside rather than
  read back from the frame, which by then held the increment), so they sum to
  `emi_total` for any set of present calendar variables.
- **The jackknife band used a variance factor for fits that never ran.** The
  standard error divided by the number of nominal donors `n`, but a failed
  delete-one fit leaves `m < n` columns in the jackknife table; the
  `(n-1)/n` factor then inflated the band for replications that contributed
  nothing. The factor now counts the estimates actually computed, `(m-1)/m`.
- **`pre_mape` went NaN on one zero observation.** A pre-period observation of
  zero has no percentage error; it was replaced by NaN and averaged with
  `np.mean`, so a single zero made the whole diagnostic NaN. The mean now runs
  over the non-zero observations, and is NaN only when all are zero.
- **OpenAQ `locality` was stored as a dict.** v3 returns
  `"locality": {"id": ..., "name": ...}`; `openaq_locations` put the object
  itself in the `city` column, which downstream text filters and equality
  checks cannot read. The name is extracted (the older string form still
  passes through).
- **`normalise` and duplicate timestamps / missing model features.**
  `aggregate=False` called `DataFrame.pivot`, which raises "Index contains
  duplicate entries, cannot reshape" on repeated dates; the rows are now
  averaged per date first. The batch-reduce path built one result row per
  *input* row, so with duplicate dates its shape (and observed average)
  depended on the memory setting; it now groups by date like the other paths.
  A covariate the model needs but the frame lacks was dropped in silence by
  `check_data` and then filled with zeros by the backend; `normalise` now
  raises `ConfigError` naming the missing columns.
- **`ml_predict` swallowed its own "no features" error.** The
  `ValueError("No model features found in newdata")` was raised inside the
  `try` that catches everything, so a frame missing every feature the model
  names fell back to predicting on *all* its columns; for LightGBM that
  reindexed to the feature names, filled them with zeros and returned
  confident nonsense. Only a model whose feature names cannot be read at all
  falls back now.
- **CRPS with tied quantile values was understated.** When several levels
  share a forecast value the CDF jumps there from the *lowest* to the highest
  level; `_row_crps` kept only the highest, so the interval below the tie
  started from the wrong height and the score came back at 0.2117 where the
  exact value is 0.4417 (hand-integrated). Both limits are tracked now.
- **`detect_trend_breaks`: a NaN won the split search.** The vectorised SSE
  helpers divided by a candidate piece's centred `sxx` without the guard the
  scalar helper uses; duplicate timestamps made it zero, the piece scored
  NaN, `argmin` picked it, and NaN propagated through the BIC and bootstrap
  gates (`sse_segmented=nan`, `n_segments=2`, `significant=True`). The guard
  is now in both helpers, and a non-finite gain is skipped.
- **Harmonic counterfactual: wrong band and tz-aware records.** The fields
  named `counterfactual_p10`/`p90` used ±1.645 σ -- the 5th/95th percentiles
  -- so an "80 %" band actually carried 90 %; they now use ±1.2816 σ. The
  documented string dates parse naive and were compared with a tz-aware
  `full_series` index, raising `Invalid comparison between dtype=datetime64[ns,
  UTC] and Timestamp`; they are now read on the index's clock.
- **`modStats` / `Stats` on nullable or text columns.** A nullable
  `Int64`/`Float64` column with `pd.NA` (or numeric text) arrives from
  `to_numpy` as object, and `np.isfinite` raises `TypeError`; both are
  coerced to float with missing values as NaN before scoring.
- **`process_date` on mixed UTC offsets, and `impute_values` on nullable
  integers.** A column spanning a daylight-saving change has two offsets;
  pandas 2 left an object column (with a `FutureWarning`) and pandas 3 raises,
  so `process_date` could not use it -- it is now read on UTC, and a column
  named `date` outranks one named `time` when both parse. `fillna` of a
  fractional median on an `Int64` column raised "Invalid value '1.5' for dtype
  'Int64'" (integral medians happened to work); the column is converted to
  float when the fill needs it.
- **`time_series_cv` counted the gap once per split.** `n_splits *
  test_size + gap * n_splits` refuses runs whose oldest fold still has
  training rows (30 rows, 5 splits of 5, gap 2: 35 >= 30). Only the oldest
  fold's gap can empty its training set, so the check is
  `n - n_splits * test_size - gap < 1`.
- **`find_dates` read the wrong column and could lose the date.**
  - A `time,date` header picked the clock column by header order: its
    "13:00" values were read as *today*, and inserting the result over the
    real `date` raised "cannot insert date, already exists". Candidates are
    now tried in name order (`date` before `time`) and only accepted when
    their values parse -- but a named column keeps its place with a minority
    of unreadable rows left `NaT`, so one typo does not make the whole table
    lose its times (or pop a modal "No times found" in the window).
  - A full-date column sitting beside redundant `year`/`month` columns was
    treated as a day-of-month part and every date came back `NaT`. It is
    only a part when its values are numeric days.
  - A table holding only a clock ("13:00") silently carried the day it was
    read; it now raises in words instead of dating the rows today.
- **ERA5 cache keyed only by site and date.** Asking for one variable and
  then two reused the one-variable CSV (the second variable missing), and a
  moved site reused the old coordinates' meteorology. The filename now
  carries a fingerprint of the sorted variables and the coordinates.
- **`load_model` of a file path looked inside the file.** It always passed
  `filename="automl.joblib"`, so the path `save_model` had just returned was
  read as a directory -- and a directory holding both names loaded the wrong
  model. A file path is now passed to the backend with `filename=None`.
- **Quantile calibration: wrong multi-band fits, NaN errors, and a first
  block that could abort the fit.** Four defects in
  `normet.foundation.calibration`, found by auditing the fit end to end:
  - `_pava` read each level's regression *weight* (the pool size behind its
    threshold, ~169) as a run of output entries. Two bands' thresholds
    `[0.907, 1.948]` came back `[0.907, 0.907]`, and a merged block left the
    tail uninitialised — so a `quantiles=(0.1, 0.5, 0.9, 0.95)` fit corrected
    the 95 % band with the 90 % threshold. Blocks now carry their entry count.
  - A missing held-out target was scored as a NaN error. The conformal
    threshold is an upper order statistic, so enough NaNs made it — and every
    corrected edge — NaN; fewer NaNs silently understated both coverage
    columns. Missing observations are now excluded from the scored set.
  - A `ValueError` on the oldest block (a gap at the record's start, a record
    just longer than one context) aborted the whole fit although every younger
    block was valid; a block truncated by the record's end likewise discarded
    all younger ones. Both now skip that block and try the rest, raising only
    if none worked.
  - `empirical_uncalibrated` compared each step's error to the block's
    *median* band edge, scoring a lead-invariant band the model never made (a
    band whose width varies with lead — the normal case — read as more
    calibrated than it was, while the calibrated column beside it was scored
    per step). Hits are now accumulated at each lead's own edges.
- **Chronos-2 counterfactual and ICN: wrong units and rejected inputs.**
  - `counterfactual`'s `pre_intervention_bias_pct` divided by the record
    mean without `abs`: on a negative-valued target (temperature, an anomaly,
    a flux) a near-perfect placebo read as millions of per cent, while
    `net_impact_pct` beside it was already right.
  - `counterfactual(..., quantiles=(0.1, 0.9))` raised `KeyError: 0.5` from
    inside the roll-forward, because the projection always walks on the
    median. It now validates the levels (three or more, median included) and
    names the requirement; the parameter is documented.
  - `Chronos2Estimator._check_index` accepted a uniformly *descending*
    index (its steps are all equal) — every caller slices the past by
    position, so the counterfactual would have conditioned on the oldest
    rows — and rejected month-end/quarter/year indexes, whose nanosecond
    steps differ although they are uniform in the unit the horizon counts.
    Order is now required; a calendar frequency is accepted.
  - `normalise_in_context` inferred every non-calendar covariate as
    meteorological, categoricals included: the A2 support check then read a
    site label with `dtype=float` and raised on the first anchor. The pool is
    now the numeric columns; a categorical covariate stays a factual
    covariate, and `MetPool.support_check` skips non-numeric columns.
  Two docstrings claimed behaviour the code did not have: `to_regular_index`
  said it interpolates covariates (it leaves the restored rows NaN, which the
  input builder fills with the context mean), and `use_calendar` said it
  appends the six calendar covariates (it includes the ones the frame carries;
  add them with `add_calendar_covariates`).
- **`date_unix` and the cycle picker read any datetime resolution as time.**
  pandas 2.x preserves a non-nanosecond unit (`datetime64[s]`/`[ms]`/`[us]`,
  which `read_parquet` hands back), and integer conversion counts in that unit:
  a second-resolution column produced `date_unix` ≈ 1.7 instead of ≈ 1.7e9 —
  nine orders of magnitude lost from the trend feature, with no error — and
  `usable_cycles` read a daily record's step as 8.6e-5 s and offered it an
  "hour of day" profile it cannot show. Both convert to nanoseconds first.
- **A file that cannot be read is named in the dialog.** Every Load dialog showed
  the reader's own sentence as the whole message; pandas' errors often name no file
  ("No columns to parse from file"), and the window's phrase-by-phrase translation
  could bend a library's `"{s0}: {s1}"` sentence. The first line is now
  "Could not read <name>."; the reader's words keep a line of their own.
- **The HTML report build says it is running, and a failure is shown.** The status
  line and a wait cursor are painted before the figures are drawn (scipy's first
  import can be most of the wait), and a build that raises says "Could not build the
  report." in a box instead of leaving a traceback in the terminal.
- **A Chinese name in a figure gets the Chinese face** even when no catalogue entry
  translates it — a factor, site or column the analyst wrote in Chinese is data, and
  `localize_figure` now gives it the fallback font rather than drawing boxes.
- **A light/dark switch now reaches the parameter panel and the welcome cards.**
  Qt changes the application palette, but a plain container keeps the palette it
  resolved at its last polish, and a style sheet's `palette(role)` is resolved when
  the sheet is applied — the welcome cards' `palette(base)` stayed white on a dark
  window. A theme change now clears inherited palettes and re-applies the sheets that
  name a palette role before the `themeChanged` signal is sent.
- **Worker pools were sized from the machine, not the allocation.**
  Nine parallel sections (normalise's threaded path, PDP, rolling,
  decomposition, placebo-in-space, effect bands, staggered/batch SCM and
  multisite) sized themselves with `(os.cpu_count() or 2) - 1`.
  `os.cpu_count()` reports the host, not the allocation: inside a 4-core Slurm
  job on a 32-core node it returns 32, so those sections asked for 31 workers
  on 4 cores. normet-r has resolved this correctly for a while via
  `.nm_available_cores()`; the Python package had no affinity, scheduler or
  cgroup awareness at all.

  New `normet.utils.available_cores()` takes the minimum of `sched_getaffinity`,
  `SLURM_CPUS_PER_TASK` / `SLURM_CPUS_ON_NODE` / `NSLOTS` / `PBS_NUM_PPN` /
  `NCPUS` / `LSB_DJOB_NUMPROC`, the cgroup v2 `cpu.max` quota (v1
  `cfs_quota_us` fallback) and `os.cpu_count()`, so a 4-core batch gets 4.
  `default_workers()` is that minus one for the parent process, and
  `resolve_workers(n)` returns an explicit count unchanged — every former call
  site now goes through it. `OMP_NUM_THREADS` is deliberately *not* consulted:
  it caps threads per process, and users set it to 1 precisely to stop BLAS
  oversubscribing underneath these pools.

  No published result changes: the default `normalise()` path batches
  sequentially and only logged the worker count.

- **OpenAQ adapter: fetches came back empty for UK/EEA-sourced records.**
  Live verification (2026-10-23) against the `/parameters` endpoint showed
  each pollutant registered under several `parameters_id`s that differ by
  unit family — ids 1-6 µg/m3 (what EEA-sourced records, e.g. the UK AURN,
  use), ids 7-10 ppm, ids 15/32/101/102 ppb — and the adapter's single-id
  map held only the ppm ids for no2/o3/co/so2, so those sensors were never
  found. A slug now resolves to its full id family with the mass id first:
  sensor lookup takes µg/m3 when both exist, values arrive on the same scale
  as the UK/EEA adapters, and ppm-only locations still work (unit as
  reported). Same pass, same endpoint: a location that never reported data
  carries `datetimeLast: null` and crashed the locations parse; `limit`
  above 1000 is a hard 422 so it is now capped and `openaq_locations` walks
  the `page` cursor (`offset` is silently ignored); several slugs can go out
  as one union filter, which the Data Studio's station find now uses.
- **`do_all(backend="chronos-2")` refused the meteorology its own error
  message tells you to pass.** The shared `covariates must be provided` guard
  ran before the backend dispatch, yet the zero-shot branch documents its
  weather as passable through `variables_resample` instead of `covariates`
  (nothing is trained); a call in exactly that documented shape died at the
  guard before reaching the check that owns the error. The branch now
  dispatches first, and hands `prepare_data` the resampled columns (the union
  with any named covariates) so the frame carries what the de-weathering
  conditions on -- the covariates-only and both-provided calls prepare the
  same columns as before.
- **Packaged app: Data → Find stations failed with "'rdata' is required but
  not installed"**. The data downloaders (requests, cdsapi, rdata) are
  imported by name at run time, which PyInstaller cannot see, and the build
  did not install the `data` extra; both are fixed, and `build_dmg.sh` stops
  if they are missing.
- **Dates whose UTC offsets differ are read as UTC.** Local time across a
  daylight-saving change (`+00:00` in winter, `+01:00` in summer) has no one
  time zone to keep: pandas 3 refused such a CSV at load ("Mixed timezones
  detected"), and pandas 2 loaded the dates as objects -- with a FutureWarning
  -- that training then refused ("Tz-aware datetime.datetime cannot be
  converted to datetime64 unless utc=True"). `to_datetime_coerced`, which every
  date-taking entry point and the GUI's logged script use, now converts them to
  UTC, each value by its own offset; a value with no offset among them is read
  as UTC. A column with one offset throughout keeps it, and an explicit `utc`
  is left to pandas.
- **GUI: a CSV of zoned dates with one that did not parse would not load.**
  Dates in `...Z` parse tz-aware, an unparseable one becomes NaT, and with
  both matplotlib could not convert the data preview's axis: the error stopped
  the load half-way. The preview now leaves out rows without a date.
- **Transport Studio's join handed rows trajectories that had not arrived, and
  filled rows no trajectory covered.** "Send to main window" joined with
  `merge_asof(direction="nearest")` and no tolerance: 04:00 and 05:00 took
  06:00's trajectory, and two days of trajectories filled all 240 rows of a
  ten-day panel. It now uses `join_trajectory_features`; a row none matches
  stays empty, and the log says how many rows took one.
- **Transport Studio reported a join that had not happened.** With site names
  that differed from the data's (`Marylebone` vs `MY1`) no column was filled,
  yet the log said "Merged 9 transport feature column(s)". It now says which
  sites the data has and leaves the data as it was. Sending features a second
  time gave `traj_*_x` / `traj_*_y` pairs in place of the columns; they are now
  replaced. A date that did not parse (`Merge keys contain null values`) or a
  tz-aware one (a CSV in `...Z`) stopped the join; both now go through.
- **`build_trajectory_features` kept one start height of several.** A run with
  starts at 100, 500 and 1500 m came back as one row, the 1500 m trajectory's:
  rows were de-duplicated on the receptor time alone. Each height now has its
  own columns (`traj_dist_km_500m`, ...), and tdumps that start from different
  places are refused instead of interleaved.
- **`run_back_trajectories` could return an earlier run's trajectory.** In a
  reused `work_dir`, a run that failed left the last call's `tdump` of the
  same name in place, and it was read as this run's: (10N, 20E) came back with
  London's trajectory. The file is now removed before each run.
- **`run_back_trajectories` with tz-aware times** raised in the met-file
  filter ("Cannot compare tz-naive and tz-aware"), and would have started each
  run at local wall time; times are now converted to UTC, HYSPLIT's clock.
  A receptor time off the hour now passes its minutes to `CONTROL` and its
  tdump name, rather than running at the hour; repeated times run once.
- **`run_back_trajectories` ran times no met file covers**: each was handed
  every file and failed on its own (240 failed runs for a January panel given
  June's GDAS1). They are now skipped with one warning.
- **Transport Studio's Cancel did not stop HYSPLIT, and quitting could crash.**
  Cancel only detached the task, which went on starting runs (7 to 30 in
  3 s); quitting left that thread running ("QThread: Destroyed while thread is
  still running"). `run_back_trajectories` takes a `stop` event that kills the
  run in progress; Cancel and closing the window (or the main window) set it.
- **Transport Studio, smaller things.** It checks that the met files cover
  the receptor times' backward windows before running, names the missing
  GDAS1 weeks and sets the download range to them; the range follows the
  data's dates (it was the last week's), and a download of more than four
  weekly files is asked about first. Met files already on disk can be used.
  Both sections can null trajectories cut short (`min_hours`). A source region
  or receptor row that is not one (lon_min above lon_max, a missing name,
  text for a number) is named in a message instead of skipped silently. The
  feature count no longer counts the `site` tag.
- **GUI: figure toolbar icons after a light/dark switch.** matplotlib draws
  them once, in the palette of the moment, so after switching themes with a
  window open they were white on the light bar. They are now drawn again when
  the palette changes.
- **GUI: command log and figures for print**.
  View → Command Log lists every action that decides a result as the normet
  call that repeats it -- opening a table, training, normalising,
  decomposing, rolling, partial dependence. An entry is written from the
  arguments the step actually ran with, and only once it succeeded. File →
  Save Session as Script… writes the log as a Python file; the test suite
  runs that file and checks it reproduces the window's model data and
  normalised series exactly. Every figure's toolbar gains Export for
  Publication…, which lays the figure out at a journal's column width (Nature,
  Elsevier, ACS presets, or custom) with its lettering in points, previews it
  at printed size, and saves PNG, TIFF, PDF, SVG or EPS on a white page at
  exactly that width.
- **GUI: the Assistant** (View → Assistant, Ctrl+Shift+A). A language model works in the window with ten tools: it reads
  the table, the model's fit, the normalised series and the decomposition
  (`normet.agent.readings`), and runs train, normalise and decompose as their
  buttons do. A proposed target and predictors come as a card the analyst
  applies; nothing changes until they do. It runs on API models through
  `normet.agent.llm` (Anthropic's Messages API or any OpenAI-compatible one,
  Ollama included; standard library only), with keys from the macOS keychain or
  the environment. It also runs on Claude Code or Codex signed in to the user's
  own plan, served the window's tools over MCP on 127.0.0.1
  (`normet.agent.mcp_http`) with no shell or files of their own.
- **`normet-mcp` and `normet.agent`: normet for AI assistants**. `normet.agent` is a tool layer with three parts:
  - text readings of a table, a model's fit (`modStats` on the held-out rows,
    feature importance), a normalised series (means by year or month), a
    decomposition, a synthetic control (`scm_diagnostics`) and a
    cross-validation;
  - do-all, decompose, SCM and cv jobs, each a `normet` CLI command run in its
    own process and folder, its command line kept as its record;
  - figures and the HTML report of a run.

  `normet-mcp` (extra `[mcp]`) serves these tools over the Model Context
  Protocol to Claude Code, Claude Desktop and other clients. Its instructions
  ask the assistant to propose the predictors and the donor pool for the user
  to confirm, and to quote only numbers the tools return. Files are read only
  under `$NORMET_MCP_ROOTS`.
- **GUI: light and dark appearance, command palette, welcome page**. The window and its figures follow the system's
  light/dark mode, or View → Appearance pins one (Qt 6.8+). Figures are still
  drawn in matplotlib's light colours and recoloured for a dark window; what
  the figure toolbar saves is always on a white page. Ctrl+K (⌘K) finds any
  menu command or result tab by typing. Before a table is open, the Data tab
  shows the examples, the recently opened tables and the data studios.
- **`decom_met`: feature groups and Shapley attribution.** `groups=` attributes
  the meteorological features in named groups -- e.g. `{"local": met_cols,
  "transport": traj_cols}` -- with one result column per group, and
  `attribution="shapley"` averages each feature's or group's marginal effect
  over every order it could be fixed in, instead of fixing them one at a time.
  The sequential split depends on the order: on the bundled MY1 transport case
  the summed trajectory contribution had a standard deviation between 4.2 and
  5.6 ug/m3 depending only on the order, and the top-ranked feature -- which
  sets the default order -- changed between refits. Shapley values are exact
  (all `2**k` coalitions, up to 10 features or groups -- four normalisations
  for two groups) or, with `n_permutations=`, sampled in antithetic pairs;
  every coalition is normalised once and with the
  same seed, and the contributions add up exactly to `prediction - emi_total`
  whichever way they are split. Groups default to Shapley; without groups the
  default stays sequential, and those results are unchanged to the bit. The
  chronos-2 path (`decompose(backend="chronos-2")`) takes the same options.
- **`normalise`: `resample_pools=` draws chosen variables from their own pool.**
  A pool's columns name the variables drawn from it -- whole rows at a time,
  independently of `resample_df` and of the other pools. With a single pool
  every contribution is measured against the *average* conditions in it, so a
  transport term is an anomaly with a mean near zero; `{"transport":
  clean_hours[traj_cols]}` measures transport against a reference air mass
  instead. Each pool has its own random stream, derived from its name, so a
  variable's draws do not move when other variables are fixed -- `decom_met`'s
  differences stay paired -- nor when other pools are added or renamed.
  Without pools the draws are unchanged, and results are bit-identical on
  every execution path.
- **Notebook 05: transport vs local attribution.** On the bundled MY1 case:
  one transport-aware model scored on a blocked split, the grouped Shapley
  split into `local` and `transport`, the two fixed orders it averages, the
  two-model difference of notebook 04 for comparison (correlation 0.59 with
  the grouped transport term, 40% of its amplitude), and a clean-Atlantic
  reference pool that turns the transport anomaly (mean -0.03 ug/m3) into a
  contribution (mean +2.70 ug/m3). Notebook 04 stays as the paper's
  reproduction.
- **`decom_met` / `decom_emi` forward `resample_df`, `resample_pools` and
  `conditional_on`** to every `normalise` call. `decom_met` previously passed
  `resample_df=None` whatever it was given, unlike normet-R's
  `nm_decom_met`. The chronos-2 path refuses all three rather than ignore them.
- **Trajectory quality columns and `min_hours`.** `trajectory_features` /
  `build_trajectory_features` / `run_back_trajectories` now emit
  `traj_n_endpoints` and `traj_age_max_h`, and take `min_hours`. A trajectory
  that HYSPLIT ended early (met files ran out, or it left the domain) used to
  be indistinguishable from a legitimately short-range one: its `dist_km`
  shrank and its residence fractions were taken over fewer points, with no
  flag. `min_hours` sets every feature except the two quality columns to NaN for
  such rows; it is opt-in, so existing frames only gain two columns.
  `run_back_trajectories` warns about truncated runs either way.
- **Notebook 04, section 4: a leakage-safe check.** A 6-hourly trajectory
  carried onto an hourly panel is piecewise constant, so under a random split a
  tree model uses it as a time fingerprint: on the bundled MY1 case a
  trajectory-only model scores test R^2 0.84 (random) vs 0.46 (`month_ts`),
  against 0.79 / 0.46 for local meteorology. The new section crosses
  {nearest, backward} join with {random, `month_ts`} split. The transport-aware
  gain survives the blocked split (+0.07 with the backward join) but is smaller
  than the random-split, nearest-join figures of sections 2-3 suggest. Those
  sections are left as the paper's reproduction.
- **`run_back_trajectories` passes each run only the met files it can touch.**
  It used to list every file in `met_files` in every `CONTROL`, so a multi-year
  GDAS1 archive (hundreds of weekly files) was handed to, and opened by, each of
  thousands of runs. GDAS1 files (`gdas1.<mmm><yy>.w<N>`) are now selected from
  the dates in their names against the run's `[receptor - hours_back, receptor]`
  window; files with any other name are always kept, and if nothing overlaps all
  are passed so `hyts_std` reports the coverage problem itself (ported from
  `normet-r`). The window is widened by one 3-hourly record on each side: probed
  against `hyts_std` with two adjacent daily ARL files, a start time between one
  file's last record and the next file's first (23:30, 23:59) failed with only
  the earlier file and ran with both, so a strict overlap test would break
  hourly receptors in the last hours of every weekly file.
- **`build_trajectory_features` warns when source regions overlap.** An
  endpoint inside several regions counts towards each, so overlapping regions'
  residence fractions add up to more than 1 and are not shares of the
  trajectory -- in the bundled MY1 features they sum past 1 for 52% of
  trajectories, which nothing flagged. The warning names the overlapping pairs
  (boxes, and polygons via shapely); regions that only touch do not count. A
  bounding box given as numpy scalars (e.g. `np.float32`) used to fall through
  to the polygon path and crash; it is now read as a box.
- **Trajectory docs.** The `normet.io.trajectory` docstring now shows the
  backward-aligned join (`merge_asof(direction="backward")`) instead of
  `ffill(limit=8)`, which was longer than a 6-hourly release interval, and
  documents the random-split caveat.
- **Fine-tuning: `Chronos2Estimator.finetune`.** Adapts the checkpoint to one
  site's own record and returns a *new* estimator, leaving the original on the
  pretrained weights so the two can be compared without reloading. LoRA is the
  default, because a single station's record is small next to 119M parameters,
  which is the setting full fine-tuning overfits; `mode="full"` is there for
  when it is not.

  Deliberately not `fit`. `fit` sits on the sklearn-shaped path that `do_all`
  walks, where a call costs nothing and is made freely -- silently turning that
  into a thousand optimiser steps on a GPU would be a trap, so it still trains
  nothing and a test pins that. Covariates are prepared through upstream's
  `from_list_of_dicts` with `known_covariates_names` set, because normet's
  covariates are meteorology, which is known across the forecast window; a run
  that trained them as past-only would adapt the model to a problem the package
  never poses. `mode="lora"` without `peft` installed raises rather than
  proceeding: upstream warns and silently falls back to full fine-tuning, which
  is a different and far more expensive thing than what was asked for. New
  `finetune` extra.
- **Multivariate targets: `predict_quantiles_multivariate`.** Chronos-2 takes a
  2-D target and attends across the variates, so the species measured at one
  site -- or a site and its neighbours, once they are columns of one frame --
  are forecast as one task rather than several. Returns one frame per target.
  The variates must share an index and a horizon; covariates are shared across
  them, being properties of the site rather than of the species. Upstream's
  target encoding of categoricals is only defined against a single target, so
  this path falls back to ordinal encoding -- documented rather than hidden.
- **Joint multi-site prediction: `predict_quantiles_multisite`.** Sites that do
  not share an index are separate tasks, not variates, and each keeps its own
  frame and history. `cross_learning=True` puts the batch in one group so the
  model may carry structure between them, which upstream reports helps most
  where an individual series has little history -- a newly commissioned station
  next to twenty established ones.

  Because the sharing is a *batch* property, results depend on `batch_size` and
  on which sites shared the call; both facts are in the docstring rather than
  left to be discovered. `cross_learning=False` reproduces the per-site loop to
  within float32 rounding, which the suite pins against `predict_quantiles`.
- **Categorical covariates, encoded natively.** Site type, wind sector, road
  class: anything pandas does not call numeric is now passed through as a
  category instead of being dropped by the numeric-dtype filter. Chronos-2
  target-encodes it against the observed target and maps the forecast window
  onto the categories seen in the past, so a level appearing only in the future
  is treated as unseen rather than silently renumbering the rest. One-hotting
  first would spend a covariate slot per level and discard the ordering the
  encoder recovers. Missing values are not imputed -- upstream gives NaN its own
  category, and a station with no recorded site type is a fact about the
  station.
- **Batched Chronos-2 forward passes.** `Chronos2Estimator` gained a
  `batch_size` (default 32): `deweather` now sends its Monte-Carlo draws to the
  model in batches instead of one per call, and `predict` batches its rolling
  blocks, which are independent because each conditions on observed history
  rather than on the previous block's output. `counterfactual` is unchanged --
  it rolls forward on its own median and cannot be batched.

  Measured on an L40S at a 512 h context and 48 h horizon this is worth ~3x from
  eight draws upward (0.10 s to 0.03 s at 8; 1.67 s to 0.55 s at 128). On a
  single-threaded CPU it is worth nothing (0.96-1.02x across 2-16 draws): the
  samples there are compute-bound, not dispatch-bound. Results are unchanged --
  `predict` is deterministic, and batching only reorders float32 accumulation
  (~1e-5).

  `n_samples` defaults are deliberately *not* device-dependent, so the same
  script and seed give the same answer on a laptop and on a cluster; the GPU
  headroom is documented instead, for callers to spend by hand.
- **Zero-shot meteorological decomposition.**
  `decompose(method="meteorology", backend="chronos-2")` fixes one meteorological
  feature at a time and takes successive differences, structurally identical to
  `decom_met` with `deweather` in place of `normalise`. Without fitted
  importances the order comes from each feature's individual covariate
  sensitivity; `variable_order` pins it.

  `method="emission"` is refused on this backend rather than served. That
  decomposition isolates trend, seasonal, weekly and diurnal components by
  resampling `date_unix` / `day_julian` / `weekday` / `hour`, which works because
  an AutoML model sees them as ordinary features. Chronos-2 conditions on the
  target's own history and `deweather` never resamples history, so a repeating
  calendar signal survives every draw. Measured with the calendar encoders
  supplied as ordinary covariates -- the most favourable setting -- covariate
  sensitivity came to 0.53% for a time index, 0.75% weekly, 1.50% diurnal and
  2.47% for all six together, against 4.78-10.72% for meteorology in the same
  runs. The diurnal signal was the largest injected component of all (amplitude
  15 against a meteorological scale of 10 and a series SD of 18.5), so
  attribution runs opposite to signal size: meteorology is irregular and must be
  read from the covariate channel, while calendar cycles repeat and can be read
  from history. Components would come back near zero and read as "no trend"
  rather than "not separable". `normet decompose --backend chronos-2` accepts the
  backend; `cv` still does not, having nothing to train.
- **Zero-shot `do_all`.** `do_all(..., backend="chronos-2")` skips the training
  step: nothing is fitted, the checkpoint is loaded and the de-weathering runs
  through `Chronos2Estimator.deweather`. The three-tuple return shape is
  unchanged, but the model slot holds the loaded estimator, and `model_config`
  is forwarded to its constructor (`device`, `context_length`,
  `prediction_length`) since the AutoML search settings have nothing to act on.
  `n_samples` now defaults to `None` and resolves per backend -- 300 for the
  AutoML backends, 8 for Chronos-2, where each sample is a full transformer
  forward pass rather than a tree-ensemble call. An explicit value always wins.
  `chronos-2` is deliberately *not* registered in `backend_registry`, whose
  contract is train/save/load; `normet do-all --backend chronos-2` accepts it,
  while `decompose` and `cv` do not advertise a zero-shot path they lack.
- **`embed_multisite`** (`normet.pipeline`) connects `ChronosEmbedder` to the
  multi-site drivers. `embed_stations` wants one column per site while
  multi-site frames here are long-format, so the two had no meeting point; this
  pivots the frame, embeds every site in one batched pass and returns
  `{site: 768-D vector}` keyed by the caller's own site values.

  What to do with those vectors is left to the caller. A `cluster_multisite`
  wrapper (KMeans plus a 2-D projection) was written and then cut before
  release: nothing in the package consumed its labels, and it fixed choices that
  belong to whoever is doing the analysis -- the metric (Euclidean KMeans on
  un-normalised 768-D embeddings is one opinion among several), the number of
  groups, and how to select it. Those are a few lines of scikit-learn to write
  and a poor thing to inherit as an API.
- **`to_indexed_frame`** (`normet.foundation`) puts a `prepare_data`-shaped
  frame on the gap-free DatetimeIndex Chronos-2 needs -- moved out of the GUI so
  `do_all` and the window share one implementation.
- **Chronos-2 foundation estimator** (`normet.foundation`): `Chronos2Estimator`
  wraps Amazon's Chronos-2 time-series foundation model behind a
  covariate-conditioned API — `predict_quantiles` (21 native quantile levels),
  `deweather` (meteorological normalisation by marginalising the covariate
  channel), `counterfactual` (business-as-usual projection that reports its own
  pre-intervention hold-out bias), and `covariate_sensitivity` (a diagnostic
  that shows whether the forecast responds to meteorology at all, rather than
  quietly autoregressing). Meteorology enters through Chronos-2's
  `past_covariates`/`future_covariates` channels; Chronos-1/Bolt checkpoints are
  rejected at construction because they silently drop covariates.
  Guard rails: `IrregularIndexError` on a non-uniform time index (Chronos-2
  reads position as time, so dropped hours shift the series against its own
  calendar covariates) and `InsufficientContextError` on a conditioning window
  that is mostly missing (Chronos-2 masks NaNs, so an empty context otherwise
  returns a forecast scaled to nothing). `to_regular_index` and
  `add_calendar_covariates` prepare a frame for both.
  Also `ChronosEmbedder` for zero-shot 768-D station embeddings, likewise on
  Chronos-2 (`Chronos2Pipeline.embed`) and likewise refusing
  Chronos-1/Bolt checkpoints — the two families return differently shaped
  embeddings from different encoders, so vectors from a mix of both cannot be
  compared. Every series is cut or NaN-padded to the same context
  length before batching: Chronos-2 left-pads a ragged batch, which changes the
  patch count and shifts a station's pooled embedding depending on which other
  stations shared the batch (0.30 max abs difference on a 300-point series next
  to a 512-point one). An all-missing station raises `InsufficientContextError`
  rather than embedding a masked-out series into a confident-looking vector.
  Requires the new `foundation` extra: `pip install normet[foundation]`.
- **Harmonic counterfactual** (`normet.counterfactual`): `HarmonicCounterfactual`
  estimates a business-as-usual baseline from calendar structure alone --- a
  168-cell day-of-week x hour-of-day interaction matrix, a linear fleet-renewal
  trend and 4th-order annual Fourier harmonics, fitted with ridge ---
  and `evaluate_intervention` reports the impact of a policy step against it
  together with a pre-intervention validation bias, so a baseline that cannot
  reproduce the months *before* the intervention says so. On a synthetic series
  carrying an injected 40% cut it recovers -40.6% with a 0.9% validation bias.
  Note the p10/p90 band is `bau +/- 1.645 * sigma` from the training residuals:
  it ignores parameter uncertainty and assumes homoscedastic, serially
  independent residuals, neither of which holds for hourly air quality, so read
  it as an indication rather than a calibrated interval.
- **Chronos-2 in the GUI.** The Backend combo on the training tab gains a
  `chronos-2` entry, greyed out with an install hint when the `foundation` extra
  is absent. Picking it hides the training controls that a zero-shot model has
  nothing to act on --- time budget, estimator search space, train/test split,
  seed --- and retitles the button to "Load Chronos-2"; the frame is put on a
  regular hourly index automatically, and the model tab shows the
  covariate-sensitivity verdict in place of the parity plot and feature
  importances that do not exist here. De-weathering runs through
  `Chronos2Estimator.deweather(schema="normet")`, so the existing plot and
  report paths apply unchanged; decomposition, rolling windows and PDP stay
  disabled, as none of them has a Chronos-2 equivalent. The "Samples" count
  swaps between backends (300 for the AutoML backends, 8 for Chronos-2) because
  a Monte-Carlo sample is a tree ensemble call in one case and a full
  2048-context transformer forward pass in the other --- carrying 300 across
  would make a single normalisation run for days on CPU. The normalisation
  panel also names how many leading rows `deweather` seeded with the observed
  values (Chronos-2 has no history to condition on until `context_length` rows
  have gone by), shades them on the plot and takes the reported
  mean(normalised - observed) over the projected rows only --- otherwise a short
  record shows a curve that is mostly a copy of its input and an effect diluted
  toward zero by rows that could not have differed.
- **`resolve_device`** (`normet.foundation`) picks CUDA, else Apple Silicon's
  Metal backend (`mps`), else the CPU, and both `Chronos2Estimator` and
  `ChronosEmbedder` route through it. An accelerator chosen automatically falls
  back to the CPU with a warning if the pipeline will not load on it; a device
  named explicitly does not, so torch's own error surfaces instead of a silent
  downgrade. `.device` reports where the model actually landed. Exposed as
  `--device` on `normet deweather` and as a **Device** selector in the GUI.
- **`normet deweather` CLI command.** Zero-shot meteorological normalisation
  with Chronos-2 from the command line: rebuilds the time grid, reports the
  covariate-sensitivity diagnostic (and warns when the model turns out to be
  autoregressing) before committing, names how many leading rows were seeded
  rather than projected, and writes the result on `normalise`'s schema. Needs
  the `foundation` extra. `normet info` now reports `chronos-forecasting`,
  `torch` and `PySide6` under `optional`, plus a `backends` key.
- **User guide for the foundation models** (`docs/guide/examples_foundation.md`)
  and a README section covering when the zero-shot path is the right tool and
  when it is not.
- **Foundation results on normet's schema.** `to_normet_frame` renames a
  foundation-model frame onto the `date`-indexed `observed`/`normalised`/`qNNN`
  shape `normalise` emits, which is what `normalise_plot` and the HTML report
  dispatch on. `Chronos2Estimator.deweather(..., schema="normet")` and
  `CounterfactualResult.to_normet_frame()` apply it directly, so a de-weathered
  or counterfactual series plots and reports through the existing path.
- **UK air quality adapter** (`normet.io.ukaq`): `list_ukaq_stations` /
  `fetch_ukaq_measurements` cover all six UK networks (AURN, AQE, SAQN, WAQN,
  NI, LMAM — around 1500 stations) from the openair `.RData` archives via
  `source="aurn"`/`"aqe"`/`"saqn"`/`"waqn"`/`"ni"`/`"local"`, whole calendar
  years, or DEFRA's live SOS API (AURN only, near-real-time rolling window)
  via `source="aurn_live"` — both behind the same interface and schema
  (`aurn_live` rows leave `site_type`/`start_date`/`end_date` as `NaN`,
  which the SOS API does not carry).
- **Lag-structure diagnostics.** `analyze_lag` (and the `LagDiagnostics`
  result) computes a target's ACF/PACF and the pre-whitened cross-correlation
  (CCF) with a meteorological driver to suggest autoregressive and predictive
  lags for `add_lag_features`. Box–Jenkins pre-whitening keeps shared
  seasonality from producing spurious CCF peaks; the CCF sign convention
  (`lag k>0` = driver leads target by `k`) matches `add_lag_features(lags=[k])`.
  New user guide (`docs/guide/feature_engineering.md`) and a runnable tutorial
  (`notebooks/feature_engineering.ipynb`).
- **HYSPLIT back-trajectory adapter** (`normet.io.trajectory`):
  `read_trajectory_tdump`, `trajectory_features`, `build_trajectory_features`,
  and `run_back_trajectories` (drives `hyts_std` end-to-end) turn `tdump`
  output into transport-aware predictors — inflow direction, transport
  distance/speed, residence time over source regions, along-path rainfall/BLH.
- **GDAS1 met download** (`normet.io.gdas`): `fetch_gdas1` / `gdas1_filenames`
  stream and cache the weekly GDAS1 (1°) ARL files from NOAA ARL's archive so
  `run_back_trajectories` can run when no local meteorology is available.
- **The EEA adapter fetches again.** `fetch_eea_data` scraped the Discomap
  FME endpoint, which the agency has since closed behind HTTP Basic
  authentication: every call answered `401` (observed 2026-10-23, with or
  without query parameters). It now queries EEA's official Parquet download
  service — same country/pollutant/year interface, no key — verified against
  the live service. Reading the answer needs `pyarrow`, added to the
  `[data]` extra; the service caps one synchronous answer, so the adapter
  asks one calendar month at a time and concatenates. The response contract
  follows the service; see *Changed (breaking)* below.
- **`normalise` de-weathering depended on `memory_save`.** The threaded path
  (`memory_save=True`) resampled through `generate_resampled`, whose stream-0
  seed selected pandas' legacy `RandomState`; the batch and vectorised paths
  drew with `np.random.default_rng(seed)`. The same `seed` therefore produced
  a different normalised series whenever the memory setting changed. Every
  path now draws through `_draw_rows`, and `generate_resampled` matches them;
  the default path's values and the stream-k>0 pool draws are unchanged. The
  batch path also folds the observed values with a broadcast view instead of
  materialising a `b_size × n_rows` copy each batch.
- **`conformal_effect_interval` built its null from the raw effect series.**
  The sub-sampling blocks were drawn without imposing H0, so every window
  mixing pre- and post-period rows carried a share of the very effect under
  test: the null spread over the effect size and the interval came back wide
  around the estimate. The post-period residuals are now shifted down by the
  observed ATT before the blocks are drawn, as the old comment already
  claimed. A noiseless +10 step, whose true interval is [10, 10], used to
  return [0.4, 19.6].
- **`pre_trend_test` could SIGBUS on macOS while the GUI ran it.** The slope
  standard error came from `np.linalg.inv(x.T @ x)`; inside the SCM window's
  worker thread that LAPACK call died with `Fatal Python error: Bus error`
  (Accelerate/OpenMP), taking the fit-checks job down (`test_gui_scm_inference`
  and the SCM-studio test in `test_assistant` reproduced it at `origin/main`,
  and both files now pass with default BLAS threads). The 2×2 inverse is
  written out in closed form, which is the same arithmetic without LAPACK; a
  new test pins the resulting p-value to `scipy.stats.linregress`.

### Changed (breaking)
- **`pandas>=2.0`** (was `>=1.5`), for `format="mixed"` in
  `normet.utils._time.to_datetime_coerced`. On 1.5 a format inferred from the
  first value was applied to every other one, so an ISO date followed by
  `"01/02/2024"` was coerced to `NaT` -- silently, with no warning at all. Date
  columns are now parsed value by value, which also removes the need for the
  warning suppression that entry previously carried.
- **Removed `normet.io.defra`** (`fetch_aurn_measurements`, `list_aurn_stations`,
  `fetch_aurn_site_codes`, `AURN_POLLUTANT_CODES`) — folded into
  `normet.io.ukaq` as `source="aurn_live"` instead (see Added, above); the two
  are complementary data sources, not one superseding the other.
- **Renamed the `value`/`feature_names`/`na_rm`/`fraction` parameters to
  `target`/`covariates`/`dropna`/`train_fraction` across the entire public
  API**, extending the rename already applied to `prepare_data`/`check_data`/
  `impute_values`/`split_into_sets`. Affected functions: `normalise`,
  `normalise_auto` (and `NormaliseConfig.feature_names` → `.covariates`),
  `decompose`, `decom_emi`, `decom_met` (and `DecomposeConfig`'s `value`/
  `feature_names`/`fraction` fields), `rolling` (and `RollingConfig`),
  `mlscm`, `build_model`, `train_model`, `do_all`, `do_all_unc` (and
  `SingleConfig`/`UncConfig`), `do_all_multisite`, `decompose_multisite`,
  `cv_score`, `polar_plot`, `time_series_plot`, and the `Backend.train`
  protocol (`flaml`/`lightgbm` backends). CLI flags follow suit:
  `--value` → `--target`, `--fraction` → `--train-fraction`, and the
  features flag is now `--covariates` (kebab-case, matching
  `--split-method`). Update any code, scripts, or saved YAML configs that
  call these functions or the CLI with the old keyword/flag names.
- **Removed the xarray/NetCDF gridded ERA5 path.** `fetch_era5_at_sites`,
  `download_era5`, and the generic xarray ingestion helpers
  (`prepare_from_xarray`, `sample_xarray_at_sites`) are gone, along with the
  `[xarray]` extra (and `xarray`/`netCDF4` from `[all]`). ERA5 meteorology is
  now fetched as pre-interpolated single-point time-series via
  `fetch_era5_timeseries`, which needs only `cdsapi` — no `xarray`/`netCDF4`.
- **`fetch_eea_data`'s response follows the EEA Parquet service** (see
  Fixed). `site` is now the reporting sampling-point id
  (`"GB/GB_SamplingPoint_65449"`), not the legacy `GB0001A`-style code; the
  columns are `[date, site, country, pollutant, value, unit, aggregation,
  validity]` — latitude and longitude are gone, as the service does not
  report them; `station=` filters identifiers by case-insensitive substring
  (client side — the service has no station parameter); the service's `-99`
  missing sentinel becomes `NaN`; and the `output=` parameter is dropped,
  having configured nothing but the retired FME transport.

### Fixed
- **Lag analysis silently skipped pre-whitening on statsmodels 0.15.** The
  AR fit passed `old_names=False`, which statsmodels 0.15 removed, so the
  pre-whitening step raised, was caught, and fell back to the raw
  cross-correlation -- the spurious-peak problem pre-whitening exists to
  remove -- with only a log warning. It also turned CI red on every Python
  version (`test_prewhitened_ccf_recovers_true_lag`). The argument is dropped;
  its default had been False since before 0.14, so older statsmodels behave
  as before.
- **One long record gap aborted a whole Chronos-2 run, and the workaround
  corrupted it.** `Chronos2Estimator.deweather` and `.predict` refused the
  entire call as soon as a single block's context had less than
  `min_context_coverage` of its target observed, so a multi-year run with one
  outage could not complete. The only way through was
  `min_context_coverage=0`, which let every gap through as a forecast scaled to
  nothing: in a 16-year, three-site run, 71% of the hours inside week-long gaps
  at one site came back with a de-weathered level below 0.5 ug/m3, with no
  warning. The rolling paths now leave just those blocks NaN, log how many
  blocks and rows were skipped, and raise only if no block has enough context.
  The single-anchor methods (`predict_quantiles`, `covariate_sensitivity`,
  `counterfactual`) still refuse. Runs that used to succeed are unchanged to
  the bit. Also on `decompose(backend="chronos-2")`, where every coalition
  skips the same blocks, and whose default sequential order is now ranked from
  the latest context the model accepts rather than from the record's end,
  which a trailing outage made refuse. The `deweather` docstring now says what
  `dew_pNN` is: the model's predictive quantile averaged over the resampled
  weather, not a confidence band for `dew_p50`.
- **`decom_met(df, model=None)` crashed on a missing target** with "All arrays
  must be of the same length": the observed series was taken from the input,
  while the model trained on the fly -- and so the frame being decomposed --
  had dropped the rows with a missing target. It is now taken from the frame
  actually decomposed. Affected the CLI `decompose --method meteorology` on any
  table with gaps.
- **A feature listed twice in `decom_met`'s `variable_order` was credited with
  exactly zero.** The set-equality check let the duplicate through, the second
  pass overwrote the feature's column with `0`, and its effect moved into
  `met_noise` (measured: contribution sd 0.0 instead of 3.0, `met_noise` sd 3.2
  instead of 0.5). Duplicates are now refused.
- **Decomposition docs described a leave-one-out scheme.** Both decompositions
  fix variables cumulatively, so each component is conditional on those fixed
  before it; the docstrings, GUI tooltip and user guide now say so, and
  `met_noise` is documented as what it is -- the model residual shifted by
  `met_base` -- rather than a meteorological term.
- **`generate_html_report` retained every figure it drew.** The report builds
  its own plot, serialises it to an inline PNG and has no further use for it,
  but pyplot keeps each figure alive until closed -- so generating a report per
  site in a loop accumulated them all. `_auto_plot` also orphaned its figure
  when the plotting call raised, since the figure is created first and the
  handler returned `None`. Both are closed now. Figures passed in through
  `extra_plots` belong to the caller and are deliberately left open.
- **Warning noise in the test suite.** Nine call sites parsed user-supplied date
  columns with `pd.to_datetime(..., errors="coerce")` and no format. When the
  first value is unparseable pandas cannot infer one, falls back to per-element
  dateutil parsing and says so -- which is exactly the path these callers are
  built for, since each checks the resulting `NaT` values on the next line.
  They now share `normet.utils._time.to_datetime_coerced`, which silences that
  one message (and only that one). arviz's import-time `FutureWarning` about its
  own upcoming refactor is filtered in `pyproject.toml` alongside the existing
  pandas and joblib entries. Tests now close their figures after each case, so
  matplotlib's 20-figure alarm no longer fires against whichever test happens to
  cross the threshold -- a target that moved whenever tests were reordered.
- **Apple Silicon was never used.** Device auto-selection was
  `"cuda" if torch.cuda.is_available() else "cpu"`, so every Mac ran Chronos-2 on
  the CPU however capable its GPU. De-weathering spends one full forward pass per
  Monte-Carlo sample, which made that the difference between minutes and hours.
- **CLI `--backend` offered only `flaml`.** The choice list on `do-all`,
  `decompose` and `cv` was a hand-maintained literal that had gone stale long
  after the `lightgbm` backend was registered, so a backend the library
  supported was unreachable from the command line. It now comes from
  `backend_registry.available`, with a test asserting the two agree.
- **CLI config files could not supply list-valued options.** `covariates:
  [t2m, blh]` in a YAML config reached `_split_csv` as a list and raised
  `AttributeError: 'list' object has no attribute 'split'`; only the
  comma-separated string form worked. Both are accepted now.
- **FLAML backend accepts `custom_hp`** in `model_config`, to bound an
  estimator's search space (e.g. LGBM `num_leaves`, default range
  `[4, 32768]`) rather than only its search effort (`time_budget`/`max_iter`).
  Needed after an AutoML fit committed to `num_leaves` in the thousands —
  found at the same `best_iteration` as fits that landed on tiny models, so
  shrinking the budget alone would not have prevented it.

### Internal
- **The type-checking stack is pinned, and `warn_unused_ignores` is off.** The
  strict posture below went red on CI with thirteen errors that did not
  reproduce locally; the same tree under a second (numpy, pandas-stubs) pairing
  gave fourteen, sharing only four with CI's thirteen. The error set is a
  function of the stub and numpy versions rather than of the code, so
  `pandas-stubs` is now pinned exactly and that flag is off -- an ignore that is
  load-bearing under one pairing is "unused" under the next, and the package
  supports pandas>=2.0 and numpy across a major version boundary.

  Most of what the disagreement surfaced was worth fixing anyway:
  `DatetimeIndex.view(int64)` (deprecated in pandas 2.2+) became `astype`,
  several `to_numpy()` calls gained `dtype=float` so a datetime index could not
  leak into the inferred element type, `GroupBy.quantile` is passed an array
  rather than a list, `np.issubdtype` -- which cannot read an `ExtensionDtype`
  at all -- became `pd.api.types.is_datetime64_dtype`, and `pivot_table` is
  given a key instead of an `Index` object.
- **mypy runs in a strict posture.** The package ships `py.typed`, so a missing
  annotation is a missing promise; `pyproject.toml` now turns on the `--strict`
  set rather than the handful of flags it had before, and the 66 errors that
  surfaced are cleared. Most were mechanical: 25 unannotated `**kwargs`,
  inner helper functions (`_first_attr`, `_stem`, `_one_placebo`,
  `_one_jackknife`, `fit_ridge`), the `_import_lightgbm` / `_import_flaml_automl`
  shims, and seven `type: ignore` comments that had outlived the pandas and
  numpy stub versions they were written against.

  Two flags are deliberately off, for the same reason. `warn_return_any` has
  ~100 hits and `disallow_any_generics` ~94, almost all of them a pandas or
  numpy call that upstream itself types as `Any`, or an `np.ndarray` written
  without its dtype parameters. Satisfying them means a `cast()` around nearly
  every DataFrame operation and `npt.NDArray[np.float64]` spelled out across
  ~40 files -- casts that assert rather than check, silencing the checker
  without telling anyone whether the dtype is what we claim.
  `disallow_untyped_decorators` is off for `normet.cli` alone: `click` is an
  optional dependency reached through `require()`, so it is an `Any`-typed
  local and all 56 `@click.option` decorators read as untyped. The flag is
  asking for something that pattern cannot give; it stays on everywhere else.

  The rest of `--strict` earns its place. It is what flagged
  `cfg.get(k) if cfg.get(k) is not None else default` in the CLI, which reads
  the dict twice -- harmless at runtime, but the second read is the one a
  checker sees, so the `None` branch it appears to exclude is still in the
  type. Replaced by `_cfg_float` / `_cfg_int`, which read once and coerce, so
  a YAML config supplying `"0.75"` or `"7654321"` now works where it used to
  reach `do_all` as a string.
- **Tests for `prepare_panel` and `scm_all`**, which were public API with no
  coverage at all (11% and 29% of their statements). Both are about what they
  refuse rather than what they compute: `prepare_panel` screens a ragged panel
  before `scm()`'s ridge fit, which drops any date where *any* unit is missing,
  so a few sparse donors can collapse the sample to nothing without raising --
  and the two silent-empty-result traps its comments name (tz-aware input
  against tz-naive bounds, sub-daily input on a daily grid) now have
  regressions. `scm_all` must lose one failed unit and not the batch. Total coverage
  crosses the 80% mark it had been short of (78.7% to 80%, 493 tests).
- **The deprecation policy is in force**, no longer proposed wording. It covers
  the top-level public API: a symbol marked for removal warns for at least one
  minor release, says so in its docstring and here, names its replacement, and
  is only removed in a major release. A symbol that has never appeared in a
  release is explicitly *not* covered -- no downstream code can depend on it
  yet, so a warning cycle would protect nobody and would ship the mistake
  instead of fixing it. See `docs/roadmap.md`.
- Repaired the pre-commit `mypy` hook (pin `numpy<2.2` so its stubs parse under
  the Python 3.10 target; migrate the pytest hook to the `pre-push` stage) and
  cleared the type errors it then surfaced across `model/train`,
  `causal/variants`, `causal/run_scm`, and `analysis/{rolling,normalise}`.
- Brought the repository into `ruff` 0.5.6 compliance (UP038 `isinstance`
  unions; import ordering and formatting across the test suite and docs).
- **Log-scale normalisation (`log_transform`)** for pollutants that span
  sub-unit to hundreds of µg/m³. `normalise`, `do_all` and `do_all_unc`
  accept `log_transform: bool = False`: with it on, the model trains on
  `log1p(value)` and the de-weathering runs on that scale, so errors count in
  relative rather than absolute terms (a fixed relative miss maps to a bounded
  error at every level); every column
  of the result (`observed`, `normalised`, the quantile columns, the
  ensemble's means and bounds) is back-transformed through `expm1` and is
  therefore in the original units and non-negative by construction. A
  negative target is rejected with an error that names the offending rows.
  The prepared frame returned by `do_all` carries `log1p(value)`, the frame
  the model was trained on; `do_all_unc`'s per-member statistics that drive
  the weights are computed on that same log scale. `Stats`/`modStats` gain
  `logMAE` and `logRMSE` — accuracy in log1p space, the space a log fit
  optimises (pairs with either side below -1 are dropped from those two
  metrics only). The HTML report notes the scale when a run's config carries
  the flag, with the share of observations below 1 in the original units.
  Default `False` is bit-identical to before. User guide:
  `guide/examples_normalisation.md` ("Log-scale fits").
- **Embedding diagnostics (`normet.foundation`)** for the choice the
  package deliberately does not make for you. `embed_multisite` returns one
  768-D vector per site and stops there (the removed `cluster_multisite`
  existed so the grouping is the user's decision); these functions supply
  the readings that decision starts from, and no more. `silhouette_curve`
  scores the mean silhouette for each `k` in `k_range` — infeasible `k`
  (`k >= n`, a collapsed cluster) get a NaN row rather than being dropped,
  so the curve is honest about what was not scored; the KMeans it uses as a
  yardstick is discarded before the score, so the result carries no
  membership and no recommended k. `embedding_projection` projects the
  vectors to two dimensions — `"pca"` is pure numpy (no new dependency),
  `"umap"` needs `umap-learn` — a view for the eye, not a statistic: PCA
  component signs are not stable across platforms. `plot_embedding_diagnostics`
  draws the two panels together, coloured by a grouping *you* supply through
  `groups` (or one colour otherwise), and annotates site names at 20 or
  fewer sites. Both optional imports (scikit-learn, umap-learn) are lazy.
  User guide: `guide/examples_foundation.md` ("Reading the embedding space
  before you group it").

### Changed
- **`Chronos2Estimator.deweather` docstring** now states plainly that each draw
  resamples the meteorological covariates in the *context* as well as the
  horizon while the target history stays observed, which breaks the
  concentration--weather correspondence the model needs to learn the
  meteorological response (a 2026-10 pilot measured daily NRMSE 61 % vs 28 %
  when only the future is intervened). Behaviour is unchanged. The
  `context_length` docstring is corrected: the checkpoint's native context is
  8192 h, not 2048 h (2048 h is the pipeline default this class uses).

### Development snapshot — 2026-06-20 (previously headed 0.4.0)

#### Changed (breaking)
- **Dropped Python 3.9 support** (EOL since 2025-10). Minimum is now Python 3.10,
  matching the modern scientific stack (numpy ≥ 2.1, scipy ≥ 1.14, pandas 3.x,
  scikit-learn ≥ 1.7). Update `ruff`/`black`/CI targets accordingly.

#### Added
- `scm_robust` — Robust Synthetic Control (Amjad, Shah & Shen 2018): HSVT
  de-noising of the donor matrix followed by (optionally ridge) regression.
  Available via `run_scm(scm_backend="robust")`.
- `scm_mcnnm` gains cross-validated `lam` selection (`cv=`) and an optional
  randomized-SVD fast path (`max_rank=`) for large panels.
- `DEFAULT_SEED` constant in `normet.utils` centralising the default random seed.

#### Performance
- `scm()` now solves all timestamps from a single SVD of the donor design with
  exact leave-one-out alpha selection, instead of refitting `RidgeCV` per
  timestamp (equivalent results, large speed-up on long pre-periods).
- `normalise` auto-convergence path builds its per-date accumulator by zipping
  columns instead of `DataFrame.iterrows()`.

#### Fixed
- `pip install normet[all]` now pulls the `data` adapters' dependencies
  (`requests`, `cdsapi`); previously the I/O adapters were unusable under `[all]`.

#### Internal
- Data adapters (OpenAQ, EEA, DEFRA) share a single HTTP helper
  (`io/_http.py`) with timeout, exponential backoff, and HTTP 429 handling;
  EEA gained retries it previously lacked.
- Shared synthetic-control primitives (`pivot_panel`, `solve_simplex_weights`)
  extracted to `causal/_common.py`, de-duplicating `scm` / `variants`.
- Repository hygiene: notebook data artifacts gitignored; broad `except` blocks
  given debug logging on silent fallbacks.

### Development snapshot — 2026-06-10 (previously headed 0.3.0)

#### Added

##### Pipelines & analysis
- `do_all_multisite` / `decompose_multisite` for parallel per-site execution.
- `multisite_apply` generic per-site dispatcher.
- `decompose(method="shap")` — single-pass per-feature additive attribution
  (FLAML via `shap`).
- `decompose_shap` direct API.
- `normalise(return_quantiles=...)` — emit quantile columns of the per-date
  resample distribution (resampling uncertainty).
- `normalise(conditional_on={...})` — counterfactual scenarios by filtering
  the resample pool (scalar / iterable / callable values supported).

##### Causal
- New SCM backends: `scm_abadie` (classic simplex), `did_baseline` (DiD
  parallel-trends), `scm_mcnnm` (Matrix Completion Nuclear-Norm).
- `BACKENDS` registry now exposes `{scm, mlscm, abadie, did, mcnnm}`.
- `scm_diagnostics` — pre-period fit (RMSE/R²/MAE/MAPE), Herfindahl index,
  effective N donors, top-k donor weights.
- `loo_weight_stability` — leave-one-donor-out drift summary.
- `conformal_effect_interval` — finite-sample sub-sampling conformal CI for
  the post-period ATT.
- `rmspe_ratio_test` — Abadie's RMSPE-ratio placebo significance test.

##### Modelling
- `ml_predict(chunk_size=...)` — FLAML predictions are now batched by default
  to avoid blowing up memory.
- `ml_predict_dask` — lazy partition-wise predict for Dask DataFrames.

##### Utilities
- Feature engineering: `add_lag_features`, `add_rolling_features`,
  `cyclical_encode`, `wind_to_uv`.
- Walk-forward CV: `time_series_cv`, `cv_score`.
- `modStats(by=...)` — time-stratified metrics; built-in tokens
  (`season`, `month`, `hour`, `weekday`, `year`, `day_of_year`).
- Caching helpers: `make_memory`, `dataframe_hash`, `config_hash`.
- Provenance: `NormetRun`, `make_run`, `save_run`, `load_run` (joblib +
  JSON sidecar archive).

##### I/O
- `normet.io` package; `prepare_from_xarray` / `sample_xarray_at_sites` for
  ingesting gridded NetCDF/Zarr data.

##### CLI
- `normet` console entry point with subcommands `do-all`, `decompose`, `scm`,
  `cv`, `info`. Supports `--config foo.yaml` for any subcommand.

##### Docs
- Sphinx site under `docs/`; readthedocs config; user guides on
  normalisation, decomposition, SCM, multisite, caching.

##### Project
- Tests: 55 tests across 14 files; CI matrix on Py 3.9–3.12 with coverage
  (`--cov-fail-under=50`) and ruff lint + format checks.
- Pre-commit config (ruff + mypy).
- Optional dependency extras: `flaml`, `shap`, `xarray`, `dask`,
  `cli`, `docs`, `dev`, `all`.

##### Plotting (#26 / #29)
- `normalise_plot(result_df, ...)` — observed vs. deweathered time series with
  optional quantile uncertainty band; supports `resample=` for daily/weekly
  aggregation before display.
- `plot_bayesian_scm(result, cutoff_date=...)` — two-panel posterior credible
  band visualisation for :func:`bayesian_scm` output.
- `plotting.__all__` now exports all six public functions.

##### Causal (#29)
- `bayesian_scm` — `weights_summary` HDI column extraction is now robust to
  arviz version differences (dynamically searches for `hdi_*` columns instead
  of relying on a hardcoded format string).


#### Fixed
- `pipeline.do_all` had a stray top-of-file token that made the package
  fail to import; duplicate `aggregate=` kwarg; dead `mod_stats` computation.
- `analysis.rolling` and `analysis.decomposition` were passing
  `weather_df=None` to `normalise`, which only accepts `resample_df`.
- `causal/__init__.py` `__all__` list had missing commas, silently joining
  symbol names.

#### Changed
- Top-level `__init__.py` re-exports the new symbols (~35 additions).
- `pyproject.toml` declares `scikit-learn` as a core dependency (SCM uses
  `RidgeCV`).

---

## [0.2.4] — 2025-10-29
Last release before this changelog began. See git history for details.
