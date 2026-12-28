# Command-line interface

The `cli` extra installs a `normet` command that wraps the most common library entry
points, so a pipeline can run from a shell script or a batch job without writing
Python:

```bash
pip install "normet[cli]"
normet --help
```

| Command | What it runs |
|---|---|
| `normet autopilot INPUT` | Route a single study through L4 diagnostics, corrections and a scientific audit |
| `normet lab INPUT` | Freeze an L5 study, run the falsification checks and write a claim-audited report and capsule |
| `normet verify-capsule ZIP` | Verify the manifest and each archived file without extracting it |
| `normet monitor BASELINE NEW_DATA` | Check support drift and persistent weather-adjusted anomalies, optionally running an L4 investigation |
| `normet do-all INPUT` | Prepare → train → normalise (`nm.do_all`); `--backend chronos` for the zero-shot path, `--normalise-method dml` for Double-ML deweathering, `--cross-fit`/`--cv-folds` for the temporally blocked, embargoed out-of-fold normalisation (`nm.crossfit_normalise`, incompatible with DML), `--control-variates` and `--block-mode markov` for variance-reduced resampling |
| `normet train INPUT` | The first half of `do-all`: prepare the data and fit one model (`nm.build_model`), saved to `--run-path`; `--out` writes its statistics on each split |
| `normet normalise RUN` | The second half: normalise the record of a saved model (`nm.normalise`); RUN is an archive written by `train` or `do-all --run-path`, whose settings are the defaults. `--method auto\|fast\|exact\|mc` chooses the integration route, `--n-strata` its strata and `--n-anchors` its anchors (`0` is the plain quadrature; see "How the weather is averaged" in [Weather normalisation](examples_normalisation.md)); do-all takes the same three; `--auto` instead draws in batches until the convergence criterion holds (`nm.normalise_auto`, with `--convergence-metric`, `--convergence-tol`, `--stability-streak`, `--batch-size`, `--max-samples` and `--history-out`) |
| `normet decompose INPUT` | Emission or meteorology decomposition (`nm.decompose`) |
| `normet deweather INPUT` | Zero-shot meteorological normalisation with Chronos-3 (needs `normet[foundation]`); `--method icn` adds the in-context path, whose table holds the level in `normalised` and the event-preserving estimate in `paired` (each with its `qNNN` columns), with `--task-mode historical_deweather\|origin_forecast\|pre_intervention_frozen`, `--freeze-at`, `--placebo-audit` (`--placebo-horizon`, `--placebo-out`, `--placebo-plot` for pre-intervention falsification certificates and two-panel plots), `--surprise-tau`, `--pairing auto\|additive\|ratio\|log_ratio\|rank`, `--point-estimate median\|quantile_mean`, `--debias` for out-of-fold residual debiasing (records of 45 days or more), `--include-factual`, and `--save-bank` / `--bank` for offline draw reuse (a supplied `--surprise-tau` re-weights the loaded draws) |
| `normet finetune INPUT` | Adapt a Chronos-2 checkpoint to one record and save it (`--mode lora` or `full`, `--steps`, `--model-name`; defaults to `amazon/chronos-2` because Chronos-3 has no `fit`; needs `normet[finetune]`); the saved directory is read back with `--model-path` by `deweather` and `icn-decompose` |
| `normet scm INPUT` | Synthetic control on a panel table (`nm.run_scm`); `--backend deweathered` / `transport` for the staged and spillover-adjusted engines; `--backend bayes` for the Bayesian simplex fit (needs pymc; `--draws` sets its posterior draws, and the reply quotes r_hat, divergences and convergence) |
| `normet honest-did RESULT` | Rambachan–Roth sensitivity bounds on a fitted synthetic-control result (`nm.honest_did_bounds`): `--cutoff`, `--method relative_magnitude\|level_magnitude\|smoothness`, `--m-grid`, `--ci-level`, `--se`, `--maxlags` (the former Newey-West error of the post mean with that many lags; by default the error is `conformal_effect_interval`'s), `--horizon`; writes one row per M with the identified set and robust interval and echoes both breakdown magnitudes |
| `normet scm-staggered PANEL` | One synthetic control per treated unit with its own cutoff (`nm.run_scm_staggered`): `--treated A,B`, `--cutoffs A=DATE,B=DATE` (or positional dates), `--backend`, `--post-agg mean\|sum`, `--include-not-yet-treated` with `--horizon`, `--max-permutations`, `--seed`, `--cores`; writes the unit/mean/median summary and, with `--events-out`, the cross-unit permutation event study |
| `normet cv INPUT` | Walk-forward cross-validation (`nm.cv_score`) |
| `normet normalise-ox INPUT` | Conserved $\mathrm{O_x\text{–}NO_x}$ photochemical deweathering (`nm.normalise_ox_invariant`) |
| `normet normalise-regime INPUT` | Precursor-regime-conditioned deweathering of a secondary pollutant (`nm.normalise_regime_conditioned`) |
| `normet icn-decompose INPUT` | In-context group Shapley meteorological attribution with Chronos (`nm.icn_decompose`; needs `normet[foundation]`) |
| `normet shapley-interactions INPUT` | Main effects plus pairwise Grabisch–Roubens Shapley interactions (`nm.shapley_interactions`) |
| `normet benchmark` | Generate a synthetic ground-truth benchmark family (F1–F6, with F6's `--interaction-lambda` and `--floor-clip-quantile`, plus stress options `--event-duration-hours`, `--null-control`, `--met-memory-hours`, `--missing-frac`, `--missing-block-hours`, and `--nonstationary-weather-drift`) and optionally score a result against it, with `--evaluate` and a shuffled-weather null (`--shuffle-control`), via `nm.make_synthetic_benchmark` / `nm.evaluate_benchmark` |
| `normet world-benchmark` | The F1–F6 harness with no input table: `nm.world_model.benchmark_world_models` over `--families` (or F6's coupling sweep with `--sweep` and `--lambdas`) and `--methods` (`raw_linear`, `log1p_linear`, `raw_gam`, `log1p_gam`, `separable_wm`, `torch_wm`), at `--n-days`/`--n-samples`/`--noise-sd`/`--seed`; writes the long table and a summary naming the lowest-NRMSE method per group |
| `normet invert-footprints` | Joint multi-receptor source-footprint inversion from per-site footprint matrices (`nm.invert_multisite_footprints`) |
| `normet invert-source MATRIX` | Regularized single-receptor source inversion (`nm.invert_source_footprints`): `--series` (the observed table), `--date-col`/`--value-col`/`--region-cols`, `--alpha` (`auto`, one value or a candidate grid, blocked CV), `--signed`, `--n-bootstrap`/`--block-length`/`--seed`, and `--window-days`/`--step-days`/`--min-window-obs` for sliding intensities; writes the region table, contributions, rolling table and summary |
| `normet cluster-trajectories` | Group HYSPLIT back-trajectories into air-mass clusters (`nm.cluster_trajectories`): `--tdumps GLOB` reads the endpoints, `--metric euclidean` (Ward over tangent-plane km) or `angle` (Sirois–Bottenheim, with the optional `--backend rust`), `--n-clusters` or the TSV elbow, and optional `--series` with `--value-col` to summarise a target within each group; writes labels, centroids, summary and the TSV table |
| `normet footprint-matrix` | Time × region footprint matrix from HYSPLIT endpoints and named source regions (`nm.build_footprint_matrix`): `--tdumps GLOB` and `--region-file` (GeoJSON/Shapefile), the boundary-layer coupling (on by default, `--no-blh-coupled`, `--blh-factor`) and optional first-order `--decay-hours` / `--scavenging-coeff`; writes the date-indexed matrix `invert-footprints` regresses on |
| `normet screen-aq INPUT` | QA/QC screen of one observation column (`nm.screen_aq_data`): negatives/below-minimum, above-maximum, stuck-sensor plateaus, Tukey IQR outliers and out-of-range meteorology (`--met-bounds` or custom `--bounds` JSON), grouped by `--group-col`; writes the cleaned table, the per-row flags and the counts |
| `normet lag INPUT` | ACF/PACF of one series and, with `--driver`, its cross-correlation with a driver (`nm.analyze_lag`): `--max-lag`, `--prewhiten/--no-prewhiten`, `--max-ar`, `--alpha`, `--freq`; writes the curves and the suggested lags |
| `normet figure INPUT` | Lay a finished result out at a journal's print size: `--kind normalise\|decomposition\|imputation\|clusters\|embedding\|attention\|pdp\|chronos-pdp\|scm\|honest-did\|receptor-grid\|footprints\|world-rollout\|separability-landscape\|shapley\|scm-event-study\|scm-placebo\|scm-uncertainty\|anomalies\|polar\|roses\|cycles\|series` (clusters take `--summary`, optional `--labels`/`--tsv`, `--show-tsv`; embedding takes the vectors CSV `embed-sites` writes, reading its settings from the summary beside it; attention takes the groups CSV `chronos-attention` writes and reads `attention_time.csv` and `attention_summary.json` beside it, or takes `--time`/`--summary`; pdp/chronos-pdp take either dependence grid; scm takes the `scm` table and `--cutoff`, drawing the posterior bands when the table carries them; honest-did takes the `honest-did` table and optional `--method`/`--ci-level`/`--breakdown-m` for its labels; receptor-grid takes a `receptor_grid_*.csv` and reads `--grid-method`/`--grid-res`/`--receptor-lat`/`--receptor-lon`/`--n-matched` from the JSON beside it or the flags, with `--region-file` outlines; footprints takes the inversion's region table and reads the contributions, sliding intensities and fit statistics beside it or via `--contributions`/`--rolling`/`--r2`/`--rmse`; world-rollout takes the wide `<species>_actual` block, reads `world_rollout_summary.json` beside it or `--summary` for the certificate badge, and `--species` picks one; separability-landscape takes the record and needs `--model` (the archive `world-model --model-out` saved), with optional `--species`/`--gammas`; shapley takes the interactions summary and reads `<stem>_std_matrix.csv`/`<stem>_mean_matrix.csv` beside it (or `--std-matrix`/`--mean-matrix`), with `--stat std\|mean`; scm-event-study takes the scm table and `--cutoff`, shading an optional `--band`; scm-placebo and scm-uncertainty take the placebo/uncertainty table and `--cutoff`; anomalies takes the record on screen with `--score` (the events run's `<stem>_scores.csv`) and `--events`, `--value-col` naming the observed column and `--threshold` defaulting to the score file's; polar takes the record and its value/wind-direction/wind-speed columns (`--value-col`/`--wd-col`/`--ws-col`) with the per-cell `--statistic`; roses draws the wind and pollution roses from the same columns; cycles profiles one or more columns (`--value-col` or `--columns`) over the hour, weekday and month (`--cycles`, default those the record can show); series redraws one record column with an optional `--ci-low`/`--ci-high` interval and `--resample` rule, `--preset elsevier\|nature\|copernicus\|acs`, `--width-mm` (default: the guide's column), `--format pdf\|png\|svg\|tiff`, `--dpi` and `--title`; preflight findings are echoed, and the file is written through `normet.viz.figstyle.save_for_print` |
| `normet met-features INPUT` | Add meteorological physics features — wind components, ventilation, VPD — and, with `--include-memory`, causal ODE residence integrals per `--group-col` unit (`nm.add_met_physics_features`) |
| `normet world-model INPUT` | Separable latent world model: fit with a meteorological action head, de-weather one or more species, and write `<species>_observed` / `_normalised` / `_factual` / `_paired` (`--unpaired` leaves the last out) plus a JSON separability certificate (`nm.fit_world_model` / `SeparableWorldModel.normalise`); `--model-out` saves the archive `world-rollout` loads (separable GAM/linear/poly heads only) |
| `normet world-rollout INPUT` | A what-if window on a saved world model (`SeparableWorldModel.counterfactual_rollout`): `--model` (from `world-model --model-out`), `--start`/`--end`, `--disturbance-scale` (1 keeps the record, 0 the weather alone), repeatable `--shift ws=*1.2` / `--scenario` counterfactual weather, `--species-scale NO2=0.8`, and a moving-block `--n-boot`/`--block-hours` band; writes the wide `<species>_actual` / `_counterfactual` / `_difference` block (and `_p10`/`_p90`) plus a JSON summary of the metrics and certificate |
| `normet trend INPUT` | Mann–Kendall, Theil–Sen and the moving-block bootstrap interval of one series (`nm.trend`); `--estimator theil-sen` for the slower replicate estimator, `--bootstrap-scheme residual` for residual resampling, and `--aggregate monthly` to trend the monthly means (the scale a 12-point block bootstrap is written for); on an emission decomposition, `--value-col long-term` trends the separated component (`date_unix + emi_base`, `nm.long_term_series`) |
| `normet trend-breaks INPUT` | Segmented (piecewise) trend: where the record's slope breaks, with per-segment slopes and their intervals (`nm.detect_trend_breaks`); `--max-segments`, `--n-bootstrap`, `--seasonal-period` (steps, `auto` or `annual`), `--alpha`; `--value-col long-term` reads the decomposition's separated component as for `trend` |
| `normet rolling INPUT` | Rolling-window normalisation: one model for the record, each window resampled from its own period (`nm.rolling`) |
| `normet pdp RUN` | Partial dependence of a run archive's model (`nm.pdp`), or accumulated local effects with `--kind ale` (`nm.ale`, `--bins`); the archive is what `train` or `do-all --run-path` wrote |
| `normet chronos-pdp INPUT` | Future-only in-context partial dependence from the live Chronos model (`nm.chronos_pdp`): `--target`/`--met-vars`, `--vars`, `--grid-points`, `--n-anchors`, `--quantile-range`/`--quantiles`, `--horizon`, `--past-only`, and `--model-path`/`--context-length`/`--prediction-length`/`--device`; writes the long grid with the median response and its lower/upper quantile envelope |
| `normet chronos-attention INPUT` | White-box group and temporal attention weights (`nm.chronos_attention_attribution`): one forward pass with `--anchor` (empty takes the last horizon rows), `--horizon`, `--layers`, `--past-only` and the same display settings; writes `attention_groups.csv`, `attention_time.csv` and `attention_summary.json` to `--out` |
| `normet embed-sites INPUT` | Embed each site's series with Chronos (`nm.embed_multisite`) and read how separated the sites are: the silhouette against the number of groups (`nm.silhouette_curve`) and a PCA/UMAP projection (`nm.embedding_projection`); `--site-col`/`--value-col`/`--date-col`, auto or explicit `--context-length`, `--group-col`, `--k-range`, `--metric`, `--projection`, `--components`, `--seed`, optional `--figure`; writes the vectors, projection, curve and summary, choosing no grouping |
| `normet uncertainty RUN` | The estimate's spread split into weather resampling, model form and their interaction (`nm.decompose_uncertainty`); minutes on a long record |
| `normet backtest INPUT` | Rolling multi-horizon probabilistic verification (`nm.chronos_backtest`; needs `normet[foundation]`), supporting native Chronos-3 daily aggregate peaks (`--target-aggregation max\|mean`), vintage forecast replay (`--vintage-data`, `--weather-source`), exceedance thresholds (`--thresholds`), stratified error tables (`--stratified-out`), and checksummed provenance manifests (`--manifest-out`) |
| `normet calibration INPUT` | Reliability bins of a predictions table (`nm.calibration_curve`): mean prediction against mean outcome per quantile bin, with bias, RMSE and the observed 10-90 % spread |
| `normet select-donors PANEL` | Rank candidate donor units by pre-cutoff similarity to the treated unit, as the app's donor-similarity card does; `--method correlation` (default; with `--met-vars` each site's own weather response is removed first) or `--method embedding` (Chronos embeddings), writing the ranked table (`nm.select_donors`) |
| `normet scm-donut PANEL` | Donut-hole sensitivity: refit the classic SCM family after excluding every donor inside each `--radii` (km; default 0,25,50,100), with `--lat-col`/`--lon-col` and `--min-donors` (`nm.donut_hole_sensitivity`) |
| `normet scm-screen PANEL` | Screen the donor pool for SUTVA: drop donors inside `--min-distance-km`, beyond `--max-distance-km` or in `--exclude-sectors` (with `--n-sectors` labels), writing each donor's distance, sector and drop reason (`nm.screen_donors`) |
| `normet prepare-panel PANEL` | Densify a ragged panel before `scm`: coverage screen (`--min-coverage`), regular grid (`--freq`, `--date-from`/`--date-to`), gap interpolation with `--max-gap`; `--no-split-interpolation` interpolates across the cutoff (`nm.prepare_panel`) |
| `normet impute INPUT` | Covariate-conditioned gap imputation with Chronos (`nm.chronos_impute`) |
| `normet events INPUT` | Anomalous-episode detection on raw or de-weathered residuals (`nm.detect_events`); `--method iqr|isolation|stl_residual|chronos` with `--k` or `--alpha`, `--min-length`, and for Chronos the `--covariates` and `--direction`; `--value-col long-term` scores the emission decomposition's separated long-term component (`date_unix + emi_base`) |
| `normet diagnose INPUT` | Counterfactual separability of a normalised series (`nm.diagnose_normalisation` plus the factual-only audit): how much weather was removed, whether the meteorology still explains what is left, and the residual separability bounds |
| `normet report RUN_PATH` | Render a saved run archive as an HTML or Markdown report; `--title`, `--lang en\|zh`, and repeatable `--extra-image FILE` embeds a figure laid out for print (PNG/JPEG/SVG/GIF/WebP; HTML only) below the report's own plot |
| `normet info` | Show the installed version and the available backends |

`INPUT` is a table on disk (CSV, Parquet or Feather), and every command except `info`
writes its result to the path given by `--out` (`train` writes its model to
`--run-path`, and `--out` is optional there). `normet <command> --help` lists each
command's options.

## Examples

```bash
# One-shot normalisation; --run-path also saves a run archive (.joblib + .meta.json)
normet do-all my_site.csv --target PM2.5 \
  --covariates ws,wd,temp,RH,blh,date_unix,day_julian,weekday,hour \
  --resample-vars ws,wd,temp,RH,blh \
  --backend flaml --n-samples 300 --out normalised.csv --run-path runs/my_site

# The same in two steps: train once, then normalise as often as needed
normet train my_site.csv --target PM2.5 \
  --covariates ws,wd,temp,RH,blh,date_unix,day_julian,weekday,hour \
  --backend lightgbm --model-config '{"n_trials": 20, "num_leaves_max": 63}' \
  --run-path runs/my_site_model --out model_statistics.csv
normet normalise runs/my_site_model.joblib \
  --resample-vars ws,wd,temp,RH,blh --n-samples 300 --out normalised.csv

# Draw the resampled variables from another table, e.g. a reference period
normet normalise runs/my_site_model.joblib \
  --resample-data met_2015_2019.csv --out normalised_ref.csv

# Decomposition
normet decompose my_site.csv --target PM2.5 \
  --covariates ws,wd,temp,RH,blh,date_unix,day_julian,weekday,hour \
  --method emission --out emission.csv

# Meteorological attribution by physical group, with exact Shapley values
normet decompose my_site.csv --target PM2.5 \
  --covariates ws,wd,temp,RH,blh,date_unix,day_julian,weekday,hour \
  --method meteorology --groups "wind=ws,wd; thermo=temp,RH; blh=blh" \
  --attribution shapley --out meteorology.csv

# Main effects and pairwise Grabisch-Roubens interactions (exact Shapley)
normet decompose my_site.csv --target PM2.5 --covariates ws,wd,temp,RH,blh \
  --method meteorology --interactions --out met.csv

# SCM
normet scm panel.csv --treated MY1 --cutoff 2019-04-01 \
  --date-col date --unit-col code --outcome-col NO2_dw --out scm.csv

# Rank donors, and measure the effect's dependence on the nearest ones
normet select-donors panel.csv --treated MY1 --cutoff 2019-04-01 \
  --met-vars ws,wd,temp,RH,blh --out donors.csv
normet scm-donut panel.csv --treated MY1 --cutoff 2019-04-01 \
  --radii 0,25,50,100 --lat-col lat --lon-col lon --out donut.csv

# How fragile the fitted effect is to a parallel-trends violation
normet honest-did scm.csv --cutoff 2019-04-01 --method smoothness \
  --out scm_honest_did.csv

# Staggered adoption: one control per treated unit, pooled by permutation
normet scm-staggered panel.csv --treated MY1,BCN \
  --cutoffs MY1=2019-04-01,BCN=2020-01-01 \
  --events-out staggered_events.csv --out staggered.csv

# Densify a ragged panel, then screen the pool the fit may borrow from
normet prepare-panel ragged.csv --treated MY1 --cutoff 2019-04-01 --out dense.csv
normet scm-screen dense.csv --treated MY1 --min-distance-km 5 --exclude-sectors N,NE \
  --lat-col lat --lon-col lon --out screen.csv

# The time x region weights a source inversion regresses on
normet footprint-matrix --tdumps '/data/tdump_*' --region-file regions.geojson \
  --out footprints.csv

# The intensities of those regions in an observed record, sliding by week
normet invert-source footprints.csv --series my_site.csv --alpha auto \
  --window-days 7 --step-days 1 --out inversion

# Zero-shot de-weathering with Chronos-3 (needs normet[foundation])
normet deweather my_site.csv \
  --target PM2.5 --met-vars t2m,blh,u10,v10 --out normalised.csv

# A report from the saved run, with the print figure attached
normet report runs/my_site.joblib --out report.html --extra-image figure.png

# Show installed version and available backends
normet info
```

## Backend settings and the resample dataset

`do-all`, `train` and `decompose` take the backend's settings as a JSON object in
`--model-config`, with the keys of the library's `model_config` (LightGBM:
`n_trials`, `cv_folds`, `nrounds`, `early_stopping_rounds`, `learning_rate_min`,
`learning_rate_max`, `num_leaves_min`, `num_leaves_max`, `cv_strategy`, `cv_embargo`; FLAML:
`max_iter`, `time_budget`, `estimator_list`, `metric`, `cv_strategy`, `cv_embargo`). A key
left out keeps its default. Both score their trials on folds that are contiguous in time and one
day apart (`"cv_strategy": "random"` for random ones).

`do-all` and `normalise` draw the resampled variables from the record itself, or from
the table given by `--resample-data`. That table needs a column for each resampled
variable; calendar variables can be derived from its `date` column, rows with a
missing value are left out, and `do-all --normalise-method dml` requires the `date`
column.

## Meteorological attribution and its groups

`decompose --method meteorology` attributes observed − normalised to each
weather variable. `--groups "name=col1,col2; name2=col3"` counts a named group
as one player, and every meteorological covariate the run names must appear in
exactly one group. `--attribution sequential|shapley` chooses the split:
sequential fixes one player at a time and depends on their order; Shapley
averages each player's effect over every order, exactly over all 2^k coalitions
for at most 10 players, and `--n-permutations` samples orders for more. The
default (auto) is Shapley when groups are given and sequential otherwise.
`--interactions` switches the run to exact Shapley and writes the
Grabisch–Roubens main effects and pairwise indices -- each pair's joint effect
beyond its two parts -- beside the decomposition as
`<out>_interactions.csv` (`--interactions-out` names it), with the temporal-σ
and signed-mean matrices beside it (`<stem>_std_matrix.csv`,
`<stem>_mean_matrix.csv`) for the interaction heatmap. It needs an AutoML
backend, not the Chronos backend; the in-context version is `normet icn-decompose`, and
`normet shapley-interactions` writes the same summary and matrices alone.

The live Chronos model can also be inspected directly, with no fitted
surrogate in between: its own in-context dependence curves and the
attention weights of one forward pass.

```bash
normet chronos-pdp my_site.csv --target PM2.5 --met-vars ws,temp,RH,blh \
  --vars ws --grid-points 25 --n-anchors 8 --out chronos_pdp.csv
normet chronos-attention my_site.csv --target PM2.5 --met-vars ws,temp,RH,blh \
  --horizon 24 --out attention/
normet figure attention/attention_groups.csv --kind attention --out attention.pdf
```

`chronos-attention` is a white-box Chronos-2 diagnostic. It loads
`amazon/chronos-2` by default even though de-weathering now defaults to
Chronos-3-small; `--model-name` selects another Chronos-2 checkpoint.

The same dependence grid, a conditional-inference fit and its sensitivity
bounds each lay out for print with the labels their run used:

```bash
normet figure chronos_pdp.csv --kind chronos-pdp --out chronos_dependence.pdf
normet figure scm.csv --kind scm --cutoff 2023-04-01 --out scm_dashboard.pdf
normet figure scm_honest_did.csv --kind honest-did --method relative_magnitude \
  --ci-level 0.95 --breakdown-m 0.9 --out honest_did.pdf
```

The fit checks' written tables are figures of their own: the event study
marks the cutoff and shades the placebo band, the placebo and resampling
tables shade their own bands, and an anomaly score file is drawn under the
series it scores, with the episodes shaded (`--threshold` defaults to the
value the score file recorded):

```bash
normet figure scm.csv --kind scm-event-study --cutoff 2023-04-01 \
  --band scm_placebo_space.csv --out event_study.pdf
normet figure scm_placebo_space.csv --kind scm-placebo --cutoff 2023-04-01 \
  --out placebo.pdf
normet figure scm_uncertainty_jackknife.csv --kind scm-uncertainty \
  --cutoff 2023-04-01 --out uncertainty.pdf
normet figure my_site.csv --kind anomalies --score events_scores.csv \
  --events events.csv --value-col PM2.5 --out anomaly_strip.pdf
```

The table's own views print as they draw on the Data page — the polar
binning at its own statistic, the two roses, and the cycle profiles:

```bash
normet figure panel.csv --kind polar --value-col PM2.5 --out polar.pdf
normet figure panel.csv --kind roses --value-col PM2.5 --out roses.pdf
normet figure panel.csv --kind cycles --columns PM2.5,NO2 --cycles hour,month \
  --out cycles.pdf
```

A single column with the interval a run wrote beside it prints too, the
generic series view:

```bash
normet figure scm_uncertainty_jackknife.csv --kind series --value-col effect \
  --ci-low low --ci-high high --out effect_series.pdf
```

The transport steps' results are maps and rank panels; their companion files
carry what the long tables cannot:

```bash
normet figure receptor_grid_wcwt.csv --kind receptor-grid --region-file regions.geojson \
  --out source_map.pdf
normet figure source_inversion_regions.csv --kind footprints --out inversion.pdf
```

The interaction summary is time-averaged; the heatmap redraws from the two
matrices the run wrote beside it, the default temporal σ or the signed mean:

```bash
normet figure interactions.csv --kind shapley --stat mean --out interactions_mean.pdf
```

The multi-site question is different: how many groups of the sites' own
behaviour the panel carries, and what their space looks like. The command
scores the silhouette and draws the projection without choosing a grouping
for you; `--group-col` only colours the diagnostic figure.

```bash
normet embed-sites panel.csv --value-col PM2.5 --group-col kind --out embedding/
normet figure embedding/embedding_vectors.csv --kind embedding --out embedding.pdf
```

## The world-model backend

`train`, `do-all`, `decompose` and `rolling` accept `--backend world_model`: a
separable latent world model that fits in milliseconds, has no hyperparameters to
search and averages over the weather by quadrature, without random draws.

```bash
normet train my_site.csv --target PM2.5 --covariates ws,wd,temp,RH,blh \
  --backend world_model --run-path runs/my_site_wm --out model_statistics.csv
normet normalise runs/my_site_wm.joblib --out normalised.csv
normet decompose my_site.csv --target PM2.5 --covariates ws,wd,temp,RH,blh \
  --backend world_model --method meteorology --out meteorology.csv
```

The fitted model can be archived and rolled over a window as a what-if; with
`--disturbance-scale 0` the counterfactual is what the weather alone would
have produced, and a shift (or a scenario table) asks what a different
weather would have done:

```bash
normet world-model my_site.csv --target PM2.5 --met ws,wd,temp,RH,blh \
  --model-out runs/my_site_wm.json.gz --out normalised.csv
normet world-rollout my_site.csv --model runs/my_site_wm.json.gz \
  --start 2023-01-31 --end 2023-02-05 --disturbance-scale 0 \
  --shift 'ws=*1.8' --n-boot 100 --out rollout.csv --summary rollout.json
```

Both world-model views lay out for print without refitting: the rollout from
its wide block (the summary adds the certificate badge), the landscape from
the record plus the archive (the archive holds the selected γ):

```bash
normet figure rollout.csv --kind world-rollout --summary rollout.json --out rollout.pdf
normet figure my_site.csv --kind separability-landscape \
  --model runs/my_site_wm.json.gz --out separability.pdf
```

The benchmark harness scores the model and its coordinate-fixed baselines on
the synthesised families, with no input table at all; `--sweep` instead
sweeps F6's coupling strength to show where separability stops holding:

```bash
normet world-benchmark --families F1_additive,F6_interaction_dial \
  --methods raw_linear,separable_wm --n-days 45 --n-samples 80 \
  --out world_benchmark.csv
normet world-benchmark --sweep --lambdas 0,0.5,1 \
  --methods raw_linear,separable_wm --out world_sweep.csv
```

- It builds its own calendar terms, so calendar covariates are ignored.
- All of its meteorology is resampled together: `--resample-vars` may only name every
  weather predictor. `--resample-data` is honoured.
- `--n-samples` matters only with `--method mc`.
- `train` saves a model fitted to all rows; its statistics come from a second fit to
  the training rows.
- The `--model-config` keys are those of `nm.WorldModelConfig`, not the tree keys.
- `uncertainty` compares tree models and refuses a world model's archive, and
  `--normalise-method dml` does not apply to it.
- `decompose` writes the same columns as for a tree model. `--method meteorology` adds
  `met_base`, one column per weather variable and `met_noise` (equal to `-met_base`,
  since the variables account for all of `met_total`). `--method emission` splits the
  normalised series into `emi_base`, `date_unix`, `day_julian` (records of 180 days or
  more), `weekday`, `hour` and `emi_noise`. Below a year of record, read `date_unix`
  and `day_julian` as their sum: the model cannot tell them apart. Correlated weather
  variables share their effect between them, so read them as a group.

## Configuration files

The data subcommands (`do-all`, `train`, `normalise`, `decompose`, `deweather`,
`scm`, `cv`) can read
their options from a YAML file via `--config`; flags given on
the command line take precedence over the file's values. The keys are the option
names with underscores, and list-valued options may be written as YAML lists
(`report` and `info` take no `--config`; `scm` reads its backend from the key
`scm_backend`, not `backend`):

```yaml
# config.yaml
target: PM2.5
covariates: [ws, wd, temp, RH, blh, date_unix, day_julian, weekday, hour]
resample_vars: [ws, wd, temp, RH, blh]
backend: flaml
n_samples: 300
split_method: random
train_fraction: 0.75
```

```bash
normet do-all my_site.csv --config config.yaml --out normalised.csv
```


## Offline study and incremental checks

Use a separate output folder for each study. These examples expect a `date`
column, numeric `NO2` and meteorological columns `ws`, `t2m` and `blh`.

```bash
normet lab station.csv --target NO2 --met-cols ws,t2m,blh --question "What is the daily trend?" --max-revisions 2 --memory-db studies.sqlite --out study
normet verify-capsule study/capsule.zip
normet monitor baseline.csv batch.csv --target NO2 --met-cols ws,t2m,blh --state monitor.json --auto-investigate --out investigation
```

For synthetic control, specify `--unit-col`, `--treated-unit` and `--cutoff`.
The reviewer checks held-out pre-intervention fit, spatial placebos, a
backdated intervention and the signs of leave-one-donor-out estimates for
up to 12 donors. For separate site fits use `--site-col`. A failed site
blocks the combined conclusion while preserving the successful fits in
the Python result.

The monitor processes a single batch on each invocation. Reuse `--state`
for the same stream and supply rows in chronological batches. Late rows at
or before the watermark are ignored. Without a supplied Python prediction
model it fits a linear weather adjustment on the baseline. A critical alert
with `--auto-investigate` starts at most one investigation per batch.

In Python, `normet.agent.evaluate_strategy_promotion` compares matched,
seeded synthetic benchmarks. The default set covers additive and
multiplicative recovery and an out-of-support scenario. Optional
`night_eiv` and `thermal_mediation` cases perturb nocturnal boundary-layer
measurements and inject heating-related emissions. Promotion requires
refusing the out-of-support scenario and preserving each core error metric
within tolerance. Synthetic results alone cannot establish performance at a
real site.
