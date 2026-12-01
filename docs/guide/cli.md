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
| `normet do-all INPUT` | Prepare → train → normalise (`nm.do_all`); `--backend chronos-2` for the zero-shot path, `--normalise-method dml` for Double-ML deweathering, `--control-variates` and `--block-mode markov` for variance-reduced resampling |
| `normet train INPUT` | The first half of `do-all`: prepare the data and fit one model (`nm.build_model`), saved to `--run-path`; `--out` writes its statistics on each split |
| `normet normalise RUN` | The second half: normalise the record of a saved model (`nm.normalise`); RUN is an archive written by `train` or `do-all --run-path`, whose settings are the defaults |
| `normet decompose INPUT` | Emission or meteorology decomposition (`nm.decompose`) |
| `normet deweather INPUT` | Zero-shot meteorological normalisation with Chronos-2 (needs `normet[foundation]`); `--method icn` adds the in-context path, with `--surprise-tau`, and `--save-bank` / `--bank` for offline draw reuse (a supplied `--surprise-tau` re-weights the loaded draws) |
| `normet scm INPUT` | Synthetic control on a panel table (`nm.run_scm`); `--backend deweathered` / `transport` for the staged and spillover-adjusted engines |
| `normet cv INPUT` | Walk-forward cross-validation (`nm.cv_score`) |
| `normet normalise-ox INPUT` | Conserved $\mathrm{O_x\text{–}NO_x}$ photochemical deweathering (`nm.normalise_ox_invariant`) |
| `normet normalise-regime INPUT` | Precursor-regime-conditioned deweathering of a secondary pollutant (`nm.normalise_regime_conditioned`) |
| `normet icn-decompose INPUT` | In-context group Shapley meteorological attribution with Chronos-2 (`nm.icn_decompose`; needs `normet[foundation]`) |
| `normet shapley-interactions INPUT` | Main effects plus pairwise Grabisch–Roubens Shapley interactions (`nm.shapley_interactions`) |
| `normet benchmark` | Generate a synthetic ground-truth benchmark family (F1–F6, with F6's `--interaction-lambda` and `--floor-clip-quantile`) and optionally score a result against it (`nm.make_synthetic_benchmark` / `nm.evaluate_benchmark`) |
| `normet invert-footprints` | Joint multi-receptor source-footprint inversion from per-site footprint matrices (`nm.invert_multisite_footprints`) |
| `normet met-features INPUT` | Add meteorological physics features — wind components, ventilation, VPD — and, with `--include-memory`, causal ODE residence integrals per `--group-col` unit (`nm.add_met_physics_features`) |
| `normet world-model INPUT` | Separable latent world model: fit with a meteorological action head, de-weather one or more species, and write `<species>_observed` / `_normalised` / `_factual` plus a JSON separability certificate (`nm.fit_world_model` / `SeparableWorldModel.normalise`) |
| `normet trend INPUT` | Mann–Kendall, Theil–Sen and the moving-block bootstrap interval of one series (`nm.trend`); `--estimator theil-sen` for the slower replicate estimator |
| `normet rolling INPUT` | Rolling-window normalisation: one model for the record, each window resampled from its own period (`nm.rolling`) |
| `normet pdp RUN` | Partial dependence of a run archive's model (`nm.pdp`); the archive is what `train` or `do-all --run-path` wrote |
| `normet uncertainty RUN` | The estimate's spread split into weather resampling, model form and their interaction (`nm.decompose_uncertainty`); minutes on a long record |
| `normet backtest INPUT` | Rolling multi-horizon probabilistic verification (`nm.chronos_backtest`; needs `normet[foundation]`) |
| `normet impute INPUT` | Covariate-conditioned gap imputation with Chronos-2 (`nm.chronos_impute`) |
| `normet events INPUT` | Anomalous-episode detection on raw or de-weathered residuals (`nm.detect_events`) |
| `normet report RUN_PATH` | Render a saved run archive as an HTML or Markdown report |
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
  --backend lightgbm --model-config '{"n_trials": 20, "cv_strategy": "blocked"}' \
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

# SCM
normet scm panel.csv --treated MY1 --cutoff 2019-04-01 \
  --date-col date --unit-col code --outcome-col NO2_dw --out scm.csv

# Zero-shot de-weathering with Chronos-2 (needs normet[foundation])
normet deweather my_site.csv \
  --target PM2.5 --met-vars t2m,blh,u10,v10 --out normalised.csv

# A report from the saved run
normet report runs/my_site.joblib --out report.html

# Show installed version and available backends
normet info
```

## Backend settings and the resample dataset

`do-all`, `train` and `decompose` take the backend's settings as a JSON object in
`--model-config`, with the keys of the library's `model_config` (LightGBM:
`n_trials`, `cv_folds`, `nrounds`, `early_stopping_rounds`, `learning_rate_min`,
`learning_rate_max`, `num_leaves_min`, `num_leaves_max`, `cv_strategy`; FLAML:
`max_iter`, `time_budget`, `estimator_list`, `metric`, `cv_strategy`). A key left out
keeps its default.

`do-all` and `normalise` draw the resampled variables from the record itself, or from
the table given by `--resample-data`. That table needs a column for each resampled
variable; calendar variables can be derived from its `date` column, rows with a
missing value are left out, and `do-all --normalise-method dml` requires the `date`
column.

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
