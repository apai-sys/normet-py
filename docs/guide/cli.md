# Command-line interface

The `cli` extra installs a unified `normet` command organized around one primary
normalisation entrypoint (`normet do-all`), two-step model reuse (`train` / `normalise`),
seven orthogonal domain groups, and publication outputs:

```bash
pip install "normet[cli]"
normet --help
```

## Top-level structure (13 entries)

| Command | Role |
|---|---|
| `normet do-all INPUT` | Unified meteorological normalisation across **3 orthogonal axes**: `--engine` (`tree \| crossfit \| dml \| world_model \| chronos \| shock_ssm \| iv`, default `tree` with `--tree-backend lightgbm \| flaml`), `--integration` (`auto \| exact \| fast \| mc`), and `--climate` (`record \| static \| shifting \| dual_penalty`) |
| `normet train INPUT` | Step 1 of two-step normalisation: fit and archive one reusable tree or world model (`--backend lightgbm \| flaml \| world_model`, `--run-path`) |
| `normet normalise RUN` | Step 2 of two-step normalisation: normalise a saved model archive with custom `--resample-vars`, `--resample-data`, `--integration auto\|exact\|fast\|mc`, or `--auto` convergence |
| `normet analyse ...` | `decompose`, `shapley`, `trend`, `trend-breaks`, `events`, `tails`, `pdp`, `uncertainty`, `rolling` |
| `normet audit ...` | `diagnose`, `mediation`, `eiv`, `feedback`, `screen`, `lag`, `cv`, `backtest`, `calibration` |
| `normet physics ...` | `ox`, `regime`, `path`, `tracer`, `simex`, `calibrate-met`, `fuse-blh`, `features`, `rollout` |
| `normet scm ...` | `run`, `staggered`, `donut`, `screen`, `select-donors`, `honest-did`, `prepare-panel` |
| `normet transport ...` | `cluster`, `footprint`, `invert`, `invert-multisite` |
| `normet chronos ...` | `finetune`, `impute`, `decompose`, `pdp`, `attention`, `embed-sites` |
| `normet lab ...` | `autopilot`, `study`, `monitor`, `verify-capsule`, `inspect-run`, `benchmark`, `world-benchmark` |
| `normet figure INPUT` | Lay out any finished result table at a journal's print dimensions (`--preset elsevier\|nature\|copernicus\|acs`) |
| `normet report RUN_PATH` | Render a saved run archive as an HTML or Markdown provenance report |
| `normet info` | Show installed package version, dependencies and available backends |

`INPUT` is a table on disk (CSV, Parquet or Feather), and every analysis command writes
its primary output to `--out`. Run `normet <group> --help` or
`normet <group> <subcommand> --help` for full option documentation.

## Unified `normet do-all` examples

```bash
# 1. Default classic tree engine (LightGBM + exact Safe-Rust integration)
normet do-all my_site.csv --target NO2 \
  --covariates ws,wd,t2m,blh,date_unix,day_julian,weekday,hour \
  --integration exact --out normalised.csv --run-path runs/my_site

# 2. Embargoed out-of-fold cross-fitting or Double-ML (Robinson partialling)
normet do-all my_site.csv --target NO2 --covariates ws,wd,t2m,blh \
  --engine crossfit --cv-folds 5 --embargo 24 --out cf.csv
normet do-all my_site.csv --target NO2 --covariates ws,wd,t2m,blh \
  --engine dml --dml-cutoff-days 30 --tree-backend flaml --out dml.csv

# 3. Dual static vs trailing-window climate penalty (replaces standalone climate-penalty)
normet do-all my_site.csv --target NO2 --covariates ws,wd,t2m,blh,date_unix,day_julian,weekday,hour \
  --engine tree --climate dual_penalty \
  --static-start 2016-01-01 --static-end 2018-12-31 --shifting-years 1 \
  --trends-out climate_trends.csv --summary climate_summary.json --out dual.csv

# 4. Separable latent world model (multi-species, optional archived model for rollout)
normet do-all my_site.csv --target NO2,O3 --covariates ws,wd,t2m,blh \
  --engine world_model --met-head gam --model-out runs/wm.json.gz \
  --summary wm_summary.json --out wm.csv

# 5. Zero-shot Chronos In-Context Normalisation (needs normet[foundation])
normet do-all my_site.csv --target NO2 --covariates ws,wd,t2m,blh \
  --engine chronos --chronos-mode icn --task-mode pre_intervention_frozen \
  --freeze-at 2020-03-23 --placebo-audit --out chronos_icn.csv

# 6. Sparse emission-shock state-space model (gap-tolerant, tree or gam met head)
normet do-all my_site.csv --target NO2 --covariates ws,wd,t2m,blh \
  --engine shock_ssm --met-head tree --train-size 1080 \
  --events-out shocks.csv --summary shock_summary.json --out shock_ssm.csv

# 7. Trap 3 exogenous-synoptic IV normalisation with Hansen J exclusion refusal
normet do-all my_site.csv --target PM2.5 --engine iv \
  --synoptic z500,omega500,ssrdc --feedback-vars blh,t2m \
  --summary iv_summary.json --out iv.csv
```

## Two-step reuse, analysis, audits, physics, SCM & transport

```bash
# Train once, normalise repeatedly against different pools
normet train my_site.csv --target PM2.5 --covariates ws,wd,t2m,blh,date_unix,day_julian,weekday,hour \
  --backend lightgbm --run-path runs/my_site_model --out model_stats.csv
normet normalise runs/my_site_model.joblib --integration exact --out normalised.csv
normet normalise runs/my_site_model.joblib --resample-data met_2015_2019.csv --out ref.csv

# Decomposition, trends, events and distributional tail extremes
normet analyse decompose my_site.csv --target PM2.5 --covariates ws,wd,t2m,blh --method meteorology --interactions --out met.csv
normet analyse trend normalised.csv --value-col normalised --out trend.csv
normet analyse events normalised.csv --value-col normalised --method iqr --out events.csv
normet analyse tails runs/my_site_model.joblib --pollutant NO2 --threshold WHO2021 --out tails.csv

# Audits (separability, Trap 1/2/3, QA/QC, CV, backtest)
normet audit diagnose normalised.csv --met my_site.csv --out diagnose.txt
normet audit mediation my_site.csv --target PM2.5 --temp-col t2m --out mediation.json
normet audit eiv normalised.csv --met my_site.csv --out eiv.json
normet audit feedback my_site.csv --target PM2.5 --synoptic z500,omega500 --feedback-vars blh --out feedback.json
normet audit cv my_site.csv --target PM2.5 --covariates ws,wd,t2m,blh --out cv.csv

# Physics & counterfactual world-model rollout
normet physics ox my_site.csv --covariates ws,wd,t2m,blh --out ox.csv
normet physics path my_site.csv --target PM2.5 --dispersion-vars ws,blh --thermal-vars t2m --out path.csv
normet physics rollout my_site.csv --model runs/wm.json.gz --start 2023-01-31 --end 2023-02-05 --shift 'ws=*1.8' --out rollout.csv

# Synthetic control & panel causal inference
normet scm prepare-panel ragged.csv --treated MY1 --cutoff 2019-04-01 --out dense.csv
normet scm select-donors dense.csv --treated MY1 --cutoff 2019-04-01 --out donors.csv
normet scm run dense.csv --treated MY1 --cutoff 2019-04-01 --date-col date --unit-col code --outcome-col NO2_dw --out scm.csv
normet scm honest-did scm.csv --cutoff 2019-04-01 --method smoothness --out honest_did.csv

# Back-trajectory transport & source inversion
normet transport cluster --tdumps '/data/tdump_*' --out clusters/
normet transport footprint --tdumps '/data/tdump_*' --region-file regions.geojson --out footprints.csv
normet transport invert footprints.csv --series my_site.csv --alpha auto --out inversion/

# Chronos foundation-model utilities
normet chronos finetune my_site.csv --target PM2.5 --met-vars ws,t2m,blh --mode lora --out ckpt/
normet chronos impute my_site.csv --target PM2.5 --met-vars ws,t2m,blh --out imputed.csv
normet chronos decompose my_site.csv --target PM2.5 --met-vars ws,t2m,blh --out icn_decomp.csv
normet chronos embed-sites panel.csv --value-col PM2.5 --out embeddings/

# Autonomous workflows, capsules & benchmarks
normet lab autopilot my_site.csv --target NO2 --covariates ws,t2m,blh --out autopilot_run/
normet lab study my_site.csv --target NO2 --met-cols ws,t2m,blh --question "What is the daily trend?" --out study/
normet lab verify-capsule study/capsule.zip
normet lab monitor baseline.csv batch.csv --target NO2 --met-cols ws,t2m,blh --state monitor.json
normet lab benchmark --family F1_additive --out bench/
normet lab world-benchmark --families F1_additive,F6_interaction_dial --out wm_bench.csv

# Publication figures & reports
normet figure normalised.csv --kind normalise --preset nature --out fig1.pdf
normet report runs/my_site.joblib --out report.html --extra-image fig1.pdf
normet info
```

## Configuration files

Data commands support `--config config.yaml`; CLI flags override YAML keys. Keys match
option names with underscores (for example `engine`, `tree_backend`, `integration`,
`climate`, `target`, `covariates`, `resample_vars`, `n_samples`, `split_method`):

```yaml
# config.yaml
engine: tree
tree_backend: lightgbm
integration: exact
climate: record
target: PM2.5
covariates: [ws, wd, t2m, blh, date_unix, day_julian, weekday, hour]
resample_vars: [ws, wd, t2m, blh]
split_method: blocked
train_fraction: 0.75
```

```bash
normet do-all my_site.csv --config config.yaml --out normalised.csv
```
