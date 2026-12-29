# Weather normalisation

The core idea: hold every other feature fixed and *resample* the meteorology so
the model averages out weather variability, giving a concentration series under a specified weather
distribution. Its remaining variation may include emissions, changing
background, unmodelled chemistry and measurement error. Interpreting it
as a policy effect requires a separate identification design.

## One-shot pipeline

```python
import numpy as np
import pandas as pd
import normet as nm

df = pd.read_csv("my_site.csv", parse_dates=["date"])

feats = ["t2m", "blh", "u10", "v10", "date_unix", "day_julian", "weekday", "hour"]
met_vars = ["t2m", "blh", "u10", "v10"]

out, model, df_prep = nm.do_all(
    df=df,
    target="PM2.5",
    backend="flaml",
    covariates=feats,
    variables_resample=met_vars,
    n_samples=300,
)
out.head()
```

`out` is a DataFrame indexed by date with columns `observed` and `normalised`.

## Reusing a normalisation design

Keep the column roles, weather distribution and engine settings separate
when comparing designs. For example, this migration preserves the predictor
order and the original resampling subset.

```python
cfg = nm.SingleConfig(
    target="PM2.5", covariates=feats, variables_resample=met_vars,
    backend="lightgbm", split_method="ts", embargo=24,
    method="mc", stratify_by="hour", n_samples=100,
)
roles, climate, engine = cfg.to_specs()
assert roles.inferred
restored = nm.EngineSpec.from_json(engine.to_json())
out, model, df_prep = nm.do_all(
    df, config=cfg, schema=roles, climate_spec=climate, engine_spec=restored,
)
```

Review inferred roles before interpreting the result. Names alone cannot
establish that weather is exogenous. For example, wind speed can affect both
local dispersion and emissions. A column assigned both roles enters the
model once. `CausalMetSchema.infer_from_columns(feats)` keeps unfamiliar
predictors fixed by default. Conversion from a legacy config retains its
original choice of resampled columns.

For a fixed historical reference, use
`nm.ReferenceClimateSpec(mode="static_climatology", static_pool="resample_df")`
and pass the historical weather frame as `resample_df`. Keep the data with the
analysis inputs. The saved specification contains only the pool name.

## How the weather is averaged

The normalised value of a row is its prediction averaged over every row of the
weather pool. By default (`method="auto"`) no draws are taken, and the result
says how the average was computed:

```python
out = nm.normalise(df_prep, model, covariates=feats, variables_resample=met_vars)
out.attrs["normalise_integration"]
# {'route': 'exact'}
# or {'route': 'quadrature', 'n_strata': 160, 'n_anchors': 24}
```

| `route` | When | What it is |
|---|---|---|
| `exact` | A LightGBM, random-forest or extra-trees model (also as FLAML's choice) with the optional Rust extension, and no quantiles, `return_discretisation_band` or arithmetic log back-transform; or a pool no larger than `n_strata` | Every pool row, at its own weight |
| `quadrature` | Otherwise, on the default route | The pool is cut into `n_strata` strata (default 160) along the model's response, one representative row each. `n_anchors` rows (default 24, chosen by clustering how the rows respond) are averaged over the whole pool, and each row takes its anchor's exact mean plus the strata's estimate of the difference |
| `world_quadrature` | Deterministic world-model integration | A quantile rule with `n_quad` nodes in latent space |
| `monte_carlo` | `method="mc"`, or an option only draws support (`return_mc_se`, `block_hours`, `stratify_by`, ...) | The mean of `n_samples` random draws |
| `single_pass` | Nothing is resampled | The prediction at the observed values |

The anchors matter when a row's own predictors (hour, trend, traffic) change how
it responds to the weather: the strata come from one reference row, so such a
row carried a systematic error. On a year of synthetic hourly LightGBM fits it
was -0.07% to -0.25% of the mean, and more strata did not remove it; with the
anchors it was 0.04% or less. On the MY1 example (FLAML's LightGBM, nine weather
variables) the worst monthly error fell from 0.45 to 0.06 µg m⁻³ and the row
RMSE from 1.0% to 0.44%, the mean error staying near 0.1% with either sign.
The anchors cost at most a quarter more predictions. `n_anchors=0` restores
the plain quadrature. `n_strata` and `n_anchors` are taken by `normalise`,
`do_all`, `do_all_unc`, `crossfit_normalise` and `dml_normalise`, by `decompose`
as `normalise_n_strata` and `normalise_n_anchors`, and by `normet normalise` and
`normet do-all` as `--n-strata` and `--n-anchors`. The window's Methods paragraph
reports the route its normalisation took.

## Quantile bands (resampling uncertainty)

For a single trained model, ask `normalise` for quantile columns:

```python
out = nm.normalise(
    df=df_prep, model=model,
    covariates=feats, variables_resample=met_vars,
    n_samples=300,
    return_quantiles=(0.025, 0.5, 0.975),
)
# columns: observed, normalised, q025, q500, q975
```

These bands reflect *resampling* uncertainty (one model, many shuffles). For
*model* uncertainty (many seeds, each with its own training run), use
`nm.do_all_unc` which trains several models and combines them.

## Counterfactual "what-if" conditions

The `conditional_on` argument restricts the resample pool:

```python
# What would PM2.5 have been with summer-like meteorology?
out_summer = nm.normalise(
    df=df_prep, model=model,
    covariates=feats, variables_resample=met_vars,
    resample_df=df_prep.assign(month=df_prep["date"].dt.month),
    conditional_on={"month": [6, 7, 8]},
)

# Holding wind direction in the south-westerly sector
out_sw = nm.normalise(
    df=df_prep, model=model,
    covariates=feats, variables_resample=met_vars,
    resample_df=df_prep.assign(
        wdir=np.degrees(np.arctan2(-df_prep["u10"], -df_prep["v10"])) % 360
    ),
    conditional_on={"wdir": lambda d: 180 <= d <= 270},
)
```

Values may be scalar (exact match), an iterable (`isin` semantics), or a
callable (any boolean mask). A filter column must exist in the resampling
pool — a covariate kept by `check_data`, or a column of `resample_df` (the
`assign` calls above add `month` and `wdir` to the pool without retraining
the model).

(log-scale-fits)=
## Log-scale fits (low-concentration, multi-decade pollutants)

A pollutant that ranges from sub-unit to hundreds of µg/m³ spends most of its
raw-scale variance on its high hours, so a linear fit buys accuracy where the
policy question is least — and the values a health assessment actually reads
are the low ones. Fitting on `log1p(value)` makes errors count in relative
rather than absolute terms — a fixed relative miss maps to a bounded error at
every level, while its absolute error grows with the level:

```python
out, model, df_prep = nm.do_all(
    df=df,
    target="PM2.5",
    backend="flaml",
    covariates=["t2m", "blh", "u10", "v10", "hour"],
    variables_resample=["t2m", "blh", "u10", "v10"],
    n_samples=300,
    log_transform=True,
)
```

What the flag changes, and what it doesn't:

- The model **trains on `log1p(value)`** and the de-weathering resamples and
  predicts on that scale; every column of `out` — `observed`, `normalised`,
  the quantile columns — is back-transformed through `expm1`, so the result
  is in the original units and non-negative by construction.
- The returned `df_prep` carries `log1p(value)` in its `value` column: it is
  the frame the model was trained on, which is what you want for
  `nm.modStats(df_prep, model)`.
- `nm.do_all_unc` accepts the same flag; every ensemble member trains on the
  log scale, the ensemble output is in original units, and the per-member
  statistics that drive the weights are log-space (the scale each member was
  fitted on).
- `nm.normalise` accepts it too, for a model you trained yourself: pass the
  frame and the model in the log1p space, get the original-scale result back.
- Rows that share a timestamp are averaged on the scale `back_transform` names.
  The default `"geometric"` averages them on the log1p scale, as it averages
  the weather draws, so on such a date `observed`, `factual` and `normalised`
  are geometric means. `"arithmetic"` and `"smearing"` average concentrations.
  Every execution path follows the same rule.
- It needs a non-negative target: a concentration that is negative in the
  original units is rejected with an error giving the count and minimum of the
  offending values.
- The HTML report (via `make_run`'s `config`) notes the scale and the share
  of observations below 1 in the original units — the population the scale is
  for.

Judge the fit in the space it optimises:

```python
from normet.utils.metrics import Stats

Stats(out, mod="normalised", obs="observed",
      statistic=["RMSE", "logRMSE", "FAC2"])
```

FAC2 is scale-free and unchanged. Leave `log_transform=False` (the default)
for data that doesn't span decades; the linear path is bit-identical to
before.


## Interpreting support checks

`support_audit` reports `status`, requested and usable columns, missing
columns and complete-row counts. A completed check can still indicate poor
overlap. A partial check retains available marginal diagnostics. When a
requested variable has no usable reference, the full support fraction and
joint extrapolation rate are NaN. Fewer than two complete reference rows
cannot establish a nearest-neighbour threshold. Never treat an unavailable
rate as zero.

Wind direction columns such as `wd` and `wind_direction` are in degrees.
The range check uses the shortest enclosing arc. Joint distances use a
sine/cosine pair with one shared scale, so 359° and 1° are close.
Represent undefined direction during still air as missing.

## Reproducing and inspecting a run

For a standard fit, Python, `normet do-all`, `normet normalise`, the Qt panel
and the MCP do-all tool share the canonical integration routes (`auto`,
`exact`, `fast`, `mc`); in Python, `quantized` remains accepted as a legacy
alias for `fast`. Use `n_anchors=0` to disable the correction. Tree quadrature
settings do not apply to the world model. Its deterministic integration is
reported as `world_quadrature` with `n_quad` nodes. For tree
and world models alike, `do_all` returns two series. `normalised` is the
model's level with the weather averaged out: read trends and cycles from it.
`paired` puts each hour's own residual back: read events from it, because a
model follows a sudden change only as far as its time features let it. Pass
`paired=False` or `--no-paired` to leave the column out. `nm.normalise` adds
it to a fitted model's output with `paired=True`.

```bash
normet do-all air.csv --target NO2 --covariates ws,temp,hour --tree-backend lightgbm \
  --split-method blocked --embargo 24 --integration fast --n-anchors 24 \
  --out normalised.csv --run-path fit
normet lab inspect-run fit.joblib
normet lab inspect-run normalised.csv
```

The inspection command and `nm.inspect_run("fit")` read the JSON manifest
and verify SHA-256 checksums without loading the model. Check the effective
integration route, seed, data hashes, source fingerprint and dependencies.
The manifest may include user, host and input paths. Review it before sharing.

The commands `do-all` and `normalise` write a separate portable manifest
beside each result table, even without `--run-path`. Keep
`normalised.csv.provenance.json` with `normalised.csv`. The table manifest
omits host names, user names and local paths. It records supplied settings
separately from the effective route available on the result.

Keep `fit.joblib` and `fit.meta.json` together. Save to a local filesystem
that supports file locks and atomic replacement. An interrupted overwrite is
recovered on the next archive access. CLI tables and summaries are each
published by a separate atomic replacement. Check the command exit status
before consuming a group of outputs.

Only load trusted joblib files. Checksums detect accidental changes and do
not authenticate the author. Legacy files without a manifest remain readable
and report `integrity_verified=False`. Require a verified pair with
`nm.load_run("fit", require_verified=True)`.

## Performance regression checks

Run the same script against two source trees on one quiet machine with
the same Python environment. Replace the first path with the reference
checkout's source directory.

```bash
python tools/benchmark_normalise.py --source-root ../reference/src --output base.json
python tools/benchmark_normalise.py --baseline base.json --output current.json
```

Each integration route runs in a fresh process with one computational thread,
one warmup and five timed repetitions. The default panel has 8,760 hours.
Use the same `--rows 512 8760 87600` in both commands to include larger runs.
The script records preparation time, median elapsed time, process peak RSS,
hourly RMSE, tail and maximum absolute errors and maximum monthly bias.
The synthetic response has an analytical mean over the actual weather pool.
The small exact case uses 128 reference rows. Quadrature and 300-draw Monte
Carlo use the whole panel. These are implementation checks for this model.

A route change, nonfinite result or breached RMSE budget fails the check.
With a compatible baseline, the default maximum ratios are 1.5 for time and
1.3 for memory. Set `--max-slowdown` and `--max-memory-ratio` before running
a comparison. Shared CI runners archive measurements and enforce numerical
checks. Use a stable host for decisions about speed.
