# Weather normalisation

The core idea: hold every other feature fixed and *resample* the meteorology so
the model averages out weather variability, leaving a series that reflects
underlying emissions.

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
