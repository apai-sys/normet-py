# Synthetic-control modelling

`normet.causal` ships six backends, all callable through `nm.run_scm`:

| Backend  | Estimator                                  | When to use                                         |
|----------|--------------------------------------------|-----------------------------------------------------|
| `scm`    | Ridge-augmented SCM (default)              | Most cases; robust to noisy donors                  |
| `mlscm`  | Simplex donor base plus a FLAML learner    | Many donors, non-linear donor-outcome relationships |
| `abadie` | Classic Abadie simplex SCM                 | Sparse donor pool; transparent weights              |
| `did`    | Difference-in-differences baseline         | Sanity check against parallel-trends assumption     |
| `mcnnm`  | Matrix Completion (Athey et al. 2021)      | Highly unbalanced panels; missing observations      |
| `robust` | Robust SCM — HSVT de-noising (Amjad 2018)  | Noisy/low-rank donor matrices; measurement error    |

`mlscm` fits an intercept plus simplex donor weights first, as synthetic control
does, and trains its learner on what they leave (`base="simplex"`, the default). A
tree learner cannot extrapolate: where the donors leave their pre-cutoff range, its
prediction stays flat, and the base carries the path there. The ATT's RMSE on null
panels (60 each) was 0.31 with the base against 0.63 for the learner alone on linear
panels, and 0.55 against 0.37 where the treated unit is a strongly nonlinear function
of a donor combination. Held-out pre-period error could not tell the two apart, so the
default is the one with the smaller worst case; `base=None` trains the learner alone.

`scm` predicts each block of the pre period from the other blocks' dates, as it
predicts the post period from dates it is not among (`pre_fit="held_out"`, the default;
each block is about a quarter of the post period long). Fitted in sample
(`pre_fit="in_sample"`), a pre-cutoff date's own value is one of its ridge features.
With more donors than pre-cutoff dates and a penalty near least squares, the ridge then
copies it, and the pre-period fit checks nothing. On the bundled monthly NO2 panel the
former fit (in sample, penalties of 0.1 to 10) had a pre-period RMSE of 0.002-0.006
µg/m³, against 1.9-3.0 after the cutoff. The ridge penalties now scale with the data,
from `1e-3 * s_max**2` (as in `ascm`) upwards: the penalty is chosen by the donors'
leave-one-out error, an interpolation, while a treated unit outside the donors' range
is predicted by extrapolation, which is noisy near least squares.

```python
out = nm.run_scm(
    df=panel,
    date_col="date", unit_col="ID", outcome_col="value",
    treated_unit="Beijing", donors=["Tianjin", "Shanghai", "Guangzhou"],
    cutoff_date="2020-01-23",
    scm_backend="scm",
)
out.tail()  # observed, synthetic, effect
```

## Diagnostics

After fitting, get a quality report and donor-stability summary:

```python
diag = nm.scm_diagnostics(out, cutoff_date="2020-01-23")
# pre_rmse, pre_r2, post_n, att, hhi, effective_n_donors, top_donors, ...

stability = nm.loo_weight_stability(panel, ..., donors=donors)
```

## Pre-trend and event study

The parallel-trends check a reviewer asks for first: is the treated unit tracking
its synthetic control *before* the intervention?

```python
pre = nm.pre_trend_test(out, cutoff_date="2020-01-23")
print(pre)            # verdict: ok / caution / fail / insufficient
# slope, p_slope, rmpe_drift — the pre-period residual trend, and how much the
# fit quality deteriorates towards the cutoff
```

`ok` means the pre-period residuals show no slope at the 5% level and their
RMS error in the last third of the pre-period is not significantly larger than in the
first two thirds (`p_drift`, the ratio's place among AR(1) series as persistent as the
gap). `fail` is a significant slope at the 1% level — a trending pre-period is not
parallel whatever the drift says. `caution` is either. A fixed ratio of 1.25, the
former rule, flagged 22-27 % of trend-free gaps of 27 months.

The slope's standard error allows for autocorrelated residuals, which the gap
between a unit and its synthetic always is (`se_type="lowfreq"`, the default). It is
read off the residuals' projections on a few low-frequency cosines, and the t
statistic is referred to `t_q` (Müller & Watson 2008; Lazarus, Lewis, Stock & Watson
2018). On AR(1) gaps of 27 monthly points with phi = 0.7, the classical standard
error (`se_type="ols"`) called a trend in 41 % of trend-free series, Newey-West
(`se_type="hac"`) in 32 %, and the default in 8.6 %.

An `sdid` result gets a `note:` instead of ok / caution / fail. `sdid` sets its level
from time weights on the periods nearest the cutoff and does not assume a flat
pre-period gap. On null panels a quarter of `sdid` fits had a significant slope with
no larger error, while its own placebo in time (`placebo_in_time`, the Placebo Time
tab) read the error's size. The diagnostic is also part of the full report:

```python
nm.scm_diagnostics(out, cutoff_date="2020-01-23")["pre_trend"]
```

The companion figure is the event study — the effect by periods since the
cutoff, pre-period in grey and post-period in red:

```python
nm.plot_event_study(out, cutoff_date="2020-01-23", title="Effect by event time")
```

A placebo-in-time band can be laid over the post-period; its rows are already
aligned to event time 0, 1, 2, ... so it lines up row by row (a date-indexed
frame from `nm.effect_bands_space` works too, aligned by date):

```python
pt = nm.placebo_in_time(panel, ..., cutoff_date="2020-01-23", placebo_every=7)
nm.plot_event_study(out, cutoff_date="2020-01-23",
                    band=pt["ref_band_event_time"],
                    title="Effect by event time (placebo-in-time band)")
```

## Spatial layout of the donor pool

The weights say how much each donor contributes to the synthetic control, not
*where* the donors sit relative to the treated unit. For a policy that acts
through local or regional processes — a city's emissions regime, a river
basin's meteorology — a donor pool clustered on one side of the treated site
is a different object from one that surrounds it, and the two can carry the
same weights. If the panel carries a latitude and longitude column, the
reading is one call:

```python
table = nm.donor_spatial_summary(
    panel, donors, treated_unit,
    unit_col="ID", lat_col="lat", lon_col="lon",
)
# per donor: distance_km, bearing_deg (0 = north), compass sector
# (+ the fit's weight when weights= is given)

nm.spatial_summary(table)
# centroid_offset_km, centroid_bearing_deg — where the pool's centroid sits;
# sector_coverage — how many donors in each compass sector;
# sector_fraction — the share of the compass the pool actually spans
```

A donor with no coordinate in the panel gets a row of NaNs and sector `"?"`
rather than being dropped — a missing fix is itself information. The same
section is appended to the full report when the panel supports it:

```python
nm.scm_diagnostics(
    out, cutoff_date="2020-01-23",
    panel=panel, treated_unit="Beijing", unit_col="ID", lat_col="lat", lon_col="lon",
)["spatial"]
```

It is a diagnostic, not a fitter: nothing here changes the weights, and no
distance or bearing is fed back into the fit.

## Inference

Three ways to get an interval for the post-period ATT, which differ in what they
can see:

```python
# Refitting conformal inference (Chernozhukov, Wuthrich & Zhu 2021): refits the
# synthetic control under each null effect tested. Needs the panel.
cw = nm.conformal_inference(panel, date_col="date", unit_col="code",
                            outcome_col="NO2", treated_unit="London",
                            cutoff_date="2020-01-23", scm_backend="ascm")

# Donor refits plus the treated unit's own shock: pointwise bands and the ATT
ub = nm.uncertainty_bands(panel, ..., method="jackknife")
ub["att_low"], ub["att_high"], ub["att_p_value"]

# From the effect path alone: noise and level calibration, but not the weights' error
ci = nm.conformal_effect_interval(out, cutoff_date="2020-01-23", ci_level=0.95)

# Abadie's RMSPE-ratio placebo test
pl  = nm.placebo_in_space(panel, ..., scm_backend="scm")
rmt = nm.rmspe_ratio_test(pl, cutoff_date="2020-01-23")
# treated_ratio, placebo_ratios, p_value, rank
```

Coverage of a zero effect at nominal 95 %, on null panels with AR(1) noise
(phi = 0.7), persistent common factors and 20 donors (100 panels per backend):

| interval | `scm` | `ascm` | `sdid` |
|---|---|---|---|
| `conformal_inference` (300 panels per backend) | 0.97 | 0.96 | 0.95 |
| `uncertainty_bands` ATT (`att_low`, `att_high`), jackknife / bootstrap | 0.945 / 0.94 | 0.965 / 0.93 | 0.96 / 0.97 |
| the same by jackknife, before: in-sample level term | 0.925 | 0.94 | 0.95 |
| `conformal_effect_interval` on `ub["treated"]` (held-out effects) | 0.90 | 0.87 | 0.82 |
| `conformal_effect_interval` on the fit | 0.87 | 0.86 | 0.83 |
| the same, before (Newey-West, post period only) | 0.68 | 0.62 | 0.59 |
| `uncertainty_bands` pointwise, jackknife / bootstrap | 0.95 / 0.95 | 0.95 / 0.95 | 0.97 / 0.96 |
| the same without the out-of-sample term (`out_of_sample=False`) | 0.61 / 0.55 | 0.56 / 0.52 | 0.48 / 0.42 |

The `uncertainty_bands` ATT rows rest on 200 panels per backend by jackknife and 100
by bootstrap; `conformal_effect_interval` on `ub["treated"]` on 200.

On real data: the bundled NO2 panel, each non-London site in turn a placebo unit
(cutoff 2019-04, 27 pre-cutoff and 11 post-cutoff months, true effect zero). Coverage
and median width of the 95 % ATT interval:

| interval | `scm`, deweathered (102) | `scm`, observed (78) | `ascm`, deweathered | `ascm`, observed |
|---|---|---|---|---|
| `uncertainty_bands`, jackknife | 0.971 / 7.1 | 0.987 / 7.7 | 0.980 / 7.0 | 0.974 / 8.8 |
| `conformal_inference` | 0.931 / 5.9 | 0.923 / 8.3 | 0.980 / 10.8 | 0.949 / 12.5 |
| `conformal_effect_interval` | 0.853 / 10.1 | 0.923 / 13.1 | 0.853 / 12.9 | 0.885 / 16.6 |

With 11 post-cutoff months the effect-path interval's post-period variance rests on
one cosine, so it is both wide and short of its level. On a design this short,
report a refitting interval.

The ATT's level-calibration term comes from held-out pre-period effects. Each block
of the treated unit's pre period, about as long as the post period, is dropped and
the backend refitted without it; the refit predicts the block as it predicts the post
period. An in-sample fit absorbs the persistent part of the error, the weights' error
times the donors' drift, and the jackknife misses it where the weights are sparse.
The held-out effects see it. The refits cost one fit per block, about
`n_pre / n_post` of them; `pre_holdout=False` skips them. On the other backends the
jackknife ATT interval covered 0.94 on `robust` (0.92 before), 0.967 on `abadie`
(0.933, 60 panels) and 0.84 on `did` (0.77), whose parallel trends do not hold here.
The pointwise bands keep the in-sample term on these backends: the refits' spread
carries the error's profile over time, which a flat held-out term would lose (on
`abadie`, held-out effects alone covered 0.935 pointwise, against 0.961).

`mcnnm` and `mlscm` fit the treated unit's observed pre-period outcomes, so their
in-sample residuals understate their error:

| backend | pre-period RMSE (in sample) | post-period RMSE |
|---|---|---|
| `mcnnm` (low-rank term) | 0.71 | 1.12 |
| `mlscm` (learner on what its linear base leaves) | 0.63 | 1.16 |

For these two, `uncertainty_bands` takes the out-of-sample term from pre-period
effects predicted with their own block hidden (`pre_holdout=True`). Those errors are
out of sample as the post period's are: they hold the fit's own error at a new time
as well as the treated unit's shock. The pointwise half-width is therefore that term
alone; adding the refits' spread would count the fit's error twice.

| pointwise bands | `mcnnm` | `mlscm` |
|---|---|---|
| held-out term alone (either method) | 0.97 | 0.944 |
| refit spread plus the in-sample term (jackknife) | 0.82 | 0.926 |

`conformal_effect_interval` uses the held-out effects when the result has them. On
`mlscm` its ATT interval covered 0.88, against 0.80 with the in-sample effects.

`mcnnm`'s ATT error is mostly the loadings' error carried over the post period.
Bootstrap subsets of the donors move the loadings enough to see it, and the ATT
interval covers 0.97. Leaving out one donor at a time does not, and the jackknife
ATT interval covers 0.78. For `mcnnm`'s ATT, use the bootstrap or
`conformal_inference` (0.96). `mlscm`'s learner moves a lot when one donor is
dropped: its jackknife ATT interval covers 0.967, its bootstrap one 0.933.

For `sdid`, `conformal_inference` refits an intercept plus simplex unit weights
without sdid's ridge. The ridge serves the ATT estimate, and the time weights then
debias that estimate. It grows with the record as the residual sum does, so a refit
under it leaves part of the factor path in the residuals the test permutes. With the
ridge in the refit, `sdid` covered 0.91, and its interval was 7 % wider.

For `mcnnm` the refit is MC-NNM's model, two-way fixed effects plus a low-rank term,
fitted as in gsynth (Xu 2017):

- The donors' time effect and leading factors are estimated from the donors alone.
  The rank is cut at the noise floor of the singular values (Gavish & Donoho 2014).
- The treated path is regressed on them.

MC-NNM's own `lam` is chosen by CV to predict missing cells. With the treated path
observed, it sits below the noise. The old refit's residual was then a shrinkage
remnant, not the treated unit's noise, and the interval covered 0.91; it now covers
0.96.

On the same panels, the test at the true effect rejected at these rates (nominal
0.05):

| backend | rejection rate |
|---|---|
| `robust` | 0.037 |
| `mlscm` (120 panels) | 0.05 |
| `abadie` (400 panels) | 0.048 |
| `did` | 0.11 |

`did` assumes parallel trends, and these panels' units load differently on the
common factors. The test can only be as good as the backend's model of the path.

The circular test behind `conformal_inference` is exact for circularly stationary
residuals. Persistent residuals on a short record make it reject a true null too
often. For AR(1) noise on 365 periods, 91 of them after the cutoff, it rejected at
0.073 for phi = 0.95 and 0.097 for phi = 0.98, against 0.052 for phi = 0.7. With
`calibrate=True` (the default), each p-value is read against series simulated from an
AR model of the residuals refitted at the point estimate (a calibrated bootstrap,
Beran 1988). `p_value_raw` keeps the uncalibrated value, and `calibration["level"]` is
the raw p-value at which the test now rejects.

| null panels, 300 per setting | `ascm` calibrated / raw | `sdid` calibrated / raw |
|---|---|---|
| phi = 0.95, 365 periods | 0.943 / 0.920 | 0.950 / 0.933 |
| phi = 0.9, 365 periods | 0.943 / 0.940 | 0.947 / 0.943 |
| phi = 0.7, 730 periods | 0.963 / 0.960 | 0.953 / 0.950 |

The calibrated intervals were 1.5-5 % wider. Calibration sees the residuals'
persistence but not what a refit absorbs: with 40 donors on 200 periods the test was
already conservative (0.96-0.97), and calibration widened the interval by 6 %.

A band built from donor refits alone measures how much the effect depends on the donor
pool, not how uncertain the effect is: the treated unit's own shock at each time is an
error that no refit of the donors can see (Cattaneo, Feng & Titiunik 2021).

## Staggered adoption (several treated units)

When the intervention rolls out unit by unit — the UK ULEZ 2021 expansion,
staggered driving restrictions across cities — each adopting unit gets its own
cutoff, and each is fitted against the units that have not adopted:

```python
res = nm.run_scm_staggered(
    panel,
    treated_units=["London", "Manchester", "Leeds"],
    cutoff_dates={"London": "2021-09-26", "Manchester": "2022-01-06", "Leeds": "2022-04-04"},
    date_col="date", unit_col="ID", outcome_col="NO2wn",
)
# one row per adopting unit: cutoff_date, n_pre, n_post, pre_r2, effect, p_value
# + summary rows: mean / median of the units' effects
```

Every treated unit is fitted with its own pre- and post-period, and the other
treated units are excluded from every run's donor pool, so one city's
intervention cannot leak into another city's synthetic control. Each unit's
``p_value`` is its own placebo-in-space test at its own cutoff, and the
``mean`` row's ``p_value`` is the cross-unit permutation test: each donor in
turn takes every adopting unit's role (the full set of cutoffs) and its
pseudo-effects are averaged the same way the real units' are. The real treated
units are not permuted into the reference — their data already carries the
intervention, and a staggered design's permuted treated identities are
contaminated by it; the donor-only reference keeps the null honest.
