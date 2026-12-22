# The world model: JEPA latents, separable de-weathering, station networks

`normet.world_model` carries three models that sit above `normalise`:

| Entry point | What it adds |
|---|---|
| `nm.LatentJEPA` / `nm.fit_latent_jepa` | A linear latent state-space model, named after the joint-embedding predictive idea but with no learned encoder. Each patch is summarised by fixed spectral and lag statistics. The summaries are projected onto principal components. A ridge VARX predicts the next latent from the last one and the meteorology. The innovation, the part the weather does not explain, is the anomaly score. `nm.detect_jepa_events` turns a score threshold into episodes. |
| `nm.SeparableWorldModel` / `nm.fit_world_model` | A de-weathering model whose latent state is split into a slowly varying emission coordinate and a meteorological action, with a monotone quantile-spline GAM mapping meteorology into that coordinate. `normalise` resamples weather in that space; `counterfactual_rollout` runs a trajectory-level what-if. |
| `nm.MultisiteWorldModel` / `nm.fit_multisite_world_model` | Fits one `SeparableWorldModel` per station, then splits the de-weathered panel into a shared regional component and station-local residuals (`decompose`, `local_anomaly_scores`, `regional_what_if`). |
| `nm.jepa_scm` | Synthetic control on de-weathered outcomes. Donors are ranked in weather-invariant latent space strictly before the cutoff, so a post-cutoff weather difference cannot pick the donor set. The weights are then fitted to the treated site's de-weathered pre-cutoff outcome. |

All three take a DatetimeIndex-ed frame and named meteorology columns; none of
them trains on the post-intervention period.

```python
import numpy as np
import pandas as pd
import normet as nm
from normet.world_model import detect_jepa_events

rng = np.random.default_rng(7)
n = 24 * 90                                    # 90 days hourly
idx = pd.date_range("2023-01-01", periods=n, freq="h")
t = np.arange(n, dtype=float)
ws = np.clip(3.5 + 1.5 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.6, n), 0.3, 12.0)
blh = np.clip(600 + 300 * np.sin(2 * np.pi * (t - 6) / 24) + rng.normal(0, 60, n), 100, 2000)
t2m = 10 + 7 * np.sin(2 * np.pi * t / (24 * 365)) + rng.normal(0, 1.5, n)
dilution = 40 * np.exp(-ws / 3.0) + 25 * (400 / blh)
no2 = np.maximum(1, 60 + 12 * np.sin(2 * np.pi * (t - 8) / 24) + dilution + rng.normal(0, 0.8, n))
pm25 = np.maximum(1, 25 + 6 * np.sin(2 * np.pi * (t - 10) / 24) + 0.6 * dilution + rng.normal(0, 0.6, n))
df = pd.DataFrame({"no2": no2, "pm25": pm25, "ws": ws, "blh": blh, "t2m": t2m}, index=idx)

# 1. Fit and de-weather. Two species are enough for the model to test whether
#    the mixing step commutes with the meteorological warp (warp_then_mix vs
#    mix_then_warp is chosen from the data).
wm = nm.fit_world_model(df, ["no2", "pm25"], ["ws", "blh", "t2m"])
norm = wm.normalise(df, n_samples=25, paired=True, seed=1)
frame = norm.to_normet_frame("no2")            # observed / normalised / factual
print(norm.separability_gain)                   # rho_lb / RC / W2, raw vs latent

# 2. A what-if over the last 14 days: boundary layer 30% higher, 20 bootstrap
#    resamples of the rollout for p10/p90 bands.
roll = wm.counterfactual_rollout(
    df, start=df.index[-24 * 14], end=df.index[-1],
    met_shifts={"blh": ("*", 1.3)}, n_boot=20, seed=2,
)
print(roll.summary_metrics)                     # mean/pct change, peak
print(roll.counterfactual_p10.head())

# 3. Weather-invariant anomaly episodes.
episodes = detect_jepa_events(df, ["no2", "pm25"], ["ws", "blh", "t2m"], threshold=3.0)
print(episodes[["start", "end", "n", "max_score"]])

# 4. A station network with a treated site: JEPA-dewathered synthetic control
#    on the pre-cutoff window only.
sites = ["A", "B", "C", "D"]
rows = []
for i, s in enumerate(sites):
    y = np.maximum(1, 20 + 3 * i + 0.5 * dilution + rng.normal(0, 0.7, n))
    if s == "A":
        y[-24 * 20:] *= 0.75                   # the intervention
    rows.append(pd.DataFrame({"date": idx, "ID": s, "value": y, "ws": ws, "blh": blh, "t2m": t2m}))
panel = pd.concat(rows, ignore_index=True)

scm = nm.jepa_scm(
    panel, met_cols=["ws", "blh", "t2m"],
    treated_unit="A", cutoff_date=idx[-24 * 20],
)
print(scm.att, scm.att_pct, scm.att_hac_se, scm.pre_rmspe)

net = nm.MultisiteWorldModel(n_regional_factors=1)
net.fit(panel, met_cols=["ws", "blh", "t2m"], n_samples=8)
dec = net.decompose()
print(dec.variance_explained.head())            # singular value per regional factor
print(dec.site_loadings)                        # station weights on the plume
print(net.local_anomaly_scores().head())
```


## Reference weather and held-out predictions

By default, `do_all(backend="world_model")` fits the full record and averages
over its weather. This is a retrospective estimate. Supply a split explicitly
(e.g. `split_method="ts", train_fraction=0.75, embargo=24`) to fit only the
training rows. The prepared table labels training, testing and embargo rows.
The returned model still predicts all rows. Use the testing rows for evaluation.

For out-of-fold estimates use `cross_fit=True, cv_folds=5` without a separate
train/test split. Each contiguous block of timestamps is held out once.
The fit excludes the block and the neighbouring timestamps on both sides
(24 distinct timestamps by default). The prepared table records the fold.
The second return value contains the fold models and per-species factual
prediction metrics. Training can include later blocks, so this estimates
retrospective generalisation. Use a forward split for forecasting.

Both designs default to the training weather of each fit. Pass a fixed
`resample_df` to use the same external reference distribution throughout.
`conditional_on` filters the reference before integration and leaves the
prediction rows intact. A condition that removes every reference row raises
an error. Boolean `paired=True` reintroduces the held observation's latent
residual, so evaluate model skill using the factual prediction instead.
Tree-only options such as stratification and nearest-neighbour conditioning
raise a configuration error.

## Reading the numbers

- `normalise()` returns, per species, `*_observed`, `*_normalised` and
  `*_factual`; `to_normet_frame(species)` renames them to the
  `observed` / `normalised` / `factual` columns the rest of `normet` expects.
- `separability_gain` is the diagnostic, not the fit: `mean_rho_lb_latent`
  is the interaction lower bound in latent space and `rho_lb_reduction` its
  improvement over the raw series. A **negative** reduction means the latent
  split did not separate emission from weather better than raw chemistry on
  that record — check it before quoting a trend, exactly as
  `nm.counterfactual_separability_audit` is used for the LightGBM/ICN paths.
- `counterfactual_rollout(...).summary_metrics` reports `mean_actual`,
  `mean_counterfactual`, `pct_change` and the peaks over the window. The
  `p10`/`p90` frames are populated only when `n_boot > 0`.

  The bands are the predictive band for a *fresh* disturbance under the
  scenario's weather. The hour's realised disturbance, which the point
  counterfactual keeps when `disturbance_scale=1`, is replaced by
  moving-block resamples of the training residuals (`block_hours`, default
  24 h), not added to them. Adding both would count the disturbance twice: a
  nominal 80% band in the no-change scenario covered 100% of the record.
- A met response that changes with the season is modelled when the record
  carries one. The boundary layer, for example, often traps more in winter.
  With `met_season="auto"` (the default) and at least 180 days of record, the
  met design gains terms whose coefficients vary with the annual phase, kept
  only if they lower the out-of-fold unexplained variance.

  `fit_metadata_["met_season"]` says whether they were kept.
  `separability_gain["mean_rc_season_latent"]` is the audit's check for a
  seasonal response that is still unmodelled; the linear RC cannot see one.
  Above 0.02, the rollout certificate reports the split as unreliable.
- A met response that needs two variables at once is not a sum of
  single-variable effects. A stagnation build-up under both a low wind and a
  shallow boundary layer is one example. `met_interactions="auto"` (the
  default) chooses between no interaction terms, the physical products
  (ventilation `ws * blh`, the wind vector, `temp * ssrd`; these need those
  column names), and tensor-product splines: every product of one variable's
  basis column with another's. Each candidate is scored on out-of-fold
  unexplained variance, and one is kept only if it beats no terms.
  `fit_metadata_["met_interactions"]` says which was kept.

  The tensor terms represent a two-variable threshold best: 0.58 against 1.85
  physical and 3.71 additive on a stagnation record. They are clipped to the
  data's range and dropped where the data are thin. They need 2-6 met
  variables and a gam or linear head.

  The rollout certificate runs the nonlinear audit as well. It treats a
  `latent_rc_nonlinear` above 0.05 as unreliable, since the linear RC cannot
  see such an interaction.
- `species_scale={"no2": 0.5}` halves a species' excess over its background
  in physical space, `bg + 0.5 * (y - bg)`, exactly for any fitted power. An
  hour below background is encoded at background. Its deficit,
  `wm.shortfall(y)`, is carried back additively, so the no-change scenario
  returns the record itself. `normalise(...).metadata["below_background_fraction"]`
  says how many hours that concerns.
- `jepa_scm` fits each station's meteorological response **before the
  cutoff only**. The latent ranking chooses the donors (`top_k`,
  `min_similarity`), and the weights are then fitted, with an intercept, to
  the treated site's de-weathered pre-cutoff outcome.
  `weights="latent"` keeps the older fit to the latent features.

  Missing hours stay missing instead of being filled forward.

  For inference, `att_ci_low` / `att_ci_high` / `att_p_value` come from
  refitting conformal inference (Chernozhukov, Wuethrich & Zhu 2021): the
  whole pipeline is refitted under each null effect. Quote those rather than
  `att_hac_se`. The HAC error treats the weights and the de-weathering as
  known. On a null panel with persistent errors its 95% interval covered 80%,
  against 87% for the conformal one. `inference="hac"` skips the refits.

  `placebo_p_value` ranks the treated site's post/pre RMSPE ratio among each
  donor run as if it had been treated. `pre_rmspe` is the pre-period fit; a
  large value means the donor pool does not track the treated site, and the
  ATT should not be read.
- `MultisiteWorldModel.decompose()` returns frames in the wide
  station-by-time layout, plus `regional_factors` (the shared plume series),
  `site_loadings`, and `variance_explained` (the singular value of each
  regional factor). With `n_regional_factors=1` the cut between "regional"
  and "local" is a single rank-1 plume; raise it when the network spans more
  than one airshed.
- The regional and local components are zero-mean anomalies: the factor
  model runs on each site's de-weathered series minus its own mean. The
  *level* of regional transport is folded into that mean with the level of
  the local sources, and the network cannot tell them apart.

  `regional_what_if(site)` therefore removes only the fluctuations of
  regional transport, and its `difference` averages to about zero over a long
  window. To remove the level as well, supply it with `regional_level=`:

  - a number, or a Series from a regional background station;
  - `"network_floor"`, the urban-increment floor across the network, which
    is an upper bound wherever the cleanest site has local sources of its own.

  `attrs["removes"]` records which was done.

  The one physically identified route is a source-receptor inversion.
  Back-trajectory footprints times the fitted regional emissions give each
  site's regional contribution, level and fluctuation together:

  ```python
  inv = nm.invert_multisite_footprints(footprints_by_site, series_by_site)
  contrib = nm.regional_contribution_from_inversion(inv, "A", local_regions=["city_A"])
  what_if = net.regional_what_if("A", regional_contribution=contrib)
  ```

  The counterfactual then removes `(1 - regional_scale) * contrib`, and the
  factor model's anomaly is not added on top. On a synthetic network built
  from footprints, the default removed 0 of a true regional mean of 3.5, and
  `"network_floor"` removed 8.3. The inversion removed 3.5, and its
  counterfactual came within 0.01 RMSE of the true one.

The patch encoder is a choice: `"spectral_lag"` (the default, pure NumPy) or
any object exposing `embed_patches(Y, context_length=...)` — for example a
`nm.ChronosEmbedder` when `normet[foundation]` is installed:

```python
jepa = nm.fit_latent_jepa(
    df, ["no2", "pm25"], ["ws", "blh", "t2m"],
    encoder=nm.ChronosEmbedder(),          # loads amazon/chronos-3-small on first use
)
```

The rest of the JEPA code path (scores, episodes, donor selection) is the same
either way.
