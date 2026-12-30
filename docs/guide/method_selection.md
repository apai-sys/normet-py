# Choosing a Method (First-Principles Routing Guide)

`normet` includes classical tree ensembles with Safe-Rust exact integration, Double Machine Learning (DML), separable world models, Synthetic Control Methods (SCM), and zero-shot Chronos-3 foundation-model operators. These engines solve **different estimands** and dominate in **different data regimes**. Use this guide to pick the right path before running an analysis.

---

## 1. Quick Decision Matrix

| Scientific / Operational Question | Data Regime | Recommended `normet` Path | Why (First Principles) |
|---|---|---|---|
| **Multi-year emission trend** (de-weathered time series, 1–10+ yr) | Long local station record ($\ge 1$ yr) | `nm.do_all(..., backend="lightgbm", method="exact")` (or `dml_normalise`) | Safe-Rust exact integration has **zero** Monte Carlo weather-sampling noise, runs ~15–20× faster than Chronos ICN, and learns local wind-sector/canyon physics directly. |
| **Seasonal confounding** (separating emission seasonality from weather seasonality) | Multi-year record | `nm.fit_world_model` (`backend="world_model"`) or `nm.dml_normalise` | Jointly estimates calendar and weather effects (`11–15%` monthly weather leakage vs `28–53%` for naive resampling; see [workflow](workflow.md)). |
| **Photochemical secondary pollutant** ($\text{O}_3$ / $\text{NO}_2$ titration, non-separable chemistry) | Co-located $\text{O}_3, \text{NO}_2, \text{NO}$ | `nm.normalise_ox_invariant` or `nm.normalise_regime_conditioned` | Enforces conserved $\text{O}_x = \text{O}_3 + \text{NO}_2$ chemistry instead of treating $\text{O}_3$ as an inert tracer. |
| **Abrupt local event** (a lockdown or closure of days to months inside the record) | Long local station record ($\ge 1$ yr) | The `paired` column of `nm.do_all(...)`, tree or world model | A model trained on the whole record follows an abrupt change only in part, so `normalised` understates it. On twelve simulated records with a 45-day event of −30%, the mean absolute error of the estimated change was 0.20 in `normalised` against 0.04 in `paired` for the world model. For LightGBM it was 0.12 against 0.08 (0.08 for both with `cv_strategy="random"`). |
| **Short-to-medium emission pulse** (6–72 h shock, short history, or new site) | Short record (weeks to months) or sudden shock | `nm.normalise_in_context(..., design=ICNDesign(paired_mode="log_ratio"\|"additive"))` | Read the `paired` column: paired ICN (`obs - factual + level`) preserves sharp emission jumps (measured `93.1%` event recovery on `pulse_72h` vs `46.2%` for plain `icn_level` on `amazon/chronos-3-small`). |
| **Policy / intervention no-policy counterfactual** (single station, before/after cutoff $t_0$) | Single site with cutoff $t_0$ | `ICNDesign(task_mode="pre_intervention_frozen", freeze_at=t0, direction="forward")` + `nm.run_pre_intervention_placebo_audit` + `nm.frozen_policy_effect_interval` | Strictly freezes target history at $t_0$ (bit-identical `0.0` invariance to post-cutoff mutations), runs pre-intervention rolling placebo falsification, and emits placebo t and finite-sample conformal policy intervals (flagging `conformal_valid=False` when $n < \lceil 1/\alpha \rceil - 1$). Never apply `debias_icn_residuals` to frozen baselines. |
| **Policy causal inference with donor network** (panel of treated + untreated sites) | Multi-site panel | `nm.run_scm` / `nm.run_scm_staggered` + `nm.honest_did_bounds` | Uses untreated donor stations to absorb unobserved regional shocks that single-site meteorology cannot observe. |
| **Operational next-day peak / exceedance alert** (cold-start or new stations, $\le 90$ d) | Archived operational NWP vintages (`VintageForecastTable`) | `nm.chronos_backtest(..., target_aggregation="max", vintage_df=..., weather_source="operational_forecast")` | Chronos-3's native aggregation head predicts daily max quantiles directly, with 19% lower RMSE than the post-hoc hourly quantile max (5–7× faster) and 16–26% lower than LightGBM given 7–30 days of history (section 2A). |
| **Operational next-day peak alert** (mature station, $\ge 1$ yr local training data) | Multi-year record + operational NWP vintages | Benchmark `tree_direct_aggregate` (LightGBM) alongside `chronos_aggregate` via `nm.evaluate_aggregate_forecast` | Tree models improve with local history: the RMSE gap to Chronos-3 fell from 26% at 7 days to 8% at 90. Whether they overtake it with a year or more was not tested, so measure it on your record. |
| **Shifting climate penalty & extreme exceedance tails** (decadal trend under warming/stagnation drift) | Multi-year record ($\ge 5$ yr) | `nm.do_all(..., climate="dual_penalty")` / `nm.decompose_climate_penalty` + `nm.normalise_distributional_tails` | Separates emission trend under a fixed baseline climate from the moving-window climate penalty (`climate_offset_ratio`), and tracks P95/P98 and WHO/NAAQS exceedance days rather than means alone. |
| **Aerosol–BLH radiative feedback (Trap 3)** (heavy-haze $\text{PM}_{2.5}$ suppressing boundary-layer height) | Single site + exogenous synoptic instruments (`z500`, `z850`, `u500`, `ssrdc`) | `nm.audit_aerosol_feedback` + `nm.normalise_exogenous_iv` (`normet do-all --engine iv`) | Detects radiation/BLH collider feedback and replaces feedback-prone surface meteorology with synoptic IV projections (enforcing weak-IV / exclusion checks and partial-identification bounds). |
| **Sparse emission step/pulse shocks** (unannounced policy or industrial shutdowns without a known cutoff) | Single site, regularly spaced record | `nm.ShockSSMWorldModel` (`normet do-all --engine shock_ssm`) | Jointly separates meteorology, smooth emission drift, and sparse step/pulse shocks via banded ADMM with both causal forward and retrospective shock estimates. |

---

## 2. Empirical Boundaries (Measured on Real Data & `amazon/chronos-3-small`)

### A. Real 2025 UK AURN Operational NWP Vintage Replay
Next-day daily maximum $\text{NO}_2$ at three UK AURN stations (`MY1` London Marylebone Road, urban traffic; `KC1` London N. Kensington and `BRS8` Bristol St Paul's, urban background), January–December 2025, `stride=48 h`. Weather is archived **ECMWF IFS025 operational forecasts** from `nm.fetch_openmeteo_vintage_forecasts(..., lead_days=(1, 2), model="ecmwf_ifs025", availability_lag_hours=6.0)`; the station records carry the day-1 forecasts as their weather. Chronos-3-small uses `context_length=336 h`, so its results stop changing at 14 days. Scores cover the 221 test origins (83 dates, 20 July–31 December) after the calibration period.

| History Window | `chronos_aggregate` (RMSE / MAE / Brier > 40) | `hourly_proxy` (RMSE / MAE) | `tree_direct_aggregate` LightGBM (RMSE / MAE / Brier > 40) | `persistence` (RMSE / MAE) |
|---|---|---|---|---|
| **7 days** | **12.18 / 9.03 / 0.149** | 15.01 / 11.10 | 16.36 / 12.92 / 0.211 | 16.89 / 12.47 |
| **14 days** | **11.72 / 8.65 / 0.141** | 14.53 / 10.59 | 15.32 / 12.13 / 0.218 | 16.89 / 12.47 |
| **30 days** | **11.72 / 8.65 / 0.141** | 14.53 / 10.59 | 13.90 / 11.03 / 0.182 | 16.89 / 12.47 |
| **90 days** | **11.72 / 8.65 / 0.141** | 14.53 / 10.59 | 12.71 / 9.73 / 0.176 (0.166 cal) | 16.89 / 12.47 |

RMSE of `chronos_aggregate` minus `tree_direct_aggregate`, with a 95% interval from resampling runs of five consecutive dates (all stations together): −4.2 [−6.0, −2.7] at 7 days, −3.6 [−5.2, −2.1] at 14, −2.2 [−3.4, −1.1] at 30, and −1.0 [−2.1, −0.0] at 90.

**Takeaways**:
- **Prefer `chronos_aggregate` over `hourly_proxy`**: Taking the max of marginal hourly quantiles distorts the peak distribution (23–24% higher RMSE) and runs 5–7× slower than the native aggregation head.
- **Short histories (`7–30 d`)**: Chronos-3 native aggregation has 16–26% lower RMSE than a site-trained LightGBM.
- **At 90 days the gap is small**: 8% in RMSE, with an interval that only just excludes zero. Longer histories were not tested, so compare both on your own record.
- **ERA5 as the station weather gives the same ranking**, with RMSE within 0.5 µg/m³ of the table for every model.

The table published here before used January–May only and scored 44 origins on 19 dates, too few to separate Chronos-3 from LightGBM at 30 days or more. It also dated some forecasts up to 17 h before they existed; on that period, correcting this changed RMSE by at most 0.6 µg/m³.

### B. Single-Station Policy Falsification on Real 2020 UK Lockdown (PR 6 + Case Study)
- Evaluated on bundled London Marylebone Road `NO2` (`nm.datasets.load_my1()`, Jan–Aug 2020) with `amazon/chronos-3-small`: statutory lockdown week (`2020-03-23..30`, frozen at `2020-03-23`) yields `-14.95 µg/m³ (-30.1%)` with exact `0.0` freeze invariance and both 90% intervals excluding zero (`Placebo t [-26.11, -3.79]`, `Split-conformal [-24.68, -5.22]`, `p = 0.100`, `n = 9`), while two pre-lockdown null cutoffs (`2020-02-24`, `2020-03-02`) yield zero false positives (`-2.8%`, `p = 0.500`; `-1.1%`, `p = 0.857`). See {doc}`case_study_my1_lockdown` for the full Chronos-3 vs pre-frozen LightGBM comparison and two-panel falsification plot (`nm.plot_policy_placebo_audit`).

---

## 3. Hard Guardrails (What NOT to Do)

1. **Never enable `cross_learning=True` in counterfactual or de-weathering batches**: Cross-series attention leaks information across counterfactual draws or across pre/post-intervention anchors.
2. **Never substitute ERA5 reanalysis for operational NWP forecasts when claiming operational forecast skill**: Always tag `weather_source="era5_reanalysis"` vs `"operational_forecast"` (via `VintageForecastTable` / `fetch_openmeteo_vintage_forecasts`).
3. **Never apply `debias_icn_residuals` to `pre_intervention_frozen` baselines**: Residual debiasing reads post-period observations, invalidating the frozen no-policy counterfactual.
