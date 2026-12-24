# Choosing a Method (First-Principles Routing Guide)

`normet` includes classical tree ensembles with Safe-Rust exact integration, Double Machine Learning (DML), separable world models, Synthetic Control Methods (SCM), and zero-shot Chronos-3 foundation-model operators. These engines solve **different estimands** and dominate in **different data regimes**. Use this guide to pick the right path before running an analysis.

---

## 1. Quick Decision Matrix

| Scientific / Operational Question | Data Regime | Recommended `normet` Path | Why (First Principles) |
|---|---|---|---|
| **Multi-year emission trend** (de-weathered time series, 1–10+ yr) | Long local station record ($\ge 1$ yr) | `nm.do_all(..., backend="lightgbm", method="exact")` (or `dml_normalise`) | Safe-Rust exact integration has **zero** Monte Carlo weather-sampling noise, runs ~15–20× faster than Chronos ICN, and learns local wind-sector/canyon physics directly. |
| **Seasonal confounding** (separating emission seasonality from weather seasonality) | Multi-year record | `nm.fit_world_model` (`backend="world_model"`) or `nm.dml_normalise` | Jointly estimates calendar and weather effects (`11–15%` monthly weather leakage vs `28–53%` for naive resampling; see [workflow](workflow.md)). |
| **Photochemical secondary pollutant** ($\text{O}_3$ / $\text{NO}_2$ titration, non-separable chemistry) | Co-located $\text{O}_3, \text{NO}_2, \text{NO}$ | `nm.normalise_ox_invariant` or `nm.normalise_regime_conditioned` | Enforces conserved $\text{O}_x = \text{O}_3 + \text{NO}_2$ chemistry instead of treating $\text{O}_3$ as an inert tracer. |
| **Short-to-medium emission pulse** (6–72 h shock, short history, or new site) | Short record (weeks to months) or sudden shock | `nm.normalise_in_context(..., design=ICNDesign(paired_mode="log_ratio"\|"additive"))` | Paired ICN (`obs - factual + level`) preserves sharp emission jumps (measured `93.1%` event recovery on `pulse_72h` vs `46.2%` for plain `icn_level` on `amazon/chronos-3-small`). |
| **Mean-level ICN variance reduction** | Short/medium record where weather resampling noise matters | `nm.apply_control_variate_mean` + `nm.estimate_control_variate_beta(..., min_rho=0.25, shrinkage="eb")` + `nm.allocate_cv_draw_budget` | Strictly unbiased for **conditional means only** (`quantity="mean"`). Reduces MC variance by `54–87%` on matched regimes (cutting draws ~2.4× on MY1 at target SE) while gating $\hat{\beta} \to 0$ under memory/regime mismatch. |
| **Policy / intervention no-policy counterfactual** (single station, before/after cutoff $t_0$) | Single site with cutoff $t_0$ | `ICNDesign(task_mode="pre_intervention_frozen", freeze_at=t0, direction="forward")` + `nm.run_pre_intervention_placebo_audit` + `nm.frozen_policy_effect_interval` | Strictly freezes target history at $t_0$ (bit-identical `0.0` invariance to post-cutoff mutations), runs pre-intervention rolling placebo falsification, and emits HAC + block-bootstrap + finite-sample conformal policy intervals (flagging `conformal_valid=False` when $n < \lceil 1/\alpha \rceil - 1$). Never apply `debias_icn_residuals` to frozen baselines. |
| **Policy causal inference with donor network** (panel of treated + untreated sites) | Multi-site panel | `nm.run_scm` / `nm.run_scm_staggered` + `nm.honest_did_bounds` | Uses untreated donor stations to absorb unobserved regional shocks that single-site meteorology cannot observe. |
| **Operational next-day peak / exceedance alert** (cold-start or new stations, $\le 90$ d) | Archived operational NWP vintages (`VintageForecastTable`) | `nm.chronos_backtest(..., target_aggregation="max", vintage_df=..., weather_source="operational_forecast")` | Chronos-3's native aggregation head predicts daily max quantiles directly, outperforming post-hoc hourly quantile max (`-24%` to `-27%` RMSE, 2.4–6× faster) and LightGBM in cold-start (`7–30 d`) regimes. |
| **Operational next-day peak alert** (mature station, $\ge 1$ yr local training data) | Multi-year record + operational NWP vintages | Benchmark `tree_direct_aggregate` (LightGBM) alongside `chronos_aggregate` via `nm.evaluate_aggregate_forecast` | Tree models improve monotonically as local history grows (closing the gap by 90 d and catching/exceeding Chronos on threshold Brier score once sufficient seasonal cycles exist). |

---

## 2. Empirical Boundaries (Measured on Real Data & `amazon/chronos-3-small`)

### A. Real 2025 UK AURN Operational NWP Vintage Replay (PR 2 + PR 5)
> **Needs re-running.** These figures predate a correction to `fetch_openmeteo_vintage_forecasts`, which dated each `previous_day1` value to 00:00 UTC of the day before instead of 24 h before its valid hour. Models that use forecast weather saw values up to 17 h before they existed, so treat their scores below as optimistic. `persistence` uses no weather and is unaffected. A 24 h window now needs `lead_days=(1, 2)`.

Evaluated across 3 diverse UK AURN stations (`MY1` London Marylebone Road Urban Traffic, `KC1` London N. Kensington Urban Background, `BRS8` Bristol St Paul's Urban Background; Jan–May 2025; next-day daily max $\text{NO}_2$, `stride=48 h`) using real **ECMWF IFS025 operational forecasts** fetched via `nm.fetch_openmeteo_vintage_forecasts(..., lead_days=(1,), model="ecmwf_ifs025", availability_lag_hours=6.0)` (`weather_source="operational_forecast"`, Chronos-3 `context_length=336 h`):

| History Window | `chronos_aggregate` (RMSE / MAE / Brier > 40) | `hourly_proxy` (RMSE / MAE) | `tree_direct_aggregate` LightGBM (RMSE / MAE / Brier > 40) | `persistence` (RMSE / MAE) |
|---|---|---|---|---|
| **7 days** | **16.34 / 11.37** / 0.234 | 21.54 / 16.01 | 25.83 / 19.31 / 0.296 | 20.79 / 14.42 |
| **14 days** | **14.30 / 10.22 / 0.189** | 19.51 / 14.39 | 20.90 / 15.88 / 0.274 | 20.79 / 14.42 |
| **30 days** | **14.30 / 10.22 / 0.189** | 19.51 / 14.39 | 17.74 / 13.86 / 0.230 | 20.79 / 14.42 |
| **90 days** | **14.30 / 10.22** / 0.189 | 19.51 / 14.39 | 16.45 / 13.36 / **0.187** (0.177 cal) | 20.79 / 14.42 |

**Takeaways**:
- **Always prefer `chronos_aggregate` over `hourly_proxy`**: Taking the max of marginal hourly quantiles systematically overestimates/distorts peak distributions (`+32–36%` higher RMSE) and runs 2.4–6× slower than the native aggregation head.
- **Cold-start advantage (`7–30 d`)**: Chronos-3 native aggregation outperforms site-trained LightGBM by `19–37%` RMSE when local history is limited.
- **Data-rich convergence (`>= 90 d`)**: Direct tree quantile models improve rapidly with history length, already matching/beating Chronos-3 on calibrated `Brier(>40)` at 90 days (`0.177` vs `0.200`).

### B. Control-Variate De-Weathering & Regime Guardrails (PR 3 + PR 4)
- **Matched real MY1 NO₂ population** (6 held-out origins, 16-day exhaustive weather pool): Pilot $\hat{\beta} = 0.8403$ delivers `27.8%–70.7%` variance reduction (`max_abs_expectation_bias <= 2.13e-14`), cutting required Chronos draws at `target_se = 2.0` from `31` down to `13` (`2.38×` speedup via `allocate_cv_draw_budget`).
- **Atmospheric memory / regime shift protection**: Transferring an ungated zero-memory $\beta = 0.86$ onto `memory_72h` inflated variance by `-76.5%`. Enabling PR 4's `record_trajectory` + pool-intrinsic causal memory + `cv_beta_mode="causal_online"` with `cv_min_rho=0.30, cv_shrinkage="eb"` eliminated inflation (`0.0%` safe fallback on `memory_72h`) while preserving `+63.0%` (`pulse_72h`) and `+71.4%` (`null_control`) variance reduction.
- **Compute asymmetry**: On `amazon/chronos-3-small` (MPS), exact Safe-Rust tree integration runs in `0.5–4.5 s` with zero sampling variance vs `9.5–21 s` for Chronos ICN.

### C. Single-Station Policy Falsification on Real 2020 UK Lockdown (PR 6 + Case Study)
- Evaluated on bundled London Marylebone Road `NO2` (`nm.datasets.load_my1()`, Jan–Aug 2020) with `amazon/chronos-3-small`: statutory lockdown week (`2020-03-23..30`, frozen at `2020-03-23`) yields `-14.95 µg/m³ (-30.1%)` with exact `0.0` freeze invariance and all three 90% intervals excluding zero (`HAC [-23.72, -6.18]`, `Bootstrap [-23.34, -7.64]`, `Split-conformal [-24.68, -5.22]`, `p = 0.100`, `n = 9`), while two pre-lockdown null cutoffs (`2020-02-24`, `2020-03-02`) yield zero false positives (`-2.8%`, `p = 0.500`; `-1.1%`, `p = 0.857`). See {doc}`case_study_my1_lockdown` for the full Chronos-3 vs pre-frozen LightGBM comparison and two-panel falsification plot (`nm.plot_policy_placebo_audit`).

---

## 3. Hard Guardrails (What NOT to Do)

1. **Never apply linear mean control variates to quantiles**: Expectation is linear, quantiles are not ($Q_\alpha(C - \beta(T - \mu_T)) \neq Q_\alpha(C)$). `normet` raises `ValueError` if `quantity != "mean"` or `quantiles=` is passed.
2. **Never enable `cross_learning=True` in counterfactual or de-weathering batches**: Cross-series attention leaks information across counterfactual draws or across pre/post-intervention anchors.
3. **Never substitute ERA5 reanalysis for operational NWP forecasts when claiming operational forecast skill**: Always tag `weather_source="era5_reanalysis"` vs `"operational_forecast"` (via `VintageForecastTable` / `fetch_openmeteo_vintage_forecasts`).
4. **Never apply `debias_icn_residuals` to `pre_intervention_frozen` baselines**: Residual debiasing reads post-period observations, invalidating the frozen no-policy counterfactual.
