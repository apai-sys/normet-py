# Case Study: 2020 UK Lockdown at London Marylebone Road (MY1)

This real-data case study demonstrates single-station frozen policy evaluation,
pre-intervention rolling placebo falsification, and calibrated policy intervals
(`nm.run_pre_intervention_placebo_audit`, `nm.frozen_policy_effect_interval`,
and `nm.plot_policy_placebo_audit`) on the bundled London Marylebone Road
kerbside $\text{NO}_2$ record (`nm.datasets.load_my1()`, Jan–Aug 2020),
benchmarked directly against pre-frozen LightGBM and the bundled 104-site
monthly de-weathered panel (`nm.datasets.load_scm()`).

![London MY1 UK statutory lockdown policy falsification audit](../_static/my1_lockdown_placebo_audit.png)

---

## 1. Reproducible End-to-End Recipe

```python
import matplotlib.pyplot as plt
import pandas as pd
import normet as nm
from normet.foundation import (
    ChronosEstimator,
    ICNDesign,
    add_calendar_covariates,
    frozen_policy_effect_interval,
    normalise_in_context,
    run_pre_intervention_placebo_audit,
    to_regular_index,
)

raw = nm.datasets.load_my1()
met = ["ws", "wd", "temp", "RH", "atmos_pres", "blh", "tcc", "tp", "ssrd"]

# Re-index onto a regular hourly grid; fill only missing ERA5 meteorology slots
# while keeping missing target NO2 observations untouched as NaN.
df = to_regular_index(raw.set_index("date").sort_index(), freq="h")
df[met] = df[met].interpolate(method="time", limit_direction="both")
df = add_calendar_covariates(df)

est = ChronosEstimator(
    model_name="amazon/chronos-3-small",
    context_length=336,       # 14-day pre-cutoff context
    prediction_length=168,    # 7-day evaluation horizon
)

freeze_ts = pd.Timestamp("2020-03-23")  # UK statutory lockdown announcement

# 1) Rolling pre-intervention placebo audit strictly inside t < freeze_at
placebo = run_pre_intervention_placebo_audit(
    est,
    df,
    "NO2",
    freeze_at=freeze_ts,
    horizon_hours=168,
    mode="factual",
    met_features=met,
    alpha=0.10,
    seed=2020,
)

# 2) Frozen counterfactual baseline starting at freeze_at
pos_freeze = int(df.index.searchsorted(freeze_ts))
design = ICNDesign(
    task_mode="pre_intervention_frozen",
    freeze_at="2020-03-23",
    direction="forward",
    block_h=168,
    stride=168,
    context_length=336,
    min_context=pos_freeze,
    n_resamples=8,
    pool="record_trajectory",
    aggregate="mean",
    point_estimate="quantile_mean",
    seed=2020,
)
res_frozen = normalise_in_context(
    est, df.iloc[: pos_freeze + 168], "NO2", design=design, met_features=met
)

# 3) Calibrated policy effect summary, certificate, and two-panel figure
summary = frozen_policy_effect_interval(res_frozen, placebo, mode="factual", seed=2020)
summary.save("my1_lockdown_certificate.json")

pre_obs = df["NO2"].loc[(df.index >= freeze_ts - pd.Timedelta(days=10)) & (df.index < freeze_ts)]
fig = summary.plot(
    pre_observed=pre_obs,
    title="London Marylebone Road (MY1) — UK Statutory Lockdown (2020-03-23, Chronos-3-small)",
    ylabel="NO₂ (µg/m³)",
    unit="µg/m³",
)
fig.savefig("my1_lockdown_placebo_audit.png", dpi=220, bbox_inches="tight")
plt.close(fig)
```

The same audit and plot can be run directly from the CLI:

```bash
normet deweather my1.csv \
  --target NO2 \
  --met-vars ws,wd,temp,RH,atmos_pres,blh,tcc,tp,ssrd \
  --method icn --task-mode pre_intervention_frozen --freeze-at 2020-03-23 \
  --context-length 336 --prediction-length 168 \
  --placebo-audit --placebo-horizon 168 \
  --placebo-out my1_lockdown_certificate.json \
  --placebo-plot my1_lockdown_placebo_audit.png \
  --out my1_frozen.csv
```

---

## 2. Measured Results on `amazon/chronos-3-small` vs Pre-Frozen LightGBM

All runs below were measured on bundled `load_my1()` (`context_length = 336 h`,
$\alpha = 0.10$ for 90% intervals, `amazon/chronos-3-small` on Apple Silicon MPS;
post-freeze target mutation invariance verified at `max_diff = 0.0e+00`) alongside
site-trained `LightGBM` models fitted strictly on `t < freeze_at` (~54–82 days
of pre-cutoff hourly records):

| Window & Freeze Cutoff | Observed $\text{NO}_2$ ($\mu\text{g/m}^3$) | Chronos-3 Baseline | Chronos-3 Effect (90% HAC / Placebo t / Conformal / $p$) | Pre-Frozen LightGBM |
|---|---|---|---|---|
| **Pre-lockdown null** `Feb 24–Mar 02` (freeze `Feb 24`, 7d) | `66.76` | `68.65` | `-1.90` (`-2.8%`); HAC `[-8.42, +4.63]`; t `[-12.28, +8.48]`; $p=0.500$ ($n=5$, conf `n/a`) | `-1.23` (`-1.8%`, base `67.98`) |
| **Pre-lockdown null** `Mar 02–09` (freeze `Mar 02`, 7d) | `67.51` | `68.27` | `-0.76` (`-1.1%`); HAC `[-9.63, +8.10]`; t `[-9.78, +8.25]`; $p=0.857$ ($n=6$, conf `n/a`) | `+3.25` (`+5.1%`, base `64.26`) |
| **Voluntary WFH week** `Mar 16–23` (freeze `Mar 16`, 7d) | `43.86` | `83.90` | `-40.04` (`-47.7%`); HAC `[-47.30, -32.79]`; t `[-50.94, -29.14]`; $p=0.111$ ($n=8$, conf `n/a`) | `-15.28` (`-25.8%`, base `59.14`) |
| **Statutory lockdown** `Mar 23–30` (freeze `Mar 16`, lead 7–14d) | `34.69` | `83.86` | `-49.17` (`-58.6%`); HAC `[-60.04, -38.29]`; t `n/a` (lead differs); $p=0.125$ ($n=7$, conf `n/a`) | `-32.33` (`-48.2%`, base `67.03`) |
| **Full 14-day lockdown** `Mar 16–30` (freeze `Mar 16`, 14d) | `39.26` | `80.65` | `-41.39` (`-51.3%`); HAC `[-48.64, -34.14]`; t `[-56.00, -26.78]`; $p=0.200$ ($n=4$, conf `n/a`) | `-23.83` (`-37.8%`, base `63.10`) |
| **Statutory freeze** `Mar 23–30` (freeze `Mar 23`, 7d) | `34.69` | `49.65` | **`-14.95` (`-30.1%`)**; HAC `[-23.72, -6.18]`; t `[-26.11, -3.79]`; **Conformal `[-24.68, -5.22]`**; $p=0.100$ ($n=9$, `conformal_valid=True`) | `-16.51` (`-32.2%`, base `51.21`) |

The HAC and block-bootstrap intervals describe variation inside the window only. They
take the baseline as known, so they are too narrow to judge a policy: in simulations with
no effect, nominal 90% intervals excluded zero in a third to three quarters of windows.
Judge the effect by the split-conformal interval, or by the placebo t interval when there
are too few placebo windows for it (it excluded zero in 6–11% of windows with 3 to 19
placebos).

For longer-term context, the bundled monthly de-weathered series for `MY1` in
`nm.datasets.load_scm()` (`NO2_dw`) drops from `61.50 µg/m³` in February 2020 to
`35.88 µg/m³` in April 2020 (`-41.7%`) and `33.49 µg/m³` in May 2020 (`-45.5%`).

---

## 3. Five First-Principles Takeaways from Real Data

1. **Anticipation attenuates late cutoffs**: Weekly mean $\text{NO}_2$ at MY1
   hovered around `65.0–68.1 µg/m³` throughout Feb 17–Mar 15, then plunged to
   `43.86 µg/m³` during Mar 16–22 after the UK government's voluntary work-from-home
   advisory. Freezing at the statutory lockdown date (`2020-03-23`) lets that
   already-depressed week enter the model context, attenuating the estimated drop
   from `-58.6%` (Chronos-3) / `-48.2%` (LightGBM) down to `-30.1%` / `-32.2%`
   (the incremental drop *beyond* voluntary WFH). Always inspect pre-cutoff weekly
   dynamics and freeze before known anticipation windows.
2. **Zero false positives on real pre-lockdown null windows**: On both
   `2020-02-24` and `2020-03-02`, Chronos-3 estimates small, statistically
   indistinguishable effects (`-2.8%`, $p=0.500$; `-1.1%`, $p=0.857$) with placebo t
   intervals comfortably spanning zero.
3. **Weather-regime shifts reveal model-extrapolation uncertainty**: Jan–Feb 2020
   brought unusually windy Atlantic storms (Storms Ciara & Dennis: weekly mean
   `ws = 6.2–7.3 m/s`, `blh = 950–1125 m`), whereas late March turned calmer and
   shallower (`ws = 3.5–5.0 m/s`, `blh = 605–701 m`). A 2.5-month single-site tree
   model (`LightGBM`) has thin support in calm spring weather and predicts a more
   conservative baseline (`59.1–67.0 µg/m³`), while zero-shot Chronos-3 extrapolates
   stronger low-wind accumulation (`83.9 µg/m³`). Reporting both alongside the
   placebo band gives honest uncertainty bounds rather than false precision.
4. **Finite-sample split-conformal coverage requires enough disjoint windows**:
   At $\alpha = 0.10$, valid split-conformal intervals require at least
   $n \ge \lceil 1 / \alpha \rceil - 1 = 9$ non-overlapping pre-intervention
   windows. On `2020-03-16` only $n=8$ disjoint 7-day windows fit after the 14-day
   context, so `normet` explicitly flags `conformal_valid=False` instead of
   fabricating a degenerate interval (the placebo t interval, which assumes roughly
   normal window errors, is reported from three windows on); by `2020-03-23`, $n=9$ windows fit and the
   exact 90% split-conformal interval `[-24.68, -5.22]` activates cleanly.
5. **Single-station meteorology vs multi-site donor networks**: Single-station
   frozen Chronos-3 + placebo falsification isolates sharp short-to-medium shocks
   when no untreated donor stations exist (or when a policy hits an entire country
   simultaneously, as in COVID-19). Whenever untreated donor sites exist for a
   regional/city policy (such as a local Clean Air Zone), complement single-site
   audits with `nm.run_scm` and `nm.honest_did_bounds` (see {doc}`method_selection`).
