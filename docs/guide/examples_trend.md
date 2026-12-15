# Trend analysis

De-weathering produces an emission-driven series. The next question every
such record invites is whether that series is *trending*, how fast, and
whether that statement is statistically honest. That is what
`normet.trend` answers.

## Why a dedicated module

Hourly air-quality records are strongly autocorrelated -- the diurnal and
weekly structure survives the model, and consecutive hours share the same
met-driven state. A Mann-Kendall test on such a record treats its 8,760
hourly values as independent draws, and the overconfidence is not a small
correction: on a two-year hourly AR(1) record with true trend, the
classical p-value can read 0 when the correct inference would be
"significant but far less decisively so." `normet.trend` therefore refuses
to hand over a naked p-value for a record it can see to be autocorrelated,
and reports both what was measured and what the correction changed.

## The entry point: `nm.trend`

```python
import normet as nm

# The emission component is the natural input; a deweathered series works too.
df_emi = nm.decompose(
    df=df_prep, model=model, covariates=predictors, method="emission"
)

res = nm.trend(
    df_emi["emi_total"],
    name="MY1 NO2 emission-driven",
    # seasonal_period=24 for hourly records with a diurnal cycle,
    # 7 for daily records with a weekly cycle.
)
print(res)
# MY1 NO2 emission-driven: n=17520 | MK p=1.2e-09 (increasing)
# | slope 0.0054 u/m3/day | 95% CI [0.0041, 0.0067]
# | AR(1) acf=0.52 -> block bootstrap: SE=0.00021, p=4.7e-06

res.summary()   # tidy metric/value DataFrame, report-ready
```

What each field means:

| Quantity | Source | Note |
|---|---|---|
| `test.p` | Mann-Kendall, classical | With tie correction (Hirsch et al. 1982) and continuity correction. *Not* autocorrelation-adjusted -- there is no equally standard corrected variant, and the result says so in `notes`. |
| `slope.slope` | Theil-Sen (seasonal Kendall with `seasonal_period`) | Median pair-wise slope; robust to the occasional spike a pollution event leaves in the record. With a seasonal test only values in the same slot of the cycle are paired (`slope.seasonal_period` is set). Units per **day** when the input carries timestamps, per **step** otherwise. |
| `slope.ci_low/ci_high` | Sen (1968) analytic 95% CI | From `scipy.stats.theilslopes`. Assumes independence -- see the bootstrap below. |
| `slope.slope_per_year` | conversion | `slope * 365.25`, when timestamps are present. |
| `ar1_acf`, `ar1_p` | OLS-residual ACF(1) | Triggers the correction when `p < test_alpha` (default 0.05). With a seasonal test the cycle (slot means about the seasonal slope) is removed first, so the cycle itself is not read as autocorrelation; the bootstrap then resamples the same deseasonalised record. |
| `boot_slope_se` / `boot_ci_low` / `boot_ci_high` | moving-block bootstrap | 1,000 replicates by default. The block length is the longest of three: `3 n^(1/3)` (Politis-Romano heuristic); one calendar week for sub-daily records, so the weekly cycle stays inside a block; and the Politis-White (2004) automatic length estimated from the detrended residuals, which grows with their persistence. On three daily years whose residuals have a 33-day correlation time, the n-rule alone covered 70% at a nominal 95%, against 84% with the Politis-White length. With so few effective observations no interval reaches nominal coverage. Deterministic under `seed`. |
| `p_wald_boot` | Wald from the bootstrap SE | The autocorrelation-corrected trend test; the one to quote when `ar_autocorrelated` is true. |

The rule of thumb the results implement: **when `ar_autocorrelated` is
true, quote `p_wald_boot` and the bootstrap interval; the classical
quantities stay in the record as what the naive test would have claimed.**

## `nm.mann_kendall` and `nm.theil_sen`

Either can be called on its own.

```python
t = nm.mann_kendall(series, seasonal_period=24)
t.S, t.z, t.p, t.direction    # "increasing" / "decreasing" / "none"

s = nm.theil_sen(series, seasonal_period=24)
s.slope, s.ci_low, s.ci_high  # per day for a datetime-indexed series
```

The seasonal Mann-Kendall test (Hirsch, Slack & Smith 1982) groups the
record into slots of its cycle -- `seasonal_period=24` means *all hours
recorded at 03:00, tested against their own within-group order*, not "each
week as a group". The cycle then contributes only through *which values each
slot holds*, not through its rise-then-fall shape. The variance is the sum of
each slot's, so the slots need not hold equal counts: a record that starts or
ends part-way through a cycle is tested as it is. Slots are read off the time
grid, not the row position, so a missing hour -- a NaN or a dropped row --
leaves every later value in its own slot. (A monthly index, whose step is not
a fixed length, is slotted by row.) `seasonal_period="auto"` takes the cycle
the record's step implies (`nm.infer_seasonal_period`: 24 for hourly, 7 for
daily, 12 for monthly).

With `seasonal_period`, `theil_sen` returns the slope that goes with the
seasonal test: the seasonal Kendall slope, the median of slopes between values
in the same slot only (`s.seasonal_period` says so). The classical slope pairs
values across the cycle, so on a record that begins and ends at different
points of it the cycle's phase is correlated with time and tilts the slope;
`nm.trend(..., seasonal_period=...)` therefore reports the seasonal slope with
the seasonal test.

## Choosing `seasonal_period`

| Record | `seasonal_period` |
|---|---|
| Hourly | `24` (diurnal cycle) |
| Daily | `7` (weekly cycle) |
| Monthly | `12` (annual cycle) |
| Demeaned / detrended first | leave as `None` |

The classical test remains available as `seasonal_period=None`; the
module does not decide which is right for a given record -- that is a
statement about the data's structure, and a report should say which was
used.

## When the trend changes: `nm.detect_trend_breaks`

A single slope cannot say what happened on a record whose level or slope
changes part-way through -- a policy year, a lockdown. Fit the whole record
with one line and the change is diluted into a muddier trend: the pre-event
segment drags the slope toward zero, the post-event segment drags it up,
and either significance statement or the slope itself is a statement about
*both* regimes mixed together. `detect_trend_breaks` asks the question
directly: *where does the regime change, and what are the slopes of the
regimes?*

```python
res = nm.detect_trend_breaks(
    df_emi["emi_total"],                       # or any Series/DataFrame + value_col
    name="MY1 NO2 emission",
    max_segments=2,                            # one split (the default)
    # min_segment=None  -> the longer of 28 and 5 % of the record
    # alpha=0.05, n_bootstrap=500, seed=7654321
)
print(res)
# MY1 NO2 emission: n=5793 | 2 segments | break at 2020-03-25 22:00 | SSE -39.9%
# | seg1 slope 0.0216 u/m3/day | seg2 slope 0.0229 u/m3/day | p=0.002

res.summary()   # one row per segment: start, end, n, slope, CI (+ per-year)
```

On MY1's emission part (January-August 2020, the record that holds the
UK lockdown) the detector puts the break at **2020-03-25 22:00**, two days
after the 23 March lockdown order, with the SSE falling 39.9 % when the
record is allowed one break and the block-bootstrap p at 0.002. The two
regimes split on exactly the question of interest: the pre-lockdown
segment's 95 % CI is `[-0.0019, 0.0446]` (straddling 0, so not
significantly trending), the post-lockdown segment's is `[0.0171,
0.0286]` (entirely positive). A single slope for the whole record could
not have made that distinction -- the point of the segmentation is that
the two regimes carry their own, separately honest, intervals.

### How the split is found, and why the gate exists

The search is a full O(n) grid: the two-segment OLS residual sum of
squares of *every* candidate position is O(1) from prefix sums, so the
record is scanned once, and the split that most reduces the SSE wins.
A grid searched over `n-1` positions, however, always finds *something* --
pure noise contains a split that cuts its SSE by some amount -- so the
candidate split passes two gates before it is reported:

1. **BIC, per round.** Each split must beat the BIC of the current fit, so
   the extra slope + intercept earn their keep. This is the *stopping*
   rule for `max_segments > 2` (greedy forward segmentation).
2. **Block-bootstrap p for the search.** The observed SSE reduction of the
   final fit over the single-segment fit is compared with the *same
   search re-run on every moved-block resample* of the series. The
   resulting p is the probability that a record without a break --
   searched exactly as hard, with its autocorrelation preserved by the
   blocks -- produces a reduction at least that large. It is the
   multiple-testing-corrected, autocorrelation-aware test; it is why a
   grid search can be honest.

### A seasonal record: `seasonal_period`

A strong cycle left in the series hides breaks rather than inventing them. The
cycle sets the residuals' block length, and it swamps the SSE gain a real
break would give. Take synthetic monthly data with a cycle three times the
noise SD (10 years, AR(1) 0.3, 100 replicates). The search found a real slope
change 2 % of the time and a real step never. On daily data (3 years, AR(1)
0.7, 40 replicates) it found neither.

`seasonal_period` removes the cycle before the search. The cycle is fitted
jointly with one line, the no-break model, so the bootstrap p keeps its
meaning. Raw slot means would carry the within-year part of the trend and
turn a line into a staircase.

```python
nm.detect_trend_breaks(monthly, seasonal_period=12)        # or "auto": 12 for monthly
nm.detect_trend_breaks(daily, seasonal_period="annual")    # 3 harmonics of 365.25 days
```

| Synthetic, cycle = 3 noise SDs | none | `12` | `"annual"` |
|---|---|---|---|
| monthly: no break flagged | 0.00 | 0.04 | 0.04 |
| monthly: slope change found | 0.02 | 0.55 | 0.56 |
| monthly: step found | 0.00 | 0.22 | 0.24 |
| daily: no break flagged | 0.00 | | 0.05 |
| daily: slope change found | 0.00 | | 0.95 |
| daily: step found | 0.00 | | 0.70 |

- An integer or `"auto"` takes slot means, as `trend()` does. That is right
  for 12 months, 24 hours or 7 days, with several cycles behind each slot.
  `"auto"` is the cycle the record's step implies (`nm.infer_seasonal_period`),
  so for daily data it is the week, not the year.
- `"annual"` is for daily or sub-daily records of two years or more, where a
  slot per day of the year would have only a few values.
- With no cycle present the harmonics cost some power on a step (0.85 to 0.73
  daily), so pass it when the series has a cycle. A deseasonalised series
  (`emi_base` + `date_unix`) does not need it.

Segments, slopes and SSEs then refer to the deseasonalised series, and a note
says so.

If either gate fails, the series is reported as **one regime** and
`summary()` has a single row; the search is not hidden -- `best_break`,
`best_split_pct` and `notes` keep *where it wanted to cut* and *what the
p was*, so a report can say "a cut at X lowers the SSE by Y % but the
block-bootstrap p is Z, so it is not claimed as a break."

| Quantity | Note |
|---|---|
| `starts`, `ends` | Index value of each segment's first and last point (timestamps for a datetime record, positions otherwise). The break is `starts[1]` -- the first point of the new regime. |
| `segments[i].slope` | Theil-Sen per segment, in the same units as `theil_sen` (per day / per step, with `slope_per_year` when timestamps are present). Robust to the spikes a pollution event leaves inside a segment. |
| `best_break`, `best_split_pct` | The first round's best candidate and its SSE reduction, recorded *even when the gates rejected it*. |
| `sse_single`, `sse_segmented`, `improvement_pct` | The single- and segmented-fit residuals and their relative reduction. |
| `bic_single`, `bic_segmented` | The BICs the gate compared (3 parameters per segment: slope, intercept, noise variance). |
| `p_value`, `significant` | The block-bootstrap p and whether it fell below `alpha` (default 0.05). |
| `min_segment` | Minimum points per segment (default: the longer of 28 and 5 % of the record). Bars splits pinned to an edge and keeps each piece long enough for a Theil-Sen to mean something. |

The per-segment CIs are Sen intervals: compare adjacent segments against
*their* intervals (here: the pre-lockdown CI straddles 0, the
post-lockdown interval is entirely positive) rather than re-testing the
split -- the split itself is what `p_value` certifies.

### Performance

The search is O(n) and the bootstrap O(n · n_bootstrap) with an O(n)
search inside each replicate: MY1's 5,793-hour record runs in about a
second at the default 500 replicates, and three years of hourly
(26,280 points) takes about 20 seconds (measured). The block length uses
the same rule as `nm.trend`: the longer of `3 n^(1/3)` (a calendar week
for sub-daily records) and the Politis-White length. Here that length is
estimated from the segmented fit's residuals. A single line fitted across a
real break would read the break as persistence and hide it. On three daily
years with no break, the false-break rate at alpha 0.05 is 2%, 7% and 18% at
residual correlation times of 1.4, 8.6 and 33 days (it was 2%, 10% and 55%),
with detection power about unchanged. At the longest of those persistences
the test remains liberal. The per-segment Theil-Sen is the same
median-of-pairs as everywhere else, so a *very* long single segment costs
as much as `nm.theil_sen` would on the whole record; for multi-year
hourly records prefer `max_segments=2` and a smaller record window when
speed matters.

## In the window and the Assistant

The window runs the test as one of its steps. The **Trend analysis** box on the
Decompose page names the series (the decomposition's emission part, its
**separated long-term trend**, its weather part, or the observed target), the
seasonal period (`auto`, `none`, `24`, `7`, `12`), the **number of segments**
(`1` to `4`) and the bootstrap's replicates, and a *Run* button starts it;
with **Run after each emission decomposition** ticked (unticked by default), a
finished emission decomposition starts the test of its emission part under
those same settings.

The number of segments picks which test runs on the chosen series:

- **1 segment** (the default) — the single-slope test: `mann_kendall` +
  `theil_sen`, exactly as `normet.trend` below. The series is shown with its
  Theil-Sen line, the verdict says whether the trend is significant and
  *which p stands for it* -- the block-bootstrap's where the record is
  autocorrelated, the classical Mann-Kendall's elsewhere.
- **2 to 4 segments** — the segmented fit, `detect_trend_breaks`, on the
  chosen series: where the trend breaks, each segment with its own Theil-Sen
  slope and Sen interval, and the block-bootstrap **p of the search** (the
  one to quote). The series is shown with its piecewise Theil-Sen lines and a
  marked break. The separated **long-term trend** is the cleaner input for
  this: the emission decomposition's `date_unix` contribution plus its base,
  with the recurring calendar cycles already taken into their own component
  columns, so the segmentation runs on the drift plus one-off structural
  breaks rather than on the full, cycled `emi_total`. Raising Segments above
  `1` moves the default *emission part* choice to the long-term trend; the
  choice stays until the analyst changes it. The seasonal period applies here
  as `seasonal_period` does (above): the cycle is fitted with one line and
  removed before the search. Under `auto` the long-term trend, which carries
  no calendar cycle, is searched as it is, as is a record shorter than two
  cycles.

Its result opens on the **Trend** tab: the figure above, a traffic-light
verdict, the test's notes, and its tidy summary (one row per segment for the
segmented fit, the two-column metric table for one). The tab carries its own
CSV export and a command-log entry (`trend_call(...)` for one segment,
`trend_breaks_call(...)` for two or more), as a saved session's script. The
box's `auto` seasonal is the *stated* choice of the table above, made from the
record's step and spoken where it fell back to the classical test because the
record was not a whole number of periods.

The window's **Assistant** runs the step for you: ask `*is the emission
signal trending?*` and it calls the `trend` tool (series `emission`, `met`
or `observed`; seasonal `auto` or named), which runs the step as its button
does and returns the reading -- `readings.trend_reading` -- the same numbers
the tab shows, with its notes on which p to quote. Ask `*where does the trend
break?*` and it calls `trend_breaks` (series `long-term` (the default),
`emission`, `met` or `observed`; segments `2` to `4`), returning
`readings.trend_breaks_reading`. The headless MCP server does the same in
place: `normet_trend(path, column=...)` on a result table (a decomposition's
`emi_total` or `met_total`, a normalised table's `normalised`, a raw table's
target) and `normet_trend_breaks(path, column=...)`, where `column='long-term'`
(the default) is the separated long-term component and `'emission'` its
`emi_total`.

## Performance note

The S statistic is O(n²) in pairs, so runtime is set by the *record length*
of the classic (non-seasonal) test: a year of hourly data is about 38 million
pairs (about a second), three years a second or two, and ten years about 3.8
billion pairs (~10 seconds, measured). For multi-year hourly records, the
`seasonal_period` form is both faster and the right test, since each group
stays at most one year long. The block bootstrap is O(n · n_bootstrap) and
negligible by comparison.

## Relation to the rest of normet

`nm.trend` is statistics on a series you already have. It does not
resample weather, train a model, or touch the `prepare_data` schema: pass
it a `pd.Series` (or a DataFrame plus `value_col`). `res.summary()` returns
a two-column frame you can fold into your own report (markdown, a notebook,
or `pd.DataFrame.to_html` to drop into `generate_html_report`'s output).
Nothing in normet auto-inserts a trend block into the HTML report yet; that
is a follow-up, so this module is explicitly *not* coupled to the report
pipeline.
