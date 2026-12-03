# The bridge contract

One request and one response per line, UTF-8 JSON, over the daemon's
stdin/stdout. stdout carries nothing else: the bridge duplicates it at start-up
and points the process's own stdout at stderr, where the engine's logging goes.

```
request   {"id": 7, "method": "series", "params": {"path": "/…/normalised.csv"}}
response  {"id": 7, "ok": true,  "result": {…}}
          {"id": 7, "ok": false, "error": "ValueError: …"}
```

`id` is echoed, and may be any JSON integer; a reply is routed by it, not by
arrival order. `params` may be omitted.

## Methods

| Method | Params | Result |
|---|---|---|
| `ping` | — | `{ok, version}` |
| `info` | — | `{version, python, repo, executable, jobs, commands}` |
| `examples` | — | `[{key, title, about}]` |
| `load` | `path` or `example` | `{source, rows, columns, span: [start, end], step: [en, zh], fields: [{name, numeric, role, missing, min, max}], preview: [record]}` — `step` is the median gap between timestamps in words |
| `inspect` | `path`, optional `target` | `{text}` — the engine's reading of a table |
| `materialise` | `example` | `{path, rows}` — the example written as a CSV the CLI can read |
| `start` | `command: [str]`, optional `label` | `{job: JobStatus}` — `command` is the CLI subcommand and its arguments |
| `job` | `id` | `JobStatus` |
| `jobs` | — | `[JobStatus]`, newest first, at most 30 |
| `cancel` | `id` | `JobStatus` |
| `script` | `path` | `{path, count, commands}` — the job history written as a bash script: one comment per job (`label · time · state · id`) and the `normet` call, argv shlex-quoted, in submission order. A finished job is a live command; one that failed or is still running is commented out. `count` is the jobs written, `commands` the live ones. The Qt window's "Save as Script" is the same idea from its in-memory log; this reads `job.json` on disk, so it survives a restart |
| `series` | `path` | `{path, rows, shown, x: [iso8601], columns: {name: [number|null]}}` — reduced to ≤ 3000 points, bucket first/last kept |
| `cycles` | `path`, `columns: [str]` | `{cycles: [{cycle, label, x: [str], series: [{name, mean, low, high}]}]}` — each variable's mean by hour of day, day of week and month with the mean's 95 % confidence band (the Qt Data tab's Cycles), as `profile_axes` bins them; only the cycles the record's time step can show (a daily record has no hour of day) |
| `stats` | `path` | `{rows, columns: [{name, values, missing_pct, numeric, mean, sd, min, q25, median, q75, max}]}` — every column's count, missing share and spread over the rows kept (the Qt Data tab's Statistics); the spread keys are null for a non-numeric column |
| `components` | `path` | `{path, kind, rows, components: [{name, role, sigma, level, index, value, time}], cycles: [{name, sigma, bins, mean, low, high}]}` — a decomposition CSV by component. `kind` is `emission`, `meteorology` or `none`; `role` is `trend` (`value` includes `emi_base`, `level` true), `component`, `total`, `contribution` (largest `sigma` first) or `remainder`. `weekday` and `hour` of an emission split come as `cycles` (mean and quartiles by day of week, 0 = Monday, and by hour) when the record is fine enough. `sigma` and the cycles use every row; a line is reduced to ≤ 1200 points, each bucket's lowest and highest. `confounded` (emission only) is true when `date_unix` and `day_julian` correlate at |r| ≥ 0.95, i.e. the record is under a year and the two panels are read as their sum |
| `curate` | `path`, `exclude: [str]` | `{path, source, rows, source_rows, left_out, spans: [{start, end}], lines: [str]}` — the table with the Exclude box's spans left out (syntax: `2020-03-23 .. 2020-04-05`, a date alone its whole day). The rows kept are a new CSV under `~/.normet/native-jobs/curated/`, beside a JSON record of the source and spans; no row inside the spans returns the source unchanged |
| `attach_met` | `base`, `met` | `{path, source, met, rows, matched, coverage, added: [str], skipped: [str]}` — the working table with a second table's columns left-joined on their timestamps (many-to-one; a column the table has keeps the table's value). The result is a new CSV under `~/.normet/native-jobs/attached/` with a JSON record |
| `json` | `path` | `{path, data}` — a JSON file the engine wrote (a benchmark's `scores.json`, a world model's summary) |
| `readings` | `path`, `kind` | `{text}` — the engine's reading of a result |
| `trend` | `path`, `column`, optional `seasonal_period`, `block_length`, `n_bootstrap`, `aggregate` (`none`/`monthly`), `bootstrap_scheme` (`moving`/`residual`), `estimator` (`ols`/`theil-sen`), `seed` | `{text, slope_per_year, p_value, autocorrelated, boot_ci_low, boot_ci_high, ci_low_per_year, ci_high_per_year, ci_source}` — `boot_ci_*` per day (null unless the bootstrap ran); `ci_*_per_year` is the bootstrap interval when it ran, else Theil–Sen's |
| `trend_breaks` | `path`, `column`, optional `max_segments`, `n_bootstrap`, `alpha`, `seed` | `{text, n_segments, p_value, significant, best_break, segments: [{start, end, n, slope, slope_per_year, ci_low, ci_high}]}` — a segmented (piecewise) trend; a split is claimed only when it beats the BIC penalty and the search-corrected bootstrap |
| `methods` | `info: {…}`, `lang` (`en`, `zh`) | `{text}` — the Methods paragraph; a search or Double-ML setting `info.ran` leaves out is filled with the engine's default |
| `assistant_models` | `provider`, `base_url`, `api_key` | `{provider, ok, error, models: [{name, label, efforts, alive}]}` — what one agent serves now |
| `assistant_providers` | — | `{providers: [{id, label, kind, address, key_env, key_set, models, forwards}], selected}` — the engine's providers, named servers and hpc-agent forwards |
| `ask_stream` | `question`, `model`, `effort`, `key`, `base_url`, `data_path`, `results_path`, `max_turns`, `stream` | events (`{"event": {...}, "stream": n}`: a model turn, or a tool call) then `{text, events, stopped}` |
| `ask_stop` | — | `{stopped: true}` — the running `ask_stream` stops between turns |
| `ask` | `question`, `model` (default `NORMET_LLM`), `max_turns` | `{text, note?}` — one assistant turn over the engine's tools; `note` when no model is configured |
| `fetch_meteo` | `sites: [{site, lat, lon}]`, `date_from`, `date_to`, `variables` | `{path, rows}` — Open-Meteo meteorology written as a CSV |
| `inversion` | `path` (the folder's summary.json) | `{text}` — the engine's reading of a multi-receptor inversion |
| `network` | `path`, `date_col`, `unit_col`, `value_col`, `met_cols`, `factors`, `samples` | `{sites: [{site, regional_share, regional_var, local_var}], regional_factors, variance_ratio, rows}` — the multisite world model's split |
| `polar` | `path`, `value_col`, `wd_col`, `ws_col`, `sectors`, `speed_bins` | `{cells: [{sector, direction, speed_band, speed, mean, n}], sectors, speed_bins, speed_edges}` — the polar plot's numbers |
| `met_features` | `path`, optional `include_memory`, `residence_tau_hours`, `group_col`, `temp_unit` | `{path, source, rows, added: [str]}` — physics features (wind components, ventilation, VPD, dewpoint depression) and, when asked, causal stagnation/photochemical/scavenging memory integrals; a new CSV under `~/.normet/native-jobs/features/` with a JSON record |
| `multiscale` | `run`, `result` (the normalised CSV that is Y_∞), optional `variables`, `fast_days`, `meso_days`, `slow_days`, `n_samples`, `seed` | `{path, series, bands: [{key, sigma}], dominant, fast_days, meso_days, slow_days, notes}` — rolling normalisation at three window widths, differenced against each other and Y_∞; `series` carries `Y_*` and `D_*` columns |
| `diagnose` | `run`, `result`, optional `met_cols`, `normalised_col`, `observed_col`, `no_nonlinear`, `seed`, `language` | `{text, summary: [{metric, value}], wrf_linear, wrf_nonlinear, warnings: [str]}` — the counterfactual separability certificate of a normalised series |
| `rolling` | `run`, `window_days`, `step_days`, optional `n_samples` (a Monte Carlo setting; the saved model's default pass draws nothing) | `{path, series}` — rolling normalisation of a run archive: `observed`, one `window_NN` column per window, `rolling_mean`, `rolling_std`, `n_windows` |
| `pdp` | `run`, `vars` | `{path, series, curves: [{variable, x, mean, std}]}` — partial dependence, one curve per variable |
| `uncertainty` | `run`, `n_models`, `n_samples` | `{text}` — the resampling/model-form decomposition; refused for a world model's archive |

`JobStatus` is `{id, state, label, command, elapsed, folder, files, tail}`, with
`state` one of `running`, `done`, `failed`, `unknown`. `elapsed` is the seconds the
job ran (so far, while it runs), and `null` for an `unknown` job. The bridge writes
`exit.json` (`code`, `finished`) into a job's folder when it ends.

`rolling`, `pdp`, `uncertainty`, `trend`, `trend_breaks`, `multiscale` and `diagnose` retrain or resample and run on their
own thread, so the bridge still answers while one is working.

`readings.kind` is one of `normalised` (`do_all`/`deweather` are aliases),
`decomposition`, `events`, `cv`, `world_model`, or anything else for a plain
table reading.

## Where a job runs

`$NORMET_JOBS`, else `~/.normet/native-jobs`. Each job is a folder named by its
id holding `job.json` (the exact command), `stdout.txt`, `stderr.txt` and what
the CLI wrote. Killing the app leaves the jobs on disk; a restarted app reads
their state from the folder.

## Adding a panel

Two ways, neither of which changes the protocol:

1. **A new CLI command** — `start` already takes any `command` array, so a panel
   form that assembles `["world-model", path, …]` needs no bridge change.
2. **A new read-only view** — `series` and `readings` read any CSV the engine
   wrote, so a new chart over an existing result needs neither.
