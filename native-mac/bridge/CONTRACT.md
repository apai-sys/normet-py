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
| `assistant_settings` | — | `{model_spec, effort, effort_api, typed, address, servers, text_zoom, save_folder, auto, has_key}` — this window's own settings in `~/.normet/assistant.json`; the Keychain (`service="normet"`, account = provider id) is shared with the Qt assistant; `has_key` boolean and never the key |
| `assistant_save_settings` | any of `model_spec`, `effort`, `effort_api`, `typed_append`, `text_zoom`, `save_folder`, `auto`, `provider` + `base_url`/`api_key`, `server_name` + `server_address` + `server_needs_key` + `api_key`, `drop_server` | the settings after the change |
| `assistant_start` | `provider` (a provider id, `cli:<agent>`, or a named server), `model`, `effort`, `context`, `auto`, `arbiter`, `base_url`?, `api_key`?, `history`? (`[{role, text, ...}]`, a reopened conversation) | `{session_id}` — one conversation |
| `assistant_send` | `session_id`, `text`, `context`, `notes`? (`[str]`, cards applied since the last turn), `attachments`? (`[{kind: "file"\|"image", name, path?, data_url?, media_type?, data?}]`, at most 8) | `{ok: true}` — the turn runs on its own thread |
| `assistant_poll` | `session_id` | `{events: [event], active: bool}` — the events since the last poll |
| `assistant_context` | `session_id`, `context` | `{ok: true}` — the window as it stands now |
| `assistant_set_mode` | `session_id`, `auto`?, `arbiter`? | `{auto, arbiter}` |
| `assistant_cancel` | `session_id` | `{cancelled: true}` — the CLI process gets SIGTERM then SIGKILL; an API stream stops at its next SSE frame; a pending job is cancelled |
| `assistant_close` | `session_id` | `{ok: true}` |
| `assistant_save_items` | `folder`, `items: [str]`, `data_path`, `results_path`, `lang`? | `{written: [path], skipped: [str], folder}` — a part the data or run does not hold is skipped and named, never raised |
| `assistant_apply_names` | `results`, `names: [str]`, `session_id`? | `{ok: true, path, results, names, text}` — a names card's Apply: one non-empty name per factor, in order, written beside the result as `<stem>.names.json` and carried in the session for later turns |
| `assistant_apply_interpretation` | `results`, `text`, `lang`? (`en`/`zh`), `model`?, `provider`?, `session_id`? | `{ok: true, path, sidecar, report, results, text}` — an interpretation card's Apply: the text is written to `<stem>.interpretation.json`; a saved run's HTML report is regenerated with the section in it, a normalised table has only the sidecar |
| `assistant_history_list` | `limit`? | `{sessions: [{id, title, created_at, updated_at, provider, model, dataset, results, message_count, usage_in, usage_out}]}` — newest first |
| `assistant_history_save` | `id`?, `title`, `provider`, `model`, `dataset`, `results`, `messages: [...]`, `usage_in`, `usage_out` | `{session}` — one JSON file in `~/.normet/assistant_sessions/`, 50 newest kept |
| `assistant_history_load` | `id` | `{session}` — the full record, figures re-hydrated from their files |
| `assistant_history_delete` | `id` | `{deleted: bool}` |
| `assistant_history_export` | `id`? or `record`? | `{markdown}` — the conversation as a reproducible document |
| `assistant_history_export_bundle` | `path`, `id`? or `record`? | `{path, figures}` — a `.zip` of `conversation.md`, `metadata.json` and `figures/` |
| `fetch_meteo` | `sites: [{site, lat, lon}]`, `date_from`, `date_to`, `variables` | `{path, rows}` — Open-Meteo meteorology written as a CSV |
| `inversion` | `path` (the folder's summary.json) | `{text}` — the engine's reading of a multi-receptor inversion |
| `network` | `path`, `date_col`, `unit_col`, `value_col`, `met_cols`, `factors`, `samples` | `{sites: [{site, regional_share, regional_var, local_var}], regional_factors, variance_ratio, rows}` — the multisite world model's split |
| `polar` | `path`, `value_col`, `wd_col`, `ws_col`, `sectors`, `speed_bins` | `{cells: [{sector, direction, speed_band, speed, mean, n}], sectors, speed_bins, speed_edges}` — the polar plot's numbers |
| `met_features` | `path`, optional `include_memory`, `include_stability`, `upper_temp_col`, `upper_height_m`, `net_lw_col`, `heating_base_c`, `cooling_base_c`, `residence_tau_hours`, `group_col`, `temp_unit` | `{path, source, rows, added: [str]}` — physics features (wind components, ventilation, VPD, dewpoint depression), optional causal memory integrals, and optional nocturnal stability & HDD/CDD proxies; a new CSV under `~/.normet/native-jobs/features/` with a JSON record |
| `multiscale` | `run`, `result` (the normalised CSV that is Y_∞), optional `variables`, `fast_days`, `meso_days`, `slow_days`, `n_samples`, `seed` | `{path, series, bands: [{key, sigma}], dominant, fast_days, meso_days, slow_days, notes}` — rolling normalisation at three window widths, differenced against each other and Y_∞; `series` carries `Y_*` and `D_*` columns |
| `diagnose` | `run`, `result`, optional `met_path`, `resample_path`, `train_path`, `met_cols`, `normalised_col`, `observed_col`, `no_nonlinear`, `audit_mediation`, `audit_eiv`, `temp_col`, `seed`, `language` | `{text, summary: [{metric, value}], mrf_linear, mrf_nonlinear, pool_support_fraction, pool_extrapolation_rate, train_support, thermal_mediation, diurnal_eiv, warnings: [str]}` — the counterfactual separability certificate plus directional support, integrated Trap 1 thermal mediation, and Trap 3 diurnal EIV audits |
| `audit_mediation` | `path`, `target`, optional `temp_col`, `dispersion_vars`, `heating_base_c`, `include_warm_kink`, `cooling_base_c`, `smooth_degree`, `log_transform`, `switch_dates`, `rdd_window_days` | `{text, risk, heating_base_c, heating_kink_p_value, hdd_variance_share, warnings, data}` — RKD/HDD/RDD audit for bidirectional temperature-driven emissions (`T -> E -> Y`) |
| `audit_eiv` | `result`, optional `met_path`, `normalised_col`, `observed_col`, `stability_proxy_cols`, `blh_col`, `ws_col`, `temp_col` | `{text, severity, trend_day_anchor_per_year, trend_night_per_year, night_proxy_leakage_r2, day_proxy_leakage_r2, warnings, data}` — diurnal well-mixed layer EIV leakage audit |
| `calibrate_met` | `path`, optional `met_col`, `reference_col`, `reference_path`, `conditioning_cols`, `log_positive`, `model_type`, `output_col`, `replace` | `{path, source, output_col, rows, text, warnings, data}` — external-validation Regression Calibration written under `~/.normet/native-jobs/calibrated/` |
| `fuse_blh` | `path`, optional `blh_col`, `proxy_cols`, `ws_col`, `temp_col`, `model_type`, `kalman_tau_hours`, `day_noise_fraction`, `night_noise_ratio`, `output_col`, `replace` | `{path, source, output_col, rows, text, warnings, data}` — zero-sonde latent BLH RTS Kalman fusion written under `~/.normet/native-jobs/fused_blh/` |
| `rolling` | `run`, `window_days`, `step_days`, optional `n_samples` (a Monte Carlo setting; the saved model's default pass draws nothing) | `{path, series}` — rolling normalisation of a run archive: `observed`, one `window_NN` column per window, `rolling_mean`, `rolling_std`, `n_windows` |
| `pdp` | `run`, `vars` | `{path, series, curves: [{variable, x, mean, std}]}` — partial dependence, one curve per variable |
| `uncertainty` | `run`, `n_models`, `n_samples` | `{text}` — the resampling/model-form decomposition; refused for a world model's archive |

`JobStatus` is `{id, state, label, command, elapsed, folder, files, tail}`, with
`state` one of `running`, `done`, `failed`, `unknown`. `elapsed` is the seconds the
job ran (so far, while it runs), and `null` for an `unknown` job. The bridge writes
`exit.json` (`code`, `finished`) into a job's folder when it ends.

`rolling`, `pdp`, `uncertainty`, `trend`, `trend_breaks`, `multiscale` and `diagnose` retrain or resample and run on their
own thread, so the bridge still answers while one is working. `assistant_start`,
`assistant_settings`, `assistant_save_settings`, `assistant_save_items`,
`assistant_apply_names`, `assistant_apply_interpretation`, `assistant_close` and
the `assistant_history_*` reads and writes do too: they may
bind a server, ask the Keychain, read tables, draw reports or touch the session
folder, and the app polls the conversation meanwhile.

`readings.kind` is one of `normalised` (`do_all`/`deweather` are aliases),
`decomposition`, `events`, `cv`, `world_model`, or anything else for a plain
table reading.

## The assistant session

`assistant_start`/`send`/`poll`/`context`/`set_mode`/`cancel`/`close` are one
conversation (`normet_assistant.Session`): a provider and model, the engine's
tools, and a turn thread whose events are buffered and drained by polling.
`provider` is a provider id, `cli:<agent>` (Claude Code, Codex, agy, Copilot)
or a server the analyst named; a CLI session's process carries the window's
tools over the same loopback MCP server the Qt panel uses, and each message is
one process with the agent's own conversation id carried over. `assistant_poll`
answers `{"events": [...], "active": bool}`; events are

- `text` (`text`) — the answer, as it arrives (a trailing `<!-- next: ... -->`
  is held back while it streams); consecutive chunks coalesce into one event;
- `reasoning_delta` (`text`) while a model thinks, and `reasoning` (`text`)
  with the whole thinking after the round, where the provider returns it;
- `step` (`name`, `args`, `id`?) and `tool_result` (`name`, `text`, `error`, `id`?);
- `figure` (`kind`, `title`, `data_url`, `path`?) — a figure drawn by
  `view_figure` into the conversation (the PNG is also folded into the next
  model call for a vision model);
- `progress` (`job_id`, `kind`, `text`) — the latest state of a step a tool is
  waiting on; only the newest queued line is kept;
- `note` (`text`) — quiet session updates: an interrupted CLI stream being
  continued, a Full automatic nudge, a retry;
- `usage` (`input`, `output`), `claim_audit` (`status`, `checked`, `matched`,
  `flagged`, `summary` — quantitative cross-check of cited metrics against the
  turn's engine tool outputs), `suggestion` (`text` — the trailing
  `<!-- next: ... -->`, split off), `error` (`text`) and `done`;
- `results` (`results`, `kind` "run" | "normalise" | "decompose", `bundle`,
  and `data`/`normalised`/`run` where they apply) — a step's job ended and
  this is what it wrote;
- `proposal` (`factors` = the number of predictors, `target`, `predictors`,
  `confidence`, `reasons`, `change_if`, `bend`/`bend_summary` where the
  context supplies one, `carried_out`) — a recommended set-up; the card's
  Apply ticks it in the panel and trains;
- `names` (`names: [str]`, `reasons`, `results`, `adjudication`?,
  `carried_out`) — proposed factor names; the card's Apply is
  `assistant_apply_names`;
- `interpretation` (`text`, `reasons`, `lang`, `results`, `carried_out`) —
  proposed report Interpretation text; the card's Apply is
  `assistant_apply_interpretation`;
- `constraints` (`profiles`, `a_value`, `spec`, `summary`, `reasons`,
  `results`, `carried_out`) — proposed reference-profile constraints, staged
  into the model form on click;
- `open` (`path`, `reasons`, `carried_out`) and `save` (`items`, `reasons`,
  `results`, `carried_out`, `auto_folder` under Auto).

A push line `{"event": "assistant", "session_id": ...}` is written whenever a
session's buffer grew, at most every 40 ms except for cards, figures and turn
boundaries; `NORMET_BRIDGE_EVENTS=0` turns it off. `assistant_poll` remains a
complete fallback: a lost line costs a delay, never an event.

The context sent with a message is the app's `{"table": {name, path, rows,
columns}, "target", "predictors", "backend", "ui_lang", "data"?, "run"?,
"results"?}`: `data` is the table's file, `run` the active run archive,
`results` the normalised table on screen; `dataset_summary`,
`results_summary`, `panel`, `active_jobs` and `scan_summary`, where given, are
put in the state line. `active_jobs` may be a list of `{"id", "kind"}` job
records, as the app sends, or a count, as cume's app sends; either keeps
"a job is still running" in the state line, and the session's own `pending`
job does too. A key left out clears what it named before. The tools
(`inspect_data`, `list_examples`, `read_result`, `trend`, `jobs`, `job_status`,
`train`, `normalise`, `decompose`, `propose_setup`, `propose_save`,
`propose_open`, `view_figure`) read the window through it; `train`,
`normalise` and `decompose` submit the engine's own CLI commands to the tools'
job store and return the engine's reading of what they wrote — no science is
done in the bridge.

`auto` is the Qt window's Full automatic: the "stop and let the analyst
answer" paragraph of the brief is replaced by one that works the chain
`data -> setup -> train -> normalise -> decompose` to its end, a proposed
set-up is `carried_out` at once, and a model that pauses is nudged (at most 8
times, and at most twice with the same steps left). `arbiter` makes a set-up
card show a `bend` only where the context supplies one: normet has no factor
scan, so none is invented. `assistant_save_items` writes the same four parts
the Qt window's save writes (`report`, `results`, `script`, `session`); its
script item is the app's own job history, read here and passed in, and its
session item is a `.normet` bundle the Qt window's File -> Load Results reads
back (the native window reveals it in Finder).

## Where a job runs

`$NORMET_JOBS`, else `~/.normet/native-jobs`. Each job is a folder named by its
id holding `job.json` (the exact command), `stdout.txt`, `stderr.txt` and what
the CLI wrote. Killing the app leaves the jobs on disk; a restarted app reads
their state from the folder.

## Adding a panel

Two ways, neither of which changes the protocol:

1. **A new CLI command** — `start` already takes any `command` array, so a panel
   form that assembles `["do-all", path, "--engine", "world_model", …]` needs no
   bridge change.
2. **A new read-only view** — `series` and `readings` read any CSV the engine
   wrote, so a new chart over an existing result needs neither.
