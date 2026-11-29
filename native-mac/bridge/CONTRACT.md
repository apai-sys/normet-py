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
| `load` | `path` or `example` | `{source, rows, columns, span: [start, end], fields: [{name, numeric, role, missing, min, max}], preview: [record]}` |
| `inspect` | `path`, optional `target` | `{text}` — the engine's reading of a table |
| `materialise` | `example` | `{path, rows}` — the example written as a CSV the CLI can read |
| `start` | `command: [str]`, optional `label` | `{job: JobStatus}` — `command` is the CLI subcommand and its arguments |
| `job` | `id` | `JobStatus` |
| `jobs` | — | `[JobStatus]`, newest first, at most 30 |
| `cancel` | `id` | `JobStatus` |
| `series` | `path` | `{path, rows, shown, x: [iso8601], columns: {name: [number|null]}}` — reduced to ≤ 3000 points, bucket first/last kept |
| `readings` | `path`, `kind` | `{text}` — the engine's reading of a result |
| `trend` | `path`, `column` | `{text, slope_per_year, p_value, autocorrelated, boot_ci_low, boot_ci_high}` |
| `methods` | `info: {…}` | `{text}` — the Methods paragraph |
| `assistant_models` | `provider`, `base_url`, `api_key` | `{provider, ok, error, models: [{name, label, efforts, alive}]}` — what one agent serves now |
| `assistant_providers` | — | `{providers: [{id, label, kind, address, key_env, key_set, models, forwards}], selected}` — the engine's providers, named servers and hpc-agent forwards |
| `ask_stream` | `question`, `model`, `effort`, `key`, `base_url`, `data_path`, `results_path`, `max_turns`, `stream` | events (`{"event": {...}, "stream": n}`: a model turn, or a tool call) then `{text, events, stopped}` |
| `ask_stop` | — | `{stopped: true}` — the running `ask_stream` stops between turns |
| `ask` | `question`, `model` (default `NORMET_LLM`), `max_turns` | `{text, note?}` — one assistant turn over the engine's tools; `note` when no model is configured |
| `fetch_meteo` | `sites: [{site, lat, lon}]`, `date_from`, `date_to`, `variables` | `{path, rows}` — Open-Meteo meteorology written as a CSV |
| `inversion` | `path` (the folder's summary.json) | `{text}` — the engine's reading of a multi-receptor inversion |
| `network` | `path`, `date_col`, `unit_col`, `value_col`, `met_cols`, `factors`, `samples` | `{sites: [{site, regional_share, regional_var, local_var}], regional_factors, variance_ratio, rows}` — the multisite world model's split |
| `polar` | `path`, `value_col`, `wd_col`, `ws_col`, `sectors`, `speed_bins` | `{cells: [{sector, direction, speed_band, speed, mean, n}], sectors, speed_bins, speed_edges}` — the polar plot's numbers |
| `rolling` | `run`, `window_days`, `step_days`, `n_samples` | `{path, series}` — rolling normalisation of a run archive |
| `pdp` | `run`, `vars` | `{path, series}` — partial dependence |
| `uncertainty` | `run`, `n_models`, `n_samples` | `{text}` — the weather/model-form decomposition |

`JobStatus` is `{id, state, label, command, elapsed, folder, files, tail}`, with
`state` one of `running`, `done`, `failed`, `unknown`.

`rolling`, `pdp`, `uncertainty` and `trend` retrain or resample and run on their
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
