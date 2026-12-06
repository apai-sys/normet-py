# normet — the macOS-native front end

A macOS-only front end for `normet`, built to stand beside the cross-platform
PySide6 window. SwiftUI, Swift Charts, the system's tables and menus, on top of
the **unchanged** Python engine: no science is implemented in Swift, every number
comes from `normet` through the bridge.

```
SwiftUI app  ⇄  one JSON request / one JSON response per line  ⇄  python native-mac/bridge/normet_bridge.py  ⇄  normet
```

## What is here

- `bridge/normet_bridge.py` — a stdlib JSON-RPC daemon. It holds no model: a fit
  is a `normet` CLI subprocess in its own folder, so the bridge never blocks,
  the app polls a job's state, and the job's `job.json` records the exact
  command that can be re-run without the app. `bridge/CONTRACT.md` lists every
  method.
- `Normet/` — a SwiftPM executable (Swift 6, macOS 14.4). `BridgeClient`
  (an actor) launches the daemon and routes each reply to the request with the
  same id; `AppModel` holds the connection, the table, the job and the result;
  each panel decodes what it needs and draws it with Swift Charts.
  `Normet/Tests` pins the wire vocabulary and the chart's drawing
  reduction — the logic a silent change would break without a build failure.

The app runs the checkout's Python straight from the repository, with one
provision: `tools/build_app.sh` also stages `src/` and `bridge/` under
`~/.normet/engine`, and an app launched from a checkout on an external volume
uses that copy. Python lists every `sys.path` folder on each import, and on the
exFAT volume this repository lives on such a listing blocks for tens of seconds
in a launchd context (`ls`, `find`, `ditto` and Python alike) while reading
files works. For the same reason the bridge and every job start with `-S`
(no site: the editable install's `.pth` names the checkout) and take the package
directories on `PYTHONPATH`. A checkout on the boot volume keeps running live.

## Panels

The sidebar lists them in the order of the analysis, with the open table and
Settings pinned at its foot. The layout, colours and controls follow the sibling
macOS apps (`Theme.swift` and `Components.swift`), in light and dark, English and
Chinese.

| Panel | What it does |
|---|---|
| **Overview** | Where to start: open a table or a bundled example, what is loaded, and the next step. |
| **Data** | Open a CSV/Excel/Parquet table or a bundled example; rows, span, each column's role, missing values, range and the column the engine reads timestamps from; the engine's own reading of the table. A working table sits below the summary: meteorology is attached by timestamp, a trajectory feature table is joined by latest arrival (`join_trajectory_features`), meteorological physics features are added (`normet met-features`, with or without the residence-memory integrals, accumulated per group column with a chosen residence time and temperature unit), and spans (`a .. b`, a date alone means its whole day) are left out of every later step — the copy that is written, not the opened file, is what the rest of the workflow reads. Below it, the chosen variable drawn over the whole table (the record view), that variable's diurnal, weekly and seasonal cycles (mean with the 95 % confidence band, the library's `profile_axes` bins), a Wind card that reads the table once for the wind rose by speed class, the pollution rose by the chosen value's classes and the polar plot (`wind`), and every column's count, missing share and spread over the rows kept. Gap imputation fills one numeric column's missing spans with the Chronos-2 checkpoint (`normet impute`, bidirectional/forward/backward, a longest gap to fill, conditioning on the ticked meteorology) and charts the filled series with its interval beside what was observed; the working table is left as it is. A QA/QC card screens the target (`normet screen-aq`) for negatives and above-maximum values, stuck sensors, IQR outliers and out-of-range meteorology, grouped by an optional column, and reports each check's count with the cleaned copy; a Lag structure card (`normet lag`) draws the ACF/PACF and, with a chosen driver, the pre-whitened CCF with its white-noise band and suggested lags. Both run as jobs and leave the working table alone. |
| **Model** | Trains the model (`normet train`), and only that. Target, covariates and the time variables (`date_unix`, `day_julian`, `weekday`, `hour`, ticked one by one, all by default); the backend with its parameters — World model (fast track): none, it builds its own calendar terms, so no time variables are chosen; LightGBM: search trials, CV folds, boosting rounds, early stopping, learning-rate and leaf ranges, random or blocked folds; FLAML: search trials, learners, metric, validation — and the data split, training share and seed. The defaults are the library's. The saved model is shown with its held-out R², RMSE, bias and row count, and a Walk-forward validation card refits the same model fold by fold on the past (`normet cv`) and compares its R² with the random split's — a gap over 0.1 says the random split flatters the model. |
| **Normalise** | The trained model (`normet normalise`) on the fast track, which draws nothing at random (the default), or by Monte Carlo (tree models, with a number of draws, or adaptive batches that stop once the per-date relative standard error, or the global mean, stays inside a chosen tolerance -- `--auto`, with the criterion, tolerance, streak, batch size and cap); or Double-ML (`normet do-all --normalise-method dml`, which fits its own tree models with the Model page's settings, with control variates, independent or Markov block resampling, and the seasonal cutoff and harmonics), or the cross-fitted engine (`normet do-all --cross-fit`, temporally blocked and embargoed out-of-fold predictions over its own fold count). The two chemistry engines fit their own models too: conserved Ox–NOx (`normet normalise-ox`, with the O3/NO2/optional NO columns and unit) and the regime-conditioned engine (`normet normalise-regime`, with the ticked precursors); both take the fold count, cutoff, log space, unpaired mode, the intermediate pair tables and the de-weathering engine (DML, cross-fit or standard). *Chronos-2 zero-shot* trains nothing: `normet deweather` marginalises the meteorology out through the checkpoint's covariate channel, or runs ICN (level or paired estimate, log transform, anchor-error gate, the pairing mode, the point estimate and residual debiasing), with its own draw count, device and an optional saved checkpoint; *Fine-tune* on the same card adapts the checkpoint to the record (`normet finetune`, LoRA or full) into a folder the checkpoint picker then uses, and *Save checkpoint* writes the page's checkpoint (the built-in weights, or the checkpoint folder) with its sidecar into a chosen folder, for archiving or reuse. Below the setup, a Probabilistic backtest card rolls the checkpoint over the record (`normet backtest`, with its own horizon and stride, and split-conformal calibration on the earlier half) and shows CRPS, the PIT KS statistic and per-lead coverage of the 80 % interval; with the per-anchor forecasts written, it also bins them into a reliability curve (mean prediction against mean outcome, with the observed 10-90 % spread and the perfect-calibration diagonal, `normet calibration`). Choose the variables to resample (every predictor but the calendar by default; a world model and the zero-shot engine resample all of their meteorology together) and, outside the chemistry and zero-shot engines, what to take them from (this table, or a dataset of your own with a column for each). Below, the normalised series against the observed one, the engine's reading of it, and the counterfactual separability check (`normet diagnose`): how much weather the normalisation removed, whether the meteorology still explains what is left, and the residual separability bounds — with the nonlinear weather-response bound and its seed chosen here; the check needs a run archive, not just a result CSV. |
| **Decompose** | Emission or meteorology decomposition of the target (it fits its own model on the table, with the Model page's settings), with its components charted. A tree model's emission decomposition needs at least one time variable, and only its meteorological decomposition takes a number of draws. The meteorological split names its players: the attribution (auto, sequential or Shapley over every order), groups as `name=col1,col2;…` with *Suggest groups* filling the physical regimes (wind; temperature and humidity; boundary layer and pressure; sky and rain) and *Each alone* clearing them, and the pairwise Grabisch–Roubens interactions, written beside the decomposition and read on the page; their temporal-σ and signed-mean matrices are offered to the print panel as *Shapley interactions*. The engine row also offers *Chronos-2 ICN*, which attributes the split in context through `normet icn-decompose` (estimate, device, optional checkpoint) and trains nothing. |
| **Trend** | Mann–Kendall and the Theil–Sen slope of one result column, with its 95 % interval per year (moving-block bootstrap when the residuals are autocorrelated). The seasonal pairing (auto, none, 24, 7, 12), the bootstrap replicates and scheme (moving blocks or residuals), the replicate slope estimator (OLS or Theil–Sen), the block length, the bootstrap seed (zero keeps the engine's own) and monthly aggregation are chosen here; on an emission decomposition the column picker also offers the separated `long-term` component (`date_unix + emi_base`). Asking for two or more segments runs the segmented fit (`normet trend-breaks`) and lists where the slope breaks, if it does. |
| **Events** | Anomalous-episode detection (the CLI's `normet events`): IQR, isolation forest, STL residual or Chronos-2 weather-conditioned on the normalised series (on an emission decomposition the picker also offers the separated `long-term` component), with the method's k or alpha, a minimum episode length, and for Chronos-2 the covariates, direction, adaptive conformal inference and its own context/forecast window (0 falls back to the Chronos card's), written to `events.csv`; or JEPA, an action-conditioned latent model of the target and its weather scored in-sample on the working table (its ticked covariates shown read-only, the threshold read as an innovation z-score), which also writes its score strip beside `events.csv` from the same fit. Under the episodes table the score strip draws every timestamp's score — the classical methods through the bridge's `anomaly_scores`, JEPA from the job's own strip — the threshold dashed; Chronos-2's conditional surprise has no k-scaled score, so its runs show the table alone. |
| **World model** | The separable latent model (`normet world-model`): fit, normalise, the separability certificate, and a counterfactual rollout card over the saved archive (`normet world-rollout`) — window, weather shifts or scenario, disturbance scale, bootstrap band and the actual-vs-counterfactual chart. Both views are offered to the Report page's Figure panel: the rollout from its wide block (with the certificate badge when its summary is present) and the separability landscape from the record plus the saved archive, which holds the selected γ. |
| **Rolling** | The run's model over windows (14 days every 7 by default, chosen here), each resampled from its own period with a chosen draw count and an optional parallel core count, charted as the mean of the windows covering each time step. A multi-scale card splits the record with the same model at three timescales (fast 14 / meso 90 / slow 365 days) and reports which scale carries the most of the residual variance. |
| **PDP** | Partial dependence -- or ALE with the Curves choice -- of the run's model on the covariates, one chart a variable on a shared y axis, with the variables and grid points or bin count chosen here. Two white-box cards read the live Chronos-2 model over the working table instead: *Chronos in-context dependence* (`normet chronos-pdp`) moves one covariate across its quantile range at a few origins with the context held fixed, and *Chronos attention* (`normet chronos-attention`) reports where the target's forecast patches look, by variable and by context patch. The attention result is offered to the Report page's Figure panel as `--kind attention`, and either dependence grid as `--kind pdp` / `--kind chronos-pdp`. |
| **Uncertainty** | The estimate's spread split into resampling, model form and their interaction; for tree models (a world model's archive is turned away with the reason), with the ensemble's member count and LightGBM/FLAML backend, the resampled variables, a seed, the core count and the members' own settings. |
| **Synthetic control** | A pooled panel: treated unit and cutoff, a donor pool, the panel's date/unit/outcome columns, and one of thirteen estimators — the augmented/robust SCM family, difference-in-differences, matrix completion, the ML-SCM engine (AutoML backend and FLAML iteration budget), the deweathered (covariates, resample variables, stage-1 method), transport-adjusted (exposure column), JEPA latent-space (covariates) and Chronos-2 variants, or the Bayesian simplex fit (posterior draws; its credible bands ride beside the mean path and the refit cards stay off, since each refit would re-run the sampler) — `normet scm --backend …`, observed against synthetic charted after it runs, with the engine's own diagnostic reading of the fit (pre/post fit, ATT, donor concentration, pre-trend). A *Placebo test* card refits the panel as placebos — each donor in turn (in space) or earlier pseudo-cutoffs (in time, at the page's minimum pre-period) — and charts the effect against the placebo band, with its pivotal-inversion interval, permutation p-value and Abadie's RMSPE-ratio test; an *All units* card fits every unit as if treated and ranks the post-cutoff ATT, with the treated unit's pseudo-p and rank. The inference cards add the HAC interval for the ATT (with the refitting conformal variant as an option) and its event-study regraph, the pre-trend slope test at a chosen significance level, leave-one-donor-out weight drift, jackknife/bootstrap uncertainty bands and the donor layout (great-circle distance and bearing, given latitude/longitude columns); a *Donor similarity* card ranks units by Chronos-2 embeddings of the pre-period or by the deweathered JEPA latent dynamics (which read the named covariates) and can adopt the top N as donors, a *Donor screen* card drops donors by distance and compass sector with each reason and adopts the survivors as the pool, a *Panel preparation* card densifies a ragged panel and can adopt the result as the fit's table, and a *Donut-hole sensitivity* card refits the classic SCM family after excluding every donor inside each radius, charting the ATT against radius with the full table beside it, and a *Trend-sensitivity bounds* card (`honest_did_bounds`) draws the Rambachan–Roth identified set and robust interval across the departure magnitude M, quoting both breakdown magnitudes, and a *Staggered adoption* card (`run_scm_staggered`) fits several treated units each with its own cutoff, optionally admitting not-yet-treated donors, and charts the pooled permutation event study beside the summary. The fit and its bounds are offered to the Report page's Figure panel as `--kind scm` and `--kind honest-did`. |
| **Benchmark** | A synthetic record whose emission trajectory is known (F1–F6), generated ready to normalise, with the generator's dials: the record's start date and sampling frequency (hourly by default), F6 interaction strength and floor clip, the event's start, duration and reduction, the trend, the noise scale and the seed (0 keeps the family's own). Once normalised, *Score the normalisation* (`normet benchmark --evaluate`, with `--shuffle-control`) reports NRMSE, bias, event recovery, weather removed, the linear-fidelity bound and the shuffled-weather null, so a gain can be read against chance. The *World-model benchmark* card below runs the F1–F6 harness with no input table (`normet world-benchmark`): the six synthesised families or F6's interaction sweep, across the coordinate-fixed baselines and the separable latent model, with the best method per group and the long table. |
| **Polar** | The loaded table binned by wind direction and speed: each cell's chosen statistic (mean, median, 95th percentile or maximum) of the chosen value, drawn as a wind rose. The wind columns are found under the names the Qt window searches (case ignored) or made from `u10`/`v10` when the table holds only the components, and the result says so. The view is offered to the Report page's Figure panel as *Polar plot* at the card's own columns and statistic; the panel also draws the wind and pollution roses (`--kind roses`) and the cycle profiles (`--kind cycles`) from the same table. |
| **Assistant** | A conversation over the engine's tools (needs `NORMET_LLM=provider:model`; without it the panel says what to set). |
| **Data Studio** | Two downloads. *Air-quality stations*: find stations in the six UK openair networks, the EEA reporting network (country) or OpenAQ (country and free key), tick the pollutants, then fetch the chosen stations' hourly series and merge each with its own coordinates' meteorology (Open-Meteo ERA5 or Copernicus CDS) into one panel-shaped `date + pollutants + met` table — previewed and openable as the working table. *Station weather*: Open-Meteo meteorology for a station (no key), fetched, written as a CSV and opened as the working table. |
| **Transport** | A multi-receptor footprint inversion (`normet invert-footprints`): one `NAME=path` footprint per line, a wide or long series table whose date/unit/value/region columns are named here, an optional Haversine graph-Laplacian spatial penalty between neighbouring regions, and a bootstrap with its seed. Below it, *Air-mass clusters* groups HYSPLIT back-trajectories (`normet cluster-trajectories`) with Ward linkage over tangent-plane km or the Sirois–Bottenheim angle metric (the optional Rust kernel), an explicit cluster count or the TSV elbow, a shortest-path filter, a site tag, the resampling shape (curve points and vertical weight) and an optional cluster ceiling; the working table's target can be summarised within each group, matched to each path's start by a chosen date column and tolerance. The result charts each cluster's mean path from the receptor to its origin and lists its share, mean distance, inflow direction and mean height. A *HYSPLIT back-trajectories* card checks the ARL/GDAS1 folder for the weeks a receptor window needs, downloads missing GDAS1 weeks, and runs a local `hyts_std` for one or more receptors (one `NAME, lat, lon` per line) at one or several start heights over every step-hour between two dates, recording whichever of the pressure/rainfall/BLH/RH/temperature diagnostics are ticked, and leaves the tdumps for the cards below. A *Trajectory physics* card carries one set of Layer-1 dials — boundary-layer coupling with its factor and floor, the fallback height (switchable off), first-order decay and wet scavenging, and the fixed 0–12/12–36/36–72 h multi-scale horizons — into generation, the feature build, the footprint matrix and the receptor grid alike. Above the clusters, *Trajectory features* (`build_trajectory_features`) turns the same tdump files into one row per receptor time — distance, path length, inflow bearing, along-path weather and per-region residence, with the optional physics columns, a prefix, a shortest-path filter and any number of GeoJSON/Shapefile region files (a single-region file takes its row's name; a multi-region file prefixes its feature names with it); *Receptor grid* maps the endpoints onto a WCWT or WPSCF lat/lon grid matched to a target series, with the cell size and minimum trajectory count. *Footprint matrix* (`build_footprint_matrix`) turns the same tdump endpoints and region files into the time × region weight matrix, applying the shared physics dials, and lists the release times, the named regions and a table preview. *Source inversion* (`invert_source_footprints`) regresses an observed series on that matrix — the ridge penalty (auto, one value or a candidate grid), the non-negative constraint, the moving-block resamples and seed, and an optional sliding window — charts the observed, predicted and background contributions, and lists each region's intensity, interval and transport share with the rolling intensities. The receptor grid and the inversion are offered to the Report page's Figure panel as `--kind receptor-grid` and `--kind footprints`; the receptor step now writes a JSON summary beside its table (spacing, receptor, method, match count) for the print figure, and the map outlines whichever region files the transport card names (only files still on disk are passed). |
| **Network** | A pooled table through the multisite world model: each site's share of normalised variance carried by the shared regional plume; the table's date, unit and value columns are named here when they are not `date`/`ID`/`value`. The *Site embedding diagnostics* card embeds every site's dynamics with Chronos-2 (`normet embed-sites`) and reads how separated they are: the silhouette curve against the number of groups, the PCA/UMAP projection coloured by an optional group column, and the four result files — no grouping is chosen for you. The vectors CSV is offered to the Report page's Figure panel as `--kind embedding`. |
| **Report** | The engine's own HTML report of a run archive (`normet report`), written beside the archive and opened in the browser, with a title and an HTML or Markdown output. A *Figure for print* card re-draws a finished result — the normalised series, a decomposition, an imputation chart, the air-mass clusters, the site embeddings, the Chronos-2 attention attribution, either dependence grid, the synthetic-control fit (posterior bands for the Bayesian backend) or its HonestDiD bounds, the transport source map or footprint inversion, the world-model rollout or separability landscape, the Shapley interaction heatmap (temporal σ or signed mean from a *Matrix* chip), the polar binning, the wind and pollution roses, the cycle profiles of the column the Data page charts, and the record's target series with any interval columns it carries — at a publisher's print size (`normet figure`): Elsevier, Nature, Copernicus or ACS, a width in mm or the guide's column, PDF/PNG/SVG/TIFF, with an optional title (drawn with the panels' titles), a height as well as a width, formulas as chemistry writes them or plain, the raster resolution, a full *Panel letters* row (`--panel-letters`, as the Qt print view letters its panels: a b c, (a) (b) (c), A B C or (A) (B) (C), bold or plain, from any letter), the dialog's legend, line, tick and colour-bar adjustments as *Legend* (where it sits, its columns, text size and frame), *Lines* (width and marker size), *Ticks* (text size and rotation; empty keeps) and *Colour bar* (side, and a pinned width and height) rows, and the cluster summary table. The preflight's findings (a label below the guide's type floor) and the written path appear under the button. An opt-in *Print figure* switch attaches the last laid-out figure to an HTML report (`--extra-image`); only a browser-displayable format (PNG, SVG, JPEG) can ride in the page. |
| **Jobs** | Every job, its state, elapsed time and the tail of its log; cancel from here, and *Save as Script…* writes the history as a bash script (one `normet` call per finished job, in submission order) that re-runs the analysis. |
| **Methods** | The Methods paragraph, written from what the session ran; copy it. |
| **Settings** | Repository, interpreter, job folder, an optional YAML config read by every config-taking job before the page's own settings (which win), and language. |

The assistant answers as it goes: the bridge writes each tool call and each model
turn as an event on the open request, so the column fills in rather than waiting,
and the composer's stop button reaches the running answer.

### Sessions

*Save Session…* (⌘S) writes the table's path, every step's settings and the
result files on screen to a JSON file; *Open Session…* restores them — the table
first, then the settings, then the results that still exist, including the
imputed series, the screening summary and cleaned copy, the lag diagnosis, the
air-mass clusters, the backtest coverage, the generated benchmark, the SCM
series with its inference checks and all-units ATT ranking, the trajectory
feature table and receptor grid, and the print figure — and *Reopen Last
Session* reads the copy the app
keeps after each finished step at `~/.normet/last_native_session.json`, so
closing the window loses nothing. A
session written before a setting existed still opens: a missing key takes its
default. The Qt window's `.normet` joblib is a different format and is not read
here. *Save as Script…* on the Jobs page is the command log: each job's argv
from its `job.json`, oldest first, as a `#!/usr/bin/env bash` script with
`set -euo pipefail`; a finished job is a live `normet` call, a failed or running
one is commented out. *Export Current Result…* (⌘E) copies the file behind the
current page's result to a chosen path, and *Export the Working Table…* copies
the working table as the later steps read it; both are ⌘K actions too.

## Checking the layout and smoke tests

- `Normet --selftest [repo-root]` runs a headless end-to-end check against
  the Python bridge (interpreter, ping, `info`, bundled examples, load,
  inspect, series, jobs, and unknown-method rejection) and exits non-zero on any
  failure.
- `Normet --snapshot <folder> --example my1` renders all 22 panels, each
  as the whole window (sidebar, title bar, panel, status bar), into an offscreen
  borderless `NSWindow` (`cacheDisplay(in:to:)`, 1180×780) so AppKit-backed
  controls, tables, and Swift Charts are captured faithfully, then exits.
  `--appearance light|dark`, `--language en|zh` and `--assistant` (the assistant
  column, 360 wider) choose what is drawn. `--decomposition <result.csv>` draws
  a decomposition on its page, `--result <normalised.csv>` fills the normalise,
  trend, events and rolling pages (with `--open` for the table), `--engine ox`
  (or another method name) shows that Normalise engine's controls,
  `--decompose-method meteorology` draws the Decompose page's attribution and
  group controls, `--session <file.json>` opens a saved session before drawing
  (its table, settings and result files), and
  `--snapshot-size 1180x1900` renders a taller window when a page overflows.
- Shortcuts inside the app: `⌘K` opens the bilingual command palette, `⌘1`–`⌘9`
  jump between core panels, `⌥⌘A` toggles the native assistant inspector,
  `⇧⌘/` opens the shortcut sheet, `⌘P` prints the active window, `⌘S` saves the
  session, `⌘E` exports the current page's result, and dropping a
  CSV/TSV/Excel/Parquet/Feather file onto the window loads it directly.

## The disk image

    tools/build_dmg.sh                      # ~/Applications/Normet.app → dist/Normet-<version>.dmg
    tools/build_dmg.sh --app <path> --out <dmg>

The image holds the app and a link to /Applications, is staged on the boot volume
(hdiutil on an exFAT source copies file by file) and verified before it is
reported: `hdiutil verify`, then the app inside is mounted again, its signature
checked and its executable found. 2.5 GB of bundle become **1.3 GB**. Install by
dragging the app to /Applications; running it from the image works but macOS
re-verifies a 2.5 GB bundle on every launch from a read-only volume.

`dist/Normet-standalone.app` is a **link** to the built app, not a copy: on exFAT
a copy of the environment is 21 GB rather than 2.5 GB, because conda's package
cache is a hardlink farm and exFAT has no hardlinks. The image is the shippable
form; the link keeps the built app reachable from `dist/`.

## A standalone app

    tools/build_app.sh --embed-engine --dest ~/Applications/Normet.app

writes an app that needs nothing else: `Contents/Resources/engine/` carries a copy
of `src/`, the bridge and a whole Python environment (2.5 GB), and
`engine-manifest.json` tells the app it is self-contained. It starts that
interpreter, runs every `normet` job with it, and never looks at a checkout,
`NORMET_REPO` or a conda environment — the first launch on a machine verifies the
bundle (about two minutes for 2.5 GB), later ones connect in ~10 s. `dist/Normet.app`
stays the small app that refers to this checkout, for development.

Measured on this machine: `open -a ~/Applications/Normet.app` with no environment
variables connected to the bundled engine (`python=…/Resources/engine/python/bin/python3`),
and a `normet benchmark` job run from inside it wrote its CSV into its own job folder.

## Building

Development (a checkout with Python):

```bash
native-mac/tools/build_app.sh          # dist/Normet.app
native-mac/tools/test_app.sh           # the Swift tests
```

The app finds the checkout it was built in, so the bridge and `src/` resolve
without configuration; `NORMET_PYTHON` names another interpreter and
`NORMET_REPO` another checkout.

A self-contained `.app` (the engine inside it):

```bash
native-mac/tools/build_app.sh --embed-engine
open "dist/Normet.app"
```

`--embed-engine` copies `src/`, `native-mac/bridge/` and a Python environment
into `Normet.app/Contents/Resources/engine` and writes `engine-manifest.json`;
without it the app refers to the checkout.

A disk image, as the app is handed over (the self-contained app above goes in):

```bash
native-mac/tools/build_dmg.sh     # ~/Applications/Normet.app -> dist/Normet-<version>.dmg
```

stages the app and an `/Applications` link on the boot volume (hdiutil copies
file-by-file from exFAT and would drop the link), writes a compressed UDZO image
named after the app and its `CFBundleShortVersionString` (2.5 GB → 1.4 GB),
verifies the image, then mounts it and checks that the copy inside has a runnable
executable, reporting whether its signature verifies. The app is ad-hoc signed, so
a downloaded image still asks to be allowed once; a Developer ID and notarization
are a separate step.

## Tests

`tools/test_app.sh` runs in seconds and needs no engine: wire models, chart
lookup/reduction, command palette search, launch flags, file-drop filters, and
engine discovery. (It builds into an APFS `--scratch-path` under `$TMPDIR` so
exFAT AppleDouble sidecars never interfere with `codesign`.) The bridge's own
behaviour is covered by `tests/test_native_bridge.py` in the repository's
pytest suite.
