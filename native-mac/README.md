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
- `NormetNative/` — a SwiftPM executable (Swift 6, macOS 14.4). `BridgeClient`
  (an actor) launches the daemon and routes each reply to the request with the
  same id; `AppModel` holds the connection, the table, the job and the result;
  each panel decodes what it needs and draws it with Swift Charts.
  `NormetNative/Tests` pins the wire vocabulary and the chart's drawing
  reduction — the logic a silent change would break without a build failure.

## Panels

The sidebar lists them in the order of the analysis, with the open table and
Settings pinned at its foot. The layout, colours and controls follow the sibling
macOS apps (`Theme.swift` and `Components.swift`), in light and dark, English and
Chinese.

| Panel | What it does |
|---|---|
| **Overview** | Where to start: open a table or a bundled example, what is loaded, and the next step. |
| **Data** | Open a CSV/Excel/Parquet table or a bundled example; rows, span, each column's role, missing values and range; the engine's own reading of the table. |
| **Model** | Trains the model (`normet train`), and only that. Target, covariates and the time variables (`date_unix`, `day_julian`, `weekday`, `hour`, ticked one by one, all by default); the backend with its parameters — LightGBM: search trials, CV folds, boosting rounds, early stopping, learning-rate and leaf ranges, random or blocked folds; FLAML: search trials, learners, metric, validation — and the data split, training share and seed. The defaults are the library's. The saved model is shown with its held-out R², RMSE, bias and row count. |
| **Normalise** | Monte Carlo over the trained model (`normet normalise`) or Double-ML (`normet do-all --normalise-method dml`, which fits its own models with the Model page's settings). Choose the variables to resample (every predictor but the calendar by default), what to draw them from (this table, or a dataset of your own with a column for each) and the number of draws. Below, the normalised series against the observed one and the engine's reading of it. |
| **Decompose** | Emission or meteorology decomposition of the target (it fits its own model on the table, with the Model page's settings), with its components charted. An emission decomposition needs at least one time variable. |
| **Trend** | Mann–Kendall and the Theil–Sen slope of one result column, with its 95 % interval per year (moving-block bootstrap when the residuals are autocorrelated). |
| **Events** | Anomalous-episode detection on the normalised series. |
| **World model** | The separable latent model (`normet world-model`): fit, normalise, and the separability certificate. |
| **Rolling** | The run's model over 14-day windows every 7 days, each resampled from its own period, charted as the mean of the windows covering each time step. |
| **PDP** | Partial dependence of the run's model on the covariates, one chart a variable on a shared y axis. |
| **Uncertainty** | The estimate's spread split into resampling, model form and their interaction. |
| **Synthetic control** | A pooled panel: treated unit and cutoff, `normet scm` (ASCM), observed against synthetic charted after it runs. |
| **Benchmark** | A synthetic record whose emission trajectory is known (F1–F6), generated ready to normalise and score. |
| **Polar** | The loaded table binned by wind direction and speed: each cell's mean of the chosen value, drawn as a wind rose. |
| **Assistant** | A conversation over the engine's tools (needs `NORMET_LLM=provider:model`; without it the panel says what to set). |
| **Data Studio** | Open-Meteo meteorology for a station (no key): fetched, written as a CSV and opened as the working table. |
| **Transport** | A multi-receptor footprint inversion (`normet invert-footprints`): one `NAME=path` footprint per line and a wide series table, read back as the engine's own summary. |
| **Network** | A pooled table through the multisite world model: each site's share of normalised variance carried by the shared regional plume. |
| **Report** | The engine's own HTML report of a run archive (`normet report`), written beside the archive and opened in the browser. |
| **Jobs** | Every job, its state, elapsed time and the tail of its log; cancel from here. |
| **Methods** | The Methods paragraph, written from what the session ran; copy it. |
| **Settings** | Repository, interpreter, job folder, language. |

The assistant answers as it goes: the bridge writes each tool call and each model
turn as an event on the open request, so the column fills in rather than waiting,
and the composer's stop button reaches the running answer.

## Checking the layout and smoke tests

- `NormetNative --selftest [repo-root]` runs a headless end-to-end check against
  the Python bridge (interpreter, ping, `info`, bundled examples, load,
  inspect, series, jobs, and unknown-method rejection) and exits non-zero on any
  failure.
- `NormetNative --snapshot <folder> --example my1` renders all 22 panels, each
  as the whole window (sidebar, title bar, panel, status bar), into an offscreen
  borderless `NSWindow` (`cacheDisplay(in:to:)`, 1180×780) so AppKit-backed
  controls, tables, and Swift Charts are captured faithfully, then exits.
  `--appearance light|dark`, `--language en|zh` and `--assistant` (the assistant
  column, 360 wider) choose what is drawn.
- Shortcuts inside the app: `⌘K` opens the bilingual command palette, `⌘1`–`⌘9`
  jump between core panels, `⌥⌘A` toggles the native assistant inspector,
  `⇧⌘/` opens the shortcut sheet, `⌘P` prints the active window, and dropping
  a CSV/TSV/Excel/Parquet/Feather file onto the window loads it directly.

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
