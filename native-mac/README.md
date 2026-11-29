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

| Panel | What it does |
|---|---|
| **Data** | Open a CSV/Excel/Parquet table or a bundled example; rows, span, each column's role, missing values and range; the engine's own reading of the table. |
| **Model** | Target, covariates, backend (`lightgbm`/`flaml`), the draw count, the de-weathering engine; trains and normalises in one job. |
| **Normalise** | The normalised series against the observed one, native chart, and the engine's readings (means overall and by year/month, the meteorological part). |
| **Decompose** | Emission or meteorology decomposition of the normalised series, with its components charted. |
| **Trend** | Mann–Kendall, Theil–Sen and the moving-block bootstrap interval of one result column. |
| **Events** | Anomalous-episode detection on the normalised series. |
| **World model** | The separable latent model (`normet world-model`): fit, de-weather, and the separability certificate. |
| **Jobs** | Every job, its state, elapsed time and the tail of its log; cancel from here. |
| **Methods** | The Methods paragraph, written from what the session ran; copy it. |
| **Settings** | Repository, interpreter, job folder, language. |

## Building

Development (a checkout with Python):

```bash
cd native-mac/NormetNative
swift build -c release
swift test
open .build/debug/NormetNative.app   # or run .build/debug/NormetNative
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

## Tests

`swift test` runs in seconds and needs no engine: the wire models, the
chart-point reduction and the launch-option logic. The bridge's own behaviour is
covered by `tests/test_native_bridge.py` in the repository's pytest suite.
