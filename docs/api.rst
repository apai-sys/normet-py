API reference
=============

The top-level ``normet`` package re-exports the most commonly used symbols.
The main sub-packages are also documented individually below.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   normet
   normet.pipeline
   normet.analysis
   normet.causal
   normet.model
   normet.foundation
   normet.world_model
   normet.viz
   normet.reporting
   normet.eval
   normet.app
   normet.core
   normet.utils
   normet.io

The four sub-packages below re-export a function under the same name as the
module (``normet.analysis.trend``, ``normet.analysis.normalise``,
``normet.analysis.rolling`` and ``normet.pipeline.do_all``). Recursive
autosummary resolves those attributes to the function, so the names below
are listed explicitly to give the classes and helpers their own pages.

.. autosummary::
   :toctree: _autosummary

   normet.analysis.trend.TrendResult
   normet.analysis.trend.TrendTest
   normet.analysis.trend.TrendSlope
   normet.analysis.trend.TrendBreaks
   normet.analysis.trend.mann_kendall
   normet.analysis.trend.theil_sen
   normet.analysis.trend.detect_trend_breaks
   normet.analysis.normalise.NormaliseConfig
   normet.analysis.normalise.normalise_auto
   normet.analysis.normalise.DMLNormaliseResult
   normet.analysis.normalise.dml_normalise
   normet.analysis.rolling.RollingConfig
   normet.analysis.rolling.window_columns
   normet.pipeline.do_all.SingleConfig
   normet.pipeline.do_all.UncConfig
   normet.pipeline.do_all.do_all_unc

Counterfactual engines
----------------------

Use ``normet.core.engine.resolve_engine`` to select an adapter. Calling
``list_engines()`` lists the canonical names without loading model libraries.

.. code-block:: python

   from normet.core.engine import resolve_engine

   engine = resolve_engine("world_model")
   fit = engine.fit(df, "NO2", covariates=["ws", "temp"], seed=7)
   result = engine.intervene(fit, method="exact", paired=True)
   frame = result.to_normet_frame()

``tree`` uses FLAML by default. Select ``lightgbm`` for the LightGBM backend.
``dml`` and its ``crossfit`` variant defer fitting until intervention so that
each training pass stays inside its own embargoed fold. The original fold
result is available as ``result.metadata["fit"]``. For ``icn`` (also
``chronos``), pass an estimator and an explicit ``ICNDesign`` to ``fit`` to
control the checkpoint, resampling seed, context and direction.

The shared result lives at ``normet.core.engine.CounterfactualResult``.
The historical ``normet.CounterfactualResult`` continues to represent a
Chronos forecast. Engine options are checked before use. Unsupported options
raise ``ConfigError``. To add a local adapter, call
``register_engine(name, factory, aliases=())`` with a zero-argument factory
that implements the ``CounterfactualEngine`` protocol.

In the existing ``normalise`` and ``do_all`` interfaces, the world model's
historical ``fast`` and ``quantized`` aliases select deterministic quadrature.
Use ``method="exact"`` for that operation on the adapter. For joint results
use ``result.to_normet_frame("NO2")`` to extract one species.

For rolling fits, ``refit_per_window=True`` confines training and imputation
to each window. A window with fewer than 20 rows or fewer than
``min_pool_rows`` raises ``ConfigError``. For a pre-intervention SCM fit,
select a regression backend with ``fit_period="pre_cutoff"``. Combining
DML or cross-fitting with a world-model backend raises ``ConfigError``.

Normalisation specifications
----------------------------

The classes in :mod:`normet.core.specs` are also available as attributes
of ``normet``. Pass any of the following keyword arguments to ``do_all``.

* ``schema`` takes a :class:`~normet.core.specs.CausalMetSchema`. Supply
  predictor columns only. The four meteorological roles and transport
  footprints are resampled together by default. Calendar columns, tracers,
  chemical species and unclassified controls stay fixed. To hold some
  weather fixed, set ``variables_resample`` on the schema.
* ``climate_spec`` takes a :class:`~normet.core.specs.ReferenceClimateSpec`.
  The pipeline supports ``record`` and ``static_climatology``. A fixed pool
  uses ``static_pool="resample_df"`` with a separate ``resample_df`` argument,
  a name bound to a single frame in ``resample_pools``, or an inclusive
  ``static_window`` within the record. Use ISO dates or timestamps for
  both endpoints. Offset-aware bounds on a naive record are converted
  to UTC. Window selection is unavailable with cross-fitting or DML.
  For independent per-variable draws, ``pool_names`` binds the separate
  streams in ``resample_pools``. For shifting and dual references see
  `Climate penalties and distributional tails`_. Running a scenario shift
  through this pipeline still raises ``ConfigError``.
* ``engine_spec`` takes a :class:`~normet.core.specs.TreeEngineSpec`,
  :class:`~normet.core.specs.DMLEngineSpec`, :class:`~normet.core.specs.ICNEngineSpec`
  or :class:`~normet.core.specs.WorldModelEngineSpec`. Use
  ``TreeEngineSpec(cross_fit=True)`` for blocked folds without partialling.
  ``ICNEngineSpec()`` selects ICN. A legacy Chronos configuration retains
  its original mode when converted.

.. code-block:: python

   import normet as nm

   roles = nm.CausalMetSchema(
       local_dispersion=("ws", "wd"),
       feedback_prone=("blh", "t2m"),
       dual_mediation=("ws", "t2m"),
       calendar=("hour", "weekday"),
   )
   reference = nm.ReferenceClimateSpec(stratify_by="hour")
   engine = nm.TreeEngineSpec(backend="lightgbm", method="mc", n_samples=100)
   out, model, prepared = nm.do_all(
       df, "NO2", schema=roles, climate_spec=reference,
       engine_spec=engine, split_method="ts", embargo=24,
   )

Each object provides ``to_dict()``, ``from_dict()``, ``to_json()`` and
``from_json()``. :class:`~normet.core.specs.EngineSpec` uses the serialized
``kind`` to reconstruct the variant. Use JSON data for ``model_config`` in
a portable spec. Supply live estimators and pipelines separately at run time.
For tree models, ``n_samples`` sets the Monte Carlo budget. The quadrature
options ``n_strata`` and ``n_anchors`` apply only to ``auto``, ``fast``
and ``quantized``. World-model exact quantiles depend on the fitted
coordinate order and the number of species.

``SingleConfig.to_specs()`` returns ``(schema, climate_spec, engine_spec)``.
Pass the original ``config`` alongside the triple to retain the target,
data bindings, split, preprocessing, sampling and runtime options. An explicit
keyword or a populated config field that disagrees with a specification
raises ``ConfigError``. Keeping the original call without specifications
preserves the legacy override rules.

.. # PR-07

Climate penalties and distributional tails
------------------------------------------

Use one frozen, single-species fit to compare the same evaluation dates
under two joint weather distributions. In the example, the input has daily
NO2 in µg/m³ from 2000 through 2024. The time split reserves the final
block for evaluation. The fitting and calibration blocks must precede
the dates being evaluated.

.. code-block:: python

   from dataclasses import replace

   import normet as nm
   from normet.core.engine import resolve_engine

   engine = resolve_engine("lightgbm")
   fit = engine.fit(
       df, "NO2", covariates=["temp", "ws", "date_unix", "day_julian"],
       split_method="ts", train_fraction=0.6, embargo=7,
       impute="train_median", model_config={"cv_strategy": "blocked", "n_trials": 2},
   )
   climate = nm.ReferenceClimateSpec(
       mode="dual_climate_penalty",
       static_window=("2000-01-01", "2009-12-31"),
       shifting_window_years=5, stratify_by="month",
   )
   penalty = nm.decompose_climate_penalty(
       fit, climate, engine=engine, variables_resample=["temp", "ws"],
       sampling="balanced", seed=17,
   )
   print(penalty.trends, penalty.climate_offset_ratio)

   test = fit.df.loc[fit.df["set"] == "testing"]
   history = fit.df.loc[fit.df["set"] == "training"]
   raw = engine.intervene(
       replace(fit, df=test), variables_resample=["temp", "ws"],
       resample_df=history, method="mc", aggregate=False, n_samples=100, seed=17,
   )
   tails = nm.normalise_distributional_tails(raw, threshold="WHO2021")
   print(tails.df[["mean", "p98", "expected_exceedance_days"]])

The moving pool covers the previous N years and ends immediately before
each evaluation month. The first N years supply history. Dual evaluation
also starts after the fixed window or the last date of the named historical
pool. Bind a named pool with ``resample_pools={"history": historical_df}``
and ``static_pool="history"``. Use ordered unique dates and the same time
zone. If a fit has split labels, only the final testing block is evaluated.
For an unlabelled frame, supply an independently trained model.

``penalty.df`` reports ``emission_static``, ``emission_shifting`` and their
difference ``climate_penalty = emission_shifting - emission_static``.
These are modelled concentration contrasts conditional on the chosen
weather pools. An emissions interpretation requires adequate support
and separation of time and weather effects. The trends use monthly means,
annualised Theil–Sen and OLS slopes, and Newey–West HAC standard errors.
The OLS slope intervals in ``penalty.trends`` and pointwise trend bands
in ``penalty.bands`` use paired circular blocks of monthly residuals
conditional on the fitted model. Block lengths count observed months.
HAC lags retain calendar gaps. The metadata records missing months.
With fewer than three months the trend status is ``unavailable``.
The offset ratio divides the penalty OLS slope by the magnitude of a
declining static OLS slope. A value of one means complete offset.

For ``do_all``, both ``shifting_climatology`` and ``dual_climate_penalty``
use single-fit tree Monte Carlo (``method="auto"`` or ``"mc"``) with a
chronological split. Set ``split_method="ts"`` explicitly in a
``SingleConfig``. The returned ``normalised`` and any residual-paired
columns refer to the moving pool. Dual runs include both levels and the
penalty, with trend diagnostics under ``out.attrs["climate_penalty"]``.

For tails, pass raw draws or an array with axes (weather, time) or
(weather, conditional replicate, time) and ``dates=`` a DatetimeIndex.
For each year or ``period="season"``, each weather trajectory supplies
an empirical distribution over the represented days and conditional
replicates. Point predictions capture only the variation in the supplied
paths. Include conditional replicates for within-weather uncertainty.

* ``mixture_quantile`` inverts the pooled empirical CDF at 50, 90, 95,
  98 and 99 percent, using the first value reaching the requested mass.
* ``wasserstein_barycenter`` sorts each path's samples before averaging
  equal ranks. Exceedances use that same barycenter distribution.
* ``pot_gpd`` fits excesses strictly above the calibration quantile
  (default 0.90) through ``calibration_end`` (an inclusive ISO date),
  skips the next day and estimates the held-out periods' tail masses.
  This requires at least 20 calibration excesses, at least three distinct
  excesses, and more than 1% tail mass in every evaluation period.
  For example, use ``tail_method="pot_gpd", calibration_end="2018-12-30"``
  on the draw bank above to evaluate 2019 onwards.

The `WHO 2021 guidelines, Table 3.26 <https://iris.who.int/handle/10665/345329>`_
supply short-term levels. Daily means in µg/m³ use 15 for PM2.5, 45 for
PM10, 25 for NO2 and 40 for SO2. CO uses 4 mg/m³. O3 requires daily
maximum eight-hour means in µg/m³ and uses 100. Provide those daily
metrics or complete 24-hour days for the daily-mean pollutants. Numeric
thresholds use the input units. Expected days equal the probability of
strict exceedance times the number of represented days. Counts describe
the model distribution and do not establish regulatory compliance.

Pass the two results to ``normet.core.epistemic.extract_diagnostic_signals``
as ``climate_penalty=`` and ``distributional_tails=``. Passing a pipeline
frame also reads its attached diagnostics. The audit reports
``W_CLIMATE_PENALTY_DOMINANT`` when the positive penalty at least matches
the static trend magnitude and ``W_TAIL_MEAN_DIVERGENCE`` when the mean
and P98 slopes have opposite signs. Seasonal trends compare like seasons.
These warnings describe the estimates and do not test significance.
