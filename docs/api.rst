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

Atmospheric observations
------------------------

:class:`normet.core.dataset.AtmosphericDataset` is also available as
``normet.AtmosphericDataset`` and ``normet.core.AtmosphericDataset``. The keys
of ``species_units`` select the concentration columns. Use ``ug_m3``, ``ppb``
or ``mol_m3`` for each. Supply ``schema`` for expert roles or let the frame
constructor infer roles from ``met_cols``.

.. code-block:: python

   import normet as nm

   data = nm.AtmosphericDataset.from_normet_df(
       nm.datasets.load_my1(), site="MY1", species_units={"NO2": "ug_m3"},
       met_cols=["ws", "wd", "temp", "atmos_pres"],
   )
   january = data.slice_time("2020-01-01", "2020-02-01")
   frame = january.to_site_frame("MY1")
   no2_mol_m3 = january.to_molar("NO2")

Use ``from_panel_df`` for long tables. Provide datetimes or ISO 8601 strings
in strictly increasing order at each site. Naive timestamps denote UTC.
For local times, include the offset for each repeated hour. Missing cells
remain NaN on the union of timestamps. ``slice_time(start, end)`` includes
the start and excludes the end. ``select_sites(["B", "A"])`` preserves the
requested order. Pass ``site_meta`` indexed by site, with ``lat``, ``lon``,
``elevation_m`` and ``site_type``. Use ``footprint_cols`` for source regions
and ``vertical_cols`` for column observations.

Calling ``to_molar()`` converts the entire dataset. Built-in molar masses
cover O3, NO2, NO, CO, SO2, NO3, HNO3, NH3, NH4 and SO4. For other mass
concentrations supply ``molar_masses`` in g/mol keyed by species. For ppb
mole fractions, pass
``temperature_k`` and ``pressure_pa`` as scalars, arrays matching the time
and site axes, or met column names in those units. The conversion uses
the ideal gas law. The optional ``to_xarray()`` and ``from_xarray()`` bridge
stores UTC times as datetime64 with a UTC attribute.

.. # PR-06

Aerosol feedback and partial identification
-------------------------------------------

When aerosol loading suppresses radiation or mixing, adjusting for observed
surface weather can remove part of the emissions signal. Use
:func:`~normet.analysis.feedback.audit_aerosol_feedback` with a single-site
record and a defensible set of synoptic instruments. Name inference is
available, but cannot verify the physical origin of a column or rule out
direct effects of upper-air conditions on the pollutant.

.. code-block:: python

   import normet as nm

   roles = nm.CausalMetSchema(
       exogenous_synoptic=("z850", "u500"),
       feedback_prone=("blh",),
   )
   audit = nm.audit_aerosol_feedback(df, "PM25", schema=roles, embargo=24)
   print(audit.tests, audit.folds)
   iv = nm.normalise_exogenous_iv(
       df, "PM25", schema=roles, mode="2sls", embargo=24,
   )
   if iv.point_identified:
       print(iv.df[["standard", "normalised", "delta_feedback"]].dropna())

:class:`~normet.analysis.feedback.AerosolFeedbackAudit` retains the
forward projections and residuals. Each fold trains only on earlier
timestamps, leaving an optional gap in rows. The predictors are the
named instruments and clock harmonics. Positive clear-sky radiation
(``ssrdc``) defines daylight when included. Otherwise use local time
for the 06:00–18:00 window. Radiation tests require positive daytime
measurements. Boundary layer height has separate day and night tests.
Absolute Newey–West t statistics of 1.96 and 3 flag moderate and high
association. These tests cannot determine the causal direction.

:func:`~normet.analysis.feedback.normalise_exogenous_iv` uses the
``exogenous_iv`` engine. Both paths adjust the same observations by
subtracting the fitted response to feedback-prone weather relative to
its mean in the first training period. Other schema roles are outside
this intervention. Stage two starts after the first projection holdout
and uses only earlier out-of-fold rows. The ``2sls`` mode instruments
observed weather with these projections. The ``control_function`` mode
holds first-stage residuals fixed during the adjustment.

In :class:`~normet.analysis.feedback.ExogenousIVResult`, ``delta_feedback``
equals IV-adjusted minus ordinary adjusted concentration. The feedback
share divides its mean absolute magnitude by mean absolute observed
concentration on the same dates. Interpretation assumes a stable linear
response, instrument exogeneity and exclusion. The minimum training-fold
partial F tests the weakest weather contrast after accounting for the
clock. F below 10 or a minimum pooled out-of-fold R² below 0.15 sets
``weak_iv_warning``. The IV path and its difference stay missing.
The ordinary series remains available. A successful Autopilot challenger
does not change the primary series or clear its severe collider warning.

The audit preserves the association rating in ``collider_severity`` even
when ``severity`` is ``weak_iv``. A window without enough paired data
reports its reason. To screen custom columns, pass ``schema=roles`` to
``diagnose_normalisation`` or ``feedback_schema=roles`` to ``AutopilotConfig``.
Autopilot compares daily trends over shared timestamps and keeps each
route's original slope in ``arbitration["full_record_estimates"]`` when
the IV comparison succeeds.

Use :func:`~normet.analysis.feedback.partial_identification_bounds` with
finite, date-aligned series in concentration units. Supply a baseline,
a Trap 1 mediation contrast and a Trap 3 feedback contrast. For weak
instruments the latter must come from a separately justified sensitivity
scenario. Each path adds the two contrasts weighted by constant parameters
``gamma_med`` and ``gamma_fb``, each ranging from zero to one by default.
:class:`~normet.analysis.feedback.PartialIdBoundsResult` gives the pointwise
envelope and the extreme annual OLS slopes across the four parameter
corners. These are sensitivity bounds conditional on the specified ranges.
They do not quantify sampling uncertainty.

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

.. # PR-08

Sparse emission steps under fixed weather
-----------------------------------------

Use :class:`~normet.world_model.shock_ssm.ShockSSMWorldModel` on one
regularly spaced series with strictly increasing dates, finite weather
and a positive target. For example, with hourly data, train on the
first 28 days, skip one day and estimate changes without specifying
an intervention date.

.. code-block:: python

   import normet as nm
   from normet.core.engine import resolve_engine

   config = nm.ShockSSMConfig(train_size=28 * 24, embargo=24, seed=17)
   engine = resolve_engine("shock_ssm")
   fit = engine.fit(df, "NO2", covariates=["ws", "temp"], config=config)
   result = engine.intervene(fit, method="exact", paired=True)
   print(result.df[["observed", "normalised", "paired"]])
   print(result.metadata["events"])

   # Repeat the retrospective inversion as of an earlier reporting date.
   earlier = fit.model.normalise(df.iloc[:35 * 24])
   print(earlier.events, earlier.metadata["retrospective_as_of"])

The native result exposes the two time scales separately.

* **Forward estimates** in ``df`` use observations up to and including
  the row's timestamp. Estimates are missing during training and the
  embargo. Each subsequent state comes from the endpoint of a trailing
  window of up to 96 observations. These are contemporaneous estimates
  and require the current outcome. They are unsuitable as forecasts.
* **Retrospective estimates** in ``states`` and ``events`` use the entire
  supplied record through the reporting date. They can change when
  more observations arrive. Pass a prefix including the original
  training data for historical reporting. The adapter returns both
  tables in ``metadata``.

By default the training block spans 14 days or 60 rows, whichever
is longer. A contiguous ``training`` then ``testing`` split in ``set``
also works. Set ``train_size`` explicitly for shorter records.
The initial block alone supplies spline knots, robust first-difference
weather and calendar coefficients, AR(1) persistence, innovations
and the default joint weather pool. At least 180 days of training
enable annual modulation of weather slopes by calendar month.
Time features come from timestamps. All weather columns move together.
Use ``resample_df`` for a different fixed joint distribution. Dated
reference rows must precede evaluation and end by the training cutoff.
If the pool has a ``set`` column, every row must be labelled ``training``.
Undated scenario rows are treated as externally fixed.

The model alternates weather fitting with banded ADMM two or three
times. The objective adds ``lambda_2`` times the squared second
differences of trend and ``lambda_1`` times the absolute first
differences of shock to half the residual sum of squares. The initial
shock level is zero. Training-block extended BIC selects unset
penalties using a spectral approximation to the trend's effective
degrees of freedom and a penalty for the number of possible breakpoint sets.

``normalised`` averages over every reference row and empirical innovation
on the concentration scale, conditional on the lagged residual.
``factual`` uses observed weather. ``paired`` carries the actual residual
through the same reference pool. The log link permits exact averaging
by factoring the two empirical means. With ``transform="identity"``,
changes are additive and the target may include zeros.

The event table reports inclusive start and end times. A final plateau
is right-censored. Steps must exceed three robust training residual
scales and a numerical tolerance, with at least three observations on
either side. A local linear refit removes TV shrinkage. For a return
to baseline within one training-block length it uses both flanks.
``amplitude``, ``ci_low`` and ``ci_high`` are in latent units. For the log
link, ``relative_change`` and its bounds are fractional changes.
For the 95% intervals, each circular moving-block draw of training
residuals supplies both a synthetic training prefix and the noise in
each event window. The calendar and weather coefficients are re-estimated
on that prefix. The intervals condition on the knots, penalties, state
paths and selected boundaries, so they exclude uncertainty in detection
and timing. Only intervals excluding zero are reported.
Interpret these as modelled concentration changes. Attributing them
to emissions requires stable weather responses and adequate support.
