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
  streams in ``resample_pools``. The shifting, dual and scenario modes
  can be saved and validated. Requesting their execution raises ``ConfigError``.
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
