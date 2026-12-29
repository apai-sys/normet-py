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
