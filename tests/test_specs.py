"""Portable specification contracts and fixed-seed pipeline oracles."""

from __future__ import annotations

import json
from dataclasses import fields, replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

import normet as nm
from normet.core import specs
from normet.core.exceptions import ConfigError
from normet.core.specs import (
    CausalMetSchema,
    DMLEngineSpec,
    EngineSpec,
    ICNEngineSpec,
    ReferenceClimateSpec,
    TreeEngineSpec,
    WorldModelEngineSpec,
)
from normet.pipeline.do_all import SingleConfig

WINDOW = ("2024-01-01", "2024-01-07T23:00:00")
WEATHER = ["ws", "temp"]
LGB = dict(
    n_trials=1, cv_folds=2, nrounds=8, deterministic=True, cv_strategy="blocked", cv_embargo=2
)


@pytest.fixture
def record() -> pd.DataFrame:
    rng = np.random.default_rng(199)
    t = np.arange(480)
    ws = rng.uniform(1, 6, t.size)
    temp = rng.normal(12, 3, t.size)
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=t.size, freq="h"),
            "NO2": 18 + 0.01 * t - 1.4 * ws + 0.2 * temp + rng.normal(size=t.size),
            "ws": ws,
            "temp": temp,
        }
    )


def test_public_exports_and_legacy_field_order() -> None:
    for name in specs.__all__:
        assert getattr(nm, name) is getattr(nm.core, name) is getattr(specs, name)
    expected = """
        target backend covariates variables_resample split_method train_fraction model_config
        n_samples aggregate seed n_cores resample_df memory_save verbose log_transform
        back_transform smearing_factor paired paired_floor return_quantiles return_mc_se
        stratify_by conditional_k conditional_on resample_pools sampling block_hours cache
        impute max_gap embargo cross_fit cv_folds chronos_mode normalise_method control_variates
        block_mode dml_cutoff_days dml_n_harmonics method n_strata n_anchors
    """
    assert [f.name for f in fields(SingleConfig)] == expected.split()
    assert SingleConfig("NO2", "lightgbm", WEATHER).target_cols == ["NO2"]
    assert SingleConfig(backend="tree").to_specs()[2].backend == "flaml"
    with pytest.raises(ConfigError, match="stratify_by"):
        SingleConfig(backend="world_model", stratify_by="month").to_specs()


def test_inference_preserves_order_and_dual_roles() -> None:
    cols = [
        "temp",
        "wd",
        "z500",
        "u_850hPa",
        "ssrdc",
        "ssrd",
        "BLH",
        "t2m",
        "ws",
        "RH",
        "tp",
        "CO",
        "BC",
        "NOx",
        "Rn222",
        "NO2",
        "O3",
        "fp_north",
        "traj_w",
        "hour",
        "month_cos",
        "other",
    ]
    schema = CausalMetSchema.infer_from_columns(pd.Index(cols))
    assert schema.inferred and schema.covariates == tuple(cols)
    assert schema.exogenous_synoptic == ("z500", "u_850hPa", "ssrdc")
    assert schema.local_dispersion == ("wd", "ws")
    assert schema.feedback_prone == ("temp", "ssrd", "BLH", "t2m")
    assert schema.dual_mediation == ("temp", "t2m", "ws", "RH", "tp")
    assert schema.conservative_tracers == ("CO", "BC", "NOx", "Rn222")
    assert schema.chemical_family == ("NO2", "O3")
    assert schema.transport_footprints == ("fp_north", "traj_w")
    assert schema.calendar == ("hour", "month_cos")
    assert schema.weather == (*cols[:11], "fp_north", "traj_w")
    assert CausalMetSchema.from_json(schema.to_json()) == schema
    assert not CausalMetSchema(local_dispersion=("ws",), dual_mediation=("ws",)).inferred


@pytest.mark.parametrize(
    "bad",
    [
        dict(exogenous_synoptic=["x"], feedback_prone=["x"]),
        dict(exogenous_synoptic=["x"], dual_mediation=["x"]),
        dict(local_dispersion=["x"], feedback_prone=["x"]),
        dict(chemical_family=["x"], conservative_tracers=["x"]),
        dict(transport_footprints=["x"], calendar=["x"]),
        dict(dual_mediation=["x"], calendar=["x"]),
        dict(local_dispersion=["ws", "ws"]),
        dict(calendar="hour"),
        dict(calendar=[""]),
        dict(calendar=[" hour"]),
        dict(calendar=[1]),
        dict(inferred="true"),
        dict(calendar=["hour"], variables_resample=["hour"]),
        dict(chemical_family=["O3"], variables_resample=["O3"]),
        dict(conservative_tracers=["CO"], variables_resample=["CO"]),
        dict(local_dispersion=["ws"], covariates=["temp"]),
        dict(local_dispersion=["ws"], variables_resample=["temp"]),
    ],
)
def test_role_conflicts(bad: dict[str, Any]) -> None:
    with pytest.raises(ConfigError):
        CausalMetSchema(**bad)


@pytest.mark.parametrize(
    "spec",
    [
        CausalMetSchema(feedback_prone=("blh",), calendar=("hour",)),
        ReferenceClimateSpec(stratify_by="month", conditional_k=4),
        ReferenceClimateSpec(mode="static_climatology", static_window=WINDOW),
        ReferenceClimateSpec(mode="shifting_climatology", shifting_window_years=2),
        ReferenceClimateSpec(
            mode="dual_climate_penalty", static_pool="historical", shifting_window_years=3
        ),
        ReferenceClimateSpec(mode="scenario_shift", scenario_shifts={"t2m": 2.2, "ws": -1}),
        TreeEngineSpec(
            backend="lightgbm", method="mc", return_quantiles=(0.1, 0.9), model_config=LGB
        ),
        TreeEngineSpec(cross_fit=True, cv_folds=3, embargo=4, paired="ratio"),
        DMLEngineSpec(cv_folds=4, dml_cutoff_days=45, dml_n_harmonics=8),
        ICNEngineSpec(model_config={"icn_design": {"block_h": 24}}, n_samples=4),
        WorldModelEngineSpec(cross_fit=True, method="mc", seed=0, paired=False),
    ],
)
def test_json_round_trip(spec: Any) -> None:
    assert json.loads(spec.to_json()) == spec.to_dict()
    assert type(spec).from_dict(spec.to_dict()) == spec
    assert type(spec).from_json(spec.to_json()) == spec
    if isinstance(spec, EngineSpec):
        assert EngineSpec.from_json(spec.to_json()) == spec


@pytest.mark.parametrize(
    "bad",
    [
        dict(mode="unknown"),
        dict(static_pool="obs"),
        dict(shifting_window_years=1),
        dict(mode="static_climatology"),
        dict(mode="static_climatology", static_pool=" "),
        dict(mode="static_climatology", static_pool="obs", static_window=WINDOW),
        dict(mode="static_climatology", static_window=WINDOW[::-1]),
        dict(mode="static_climatology", static_window=("2024-01-01", "2024-02-01T00:00Z")),
        dict(mode="static_climatology", static_window=("2024-01-01", "2024-02-01Z")),
        dict(mode="static_climatology", static_window=["not-a-date", "2022-01-01"]),
        dict(mode="static_climatology", static_window=["2022-01-01"]),
        dict(mode="shifting_climatology", shifting_window_years=True),
        dict(mode="shifting_climatology", shifting_window_years=0),
        dict(mode="shifting_climatology", shifting_window_years=1.5),
        dict(mode="dual_climate_penalty", static_pool="obs"),
        dict(mode="dual_climate_penalty", shifting_window_years=5),
        dict(mode="scenario_shift"),
        dict(mode="scenario_shift", scenario_shifts={}),
        dict(mode="scenario_shift", scenario_shifts={"": 1}),
        dict(mode="scenario_shift", scenario_shifts={"x": float("inf")}),
        dict(mode="scenario_shift", scenario_shifts={"x": True}),
        dict(scenario_shifts={"x": 0}),
        dict(conditional_k=-1),
        dict(conditional_k=True),
        dict(stratify_by=[]),
        dict(stratify_by=["hour", "hour"]),
    ],
)
def test_climate_invalid_combinations(bad: dict[str, Any]) -> None:
    with pytest.raises(ConfigError):
        ReferenceClimateSpec(**bad)


@pytest.mark.parametrize(
    "factory, bad",
    [
        (TreeEngineSpec, dict(backend="chronos")),
        (TreeEngineSpec, dict(cross_fit=1)),
        (TreeEngineSpec, dict(n_samples=True)),
        (TreeEngineSpec, dict(n_anchors=-1)),
        (TreeEngineSpec, dict(n_strata=1)),
        (TreeEngineSpec, dict(cv_folds=3)),
        (TreeEngineSpec, dict(log_transform=1)),
        (TreeEngineSpec, dict(method="invalid")),
        (TreeEngineSpec, dict(seed=-1)),
        (TreeEngineSpec, dict(return_quantiles=[0.1, 0.1001])),
        (TreeEngineSpec, dict(return_quantiles=[float("nan")])),
        (TreeEngineSpec, dict(model_config={1: "two"})),
        (DMLEngineSpec, dict(embargo=-1)),
        (DMLEngineSpec, dict(dml_cutoff_days=0)),
        (DMLEngineSpec, dict(cv_folds=1)),
        (DMLEngineSpec, dict(dml_n_harmonics=-1)),
        (ICNEngineSpec, dict(chronos_mode="deweather", paired=True)),
        (ICNEngineSpec, dict(model_config={"method": "deweather"})),
        (WorldModelEngineSpec, dict(paired="ratio")),
        (WorldModelEngineSpec, dict(method="exact", model_config={"backend": "torch"})),
        (WorldModelEngineSpec, dict(method="mc", n_samples=1)),
        (TreeEngineSpec, dict(method="exact", return_quantiles=[0.5])),
        (TreeEngineSpec, dict(method="mc", n_anchors=2)),
        (TreeEngineSpec, dict(method="exact", n_samples=10)),
    ],
)
def test_invalid_engine(factory: type[EngineSpec], bad: dict[str, Any]) -> None:
    with pytest.raises(ConfigError):
        factory(**bad)


@pytest.mark.parametrize(
    "raw",
    [
        "[1]",
        "no json",
        "{}",
        '{"kind":"dml","cross_fit":true}',
        '{"kind":"tree","kind":"icn"}',
        '{"kind":"world_model","unknown":1}',
        '{"kind":"tree","model_config":{"a":NaN}}',
    ],
)
def test_json_is_strict(raw: str) -> None:
    with pytest.raises(ConfigError):
        EngineSpec.from_json(raw)


def test_wrong_engine_kind() -> None:
    with pytest.raises(ConfigError):
        ICNEngineSpec.from_json(TreeEngineSpec().to_json())


def test_legacy_chronos_mode_and_schema_order() -> None:
    cfg = SingleConfig(backend="chronos", covariates=["custom", "ws"])
    schema, _, engine = cfg.to_specs()
    assert schema.inferred and schema.variables_resample == ("custom", "ws")
    assert isinstance(engine, ICNEngineSpec) and engine.chronos_mode == "deweather"
    assert replace(cfg, model_config={"method": "icn"}).to_specs()[2].chronos_mode == "icn"
    assert cfg.n_samples is None and cfg.variables_resample is None
    for old_alias in ("chronos-2", "chronos-3"):
        with pytest.raises(ConfigError, match="Invalid ICN backend"):
            ICNEngineSpec(backend=old_alias)


@pytest.mark.parametrize("route", ["tree", "crossfit", "dml", "world_model"])
def test_legacy_numerical_equivalence(record: pd.DataFrame, route: str) -> None:
    world = route == "world_model"
    if not world:
        pytest.importorskip("lightgbm")
    cfg = SingleConfig(
        target="NO2",
        backend="world_model" if world else "lightgbm",
        covariates=["temp", "hour", "ws"],
        variables_resample=WEATHER,
        seed=33,
        n_cores=None if world else 1,
        method="mc",
        n_samples=5,
        model_config=None if world else LGB,
        paired=False,
        normalise_method="dml" if route == "dml" else "standard",
        cross_fit=route == "crossfit",
        cv_folds=3 if route in ("crossfit", "dml") else 5,
        embargo=3 if not world else None,
        split_method="ts" if route in ("tree", "dml") else "random",
        stratify_by="hour" if route == "tree" else None,
    )
    schema, climate, engine = cfg.to_specs()
    assert schema.covariates == ("temp", "hour", "ws")
    assert schema.variables_resample == tuple(WEATHER)
    expected, _, prep = nm.do_all(record, config=cfg)
    actual, _, actual_prep = nm.do_all(
        record, config=cfg, schema=schema, climate_spec=climate, engine_spec=engine
    )
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    pd.testing.assert_frame_equal(actual_prep, prep, check_exact=True)
    assert actual.attrs == expected.attrs
    assert cfg.variables_resample == WEATHER and cfg.covariates == ["temp", "hour", "ws"]


@pytest.mark.parametrize("source", ["window", "offset_window", "resample_df", "named"])
def test_direct_specs_and_fixed_pool(record: pd.DataFrame, source: str) -> None:
    pool = record.iloc[:168]
    engine = WorldModelEngineSpec(method="mc", n_samples=7, seed=42)
    schema = CausalMetSchema(local_dispersion=("ws",), feedback_prone=("temp",))
    cfg = SingleConfig(
        target="NO2",
        backend="world_model",
        covariates=WEATHER,
        method="mc",
        n_samples=7,
        seed=42,
        resample_df=pool,
    )
    expected, _, _ = nm.do_all(record, config=cfg)
    options: dict[str, Any] = {}
    if source == "window":
        climate = ReferenceClimateSpec(mode="static_climatology", static_window=WINDOW)
    elif source == "offset_window":
        climate = ReferenceClimateSpec(
            mode="static_climatology",
            static_window=("2024-01-01T03:00+03:00", "2024-01-08T02:00+03:00"),
        )
    elif source == "resample_df":
        _, climate, _ = cfg.to_specs()
        assert climate.static_pool == "resample_df"
        options["resample_df"] = pool
    else:
        climate = ReferenceClimateSpec(mode="static_climatology", static_pool="historic")
        options["resample_pools"] = {"historic": pool}
    result, _, _ = nm.do_all(
        record, "NO2", schema=schema, climate_spec=climate, engine_spec=engine, **options
    )
    pd.testing.assert_frame_equal(result, expected, check_exact=True)


class _Weather:
    def forecast(
        self,
        target_history: np.ndarray,
        past: pd.DataFrame,
        future_met: pd.DataFrame,
        cols: list[str],
        target: str,
    ) -> np.ndarray:
        return np.nanmean(target_history) - 0.7 * future_met.ws.to_numpy(dtype=float)


def test_direct_icn_is_offline_and_paired_flag_is_respected(record: pd.DataFrame) -> None:
    settings = dict(
        pipeline=_Weather(), device="cpu", context_length=96, block_h=24, stride=24, min_context=48
    )
    result, _, _ = nm.do_all(
        record,
        "NO2",
        schema=CausalMetSchema.infer_from_columns(WEATHER),
        engine_spec=ICNEngineSpec(paired=False, seed=42, n_samples=3),
        model_config=settings,
    )
    expected, _, _ = nm.do_all(
        record,
        "NO2",
        covariates=WEATHER,
        backend="chronos",
        chronos_mode="icn",
        seed=42,
        n_samples=3,
        model_config=settings,
        paired=False,
    )
    assert "paired" not in result and result.normalised.notna().any()
    pd.testing.assert_frame_equal(result, expected, check_exact=True)
    cfg = SingleConfig(
        "NO2",
        "chronos",
        WEATHER,
        chronos_mode="icn",
        model_config=settings,
        n_samples=3,
        seed=42,
        paired=False,
    )
    roles, climate, engine = cfg.to_specs()
    assert engine.model_config and "pipeline" not in engine.model_config
    restored = EngineSpec.from_json(engine.to_json())
    replay, _, _ = nm.do_all(
        record, config=cfg, schema=roles, climate_spec=climate, engine_spec=restored
    )
    pd.testing.assert_frame_equal(replay, expected, check_exact=True)


@pytest.mark.parametrize(
    "options, match",
    [
        (dict(schema="ws"), "schema"),
        (dict(climate_spec={}), "climate_spec"),
        (dict(engine_spec="tree"), "engine_spec"),
        (dict(schema=CausalMetSchema(local_dispersion=("ws",))), "covariates"),
        (
            dict(schema=CausalMetSchema.infer_from_columns(WEATHER), variables_resample=["ws"]),
            "variables_resample",
        ),
        (dict(engine_spec=WorldModelEngineSpec(), backend="flaml"), "backend"),
        (
            dict(engine_spec=WorldModelEngineSpec(), config=SingleConfig(backend="lightgbm")),
            "backend",
        ),
        (dict(engine_spec=TreeEngineSpec(seed=0), seed=42), "seed"),
        (dict(engine_spec=TreeEngineSpec(), n_samples=True), "n_samples"),
        (dict(engine_spec=WorldModelEngineSpec(), n_strata=160), "n_strata"),
        (
            dict(climate_spec=ReferenceClimateSpec(stratify_by="hour"), conditional_on={"hour": 1}),
            "stratify_by",
        ),
        (dict(engine_spec=TreeEngineSpec(), normalise_method="dml"), "normalise_method"),
        (dict(engine_spec=DMLEngineSpec(), cross_fit=True), "cross_fit"),
        (dict(engine_spec=DMLEngineSpec(cv_folds=3), cv_folds=4), "cv_folds"),
        (dict(engine_spec=ICNEngineSpec(), chronos_mode="deweather"), "chronos_mode"),
        (dict(engine_spec=ICNEngineSpec(), method="mc"), "method"),
        (dict(engine_spec=ICNEngineSpec(), method="auto"), "method"),
        (dict(engine_spec=TreeEngineSpec(), dml_cutoff_days=30.0), "dml_cutoff_days"),
        (dict(engine_spec=ICNEngineSpec(), model_config={"typo": 2}), "typo"),
        (dict(engine_spec=ICNEngineSpec(), model_config={"icn_design": {"bad": 1}}), "bad"),
        (dict(engine_spec=ICNEngineSpec(), model_config={"head": "nan"}), "head"),
        (
            dict(
                engine_spec=ICNEngineSpec(n_samples=5),
                model_config={"icn_design": {"n_resamples": 2}},
            ),
            "n_samples",
        ),
        (
            dict(
                engine_spec=ICNEngineSpec(return_quantiles=(0.5,)),
                model_config={"pipeline": _Weather()},
            ),
            "forecast_quantiles_batch",
        ),
        (dict(engine_spec=TreeEngineSpec(), model_config={"typo": 1}), "typo"),
        (dict(engine_spec=TreeEngineSpec(backend="lightgbm"), model_config={"typo": 1}), "typo"),
        (
            dict(
                engine_spec=TreeEngineSpec(backend="lightgbm"),
                model_config={"cv_strategy": "random"},
            ),
            "cv_strategy",
        ),
        (
            dict(
                engine_spec=TreeEngineSpec(backend="lightgbm"),
                model_config={"n_estimators": 4, "nrounds": 2},
            ),
            "n_estimators",
        ),
        (
            dict(engine_spec=TreeEngineSpec(), model_config={"eval_method": "holdout"}),
            "time-blocked",
        ),
        (dict(engine_spec=TreeEngineSpec(), method="mc", n_anchors=24), "n_anchors"),
        (dict(engine_spec=TreeEngineSpec(), paired=1, cross_fit=0), "cross_fit"),
        (dict(engine_spec=WorldModelEngineSpec(method="exact"), n_samples=2), "n_samples"),
        (dict(engine_spec=WorldModelEngineSpec(), cache="local"), "cache"),
        (
            dict(engine_spec=TreeEngineSpec(), aggregate=False, return_quantiles=[0.5]),
            "return_quantiles",
        ),
        (dict(climate_spec=ReferenceClimateSpec(pool_names=("wind",))), "pool_names"),
        (
            dict(
                engine_spec=WorldModelEngineSpec(),
                climate_spec=ReferenceClimateSpec(stratify_by="hour"),
            ),
            "stratify_by",
        ),
        (
            dict(engine_spec=ICNEngineSpec(), climate_spec=ReferenceClimateSpec(conditional_k=3)),
            "conditional_k",
        ),
        (
            dict(climate_spec=ReferenceClimateSpec(stratify_by="hour"), stratify_by="month"),
            "stratify_by",
        ),
        (dict(climate_spec=ReferenceClimateSpec(conditional_k=4)), "conditional_k"),
        (dict(climate_spec=ReferenceClimateSpec(), resample_df=pd.DataFrame()), "resample_df"),
        (
            dict(climate_spec=ReferenceClimateSpec(mode="static_climatology", static_pool="x")),
            "static_pool",
        ),
        (
            dict(
                climate_spec=ReferenceClimateSpec(mode="static_climatology", static_window=WINDOW),
                cross_fit=True,
            ),
            "folds",
        ),
        (
            dict(
                climate_spec=ReferenceClimateSpec(
                    mode="shifting_climatology", shifting_window_years=2
                )
            ),
            "shifting_climatology",
        ),
        (
            dict(
                climate_spec=ReferenceClimateSpec(
                    mode="dual_climate_penalty", static_window=WINDOW, shifting_window_years=2
                )
            ),
            "dual_climate_penalty",
        ),
        (
            dict(
                climate_spec=ReferenceClimateSpec(mode="scenario_shift", scenario_shifts={"ws": 1})
            ),
            "scenario_shift",
        ),
    ],
)
def test_conflicts_fail_before_training(
    record: pd.DataFrame, options: dict[str, Any], match: str
) -> None:
    with pytest.raises(ConfigError, match=match):
        nm.do_all(record, "NO2", covariates=WEATHER, **options)


@pytest.mark.parametrize("column", ["NO2", "missing", "value", "set", "date"])
def test_missing_columns_and_target_leakage(record: pd.DataFrame, column: str) -> None:
    with pytest.raises(ConfigError, match=column):
        nm.do_all(record, "NO2", schema=CausalMetSchema(local_dispersion=(column,)))


def test_world_exact_quantiles_and_nested_settings(record: pd.DataFrame) -> None:
    cfg = SingleConfig(
        "NO2",
        "world_model",
        WEATHER,
        method="exact",
        return_quantiles=[0.5],
        model_config={"alphas": (0.5, 2.0, 10.0)},
    )
    roles, climate, engine = cfg.to_specs()
    restored = EngineSpec.from_json(engine.to_json())
    expected, _, _ = nm.do_all(record, config=cfg)
    actual, _, _ = nm.do_all(
        record, config=cfg, schema=roles, climate_spec=climate, engine_spec=restored
    )
    assert "q500" in actual
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_nested_data_cannot_mutate_a_validated_spec() -> None:
    original = {"icn_design": {"stride": 12}}
    engine = ICNEngineSpec(model_config=original)
    original["icn_design"]["stride"] = -1
    assert engine.model_config and engine.model_config["icn_design"]["stride"] == 12
    with pytest.raises(TypeError):
        engine.model_config["icn_design"]["stride"] = -1
    copy = engine.to_dict()
    copy["model_config"]["icn_design"]["stride"] = 24
    assert engine.model_config["icn_design"]["stride"] == 12


def test_external_streams_preserve_draws(record: pd.DataFrame) -> None:
    pytest.importorskip("lightgbm")
    cfg = SingleConfig(
        "NO2",
        "lightgbm",
        WEATHER,
        n_samples=5,
        n_cores=1,
        model_config=LGB,
        method="mc",
        split_method="ts",
        embargo=2,
        resample_pools={"wind": record[["ws"]].iloc[:150]},
    )
    roles, climate, engine = cfg.to_specs()
    assert climate.pool_names == ("wind",)
    expected, _, _ = nm.do_all(record, config=cfg)
    actual, _, _ = nm.do_all(
        record, config=cfg, schema=roles, climate_spec=climate, engine_spec=engine
    )
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_direct_conditional_reference_matches_legacy(record: pd.DataFrame) -> None:
    pytest.importorskip("lightgbm")
    cfg = SingleConfig(
        "NO2",
        "lightgbm",
        WEATHER,
        variables_resample=["ws"],
        conditional_k=4,
        stratify_by="hour",
        n_samples=5,
        n_cores=1,
        model_config=LGB,
        method="mc",
        split_method="ts",
        embargo=2,
    )
    expected, _, _ = nm.do_all(record, config=cfg)
    roles, climate, engine = cfg.to_specs()
    actual, _, _ = nm.do_all(
        record,
        "NO2",
        schema=roles,
        climate_spec=climate,
        engine_spec=engine,
        n_cores=1,
        split_method="ts",
        embargo=2,
    )
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_unsupported_pool_cannot_revert_to_record(record: pd.DataFrame) -> None:
    climate = ReferenceClimateSpec(
        mode="static_climatology", static_pool="resample_df", stratify_by="hour"
    )
    for pool in (record.iloc[:4], record.iloc[:0], record[["ws"]]):
        with pytest.raises(ConfigError, match="pool"):
            nm.do_all(record, "NO2", covariates=WEATHER, climate_spec=climate, resample_df=pool)
    with pytest.raises(ConfigError, match="resample_pools"):
        nm.do_all(
            record,
            "NO2",
            covariates=WEATHER,
            climate_spec=ReferenceClimateSpec(pool_names=("bad",)),
            resample_pools={"bad": record[["date"]]},
        )


def test_live_icn_design_supplies_omitted_settings(record: pd.DataFrame) -> None:
    from normet.foundation import ICNDesign

    design = ICNDesign.v1(
        context_length=96, block_h=24, stride=24, min_context=48, seed=12, n_resamples=2
    )
    settings = {"icn_design": design, "pipeline": _Weather(), "device": "cpu"}
    cfg = SingleConfig("NO2", "chronos", WEATHER, model_config=settings, chronos_mode="icn")
    roles, climate, engine = cfg.to_specs()
    restored = EngineSpec.from_json(engine.to_json())
    actual, _, _ = nm.do_all(
        record, config=cfg, schema=roles, climate_spec=climate, engine_spec=restored
    )
    expected, _, _ = nm.do_all(record, config=replace(cfg, seed=12, n_samples=2))
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert cfg.n_samples is None and cfg.model_config is settings
    with pytest.raises(ConfigError, match="seed"):
        nm.do_all(record, config=cfg, engine_spec=restored, seed=99)


def test_no_implicit_single_pass_for_unknown_weather(record: pd.DataFrame) -> None:
    with pytest.raises(ConfigError, match="no weather"):
        nm.do_all(record, "NO2", schema=CausalMetSchema.infer_from_columns(["custom"]))
