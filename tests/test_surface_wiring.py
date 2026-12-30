"""The v3 methods reach the CLI, MCP tools and pipeline config surfaces.

The first-principles methods were library-only when they landed: the pipeline
config ignored their keys (``resolve_config`` filters unknown fields), the CLI
forwarded nine keywords whatever the YAML said, and the MCP tools wrap the CLI
by argv. These tests pin the wiring at each layer so a future option cannot
silently sink back into "Python only".
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from normet.agent.tools import Tools
from normet.core.exceptions import ConfigError
from normet.pipeline import do_all


def _frame(n: int = 48) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="h"),
            "value": [10.0] * n,
            "t2m": [5.0] * n,
            "blh": [500.0] * n,
        }
    )


@pytest.fixture
def patched_do_all(monkeypatch: pytest.MonkeyPatch) -> dict:
    """do_all with prepare/build/normalise replaced; returns the captured normalise kwargs."""
    import importlib

    da = importlib.import_module("normet.pipeline.do_all")

    calls: dict = {}

    def fake_prepare(df: pd.DataFrame, **kwargs: object) -> pd.DataFrame:
        return df.assign(set="training")

    def fake_build(**kwargs: object) -> tuple[pd.DataFrame, object]:
        return kwargs["df"], object()  # type: ignore[return-value]

    def fake_normalise(**kwargs: object) -> pd.DataFrame:
        calls.update(kwargs)
        return pd.DataFrame(
            {"observed": [1.0], "normalised": [1.0]}, index=pd.DatetimeIndex(["2024-01-01"])
        )

    monkeypatch.setattr(da, "prepare_data", fake_prepare)
    monkeypatch.setattr(da, "build_model", fake_build)
    monkeypatch.setattr(da, "normalise", fake_normalise)
    return calls


def test_do_all_forwards_control_variates_and_block_mode(patched_do_all: dict) -> None:
    out, _model, _prep = do_all(
        _frame(),
        target="value",
        covariates=["t2m", "blh"],
        backend="lightgbm",
        n_samples=2,
        control_variates=True,
        block_mode="markov",
        block_hours=3,
    )
    assert "normalised" in out.columns
    assert patched_do_all["control_variates"] is True
    assert patched_do_all["block_mode"] == "markov"
    assert patched_do_all["block_hours"] == 3


def test_do_all_dml_routes_to_dml_normalise(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    da = importlib.import_module("normet.pipeline.do_all")

    captured: dict = {}
    expected = pd.DataFrame(
        {"observed": [2.0], "normalised": [1.0]}, index=pd.DatetimeIndex(["2024-01-01"])
    )

    def fake_dml(df: pd.DataFrame, target: str = "value", **kwargs: object) -> SimpleNamespace:
        captured.update(kwargs)
        captured["target"] = target
        return SimpleNamespace(normalised=expected)

    monkeypatch.setattr(da, "dml_normalise", fake_dml)
    monkeypatch.setattr(da, "prepare_data", lambda df, **kw: df.assign(set="training"))

    out, model, _prep = do_all(
        _frame(),
        target="value",
        covariates=["t2m", "blh"],
        backend="lightgbm",
        n_samples=2,
        normalise_method="dml",
        dml_cutoff_days=45.0,
        control_variates=True,
        block_mode="markov",
        block_hours=3,
    )
    assert out is expected
    assert model.normalised is expected
    assert captured["cutoff_days"] == 45.0
    assert captured["control_variates"] is True
    assert captured["block_mode"] == "markov"
    assert captured["block_hours"] == 3


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"normalise_method": "magic"}, "normalise_method"),
        ({"normalise_method": "dml", "cross_fit": True}, "cross_fit"),
        ({"normalise_method": "dml", "backend": "chronos"}, "Chronos"),
        ({"block_mode": "bridge"}, "block_mode"),
        ({"block_mode": "markov"}, "block_hours"),
        ({"block_mode": "markov", "block_hours": 1}, "block_hours"),
    ],
)
def test_do_all_rejects_incompatible_engine_settings(kwargs: dict, message: str) -> None:
    base = {
        "target": "value",
        "covariates": ["t2m", "blh"],
        "backend": "lightgbm",
        "n_samples": 2,
    }
    with pytest.raises(ConfigError, match=message):
        do_all(_frame(), **{**base, **kwargs})


def test_cli_do_all_forwards_yaml_config_fields(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    import normet
    from normet.app.cli import _build_cli

    captured: dict = {}

    def fake_do_all(
        df: pd.DataFrame, **kwargs: object
    ) -> tuple[pd.DataFrame, object, pd.DataFrame]:
        captured.update(kwargs)
        out = pd.DataFrame(
            {"observed": [1.0], "normalised": [1.0]}, index=pd.DatetimeIndex(["2024-01-01"])
        )
        return out, object(), df

    monkeypatch.setattr(normet, "do_all", fake_do_all)
    data = tmp_path / "in.csv"
    _frame().to_csv(data, index=False)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "engine: dml\n"
        "control_variates: true\n"
        "block_mode: markov\n"
        "block_hours: 3\n"
        "dml_cutoff_days: 21\n",
        encoding="utf-8",
    )
    out_path = tmp_path / "out.csv"
    from click.testing import CliRunner

    result = CliRunner().invoke(
        _build_cli(),
        [
            "do-all",
            str(data),
            "--target",
            "value",
            "--covariates",
            "t2m,blh",
            "--tree-backend",
            "lightgbm",
            "--n-samples",
            "2",
            "--config",
            str(cfg),
            "--out",
            str(out_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["control_variates"] is True
    assert captured["block_mode"] == "markov"
    assert captured["block_hours"] == 3
    assert captured["engine"] == "dml"
    assert captured["dml_cutoff_days"] == 21.0
    assert out_path.exists()


def test_tools_start_do_all_argv_carries_new_options(monkeypatch: pytest.MonkeyPatch) -> None:
    tools = Tools()
    captured: dict = {}
    monkeypatch.setattr(tools, "_source", lambda data, example: "in.csv")
    monkeypatch.setattr(
        tools, "_start", lambda kind, argv, label: captured.update(kind=kind, argv=argv) or "ok"
    )
    tools.start_do_all(
        "value",
        ["t2m", "blh"],
        engine="dml",
        control_variates=True,
        block_mode="markov",
        block_hours=3,
        dml_cutoff_days=21.0,
    )
    argv = captured["argv"]
    assert "--engine" in argv and argv[argv.index("--engine") + 1] == "dml"
    assert "--control-variates" in argv
    assert argv[argv.index("--block-mode") + 1] == "markov"
    assert argv[argv.index("--block-hours") + 1] == "3"
    assert argv[argv.index("--dml-cutoff-days") + 1] == "21.0"


def test_tools_start_do_all_argv_carries_method_and_strata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The integration method is a separate axis from the engine, and both
    reach the CLI: ``--engine`` picks tree/crossfit/dml/..., ``--integration``
    picks auto/exact/fast/mc, ``--n-strata`` sizes the fast track."""
    tools = Tools()
    captured: dict = {}
    monkeypatch.setattr(tools, "_source", lambda data, example: "in.csv")
    monkeypatch.setattr(
        tools, "_start", lambda kind, argv, label: captured.update(kind=kind, argv=argv) or "ok"
    )
    tools.start_do_all(
        "value",
        ["t2m"],
        engine="tree",
        integration="fast",
        n_strata=32,
    )
    argv = captured["argv"]
    assert argv[argv.index("--engine") + 1] == "tree"
    assert argv[argv.index("--integration") + 1] == "fast"
    assert argv[argv.index("--n-strata") + 1] == "32"


def test_tools_start_do_all_rejects_unknown_method() -> None:
    tools = Tools()
    with pytest.raises(ValueError, match="integration is"):
        tools.start_do_all("value", ["t2m"], integration="quantized")
    with pytest.raises(ValueError, match="n_strata"):
        tools.start_do_all("value", ["t2m"], n_strata=1)


def test_tools_start_do_all_chronos_argv_carries_surprise_and_bank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = Tools()
    captured: dict = {}
    monkeypatch.setattr(tools, "_source", lambda data, example: "in.csv")
    monkeypatch.setattr(tools, "path", lambda p, must_exist=True: p)
    monkeypatch.setattr(
        tools, "_start", lambda kind, argv, label: captured.update(kind=kind, argv=argv) or "ok"
    )
    tools.start_do_all("value", ["t2m"], engine="chronos", surprise_tau=1.5, save_bank=True)
    argv = captured["argv"]
    assert argv[argv.index("--surprise-tau") + 1] == "1.5"
    assert argv[argv.index("--save-bank") + 1] == "bank"

    tools.start_do_all("value", ["t2m"], engine="chronos", bank_path="/tmp/bank.joblib")
    argv = captured["argv"]
    assert argv[argv.index("--bank") + 1] == "/tmp/bank.joblib"


def test_tools_start_scm_argv_carries_deweathered_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    tools = Tools()
    captured: dict = {}
    monkeypatch.setattr(tools, "_source", lambda data, example: "in.csv")
    monkeypatch.setattr(
        tools, "_start", lambda kind, argv, label: captured.update(kind=kind, argv=argv) or "ok"
    )
    tools.start_scm(
        "A",
        "2020-01-01",
        backend="deweathered",
        covariates=["t2m", "blh"],
        resample_vars=["t2m"],
        deweather_method="dml",
    )
    argv = captured["argv"]
    assert argv[argv.index("--backend") + 1] == "deweathered"
    assert argv[argv.index("--covariates") + 1] == "t2m,blh"
    assert argv[argv.index("--resample-vars") + 1] == "t2m"
    assert argv[argv.index("--deweather-method") + 1] == "dml"


def test_run_scm_routes_deweathered_and_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    import normet.causal.deweathered as dew
    from normet.causal import run_scm

    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=6, freq="D"),
            "ID": ["A"] * 3 + ["B"] * 3,
            "value": [1.0] * 6,
        }
    )
    synthetic = pd.DataFrame({"observed": [1.0], "synthetic": [1.0], "effect": [0.0]})
    seen: dict = {}

    def fake_deweathered(**kwargs: object) -> SimpleNamespace:
        seen.update(kwargs)
        return SimpleNamespace(synthetic=synthetic)

    def fake_transport(**kwargs: object) -> SimpleNamespace:
        seen.update(kwargs)
        return SimpleNamespace(synthetic=synthetic)

    monkeypatch.setattr(dew, "deweathered_scm", fake_deweathered)
    monkeypatch.setattr(dew, "transport_adjusted_scm", fake_transport)

    out = run_scm(
        df=frame,
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="A",
        cutoff_date="2020-01-02",
        donors=["B"],
        scm_backend="deweathered",
        covariates=["t2m"],
    )
    assert out is synthetic
    assert seen["covariates"] == ["t2m"]

    out = run_scm(
        df=frame,
        date_col="date",
        unit_col="ID",
        outcome_col="value",
        treated_unit="A",
        cutoff_date="2020-01-02",
        donors=["B"],
        scm_backend="transport",
        spillover_exposure="F",
    )
    assert out is synthetic
    assert seen["spillover_exposure"] == "F"


def test_cli_met_features_adds_physics_columns(tmp_path) -> None:
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    src = tmp_path / "in.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=6, freq="h"),
            "ws": [1.0] * 6,
            "wd": [180.0] * 6,
            "blh": [500.0] * 6,
            "t2m": [280.0] * 6,
            "rh": [50.0] * 6,
        }
    ).to_csv(src, index=False)
    out = tmp_path / "out.csv"
    result = CliRunner().invoke(_build_cli(), ["physics", "features", str(src), "--out", str(out)])
    assert result.exit_code == 0, result.output
    got = pd.read_csv(out)
    assert {"u_wind", "v_wind", "ventilation_coef", "vpd"} <= set(got.columns)


def test_tools_make_met_features_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    tools = Tools()
    captured: dict = {}
    monkeypatch.setattr(tools, "path", lambda p: str(p))
    monkeypatch.setattr(
        tools, "_start", lambda kind, argv, label: captured.update(kind=kind, argv=argv) or "ok"
    )
    tools.make_met_features("in.csv", include_memory=True, group_col="site")
    argv = captured["argv"]
    assert captured["kind"] == "met_features"
    assert argv[:3] == ["physics", "features", "in.csv"]
    assert "--include-memory" in argv
    assert argv[argv.index("--group-col") + 1] == "site"
    assert argv[argv.index("--out") + 1] == "met_features.csv"


def test_tools_start_do_all_rejects_markov_without_block_hours() -> None:
    tools = Tools()
    with pytest.raises(ValueError, match="block_hours"):
        tools.start_do_all("value", ["t2m"], block_mode="markov")
    with pytest.raises(ValueError, match="block_hours"):
        tools.start_do_all("value", ["t2m"], block_mode="markov", block_hours=1)


def test_tools_start_normalise_ox_sends_explicit_none_no_col(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = Tools()
    captured: dict = {}
    monkeypatch.setattr(tools, "_source", lambda data, example: "in.csv")
    monkeypatch.setattr(
        tools, "_start", lambda kind, argv, label: captured.update(argv=argv) or "ok"
    )
    tools.start_normalise_ox("O3", "NO2", ["t2m"], no_col=None)
    argv = captured["argv"]
    assert argv[argv.index("--no-col") + 1] == "none"
    tools.start_normalise_ox("O3", "NO2", ["t2m"], no_col="NOx")
    argv = captured["argv"]
    assert argv[argv.index("--no-col") + 1] == "NOx"


def test_cli_invert_footprints_wide_csv_with_a_named_date_column(tmp_path) -> None:
    """A wide CSV keeps ``date`` as a column; read_csv(parse_dates=True) only
    parses the index, so the command must index it on a DatetimeIndex itself."""
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    rng = np.random.default_rng(0)
    dates = pd.date_range("2023-03-01", periods=60, freq="h")
    beta = np.array([10.0, 4.0, 0.5])
    fp = pd.DataFrame(
        rng.uniform(0.0, 2.0, size=(60, 3)),
        columns=[f"traj_footprint_{r}" for r in ("north", "east", "south")],
    )
    fp.insert(0, "date", dates)
    wide = pd.DataFrame({"date": dates})
    for k, site in enumerate(("site_A", "site_B")):
        wide[site] = 12.0 * (k + 1) + fp[fp.columns[1:]].to_numpy() @ beta
    fp.to_csv(tmp_path / "fp_a.csv", index=False)
    fp.to_csv(tmp_path / "fp_b.csv", index=False)
    wide.to_csv(tmp_path / "wide.csv", index=False)
    out = tmp_path / "inv"
    result = CliRunner().invoke(
        _build_cli(),
        [
            "transport",
            "invert-multisite",
            "--footprint",
            f"site_A={tmp_path / 'fp_a.csv'}",
            "--footprint",
            f"site_B={tmp_path / 'fp_b.csv'}",
            "--series",
            str(tmp_path / "wide.csv"),
            "--n-bootstrap",
            "5",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "regions.csv").exists()
    assert (out / "summary.json").exists()


def test_cli_deweather_bank_reaggregation_applies_surprise_tau(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from click.testing import CliRunner

    import normet.foundation as foundation
    from normet.app.cli import _build_cli

    seen: dict = {}

    class _Bank:
        def aggregate(self, **kwargs: object) -> object:
            seen.update(kwargs)
            index = pd.DatetimeIndex(["2024-01-01"])
            return SimpleNamespace(
                to_normet_frame=lambda include_factual: pd.DataFrame(
                    {"observed": [1.0], "normalised": [1.0]}, index=index
                )
            )

    monkeypatch.setattr(foundation.ICNDrawBank, "load", staticmethod(lambda path: _Bank()))
    data = tmp_path / "in.csv"
    _frame().to_csv(data, index=False)
    bank = tmp_path / "bank.json.gz"
    bank.write_bytes(b"{}")
    out = tmp_path / "out.csv"
    result = CliRunner().invoke(
        _build_cli(),
        [
            "do-all",
            str(data),
            "--engine",
            "chronos",
            "--chronos-mode",
            "icn",
            "--bank",
            str(bank),
            "--surprise-tau",
            "2.0",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen == {"schema": "normet", "surprise_tau": 2.0}
    assert out.exists()


def test_cli_normalise_ox_maps_the_none_sentinel(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli

    seen: dict = {}
    frame = pd.DataFrame(
        {"observed": [1.0], "normalised": [1.0]}, index=pd.DatetimeIndex(["2024-01-01"])
    )

    def fake_ox(df: pd.DataFrame, **kwargs: object) -> SimpleNamespace:
        seen.update(kwargs)
        return SimpleNamespace(
            species=frame, ox_result=frame, nox_result=frame, conservation_max_err=0.0
        )

    monkeypatch.setattr(normet, "normalise_ox_invariant", fake_ox)
    data = tmp_path / "in.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=6, freq="h"),
            "O3": [30.0] * 6,
            "NO2": [20.0] * 6,
            "t2m": [280.0] * 6,
        }
    ).to_csv(data, index=False)
    out = tmp_path / "out.csv"
    base = ["physics", "ox", str(data), "--covariates", "t2m", "--out", str(out)]
    result = CliRunner().invoke(_build_cli(), [*base, "--no-col", "none"])
    assert result.exit_code == 0, result.output
    assert seen["no_col"] is None
    result = CliRunner().invoke(_build_cli(), base)
    assert result.exit_code == 0, result.output
    assert seen["no_col"] == "NO"


def test_cli_normalise_ox_output_carries_the_generic_observed_columns(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """The species frame names its columns after O3; the app reads ``observed``."""
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli

    index = pd.DatetimeIndex(["2024-01-01", "2024-01-02"])
    species = pd.DataFrame(
        {"O3_observed": [1.0, 2.0], "O3_normalised": [0.5, 1.5], "NO2_observed": [3.0, 4.0]},
        index=index,
    )

    def fake_ox(df: pd.DataFrame, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            species=species, ox_result=species, nox_result=species, conservation_max_err=0.0
        )

    monkeypatch.setattr(normet, "normalise_ox_invariant", fake_ox)
    data = tmp_path / "in.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=3, freq="h"),
            "O3": [30.0] * 3,
            "NO2": [20.0] * 3,
            "t2m": [280.0] * 3,
        }
    ).to_csv(data, index=False)
    out = tmp_path / "out.csv"
    result = CliRunner().invoke(
        _build_cli(),
        ["physics", "ox", str(data), "--covariates", "t2m", "--no-col", "none", "--out", str(out)],
    )
    assert result.exit_code == 0, result.output
    written = pd.read_csv(out, index_col=0, parse_dates=True)
    assert list(written["observed"]) == [1.0, 2.0]
    assert list(written["normalised"]) == [0.5, 1.5]
    # The species-specific names stay, so nothing that read them breaks.
    assert "O3_observed" in written.columns


def test_cli_decompose_passes_groups_attribution_and_interactions(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli

    seen: dict = {}
    frame = pd.DataFrame(
        {"observed": [1.0], "met_total": [1.0]}, index=pd.DatetimeIndex(["2024-01-01"])
    )

    def fake_decompose(*args: object, **kwargs: object) -> pd.DataFrame:
        seen.update(kwargs)
        return frame

    monkeypatch.setattr(normet, "decompose", fake_decompose)
    data = tmp_path / "in.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=4, freq="h"),
            "PM2.5": [10.0] * 4,
            "t2m": [280.0] * 4,
            "ws": [3.0] * 4,
        }
    ).to_csv(data, index=False)
    out = tmp_path / "out.csv"
    result = CliRunner().invoke(
        _build_cli(),
        [
            "analyse",
            "decompose",
            str(data),
            "--target",
            "PM2.5",
            "--covariates",
            "t2m,ws",
            "--method",
            "meteorology",
            "--groups",
            "wind=ws;thermo=t2m",
            "--attribution",
            "shapley",
            "--n-permutations",
            "4",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen["groups"] == {"wind": ["ws"], "thermo": ["t2m"]}
    assert seen["attribution"] == "shapley"
    assert seen["n_permutations"] == 4
    assert out.exists()

    class _Interactions:
        decomposition = frame
        summary = pd.DataFrame({"term": ["ws"], "kind": ["main"], "mean": [1.0]})
        std_matrix = pd.DataFrame({"ws": [1.0]}, index=["ws"])
        mean_matrix = pd.DataFrame({"ws": [1.0]}, index=["ws"])

    def fake_interactions(*args: object, **kwargs: object) -> _Interactions:
        seen.clear()
        seen.update(kwargs)
        return _Interactions()

    monkeypatch.setattr(normet, "shapley_interactions", fake_interactions)
    summary = tmp_path / "summary.csv"
    result = CliRunner().invoke(
        _build_cli(),
        [
            "analyse",
            "decompose",
            str(data),
            "--target",
            "PM2.5",
            "--covariates",
            "t2m,ws",
            "--method",
            "meteorology",
            "--groups",
            "wind=ws;thermo=t2m",
            "--interactions",
            "--interactions-out",
            str(summary),
            "--out",
            str(tmp_path / "both.csv"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen["groups"] == {"wind": ["ws"], "thermo": ["t2m"]}
    assert summary.exists()
    assert (tmp_path / "summary_std_matrix.csv").exists()
    assert (tmp_path / "summary_mean_matrix.csv").exists()


def test_cli_do_all_rejects_markov_without_block_hours(tmp_path) -> None:
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    data = tmp_path / "in.csv"
    _frame().to_csv(data, index=False)
    result = CliRunner().invoke(
        _build_cli(),
        [
            "do-all",
            str(data),
            "--target",
            "value",
            "--covariates",
            "t2m",
            "--tree-backend",
            "lightgbm",
            "--block-mode",
            "markov",
            "--out",
            str(tmp_path / "out.csv"),
        ],
    )
    assert result.exit_code == 2
    assert "block-hours" in result.output


@pytest.mark.parametrize(("given", "expected"), [({}, 24), ({"n_anchors": 0}, 0)])
def test_do_all_forwards_n_anchors(patched_do_all: dict, given: dict, expected: int) -> None:
    """``n_anchors=0`` restores the plain quadrature: do_all must pass it on."""
    do_all(_frame(), target="value", covariates=["t2m", "blh"], backend="lightgbm", **given)
    assert patched_do_all["n_anchors"] == expected


def test_crossfit_and_dml_normalise_forward_n_anchors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every fold's normalise gets the anchors the caller asked for."""
    import importlib

    import normet.model.train as train_mod

    nmod = importlib.import_module("normet.analysis.normalise")

    class _Linear:
        backend = "flaml"
        feature_names_in_ = np.array(["ws", "temp"], dtype=object)
        feature_importances_ = np.ones(2)

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return 2.0 * np.asarray(X["ws"], float) + 0.1 * np.asarray(X["temp"], float)

    seen: list[object] = []
    real = nmod.normalise

    def spy(*args: object, **kwargs: object) -> pd.DataFrame:
        seen.append(kwargs.get("n_anchors"))
        return real(*args, **kwargs)

    monkeypatch.setattr(train_mod, "train_model", lambda *a, **k: _Linear())
    monkeypatch.setattr(nmod, "normalise", spy)
    rng = np.random.default_rng(0)
    n = 24 * 40
    df = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=n, freq="h"),
            "ws": rng.gamma(2.0, 2.0, n),
            "temp": rng.normal(10.0, 3.0, n),
        }
    )
    df["value"] = 2.0 * df["ws"] + 0.1 * df["temp"] + rng.normal(0.0, 0.1, n)
    kw = dict(covariates=["ws", "temp"], variables_resample=["ws"], n_splits=2, seed=1)
    for fn in (nmod.crossfit_normalise, nmod.dml_normalise):
        seen.clear()
        fn(df, "value", n_anchors=0, **kw)
        assert seen and set(seen) == {0}, fn.__name__
