"""Smoke tests for the click-based CLI (gated on click availability)."""

import importlib.util
import json

import pytest

needs_click = pytest.mark.skipif(
    importlib.util.find_spec("click") is None, reason="click not installed"
)


@needs_click
def test_cli_info_runs():
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    runner = CliRunner()
    result = runner.invoke(_build_cli(), ["info"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert "normet" in data
    assert "python" in data


@needs_click
def test_cli_help():
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    runner = CliRunner()
    result = runner.invoke(_build_cli(), ["--help"])
    assert result.exit_code == 0
    for cmd in ("do-all", "decompose", "scm", "cv", "info"):
        assert cmd in result.output


@needs_click
def test_cli_backend_choices_track_the_registry():
    """The --backend literal had gone stale, offering flaml long after lightgbm registered.

    Sourcing the choices from the registry is only worth anything if it stays
    sourced from the registry, so assert the two agree rather than pinning a list
    here that can drift the same way.
    """
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.backends import backend_registry

    runner = CliRunner()
    for cmd in ("do-all", "decompose", "cv"):
        out = runner.invoke(_build_cli(), [cmd, "--help"]).output
        line = next(ln for ln in out.splitlines() if "--backend" in ln)
        for name in backend_registry.available:
            assert name in line, f"{cmd}: {name} missing from {line!r}"


@needs_click
def test_only_the_commands_with_a_zero_shot_path_offer_that_backend():
    """chronos-2 is not in the registry, and only some commands have a path for it.

    The registry's contract is train/save/load and Chronos-2 does none of the
    three, so it is added to one command's choice list rather than registered.
    decompose and cv have no zero-shot counterpart and must not advertise one.
    """
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.pipeline import CHRONOS_BACKEND

    runner = CliRunner()

    def backend_line(cmd: str) -> str:
        out = runner.invoke(_build_cli(), [cmd, "--help"]).output
        return next(ln for ln in out.splitlines() if "--backend" in ln)

    for cmd in ("do-all", "decompose"):
        assert CHRONOS_BACKEND in backend_line(cmd), cmd
    # cv trains and scores folds; there is nothing to train zero-shot.
    assert CHRONOS_BACKEND not in backend_line("cv")


@needs_click
def test_cli_deweather_is_advertised_and_documented():
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    runner = CliRunner()
    assert "deweather" in runner.invoke(_build_cli(), ["--help"]).output

    out = runner.invoke(_build_cli(), ["deweather", "--help"]).output
    for flag in ("--target", "--met-vars", "--n-samples", "--quantiles", "--device", "--out"):
        assert flag in out, flag


@needs_click
def test_cli_deweather_refuses_without_met_vars(tmp_path):
    """Without covariates the run is a plain forecast, not a de-weathering.

    Failing here costs a second; failing after the checkpoint download costs
    minutes and produces a column named `normalised` that normalises nothing.
    """
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    src = tmp_path / "site.csv"
    pd.DataFrame(
        {"date": pd.date_range("2024-01-01", periods=48, freq="h"), "PM2.5": range(48)}
    ).to_csv(src, index=False)

    result = CliRunner().invoke(
        _build_cli(),
        ["deweather", str(src), "--target", "PM2.5", "--out", str(tmp_path / "o.csv")],
    )
    assert result.exit_code != 0
    assert "--met-vars is required" in result.output


@needs_click
def test_cli_finetune_saves_the_adapted_checkpoint(monkeypatch, tmp_path):
    """`normet finetune` adapts the checkpoint and writes a directory `--model-path` reads."""
    from pathlib import Path

    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.foundation import ChronosEstimator

    src = tmp_path / "site.csv"
    idx = pd.date_range("2024-01-01", periods=100, freq="h")
    pd.DataFrame({"date": idx, "PM2.5": np.linspace(10.0, 20.0, 100), "t2m": 5.0}).to_csv(
        src, index=False
    )

    monkeypatch.setattr(ChronosEstimator, "_load_pipeline", lambda self: None)
    seen = {}

    class _Tuned:
        def save(self, path):
            path = Path(path)
            path.mkdir(parents=True, exist_ok=True)
            (path / "normet_estimator.json").write_text("{}", encoding="utf-8")
            return path

    def _fake_finetune(self, df, target, **kwargs):
        seen.update(kwargs, target=target, rows=len(df))
        return _Tuned()

    monkeypatch.setattr(ChronosEstimator, "finetune", _fake_finetune)
    out = tmp_path / "adapted"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "finetune",
            str(src),
            "--target",
            "PM2.5",
            "--met-vars",
            "t2m",
            "--mode",
            "lora",
            "--steps",
            "5",
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["target"] == "PM2.5" and seen["rows"] == 100
    assert seen["mode"] == "lora" and seen["num_steps"] == 5
    # The trainer's own checkpoint copy goes to scratch, not the result folder.
    assert seen["output_dir"] != str(out)
    assert (out / "normet_estimator.json").exists()
    assert "read it back with --model-path" in res.output


@needs_click
def test_cli_cluster_trajectories_writes_air_mass_groups(tmp_path):
    """`normet cluster-trajectories` reads tdumps and writes the four cluster tables."""
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    def tdump(arrival, dlat, dlon):
        head = [
            "     1     1",
            "    GDAS    20    10     1     0     0",
            "     1 BACKWARD OMEGA",
            "     1    20    10     1     0   51.500    -0.100   100.0",
            "     1 PRESSURE",
        ]
        rows = []
        for a in range(6):
            when = arrival - pd.Timedelta(hours=a)
            rows.append(
                f"{1:6d}     1 {when:%y} {when.month:5d} {when.day:5d} {when.hour:5d}     0"
                f"     0 {-a:7.1f} {51.5 + dlat * a:8.3f} {-0.1 + dlon * a:8.3f}"
                f" {100.0 + 10 * a:8.1f}    990.0"
            )
        return "\n".join(head + rows) + "\n"

    (tmp_path / "tdump_a").write_text(tdump(pd.Timestamp("2020-10-01"), 0.2, 0.4))
    (tmp_path / "tdump_b").write_text(tdump(pd.Timestamp("2020-10-02"), -0.2, -0.4))
    out = tmp_path / "clusters"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "cluster-trajectories",
            "--tdumps",
            str(tmp_path / "tdump_*"),
            "--n-clusters",
            "2",
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    for name in (
        "cluster_labels.csv",
        "cluster_centroids.csv",
        "cluster_summary.csv",
        "cluster_tsv.csv",
    ):
        assert (out / name).exists(), name
    summary = pd.read_csv(out / "cluster_summary.csv")
    assert summary["n_trajectories"].sum() == 2
    assert "trajectories in 2 cluster(s)" in res.output
    labels = pd.read_csv(out / "cluster_labels.csv")
    assert list(labels.columns[:2]) == ["date", "traj_cluster"]


@needs_click
def test_cli_footprint_matrix_forwards_the_physics_and_regions(monkeypatch, tmp_path):
    """`footprint-matrix` forwards the glob, region file and physics dials.

    The echo carries the matrix's shape (times x regions), and the written
    CSV is the matrix with its date index restored as a column.
    """
    import pandas as pd
    from click.testing import CliRunner

    import normet.analysis.transport as transport
    import normet.io.trajectory as trajectory
    from normet.app.cli import _build_cli

    regions = tmp_path / "regions.geojson"
    regions.write_text("{}")
    seen: dict[str, object] = {}

    def fake_read(pattern, **kwargs):
        seen["pattern"] = pattern
        seen["read_kwargs"] = kwargs
        return pd.DataFrame({"traj_id": [1], "date": ["2020-10-01"]})

    def fake_regions(path):
        seen["region_file"] = str(path)
        return {"south": None, "far": None}

    def fake_build(endpoints, source_regions, **kwargs):
        seen["n_endpoints"] = len(endpoints)
        seen.update(kwargs)
        return pd.DataFrame(
            {"south": [1.5], "far": [0.0]},
            index=pd.DatetimeIndex(["2020-10-01"], name="date"),
        )

    monkeypatch.setattr(trajectory, "read_trajectory_endpoints", fake_read)
    monkeypatch.setattr(trajectory, "load_source_regions", fake_regions)
    monkeypatch.setattr(transport, "build_footprint_matrix", fake_build)

    out = tmp_path / "matrix.csv"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "footprint-matrix",
            "--tdumps",
            str(tmp_path / "tdump_*"),
            "--region-file",
            str(regions),
            "--min-hours",
            "12",
            "--blh-factor",
            "2.0",
            "--decay-hours",
            "18",
            "--scavenging-coeff",
            "0.2",
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["pattern"] == str(tmp_path / "tdump_*")
    assert seen["read_kwargs"] == {"min_hours": 12.0}
    assert seen["region_file"] == str(regions)
    assert seen["blh_coupled"] is True
    assert seen["blh_factor"] == 2.0
    assert seen["decay_hours"] == 18.0
    assert seen["scavenging_coeff"] == 0.2
    assert "1 times x 2 regions" in res.output
    written = pd.read_csv(out)
    assert list(written.columns) == ["date", "south", "far"]
    assert len(written) == 1

    # The flag turns the boundary-layer coupling off; the other dials stay
    # absent unless given.
    seen.clear()
    res = CliRunner().invoke(
        _build_cli(),
        [
            "footprint-matrix",
            "--tdumps",
            str(tmp_path / "tdump_*"),
            "--region-file",
            str(regions),
            "--no-blh-coupled",
            "--out",
            str(tmp_path / "matrix_plain.csv"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["blh_coupled"] is False
    assert "blh_factor" not in seen and "decay_hours" not in seen


@needs_click
def test_cli_invert_source_recovers_the_planted_intensities(tmp_path):
    """`invert-source` writes the region table, contributions and rolling fit.

    A synthetic matrix with two regions and a series built from known
    intensities: with alpha 0 the fits are exact, the summary records the
    window, and the contributions table carries the observed series back.
    """
    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    rng = np.random.default_rng(5)
    dates = pd.date_range("2023-04-01", periods=96, freq="h")
    north = rng.uniform(0.0, 2.0, 96)
    south = rng.uniform(0.0, 2.0, 96)
    matrix = tmp_path / "matrix.csv"
    series = tmp_path / "site.csv"
    pd.DataFrame({"date": dates, "north": north, "south": south}).to_csv(matrix, index=False)
    pd.DataFrame({"date": dates, "value": 2.0 + 3.0 * north + 1.0 * south}).to_csv(
        series, index=False
    )
    out = tmp_path / "inv"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "invert-source",
            str(matrix),
            "--series",
            str(series),
            "--alpha",
            "0",
            "--n-bootstrap",
            "5",
            "--window-days",
            "1",
            "--step-days",
            "0.5",
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "[invert-source] 2 regions" in res.output
    regions = pd.read_csv(out / "regions.csv")
    betas = dict(zip(regions["region"], regions["beta"], strict=True))
    assert betas["north"] == pytest.approx(3.0, abs=1e-6)
    assert betas["south"] == pytest.approx(1.0, abs=1e-6)
    contributions = pd.read_csv(out / "contributions.csv")
    assert {"date", "observed", "predicted", "background", "north", "south"} <= set(
        contributions.columns
    )
    assert np.allclose(contributions["predicted"], contributions["observed"])
    rolling = pd.read_csv(out / "rolling_beta.csv")
    assert {"date", "n_obs", "north", "south"} <= set(rolling.columns)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["alpha"] == 0.0
    assert summary["window_days"] == 1.0
    assert summary["step_days"] == 0.5
    assert summary["n_regions"] == 2
    assert summary["top_region"] == "north"


@needs_click
def test_cli_invert_source_forwards_the_knobs(monkeypatch, tmp_path):
    """Every fit dial reaches ``invert_source_footprints`` as the engine spells it."""
    from types import SimpleNamespace

    import pandas as pd
    from click.testing import CliRunner

    import normet.analysis.transport as transport
    from normet.app.cli import _build_cli

    dates = pd.date_range("2024-01-01", periods=30, freq="h")
    matrix = tmp_path / "matrix.csv"
    series = tmp_path / "site.csv"
    pd.DataFrame({"date": dates, "north": 0.5, "south": 0.25}).to_csv(matrix, index=False)
    pd.DataFrame({"date": dates, "value": 1.0}).to_csv(series, index=False)
    seen: dict = {}

    def fake_invert(footprints, target, **kwargs):
        seen["matrix_rows"] = len(footprints)
        seen["series_rows"] = len(target)
        seen.update(kwargs)
        return SimpleNamespace(
            intercept=0.0,
            regions=pd.DataFrame(
                {
                    "region": ["north"],
                    "beta": [1.0],
                    "beta_ci_low": [0.5],
                    "beta_ci_high": [1.5],
                    "mean_footprint": [1.0],
                    "mean_contribution": [1.0],
                    "share_of_transport": [1.0],
                    "share_of_total": [1.0],
                }
            ),
            contributions=pd.DataFrame(
                {"observed": [1.0], "predicted": [1.0]},
                index=pd.DatetimeIndex(["2024-01-01"], name="date"),
            ),
            alpha=2.0,
            r2=1.0,
            rmse=0.0,
            n_obs=1,
            rolling_beta=None,
        )

    monkeypatch.setattr(transport, "invert_source_footprints", fake_invert)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "invert-source",
            str(matrix),
            "--series",
            str(series),
            "--date-col",
            "date",
            "--value-col",
            "value",
            "--region-cols",
            "north,south",
            "--alpha",
            "1,10",
            "--signed",
            "--n-bootstrap",
            "7",
            "--block-length",
            "4",
            "--seed",
            "3",
            "--window-days",
            "2.5",
            "--step-days",
            "1",
            "--min-window-obs",
            "12",
            "--out",
            str(tmp_path / "inv"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["matrix_rows"] == 30 and seen["series_rows"] == 30
    assert seen["value_col"] == "value"
    assert seen["region_cols"] == ["north", "south"]
    assert seen["alpha"] == [1.0, 10.0]
    assert seen["non_negative"] is False
    assert seen["n_bootstrap"] == 7
    assert seen["block_length"] == 4
    assert seen["seed"] == 3
    assert seen["window_days"] == 2.5
    assert seen["step_days"] == 1.0
    assert seen["min_window_obs"] == 12


@needs_click
def test_cli_world_benchmark_runs_the_harness_and_names_the_best(monkeypatch, tmp_path):
    """`world-benchmark` forwards the harness dials and writes the score table.

    The summary names each group's lowest-NRMSE method, a NaN recovery is
    echoed as a dash, and --sweep switches the harness and the grouping to
    the interaction strength.
    """
    import pandas as pd
    from click.testing import CliRunner

    import normet.world_model.benchmarks as benchmarks
    from normet.app.cli import _build_cli

    seen: dict = {}

    def fake_bench(**kwargs):
        seen.update(kwargs)
        return pd.DataFrame(
            {
                "family": [
                    "F1_additive",
                    "F1_additive",
                    "F2_multiplicative",
                    "F2_multiplicative",
                ],
                "method": ["raw_linear", "separable_wm", "raw_linear", "separable_wm"],
                "nrmse_pct": [40.0, 12.0, 55.0, 20.0],
                "event_recovery_pct": [20.0, 90.0, float("nan"), float("nan")],
            }
        )

    monkeypatch.setattr(benchmarks, "benchmark_world_models", fake_bench)
    out = tmp_path / "wb.csv"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "world-benchmark",
            "--families",
            "F1_additive,F2_multiplicative",
            "--methods",
            "raw_linear,separable_wm",
            "--n-days",
            "30",
            "--n-samples",
            "40",
            "--noise-sd",
            "0.8",
            "--seed",
            "7",
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["families"] == ["F1_additive", "F2_multiplicative"]
    assert seen["methods"] == ["raw_linear", "separable_wm"]
    assert seen["n_days"] == 30 and seen["n_samples"] == 40
    assert seen["noise_sd"] == 0.8 and seen["seed"] == 7
    assert seen["normalise_method"] == "auto"
    assert "4 rows" in res.output
    assert "F1_additive: separable_wm (NRMSE 12.00 %, event recovery 90.0 %)" in res.output
    assert "F2_multiplicative: separable_wm" in res.output
    assert "event recovery —" in res.output
    assert len(pd.read_csv(out)) == 4
    summary = json.loads((tmp_path / "wb.json").read_text())
    assert summary["rows"] == 4
    assert summary["sweep"] is False
    assert summary["best"][0]["method"] == "separable_wm"

    # The sweep forwards the strengths and groups the bests by lambda.
    seen.clear()

    def fake_sweep(**kwargs):
        seen.update(kwargs)
        return pd.DataFrame(
            {
                "interaction_lambda": [0.0, 0.0, 1.0, 1.0],
                "family": ["F6_interaction_dial"] * 4,
                "method": ["raw_linear", "separable_wm"] * 2,
                "nrmse_pct": [30.0, 10.0, 50.0, 25.0],
                "event_recovery_pct": [10.0, 80.0, 5.0, 60.0],
            }
        )

    monkeypatch.setattr(benchmarks, "benchmark_interaction_sweep", fake_sweep)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "world-benchmark",
            "--sweep",
            "--lambdas",
            "0,1",
            "--methods",
            "raw_linear,separable_wm",
            "--out",
            str(tmp_path / "sweep.csv"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["lambdas"] == [0.0, 1.0]
    assert seen["floor_clip_quantile"] == 0.0
    assert "0.0: separable_wm" in res.output
    assert "1.0: separable_wm" in res.output
    summary = json.loads((tmp_path / "sweep.json").read_text())
    assert summary["sweep"] is True

    # An unknown method is rejected before the harness runs.
    res = CliRunner().invoke(
        _build_cli(),
        ["world-benchmark", "--methods", "magic", "--out", str(tmp_path / "x.csv")],
    )
    assert res.exit_code != 0 and "unknown method" in res.output


@needs_click
def test_cli_screen_aq_flags_and_cleans_the_target(tmp_path):
    """`normet screen-aq` writes a cleaned table, the flags and their counts."""
    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    values = np.linspace(10.0, 20.0, 40)
    values[0] = -3.0
    values[10] = 999.0
    values[20:28] = 15.0
    frame = pd.DataFrame(
        {"date": pd.date_range("2024-01-01", periods=40, freq="h"), "NO2": values, "ws": 3.0}
    )
    src = tmp_path / "air.csv"
    frame.to_csv(src, index=False)
    out = tmp_path / "screen"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "screen-aq",
            str(src),
            "--target",
            "NO2",
            "--max-value",
            "500",
            "--flatline-window",
            "6",
            "--iqr-multiplier",
            "3",
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert (out / "cleaned.csv").exists() and (out / "flags.csv").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["n_rows"] == 40 and summary["n_clean"] == 40
    assert summary["counts"]["flag_negative"] == 1
    assert summary["counts"]["flag_above_max"] == 1
    assert summary["counts"]["flag_flatline"] == 8
    assert summary["counts"]["flag_any"] >= 10
    assert "flagged rows of 40" in res.output


@needs_click
def test_cli_lag_writes_acf_pacf_and_ccf(tmp_path):
    """`normet lag` diagnoses a series against a driver and writes the curves."""
    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    t = np.arange(240, dtype=float)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=240, freq="h"),
            "NO2": np.sin(2 * np.pi * t / 24.0),
            "temp": np.sin(2 * np.pi * (t + 6.0) / 24.0),
        }
    )
    src = tmp_path / "air.csv"
    frame.to_csv(src, index=False)
    out = tmp_path / "lag"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "lag",
            str(src),
            "--target",
            "NO2",
            "--driver",
            "temp",
            "--max-lag",
            "24",
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    for name in ("acf.csv", "pacf.csv", "ccf.csv", "summary.json"):
        assert (out / name).exists(), name
    summary = json.loads((out / "summary.json").read_text())
    assert summary["target"] == "NO2" and summary["driver"] == "temp"
    assert summary["band"] > 0 and summary["n"] > 0
    assert "suggested AR lag" in res.output
    assert "leads at lag" in res.output


@needs_click
def test_cli_figure_writes_a_print_sized_pdf(tmp_path):
    """`normet figure` lays a result out for print and writes the file."""
    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    frame = pd.DataFrame(
        {
            "observed": np.linspace(10.0, 20.0, 48),
            "normalised": np.linspace(9.0, 18.0, 48),
        },
        index=pd.date_range("2024-01-01", periods=48, freq="h"),
    )
    frame.index.name = "date"
    src = tmp_path / "normalised.csv"
    frame.to_csv(src)
    out = tmp_path / "figure.pdf"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(src),
            "--kind",
            "normalise",
            "--preset",
            "elsevier",
            "--format",
            "pdf",
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert out.exists() and out.read_bytes()[:4] == b"%PDF"
    assert "for Elsevier" in res.output


@needs_click
def test_cli_info_reports_the_foundation_dependencies():
    """`normet info` is where someone checks why the chronos-2 path is unavailable."""
    import json

    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.backends import backend_registry

    data = json.loads(CliRunner().invoke(_build_cli(), ["info"]).output)
    for pkg in ("chronos-forecasting", "torch"):
        assert pkg in data["optional"], pkg
    assert data["backends"] == backend_registry.available


@needs_click
def test_cli_split_csv_accepts_a_yaml_list():
    """`covariates: [t2m, blh]` in a config file arrives as a list, not a string."""
    from normet.app.cli import _split_csv

    assert _split_csv("t2m, blh ,u10") == ["t2m", "blh", "u10"]
    assert _split_csv(["t2m", "blh"]) == ["t2m", "blh"]
    assert _split_csv([0.1, 0.9]) == ["0.1", "0.9"]
    assert _split_csv(None) is None
    assert _split_csv("") is None


@needs_click
def test_cli_do_all_and_decompose_preserve_backend_default_n_samples(monkeypatch, tmp_path):
    """Omitting --n-samples must pass None so Chronos-2 keeps its safe default of 8."""
    import pandas as pd
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli

    src = tmp_path / "site.csv"
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=48, freq="h"),
            "PM2.5": range(48),
            "t2m": 10.0,
        }
    )
    df.to_csv(src, index=False)

    seen_do_all = []
    seen_decompose = []

    def _fake_do_all(*args, **kwargs):
        seen_do_all.append(kwargs.get("n_samples"))
        out = pd.DataFrame({"observed": [1.0], "normalised": [1.0]}, index=df["date"][:1])
        out.index.name = "date"
        return out, object(), df

    def _fake_decompose(*args, **kwargs):
        seen_decompose.append(kwargs.get("n_samples"))
        out = pd.DataFrame({"observed": [1.0], "emi_total": [1.0]}, index=df["date"][:1])
        out.index.name = "date"
        return out

    monkeypatch.setattr(normet, "do_all", _fake_do_all)
    monkeypatch.setattr(normet, "decompose", _fake_decompose)

    runner = CliRunner()
    r1 = runner.invoke(
        _build_cli(),
        [
            "do-all",
            str(src),
            "--target",
            "PM2.5",
            "--covariates",
            "t2m",
            "--backend",
            "chronos-2",
            "--out",
            str(tmp_path / "do_all.csv"),
        ],
    )
    assert r1.exit_code == 0, r1.output
    r2 = runner.invoke(
        _build_cli(),
        [
            "decompose",
            str(src),
            "--target",
            "PM2.5",
            "--covariates",
            "t2m",
            "--method",
            "meteorology",
            "--backend",
            "chronos-2",
            "--out",
            str(tmp_path / "decomp.csv"),
        ],
    )
    assert r2.exit_code == 0, r2.output
    assert seen_do_all == [None]
    assert seen_decompose == [None]


@needs_click
def test_cli_do_all_cross_fit_flags_reach_the_engine(monkeypatch, tmp_path):
    """`--cross-fit` and `--cv-folds` drive ``nm.crossfit_normalise`` through do_all."""
    import pandas as pd
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli

    src = tmp_path / "site.csv"
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=48, freq="h"),
            "NO2": range(48),
            "ws": 2.0,
        }
    )
    df.to_csv(src, index=False)
    seen: dict = {}

    def _fake_do_all(*args, **kwargs):
        seen.update(kwargs)
        out = pd.DataFrame({"observed": [1.0], "normalised": [1.0]}, index=df["date"][:1])
        out.index.name = "date"
        return out, object(), df

    monkeypatch.setattr(normet, "do_all", _fake_do_all)
    runner = CliRunner()
    base = [
        "do-all", str(src), "--target", "NO2", "--covariates", "ws",
        "--backend", "lightgbm", "--out", str(tmp_path / "out.csv"),
    ]  # fmt: skip
    res = runner.invoke(_build_cli(), base + ["--cross-fit", "--cv-folds", "3"])
    assert res.exit_code == 0, res.output
    assert seen["cross_fit"] is True and seen["cv_folds"] == 3

    res = runner.invoke(_build_cli(), base + ["--no-cross-fit"])
    assert res.exit_code == 0, res.output
    assert seen["cross_fit"] is False and seen["cv_folds"] == 3


@needs_click
def test_cli_deweather_icn_method_and_help(monkeypatch, tmp_path):
    """`normet deweather --method icn` routes through ICN-v1 and saves normet schema."""
    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    import normet.foundation as foundation
    from normet.app.cli import _build_cli
    from normet.foundation import ChronosEstimator, ICNResult

    runner = CliRunner()
    help_out = runner.invoke(_build_cli(), ["deweather", "--help"]).output
    assert "--method" in help_out
    assert "--estimate" in help_out
    assert "--pairing" in help_out
    assert "--point-estimate" in help_out
    assert "--debias" in help_out

    src = tmp_path / "site.csv"
    idx = pd.date_range("2024-01-01", periods=100, freq="h")
    df = pd.DataFrame({"date": idx, "PM2.5": np.linspace(10.0, 20.0, 100), "t2m": 5.0})
    df.to_csv(src, index=False)

    monkeypatch.setattr(ChronosEstimator, "_load_pipeline", lambda self: None)
    monkeypatch.setattr(
        ChronosEstimator,
        "covariate_sensitivity",
        lambda self, *a, **kw: {
            "mean_abs_shift": 1.2,
            "max_abs_shift": 2.0,
            "pct_of_prediction": 8.0,
        },
    )

    seen_designs = []

    def _fake_nic(self, frame, target, *, design=None, met_features=None, quantiles=None, **kw):
        seen_designs.append((design, list(frame.columns), quantiles))
        return ICNResult(
            level=pd.Series(np.full(len(frame), 12.0), index=frame.index, name="level"),
            paired=pd.Series(np.full(len(frame), 15.0), index=frame.index, name="paired"),
            weather_effect=pd.Series(
                np.zeros(len(frame)), index=frame.index, name="weather_effect"
            ),
            spread_by_source=pd.DataFrame({"anchor": 0.0, "mc": 0.0}, index=frame.index),
            hour_contrib=pd.Series(np.ones(len(frame), dtype=int), index=frame.index),
            diagnostics={"n_anchors": 2, "uncovered_hours": 0},
            observed=frame[target].rename("observed"),
            quantiles=pd.DataFrame({"q100": 10.0, "q500": 12.0, "q900": 14.0}, index=frame.index),
            paired_quantiles=pd.DataFrame(
                {"q100": 13.0, "q500": 15.0, "q900": 17.0}, index=frame.index
            ),
        )

    monkeypatch.setattr(ChronosEstimator, "normalise_in_context", _fake_nic)
    seen_debias = []

    def _fake_debias(result, frame, *, met_cols=None, seed=0, **kw):
        seen_debias.append((list(met_cols or []), seed))
        return result

    monkeypatch.setattr(foundation, "debias_icn_residuals", _fake_debias)

    out_csv = tmp_path / "icn.csv"
    res = runner.invoke(
        _build_cli(),
        [
            "deweather",
            str(src),
            "--target",
            "PM2.5",
            "--met-vars",
            "t2m",
            "--context-length",
            "48",
            "--prediction-length",
            "24",
            "--n-samples",
            "3",
            "--method",
            "icn",
            "--estimate",
            "paired",
            "--log-transform",
            "--pairing",
            "ratio",
            "--point-estimate",
            "quantile_mean",
            "--debias",
            "--out",
            str(out_csv),
        ],
    )
    assert res.exit_code == 0, res.output
    assert len(seen_designs) == 1
    design, cols, qs = seen_designs[0]
    assert design.intervene == "future_only"
    assert design.direction == "bidirectional"
    assert design.context_length == 48
    assert design.block_h == 24
    assert design.stride == 12
    assert design.log_transform is True
    assert design.paired_mode == "ratio"
    assert design.point_estimate == "quantile_mean"
    assert seen_debias == [(["t2m"], 7_654_321)]
    assert design.n_resamples == 3
    assert "hour_sin" in cols and "doy_cos" in cols
    assert qs == (0.1, 0.5, 0.9)
    saved = pd.read_csv(out_csv)
    assert list(saved.columns) == ["date", "observed", "normalised", "q100", "q500", "q900"]
    assert (saved["normalised"] == 15.0).all()

    bad = runner.invoke(
        _build_cli(),
        [
            "deweather",
            str(src),
            "--target",
            "PM2.5",
            "--met-vars",
            "t2m",
            "--method",
            "deweather",
            "--log-transform",
            "--out",
            str(tmp_path / "bad.csv"),
        ],
    )
    assert bad.exit_code != 0

    # Default `normet deweather` (without --method) now routes directly to ICN-v1.
    default_icn_csv = tmp_path / "default_icn.csv"
    res_def = runner.invoke(
        _build_cli(),
        [
            "deweather",
            str(src),
            "--target",
            "PM2.5",
            "--met-vars",
            "t2m",
            "--pairing",
            "ratio",
            "--out",
            str(default_icn_csv),
        ],
    )
    assert res_def.exit_code == 0, res_def.output
    assert len(seen_designs) == 2

    bad_pairing = runner.invoke(
        _build_cli(),
        [
            "deweather",
            str(src),
            "--target",
            "PM2.5",
            "--met-vars",
            "t2m",
            "--method",
            "deweather",
            "--pairing",
            "ratio",
            "--out",
            str(tmp_path / "bad_pairing.csv"),
        ],
    )
    assert bad_pairing.exit_code != 0
    assert "require --method icn" in bad_pairing.output


@needs_click
def test_cli_scm_chronos_backend(monkeypatch, tmp_path):
    """`normet scm --backend chronos` exposes and dispatches chronos backend."""
    import pandas as pd
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli

    runner = CliRunner()
    assert "chronos" in runner.invoke(_build_cli(), ["scm", "--help"]).output

    panel = tmp_path / "panel.csv"
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    pd.DataFrame(
        {
            "date": list(dates) * 2,
            "ID": ["T"] * 10 + ["D1"] * 10,
            "value": list(range(10)) + list(range(10)),
        }
    ).to_csv(panel, index=False)

    seen: list[str] = []

    def _fake_run_scm(**kw):
        seen.append(str(kw.get("scm_backend")))
        out = pd.DataFrame(
            {"observed": [1.0], "synthetic": [1.0], "effect": [0.0]},
            index=dates[:1],
        )
        out.index.name = "date"
        return out

    monkeypatch.setattr(normet, "run_scm", _fake_run_scm)
    out_csv = tmp_path / "scm_chronos.csv"
    r = runner.invoke(
        _build_cli(),
        [
            "scm",
            str(panel),
            "--treated",
            "T",
            "--cutoff",
            "2024-01-06",
            "--backend",
            "chronos",
            "--out",
            str(out_csv),
        ],
    )
    assert r.exit_code == 0, r.output
    assert seen == ["chronos"]


@needs_click
def test_cli_scm_jepa_backend_forwards_covariates_and_validates_them(monkeypatch, tmp_path):
    """`scm --backend jepa` names jepa and sends --covariates as met_cols.

    The JEPA fit has no default met columns, and its own donor ranking keeps
    only names present in the panel -- so the command refuses a missing or
    misspelt covariate rather than running a raw-outcome SCM.
    """
    import pandas as pd
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli

    runner = CliRunner()
    assert "jepa" in runner.invoke(_build_cli(), ["scm", "--help"]).output

    panel = tmp_path / "panel.csv"
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    pd.DataFrame(
        {
            "date": list(dates) * 2,
            "ID": ["T"] * 10 + ["D1"] * 10,
            "value": list(range(10)) * 2,
            "temp": [1.0] * 20,
            "ws": [2.0] * 20,
        }
    ).to_csv(panel, index=False)

    seen: dict[str, object] = {}

    def _fake_run_scm(**kw):
        seen.update(kw)
        out = pd.DataFrame(
            {"observed": [1.0], "synthetic": [1.0], "effect": [0.0]},
            index=dates[:1],
        )
        out.index.name = "date"
        return out

    monkeypatch.setattr(normet, "run_scm", _fake_run_scm)
    out_csv = tmp_path / "scm_jepa.csv"
    r = runner.invoke(
        _build_cli(),
        [
            "scm",
            str(panel),
            "--treated",
            "T",
            "--cutoff",
            "2024-01-06",
            "--backend",
            "jepa",
            "--covariates",
            "temp,ws",
            "--out",
            str(out_csv),
        ],
    )
    assert r.exit_code == 0, r.output
    assert seen["scm_backend"] == "jepa"
    assert seen["met_cols"] == ["temp", "ws"]

    missing = runner.invoke(
        _build_cli(),
        [
            "scm",
            str(panel),
            "--treated",
            "T",
            "--cutoff",
            "2024-01-06",
            "--backend",
            "jepa",
            "--out",
            str(out_csv),
        ],
    )
    assert missing.exit_code != 0
    assert "covariates" in missing.output.lower()

    absent = runner.invoke(
        _build_cli(),
        [
            "scm",
            str(panel),
            "--treated",
            "T",
            "--cutoff",
            "2024-01-06",
            "--backend",
            "jepa",
            "--covariates",
            "temp,humidity",
            "--out",
            str(out_csv),
        ],
    )
    assert absent.exit_code != 0
    assert "humidity" in absent.output


@needs_click
def test_cli_scm_bayes_forwards_draws_and_quotes_convergence(monkeypatch, tmp_path):
    """`scm --backend bayes` forwards the draws and echoes the convergence check.

    The simplex fit's bands are only as good as the chain, so the command
    prints r_hat, divergences and the convergence verdict beside the file.
    """
    import pandas as pd
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli

    runner = CliRunner()
    assert "bayes" in runner.invoke(_build_cli(), ["scm", "--help"]).output

    panel = tmp_path / "panel.csv"
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    pd.DataFrame(
        {
            "date": list(dates) * 2,
            "ID": ["T"] * 10 + ["D1"] * 10,
            "value": list(range(10)) * 2,
        }
    ).to_csv(panel, index=False)

    seen: dict[str, object] = {}

    def _fake_run_scm(**kw):
        seen.update(kw)
        out = pd.DataFrame(
            {
                "observed": [1.0],
                "synthetic": [1.0],
                "synthetic_low": [0.5],
                "synthetic_high": [1.5],
                "effect": [0.0],
            },
            index=dates[:1],
        )
        out.index.name = "date"
        out.attrs["mcmc_diagnostics"] = {
            "max_r_hat": 1.01,
            "n_divergences": 0,
            "converged": True,
        }
        return out

    monkeypatch.setattr(normet, "run_scm", _fake_run_scm)
    out_csv = tmp_path / "scm_bayes.csv"
    r = runner.invoke(
        _build_cli(),
        [
            "scm",
            str(panel),
            "--treated",
            "T",
            "--cutoff",
            "2024-01-06",
            "--backend",
            "bayes",
            "--draws",
            "250",
            "--out",
            str(out_csv),
        ],
    )
    assert r.exit_code == 0, r.output
    assert seen["scm_backend"] == "bayes"
    assert seen["draws"] == 250
    assert "max r_hat=1.010" in r.output
    assert "converged=True" in r.output
    frame = pd.read_csv(out_csv)
    assert {"observed", "synthetic_low", "synthetic_high"} <= set(frame.columns)

    # The draws dial belongs to the Bayesian fit alone: another backend that
    # accepts it silently would suggest it did something with it.
    refused = runner.invoke(
        _build_cli(),
        [
            "scm",
            str(panel),
            "--treated",
            "T",
            "--cutoff",
            "2024-01-06",
            "--backend",
            "ascm",
            "--draws",
            "250",
            "--out",
            str(out_csv),
        ],
    )
    assert refused.exit_code != 0
    assert "--draws is only supported" in refused.output


@needs_click
def test_cli_select_donors_ranks_by_jepa_latent_dynamics(monkeypatch, tmp_path):
    """`select-donors --method jepa` forwards the meteorological columns.

    The JEPA ranking has no default meteorology and keeps only names present
    in the panel, so a missing or misspelt column is refused rather than
    silently ranking on the raw outcome.
    """
    import pandas as pd
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli

    panel = tmp_path / "panel.csv"
    dates = pd.date_range("2023-01-01", periods=200, freq="D")
    pd.DataFrame(
        {
            "date": list(dates) * 3,
            "ID": ["T"] * 200 + ["A"] * 200 + ["B"] * 200,
            "value": list(range(200)) * 3,
            "temp": [1.0] * 600,
            "ws": [2.0] * 600,
        }
    ).to_csv(panel, index=False)

    seen: dict[str, object] = {}

    def fake_select(df, **kw):
        seen.update(kw)
        return pd.DataFrame(
            {
                "unit": ["A", "B"],
                "similarity": [0.8, 0.4],
                "rank": [1, 2],
                "selected": [True, True],
                "weight": [0.7, 0.3],
            }
        )

    monkeypatch.setattr(normet, "jepa_select_donors", fake_select)
    out_csv = tmp_path / "donors.csv"
    runner = CliRunner()
    r = runner.invoke(
        _build_cli(),
        [
            "select-donors",
            str(panel),
            "--treated",
            "T",
            "--cutoff",
            "2023-06-01",
            "--method",
            "jepa",
            "--met-vars",
            "temp,ws",
            "--out",
            str(out_csv),
        ],
    )
    assert r.exit_code == 0, r.output
    assert seen["met_cols"] == ["temp", "ws"]
    assert seen["treated_unit"] == "T"
    assert "2 units ranked" in r.output
    assert list(pd.read_csv(out_csv).columns) == [
        "unit",
        "similarity",
        "rank",
        "selected",
        "weight",
    ]

    missing = runner.invoke(
        _build_cli(),
        [
            "select-donors",
            str(panel),
            "--treated",
            "T",
            "--cutoff",
            "2023-06-01",
            "--method",
            "jepa",
            "--out",
            str(out_csv),
        ],
    )
    assert missing.exit_code != 0
    assert "--met-vars is required" in missing.output

    absent = runner.invoke(
        _build_cli(),
        [
            "select-donors",
            str(panel),
            "--treated",
            "T",
            "--cutoff",
            "2023-06-01",
            "--method",
            "jepa",
            "--met-vars",
            "temp,humidity",
            "--out",
            str(out_csv),
        ],
    )
    assert absent.exit_code != 0
    assert "humidity" in absent.output


@needs_click
def test_cli_scm_donut_refits_across_the_radii(monkeypatch, tmp_path):
    """`scm-donut` parses the radii and forwards the estimator dials."""
    import pandas as pd
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli

    panel = tmp_path / "panel.csv"
    dates = pd.date_range("2023-01-01", periods=50, freq="D")
    pd.DataFrame(
        {
            "date": list(dates) * 3,
            "ID": ["T"] * 50 + ["A"] * 50 + ["B"] * 50,
            "value": [1.0] * 150,
            "lat": [51.5] * 150,
            "lon": [0.1] * 150,
        }
    ).to_csv(panel, index=False)

    seen: dict[str, object] = {}

    def fake_donut(df, **kw):
        seen.update(kw)
        return pd.DataFrame(
            {
                "spec": ["all", "donut>=25km", "donut>=50km"],
                "radius_km": [0.0, 25.0, 50.0],
                "transport_screened": [False, False, False],
                "n_donors": [2, 2, 2],
                "n_dropped": [0, 0, 0],
                "att": [1.0, 1.1, 1.2],
            }
        )

    monkeypatch.setattr(normet, "donut_hole_sensitivity", fake_donut)
    out_csv = tmp_path / "donut.csv"
    r = CliRunner().invoke(
        _build_cli(),
        [
            "scm-donut",
            str(panel),
            "--treated",
            "T",
            "--cutoff",
            "2023-02-01",
            "--radii",
            "0,25,50",
            "--backend",
            "sdid",
            "--min-donors",
            "2",
            "--out",
            str(out_csv),
        ],
    )
    assert r.exit_code == 0, r.output
    assert seen["radii_km"] == [0.0, 25.0, 50.0]
    assert seen["scm_backend"] == "sdid"
    assert seen["min_donors"] == 2
    assert seen["lat_col"] == "lat" and seen["lon_col"] == "lon"
    assert "3 specifications" in r.output
    assert len(pd.read_csv(out_csv)) == 3


@needs_click
def test_cli_honest_did_forwards_the_restriction_and_writes_the_grid(monkeypatch, tmp_path):
    """`honest-did` forwards the restriction class and writes one row per M.

    The engine is the library's own (the fake records the call and delegates),
    so the written table is the real sensitivity grid.
    """
    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    import normet.causal as causal
    from normet.app.cli import _build_cli

    dates = pd.date_range("2023-01-01", periods=60, freq="D")
    synthetic = 10.0 + 0.2 * np.sin(np.arange(60) / 3.0)
    observed = synthetic.copy()
    observed[30:] -= 2.0
    fit = tmp_path / "scm.csv"
    pd.DataFrame({"date": dates, "observed": observed, "synthetic": synthetic}).to_csv(
        fit, index=False
    )

    real = causal.honest_did_bounds
    seen: dict[str, object] = {}

    def fake_bounds(synth, cutoff, **kwargs):
        seen["cutoff"] = cutoff
        seen.update(kwargs)
        return real(synth, cutoff, **kwargs)

    monkeypatch.setattr(causal, "honest_did_bounds", fake_bounds)

    out = tmp_path / "honest.csv"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "honest-did",
            str(fit),
            "--cutoff",
            "2023-01-31",
            "--method",
            "smoothness",
            "--m-grid",
            "0,0.5,1",
            "--ci-level",
            "0.9",
            "--se",
            "0.4",
            "--maxlags",
            "2",
            "--horizon",
            "20",
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["cutoff"] == "2023-01-31"
    assert seen["method"] == "smoothness"
    assert seen["m_grid"] == [0.0, 0.5, 1.0]
    assert seen["ci_level"] == 0.9
    assert seen["se"] == 0.4
    assert seen["maxlags"] == 2
    assert seen["horizon"] == 20
    assert "smoothness" in res.output and "breakdown M" in res.output
    table = pd.read_csv(out)
    assert list(table.columns) == [
        "M",
        "id_low",
        "id_high",
        "ci_low",
        "ci_high",
        "contains_zero_id",
        "contains_zero_ci",
    ]
    assert table["M"].tolist() == [0.0, 0.5, 1.0]

    # A table without the date column is a usage error, not a traceback.
    odd = tmp_path / "scm_odd.csv"
    pd.DataFrame({"when": dates, "observed": observed, "synthetic": synthetic}).to_csv(
        odd, index=False
    )
    bad = CliRunner().invoke(
        _build_cli(),
        ["honest-did", str(odd), "--cutoff", "2023-01-31", "--out", str(tmp_path / "x.csv")],
    )
    assert bad.exit_code != 0
    assert "no 'date' column" in bad.output


@needs_click
def test_cli_world_model_saves_the_archive_for_the_rollout(monkeypatch, tmp_path):
    """`world-model --model-out` writes the archive the rollout loads back."""
    from pathlib import Path
    from types import SimpleNamespace

    import pandas as pd
    from click.testing import CliRunner

    import normet.world_model as world_model_pkg
    from normet.app.cli import _build_cli

    dates = pd.date_range("2023-01-01", periods=40, freq="D")
    table = tmp_path / "table.csv"
    pd.DataFrame({"date": dates, "value": 10.0, "ws": 2.0}).to_csv(table, index=False)

    saved: dict[str, Path] = {}

    class FakeModel:
        def normalise(self, df, **kwargs):
            frame = pd.DataFrame(
                {"observed": 10.0, "normalised": 9.0, "factual": 9.0}, index=df.index
            )
            return SimpleNamespace(
                df=frame,
                species=["value"],
                separability_gain={"rho_lb_reduction": 0.1},
            )

        def save(self, path):
            Path(path).write_text("archive")
            saved["path"] = Path(path)
            return Path(path)

    monkeypatch.setattr(world_model_pkg, "fit_world_model", lambda *args, **kwargs: FakeModel())

    out = tmp_path / "normalised.csv"
    archive = tmp_path / "model.json.gz"
    summary = tmp_path / "summary.json"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "world-model",
            str(table),
            "--target",
            "value",
            "--met",
            "ws",
            "--model-out",
            str(archive),
            "--out",
            str(out),
            "--summary",
            str(summary),
        ],
    )
    assert res.exit_code == 0, res.output
    assert saved["path"] == archive and archive.exists()
    assert json.loads(summary.read_text())["model_path"] == str(archive)
    assert "model ->" in res.output


@needs_click
def test_cli_world_rollout_forwards_the_window_and_the_what_ifs(monkeypatch, tmp_path):
    """`world-rollout` parses the shifts, forwards the window and writes the wide blocks."""
    from types import SimpleNamespace

    import pandas as pd
    from click.testing import CliRunner

    import normet.world_model.latent_wm as latent
    from normet.app.cli import _build_cli

    dates = pd.date_range("2023-02-01", periods=3, freq="D")
    table = tmp_path / "table.csv"
    pd.DataFrame({"date": dates, "value": 10.0, "ws": 2.0}).to_csv(table, index=False)
    scenario = tmp_path / "scenario.csv"
    pd.DataFrame({"date": dates, "ws": 4.0}).to_csv(scenario, index=False)
    archive = tmp_path / "model.json.gz"
    archive.write_text("archive")

    seen: dict[str, object] = {}

    class FakeModel:
        @classmethod
        def load(cls, path):
            seen["model"] = str(path)
            return cls()

        def counterfactual_rollout(self, df, **kwargs):
            seen.update(kwargs)
            idx = pd.DatetimeIndex(dates)
            actual = pd.DataFrame({"value": [10.0, 11.0, 12.0]}, index=idx)
            cf = pd.DataFrame({"value": [9.0, 9.5, 10.0]}, index=idx)
            p10 = pd.DataFrame({"value": [8.0, 8.5, 9.0]}, index=idx)
            p90 = pd.DataFrame({"value": [10.0, 10.5, 11.0]}, index=idx)
            return SimpleNamespace(
                actual=actual,
                counterfactual=cf,
                difference=actual - cf,
                species=["value"],
                start=idx[0],
                end=idx[-1],
                summary_metrics={
                    "primary_species": "value",
                    "n_steps": 3,
                    "mean_actual": 11.0,
                    "mean_counterfactual": 9.5,
                    "mean_diff": 1.5,
                    "pct_change": -13.6,
                    "peak_actual": 12.0,
                    "peak_counterfactual": 10.0,
                    "decode_clamp_fraction": 0.0,
                },
                separability_certificate={
                    "latent_rc_score": 0.05,
                    "latent_rho_lb": 0.1,
                    "raw_rho_lb": 0.3,
                    "rho_lb_reduction": 0.66,
                    "reliable": True,
                },
                counterfactual_p10=p10,
                counterfactual_p90=p90,
            )

    monkeypatch.setattr(latent, "SeparableWorldModel", FakeModel)

    out = tmp_path / "rollout.csv"
    summary = tmp_path / "rollout.json"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "world-rollout",
            str(table),
            "--model",
            str(archive),
            "--start",
            "2023-02-01",
            "--end",
            "2023-02-03",
            "--scenario",
            str(scenario),
            "--shift",
            "ws=*1.8",
            "--shift",
            "temp=+2",
            "--species-scale",
            "value=0.8",
            "--disturbance-scale",
            "0",
            "--no-ar-carryover",
            "--n-boot",
            "40",
            "--block-hours",
            "12",
            "--seed",
            "5",
            "--out",
            str(out),
            "--summary",
            str(summary),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["model"] == str(archive)
    assert seen["start"] == "2023-02-01" and seen["end"] == "2023-02-03"
    assert seen["met_shifts"] == {"ws": ("*", 1.8), "temp": ("+", 2.0)}
    assert seen["species_scale"] == {"value": 0.8}
    assert seen["disturbance_scale"] == 0.0
    assert seen["ar_carryover"] is False
    assert seen["n_boot"] == 40 and seen["block_hours"] == 12 and seen["seed"] == 5
    assert isinstance(seen["weather_scenario"].index, pd.DatetimeIndex)
    assert "1 species × 3 steps" in res.output and "mean diff=+1.500" in res.output
    wide = pd.read_csv(out)
    assert list(wide.columns) == [
        "date",
        "value_actual",
        "value_counterfactual",
        "value_difference",
        "value_p10",
        "value_p90",
    ]
    assert wide["value_difference"].tolist() == [1.0, 1.5, 2.0]
    data = json.loads(summary.read_text())
    assert data["met_shifts"] == {"ws": ["*", 1.8], "temp": ["+", 2.0]}
    assert data["species_scale"] == {"value": 0.8}
    assert data["n_steps"] == 3
    assert data["separability_certificate"]["reliable"] is True

    bad = CliRunner().invoke(
        _build_cli(),
        [
            "world-rollout",
            str(table),
            "--model",
            str(archive),
            "--start",
            "2023-02-01",
            "--end",
            "2023-02-03",
            "--shift",
            "ws*1.8",
            "--out",
            str(tmp_path / "bad.csv"),
        ],
    )
    assert bad.exit_code != 0
    assert "COL=" in bad.output


@needs_click
def test_cli_scm_staggered_forwards_each_units_cutoff(monkeypatch, tmp_path):
    """`scm-staggered` parses named cutoffs and forwards the pooled dials."""
    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    import normet.causal as causal
    from normet.app.cli import _build_cli

    dates = pd.date_range("2023-01-01", periods=120, freq="D")
    rng = np.random.default_rng(5)
    rows = []
    for unit, cutoff in (("T1", 60), ("T2", 90)):
        values = 10.0 + rng.normal(0, 0.1, len(dates))
        values[cutoff:] -= 2.0
        rows.append(pd.DataFrame({"date": dates, "ID": unit, "value": values}))
    for unit in ("A", "B", "C"):
        rows.append(
            pd.DataFrame(
                {"date": dates, "ID": unit, "value": 10.0 + rng.normal(0, 0.1, len(dates))}
            )
        )
    panel = tmp_path / "staggered.csv"
    pd.concat(rows).to_csv(panel, index=False)

    real = causal.run_scm_staggered
    seen: dict[str, object] = {}

    def fake_staggered(df, **kwargs):
        seen.update(kwargs)
        return real(df, **kwargs)

    monkeypatch.setattr(causal, "run_scm_staggered", fake_staggered)

    out = tmp_path / "summary.csv"
    events = tmp_path / "events.csv"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "scm-staggered",
            str(panel),
            "--treated",
            "T1,T2",
            "--cutoffs",
            "T1=2023-03-02,T2=2023-04-01",
            "--backend",
            "scm",
            "--post-agg",
            "mean",
            "--include-not-yet-treated",
            "--horizon",
            "20",
            "--max-permutations",
            "20",
            "--seed",
            "3",
            "--events-out",
            str(events),
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["treated_units"] == ["T1", "T2"]
    assert seen["cutoff_dates"] == {"T1": "2023-03-02", "T2": "2023-04-01"}
    assert seen["include_not_yet_treated"] is True
    assert seen["horizon"] == 20
    assert seen["max_permutations"] == 20
    assert seen["random_state"] == 3
    assert seen["scm_backend"] == "scm"
    assert "2 units" in res.output and "pooled effect" in res.output
    summary = pd.read_csv(out)
    assert list(summary["unit"]) == ["T1", "T2", "mean", "median"]
    assert events.exists() and len(pd.read_csv(events)) > 0
    # The event study is indexed by event time; the file must carry that column.
    assert "event_time" in pd.read_csv(events).columns

    # Positional cutoffs must match the treated units one for one.
    bad = CliRunner().invoke(
        _build_cli(),
        [
            "scm-staggered",
            str(panel),
            "--treated",
            "T1,T2",
            "--cutoffs",
            "2023-03-02",
            "--out",
            str(tmp_path / "x.csv"),
        ],
    )
    assert bad.exit_code != 0


@needs_click
def test_cli_scm_screen_forwards_the_geometric_cuts(monkeypatch, tmp_path):
    """`scm-screen` forwards the distance window, sectors and sector count.

    The default donor pool is every non-treated unit, and the summary's
    ``drop_reason`` column is what the app shows beside each unit.
    """
    import pandas as pd
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli

    panel = tmp_path / "panel.csv"
    dates = pd.date_range("2023-01-01", periods=50, freq="D")
    pd.DataFrame(
        {
            "date": list(dates) * 3,
            "ID": ["T"] * 50 + ["A"] * 50 + ["B"] * 50,
            "value": [1.0] * 150,
            "lat": [51.5] * 150,
            "lon": [0.1] * 150,
        }
    ).to_csv(panel, index=False)

    seen: dict[str, object] = {}

    def fake_screen(df, donors, treated, **kw):
        seen["donors"] = donors
        seen["treated"] = treated
        seen.update(kw)
        return {
            "kept_donors": ["B"],
            "dropped_donors": ["A"],
            "reasons": {"A": ["within_donut"]},
            "summary": pd.DataFrame(
                {
                    "donor": ["A", "B"],
                    "distance_km": [1.0, 30.0],
                    "bearing_deg": [0.0, 90.0],
                    "sector": ["N", "E"],
                    "kept": [False, True],
                    "drop_reason": ["within_donut", ""],
                }
            ).set_index("donor"),
        }

    monkeypatch.setattr(normet, "screen_donors", fake_screen)
    out_csv = tmp_path / "screen.csv"
    r = CliRunner().invoke(
        _build_cli(),
        [
            "scm-screen",
            str(panel),
            "--treated",
            "T",
            "--min-distance-km",
            "5",
            "--max-distance-km",
            "100",
            "--exclude-sectors",
            "N,NE",
            "--n-sectors",
            "6",
            "--lat-col",
            "lat",
            "--lon-col",
            "lon",
            "--out",
            str(out_csv),
        ],
    )
    assert r.exit_code == 0, r.output
    assert seen["donors"] == ["A", "B"]
    assert seen["treated"] == "T"
    assert seen["min_distance_km"] == 5.0
    assert seen["max_distance_km"] == 100.0
    assert seen["exclude_sectors"] == ["N", "NE"]
    assert seen["n_sectors"] == 6
    assert seen["lat_col"] == "lat" and seen["lon_col"] == "lon"
    assert "kept 1/2 donors" in r.output
    assert "dropped: A (within_donut)" in r.output
    written = pd.read_csv(out_csv)
    assert len(written) == 2 and "drop_reason" in written.columns


@needs_click
def test_cli_prepare_panel_densifies_and_reports_the_ratio(monkeypatch, tmp_path):
    """`prepare-panel` forwards its dials and quotes the densified counts."""
    import pandas as pd
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli

    panel = tmp_path / "panel.csv"
    pd.DataFrame(
        {
            "date": ["2023-01-01", "2023-01-02", "2023-01-01", "2023-01-02"],
            "ID": ["T", "T", "A", "A"],
            "value": [1.0, 1.0, 2.0, 2.0],
        }
    ).to_csv(panel, index=False)

    seen: dict[str, object] = {}

    def fake_prepare(df, **kw):
        seen.update(kw)
        out = pd.DataFrame(
            {
                "date": ["2023-01-01", "2023-01-02"] * 2,
                "ID": ["T", "T", "A", "A"],
                "value": [1.0, 1.0, 2.0, 2.0],
            }
        )
        out.attrs["donor_ratio"] = 0.25
        return out

    monkeypatch.setattr(normet, "prepare_panel", fake_prepare)
    out_csv = tmp_path / "prepared.csv"
    r = CliRunner().invoke(
        _build_cli(),
        [
            "prepare-panel",
            str(panel),
            "--treated",
            "T",
            "--cutoff",
            "2023-01-02",
            "--min-coverage",
            "0.5",
            "--freq",
            "W",
            "--no-split-interpolation",
            "--out",
            str(out_csv),
        ],
    )
    assert r.exit_code == 0, r.output
    assert seen["min_coverage"] == 0.5
    assert seen["freq"] == "W"
    assert seen["split_interpolation"] is False
    assert seen["treated_unit"] == "T"
    assert "2 units, 2 rows/unit, donor_ratio=0.25" in r.output
    assert len(pd.read_csv(out_csv)) == 4


@needs_click
def test_cli_scm_mlscm_forwards_the_automl_dials(monkeypatch, tmp_path):
    """`scm --backend mlscm` sends the AutoML backend and JSON settings.

    ``run_scm`` pops ``backend`` for mlscm and forwards ``model_config`` to
    ``build_model``; the CLI must not accept either dial for another backend.
    """
    import pandas as pd
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli

    runner = CliRunner()
    help_text = runner.invoke(_build_cli(), ["scm", "--help"]).output
    assert "--ml-backend" in help_text and "--model-config" in help_text

    panel = tmp_path / "panel.csv"
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    pd.DataFrame(
        {"date": list(dates) * 2, "ID": ["T"] * 10 + ["D1"] * 10, "value": list(range(10)) * 2}
    ).to_csv(panel, index=False)
    calls: list[dict[str, object]] = []

    def _fake_run_scm(**kw):
        calls.append(kw)
        out = pd.DataFrame(
            {"observed": [1.0], "synthetic": [1.0], "effect": [0.0]}, index=dates[:1]
        )
        out.index.name = "date"
        return out

    monkeypatch.setattr(normet, "run_scm", _fake_run_scm)
    base = ["scm", str(panel), "--treated", "T", "--cutoff", "2024-01-06"]
    out_csv = str(tmp_path / "scm_ml.csv")
    r = runner.invoke(
        _build_cli(),
        base
        + [
            "--backend",
            "mlscm",
            "--ml-backend",
            "lightgbm",
            "--model-config",
            '{"max_iter": 5}',
            "--out",
            out_csv,
        ],
    )
    assert r.exit_code == 0, r.output
    assert calls[-1]["backend"] == "lightgbm"
    assert calls[-1]["model_config"] == {"max_iter": 5}

    # The defaults leave both keys absent, so an unconfigured mlscm fit is
    # unchanged.
    r = runner.invoke(_build_cli(), base + ["--backend", "mlscm", "--out", out_csv])
    assert r.exit_code == 0, r.output
    assert "backend" not in calls[-1] and "model_config" not in calls[-1]

    bad = runner.invoke(
        _build_cli(), base + ["--backend", "scm", "--ml-backend", "flaml", "--out", out_csv]
    )
    assert bad.exit_code != 0
    assert "mlscm" in bad.output


@needs_click
def test_cli_events_jepa_scores_the_table_and_writes_the_strip(tmp_path):
    """`events --method jepa` fits the latent model and writes its strip.

    The strip goes beside events.csv from the same fit, carrying the sorted
    dates, the innovation z-scores and the threshold constant -- the app's
    score strip reads it back instead of refitting JEPA in the bridge.
    """
    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    rng = np.random.default_rng(77)
    n = 400
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    t = np.arange(n)
    temp = 2.0 * np.sin(2 * np.pi * t / 365.0)
    value = 10.0 + 0.5 * temp + rng.normal(0.0, 0.2, n)
    value[300:] += 6.0
    # Written out of order to prove the command sorts before scoring.
    frame = pd.DataFrame({"date": dates, "value": value, "temp": temp}).sample(
        frac=1.0, random_state=3
    )
    panel = tmp_path / "record.csv"
    frame.to_csv(panel, index=False)
    out_csv = tmp_path / "events.csv"
    runner = CliRunner()
    r = runner.invoke(
        _build_cli(),
        [
            "events",
            str(panel),
            "--value-col",
            "value",
            "--method",
            "jepa",
            "--covariates",
            "temp",
            "--k",
            "3",
            "--out",
            str(out_csv),
        ],
    )
    assert r.exit_code == 0, r.output
    events = pd.read_csv(out_csv)
    assert list(events.columns) == ["start", "end", "n", "max_score", "mean_score"]
    strip = pd.read_csv(tmp_path / "events_scores.csv")
    assert list(strip.columns) == ["date", "score", "threshold"]
    assert strip["date"].is_monotonic_increasing
    assert len(strip) == n
    assert (strip["threshold"] == 3.0).all()

    missing = runner.invoke(
        _build_cli(),
        ["events", str(panel), "--value-col", "value", "--method", "jepa", "--out", str(out_csv)],
    )
    assert missing.exit_code != 0
    assert "covariates" in missing.output.lower()

    unknown = runner.invoke(
        _build_cli(),
        [
            "events",
            str(panel),
            "--value-col",
            "value",
            "--method",
            "jepa",
            "--covariates",
            "temp,humidity",
            "--out",
            str(out_csv),
        ],
    )
    assert unknown.exit_code != 0
    assert "humidity" in unknown.output


@needs_click
def test_cli_impute_backtest_events_and_model_path(monkeypatch, tmp_path):
    """Test new CLI commands (`impute`, `backtest`, `events`) and `--model-path`."""
    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    import normet
    import normet.foundation.operators as ops_mod
    from normet.app.cli import _build_cli
    from normet.foundation import ChronosEstimator, QuantileCalibration

    runner = CliRunner()
    top_help = runner.invoke(_build_cli(), ["--help"]).output
    for cmd in ("impute", "backtest", "events"):
        assert cmd in top_help

    idx = pd.date_range("2024-01-01", periods=60, freq="h")
    vals = np.linspace(10.0, 20.0, 60)
    vals_gap = vals.copy()
    vals_gap[20:23] = np.nan
    src = tmp_path / "series.csv"
    pd.DataFrame({"date": idx, "PM2.5": vals_gap, "t2m": 8.0}).to_csv(src, index=False)

    ckpt_dir = tmp_path / "saved_ckpt"
    ckpt_dir.mkdir()
    loaded_paths: list[str] = []

    def _fake_load(cls, path, device=None):
        loaded_paths.append(str(path))
        return cls(device=device or "cpu", context_length=12, prediction_length=6)

    monkeypatch.setattr(ChronosEstimator, "load", classmethod(_fake_load))
    monkeypatch.setattr(ChronosEstimator, "_load_pipeline", lambda self: None)

    seen_impute: dict[str, object] = {}

    def _fake_cal(est, frame, target, anchor, *, quantiles=None, covariates=None, **kw):
        return QuantileCalibration(
            levels=(0.9,),
            threshold=[1.0],
            half_width_factor=[1.0],
            coverage=pd.DataFrame(),
            warnings=(),
            method="constant",
            n_points=10,
            n_blocks=1,
        )

    def _fake_impute(
        self,
        frame,
        target,
        *,
        covariates=None,
        direction="bidirectional",
        quantiles=None,
        max_gap=None,
        calibration=None,
        **kw,
    ):
        seen_impute.update(
            direction=direction,
            max_gap=max_gap,
            calibrated=calibration is not None,
            covariates=list(covariates or []),
        )
        return pd.DataFrame(
            {
                "observed": frame[target].to_numpy(dtype=float),
                "imputed": np.linspace(10.0, 20.0, len(frame)),
                "is_imputed": np.isnan(frame[target].to_numpy(dtype=float)),
                "lower": np.linspace(9.0, 19.0, len(frame)),
                "upper": np.linspace(11.0, 21.0, len(frame)),
            },
            index=frame.index,
        )

    monkeypatch.setattr(normet.foundation, "calibrate_quantiles", _fake_cal)
    monkeypatch.setattr(ChronosEstimator, "impute", _fake_impute)

    imp_out = tmp_path / "imputed.csv"
    r_imp = runner.invoke(
        _build_cli(),
        [
            "impute",
            str(src),
            "--target",
            "PM2.5",
            "--met-vars",
            "t2m",
            "--direction",
            "forward",
            "--max-gap",
            "6",
            "--calibrate",
            "--model-path",
            str(ckpt_dir),
            "--out",
            str(imp_out),
        ],
    )
    assert r_imp.exit_code == 0, r_imp.output
    assert loaded_paths[-1] == str(ckpt_dir)
    assert seen_impute == {
        "direction": "forward",
        "max_gap": 6,
        "calibrated": True,
        "covariates": ["t2m"],
    }
    assert pd.read_csv(imp_out)["is_imputed"].sum() == 3

    # Backtest
    seen_bt: dict[str, object] = {}

    def _fake_backtest(
        self,
        frame,
        target,
        *,
        covariates=None,
        horizon=None,
        stride=None,
        calibrate=False,
        calibration_frac=0.5,
        **kw,
    ):
        seen_bt.update(
            horizon=horizon, stride=stride, calibrate=calibrate, calibration_frac=calibration_frac
        )
        return {
            "predictions": pd.DataFrame(
                {
                    "anchor_idx": [0],
                    "anchor": [frame.index[12]],
                    "date": [frame.index[12]],
                    "lead": [1],
                    "observed": [12.0],
                    "q10": [11.0],
                    "q50": [12.0],
                    "q90": [13.0],
                    "pit": [0.5],
                }
            ),
            "by_lead": pd.DataFrame(
                {
                    "lead": [1, 2],
                    "crps": [0.4, 0.5],
                    "crps_skill": [0.2, 0.15],
                    "mae": [0.3, 0.4],
                    "rmse": [0.4, 0.5],
                    "bias": [0.0, 0.0],
                    "pit_ks_stat": [0.08, 0.09],
                    "coverage_80": [0.80, 0.82],
                }
            ),
            "summary": {
                "crps": 0.45,
                "crps_skill": 0.18,
                "mae": 0.35,
                "pit_ks_stat": 0.085,
                "coverage_80": 0.81,
            },
            "calibration": None,
            "calibrated_summary": {"coverage_80": 0.83} if calibrate else None,
        }

    monkeypatch.setattr(ChronosEstimator, "backtest", _fake_backtest)
    bt_out = tmp_path / "by_lead.csv"
    bt_preds = tmp_path / "preds.csv"
    r_bt = runner.invoke(
        _build_cli(),
        [
            "backtest",
            str(src),
            "--target",
            "PM2.5",
            "--met-vars",
            "t2m",
            "--horizon",
            "12",
            "--stride",
            "6",
            "--calibrate",
            "--calibration-frac",
            "0.4",
            "--predictions-out",
            str(bt_preds),
            "--out",
            str(bt_out),
        ],
    )
    assert r_bt.exit_code == 0, r_bt.output
    assert seen_bt == {"horizon": 12, "stride": 6, "calibrate": True, "calibration_frac": 0.4}
    assert bt_out.exists() and bt_preds.exists()
    assert "calibrated cov80=" in r_bt.output

    # Events: classical IQR + chronos adaptive
    ev_src = tmp_path / "events_in.csv"
    ev_vals = np.full(60, 10.0)
    ev_vals[30:33] = 80.0
    pd.DataFrame({"date": idx, "PM2.5": ev_vals, "t2m": 5.0}).to_csv(ev_src, index=False)

    ev_iqr = tmp_path / "events_iqr.csv"
    r_ev_iqr = runner.invoke(
        _build_cli(),
        ["events", str(ev_src), "--value-col", "PM2.5", "--method", "iqr", "--out", str(ev_iqr)],
    )
    assert r_ev_iqr.exit_code == 0, r_ev_iqr.output
    assert ev_iqr.exists()

    bad_ev = runner.invoke(
        _build_cli(),
        [
            "events",
            str(ev_src),
            "--value-col",
            "PM2.5",
            "--method",
            "iqr",
            "--adaptive",
            "--out",
            str(tmp_path / "bad_ev.csv"),
        ],
    )
    assert bad_ev.exit_code != 0

    seen_ev: dict[str, object] = {}

    def _fake_chronos_events(
        est, frame, col, *, alpha=0.05, min_length=1, direction="both", adaptive=False, **kw
    ):
        seen_ev.update(
            col=col, alpha=alpha, min_length=min_length, direction=direction, adaptive=adaptive
        )
        return pd.DataFrame(
            {
                "start": [frame.index[30]],
                "end": [frame.index[32]],
                "n": [3],
                "direction": ["high"],
                "max_surprise": [9.5],
                "mean_surprise": [8.1],
                "mean_residual": [50.0],
            }
        )

    monkeypatch.setattr(ops_mod, "detect_chronos_events", _fake_chronos_events)
    monkeypatch.setattr(normet.foundation, "detect_chronos_events", _fake_chronos_events)
    ev_ch = tmp_path / "events_chronos.csv"
    r_ev_ch = runner.invoke(
        _build_cli(),
        [
            "events",
            str(ev_src),
            "--value-col",
            "PM2.5",
            "--method",
            "chronos",
            "--covariates",
            "t2m",
            "--alpha",
            "0.01",
            "--min-length",
            "2",
            "--direction",
            "high",
            "--adaptive",
            "--model-path",
            str(ckpt_dir),
            "--out",
            str(ev_ch),
        ],
    )
    assert r_ev_ch.exit_code == 0, r_ev_ch.output
    assert seen_ev == {
        "col": "PM2.5",
        "alpha": 0.01,
        "min_length": 2,
        "direction": "high",
        "adaptive": True,
    }

    # `--model-path` on `scm` (valid on chronos, rejected otherwise)
    panel = tmp_path / "panel.csv"
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    pd.DataFrame(
        {"date": list(dates) * 2, "ID": ["T"] * 10 + ["D1"] * 10, "value": list(range(10)) * 2}
    ).to_csv(panel, index=False)
    seen_scm_cfg: list[object] = []

    def _fake_scm_cfg(**kw):
        seen_scm_cfg.append(kw.get("model_config"))
        out = pd.DataFrame(
            {"observed": [1.0], "synthetic": [1.0], "effect": [0.0]}, index=dates[:1]
        )
        out.index.name = "date"
        return out

    monkeypatch.setattr(normet, "run_scm", _fake_scm_cfg)
    r_scm = runner.invoke(
        _build_cli(),
        [
            "scm",
            str(panel),
            "--treated",
            "T",
            "--cutoff",
            "2024-01-06",
            "--backend",
            "chronos",
            "--model-path",
            str(ckpt_dir),
            "--out",
            str(tmp_path / "scm_ckpt.csv"),
        ],
    )
    assert r_scm.exit_code == 0, r_scm.output
    assert seen_scm_cfg == [{"model_path": str(ckpt_dir)}]

    bad_scm = runner.invoke(
        _build_cli(),
        [
            "scm",
            str(panel),
            "--treated",
            "T",
            "--cutoff",
            "2024-01-06",
            "--backend",
            "scm",
            "--model-path",
            str(ckpt_dir),
            "--out",
            str(tmp_path / "bad_scm.csv"),
        ],
    )
    assert bad_scm.exit_code != 0


@needs_click
def test_cli_missing_required_options_return_usage_error(tmp_path):
    """Omitting effectively-required options must raise click.UsageError (exit 2), not KeyError."""
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    src = tmp_path / "site.csv"
    pd.DataFrame(
        {"date": pd.date_range("2024-01-01", periods=10, freq="h"), "NO2": range(10), "ws": 2.0}
    ).to_csv(src, index=False)
    out = str(tmp_path / "out.csv")

    runner = CliRunner()
    cases = [
        (["do-all", str(src), "--out", out], "--target"),
        (["decompose", str(src), "--out", out], "--target"),
        (["deweather", str(src), "--met-vars", "ws", "--out", out], "--target"),
        (["icn-decompose", str(src), "--met-vars", "ws", "--out", out], "--target"),
        (["shapley-interactions", str(src), "--out", out], "--target"),
        (["normalise-regime", str(src), "--precursors", "ws", "--out", out], "--target"),
        (["impute", str(src), "--out", out], "--target"),
        (["backtest", str(src), "--out", out], "--target"),
        (["cv", str(src), "--out", out], "--target"),
        (["events", str(src), "--out", out], "--value-col"),
        (["scm", str(src), "--out", out], "--treated"),
        (["scm", str(src), "--treated", "T", "--out", out], "--cutoff"),
    ]
    for argv, flag in cases:
        res = runner.invoke(_build_cli(), argv)
        assert res.exit_code == 2, (argv, res.exit_code, res.output)
        assert flag in res.output, (argv, res.output)
        assert res.exception is None or isinstance(res.exception, SystemExit)


@needs_click
def test_cli_malformed_or_non_mapping_config_returns_usage_error(tmp_path):
    """Malformed YAML or a non-mapping YAML root in --config must exit 2 cleanly."""
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    src = tmp_path / "site.csv"
    pd.DataFrame(
        {"date": pd.date_range("2024-01-01", periods=10, freq="h"), "NO2": range(10), "ws": 2.0}
    ).to_csv(src, index=False)
    out = str(tmp_path / "out.csv")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("target: NO2\ncovariates: [ws, wd\n", encoding="utf-8")

    list_yaml = tmp_path / "list.yaml"
    list_yaml.write_text("- target\n- NO2\n", encoding="utf-8")

    runner = CliRunner()
    for cfg_file in (bad_yaml, list_yaml):
        res = runner.invoke(
            _build_cli(), ["do-all", str(src), "--config", str(cfg_file), "--out", out]
        )
        assert res.exit_code == 2, (cfg_file, res.exit_code, res.output)
        assert "Error:" in res.output


@needs_click
def test_cli_world_model_writes_species_blocks(tmp_path):
    """`normet world-model` fits, de-weathers both species, and writes its certificate."""
    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    rng = np.random.default_rng(11)
    n = 24 * 45
    idx = pd.date_range("2023-01-01", periods=n, freq="h")
    t = np.arange(n, dtype=float)
    ws = np.clip(3.0 + np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.4, n), 0.3, 12.0)
    blh = np.clip(600 + 200 * np.sin(2 * np.pi * (t - 6) / 24) + rng.normal(0, 30, n), 100, 1800)
    dilution = 30 * np.exp(-ws / 3.0)
    frame = pd.DataFrame(
        {
            "date": idx,
            "no2": np.maximum(1, 50 + dilution + rng.normal(0, 0.6, n)),
            "pm25": np.maximum(1, 25 + 0.5 * dilution + rng.normal(0, 0.5, n)),
            "ws": ws,
            "blh": blh,
        }
    )
    csv = tmp_path / "air.csv"
    frame.to_csv(csv, index=False)
    out = tmp_path / "world_model.csv"
    summary = tmp_path / "world_model_summary.json"

    result = CliRunner().invoke(
        _build_cli(),
        [
            "world-model",
            str(csv),
            "--target",
            "no2,pm25",
            "--met",
            "ws,blh",
            "--n-samples",
            "5",
            "--out",
            str(out),
            "--summary",
            str(summary),
        ],
    )
    assert result.exit_code == 0, result.output
    written = pd.read_csv(out)
    for column in (
        "no2_observed",
        "no2_normalised",
        "no2_factual",
        "pm25_observed",
        "pm25_normalised",
    ):
        assert column in written.columns
    data = json.loads(summary.read_text())
    assert data["species"] == ["no2", "pm25"]
    assert data["met_vars"] == ["ws", "blh"]
    assert "separability_gain" in data

    missing = CliRunner().invoke(
        _build_cli(), ["world-model", str(csv), "--met", "ws", "--out", str(out)]
    )
    assert missing.exit_code == 2
    assert "--target" in missing.output


@needs_click
def test_cli_trend_writes_its_summary(tmp_path):
    """`normet trend` is the library's trend test, written as its summary."""
    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    rng = np.random.default_rng(3)
    n = 24 * 60
    idx = pd.date_range("2023-01-01", periods=n, freq="h")
    frame = pd.DataFrame({"date": idx, "NO2": 50 - 0.0004 * np.arange(n) + rng.normal(0, 0.5, n)})
    csv = tmp_path / "air.csv"
    frame.to_csv(csv, index=False)
    out = tmp_path / "trend.csv"
    result = CliRunner().invoke(
        _build_cli(),
        ["trend", str(csv), "--value-col", "NO2", "--n-bootstrap", "100", "--out", str(out)],
    )
    assert result.exit_code == 0, result.output
    written = pd.read_csv(out)
    assert {"metric", "value"} <= set(written.columns)
    metrics = set(written["metric"])
    assert {"n", "slope_per_day"} <= metrics or "n" in metrics


@needs_click
def test_cli_long_term_column_reads_the_emission_decomposition(tmp_path):
    """`--value-col long-term` is date_unix + emi_base, on decomposition output.

    The trend, the segmented fit and the events search all resolve the
    pseudo-column; a table without the decomposition's columns says which
    one is missing.
    """
    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    rng = np.random.default_rng(5)
    n = 200
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=n, freq="D"),
            "date_unix": np.linspace(0.0, 4.0, n),
            "emi_base": rng.normal(0.0, 0.5, n),
            "normalised": rng.normal(5.0, 0.5, n),
        }
    )
    csv = tmp_path / "decomposition.csv"
    frame.to_csv(csv, index=False)
    runner = CliRunner()
    out = tmp_path / "trend.csv"
    result = runner.invoke(
        _build_cli(),
        [
            "trend",
            str(csv),
            "--value-col",
            "long-term",
            "--n-bootstrap",
            "100",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert {"metric", "value"} <= set(pd.read_csv(out).columns)

    breaks = tmp_path / "breaks.csv"
    result = runner.invoke(
        _build_cli(),
        [
            "trend-breaks",
            str(csv),
            "--value-col",
            "long-term",
            "--n-bootstrap",
            "50",
            "--out",
            str(breaks),
        ],
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(
        _build_cli(),
        [
            "trend-breaks",
            str(csv),
            "--value-col",
            "long-term",
            "--n-bootstrap",
            "50",
            "--seasonal-period",
            "auto",
            "--out",
            str(breaks),
        ],
    )
    assert result.exit_code == 0, result.output

    events = tmp_path / "events.csv"
    result = runner.invoke(
        _build_cli(),
        [
            "events",
            str(csv),
            "--value-col",
            "long-term",
            "--method",
            "iqr",
            "--out",
            str(events),
        ],
    )
    assert result.exit_code == 0, result.output

    plain = tmp_path / "plain.csv"
    frame[["date", "normalised"]].to_csv(plain, index=False)
    result = runner.invoke(
        _build_cli(),
        [
            "trend",
            str(plain),
            "--value-col",
            "long-term",
            "--n-bootstrap",
            "100",
            "--out",
            str(tmp_path / "x.csv"),
        ],
    )
    assert result.exit_code != 0 and "date_unix" in result.output


@needs_click
def test_cli_run_archive_steps_forward_their_settings(tmp_path, monkeypatch):
    """`rolling`, `pdp` and `uncertainty` pass what they were asked for."""
    import types

    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli
    from normet.utils import provenance

    csv = tmp_path / "air.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=48, freq="h"),
            "NO2": np.linspace(10, 60, 48),
            "ws": np.linspace(1, 6, 48),
        }
    ).to_csv(csv, index=False)
    run_path = tmp_path / "run.joblib"
    run_path.write_bytes(b"x")

    seen: dict = {}

    def fake_rolling(df, **kwargs):
        seen["rolling"] = kwargs
        return pd.DataFrame({"observed": [1.0], "window_01": [1.0]})

    def fake_pdp(df, model, **kwargs):
        seen["pdp"] = kwargs
        return pd.DataFrame({"variable": ["ws"], "value": [1.0], "pdp_mean": [2.0]})

    def fake_ale(df, model, **kwargs):
        seen["ale"] = kwargs
        return pd.DataFrame({"variable": ["ws"], "value": [1.0], "pdp_mean": [2.0]})

    class FakeResult:
        def summary(self):
            return pd.DataFrame({"source": ["weather"], "pct_median": [0.5]})

    def fake_uncertainty(df, target, **kwargs):
        seen["uncertainty"] = {"target": target, **kwargs}
        return FakeResult()

    monkeypatch.setattr(normet, "rolling", fake_rolling)
    monkeypatch.setattr(normet, "pdp", fake_pdp)
    monkeypatch.setattr(normet, "ale", fake_ale)
    monkeypatch.setattr(normet, "decompose_uncertainty", fake_uncertainty)
    fake_run = types.SimpleNamespace(
        model=object(),
        df_prep=pd.DataFrame({"value": [1.0], "ws": [2.0]}),
        metadata={"config": {"covariates": "ws", "target": "NO2"}},
    )
    monkeypatch.setattr(provenance, "load_run", lambda path: fake_run)

    runner = CliRunner()
    rolling = runner.invoke(
        _build_cli(),
        [
            "rolling",
            str(csv),
            "--target",
            "NO2",
            "--covariates",
            "ws",
            "--window-days",
            "20",
            "--step-days",
            "10",
            "--n-samples",
            "7",
            "--out",
            str(tmp_path / "rolling.csv"),
        ],
    )
    assert rolling.exit_code == 0, rolling.output
    assert seen["rolling"]["window_days"] == 20
    assert seen["rolling"]["rolling_every"] == 10
    assert seen["rolling"]["n_samples"] == 7
    assert seen["rolling"]["covariates"] == ["ws"]

    pdp = runner.invoke(
        _build_cli(),
        ["pdp", str(run_path), "--vars", "ws,nope", "--out", str(tmp_path / "pdp.csv")],
    )
    assert pdp.exit_code == 0, pdp.output
    assert seen["pdp"]["var_list"] == ["ws"]  # the missing column is dropped
    assert seen["pdp"]["grid_points"] == 50
    assert (tmp_path / "pdp.csv").is_file()

    ale = runner.invoke(
        _build_cli(),
        [
            "pdp",
            str(run_path),
            "--kind",
            "ale",
            "--bins",
            "12",
            "--vars",
            "ws",
            "--out",
            str(tmp_path / "ale.csv"),
        ],
    )
    assert ale.exit_code == 0, ale.output
    assert seen["ale"]["n_bins"] == 12 and seen["ale"]["var_list"] == ["ws"]
    assert "[ale] wrote" in ale.output
    assert (tmp_path / "ale.csv").is_file()

    unc = runner.invoke(
        _build_cli(),
        [
            "uncertainty",
            str(run_path),
            "--n-models",
            "3",
            "--n-samples",
            "40",
            "--out",
            str(tmp_path / "unc.csv"),
        ],
    )
    assert unc.exit_code == 0, unc.output
    assert seen["uncertainty"]["n_models"] == 3
    assert seen["uncertainty"]["covariates"] == ["ws"]
    assert seen["uncertainty"]["target"] == "value"
    assert (tmp_path / "unc.csv").is_file()


@needs_click
def test_cli_benchmark_offers_the_interaction_dial(tmp_path):
    """F6 is a family of the CLI, with its own knobs."""
    import json

    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    out = tmp_path / "bench"
    result = CliRunner().invoke(
        _build_cli(),
        [
            "benchmark",
            "--family",
            "F6_interaction_dial",
            "--interaction-lambda",
            "0.7",
            "--floor-clip-quantile",
            "0.2",
            "--n-days",
            "30",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "benchmark.csv").is_file()
    metadata = json.loads((out / "metadata.json").read_text())
    # The metadata records the dial itself (it has no `family` key); the echo
    # names the family.
    assert float(metadata.get("interaction_lambda")) == 0.7
    assert float(metadata.get("floor_clip_quantile")) == 0.2
    assert "F6_interaction_dial" in result.output


@needs_click
def test_cli_normalise_auto_forwards_the_convergence_dials(tmp_path, monkeypatch):
    """`normalise --auto` runs ``nm.normalise_auto`` and writes its converged series."""
    import types

    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli
    from normet.utils import provenance

    seen: dict = {}
    dates = pd.date_range("2023-01-01", periods=4, freq="h")

    def fake_auto(df, model, **kwargs):
        seen.update(kwargs)
        res = pd.DataFrame({"date": dates, "observed": 1.0, "normalised": 2.0})
        hist = pd.DataFrame(
            {
                "n": [200, 300],
                "metric": [0.05, 0.02],
                "global_mean": [1.0, 1.1],
                "stable_count": [1, 3],
            }
        )
        return {"res": res, "history": hist, "best_n": 300, "converged": True}

    monkeypatch.setattr(normet, "normalise_auto", fake_auto)
    run = types.SimpleNamespace(
        model=types.SimpleNamespace(
            feature_names_in_=["temp", "ws"], predict=lambda frame: frame["temp"] * 0.0
        ),
        df_prep=pd.DataFrame({"value": [1.0], "temp": [2.0], "ws": [3.0]}),
        metadata={"config": {"covariates": "temp,ws", "target": "value"}},
    )
    monkeypatch.setattr(provenance, "load_run", lambda path: run)
    archive = tmp_path / "run.joblib"
    archive.write_bytes(b"x")
    out = tmp_path / "normalised.csv"
    hist = tmp_path / "history.csv"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "normalise",
            str(archive),
            "--auto",
            "--convergence-metric",
            "global",
            "--convergence-tol",
            "1%",
            "--stability-streak",
            "4",
            "--batch-size",
            "20",
            "--max-samples",
            "40",
            "--history-out",
            str(hist),
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["convergence_metric"] == "global"
    assert seen["convergence_tol"] == "1%"
    assert seen["stability_streak"] == 4
    assert seen["batch_size"] == 20 and seen["max_samples"] == 40
    assert seen["return_history"] is True
    # "auto" would pick the fast track; the library's own MC default is kept.
    assert "method" not in seen
    assert "n_samples" not in seen and "aggregate" not in seen
    assert "converged=True" in res.output and "at n=300" in res.output
    assert out.is_file() and hist.is_file()
    written = pd.read_csv(out)
    assert list(written.columns) == ["date", "observed", "normalised"]


@needs_click
def test_cli_calibration_bins_a_predictions_table(tmp_path):
    """`normet calibration` turns per-row forecasts into a reliability table."""
    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli

    rng = np.random.default_rng(3)
    n = 120
    observed = 20.0 + rng.normal(0.0, 2.0, n)
    predicted = observed * 1.2
    src = tmp_path / "predictions.csv"
    pd.DataFrame({"observed": observed, "q50": predicted}).to_csv(src, index=False)
    out = tmp_path / "calibration.csv"
    res = CliRunner().invoke(
        _build_cli(),
        ["calibration", str(src), "--bins", "4", "--out", str(out)],
    )
    assert res.exit_code == 0, res.output
    curve = pd.read_csv(out)
    assert list(curve.columns) == [
        "bin", "n", "pred_mean", "obs_mean", "bias", "rmse", "obs_p10", "obs_p90",
    ]  # fmt: skip
    assert len(curve) == 4 and int(curve["n"].sum()) == n
    assert "[calibration] 4 bins" in res.output

    # A named column the table does not have is a usage error, not a KeyError.
    bad = CliRunner().invoke(
        _build_cli(), ["calibration", str(src), "--predicted", "nope", "--out", str(out)]
    )
    assert bad.exit_code == 2 and "nope" in bad.output


def test_cli_chronos_pdp_and_attention_read_the_live_estimator(monkeypatch, tmp_path):
    """The Chronos-2 in-context dependence and attention commands.

    Both read the working table and the display's estimator settings, forward
    every dial to the estimator's own method, and write the tables the app
    reloads: the long dependence grid and the attention folder with its
    group/time tables and summary.
    """
    import json

    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli
    from normet.foundation import ChronosEstimator

    idx = pd.date_range("2024-01-01", periods=80, freq="h")
    src = tmp_path / "series.csv"
    pd.DataFrame(
        {
            "date": idx,
            "PM2.5": np.linspace(10.0, 20.0, 80),
            "t2m": 8.0,
            "ws": 2.0,
        }
    ).to_csv(src, index=False)
    monkeypatch.setattr(ChronosEstimator, "_load_pipeline", lambda self: None)

    seen: dict[str, object] = {}

    def fake_pdp(
        est,
        frame,
        target,
        *,
        var_list=None,
        grid_points=25,
        quantile_range=(0.01, 0.99),
        n_anchors=8,
        horizon=None,
        quantiles=(0.1, 0.5, 0.9),
        past_only_covariates=None,
    ):
        seen["pdp"] = {
            "target": target,
            "met": list(est.met_covariates or []),
            "rows": len(frame),
            "var_list": list(var_list or []),
            "grid_points": grid_points,
            "quantile_range": tuple(quantile_range),
            "n_anchors": n_anchors,
            "horizon": horizon,
            "quantiles": tuple(quantiles),
            "past_only": list(past_only_covariates or []),
        }
        rows = [
            {
                "variable": var,
                "value": float(v),
                "pdp_mean": float(v),
                "pdp_std": 0.1,
                "pdp_lower": float(v) - 0.1,
                "pdp_upper": float(v) + 0.1,
            }
            for var in ("t2m", "ws")
            for v in np.linspace(0.0, 1.0, 3)
        ]
        return pd.DataFrame(rows)

    monkeypatch.setattr(normet, "chronos_pdp", fake_pdp)
    out = tmp_path / "chronos_pdp.csv"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "chronos-pdp",
            str(src),
            "--target",
            "PM2.5",
            "--met-vars",
            "t2m,ws",
            "--vars",
            "t2m",
            "--grid-points",
            "7",
            "--n-anchors",
            "3",
            "--quantile-range",
            "0.05,0.95",
            "--quantiles",
            "0.2,0.5,0.8",
            "--horizon",
            "6",
            "--past-only",
            "ws",
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["pdp"] == {
        "target": "PM2.5",
        "met": ["t2m", "ws"],
        "rows": 80,
        "var_list": ["t2m"],
        "grid_points": 7,
        "quantile_range": (0.05, 0.95),
        "n_anchors": 3,
        "horizon": 6,
        "quantiles": (0.2, 0.5, 0.8),
        "past_only": ["ws"],
    }
    frame = pd.read_csv(out)
    assert list(frame.columns) == [
        "variable",
        "value",
        "pdp_mean",
        "pdp_std",
        "pdp_lower",
        "pdp_upper",
    ]
    assert "[chronos-pdp] 2 variable(s), 6 grid points" in res.output

    def fake_attention(
        est,
        frame,
        target,
        anchor,
        *,
        horizon=None,
        covariates=None,
        past_only_covariates=None,
        layers="all",
    ):
        seen["attention"] = {
            "target": target,
            "anchor": str(anchor),
            "horizon": horizon,
            "covariates": list(covariates or []),
            "past_only": list(past_only_covariates or []),
            "layers": layers,
            "rows": len(frame),
            "met": list(est.met_covariates or []),
            "model_name": est.model_name,
        }
        groups = pd.DataFrame(
            {
                "variable": ["PM2.5", "t2m"],
                "role": ["target", "known_future"],
                "attention": [7.0, 3.0],
                "share": [0.7, 0.3],
                "context_attention": [1.5, 0.5],
            }
        )
        times = pd.DataFrame(
            {
                "patch_idx": [0, 1],
                "date": [frame.index[0], frame.index[1]],
                "attention": [0.4, 0.6],
                "share": [0.4, 0.6],
            }
        )
        return {
            "group_weights": groups,
            "time_weights": times,
            "target_self_share": 0.7,
            "covariate_share": 0.3,
            "n_layers": 12,
            "layers": [0, 1],
            "num_context_patches": 4,
            "num_output_patches": 2,
        }

    monkeypatch.setattr(normet, "chronos_attention_attribution", fake_attention)
    outdir = tmp_path / "attention"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "chronos-attention",
            str(src),
            "--target",
            "PM2.5",
            "--met-vars",
            "t2m",
            "--anchor",
            str(idx[60]),
            "--horizon",
            "6",
            "--layers",
            "0,1",
            "--out",
            str(outdir),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["attention"]["anchor"] == str(idx[60])
    assert seen["attention"]["layers"] == [0, 1]
    assert seen["attention"]["covariates"] == ["t2m"]
    assert seen["attention"]["horizon"] == 6
    # Attention is a Chronos-2 diagnostic, so the command pins that checkpoint
    # even though the zero-shot default is Chronos-3-small.
    assert seen["attention"]["model_name"] == "amazon/chronos-2"
    assert "[chronos-attention] self=70.0 % covariates=30.0 %" in res.output
    groups = pd.read_csv(outdir / "attention_groups.csv")
    assert list(groups.columns) == [
        "variable",
        "role",
        "attention",
        "share",
        "context_attention",
    ]
    times = pd.read_csv(outdir / "attention_time.csv")
    assert list(times.columns) == ["patch_idx", "date", "attention", "share"]
    summary = json.loads((outdir / "attention_summary.json").read_text())
    assert summary["target_self_share"] == 0.7
    assert summary["covariate_share"] == 0.3
    assert summary["layers"] == [0, 1]
    assert summary["anchor"] == str(idx[60])

    # The anchor is optional: without one the last horizon rows are the
    # forecast window, and the summary names the timestamp chosen.
    res = CliRunner().invoke(
        _build_cli(),
        [
            "chronos-attention",
            str(src),
            "--target",
            "PM2.5",
            "--horizon",
            "6",
            "--out",
            str(tmp_path / "attention_default"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["attention"]["anchor"] == str(idx[-6])


def test_cli_embed_sites_embeds_diagnoses_and_writes_its_folder(monkeypatch, tmp_path):
    """The site embedding command: Chronos-2 vectors, silhouette, projection.

    The long table's site/value/date columns and the display's embedding
    settings all reach the engine; the projection, curve, vectors and summary
    are written for the app and for `figure --kind embedding`.
    """
    import json

    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli

    idx = pd.date_range("2024-01-01", periods=40, freq="h")
    rows = []
    for site, kind in (("A", "urban"), ("B", "urban"), ("C", "rural"), ("D", "rural")):
        rows.append(
            pd.DataFrame(
                {
                    "date": idx,
                    "site": site,
                    "kind": kind,
                    "pm": np.linspace(10.0, 20.0, 40),
                }
            )
        )
    src = tmp_path / "panel.csv"
    pd.concat(rows, ignore_index=True).to_csv(src, index=False)

    seen: dict[str, object] = {}
    vectors = {
        "A": np.array([1.0, 0.0, 0.5]),
        "B": np.array([0.9, 0.1, 0.4]),
        "C": np.array([0.0, 1.0, 0.5]),
        "D": np.array([0.1, 0.9, 0.6]),
    }

    def fake_embed(df, site_col, value_col, **kwargs):
        seen["embed"] = {
            "site_col": site_col,
            "value_col": value_col,
            "rows": len(df),
            **kwargs,
        }
        return dict(vectors)

    def fake_curve(data, **kwargs):
        seen["curve"] = {"sites": list(data), **kwargs}
        return pd.DataFrame({"k": [2, 3, 4], "silhouette": [0.55, 0.4, np.nan]})

    def fake_projection(data, **kwargs):
        seen["projection"] = {"sites": list(data), **kwargs}
        return np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0]])

    def fake_plot(data, **kwargs):
        import matplotlib.figure

        seen["figure"] = {"sites": list(data), **kwargs}
        return matplotlib.figure.Figure()

    monkeypatch.setattr(normet, "embed_multisite", fake_embed)
    monkeypatch.setattr(normet, "silhouette_curve", fake_curve)
    monkeypatch.setattr(normet, "embedding_projection", fake_projection)
    monkeypatch.setattr(normet, "plot_embedding_diagnostics", fake_plot)

    outdir = tmp_path / "embedding"
    figure = tmp_path / "embedding.png"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "embed-sites",
            str(src),
            "--site-col",
            "site",
            "--value-col",
            "pm",
            "--date-col",
            "date",
            "--context-length",
            "36",
            "--batch-size",
            "7",
            "--min-coverage",
            "0.3",
            "--group-col",
            "kind",
            "--k-range",
            "2,4",
            "--metric",
            "cosine",
            "--projection",
            "umap",
            "--components",
            "2",
            "--seed",
            "5",
            "--figure",
            str(figure),
            "--out",
            str(outdir),
        ],
    )
    assert res.exit_code == 0, res.output
    embed = seen["embed"]
    assert embed["site_col"] == "site" and embed["value_col"] == "pm"
    assert embed["date_col"] == "date"
    assert embed["context_length"] == 36
    assert embed["batch_size"] == 7
    assert embed["min_coverage"] == 0.3
    # The curve and projection receive the vectors, not a membership.
    assert seen["curve"]["sites"] == ["A", "B", "C", "D"]
    assert list(seen["curve"]["k_range"]) == [2, 3, 4]
    assert seen["curve"]["metric"] == "cosine"
    assert seen["curve"]["seed"] == 5
    assert seen["projection"]["method"] == "umap"
    assert seen["projection"]["n_components"] == 2
    assert seen["figure"]["groups"] == ["urban", "urban", "rural", "rural"]
    assert "[embed-sites] 4 sites x 3 dims, context 36, K 2-4" in res.output
    assert figure.exists()

    stored = pd.read_csv(outdir / "embedding_vectors.csv")
    assert list(stored.columns) == ["site", "group", "dim_0", "dim_1", "dim_2"]
    assert stored["site"].tolist() == ["A", "B", "C", "D"]
    assert stored["group"].tolist() == ["urban", "urban", "rural", "rural"]
    np.testing.assert_allclose(
        stored[["dim_0", "dim_1", "dim_2"]].to_numpy(), np.vstack(list(vectors.values()))
    )
    layout = pd.read_csv(outdir / "embedding_projection.csv")
    assert list(layout.columns) == ["site", "group", "component_1", "component_2"]
    curve = pd.read_csv(outdir / "silhouette_curve.csv")
    assert curve["k"].tolist() == [2, 3, 4]
    assert curve["silhouette"].isna().tolist() == [False, False, True]
    summary = json.loads((outdir / "embedding_summary.json").read_text())
    assert summary["sites"] == 4
    assert summary["dims"] == 3
    assert summary["context_length"] == 36
    assert summary["k_range"] == [2, 4]
    assert summary["metric"] == "cosine"
    assert summary["projection"] == "umap"
    assert summary["groups"] == ["rural", "urban"]


def test_cli_figure_embedding_reads_the_vectors_and_their_summary(monkeypatch, tmp_path):
    """`figure --kind embedding` re-draws an embedding result at print size.

    The vectors CSV carries site and dim_* columns; the summary beside it
    carries the settings the run used, so the print figure is the same
    projection and curve rather than an implicit default.
    """
    import json

    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli

    folder = tmp_path / "embedding"
    folder.mkdir()
    pd.DataFrame(
        {
            "site": ["A", "B", "C"],
            "group": ["urban", "urban", "rural"],
            "dim_0": [1.0, 0.9, 0.0],
            "dim_1": [0.0, 0.1, 1.0],
        }
    ).to_csv(folder / "embedding_vectors.csv", index=False)
    (folder / "embedding_summary.json").write_text(
        json.dumps(
            {
                "k_range": [2, 5],
                "metric": "cosine",
                "projection": "umap",
                "seed": 9,
            }
        )
    )
    seen: dict[str, object] = {}

    def fake_plot(data, **kwargs):
        import matplotlib.figure

        seen.update({"sites": list(data), **kwargs})
        return matplotlib.figure.Figure()

    monkeypatch.setattr(normet, "plot_embedding_diagnostics", fake_plot)
    out = tmp_path / "embedding.pdf"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(folder / "embedding_vectors.csv"),
            "--kind",
            "embedding",
            "--title",
            "Sites",
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["sites"] == ["A", "B", "C"]
    assert list(seen["k_range"]) == [2, 3, 4, 5]
    assert seen["metric"] == "cosine"
    assert seen["method"] == "umap"
    assert seen["seed"] == 9
    assert seen["groups"] == ["urban", "urban", "rural"]
    assert seen["title"] == "Sites"
    assert out.exists()


def test_cli_figure_attention_reads_the_groups_lag_and_summary(monkeypatch, tmp_path):
    """`figure --kind attention` re-draws the attention result at print size.

    The variable-share CSV is the input; the lag profile and the JSON
    summary sit beside it because the attention command writes all three
    together, and the figure carries the same self/covariate shares.
    """
    import json

    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.viz import plotting

    folder = tmp_path / "attention"
    folder.mkdir()
    pd.DataFrame(
        {
            "variable": ["PM2.5", "temp", "wind"],
            "role": ["target", "known_future", "past_only"],
            "share": [0.5, 0.3, 0.2],
            "attention": [1.0, 0.6, 0.4],
        }
    ).to_csv(folder / "attention_groups.csv", index=False)
    pd.DataFrame(
        {
            "patch_idx": [0, 1],
            "date": ["2024-01-01", "2024-01-02"],
            "attention": [2.0, 1.0],
            "share": [0.66, 0.34],
        }
    ).to_csv(folder / "attention_time.csv", index=False)
    (folder / "attention_summary.json").write_text(
        json.dumps({"target_self_share": 0.5, "covariate_share": 0.5, "n_layers": 12}),
        encoding="utf-8",
    )
    seen: dict[str, object] = {}

    def fake_plot(attribution, **kwargs):
        import matplotlib.figure

        seen.update({"attribution": attribution, **kwargs})
        return matplotlib.figure.Figure()

    monkeypatch.setattr(plotting, "plot_attention_attribution", fake_plot)
    out = tmp_path / "attention.pdf"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(folder / "attention_groups.csv"),
            "--kind",
            "attention",
            "--title",
            "Attention",
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    attribution = seen["attribution"]
    assert list(attribution["group_weights"]["variable"]) == ["PM2.5", "temp", "wind"]
    assert list(attribution["time_weights"]["patch_idx"]) == [0, 1]
    assert attribution["target_self_share"] == 0.5
    assert attribution["covariate_share"] == 0.5
    assert seen["title"] == "Attention"
    assert out.exists()


def test_cli_figure_attention_without_lag_or_summary_draws_the_groups(monkeypatch, tmp_path):
    """The lag profile and summary are optional; the groups CSV alone draws."""
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.viz import plotting

    groups = tmp_path / "attention_groups.csv"
    pd.DataFrame(
        {"variable": ["PM2.5", "wind"], "role": ["target", "past_only"], "share": [0.8, 0.2]}
    ).to_csv(groups, index=False)
    seen: dict[str, object] = {}

    def fake_plot(attribution, **kwargs):
        import matplotlib.figure

        seen.update({"attribution": attribution, **kwargs})
        return matplotlib.figure.Figure()

    monkeypatch.setattr(plotting, "plot_attention_attribution", fake_plot)
    res = CliRunner().invoke(
        _build_cli(),
        ["figure", str(groups), "--kind", "attention", "--out", str(tmp_path / "a.pdf")],
    )
    assert res.exit_code == 0, res.output
    assert len(seen["attribution"]["time_weights"]) == 0
    assert "target_self_share" not in seen["attribution"]


def test_cli_figure_pdp_draws_the_dependence_grid(monkeypatch, tmp_path):
    """`figure --kind pdp|chronos-pdp` draws the long grid either command writes."""
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.viz import plotting

    grid = tmp_path / "pdp.csv"
    pd.DataFrame(
        {
            "variable": ["ws", "ws", "temp", "temp"],
            "value": [1.0, 2.0, 1.0, 2.0],
            "pdp_mean": [0.1, 0.2, 0.3, 0.4],
        }
    ).to_csv(grid, index=False)
    seen: dict[str, object] = {}

    def fake_plot(frame, **kwargs):
        import matplotlib.figure

        seen.update({"df": frame, **kwargs})
        return matplotlib.figure.Figure()

    monkeypatch.setattr(plotting, "pdp_grid", fake_plot)
    for kind in ("pdp", "chronos-pdp"):
        res = CliRunner().invoke(
            _build_cli(),
            [
                "figure",
                str(grid),
                "--kind",
                kind,
                "--title",
                "Dependence",
                "--out",
                str(tmp_path / f"{kind}.pdf"),
            ],
        )
        assert res.exit_code == 0, res.output
        assert list(seen["df"]["variable"]) == ["ws", "ws", "temp", "temp"]
        assert seen["title"] == "Dependence"
        assert (tmp_path / f"{kind}.pdf").exists()


def test_cli_figure_scm_chooses_the_dashboard_or_the_bayes_bands(monkeypatch, tmp_path):
    """The SCM table picks its drawing by its columns, and needs its cutoff."""
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.viz import plotting

    dates = pd.date_range("2023-01-01", periods=4, freq="D")
    plain = tmp_path / "scm.csv"
    pd.DataFrame(
        {
            "date": dates,
            "observed": [1.0, 1.1, 0.4, 0.3],
            "synthetic": [1.0, 1.0, 1.0, 1.0],
            "effect": [0.0, 0.1, -0.6, -0.7],
        }
    ).to_csv(plain, index=False)
    bayes = tmp_path / "scm_bayes.csv"
    pd.DataFrame(
        {
            "date": dates,
            "observed": [1.0, 1.1, 0.4, 0.3],
            "synthetic": [1.0, 1.0, 1.0, 1.0],
            "synthetic_low": [0.9, 0.9, 0.9, 0.9],
            "synthetic_high": [1.1, 1.1, 1.1, 1.1],
            "effect": [0.0, 0.1, -0.6, -0.7],
            "effect_low": [-0.1, 0.0, -0.7, -0.8],
            "effect_high": [0.1, 0.2, -0.5, -0.6],
        }
    ).to_csv(bayes, index=False)
    seen: dict[str, object] = {}

    def fake_dashboard(frame, **kwargs):
        import matplotlib.figure

        seen.update({"kind": "dashboard", "df": frame, **kwargs})
        return matplotlib.figure.Figure()

    def fake_bayes(frame, **kwargs):
        import matplotlib.figure

        seen.update({"kind": "bayes", "df": frame, **kwargs})
        return matplotlib.figure.Figure()

    monkeypatch.setattr(plotting, "scm_dashboard", fake_dashboard)
    monkeypatch.setattr(plotting, "plot_bayesian_scm", fake_bayes)

    # The dashboard draws the cutoff line, so the fit's cutoff is required.
    missing = CliRunner().invoke(
        _build_cli(),
        ["figure", str(plain), "--kind", "scm", "--out", str(tmp_path / "missing.pdf")],
    )
    assert missing.exit_code != 0
    assert "--cutoff" in missing.output

    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(plain),
            "--kind",
            "scm",
            "--cutoff",
            "2023-01-03",
            "--out",
            str(tmp_path / "scm.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["kind"] == "dashboard"
    assert seen["cutoff_date"] == "2023-01-03"
    assert isinstance(seen["df"].index, pd.DatetimeIndex)

    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(bayes),
            "--kind",
            "scm",
            "--cutoff",
            "2023-01-03",
            "--ci-level",
            "0.9",
            "--out",
            str(tmp_path / "bayes.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["kind"] == "bayes"
    assert seen["ci_level"] == 0.9


def test_cli_figure_honest_did_carries_its_class_level_and_breakdown(monkeypatch, tmp_path):
    """`figure --kind honest-did` labels the bounds with the run's settings."""
    import math
    from types import SimpleNamespace

    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.viz import plotting

    table = tmp_path / "honest_did.csv"
    pd.DataFrame(
        {
            "M": [0.0, 1.0],
            "id_low": [-3.2, -4.5],
            "id_high": [-3.0, -2.0],
            "ci_low": [-3.3, -4.8],
            "ci_high": [-2.9, -1.7],
        }
    ).to_csv(table, index=False)
    seen: dict[str, object] = {}

    def fake_plot(meta, **kwargs):
        import matplotlib.figure

        seen.update({"meta": meta, **kwargs})
        return SimpleNamespace(figure=matplotlib.figure.Figure())

    monkeypatch.setattr(plotting, "plot_honest_did", fake_plot)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(table),
            "--kind",
            "honest-did",
            "--method",
            "smoothness",
            "--ci-level",
            "0.9",
            "--breakdown-m",
            "1.5",
            "--title",
            "Bounds",
            "--out",
            str(tmp_path / "honest.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    meta = seen["meta"]
    assert list(meta.table["M"]) == [0.0, 1.0]
    assert meta.method == "smoothness"
    assert meta.ci_level == 0.9
    assert meta.breakdown_m == 1.5
    assert seen["title"] == "Bounds"
    assert (tmp_path / "honest.pdf").exists()

    # Without annotations the plotting defaults hold: the class is the
    # default one and an unstated breakdown is not marked.
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(table),
            "--kind",
            "honest-did",
            "--out",
            str(tmp_path / "plain.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["meta"].method == "relative_magnitude"
    assert seen["meta"].ci_level == 0.95
    assert math.isnan(seen["meta"].breakdown_m)


def test_cli_figure_receptor_grid_rebuilds_the_map_from_its_summary(monkeypatch, tmp_path):
    """`figure --kind receptor-grid` redraws the grid the receptor step wrote.

    The long table carries only the non-empty cells; the summary beside it
    carries the spacing, the receptor, the method and the match count, so the
    print figure is the same map without repeating the run's dials.
    """
    import json

    import numpy as np
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.viz import plotting

    folder = tmp_path / "grid"
    folder.mkdir()
    table = folder / "receptor_grid_wcwt.csv"
    pd.DataFrame(
        {
            "lat": [51.0, 51.0, 51.5],
            "lon": [-1.0, -0.5, -1.0],
            "value": [10.0, 20.0, 30.0],
            "weighted": [1.0, 2.0, 3.0],
            "weight": [0.1, 0.2, 0.3],
            "exposure": [0.5, 0.6, 0.7],
            "count": [2, 3, 4],
        }
    ).to_csv(table, index=False)
    (folder / "receptor_grid_wcwt.json").write_text(
        json.dumps(
            {
                "method": "wcwt",
                "receptor_lat": 51.1,
                "receptor_lon": -0.9,
                "n_matched": 7,
                "grid_res": 0.5,
            }
        ),
        encoding="utf-8",
    )
    seen: dict[str, object] = {}

    def fake_plot(grid, **kwargs):
        import matplotlib.figure

        seen.update({"grid": grid, **kwargs})
        return matplotlib.figure.Figure()

    monkeypatch.setattr(plotting, "plot_receptor_grid", fake_plot)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(table),
            "--kind",
            "receptor-grid",
            "--out",
            str(tmp_path / "map.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    grid = seen["grid"]
    assert grid.method == "wcwt"
    assert grid.receptor_lat == 51.1 and grid.receptor_lon == -0.9
    assert grid.n_matched_trajectories == 7
    np.testing.assert_allclose(np.diff(grid.lat_edges), 0.5)
    np.testing.assert_allclose(grid.weighted, [[1.0, 2.0], [3.0, 0.0]])
    np.testing.assert_allclose(grid.field, [[10.0, 20.0], [30.0, 0.0]])
    assert "7 trajectories" in seen["title"]

    # Without the summary and without the receptor named, the map cannot
    # mark what it is a map of; the option is the way out.
    bare = tmp_path / "bare.csv"
    pd.read_csv(table).to_csv(bare, index=False)
    res = CliRunner().invoke(
        _build_cli(),
        ["figure", str(bare), "--kind", "receptor-grid", "--out", str(tmp_path / "x.pdf")],
    )
    assert res.exit_code != 0
    assert "--receptor-lat" in res.output
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(bare),
            "--kind",
            "receptor-grid",
            "--receptor-lat",
            "51.1",
            "--receptor-lon",
            "-0.9",
            "--out",
            str(tmp_path / "bare.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output


def test_cli_figure_footprints_rebuilds_the_inversion(monkeypatch, tmp_path):
    """`figure --kind footprints` reads the region, contribution and summary files."""
    import json

    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.viz import plotting

    folder = tmp_path / "inversion"
    folder.mkdir()
    regions = folder / "source_inversion_regions.csv"
    pd.DataFrame(
        {
            "region": ["north", "south"],
            "mean_contribution": [6.0, 2.0],
            "mean_footprint": [0.8, 0.4],
            "share_of_transport": [0.75, 0.25],
        }
    ).to_csv(regions, index=False)
    dates = pd.date_range("2023-01-01", periods=6, freq="D")
    pd.DataFrame(
        {
            "date": dates,
            "observed": [10.0, 11.0, 10.5, 9.0, 9.5, 10.0],
            "predicted": [10.1, 10.9, 10.4, 9.2, 9.4, 10.1],
            "background": [4.0] * 6,
        }
    ).to_csv(folder / "source_inversion_contributions.csv", index=True)
    (folder / "source_inversion_summary.json").write_text(
        json.dumps(
            {
                "intercept": 4.0,
                "alpha": 0.5,
                "r2": 0.93,
                "rmse": 0.8,
                "n_obs": 6,
            }
        ),
        encoding="utf-8",
    )
    seen: dict[str, object] = {}

    def fake_plot(result, **kwargs):
        import matplotlib.figure

        seen.update({"result": result, **kwargs})
        return matplotlib.figure.Figure()

    monkeypatch.setattr(plotting, "plot_footprint_inversion", fake_plot)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(regions),
            "--kind",
            "footprints",
            "--out",
            str(tmp_path / "inv.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    result = seen["result"]
    assert list(result.regions["region"]) == ["north", "south"]
    assert result.r2 == 0.93 and result.rmse == 0.8
    assert isinstance(result.contributions.index, pd.DatetimeIndex)
    assert result.rolling_beta is None

    # A sliding-window table beside the regions is the right panel; the
    # series index is rebuilt from the written date column.
    pd.DataFrame({"date": dates, "north": [0.7] * 6, "south": [0.3] * 6}).to_csv(
        folder / "source_inversion_rolling_beta.csv", index=True
    )
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(regions),
            "--kind",
            "footprints",
            "--out",
            str(tmp_path / "rolling.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert isinstance(seen["result"].rolling_beta.index, pd.DatetimeIndex)

    # Without a summary the fit statistics are recovered from the observed
    # and predicted series, so the panel title is still true.
    (folder / "source_inversion_summary.json").unlink()
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(regions),
            "--kind",
            "footprints",
            "--out",
            str(tmp_path / "nosummary.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert 0.9 < seen["result"].r2 <= 1.0
    assert seen["result"].rmse < 0.2


def test_cli_figure_world_rollout_rebuilds_the_wide_blocks(monkeypatch, tmp_path):
    """`figure --kind world-rollout` redraws the rollout and its badge.

    The rollout command writes one wide block per species; the summary JSON
    (when the caller asked for it) adds the window bounds and the
    separability certificate, so the figure is the same curve with the same
    badge. The summary is optional: the table alone still redraws it.
    """
    import json

    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.world_model import plotting as wm_plotting

    dates = pd.date_range("2023-01-01", periods=4, freq="h")
    table = tmp_path / "world_rollout.csv"
    pd.DataFrame(
        {
            "date": dates,
            "NO2_actual": [10.0, 11.0, 12.0, 13.0],
            "NO2_counterfactual": [8.0, 9.0, 9.5, 10.0],
            "NO2_difference": [2.0, 2.0, 2.5, 3.0],
            "NO2_p10": [7.0, 8.0, 8.5, 9.0],
            "NO2_p90": [9.0, 10.0, 10.5, 11.0],
            "PM25_actual": [1.0, 1.0, 1.0, 1.0],
            "PM25_counterfactual": [0.5, 0.5, 0.5, 0.5],
            "PM25_difference": [0.5, 0.5, 0.5, 0.5],
            "PM25_p10": [0.4, 0.4, 0.4, 0.4],
            "PM25_p90": [0.6, 0.6, 0.6, 0.6],
        }
    ).to_csv(table, index=False)
    (tmp_path / "world_rollout_summary.json").write_text(
        json.dumps(
            {
                "species": ["NO2", "PM25"],
                "start": "2023-01-01T00:00:00",
                "end": "2023-01-01T03:00:00",
                "summary_metrics": {"n_steps": 4, "primary_species": "NO2"},
                "separability_certificate": {
                    "latent_rho_lb": 2.5,
                    "latent_rc_score": 0.9,
                    "reliable": True,
                },
            }
        ),
        encoding="utf-8",
    )
    seen: dict[str, object] = {}

    def fake_plot(rollout, **kwargs):
        import matplotlib.figure

        seen.update({"rollout": rollout, **kwargs})
        return matplotlib.figure.Figure(), None

    monkeypatch.setattr(wm_plotting, "plot_rollout", fake_plot)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(table),
            "--kind",
            "world-rollout",
            "--out",
            str(tmp_path / "roll.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    rollout = seen["rollout"]
    assert rollout.species == ["NO2", "PM25"]
    assert list(rollout.actual.columns) == ["NO2", "PM25"]
    assert rollout.counterfactual["NO2"].tolist() == [8.0, 9.0, 9.5, 10.0]
    assert rollout.counterfactual_p10 is not None
    assert rollout.counterfactual_p90["NO2"].tolist()[-1] == 11.0
    assert rollout.separability_certificate["reliable"] is True
    assert rollout.start == pd.Timestamp("2023-01-01T00:00:00")
    assert seen.get("species") is None

    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(table),
            "--kind",
            "world-rollout",
            "--species",
            "PM25",
            "--out",
            str(tmp_path / "pm.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["species"] == "PM25"

    # Without the summary, the frames and the band rebuild from the table
    # alone (the badge would be empty, which is the honest reading).
    (tmp_path / "world_rollout_summary.json").unlink()
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(table),
            "--kind",
            "world-rollout",
            "--out",
            str(tmp_path / "bare.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["rollout"].counterfactual_p10 is not None
    assert seen["rollout"].separability_certificate == {}


def test_cli_figure_separability_landscape_reads_the_archive(monkeypatch, tmp_path):
    """`figure --kind separability-landscape` needs the archive and the record."""
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.world_model import latent_wm
    from normet.world_model import plotting as wm_plotting

    table = tmp_path / "record.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=4, freq="D"),
            "NO2": [1.0, 2.0, 3.0, 4.0],
            "t2m": [5.0, 6.0, 7.0, 8.0],
        }
    ).to_csv(table, index=False)
    archive = tmp_path / "world_model.json.gz"
    archive.write_bytes(b"{}")
    sentinel = object()
    monkeypatch.setattr(
        latent_wm.SeparableWorldModel, "load", classmethod(lambda cls, path: sentinel)
    )
    seen: dict[str, object] = {}

    def fake_plot(wm, frame, **kwargs):
        import matplotlib.figure

        seen.update({"wm": wm, "frame": frame, **kwargs})
        return matplotlib.figure.Figure(), None

    monkeypatch.setattr(wm_plotting, "plot_separability_landscape", fake_plot)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(table),
            "--kind",
            "separability-landscape",
            "--model",
            str(archive),
            "--gammas",
            "0,0.5,1",
            "--species",
            "NO2",
            "--out",
            str(tmp_path / "land.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["wm"] is sentinel
    assert seen["gammas"] == [0.0, 0.5, 1.0]
    assert seen["species"] == "NO2"
    assert list(seen["frame"].columns) == ["NO2", "t2m"]

    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(table),
            "--kind",
            "separability-landscape",
            "--out",
            str(tmp_path / "missing.pdf"),
        ],
    )
    assert res.exit_code != 0
    assert "--model" in res.output


def test_cli_figure_shapley_draws_the_written_matrices(monkeypatch, tmp_path):
    """`figure --kind shapley` reads the matrices written beside the summary."""
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.viz import plotting

    labels = ["t2m", "ws"]
    summary = tmp_path / "interactions.csv"
    pd.DataFrame(
        {
            "term": labels,
            "kind": ["main", "main"],
            "mean": [1.0, 0.2],
            "std": [0.9, 0.1],
            "mean_abs": [1.0, 0.2],
            "max_abs": [1.5, 0.3],
        }
    ).to_csv(summary, index=False)
    std = pd.DataFrame([[1.5, 0.2], [0.2, 0.4]], index=labels, columns=labels)
    mean = pd.DataFrame([[2.0, -0.3], [-0.3, 0.1]], index=labels, columns=labels)
    std.rename_axis("feature").to_csv(tmp_path / "interactions_std_matrix.csv")
    mean.rename_axis("feature").to_csv(tmp_path / "interactions_mean_matrix.csv")
    seen: dict[str, object] = {}

    def fake_plot(result, **kwargs):
        import matplotlib.figure

        seen.update({"result": result, **kwargs})
        return matplotlib.figure.Figure()

    monkeypatch.setattr(plotting, "plot_shapley_interactions", fake_plot)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(summary),
            "--kind",
            "shapley",
            "--stat",
            "mean",
            "--out",
            str(tmp_path / "shap.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    result = seen["result"]
    assert list(result.std_matrix.columns) == labels
    assert list(result.std_matrix.index) == labels
    assert result.std_matrix.loc["t2m", "t2m"] == 1.5
    assert result.mean_matrix.loc["ws", "t2m"] == -0.3
    assert seen["stat"] == "mean"

    (tmp_path / "interactions_mean_matrix.csv").unlink()
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(summary),
            "--kind",
            "shapley",
            "--out",
            str(tmp_path / "missing.pdf"),
        ],
    )
    assert res.exit_code != 0
    assert "_mean_matrix.csv" in res.output


def test_cli_interactions_write_their_matrices_beside_the_summary(monkeypatch, tmp_path):
    """Every interactions run writes the two matrices the heatmap needs."""
    from types import SimpleNamespace

    import pandas as pd
    from click.testing import CliRunner

    import normet
    from normet.app.cli import _build_cli

    labels = ["t2m", "ws"]
    std = pd.DataFrame([[1.5, 0.2], [0.2, 0.4]], index=labels, columns=labels)
    mean = pd.DataFrame([[2.0, -0.3], [-0.3, 0.1]], index=labels, columns=labels)
    summary = pd.DataFrame(
        {
            "term": labels,
            "kind": ["main", "main"],
            "mean": [2.0, 0.1],
            "std": [1.5, 0.4],
            "mean_abs": [2.0, 0.1],
            "max_abs": [3.0, 0.2],
        }
    )
    dates = pd.date_range("2023-01-01", periods=2, freq="D")
    decomposition = pd.DataFrame({"met_explained": [1.0, 2.0]}, index=dates)
    fake = SimpleNamespace(
        summary=summary,
        decomposition=decomposition,
        std_matrix=std,
        mean_matrix=mean,
    )
    monkeypatch.setattr(normet, "shapley_interactions", lambda *args, **kwargs: fake)

    src = tmp_path / "data.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=4, freq="D"),
            "y": [1.0, 2.0, 3.0, 4.0],
            "t2m": [1.0, 2.0, 3.0, 4.0],
            "ws": [0.5, 0.6, 0.7, 0.8],
        }
    ).to_csv(src, index=False)
    out = tmp_path / "summary.csv"
    res = CliRunner().invoke(
        _build_cli(),
        ["shapley-interactions", str(src), "--target", "y", "--out", str(out)],
    )
    assert res.exit_code == 0, res.output
    for name, expected in (
        ("summary_std_matrix.csv", std),
        ("summary_mean_matrix.csv", mean),
    ):
        frame = pd.read_csv(tmp_path / name)
        assert frame.columns[0] == "feature"
        assert list(frame["feature"]) == labels
        assert frame.set_index("feature").loc["t2m", "ws"] == expected.loc["t2m", "ws"]

    # `decompose --interactions` writes the same pair beside its summary.
    interactions = tmp_path / "interactions.csv"
    decomposition_out = tmp_path / "decomposition.csv"
    res = CliRunner().invoke(
        _build_cli(),
        [
            "decompose",
            str(src),
            "--target",
            "y",
            "--method",
            "meteorology",
            "--interactions",
            "--interactions-out",
            str(interactions),
            "--out",
            str(decomposition_out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert (tmp_path / "interactions_std_matrix.csv").exists()
    assert (tmp_path / "interactions_mean_matrix.csv").exists()
    frame = pd.read_csv(tmp_path / "interactions_std_matrix.csv")
    assert list(frame["feature"]) == labels


def test_cli_figure_scm_event_study_marks_the_cutoff_and_shades_the_band(monkeypatch, tmp_path):
    """`--kind scm-event-study` redraws the effect path with the placebo band."""
    import pandas as pd
    from click.testing import CliRunner

    import normet.causal
    from normet.app.cli import _build_cli

    dates = pd.date_range("2023-01-01", periods=30, freq="D")
    effect = tmp_path / "scm_effect.csv"
    pd.DataFrame({"date": dates, "effect": range(30)}).to_csv(effect, index=False)
    band = tmp_path / "scm_band.csv"
    pd.DataFrame(
        {
            "date": dates,
            "lower": [-1.0] * 30,
            "upper": [1.0] * 30,
        }
    ).to_csv(band, index=False)
    seen: dict[str, object] = {}

    def fake_plot(eff, **kwargs):
        import matplotlib.figure

        seen.update({"eff": eff, **kwargs})
        return matplotlib.figure.Figure()

    monkeypatch.setattr(normet.causal, "plot_event_study", fake_plot)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(effect),
            "--kind",
            "scm-event-study",
            "--cutoff",
            "2023-01-15",
            "--band",
            str(band),
            "--out",
            str(tmp_path / "study.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["cutoff_date"] == "2023-01-15"
    assert isinstance(seen["band"].index, pd.DatetimeIndex)
    assert list(seen["band"]["lower"]) == [-1.0] * 30
    assert "title" not in seen  # the plot's own default is kept
    assert len(seen["eff"]) == 30

    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(effect),
            "--kind",
            "scm-event-study",
            "--band",
            str(band),
            "--out",
            str(tmp_path / "no_cutoff.pdf"),
        ],
    )
    assert res.exit_code != 0
    assert "--cutoff" in res.output


def test_cli_figure_scm_placebo_reads_the_band_columns_of_either_age(monkeypatch, tmp_path):
    """`--kind scm-placebo` shades whichever band columns the run wrote."""
    import pandas as pd
    from click.testing import CliRunner

    import normet.causal
    from normet.app.cli import _build_cli

    dates = pd.date_range("2023-01-01", periods=12, freq="D")
    space = tmp_path / "scm_placebo_space.csv"
    pd.DataFrame(
        {
            "date": dates,
            "observed": range(12),
            "synthetic": range(12),
            "effect": 0.0,
            "mean": 0.0,
            "p10": -0.2,
            "p90": 0.2,
            "p2_5": -0.4,
            "p97_5": 0.4,
        }
    ).to_csv(space)  # an unnamed leading index column, as the real file has
    seen: dict[str, object] = {}

    def fake_plot(bands_df, **kwargs):
        import matplotlib.figure

        seen.clear()
        seen.update({"bands": bands_df, **kwargs})
        return matplotlib.figure.Figure()

    monkeypatch.setattr(normet.causal, "plot_effect_with_bands", fake_plot)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(space),
            "--kind",
            "scm-placebo",
            "--cutoff",
            "2023-01-06",
            "--out",
            str(tmp_path / "space.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    bands = seen["bands"]
    assert "p2_5" not in bands.columns
    assert list(bands["lower"]) == [-0.4] * 12
    assert list(bands["upper"]) == [0.4] * 12
    assert "Unnamed: 0" not in bands.columns
    assert isinstance(bands.index, pd.DatetimeIndex)
    assert "space" in seen["title"]

    later = tmp_path / "scm_placebo_time.csv"
    pd.DataFrame(
        {
            "date": dates,
            "effect": 0.0,
            "lower": -0.3,
            "upper": 0.3,
        }
    ).to_csv(later, index=False)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(later),
            "--kind",
            "scm-placebo",
            "--cutoff",
            "2023-01-06",
            "--out",
            str(tmp_path / "time.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert list(seen["bands"]["lower"]) == [-0.3] * 12
    assert "time" in seen["title"]

    bare = tmp_path / "scm_placebo_bare.csv"
    pd.DataFrame({"date": dates, "observed": range(12)}).to_csv(bare, index=False)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(bare),
            "--kind",
            "scm-placebo",
            "--cutoff",
            "2023-01-06",
            "--out",
            str(tmp_path / "bare.pdf"),
        ],
    )
    assert res.exit_code != 0
    assert "placebo run" in res.output


def test_cli_figure_scm_uncertainty_rebuilds_the_resampling_table(monkeypatch, tmp_path):
    """`--kind scm-uncertainty` rebuilds the dict `plot_uncertainty_bands` reads."""
    import pandas as pd
    from click.testing import CliRunner

    import normet.causal
    from normet.app.cli import _build_cli

    dates = pd.date_range("2023-01-01", periods=10, freq="D")
    seen: dict[str, object] = {}

    def fake_plot(out, **kwargs):
        import matplotlib.figure

        seen.clear()
        seen.update({"out": out, **kwargs})
        return matplotlib.figure.Figure()

    monkeypatch.setattr(normet.causal, "plot_uncertainty_bands", fake_plot)
    boot = tmp_path / "scm_uncertainty_bootstrap.csv"
    pd.DataFrame(
        {
            "date": dates,
            "effect": range(10),
            "low": [-0.5] * 10,
            "high": [0.5] * 10,
        }
    ).to_csv(boot, index=False)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(boot),
            "--kind",
            "scm-uncertainty",
            "--cutoff",
            "2023-01-05",
            "--out",
            str(tmp_path / "boot.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    out = seen["out"]
    assert list(out["treated"]["effect"]) == list(range(10))
    assert list(out["low"]) == [-0.5] * 10
    assert list(out["high"]) == [0.5] * 10
    assert "jackknife_effects" not in out
    assert "bootstrap" in seen["title"]

    jack = tmp_path / "scm_uncertainty_jackknife.csv"
    boot.rename(jack)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(jack),
            "--kind",
            "scm-uncertainty",
            "--cutoff",
            "2023-01-05",
            "--out",
            str(tmp_path / "jack.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "jackknife_effects" in seen["out"]
    assert "jackknife" in seen["title"]

    no_high = tmp_path / "scm_uncertainty_broken.csv"
    pd.DataFrame({"date": dates, "effect": range(10), "low": 0.0}).to_csv(no_high, index=False)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(no_high),
            "--kind",
            "scm-uncertainty",
            "--cutoff",
            "2023-01-05",
            "--out",
            str(tmp_path / "broken.pdf"),
        ],
    )
    assert res.exit_code != 0
    assert "high" in res.output


def test_cli_figure_jepa_anomalies_reads_the_score_strip_and_episodes(monkeypatch, tmp_path):
    """`--kind jepa-anomalies` draws the series against the run's innovation strip."""
    import pandas as pd
    from click.testing import CliRunner

    import normet.world_model.plotting
    from normet.app.cli import _build_cli

    dates = pd.date_range("2023-01-01", periods=20, freq="D")
    record = tmp_path / "panel.csv"
    pd.DataFrame({"date": dates, "value": range(20), "t2m": 1.0}).to_csv(record, index=False)
    scores = tmp_path / "panel_scores.csv"
    pd.DataFrame({"date": dates, "score": [0.5] * 20, "threshold": 2.5}).to_csv(scores, index=False)
    events = tmp_path / "panel_events.csv"
    pd.DataFrame(
        {
            "start": [dates[4], dates[12]],
            "end": [dates[5], dates[14]],
            "n": [2, 3],
            "max_score": [4.0, 5.0],
            "mean_score": [3.5, 4.2],
        }
    ).to_csv(events, index=False)
    seen: dict[str, object] = {}

    def fake_plot(df, score_values, **kwargs):
        import matplotlib.figure

        seen.clear()
        seen.update({"df": df, "scores": score_values, **kwargs})
        return matplotlib.figure.Figure(), None

    monkeypatch.setattr(normet.world_model.plotting, "plot_jepa_anomalies", fake_plot)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(record),
            "--kind",
            "jepa-anomalies",
            "--score",
            str(scores),
            "--events",
            str(events),
            "--out",
            str(tmp_path / "anom.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["value_col"] == "value"
    assert seen["threshold"] == 2.5
    assert isinstance(seen["scores"].index, pd.DatetimeIndex)
    assert list(seen["scores"]) == [0.5] * 20
    assert list(seen["events"]["start"])[0] == dates[4]
    assert len(seen["df"]) == 20

    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(record),
            "--kind",
            "jepa-anomalies",
            "--score",
            str(scores),
            "--events",
            str(events),
            "--threshold",
            "4",
            "--value-col",
            "value",
            "--out",
            str(tmp_path / "anom4.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["threshold"] == 4.0

    # A classical strip's sidecar names the column that was scored; without
    # the flag, the figure follows it.
    scored = tmp_path / "normalised.csv"
    pd.DataFrame({"date": dates, "pm25": range(20)}).to_csv(scored, index=False)
    (tmp_path / "panel_scores.csv.json").write_text(
        '{"source": "' + str(scored) + '", "column": "pm25", "method": "iqr"}',
        encoding="utf-8",
    )
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(scored),
            "--kind",
            "jepa-anomalies",
            "--score",
            str(scores),
            "--events",
            str(events),
            "--out",
            str(tmp_path / "anom_sidecar.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["value_col"] == "pm25"

    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(record),
            "--kind",
            "jepa-anomalies",
            "--score",
            str(scores),
            "--events",
            str(events),
            "--value-col",
            "pm25",
            "--out",
            str(tmp_path / "anom_bad.pdf"),
        ],
    )
    assert res.exit_code != 0
    assert "--value-col" in res.output

    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(record),
            "--kind",
            "jepa-anomalies",
            "--events",
            str(events),
            "--out",
            str(tmp_path / "anom_noscore.pdf"),
        ],
    )
    assert res.exit_code != 0
    assert "--score" in res.output


def test_cli_figure_polar_bins_the_named_columns(monkeypatch, tmp_path):
    """`--kind polar` draws the wind-direction × speed statistic at print size."""
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.viz import plotting

    record = tmp_path / "wind.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=24, freq="h"),
            "pm25": range(24),
            "wd": [i * 15 for i in range(24)],
            "ws": [1.0 + (i % 5) for i in range(24)],
        }
    ).to_csv(record, index=False)
    seen: dict[str, object] = {}

    def fake_polar(df, **kwargs):
        import matplotlib.figure

        seen.clear()
        seen.update({"df": df, **kwargs})
        return matplotlib.figure.Figure()

    monkeypatch.setattr(plotting, "polar_plot", fake_polar)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(record),
            "--kind",
            "polar",
            "--value-col",
            "pm25",
            "--out",
            str(tmp_path / "polar.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["target"] == "pm25"
    assert seen["ws_col"] == "ws" and seen["wd_col"] == "wd"
    assert seen["statistic"] == "mean"

    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(record),
            "--kind",
            "polar",
            "--value-col",
            "pm25",
            "--ws-col",
            "ws",
            "--wd-col",
            "wd",
            "--statistic",
            "p95",
            "--title",
            "PM2.5 by wind",
            "--out",
            str(tmp_path / "polar95.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["statistic"] == "p95"
    assert seen["title"] == "PM2.5 by wind"

    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(record),
            "--kind",
            "polar",
            "--value-col",
            "no2",
            "--out",
            str(tmp_path / "polar_bad.pdf"),
        ],
    )
    assert res.exit_code != 0
    assert "--value-col" in res.output


def test_cli_figure_roses_draws_frequency_and_pollution_panels(monkeypatch, tmp_path):
    """`--kind roses` pairs the wind rose with the pollution rose."""
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.viz import plotting

    record = tmp_path / "wind.csv"
    pd.DataFrame(
        {
            "pm25": range(16),
            "wd": [i * 22.5 for i in range(16)],
            "ws": [0.5 + (i % 4) for i in range(16)],
        }
    ).to_csv(record, index=False)
    calls: list[dict[str, object]] = []

    def fake_wind(df, **kwargs):
        calls.append({"fn": "wind", **kwargs})
        return kwargs["ax"]

    def fake_pollution(df, **kwargs):
        calls.append({"fn": "pollution", **kwargs})
        return kwargs["ax"]

    monkeypatch.setattr(plotting, "wind_rose", fake_wind)
    monkeypatch.setattr(plotting, "pollution_rose", fake_pollution)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(record),
            "--kind",
            "roses",
            "--value-col",
            "pm25",
            "--out",
            str(tmp_path / "roses.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert [call["fn"] for call in calls] == ["wind", "pollution"]
    assert calls[0]["ws_col"] == "ws" and calls[0]["wd_col"] == "wd"
    assert calls[1]["target"] == "pm25" and calls[1]["wd_col"] == "wd"
    assert calls[0]["ax"] is not calls[1]["ax"]

    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(record),
            "--kind",
            "roses",
            "--value-col",
            "pm25",
            "--ws-col",
            "missing",
            "--out",
            str(tmp_path / "roses_bad.pdf"),
        ],
    )
    assert res.exit_code != 0
    assert "missing" in res.output


def test_cli_figure_cycles_profiles_the_named_series(monkeypatch, tmp_path):
    """`--kind cycles` draws the diurnal/weekly/seasonal profiles."""
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.viz import plotting

    record = tmp_path / "record.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", "2023-12-31", freq="D"),
            "pm25": range(730),
            "no2": range(730, 1460),
        }
    ).to_csv(record, index=False)
    seen: dict[str, object] = {}

    def fake_cycles(df, columns, **kwargs):
        import matplotlib.figure

        seen.clear()
        seen.update({"df": df, "columns": list(columns), **kwargs})
        return matplotlib.figure.Figure()

    monkeypatch.setattr(plotting, "cycle_profiles", fake_cycles)
    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(record),
            "--kind",
            "cycles",
            "--value-col",
            "pm25",
            "--out",
            str(tmp_path / "cycles.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["columns"] == ["pm25"]
    assert seen["cycles"] is None

    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(record),
            "--kind",
            "cycles",
            "--columns",
            "pm25,no2",
            "--cycles",
            "hour,month",
            "--out",
            str(tmp_path / "cycles2.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["columns"] == ["pm25", "no2"]
    assert seen["cycles"] == ["hour", "month"]

    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(record),
            "--kind",
            "cycles",
            "--value-col",
            "pm25",
            "--cycles",
            "fortnight",
            "--out",
            str(tmp_path / "cycles_bad.pdf"),
        ],
    )
    assert res.exit_code != 0
    assert "fortnight" in res.output

    res = CliRunner().invoke(
        _build_cli(),
        ["figure", str(record), "--kind", "cycles", "--out", str(tmp_path / "cycles_none.pdf")],
    )
    assert res.exit_code != 0
    assert "--value-col" in res.output


def test_cli_figure_series_draws_one_column_with_its_interval(monkeypatch, tmp_path):
    """`--kind series` redraws a record column with its written interval."""
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.viz import plotting

    dates = pd.date_range("2023-01-01", periods=30, freq="D")
    record = tmp_path / "series.csv"
    pd.DataFrame(
        {
            "date": dates,
            "value": range(30),
            "pm25": range(30, 60),
            "lo": [-1.0] * 30,
            "hi": [1.0] * 30,
        }
    ).to_csv(record, index=False)
    seen: dict[str, object] = {}

    def fake_series(df, target, **kwargs):
        import matplotlib.figure

        seen.clear()
        seen.update({"df": df, "target": target, **kwargs})
        return matplotlib.figure.Figure()

    monkeypatch.setattr(plotting, "time_series_plot", fake_series)
    res = CliRunner().invoke(
        _build_cli(),
        ["figure", str(record), "--kind", "series", "--out", str(tmp_path / "s.pdf")],
    )
    assert res.exit_code == 0, res.output
    assert seen["target"] == "value"
    assert seen["ci_low"] is None and seen["ci_high"] is None
    assert seen["resample"] is None

    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(record),
            "--kind",
            "series",
            "--value-col",
            "pm25",
            "--ci-low",
            "lo",
            "--ci-high",
            "hi",
            "--resample",
            "D",
            "--title",
            "PM2.5",
            "--out",
            str(tmp_path / "s2.pdf"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["target"] == "pm25"
    assert seen["ci_low"] == "lo" and seen["ci_high"] == "hi"
    assert seen["resample"] == "D" and seen["title"] == "PM2.5"

    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(record),
            "--kind",
            "series",
            "--value-col",
            "no2",
            "--out",
            str(tmp_path / "s_bad.pdf"),
        ],
    )
    assert res.exit_code != 0
    assert "--value-col" in res.output

    res = CliRunner().invoke(
        _build_cli(),
        [
            "figure",
            str(record),
            "--kind",
            "series",
            "--ci-low",
            "lower",
            "--out",
            str(tmp_path / "s_bad_ci.pdf"),
        ],
    )
    assert res.exit_code != 0
    assert "lower" in res.output


def test_cli_figure_letters_the_panels_on_request(monkeypatch, tmp_path):
    """`--panel-letters` letters the print-sized figure; the default leaves it plain."""
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.viz import figstyle

    record = tmp_path / "s.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=10, freq="h"),
            "value": range(10),
        }
    ).to_csv(record, index=False)
    seen: list[dict[str, object]] = []

    def fake_letters(fig, style, **kwargs):
        seen.append({"style": style, "fig": fig, **kwargs})
        return []

    monkeypatch.setattr(figstyle, "label_panels", fake_letters)
    args = ["figure", str(record), "--kind", "series", "--out", str(tmp_path / "s.pdf")]
    res = CliRunner().invoke(_build_cli(), args)
    assert res.exit_code == 0, res.output
    assert seen == []

    res = CliRunner().invoke(
        _build_cli(),
        [
            *args,
            "--panel-letters",
            "a",
            "--panel-start",
            "c",
            "--panel-plain",
            "--panel-size",
            "7",
        ],
    )
    assert res.exit_code == 0, res.output
    assert len(seen) == 1
    assert seen[0]["style"] == "a" and seen[0]["start"] == "c"
    assert seen[0]["bold"] is False and seen[0]["size"] == 7.0

    # The first panel's letter is one letter; the dialog offers a list, and
    # panel_letters would otherwise fail on the code point from inside.
    res = CliRunner().invoke(_build_cli(), [*args, "--panel-letters", "a", "--panel-start", "cd"])
    assert res.exit_code != 0
    assert "one letter" in res.output


def test_cli_figure_takes_the_dialog_titles_height_and_formulas(monkeypatch, tmp_path):
    """--title draws the titles, --no-titles overrides it, and --height-mm /
    --no-formulas reach the layout pass as the Qt print dialog's switches do."""
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.viz import figstyle

    record = tmp_path / "s.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=10, freq="h"),
            "value": range(10),
        }
    ).to_csv(record, index=False)
    seen: list[dict[str, object]] = []

    def fake_layout(fig, preset, width=None, height=None, **kwargs):
        seen.append({"width": width, "height": height, **kwargs})
        return lambda: None

    monkeypatch.setattr(figstyle, "to_print", fake_layout)
    base = ["figure", str(record), "--kind", "series", "--out", str(tmp_path / "s.pdf")]
    res = CliRunner().invoke(_build_cli(), base)
    assert res.exit_code == 0, res.output
    # Titles are a caption's unless asked for; formulas are chemistry's.
    assert seen[-1] == {"width": None, "height": None, "formulas": True, "title": False}

    res = CliRunner().invoke(
        _build_cli(),
        [*base, "--title", "Figure 1", "--height-mm", "120", "--no-formulas"],
    )
    assert res.exit_code == 0, res.output
    # A title the caller asked for is drawn, with the panels' titles.
    assert seen[-1] == {"width": None, "height": 120.0, "formulas": False, "title": True}

    res = CliRunner().invoke(_build_cli(), [*base, "--title", "Figure 1", "--no-titles"])
    assert res.exit_code == 0, res.output
    assert seen[-1]["title"] is False


def test_cli_figure_takes_the_dialog_legend_and_line_adjustments(monkeypatch, tmp_path):
    """--legend-loc/columns/size/frame and --line-width/--marker-size reach restyle;
    the default asks for no adjustment."""
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.viz import figstyle

    record = tmp_path / "s.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=10, freq="h"),
            "value": range(10),
        }
    ).to_csv(record, index=False)
    seen: list[dict[str, object]] = []

    def fake_restyle(fig, **kwargs):
        seen.append(kwargs)

    monkeypatch.setattr(figstyle, "restyle", fake_restyle)
    base = ["figure", str(record), "--kind", "series", "--out", str(tmp_path / "s.pdf")]
    res = CliRunner().invoke(_build_cli(), base)
    assert res.exit_code == 0, res.output
    assert seen[-1] == {
        "legend_loc": None,
        "legend_columns": None,
        "legend_size": None,
        "legend_frame": None,
        "line_width": None,
        "marker_size": None,
        "tick_size": None,
        "tick_rotation": None,
    }

    res = CliRunner().invoke(
        _build_cli(),
        [
            *base,
            "--legend-loc",
            "lower left",
            "--legend-columns",
            "2",
            "--legend-size",
            "9",
            "--legend-frame",
            "--line-width",
            "2.5",
            "--marker-size",
            "6",
            "--tick-size",
            "7",
            "--tick-rotation",
            "30",
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen[-1] == {
        "legend_loc": "lower left",
        "legend_columns": 2,
        "legend_size": 9.0,
        "legend_frame": True,
        "line_width": 2.5,
        "marker_size": 6.0,
        "tick_size": 7.0,
        "tick_rotation": 30.0,
    }

    res = CliRunner().invoke(_build_cli(), [*base, "--legend-frame", "--no-legend-frame"])
    assert res.exit_code == 0, res.output
    assert seen[-1]["legend_frame"] is False


def test_cli_figure_moves_the_colour_bars_on_request(monkeypatch, tmp_path):
    """--colorbar-loc asks for a side; the default leaves the bars as drawn."""
    import pandas as pd
    from click.testing import CliRunner

    from normet.app.cli import _build_cli
    from normet.viz import figstyle

    record = tmp_path / "s.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=10, freq="h"),
            "value": range(10),
        }
    ).to_csv(record, index=False)
    seen: list[str | None] = []
    sized: list[tuple[float | None, float | None]] = []

    def fake_side(fig, side):
        seen.append(side)
        return 0

    def fake_size(fig, width, height):
        sized.append((width, height))
        return 0

    monkeypatch.setattr(figstyle, "colorbar_side", fake_side)
    monkeypatch.setattr(figstyle, "colorbar_size", fake_size)
    base = ["figure", str(record), "--kind", "series", "--out", str(tmp_path / "s.pdf")]
    res = CliRunner().invoke(_build_cli(), base)
    assert res.exit_code == 0, res.output
    assert seen[-1] is None and sized[-1] == (None, None)

    res = CliRunner().invoke(
        _build_cli(),
        [
            *base,
            "--colorbar-loc",
            "bottom",
            "--colorbar-width-mm",
            "40",
            "--colorbar-height-mm",
            "5",
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen[-1] == "bottom" and sized[-1] == (40.0, 5.0)
