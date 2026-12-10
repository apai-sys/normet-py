"""The tools an assistant drives normet with (:mod:`normet.agent`).

Each returns text -- normet's own readings (:mod:`normet.agent.readings`) --
or, for a figure, its caption and a PNG. A job's tool starts a ``normet``
command and returns at once (:mod:`normet.agent.jobs`); its status is asked
for after, and once it has ended its status carries the readings of what it
wrote.

Files are read and written only under the folders allowed:
``$NORMET_MCP_ROOTS`` (folders separated as PATH separates them), the user's
home folder where it is not set, and the jobs' own folder.
"""

from __future__ import annotations

import io
import json
import os
from collections.abc import Callable
from typing import Any

import pandas as pd

from normet.viz import style as S

from . import readings
from .jobs import JobStore

#: The examples normet ships, by the name a tool takes them by:
#: (loader in normet.datasets, what it is).
EXAMPLES: dict[str, tuple[str, str]] = {
    "my1": (
        "load_my1",
        "Hourly NO2 and meteorology at London Marylebone Road (MY1), Jan–Aug 2020: "
        "a single site, for do-all, decompose and cv (target NO2).",
    ),
    "my1_pm25": (
        "load_my1_pm25",
        "Hourly PM2.5 and meteorology at MY1, Jan–Aug 2020 (target PM2.5).",
    ),
    "scm": (
        "load_scm",
        "Monthly de-weathered NO2 at 104 UK sites, 2016–2021 (unit column 'code', "
        "outcomes NO2_obs / NO2_dw): a panel for synthetic control, e.g. the ULEZ at MY1.",
    ),
}

#: The figures a tool draws: kind -> what it shows and what it is drawn from.
FIGURES: dict[str, str] = {
    "normalised": "observed and normalised series, daily means (a run or a normalised CSV)",
    "model": "observed against predicted on the held-out rows (a run)",
    "importance": "the model's feature importance (a run)",
    "decomposition": "each component of a decomposition over time (a decomposition CSV)",
    "scm": "the treated unit against its synthetic control (an SCM CSV; cutoff marks the date)",
    "imputation": "observed series with imputed gaps and predictive interval (an imputation CSV)",
}

#: What each job writes, read back once it has ended.
_OUTPUTS = {
    "do_all": "normalised.csv",
    "decompose": "decomposition.csv",
    "deweather": "normalised.csv",
    "scm": "scm.csv",
    "cv": "cv.csv",
    "impute": "imputed.csv",
    "backtest": "backtest.csv",
    "events": "events.csv",
    "normalise_ox": "ox_species.csv",
    "normalise_regime": "regime_normalised.csv",
    "normalise_path": "path_normalised.csv",
    "normalise_tracer": "tracer_normalised.csv",
    "simex_deweather": "simex_normalised.csv",
    "icn_decompose": "icn_decomposition.csv",
    "shapley_interactions": "interactions.csv",
    "benchmark": "benchmark/benchmark.csv",
    "invert_multisite": "inversion/summary.json",
    "met_features": "met_features.csv",
    "world_model": "world_model.csv",
}


def _is_chronos_backend(backend: str | None) -> bool:
    """Whether *backend* names the Chronos path (canonical name or an alias)."""
    from normet.foundation.estimator import is_chronos_backend

    return is_chronos_backend(backend)


def _cut(text: str, limit: int = 4000) -> str:
    return text if len(text) <= limit else "…" + text[-limit:]


class Tools:
    """normet's tools over one job store and one set of allowed folders."""

    def __init__(self, store: JobStore | None = None, roots: list[str] | None = None) -> None:
        self.store = store or JobStore()
        if roots is None:
            env = os.environ.get("NORMET_MCP_ROOTS", "")
            roots = [p for p in env.split(os.pathsep) if p] or [os.path.expanduser("~")]
        self.roots = [os.path.realpath(os.path.expanduser(r)) for r in roots]

    # -- files ------------------------------------------------------------------
    def _allowed(self, path: str) -> bool:
        real = os.path.realpath(path)
        for root in [*self.roots, os.path.realpath(self.store.home)]:
            if real == root or real.startswith(root.rstrip(os.sep) + os.sep):
                return True
        return False

    def path(self, given: str, must_exist: bool = True) -> str:
        """*given* as an absolute path inside the allowed folders, or PermissionError."""
        p = os.path.abspath(os.path.expanduser(str(given)))
        if not self._allowed(p):
            raise PermissionError(
                f"{p} is outside the folders normet may use ({os.pathsep.join(self.roots)}); "
                "set NORMET_MCP_ROOTS to allow another"
            )
        if must_exist and not os.path.exists(p):
            raise FileNotFoundError(f"no file {p}")
        return p

    def list_examples(self) -> str:
        """The bundled examples, by the name a tool takes them by."""
        return "\n".join(f"{name}: {about}" for name, (_, about) in EXAMPLES.items())

    def example_path(self, name: str) -> str:
        """An example written as a CSV in the store's folder (once), its path."""
        if name not in EXAMPLES:
            raise ValueError(f"no example {name!r}; the examples are {', '.join(EXAMPLES)}")
        folder = os.path.join(self.store.home, "examples")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{name}.csv")
        if not os.path.exists(path):
            from normet import datasets

            getattr(datasets, EXAMPLES[name][0])().to_csv(path + ".part", index=False)
            os.replace(path + ".part", path)
        return path

    def _source(self, data: str | None, example: str | None) -> str:
        if (data is None) == (example is None):
            raise ValueError("give one of data=<path of a table> or example=<name>")
        return self.example_path(example) if example is not None else self.path(str(data))

    @staticmethod
    def _table(path: str) -> pd.DataFrame:
        from pathlib import Path

        from normet.app.cli import _load_table

        return _load_table(Path(path))

    # -- the data ---------------------------------------------------------------
    def inspect_data(
        self, data: str | None = None, example: str | None = None, target: str | None = None
    ) -> str:
        """A table before anything is fitted: its size and span, the time step and
        gaps, each numeric column's role, missing values and range, and -- with
        *target* -- each column's correlation with it."""
        path = self._source(data, example)
        return readings.data_reading(self._table(path), target, name=os.path.basename(path))

    # -- the trend (synchronous: it is statistics on a table, it is no job) ----
    def trend(
        self,
        path: str,
        column: str | None = None,
        seasonal: int | None = None,
        n_bootstrap: int = 1000,
        seed: int = 7_654_321,
        name: str | None = None,
    ) -> str:
        """normet.trend on one column of a result table (a decomposition's emi_total
        or met_total, a normalised table's normalised, a raw table's target):
        Mann-Kendall, the Theil-Sen slope, and the block-bootstrap-corrected
        interval and p where the record is autocorrelated -- reading as the
        window's own trend does."""
        df = self._table(self.path(path))
        if column is None:
            column = next(
                (
                    c
                    for c in ("emi_total", "met_total", "normalised", "observed")
                    if c in df.columns
                ),
                None,
            )
            if column is None:
                raise ValueError(
                    f"{os.path.basename(path)} has no trendable column in it: give "
                    "column=<one it has>"
                )
        if column not in df.columns:
            raise ValueError(f"{os.path.basename(path)} has no {column!r} column")
        s = df[column].copy()
        if not isinstance(df.index, pd.DatetimeIndex) and "date" in df.columns:
            s.index = pd.to_datetime(df["date"], errors="coerce")
        s.name = column
        from normet import trend

        result = trend(
            s,
            name=name or column,
            seasonal_period=seasonal,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        return readings.trend_reading(result, name=name or column)

    def trend_breaks(
        self,
        path: str,
        column: str | None = None,
        segments: int = 2,
        n_bootstrap: int = 500,
        seed: int = 7_654_321,
        name: str | None = None,
    ) -> str:
        """normet.detect_trend_breaks on one column of a result table -- where the
        trend breaks, if it does, each segment with its own Theil-Sen slope and
        interval, and the block-bootstrap p of the search over every candidate
        position. ``column`` names it where it has to; 'long-term' is the
        emission decomposition's separated long-term component (date_unix plus
        its base -- the cleaner input, the default), 'emission' its emi_total."""
        df = self._table(self.path(path))
        column = column or "long-term"
        if column == "long-term":
            for col in ("date_unix", "emi_base"):
                if col not in df.columns:
                    raise ValueError(
                        f"{os.path.basename(path)} has no {col!r} column: it is not an "
                        "emission decomposition, so it has no separated long-term "
                        "component; give column=<one it has>"
                    )
            vals = df["date_unix"] + df["emi_base"]
            col_name = "long-term"
        else:
            column = "emi_total" if column == "emission" else column
            if column not in df.columns:
                raise ValueError(f"{os.path.basename(path)} has no {column!r} column")
            vals = df[column]
            col_name = column
        s = vals.copy()
        if not isinstance(df.index, pd.DatetimeIndex) and "date" in df.columns:
            s.index = pd.to_datetime(df["date"], errors="coerce")
        s.name = col_name
        from normet import detect_trend_breaks

        result = detect_trend_breaks(
            s,
            name=name or col_name,
            max_segments=int(segments),
            n_bootstrap=int(n_bootstrap),
            seed=seed,
        )
        return readings.trend_breaks_reading(result, name=name or col_name)

    # -- jobs -------------------------------------------------------------------
    @staticmethod
    def _options(**opts: Any) -> list[str]:
        argv: list[str] = []
        for key, value in opts.items():
            if value is None or value == [] or value == "":
                continue
            if isinstance(value, (list, tuple)):
                value = ",".join(str(v) for v in value)
            argv += [f"--{key.replace('_', '-')}", str(value)]
        return argv

    def _start(self, kind: str, argv: list[str], label: str) -> str:
        job = self.store.submit(kind, argv, label=label)
        ahead = job.get("ahead")
        return (
            f"Started job {job['id']} ({kind}): {job['state']}"
            + (f", {ahead} ahead of it" if ahead else "")
            + f".\nCommand: {job['command']}\nAsk normet_job_status for how it goes."
        )

    def start_do_all(
        self,
        target: str,
        covariates: list[str],
        data: str | None = None,
        example: str | None = None,
        resample_vars: list[str] | None = None,
        backend: str | None = None,
        n_samples: int | None = None,
        split_method: str | None = None,
        train_fraction: float | None = None,
        normalise_method: str | None = None,
        method: str | None = None,
        n_strata: int | None = None,
        control_variates: bool = False,
        block_mode: str | None = None,
        block_hours: int | None = None,
        dml_cutoff_days: float | None = None,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Train a model of *target* on *covariates* and normalise it (``normet do-all``)."""
        if not covariates:
            raise ValueError("give the covariates (predictor columns) to train on")
        if normalise_method not in (None, "standard", "dml"):
            raise ValueError("normalise_method is 'standard' or 'dml'")
        if method not in (None, "auto", "fast", "quantized", "exact", "mc"):
            raise ValueError("method is 'auto', 'fast', 'quantized', 'exact', or 'mc'")
        if n_strata is not None and int(n_strata) < 2:
            raise ValueError("n_strata must be >= 2")
        if block_mode not in (None, "independent", "markov"):
            raise ValueError("block_mode is 'independent' or 'markov'")
        if block_mode == "markov" and (block_hours is None or int(block_hours) <= 1):
            raise ValueError("block_mode='markov' needs block_hours > 1")
        argv = ["do-all", self._source(data, example)] + self._options(
            target=target,
            covariates=covariates,
            resample_vars=resample_vars,
            backend=backend,
            n_samples=n_samples,
            split_method=split_method,
            train_fraction=train_fraction,
            normalise_method=normalise_method,
            method=method,
            n_strata=n_strata,
            block_mode=block_mode,
            block_hours=block_hours,
            dml_cutoff_days=dml_cutoff_days,
            seed=seed,
        )
        if control_variates:
            argv.append("--control-variates")
        argv += ["--out", _OUTPUTS["do_all"], "--run-path", "run"]
        return self._start("do_all", argv, label)

    def start_decompose(
        self,
        target: str,
        covariates: list[str],
        method: str = "emission",
        data: str | None = None,
        example: str | None = None,
        backend: str | None = None,
        n_samples: int | None = None,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Decompose *target* by time scale (``emission``) or by meteorological
        variable (``meteorology``) (``normet decompose``)."""
        if method not in ("emission", "meteorology"):
            raise ValueError("method is 'emission' or 'meteorology'")
        argv = ["decompose", self._source(data, example)] + self._options(
            target=target,
            covariates=covariates,
            method=method,
            backend=backend,
            n_samples=n_samples,
            seed=seed,
        )
        argv += ["--out", _OUTPUTS["decompose"]]
        return self._start("decompose", argv, label)

    def start_deweather(
        self,
        target: str,
        met_vars: list[str],
        data: str | None = None,
        example: str | None = None,
        method: str = "icn",
        estimate: str = "level",
        n_samples: int | None = None,
        context_length: int | None = None,
        prediction_length: int | None = None,
        log_transform: bool = False,
        surprise_tau: float | None = None,
        save_bank: bool = False,
        bank_path: str | None = None,
        seed: int | None = None,
        model_path: str | None = None,
        label: str = "",
    ) -> str:
        """Zero-shot Chronos normalisation / ICN-v1 (``normet deweather``)."""
        if not met_vars:
            raise ValueError("give the meteorological covariates (met_vars) to condition on")
        if method not in ("deweather", "icn"):
            raise ValueError(f"method must be 'deweather' or 'icn', got {method!r}")
        if estimate not in ("level", "paired"):
            raise ValueError(f"estimate must be 'level' or 'paired', got {estimate!r}")
        if (surprise_tau is not None or save_bank or bank_path) and method != "icn":
            raise ValueError("surprise_tau / save_bank / bank_path need method='icn'")
        if save_bank and bank_path:
            raise ValueError("save_bank and bank_path are mutually exclusive")
        ckpt = self.path(model_path) if model_path is not None else None
        argv = ["deweather", self._source(data, example)] + self._options(
            target=target,
            met_vars=met_vars,
            method=method,
            estimate=estimate,
            n_samples=n_samples,
            context_length=context_length,
            prediction_length=prediction_length,
            surprise_tau=surprise_tau,
            seed=seed,
            model_path=ckpt,
        )
        if log_transform:
            argv.append("--log-transform")
        if save_bank:
            argv += ["--save-bank", "bank"]
        if bank_path is not None:
            argv += ["--bank", self.path(bank_path)]
        argv += ["--out", _OUTPUTS["deweather"]]
        return self._start("deweather", argv, label)

    def start_scm(
        self,
        treated: str,
        cutoff: str,
        data: str | None = None,
        example: str | None = None,
        donors: list[str] | None = None,
        date_col: str | None = None,
        unit_col: str | None = None,
        outcome_col: str | None = None,
        backend: str | None = None,
        covariates: list[str] | None = None,
        resample_vars: list[str] | None = None,
        deweather_method: str | None = None,
        spillover_exposure: str | None = None,
        model_path: str | None = None,
        label: str = "",
    ) -> str:
        """A synthetic control of *treated* from the donors, its effect after
        *cutoff* (``normet scm``)."""
        ckpt = self.path(model_path) if model_path is not None else None
        if ckpt is not None and not _is_chronos_backend(backend):
            raise ValueError("model_path is only supported when backend='chronos'")
        argv = ["scm", self._source(data, example)] + self._options(
            treated=treated,
            cutoff=cutoff,
            donors=donors,
            date_col=date_col,
            unit_col=unit_col,
            outcome_col=outcome_col,
            backend=backend,
            covariates=covariates,
            resample_vars=resample_vars,
            deweather_method=deweather_method,
            spillover_exposure=spillover_exposure,
            model_path=ckpt,
        )
        argv += ["--out", _OUTPUTS["scm"]]
        return self._start("scm", argv, label)

    @staticmethod
    def _groups_spec(groups: dict[str, list[str]] | None) -> str | None:
        if not groups:
            return None
        return ";".join(f"{name}={','.join(cols)}" for name, cols in groups.items())

    def start_normalise_ox(
        self,
        o3_col: str,
        no2_col: str,
        covariates: list[str],
        data: str | None = None,
        example: str | None = None,
        no_col: str | None = "NO",
        resample_vars: list[str] | None = None,
        unit: str | None = None,
        method: str | None = None,
        backend: str | None = None,
        n_samples: int | None = None,
        cutoff_days: float | None = None,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Conserved Ox-NOx deweathering (``normet normalise-ox``).

        ``no_col=None`` asks for Ox without the NO leg. The CLI default is
        ``"NO"`` and ``_options`` drops empty strings, so the choice is sent
        as the explicit ``--no-col none`` sentinel.
        """
        if not covariates:
            raise ValueError("give the meteorological covariates to deweather against")
        argv = ["normalise-ox", self._source(data, example)]
        argv += ["--no-col", no_col if no_col else "none"]
        argv += self._options(
            o3_col=o3_col,
            no2_col=no2_col,
            covariates=covariates,
            resample_vars=resample_vars,
            unit=unit,
            method=method,
            backend=backend,
            n_samples=n_samples,
            cutoff_days=cutoff_days,
            seed=seed,
        )
        argv += [
            "--out",
            "ox_species.csv",
            "--ox-out",
            "ox_components.csv",
            "--nox-out",
            "nox_components.csv",
        ]
        return self._start("normalise_ox", argv, label)

    def start_world_model(
        self,
        targets: list[str],
        met_vars: list[str],
        data: str | None = None,
        example: str | None = None,
        met_head: str | None = None,
        model_backend: str | None = None,
        background: float | str | dict[str, float | str] | None = None,
        bg_quantile: float | None = None,
        n_samples: int | None = None,
        paired: bool = True,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Separable latent world-model de-weathering (``normet world-model``).

        Fits the latent model on the dated record and writes
        ``world_model.csv`` (one ``<species>_observed`` / ``_normalised`` /
        ``_factual`` block per target) and ``world_model_summary.json`` (the
        separability certificate). More than one target is allowed; the model
        then tests whether the mixing step commutes with the weather warp.
        """
        if not targets:
            raise ValueError("give the target column(s) to de-weather")
        if not met_vars:
            raise ValueError("give the meteorological covariates to condition on")
        bg_opt: str | None
        if background is None:
            bg_opt = None
        elif isinstance(background, dict):
            bg_opt = json.dumps(background)
        else:
            bg_opt = str(background)
        argv = ["world-model", self._source(data, example)]
        argv += self._options(
            target=targets,
            met=met_vars,
            met_head=met_head,
            model_backend=model_backend,
            background=bg_opt,
            bg_quantile=bg_quantile,
            n_samples=n_samples,
            seed=seed,
        )
        if not paired:
            argv += ["--unpaired"]
        argv += [
            "--out",
            _OUTPUTS["world_model"],
            "--summary",
            "world_model_summary.json",
        ]
        return self._start("world_model", argv, label)

    def start_normalise_regime(
        self,
        target: str,
        precursors: list[str],
        covariates: list[str],
        data: str | None = None,
        example: str | None = None,
        resample_vars: list[str] | None = None,
        method: str | None = None,
        backend: str | None = None,
        n_samples: int | None = None,
        cutoff_days: float | None = None,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Precursor-conditioned deweathering (``normet normalise-regime``)."""
        if not precursors:
            raise ValueError("give the primary tracer columns that define the regime")
        if not covariates:
            raise ValueError("give the meteorological covariates to deweather against")
        argv = ["normalise-regime", self._source(data, example)] + self._options(
            target=target,
            precursors=precursors,
            covariates=covariates,
            resample_vars=resample_vars,
            method=method,
            backend=backend,
            n_samples=n_samples,
            cutoff_days=cutoff_days,
            seed=seed,
        )
        argv += ["--out", "regime_normalised.csv", "--precursors-out", "regime_precursors.csv"]
        return self._start("normalise_regime", argv, label)

    def start_normalise_path(
        self,
        target: str,
        dispersion_vars: list[str],
        thermal_vars: list[str],
        data: str | None = None,
        example: str | None = None,
        activity_vars: list[str] | None = None,
        method: str | None = None,
        backend: str | None = None,
        conditional_k: int | None = None,
        stratify_by: list[str] | None = None,
        n_samples: int | None = None,
        log_transform: bool = False,
        paired: bool = False,
        compute_full_reference: bool = True,
        decouple_direct_thermal: bool = False,
        temp_col: str | None = None,
        heating_base_c: float | None = None,
        include_warm_kink: bool = False,
        cooling_base_c: float | None = None,
        smooth_degree: int | None = None,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Conditional path-specific deweathering preserving T -> E -> Y (``normet normalise-path``)."""
        if not dispersion_vars:
            raise ValueError("give the pure dispersion covariates to resample")
        if not thermal_vars:
            raise ValueError("give the thermal/radiative covariates to condition on")
        argv = ["normalise-path", self._source(data, example)] + self._options(
            target=target,
            dispersion_vars=dispersion_vars,
            thermal_vars=thermal_vars,
            activity_vars=activity_vars,
            method=method,
            backend=backend,
            conditional_k=conditional_k,
            stratify_by=stratify_by,
            n_samples=n_samples,
            temp_col=temp_col,
            heating_base=heating_base_c,
            cooling_base=cooling_base_c,
            smooth_degree=smooth_degree,
            seed=seed,
        )
        if log_transform:
            argv.append("--log-transform")
        if paired:
            argv.append("--paired")
        if not compute_full_reference:
            argv.append("--no-full-reference")
        if decouple_direct_thermal:
            argv.append("--decouple-direct-thermal")
        if include_warm_kink:
            argv.append("--include-warm-kink")
        argv += ["--out", _OUTPUTS["normalise_path"], "--summary-out", "path_summary.txt"]
        return self._start("normalise_path", argv, label)

    def start_normalise_tracer(
        self,
        target: str,
        tracer_col: str,
        data: str | None = None,
        example: str | None = None,
        target_bg: str | float | None = None,
        tracer_bg: str | float | None = None,
        bg_quantile: float | None = None,
        min_tracer_excess: float | None = None,
        reference_excess: str | float | None = None,
        chem_vars: list[str] | None = None,
        dispersion_vars: list[str] | None = None,
        label: str = "",
    ) -> str:
        """Conservative co-emitted tracer-ratio dispersion elimination (``normet normalise-tracer``)."""
        argv = ["normalise-tracer", self._source(data, example)] + self._options(
            target=target,
            tracer=tracer_col,
            target_bg=target_bg,
            tracer_bg=tracer_bg,
            bg_quantile=bg_quantile,
            min_tracer_excess=min_tracer_excess,
            reference_excess=reference_excess,
            chem_vars=chem_vars,
            dispersion_vars=dispersion_vars,
            out=_OUTPUTS["normalise_tracer"],
        )
        return self._start("normalise_tracer", argv, label)

    def start_simex_deweather(
        self,
        target: str,
        covariates: list[str],
        noise_sd: dict[str, float] | None = None,
        reanalysis_cols: dict[str, list[str]] | None = None,
        data: str | None = None,
        example: str | None = None,
        noise_mode: str | None = None,
        diurnal_night_multiplier: float | None = None,
        error_autocorr: float | None = None,
        error_tau_hours: float | None = None,
        lambdas: list[float] | None = None,
        n_sim: int | None = None,
        extrapolant: str | None = None,
        trend_estimator: str | None = None,
        method: str | None = None,
        backend: str | None = None,
        n_samples: int | None = None,
        log_transform: bool = False,
        paired: bool = False,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Model-agnostic SIMEX EIV debiasing (``normet simex-deweather``)."""
        if not covariates:
            raise ValueError("give the meteorological covariates")
        if not noise_sd and not reanalysis_cols:
            raise ValueError("provide noise_sd or reanalysis_cols for at least one covariate")
        argv = ["simex-deweather", self._source(data, example)] + self._options(
            target=target,
            covariates=covariates,
            noise_sd=json.dumps(noise_sd) if noise_sd else None,
            reanalysis_cols=json.dumps(reanalysis_cols) if reanalysis_cols else None,
            noise_mode=noise_mode,
            diurnal_night_multiplier=diurnal_night_multiplier,
            error_autocorr=error_autocorr,
            error_tau_hours=error_tau_hours,
            lambdas=",".join(str(x) for x in lambdas) if lambdas else None,
            n_sim=n_sim,
            extrapolant=extrapolant,
            trend_estimator=trend_estimator,
            method=method,
            backend=backend,
            n_samples=n_samples,
            seed=seed,
        )
        if log_transform:
            argv.append("--log-transform")
        if paired:
            argv.append("--paired")
        argv += [
            "--out",
            _OUTPUTS["simex_deweather"],
            "--curve-out",
            "simex_curve.csv",
            "--summary-out",
            "simex_summary.json",
        ]
        return self._start("simex_deweather", argv, label)

    def audit_mediation(
        self,
        target: str,
        data: str | None = None,
        example: str | None = None,
        temp_col: str = "t2m",
        dispersion_vars: list[str] | None = None,
        heating_base_c: float | None = None,
        include_warm_kink: bool = False,
        cooling_base_c: float = 24.0,
        smooth_degree: int = 1,
        log_transform: bool = False,
        switch_dates: list[str] | None = None,
        rdd_window_days: float = 14.0,
    ) -> str:
        """Synchronous RKD/HDD/RDD audit for temperature-driven emissions (T -> E -> Y)."""
        from normet import audit_thermal_mediation

        df = self._table(self._source(data, example))
        res = audit_thermal_mediation(
            df,
            target=target,
            temp_col=temp_col,
            dispersion_vars=dispersion_vars,
            heating_base_c=heating_base_c,
            include_warm_kink=include_warm_kink,
            cooling_base_c=cooling_base_c,
            smooth_degree=smooth_degree,
            log_transform=log_transform,
            switch_dates=switch_dates,
            rdd_window_days=rdd_window_days,
        )
        return res.summary()

    def audit_eiv(
        self,
        path: str,
        met_path: str | None = None,
        normalised_col: str = "normalised",
        observed_col: str = "observed",
        stability_proxy_cols: list[str] | None = None,
        blh_col: str = "blh",
        ws_col: str = "ws",
        temp_col: str = "t2m",
        day_hours: list[int] | None = None,
        night_hours: list[int] | None = None,
    ) -> str:
        """Synchronous diurnal well-mixed layer EIV leakage audit."""
        from normet import audit_diurnal_eiv

        df_norm = self._table(self.path(path))
        df_met = self._table(self.path(met_path)) if met_path is not None else None
        res = audit_diurnal_eiv(
            df_norm,
            df_met,
            normalised_col=normalised_col,
            observed_col=observed_col,
            stability_proxy_cols=stability_proxy_cols,
            blh_col=blh_col,
            ws_col=ws_col,
            temp_col=temp_col,
            day_hours=tuple(day_hours) if day_hours else (13, 14, 15, 16),
            night_hours=tuple(night_hours) if night_hours else (22, 23, 0, 1, 2, 3, 4, 5),
        )
        return res.summary()

    def calibrate_met(
        self,
        input_path: str,
        met_col: str = "blh",
        reference_col: str | None = None,
        reference_path: str | None = None,
        conditioning_cols: list[str] | None = None,
        model_type: str = "ridge",
        log_positive: bool = True,
        replace: bool = False,
        out_path: str | None = None,
    ) -> str:
        """Synchronous Regression Calibration of noisy reanalysis meteorology."""
        from normet import calibrate_met_errors

        df = self._table(self.path(input_path))
        ref_df = self._table(self.path(reference_path)) if reference_path is not None else None
        res = calibrate_met_errors(
            df,
            met_col=met_col,
            reference_col=reference_col,
            reference_df=ref_df,
            conditioning_cols=conditioning_cols,
            model_type=model_type,
            log_positive=log_positive,
            replace=replace,
        )
        if out_path is not None:
            dest = self.path(out_path, must_exist=False)
            os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
            res.df.to_csv(dest, index=False)
            return res.summary() + f"\nWrote calibrated table: {dest}"
        return res.summary()

    def fuse_blh(
        self,
        input_path: str,
        blh_col: str = "blh",
        proxy_cols: list[str] | None = None,
        ws_col: str = "ws",
        temp_col: str = "t2m",
        model_type: str = "ridge",
        kalman_tau_hours: float = 4.0,
        day_noise_fraction: float = 0.15,
        night_noise_ratio: float | None = None,
        replace: bool = False,
        output_col: str | None = None,
        out_path: str | None = None,
    ) -> str:
        """Synchronous zero-sonde latent BLH RTS Kalman fusion."""
        from normet import fuse_latent_blh

        df = self._table(self.path(input_path))
        res = fuse_latent_blh(
            df,
            blh_col=blh_col,
            proxy_cols=proxy_cols,
            ws_col=ws_col,
            temp_col=temp_col,
            model_type=model_type,
            kalman_tau_hours=kalman_tau_hours,
            day_noise_fraction=day_noise_fraction,
            night_noise_ratio=night_noise_ratio,
            output_col=output_col,
            replace=replace,
        )
        if out_path is not None:
            dest = self.path(out_path, must_exist=False)
            os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
            res.df.to_csv(dest, index=False)
            return res.summary() + f"\nWrote fused BLH table: {dest}"
        return res.summary()

    def start_icn_decompose(
        self,
        target: str,
        met_vars: list[str],
        data: str | None = None,
        example: str | None = None,
        estimate: str = "level",
        groups: dict[str, list[str]] | None = None,
        attribution: str | None = None,
        n_permutations: int | None = None,
        interactions: bool = False,
        context_length: int | None = None,
        prediction_length: int | None = None,
        seed: int | None = None,
        model_path: str | None = None,
        label: str = "",
    ) -> str:
        """In-context group-Shapley decomposition (``normet icn-decompose``)."""
        if not met_vars:
            raise ValueError("give the meteorological covariates to attribute")
        ckpt = self.path(model_path) if model_path is not None else None
        argv = ["icn-decompose", self._source(data, example)] + self._options(
            target=target,
            met_vars=met_vars,
            estimate=estimate,
            groups=self._groups_spec(groups),
            attribution=attribution,
            n_permutations=n_permutations,
            context_length=context_length,
            prediction_length=prediction_length,
            seed=seed,
            model_path=ckpt,
        )
        if interactions:
            argv.append("--interactions")
        argv += ["--out", "icn_decomposition.csv", "--interactions-out", "icn_interactions.csv"]
        return self._start("icn_decompose", argv, label)

    def start_shapley_interactions(
        self,
        target: str,
        covariates: list[str],
        data: str | None = None,
        example: str | None = None,
        backend: str | None = None,
        n_samples: int | None = None,
        groups: dict[str, list[str]] | None = None,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Second-order Shapley interaction indices (``normet shapley-interactions``)."""
        if not covariates:
            raise ValueError("give the covariates to attribute")
        argv = ["shapley-interactions", self._source(data, example)] + self._options(
            target=target,
            covariates=covariates,
            backend=backend,
            n_samples=n_samples,
            groups=self._groups_spec(groups),
            seed=seed,
        )
        argv += ["--out", "interactions.csv", "--decomposition-out", "interactions_decomp.csv"]
        return self._start("shapley_interactions", argv, label)

    def make_benchmark(
        self,
        family: str = "F1_additive",
        n_days: int | None = None,
        seed: int | None = None,
        evaluate: str | None = None,
        col: str | None = None,
        label: str = "",
    ) -> str:
        """Generate a synthetic benchmark and optionally score a normalised table."""
        argv = ["benchmark"] + self._options(
            family=family,
            n_days=n_days,
            seed=seed,
            evaluate=self.path(evaluate) if evaluate is not None else None,
            col=col,
            out="benchmark",
        )
        return self._start("benchmark", argv, label)

    def make_met_features(
        self,
        input_path: str,
        include_memory: bool = False,
        include_stability: bool = False,
        upper_temp_col: str | None = None,
        upper_height_m: float | None = None,
        net_lw_col: str | None = None,
        group_col: str | None = None,
        residence_tau_hours: float | None = None,
        temp_unit: str | None = None,
        label: str = "",
    ) -> str:
        """Add meteorological physics features (``normet met-features``)."""
        argv = ["met-features", self.path(input_path)]
        if include_memory:
            argv.append("--include-memory")
        if include_stability:
            argv.append("--include-stability")
        argv += self._options(
            upper_temp=upper_temp_col,
            upper_height_m=upper_height_m,
            net_lw=net_lw_col,
            group_col=group_col,
            residence_tau_hours=residence_tau_hours,
            temp_unit=temp_unit,
            out=_OUTPUTS["met_features"],
        )
        return self._start("met_features", argv, label)

    def invert_multisite(
        self,
        footprints: dict[str, str],
        series: str,
        date_col: str | None = None,
        unit_col: str | None = None,
        value_col: str | None = None,
        region_cols: list[str] | None = None,
        spatial_alpha: float | None = None,
        spatial_scale_km: float | None = None,
        n_bootstrap: int | None = None,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Joint multi-receptor footprint inversion (``normet invert-footprints``)."""
        if not footprints:
            raise ValueError("give at least one site -> footprint table")
        argv = ["invert-footprints"] + self._options(
            series=self.path(series),
            date_col=date_col,
            unit_col=unit_col,
            value_col=value_col,
            region_cols=region_cols,
            spatial_alpha=spatial_alpha,
            spatial_scale_km=spatial_scale_km,
            n_bootstrap=n_bootstrap,
            seed=seed,
            out="inversion",
        )
        for site, path in footprints.items():
            argv += ["--footprint", f"{site}={self.path(path)}"]
        return self._start("invert_multisite", argv, label)

    def start_cv(
        self,
        target: str,
        covariates: list[str],
        data: str | None = None,
        example: str | None = None,
        n_splits: int | None = None,
        gap: int | None = None,
        backend: str | None = None,
        label: str = "",
    ) -> str:
        """Time-series cross-validation of a model of *target* (``normet cv``)."""
        argv = ["cv", self._source(data, example)] + self._options(
            target=target, covariates=covariates, n_splits=n_splits, gap=gap, backend=backend
        )
        argv += ["--out", _OUTPUTS["cv"]]
        return self._start("cv", argv, label)

    def start_impute(
        self,
        target: str,
        met_vars: list[str] | None = None,
        data: str | None = None,
        example: str | None = None,
        direction: str = "bidirectional",
        max_gap: int | None = None,
        calibrate: bool = False,
        context_length: int | None = None,
        prediction_length: int | None = None,
        model_path: str | None = None,
        label: str = "",
    ) -> str:
        """Covariate-conditioned Chronos gap imputation (``normet impute``)."""
        if direction not in ("bidirectional", "forward", "backward"):
            raise ValueError(
                f"direction must be 'bidirectional', 'forward', or 'backward', got {direction!r}"
            )
        ckpt = self.path(model_path) if model_path is not None else None
        argv = ["impute", self._source(data, example)] + self._options(
            target=target,
            met_vars=met_vars,
            direction=direction,
            max_gap=max_gap,
            context_length=context_length,
            prediction_length=prediction_length,
            model_path=ckpt,
        )
        if calibrate:
            argv.append("--calibrate")
        argv += ["--out", _OUTPUTS["impute"]]
        return self._start("impute", argv, label)

    def start_backtest(
        self,
        target: str,
        met_vars: list[str] | None = None,
        data: str | None = None,
        example: str | None = None,
        horizon: int | None = None,
        stride: int | None = None,
        calibrate: bool = False,
        calibration_frac: float | None = None,
        context_length: int | None = None,
        prediction_length: int | None = None,
        model_path: str | None = None,
        label: str = "",
    ) -> str:
        """Rolling probabilistic Chronos backtest (``normet backtest``)."""
        ckpt = self.path(model_path) if model_path is not None else None
        argv = ["backtest", self._source(data, example)] + self._options(
            target=target,
            met_vars=met_vars,
            horizon=horizon,
            stride=stride,
            calibration_frac=calibration_frac,
            context_length=context_length,
            prediction_length=prediction_length,
            model_path=ckpt,
        )
        if calibrate:
            argv.append("--calibrate")
        argv += ["--out", _OUTPUTS["backtest"]]
        return self._start("backtest", argv, label)

    def start_events(
        self,
        value_col: str,
        method: str = "iqr",
        covariates: list[str] | None = None,
        data: str | None = None,
        example: str | None = None,
        alpha: float | None = None,
        k: float | None = None,
        min_length: int | None = None,
        direction: str | None = None,
        adaptive: bool = False,
        context_length: int | None = None,
        prediction_length: int | None = None,
        model_path: str | None = None,
        label: str = "",
    ) -> str:
        """Detect anomalous episodes (classical or conditional ``chronos``, ``normet events``)."""
        if method not in ("iqr", "isolation", "stl_residual", "chronos"):
            raise ValueError(
                f"method must be 'iqr', 'isolation', 'stl_residual', or 'chronos', got {method!r}"
            )
        if direction is not None and direction not in ("both", "high", "low"):
            raise ValueError(f"direction must be 'both', 'high', or 'low', got {direction!r}")
        ckpt = self.path(model_path) if model_path is not None else None
        if ckpt is not None and method != "chronos":
            raise ValueError("model_path is only supported when method='chronos'")
        if adaptive and method != "chronos":
            raise ValueError("adaptive is only supported when method='chronos'")
        argv = ["events", self._source(data, example)] + self._options(
            value_col=value_col,
            method=method,
            covariates=covariates,
            alpha=alpha,
            k=k,
            min_length=min_length,
            direction=direction,
            context_length=context_length,
            prediction_length=prediction_length,
            model_path=ckpt,
        )
        if adaptive:
            argv.append("--adaptive")
        argv += ["--out", _OUTPUTS["events"]]
        return self._start("events", argv, label)

    def _readings_of(self, job: dict[str, Any]) -> str:
        folder, kind = job["folder"], job["kind"]
        out = os.path.join(folder, _OUTPUTS.get(kind, ""))
        if kind == "do_all" and os.path.exists(os.path.join(folder, "run.joblib")):
            return self.read_run(os.path.join(folder, "run.joblib"))
        if not os.path.isfile(out):
            return ""
        argv = job.get("argv", [])
        cutoff = argv[argv.index("--cutoff") + 1] if "--cutoff" in argv else None
        text = self.read_result(out, kind, cutoff=cutoff)
        if kind == "icn_decompose":
            extra = os.path.join(folder, "icn_interactions.csv")
            if os.path.isfile(extra):
                text += "\n\n" + self.read_result(extra, "shapley_interactions")
        return text

    def job_status(self, job_id: str) -> str:
        """Where a job is; once ended, its readings, the files it left, or its error."""
        job = self.store.status(job_id)
        lines = [
            f"Job {job['id']} ({job['kind']}{', ' + job['label'] if job.get('label') else ''}): "
            f"{job['state']}"
            + (f" after {job['elapsed_s']} s" if job.get("elapsed_s") is not None else "")
            + (f", {job['ahead']} ahead of it" if job.get("ahead") else "")
            + ".",
            f"Command (run from {job['folder']}): {job['command']}",
        ]
        if job["state"] == "failed":
            err = self.store.text(job_id, "stderr.txt", tail=3000).strip()
            out = self.store.text(job_id, "stdout.txt", tail=1500).strip()
            lines += ["", "It failed. Its last output:", _cut(err or out or "(nothing printed)")]
        elif job["state"] == "done":
            lines += ["", "Files:", *(f"  {f}" for f in job["files"])]
            try:
                said = self._readings_of(job)
            except Exception as exc:  # the files are there; a reading of them failed
                said = f"(could not read its output: {type(exc).__name__}: {exc})"
            if said:
                lines += ["", said]
        elif job["state"] == "running":
            tail = self.store.text(job_id, "stderr.txt", tail=600).strip()
            if tail:
                lines += ["", "Latest log lines:", tail]
        return "\n".join(lines)

    def cancel_job(self, job_id: str) -> str:
        job = self.store.cancel(job_id)
        return f"Job {job['id']}: {job['state']}."

    def list_jobs(self, limit: int = 20) -> str:
        ids = self.store.ids()[::-1][: max(1, int(limit))]
        if not ids:
            return "No jobs yet."
        rows = []
        for job_id in ids:
            job = self.store.status(job_id)
            rows.append(
                [job_id, job["kind"], job["state"], job.get("label") or job["command"][:60]]
            )
        return readings.table(["id", "kind", "state", "label / command"], rows)

    # -- results ----------------------------------------------------------------
    def _run(self, run: str) -> Any:
        from normet import load_run

        p = self.path(run if run.endswith(".joblib") else run + ".joblib")
        return load_run(p)

    def read_run(self, run: str) -> str:
        """A saved do-all run (``run.joblib``): the model's fit and the normalised series."""
        r = self._run(run)
        parts = []
        meta = r.metadata or {}
        cfg = meta.get("config") or {}
        if cfg:
            said = {
                k: cfg.get(k)
                for k in ("target", "covariates", "backend", "n_samples", "split_method")
                if cfg.get(k)
            }
            parts.append("Run: " + json.dumps(said, default=str))
        if r.model is not None and r.df_prep is not None:
            parts.append(readings.model_reading(r.df_prep, r.model))
        if isinstance(r.result, pd.DataFrame):
            parts.append(readings.normalised_reading(r.result))
        return "\n\n".join(parts)

    def _read_optional_json(self, path: str) -> dict[str, Any] | None:
        if not os.path.isfile(path) or not self._allowed(path):
            return None
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None

    def _read_optional_table(self, path: str) -> pd.DataFrame | None:
        if not os.path.isfile(path) or not self._allowed(path):
            return None
        return self._table(path)

    def read_result(self, path: str, kind: str, cutoff: str | None = None) -> str:
        """A result file read as its *kind* says: ``normalised``/``do_all``/``deweather``,
        ``decomposition``/``decompose``/``icn_decompose``, ``scm`` (with *cutoff*), ``cv``,
        ``impute``, ``backtest``, ``events``, ``met_features``, ``benchmark``,
        ``invert_multisite``, ``normalise_ox``, ``normalise_regime``,
        ``world_model``, or ``shapley_interactions``."""
        full = self.path(path)
        if kind == "invert_multisite":
            if full.lower().endswith(".json"):
                with open(full, encoding="utf-8") as fh:
                    summary = json.load(fh)
                if not isinstance(summary, dict):
                    raise ValueError("expected a JSON object in inversion summary")
                parent = os.path.dirname(full)
                return readings.inversion_reading(
                    summary,
                    site_metrics=self._read_optional_table(
                        os.path.join(parent, "site_metrics.csv")
                    ),
                    regions=self._read_optional_table(os.path.join(parent, "regions.csv")),
                )
            return readings.data_reading(self._table(full), name=os.path.basename(full))

        if kind == "world_model":
            summary = self._read_optional_json(
                os.path.join(os.path.dirname(full), "world_model_summary.json")
            )
            return readings.world_model_reading(self._table(full), summary)

        df = self._table(full)
        if kind in (
            "normalised",
            "do_all",
            "deweather",
            "normalise_path",
            "normalise_tracer",
            "simex_deweather",
        ):
            text = readings.normalised_reading(df)
            if kind == "normalise_path":
                side = os.path.join(os.path.dirname(full), "path_summary.txt")
                if os.path.isfile(side) and self._allowed(side):
                    with open(side, encoding="utf-8") as fh:
                        text = fh.read().strip() + "\n\n" + text
            elif kind == "simex_deweather":
                side_j = self._read_optional_json(
                    os.path.join(os.path.dirname(full), "simex_summary.json")
                )
                if side_j is not None:
                    text = json.dumps(side_j, indent=2) + "\n\n" + text
            return text
        if kind in ("decomposition", "decompose", "icn_decompose"):
            return readings.decomposition_reading(df)
        if kind == "scm":
            if not cutoff:
                raise ValueError("an SCM result is read against its cutoff date: give cutoff=")
            return readings.scm_reading(df, cutoff)
        if kind == "cv":
            return readings.cv_reading(df)
        if kind in ("impute", "imputation"):
            return readings.imputation_reading(df)
        if kind == "backtest":
            return readings.backtest_reading(df)
        if kind == "events":
            return readings.events_reading(df)
        if kind == "met_features":
            return readings.met_features_reading(df)
        if kind == "normalise_ox":
            return readings.ox_reading(df)
        if kind == "normalise_regime":
            return readings.regime_reading(df)
        if kind == "shapley_interactions":
            return readings.shapley_interactions_reading(df)
        if kind == "benchmark":
            parent = os.path.dirname(full)
            return readings.benchmark_reading(
                df,
                metadata=self._read_optional_json(os.path.join(parent, "metadata.json")),
                scores=self._read_optional_json(os.path.join(parent, "scores.json")),
            )
        raise ValueError(
            "kind is normalised, decomposition, scm, cv, impute, backtest, events, "
            "met_features, benchmark, invert_multisite, normalise_ox, normalise_regime, "
            "icn_decompose, or shapley_interactions"
        )

    def figure(
        self, source: str, kind: str, cutoff: str | None = None, dpi: int = 100
    ) -> tuple[str, bytes]:
        """One of the figures in :data:`FIGURES`, as ``(caption, png)``."""
        if kind not in FIGURES:
            raise ValueError(f"kind is one of {', '.join(FIGURES)}")
        import matplotlib as mpl
        from matplotlib.figure import Figure

        with mpl.rc_context(S.rc()):  # the window's figure style
            fig = Figure(figsize=(6.5, 3.2), layout="constrained")
            ax = fig.add_subplot()
            draw: Callable[[], str]
            if kind in ("model", "importance") or source.endswith(".joblib"):
                run = self._run(source)

                def draw() -> str:
                    return _draw_run(ax, run, kind)

            else:
                df = self._table(self.path(source))

                def draw() -> str:
                    return _draw_table(fig, ax, df, kind, cutoff)

            caption = draw()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=max(dpi, 150))
        return caption, buf.getvalue()

    def write_report(self, run: str, out: str | None = None) -> str:
        """The HTML report of a saved run, written beside it or to *out*."""
        from normet.reporting.report import generate_html

        r = self._run(run)
        base = run[: -len(".joblib")] if run.endswith(".joblib") else run
        target = self.path(out or base + "_report.html", must_exist=False)
        path = generate_html(r, target)
        return f"Wrote {path}."


def _dated(df: pd.DataFrame) -> pd.DataFrame:
    if "date" in df.columns:
        return df.set_index(pd.to_datetime(df["date"])).drop(columns="date")
    return df


def _normalised_axes(ax: Any, d: pd.DataFrame) -> None:
    """Observed and normalised daily means, in the window's colours."""
    ax.plot(d.index, d["observed"], lw=0.8, color=S.OBSERVED, alpha=0.6, label="observed")
    ax.plot(d.index, d["normalised"], lw=1.2, color=S.MODELLED, label="normalised")
    if isinstance(d.index, pd.DatetimeIndex):
        S.format_time_axis(ax)
    ax.margins(x=0)
    S.grid(ax)
    S.legend(ax, loc="upper right", ncols=2)


def _draw_run(ax: Any, run: Any, kind: str) -> str:
    if kind == "normalised":
        df = run.result.resample("D").mean()
        _normalised_axes(ax, df)
        return "Observed and meteorologically normalised series (daily means)."
    if kind == "model":
        from normet import ml_predict

        test = run.df_prep[run.df_prep["set"] == "testing"]
        test = test if len(test) else run.df_prep
        pred = ml_predict(run.model, test)
        ax.scatter(test["value"], pred, s=5, alpha=0.35, color=S.OBSERVED, edgecolors="none")
        lo = float(min(test["value"].min(), pred.min()))
        hi = float(max(test["value"].max(), pred.max()))
        ax.plot([lo, hi], [lo, hi], color=S.INK, lw=0.7, ls=(0, (4, 3)))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("observed")
        ax.set_ylabel("predicted")
        S.grid(ax)
        return f"Observed against predicted on {len(test):,} held-out rows; dashed: 1:1."
    if kind == "importance":
        fi = readings.feature_importance(run.model)
        if fi is None:
            raise ValueError("this run's model does not report feature importance")
        names, vals = fi
        order = sorted(range(len(vals)), key=lambda i: vals[i])[-15:]
        ax.barh([names[i] for i in order], [vals[i] for i in order], color=S.COMPONENT, height=0.65)
        ax.tick_params(axis="y", length=0)
        S.grid(ax, axis="x")
        return "The model's feature importance (largest 15)."
    df = run.result
    return _draw_table(ax.figure, ax, df, kind, None)


def _draw_table(fig: Any, ax: Any, df: pd.DataFrame, kind: str, cutoff: str | None) -> str:
    df = _dated(df)
    if kind == "normalised":
        d = df[["observed", "normalised"]].resample("D").mean()
        _normalised_axes(ax, d)
        return "Observed and meteorologically normalised series (daily means)."
    if kind == "decomposition":
        cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        fig.clear()
        fig.set_size_inches(8, 1.4 * max(len(cols), 1) + 0.6)
        axes = fig.subplots(len(cols), 1, sharex=True, squeeze=False)[:, 0]
        for a, c in zip(axes, cols, strict=True):
            a.plot(df.index, df[c], lw=0.6, color=S.COMPONENT)
            a.set_ylabel(c, rotation=0, ha="right", va="center")
            a.margins(x=0)
            S.grid(a)
        if isinstance(df.index, pd.DatetimeIndex):
            S.format_time_axis(axes[-1])
        S.outer_ticks(axes)
        return f"The decomposition's {len(cols)} components."
    if kind == "scm":
        ax.plot(df.index, df["observed"], lw=1.2, color=S.OBSERVED, label="treated (observed)")
        ax.plot(
            df.index, df["synthetic"], lw=1.2, ls="--", color=S.MODELLED, label="synthetic control"
        )
        if cutoff:
            S.cutoff_line(ax, pd.Timestamp(cutoff))
        if isinstance(df.index, pd.DatetimeIndex):
            S.format_time_axis(ax)
        S.grid(ax)
        S.legend(ax)
        return "The treated unit and its synthetic control" + (
            f"; dotted: {cutoff}." if cutoff else "."
        )
    if kind == "imputation":
        from normet.viz.plotting import plot_imputation

        plot_imputation(df, ax=ax)
        return "Observed series with Chronos imputed gaps and predictive interval."
    raise ValueError(f"a {kind!r} figure is drawn from a run (.joblib)")
