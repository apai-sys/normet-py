"""Agent tool surface over a job store and allowed folder roots (:mod:`normet.agent`)."""

from __future__ import annotations

import io
import json
import os
from collections.abc import Sequence
from typing import Any

import pandas as pd

from normet.core._choices import (
    CLI_INTEGRATION_METHODS,
    CLIMATE_MODES,
    DO_ALL_ENGINES,
    SPLIT_METHODS,
)
from normet.viz import style as S

from . import readings
from .jobs import JobStore

EXAMPLES: dict[str, tuple[str, str]] = {
    "my1": (
        "load_my1",
        "Hourly NO2 and meteorology at London Marylebone Road (MY1), Jan–Aug 2020: a single site, for do-all, decompose and cv (target NO2).",
    ),
    "my1_pm25": (
        "load_my1_pm25",
        "Hourly PM2.5 and meteorology at MY1, Jan–Aug 2020 (target PM2.5).",
    ),
    "scm": (
        "load_scm",
        "Monthly de-weathered NO2 at 104 UK sites, 2016–2021 (unit column 'code', outcomes NO2_obs / NO2_dw): a panel for synthetic control, e.g. the ULEZ at MY1.",
    ),
}
FIGURES: dict[str, str] = {
    "normalised": "observed and normalised series, daily means (a run or a normalised CSV)",
    "model": "observed against predicted on the held-out rows (a run)",
    "importance": "the model's feature importance (a run)",
    "decomposition": "each component of a decomposition over time (a decomposition CSV)",
    "scm": "the treated unit against its synthetic control (an SCM CSV; cutoff marks the date)",
    "imputation": "observed series with imputed gaps and predictive interval (an imputation CSV)",
}
_OUTPUTS = {
    "autopilot": "autopilot_summary.json",
    "lab": "report.md",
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
    "normalise_iv": "iv_normalised.csv",
    "climate_penalty": "climate_penalty.csv",
    "shock_ssm": "shock_ssm.csv",
}
_SIMPLE_READERS: dict[str, Any] = {
    "cv": readings.cv_reading,
    "impute": readings.imputation_reading,
    "imputation": readings.imputation_reading,
    "backtest": readings.backtest_reading,
    "events": readings.events_reading,
    "met_features": readings.met_features_reading,
    "normalise_ox": readings.ox_reading,
    "normalise_regime": readings.regime_reading,
    "shapley_interactions": readings.shapley_interactions_reading,
}


def _is_chronos_backend(backend: str | None) -> bool:
    from normet.foundation.estimator import is_chronos_backend

    return is_chronos_backend(backend)


def _cut(text: str, limit: int = 4000) -> str:
    return text if len(text) <= limit else "…" + text[-limit:]


def _json_safe(obj: Any) -> Any:
    import math

    import numpy as np

    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


class Tools:
    """normet's tools over one job store and one set of allowed folders."""

    def __init__(self, store: JobStore | None = None, roots: list[str] | None = None) -> None:
        self.store = store or JobStore()
        if roots is None:
            roots = [p for p in os.environ.get("NORMET_MCP_ROOTS", "").split(os.pathsep) if p] or [
                os.path.expanduser("~")
            ]
        self.roots = [os.path.realpath(os.path.expanduser(r)) for r in roots]

    def _allowed(self, path: str) -> bool:
        real = os.path.realpath(path)
        return any(
            real == r or real.startswith(r.rstrip(os.sep) + os.sep)
            for r in [*self.roots, os.path.realpath(self.store.home)]
        )

    def path(self, given: str, must_exist: bool = True) -> str:
        """*given* as an absolute path inside the allowed folders, or PermissionError."""
        p = os.path.abspath(os.path.expanduser(str(given)))
        if not self._allowed(p):
            raise PermissionError(
                f"{p} is outside the folders normet may use ({os.pathsep.join(self.roots)}); set NORMET_MCP_ROOTS to allow another"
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

        from ..io.tables import _load_table

        return _load_table(Path(path))

    @staticmethod
    def _dated_series(df: pd.DataFrame, vals: pd.Series, col_name: str) -> pd.Series:
        s = vals.copy()
        if not isinstance(df.index, pd.DatetimeIndex) and "date" in df.columns:
            s.index = pd.to_datetime(df["date"], errors="coerce")
        s.name = col_name
        return s

    # -- inspection & trend --
    def inspect_data(
        self, data: str | None = None, example: str | None = None, target: str | None = None
    ) -> str:
        """Inspect size, span, step, gaps, roles, missingness, ranges, and target correlations."""
        path = self._source(data, example)
        return readings.data_reading(self._table(path), target, name=os.path.basename(path))

    def trend(
        self,
        path: str,
        column: str | None = None,
        seasonal: int | None = None,
        n_bootstrap: int = 1000,
        seed: int = 7_654_321,
        name: str | None = None,
    ) -> str:
        """normet.trend on one column of a result table (MK, Theil-Sen, block bootstrap)."""
        df = self._table(self.path(path))
        if (
            column is None
            and (
                column := next(
                    (
                        c
                        for c in ("emi_total", "met_total", "normalised", "observed")
                        if c in df.columns
                    ),
                    None,
                )
            )
            is None
        ):
            raise ValueError(
                f"{os.path.basename(path)} has no trendable column in it: give column=<one it has>"
            )
        if column not in df.columns:
            raise ValueError(f"{os.path.basename(path)} has no {column!r} column")
        from normet import trend

        res = trend(
            self._dated_series(df, df[column], column),
            name=name or column,
            seasonal_period=seasonal,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        return readings.trend_reading(res, name=name or column)

    def trend_breaks(
        self,
        path: str,
        column: str | None = None,
        segments: int = 2,
        n_bootstrap: int = 500,
        seed: int = 7_654_321,
        name: str | None = None,
        seasonal: str | None = None,
    ) -> str:
        """normet.detect_trend_breaks on one column (default: 'long-term' = date_unix + emi_base).

        seasonal removes a cycle before the search: a number of steps ('12' for monthly
        data), 'auto', or 'annual' (three harmonics of a year, for daily data of two
        years or more). A strong cycle left in hides real breaks.
        """
        df, column = self._table(self.path(path)), column or "long-term"
        if column == "long-term":
            for col in ("date_unix", "emi_base"):
                if col not in df.columns:
                    raise ValueError(
                        f"{os.path.basename(path)} has no {col!r} column: it is not an emission decomposition, so it has no separated long-term component; give column=<one it has>"
                    )
            vals, col_name = df["date_unix"] + df["emi_base"], "long-term"
        else:
            column = "emi_total" if column == "emission" else column
            if column not in df.columns:
                raise ValueError(f"{os.path.basename(path)} has no {column!r} column")
            vals, col_name = df[column], column
        from normet import detect_trend_breaks
        from normet.analysis.trend import parse_seasonal_period

        res = detect_trend_breaks(
            self._dated_series(df, vals, col_name),
            name=name or col_name,
            max_segments=int(segments),
            n_bootstrap=int(n_bootstrap),
            seed=seed,
            seasonal_period=parse_seasonal_period(seasonal),
        )
        return readings.trend_breaks_reading(res, name=name or col_name)

    # -- jobs --
    @staticmethod
    def _options(**opts: Any) -> list[str]:
        argv: list[str] = []
        for k, v in opts.items():
            if v is None or v in ([], ""):
                continue
            argv += [
                f"--{k.replace('_', '-')}",
                ",".join(str(x) for x in v) if isinstance(v, (list, tuple)) else str(v),
            ]
        return argv

    @staticmethod
    def _groups_spec(groups: dict[str, list[str]] | None) -> str | None:
        return ";".join(f"{n}={','.join(cols)}" for n, cols in groups.items()) if groups else None

    def _start(self, kind: str, argv: list[str], label: str) -> str:
        job = self.store.submit(kind, argv, label=label)
        ahead = job.get("ahead")
        return f"Started job {job['id']} ({kind}): {job['state']}{f', {ahead} ahead of it' if ahead else ''}.\nCommand: {job['command']}\nAsk normet_job_status for how it goes."

    def _start_cli(
        self,
        kind: str,
        cmd: str | Sequence[str],
        *,
        data: str | None = None,
        example: str | None = None,
        src: str | None = None,
        prefix: list[str] | None = None,
        flags: tuple[tuple[bool, str], ...] = (),
        tail: list[str] | None = None,
        label: str = "",
        **opts: Any,
    ) -> str:
        argv = [cmd] if isinstance(cmd, str) else list(cmd)
        if src is not None:
            argv.append(src)
        elif data is not None or example is not None:
            argv.append(self._source(data, example))
        if prefix:
            argv += prefix
        argv += self._options(**opts) + [fl for cond, fl in flags if cond] + (tail or [])
        return self._start(kind, argv, label)

    def epistemic_audit(
        self, signals: dict[str, Any], claim_kind: str = "general", alpha: float = 0.05
    ) -> str:
        """Assess a diagnostic signal dictionary without opening any files."""
        from typing import cast

        from ..core.epistemic import ClaimKind, DiagnosticSignals, evaluate_epistemic_audit

        audit = evaluate_epistemic_audit(
            DiagnosticSignals.from_dict(signals),
            claim_kind=cast(ClaimKind, claim_kind),
            alpha=alpha,
        )
        return json.dumps(audit.to_dict(), allow_nan=False)

    def start_autopilot(
        self,
        target: str | None = None,
        covariates: list[str] | None = None,
        data: str | None = None,
        example: str | None = None,
        backend: str = "lightgbm",
        unit_col: str | None = None,
        treated_unit: str | None = None,
        cutoff: str | None = None,
        counterfactual_met_shifts: dict[str, float] | None = None,
        seed: int = 42,
        n_samples: int | None = None,
        n_cores: int | None = None,
        max_correction_rounds: int = 2,
        label: str = "",
    ) -> str:
        """Run the autopilot in a managed job folder with its own capsule."""
        source = self.path(self._source(data, example))
        return self._start_cli(
            "autopilot",
            ("lab", "autopilot"),
            src=source,
            target=target,
            covariates=covariates,
            backend=backend,
            unit_col=unit_col,
            treated_unit=treated_unit,
            cutoff=cutoff,
            seed=seed,
            met_shifts=json.dumps(counterfactual_met_shifts, allow_nan=False)
            if counterfactual_met_shifts
            else None,
            n_samples=n_samples,
            n_cores=n_cores,
            max_correction_rounds=max_correction_rounds,
            label=label,
            out=".",
        )

    def _lab_path(self, path: str, *, must_exist: bool = False) -> str:
        checked = self.path(path, must_exist=False)
        real = os.path.realpath(checked)
        if not any(os.path.commonpath([real, root]) == root for root in self.roots):
            raise PermissionError("Path outside NORMET_MCP_ROOTS")
        return self.path(real, must_exist=must_exist)

    def _memory_path(self, path: str, *, must_exist: bool = False) -> str:
        db = self._lab_path(path, must_exist=must_exist)
        for suffix in ("-journal", "-wal", "-shm"):
            self._lab_path(db + suffix)
        return db

    def start_lab_study(
        self,
        data: str,
        question: str,
        target: str | None = None,
        met_cols: list[str] | None = None,
        backend: str = "lightgbm",
        unit_col: str | None = None,
        treated_unit: str | None = None,
        cutoff: str | None = None,
        site_col: str | None = None,
        counterfactual_met_shifts: dict[str, float] | None = None,
        memory_db: str | None = None,
        output_dir: str | None = None,
        max_revisions: int = 2,
        seed: int = 42,
        n_cores: int = 1,
        n_samples: int | None = None,
        label: str = "",
    ) -> str:
        """Submit an offline scientific lab study. The default output is its job folder."""
        source = self._lab_path(data, must_exist=True)
        db = self._memory_path(memory_db) if memory_db is not None else None
        out = self._lab_path(output_dir) if output_dir is not None else "."
        return self._start_cli(
            "lab",
            ("lab", "study"),
            src=source,
            question=question,
            target=target,
            met_cols=met_cols,
            backend=backend,
            unit_col=unit_col,
            treated_unit=treated_unit,
            cutoff=cutoff,
            site_col=site_col,
            met_shifts=json.dumps(counterfactual_met_shifts, allow_nan=False)
            if counterfactual_met_shifts
            else None,
            memory_db=db,
            out=out,
            max_revisions=max_revisions,
            seed=seed,
            n_cores=n_cores,
            n_samples=n_samples,
            label=label,
        )

    def memory_priors(
        self,
        data: str,
        memory_db: str,
        target: str,
        met_cols: list[str],
        unit_col: str | None = None,
        top_k: int = 3,
    ) -> str:
        """Retrieve advisory priors. No target values or input paths are stored."""
        from dataclasses import asdict

        from .memory import EpisodicMemoryStore, fingerprint_dataframe

        source = self._lab_path(data, must_exist=True)
        db = self._memory_path(memory_db, must_exist=True)
        fp = fingerprint_dataframe(self._table(source), target, met_cols, unit_col=unit_col)
        with EpisodicMemoryStore(db) as store:
            return json.dumps(
                [asdict(p) for p in store.recommend_priors(fp, top_k=top_k)], allow_nan=False
            )

    def monitor_check(
        self,
        baseline: str,
        new_data: str,
        target: str,
        met_cols: list[str],
        state_path: str | None = None,
        output_dir: str | None = None,
        date_col: str = "date",
        auto_investigate: bool = False,
        seed: int = 42,
    ) -> str:
        """Check a batch once and optionally persist the incremental watermark."""
        from .monitor import ContinuousMonitor, MonitorConfig, MonitorState

        base = self._lab_path(baseline, must_exist=True)
        batch = self._lab_path(new_data, must_exist=True)
        path = self._lab_path(state_path) if state_path is not None else None
        out = self._lab_path(output_dir) if output_dir is not None else None
        state = MonitorState.load(path) if path and os.path.exists(path) else MonitorState()
        config = MonitorConfig(auto_investigate=auto_investigate, output_dir=out, seed=seed)
        report = ContinuousMonitor(config, state).evaluate_batch(
            self._table(base), self._table(batch), target, met_cols, date_col=date_col
        )
        text = json.dumps(report.to_dict(), allow_nan=False)
        if path:
            state.save(path)
        return text

    def export_capsule(
        self,
        out: str,
        signals: dict[str, Any],
        facts: dict[str, Any] | None = None,
        artifacts: list[str] | None = None,
        claim_kind: str = "general",
        commands: list[str] | None = None,
    ) -> str:
        """Archive grounded results with a newly evaluated verdict."""
        from typing import cast

        from ..core.epistemic import (
            ClaimKind,
            DiagnosticSignals,
            FactStore,
            evaluate_epistemic_audit,
            export_scientific_capsule,
        )

        destination = self.path(out, must_exist=False)
        files = [self.path(item) for item in artifacts or []]
        if not destination.lower().endswith(".zip"):
            raise ValueError("The capsule destination must be a .zip file")
        evidence = DiagnosticSignals.from_dict(signals)
        audit = evaluate_epistemic_audit(evidence, claim_kind=cast(ClaimKind, claim_kind))
        return str(
            export_scientific_capsule(
                destination,
                signals=evidence,
                epistemic_audit=audit,
                facts=FactStore.from_dict(facts or {}),
                artifacts=files,
                commands=commands or [],
            )
        )

    def verify_capsule(self, path: str) -> str:
        """Verify an archive without extracting any members."""
        from ..core.epistemic import verify_scientific_capsule

        return json.dumps(verify_scientific_capsule(self.path(path)).to_dict())

    def start_do_all(
        self,
        target: str | list[str],
        covariates: list[str] | None = None,
        data: str | None = None,
        example: str | None = None,
        engine: str = "tree",
        tree_backend: str | None = None,
        integration: str | None = None,
        climate: str | None = None,
        resample_vars: list[str] | None = None,
        n_samples: int | None = None,
        split_method: str | None = None,
        train_fraction: float | None = None,
        n_strata: int | None = None,
        n_anchors: int | None = None,
        sampling: str | None = None,
        control_variates: bool = False,
        block_mode: str | None = None,
        block_hours: int | None = None,
        dml_cutoff_days: float | None = None,
        dml_n_harmonics: int | None = None,
        cv_folds: int | None = None,
        embargo: int | None = None,
        paired: bool | None = None,
        log_transform: bool = False,
        resample_data: str | None = None,
        static_start: str | None = None,
        static_end: str | None = None,
        shifting_years: int | None = None,
        stratify_by: list[str] | None = None,
        met_head: str | None = None,
        wm_backend: str | None = None,
        background: float | str | dict[str, float | str] | None = None,
        bg_quantile: float | None = None,
        met_interactions: bool = False,
        chronos_mode: str | None = None,
        task_mode: str | None = None,
        freeze_at: str | None = None,
        direction: str | None = None,
        gap_h: int | None = None,
        context_length: int | None = None,
        prediction_length: int | None = None,
        include_factual: bool = False,
        surprise_tau: float | None = None,
        save_bank: bool = False,
        bank_path: str | None = None,
        placebo_audit: bool = False,
        placebo_horizon: int | None = None,
        placebo_plot: str | None = None,
        model_path: str | None = None,
        transform: str | None = None,
        train_size: int | None = None,
        allow_gaps: bool | None = None,
        n_boot: int | None = None,
        synoptic_cols: list[str] | None = None,
        feedback_cols: list[str] | None = None,
        iv_mode: str | None = None,
        seed: int | None = None,
        label: str = "",
    ) -> str:
        """Unified meteorological normalisation (``normet do-all``) across all 7 engines and 4 climate modes."""
        raw_targets = [target] if isinstance(target, str) else list(target)
        targets = [p.strip() for item in raw_targets for p in str(item).split(",") if p.strip()]
        if not targets:
            raise ValueError("give the target column(s) to normalise")
        if engine not in DO_ALL_ENGINES:
            raise ValueError(f"engine must be one of {', '.join(DO_ALL_ENGINES)}")
        if len(targets) > 1 and engine != "world_model":
            raise ValueError("multiple targets are only supported for engine='world_model'")
        if engine == "iv" and covariates:
            raise ValueError("covariates do not apply to engine='iv'")
        if engine != "iv" and not covariates:
            raise ValueError("give the covariates (predictor columns) to condition on")

        def _reject_if(
            cond: bool,
            bad: list[tuple[str, Any]],
            reason: str,
            *,
            tristate: frozenset[str] = frozenset(),
        ) -> None:
            if not cond:
                return
            given = [
                k
                for k, v in bad
                if (v is not None if k in tristate else v is not None and v is not False)
            ]
            if given:
                raise ValueError(f"{', '.join(given)} {reason}")

        _reject_if(
            engine not in ("tree", "crossfit", "dml"),
            [
                ("tree_backend", tree_backend),
                ("n_strata", n_strata),
                ("n_anchors", n_anchors),
                ("sampling", sampling),
                ("control_variates", control_variates),
                ("block_mode", block_mode),
                ("block_hours", block_hours),
            ],
            "only apply to engine='tree', 'crossfit', or 'dml'",
        )
        _reject_if(
            engine != "dml",
            [("dml_cutoff_days", dml_cutoff_days), ("dml_n_harmonics", dml_n_harmonics)],
            "only apply to engine='dml'",
        )
        _reject_if(
            engine != "world_model",
            [
                ("wm_backend", wm_backend),
                ("background", background),
                ("bg_quantile", bg_quantile),
                ("met_interactions", met_interactions),
            ],
            "only apply to engine='world_model'",
        )
        _reject_if(
            engine not in ("world_model", "shock_ssm"),
            [("met_head", met_head)],
            "only applies to engine='world_model' or 'shock_ssm'",
        )
        _reject_if(
            engine != "chronos",
            [
                ("chronos_mode", chronos_mode),
                ("task_mode", task_mode),
                ("freeze_at", freeze_at),
                ("direction", direction),
                ("gap_h", gap_h),
                ("context_length", context_length),
                ("prediction_length", prediction_length),
                ("include_factual", include_factual),
                ("surprise_tau", surprise_tau),
                ("save_bank", save_bank),
                ("bank_path", bank_path),
                ("placebo_audit", placebo_audit),
                ("placebo_horizon", placebo_horizon),
                ("placebo_plot", placebo_plot),
                ("model_path", model_path),
            ],
            "only apply to engine='chronos'",
        )
        _reject_if(
            engine != "shock_ssm",
            [
                ("transform", transform),
                ("train_size", train_size),
                ("allow_gaps", allow_gaps),
                ("n_boot", n_boot),
            ],
            "only apply to engine='shock_ssm'",
            tristate=frozenset({"allow_gaps"}),
        )
        _reject_if(
            engine != "iv",
            [
                ("synoptic_cols", synoptic_cols),
                ("feedback_cols", feedback_cols),
                ("iv_mode", iv_mode),
            ],
            "only apply to engine='iv'",
        )
        _reject_if(
            engine in ("shock_ssm", "iv"),
            [
                ("resample_data", resample_data),
                ("stratify_by", stratify_by),
                ("n_samples", n_samples),
                ("split_method", split_method),
                ("train_fraction", train_fraction),
                ("log_transform", log_transform),
            ],
            f"do not apply to engine={engine!r}",
        )
        _reject_if(
            engine == "iv",
            [
                ("resample_vars", resample_vars),
                ("paired", paired),
                ("seed", seed),
            ],
            "do not apply to engine='iv'",
            tristate=frozenset({"paired"}),
        )
        _reject_if(
            engine == "shock_ssm",
            [("cv_folds", cv_folds)],
            "does not apply to engine='shock_ssm'",
        )
        _reject_if(
            engine == "chronos",
            [
                ("split_method", split_method),
                ("train_fraction", train_fraction),
                ("embargo", embargo),
                ("cv_folds", cv_folds),
                ("stratify_by", stratify_by),
            ],
            "do not apply to engine='chronos'",
        )
        _reject_if(
            engine == "world_model",
            [
                ("cv_folds", cv_folds),
                ("log_transform", log_transform),
                ("stratify_by", stratify_by),
            ],
            "do not apply to engine='world_model'",
        )
        _reject_if(
            engine == "tree",
            [("cv_folds", cv_folds)],
            "requires engine='crossfit', 'dml', or 'iv'",
        )

        if split_method is not None and split_method not in SPLIT_METHODS:
            raise ValueError(f"split_method must be in {SPLIT_METHODS}")
        if integration is not None:
            if integration not in CLI_INTEGRATION_METHODS:
                raise ValueError("integration is 'auto', 'exact', 'fast', or 'mc'")
            if engine not in ("tree", "crossfit", "dml", "world_model"):
                raise ValueError(f"integration does not apply to engine={engine!r}")
        if climate is not None and climate not in CLIMATE_MODES:
            raise ValueError(f"climate must be one of {', '.join(CLIMATE_MODES)}")
        resolved_climate = climate or "record"
        if climate == "record" and resample_data is not None:
            raise ValueError("climate='record' conflicts with resample_data")
        if resolved_climate != "record" and engine in ("shock_ssm", "iv"):
            raise ValueError(f"climate={resolved_climate!r} does not apply to engine={engine!r}")
        if resolved_climate in ("shifting", "dual_penalty") and engine != "tree":
            raise ValueError(f"climate={resolved_climate!r} requires engine='tree'")
        if (
            resolved_climate == "static"
            and engine == "chronos"
            and (static_start is not None or static_end is not None)
        ):
            raise ValueError(
                "engine='chronos' with climate='static' uses resample_data, not static_start/static_end"
            )
        _reject_if(
            resolved_climate not in ("static", "dual_penalty"),
            [("static_start", static_start), ("static_end", static_end)],
            "require climate='static' or 'dual_penalty'",
        )
        _reject_if(
            resolved_climate not in ("shifting", "dual_penalty"),
            [("shifting_years", shifting_years)],
            "requires climate='shifting' or 'dual_penalty'",
        )
        if resolved_climate == "static":
            has_win = static_start is not None or static_end is not None
            has_pool = resample_data is not None
            if has_win and has_pool:
                raise ValueError(
                    "climate='static' accepts either resample_data or static_start/static_end, not both"
                )
            if not has_win and not has_pool:
                raise ValueError(
                    "climate='static' requires resample_data or both static_start and static_end"
                )
            if has_win and not (static_start and static_end):
                raise ValueError(
                    "climate='static' window requires both static_start and static_end"
                )
            if has_win and engine in ("crossfit", "dml"):
                raise ValueError("static_start/static_end require engine='tree' or 'world_model'")
        if resolved_climate in ("shifting", "dual_penalty"):
            if resample_data is not None:
                raise ValueError(
                    f"climate={resolved_climate!r} cannot be combined with resample_data"
                )
            if integration in ("exact", "fast"):
                raise ValueError(
                    f"climate={resolved_climate!r} only supports integration='auto' or 'mc'"
                )
            _reject_if(
                True,
                [
                    ("n_strata", n_strata),
                    ("n_anchors", n_anchors),
                    ("block_mode", block_mode),
                    ("block_hours", block_hours),
                    ("control_variates", control_variates),
                ],
                f"do not apply to climate={resolved_climate!r}",
            )
            if resolved_climate == "dual_penalty" and not (static_start and static_end):
                raise ValueError("climate='dual_penalty' requires static_start and static_end")
        if n_strata is not None and int(n_strata) < 2:
            raise ValueError("n_strata must be >= 2")
        if n_anchors is not None and n_anchors < 0:
            raise ValueError("n_anchors must be >= 0")
        if embargo is not None and embargo < 0:
            raise ValueError("embargo must be >= 0")
        if cv_folds is not None and cv_folds < 2:
            raise ValueError("cv_folds must be >= 2")
        if block_mode not in (None, "independent", "markov"):
            raise ValueError("block_mode is 'independent' or 'markov'")
        if block_mode == "markov" and (block_hours is None or int(block_hours) <= 1):
            raise ValueError("block_mode='markov' needs block_hours > 1")
        if engine == "iv" and bool(synoptic_cols) != bool(feedback_cols):
            raise ValueError(
                "supply both synoptic_cols and feedback_cols when specifying a custom feedback schema"
            )

        resolved_chronos_mode: str | None = None
        placebo_req = False
        if engine == "chronos":
            from normet.core.exceptions import ConfigError
            from normet.foundation import resolve_chronos_run_spec

            resolved_chronos_mode = chronos_mode or "icn"
            if (
                surprise_tau is not None
                or save_bank
                or bank_path
                or direction is not None
                or gap_h is not None
                or resample_data is not None
            ) and resolved_chronos_mode != "icn":
                raise ValueError(
                    "surprise_tau / save_bank / bank_path / direction / gap_h / resample_data "
                    "need chronos_mode='icn'"
                )
            placebo_req = bool(
                placebo_audit or placebo_horizon is not None or placebo_plot is not None
            )
            if placebo_req and (
                resolved_chronos_mode != "icn"
                or task_mode != "pre_intervention_frozen"
                or not freeze_at
            ):
                raise ValueError(
                    "placebo_audit/placebo_horizon/placebo_plot require "
                    "chronos_mode='icn', task_mode='pre_intervention_frozen', and freeze_at"
                )
            if placebo_req and bank_path:
                raise ValueError("placebo_audit cannot be combined with bank_path")
            if save_bank and bank_path:
                raise ValueError("save_bank and bank_path are mutually exclusive")
            mcfg: dict[str, Any] = {
                **({"context_length": int(context_length)} if context_length is not None else {}),
                **(
                    {"prediction_length": int(prediction_length)}
                    if prediction_length is not None
                    else {}
                ),
                **({"surprise_tau": float(surprise_tau)} if surprise_tau is not None else {}),
                **({"direction": direction} if direction is not None else {}),
                **({"gap_h": int(gap_h)} if gap_h is not None else {}),
            }
            try:
                resolve_chronos_run_spec(
                    method=resolved_chronos_mode,
                    task_mode=task_mode,
                    model_config=mcfg,
                    covariates=list(covariates or ()),
                    variables_resample=(
                        list(resample_vars) if resample_vars is not None else list(covariates or ())
                    ),
                    n_samples=n_samples,
                    seed=seed if seed is not None else 7_654_321,
                    log_transform=bool(log_transform),
                    freeze_at=freeze_at,
                )
            except ConfigError as exc:
                raise ValueError(str(exc)) from exc

        bg_opt = (
            None
            if background is None
            else (json.dumps(background) if isinstance(background, dict) else str(background))
        )
        if climate == "dual_penalty":
            job_kind = "climate_penalty"
            tail = [
                "--out",
                _OUTPUTS["climate_penalty"],
                "--run-path",
                "run",
                "--trends-out",
                "climate_trends.csv",
                "--summary",
                "climate_penalty_summary.json",
            ]
        elif engine == "world_model":
            job_kind = "world_model"
            tail = ["--out", _OUTPUTS["world_model"], "--summary", "world_model_summary.json"]
        elif engine == "chronos":
            job_kind = "deweather"
            tail = (
                (["--save-bank", "bank"] if save_bank else [])
                + (["--bank", self.path(bank_path)] if bank_path is not None else [])
                + ["--out", _OUTPUTS["deweather"]]
            )
        elif engine == "shock_ssm":
            job_kind = "shock_ssm"
            tail = [
                "--out",
                _OUTPUTS["shock_ssm"],
                "--events-out",
                "shock_events.csv",
                "--summary",
                "shock_ssm_summary.json",
            ]
        elif engine == "iv":
            job_kind = "normalise_iv"
            tail = ["--out", _OUTPUTS["normalise_iv"], "--summary", "iv_summary.json"]
        else:
            job_kind = "do_all"
            tail = ["--out", _OUTPUTS["do_all"], "--run-path", "run"]

        return self._start_cli(
            job_kind,
            "do-all",
            data=data,
            example=example,
            label=label,
            flags=(
                (control_variates, "--control-variates"),
                (paired is not None, "--paired" if paired else "--no-paired"),
                (log_transform, "--log-transform"),
                (met_interactions, "--met-interactions"),
                (include_factual, "--include-factual"),
                (placebo_req, "--placebo-audit"),
                (allow_gaps is False, "--no-gaps"),
            ),
            resample_data=self.path(resample_data) if resample_data else None,
            engine=engine,
            tree_backend=tree_backend,
            integration=integration,
            climate=climate,
            n_anchors=n_anchors,
            cv_folds=cv_folds,
            embargo=embargo,
            static_start=static_start,
            static_end=static_end,
            shifting_years=shifting_years,
            stratify_by=stratify_by,
            tail=tail,
            target=targets if len(targets) > 1 else targets[0],
            covariates=covariates,
            resample_vars=resample_vars,
            n_samples=n_samples,
            split_method=split_method,
            train_fraction=train_fraction,
            n_strata=n_strata,
            sampling=sampling,
            block_mode=block_mode,
            block_hours=block_hours,
            dml_cutoff_days=dml_cutoff_days,
            dml_n_harmonics=dml_n_harmonics,
            met_head=met_head,
            wm_backend=wm_backend,
            background=bg_opt,
            bg_quantile=bg_quantile,
            chronos_mode=resolved_chronos_mode,
            task_mode=task_mode,
            freeze_at=freeze_at,
            direction=direction,
            gap_h=gap_h,
            context_length=context_length,
            prediction_length=prediction_length,
            surprise_tau=surprise_tau,
            placebo_horizon=placebo_horizon,
            placebo_plot=(
                self.path(placebo_plot, must_exist=False) if placebo_plot is not None else None
            ),
            model_path=self.path(model_path) if model_path is not None else None,
            transform=transform,
            train_size=train_size,
            n_boot=n_boot,
            synoptic=synoptic_cols,
            feedback_vars=feedback_cols,
            iv_mode=iv_mode,
            seed=seed,
        )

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
        """Decompose *target* by time scale (``emission``) or meteorology (``normet analyse decompose``)."""
        if method not in ("emission", "meteorology"):
            raise ValueError("method is 'emission' or 'meteorology'")
        return self._start_cli(
            "decompose",
            ("analyse", "decompose"),
            data=data,
            example=example,
            label=label,
            tail=["--out", _OUTPUTS["decompose"]],
            target=target,
            covariates=covariates,
            method=method,
            backend=backend,
            n_samples=n_samples,
            seed=seed,
        )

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
        """Synthetic control of *treated* from the donors, its effect after *cutoff* (``normet scm run``)."""
        ckpt = self.path(model_path) if model_path is not None else None
        if ckpt is not None and not _is_chronos_backend(backend):
            raise ValueError("model_path is only supported when backend='chronos'")
        return self._start_cli(
            "scm",
            ("scm", "run"),
            data=data,
            example=example,
            label=label,
            tail=["--out", _OUTPUTS["scm"]],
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
        """Conserved Ox-NOx deweathering (``normet physics ox``)."""
        if not covariates:
            raise ValueError("give the meteorological covariates to deweather against")
        return self._start_cli(
            "normalise_ox",
            ("physics", "ox"),
            data=data,
            example=example,
            label=label,
            prefix=["--no-col", no_col if no_col else "none"],
            tail=[
                "--out",
                "ox_species.csv",
                "--ox-out",
                "ox_components.csv",
                "--nox-out",
                "nox_components.csv",
            ],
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
        """Precursor-conditioned deweathering (``normet physics regime``)."""
        if not precursors:
            raise ValueError("give the primary tracer columns that define the regime")
        if not covariates:
            raise ValueError("give the meteorological covariates to deweather against")
        return self._start_cli(
            "normalise_regime",
            ("physics", "regime"),
            data=data,
            example=example,
            label=label,
            tail=["--out", "regime_normalised.csv", "--precursors-out", "regime_precursors.csv"],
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
        """Conditional path-specific deweathering preserving T -> E -> Y (``normet physics path``)."""
        if not dispersion_vars:
            raise ValueError("give the pure dispersion covariates to resample")
        if not thermal_vars:
            raise ValueError("give the thermal/radiative covariates to condition on")
        return self._start_cli(
            "normalise_path",
            ("physics", "path"),
            data=data,
            example=example,
            label=label,
            flags=(
                (log_transform, "--log-transform"),
                (paired, "--paired"),
                (not compute_full_reference, "--no-full-reference"),
                (decouple_direct_thermal, "--decouple-direct-thermal"),
                (include_warm_kink, "--include-warm-kink"),
            ),
            tail=["--out", _OUTPUTS["normalise_path"], "--summary-out", "path_summary.txt"],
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
        """Conservative co-emitted tracer-ratio dispersion elimination (``normet physics tracer``)."""
        return self._start_cli(
            "normalise_tracer",
            ("physics", "tracer"),
            data=data,
            example=example,
            label=label,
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
        """Model-agnostic SIMEX EIV debiasing (``normet physics simex``)."""
        if not covariates:
            raise ValueError("give the meteorological covariates")
        if not noise_sd and not reanalysis_cols:
            raise ValueError("provide noise_sd or reanalysis_cols for at least one covariate")
        return self._start_cli(
            "simex_deweather",
            ("physics", "simex"),
            data=data,
            example=example,
            label=label,
            flags=((log_transform, "--log-transform"), (paired, "--paired")),
            tail=[
                "--out",
                _OUTPUTS["simex_deweather"],
                "--curve-out",
                "simex_curve.csv",
                "--summary-out",
                "simex_summary.json",
            ],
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

    def _save_optional_csv(
        self, df: pd.DataFrame, out_path: str | None, tag: str, summary: str
    ) -> str:
        if out_path is None:
            return summary
        dest = self.path(out_path, must_exist=False)
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        df.to_csv(dest, index=False)
        return summary + f"\nWrote {tag}: {dest}"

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
        smooth_degree: int | None = None,
        log_transform: bool | None = None,
        switch_dates: list[str] | None = None,
        rdd_window_days: float = 14.0,
    ) -> str:
        """Synchronous RKD/HDD/RDD screen for a heating-type temperature kink (T -> E -> Y).

        ``log_transform=None`` lets the audit choose (log scale for non-negative targets);
        a kink is compatible with heating but also with semi-volatile partitioning.
        """
        from normet import audit_thermal_mediation

        return audit_thermal_mediation(
            self._table(self._source(data, example)),
            target=target,
            temp_col=temp_col,
            dispersion_vars=dispersion_vars,
            heating_base_c=heating_base_c,
            include_warm_kink=include_warm_kink,
            cooling_base_c=cooling_base_c,
            smooth_degree=smooth_degree,
            log_transform="auto" if log_transform is None else bool(log_transform),
            switch_dates=switch_dates,
            rdd_window_days=rdd_window_days,
        ).summary()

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

        return audit_diurnal_eiv(
            self._table(self.path(path)),
            self._table(self.path(met_path)) if met_path is not None else None,
            normalised_col=normalised_col,
            observed_col=observed_col,
            stability_proxy_cols=stability_proxy_cols,
            blh_col=blh_col,
            ws_col=ws_col,
            temp_col=temp_col,
            day_hours=tuple(day_hours) if day_hours else (13, 14, 15, 16),
            night_hours=tuple(night_hours) if night_hours else (22, 23, 0, 1, 2, 3, 4, 5),
        ).summary()

    def audit_feedback(
        self,
        target: str,
        data: str | None = None,
        example: str | None = None,
        synoptic_cols: list[str] | None = None,
        feedback_cols: list[str] | None = None,
        n_splits: int = 5,
        embargo: int = 0,
    ) -> str:
        """Synchronous Trap 3 aerosol-BLH control-function feedback and Hansen J overid audit."""
        from normet import CausalMetSchema, audit_aerosol_feedback

        if bool(synoptic_cols) != bool(feedback_cols):
            raise ValueError(
                "supply both synoptic_cols and feedback_cols when specifying a custom feedback schema"
            )
        schema = (
            CausalMetSchema(
                exogenous_synoptic=tuple(synoptic_cols),
                feedback_prone=tuple(feedback_cols),
            )
            if synoptic_cols and feedback_cols
            else None
        )
        res = audit_aerosol_feedback(
            self._table(self._source(data, example)),
            target=target,
            schema=schema,
            n_splits=int(n_splits),
            embargo=int(embargo),
        )
        return json.dumps(_json_safe(res.to_dict()), allow_nan=False)

    def tail_extremes(
        self,
        path: str,
        draw_cols: list[str] | None = None,
        date_col: str = "date",
        tail_method: str = "mixture_quantile",
        period: str = "year",
        threshold: str | float = "WHO2021",
        pollutant: str | None = None,
        calibration_end: str | None = None,
        pot_quantile: float | None = None,
        min_hours_per_day: int = 18,
        n_samples: int = 200,
        seed: int = 7_654_321,
        out_path: str | None = None,
    ) -> str:
        """Synchronous distributional tail and exceedance-day standardisation on a run or draw table."""
        from pathlib import Path
        from typing import cast

        import numpy as np

        from normet import normalise_distributional_tails
        from normet.core.engine import EngineFit, resolve_engine
        from normet.utils.provenance import load_run

        src = Path(self.path(path))
        dest = Path(self.path(out_path, must_exist=False)) if out_path is not None else None
        if isinstance(threshold, str) and threshold.strip().upper() == "WHO2021":
            thr_arg: Any = "WHO2021"
        else:
            try:
                thr_arg = float(threshold)
            except (TypeError, ValueError) as exc:
                raise ValueError("threshold must be 'WHO2021' or a finite number") from exc

        suffix = src.suffix.lower()
        if suffix == ".joblib":
            from normet.world_model.latent_wm import SeparableWorldModel

            loaded = load_run(src)
            if loaded.model is None or loaded.df_prep is None:
                raise ValueError("run archive holds no fitted model and prepared table")
            if isinstance(loaded.model, SeparableWorldModel) or not callable(
                getattr(loaded.model, "predict", None)
            ):
                raise ValueError(
                    "tail_extremes from a .joblib archive requires a single fitted tree model; "
                    "pass a wide draws CSV or NPZ file for world-model or cross-fit draws"
                )
            run_cfg = dict(loaded.metadata.get("config") or {})
            covs = list(run_cfg.get("covariates") or [])
            if not covs:
                raise ValueError("run archive records no covariates")
            target_name = str(run_cfg.get("target") or "value")
            df_prep = loaded.df_prep
            has_split = "set" in df_prep.columns
            eval_df = df_prep.loc[df_prep["set"] == "testing"].copy() if has_split else df_prep
            pool_df = df_prep.loc[df_prep["set"] == "training"].copy() if has_split else df_prep
            if eval_df.empty or pool_df.empty:
                raise ValueError("run archive requires non-empty training and testing blocks")
            fit = EngineFit(
                eval_df,
                loaded.model,
                (target_name,),
                {
                    "covariates": covs,
                    "log_transform": bool(run_cfg.get("log_transform", False)),
                },
            )
            intervene_kw: dict[str, Any] = {
                "resample_df": pool_df,
                "aggregate": False,
                "n_samples": int(n_samples),
                "seed": int(seed),
                "paired": False,
            }
            if run_cfg.get("variables_resample") is not None:
                intervene_kw["variables_resample"] = list(run_cfg["variables_resample"])
            if run_cfg.get("back_transform") is not None:
                intervene_kw["back_transform"] = run_cfg["back_transform"]
            cf = resolve_engine("tree").intervene(fit, **intervene_kw)
            res = normalise_distributional_tails(
                cf,
                tail_method=cast(Any, tail_method),
                period=cast(Any, period),
                threshold=thr_arg,
                pollutant=pollutant,
                calibration_end=calibration_end,
                pot_quantile=pot_quantile,
                min_hours_per_day=int(min_hours_per_day),
            )
        elif suffix == ".npz":
            with np.load(src, allow_pickle=False) as archive:
                if "draws" not in archive or "dates" not in archive:
                    raise ValueError("NPZ input must contain 'draws' and 'dates' arrays")
                draws_arr = np.asarray(archive["draws"], dtype=float)
                dates_idx = pd.DatetimeIndex(pd.to_datetime(archive["dates"]))
            res = normalise_distributional_tails(
                draws_arr,
                dates=dates_idx,
                tail_method=cast(Any, tail_method),
                period=cast(Any, period),
                threshold=thr_arg,
                pollutant=pollutant,
                calibration_end=calibration_end,
                pot_quantile=pot_quantile,
                min_hours_per_day=int(min_hours_per_day),
            )
        else:
            df = self._table(str(src))
            if date_col in df.columns:
                dates_idx = pd.DatetimeIndex(pd.to_datetime(df[date_col]))
            elif isinstance(df.index, pd.DatetimeIndex):
                dates_idx = df.index
            else:
                raise ValueError(f"no timestamp column {date_col!r} in {src.name}")
            cols = (
                list(draw_cols)
                if draw_cols
                else [
                    str(c)
                    for c in df.columns
                    if str(c) not in (date_col, "observed", "set")
                    and pd.api.types.is_numeric_dtype(df[c])
                ]
            )
            if not cols:
                raise ValueError("no numeric draw columns found; pass draw_cols")
            draws_arr = df[cols].to_numpy(dtype=float).T
            res = normalise_distributional_tails(
                draws_arr,
                dates=dates_idx,
                tail_method=cast(Any, tail_method),
                period=cast(Any, period),
                threshold=thr_arg,
                pollutant=pollutant,
                calibration_end=calibration_end,
                pot_quantile=pot_quantile,
                min_hours_per_day=int(min_hours_per_day),
            )

        out_df = res.df.reset_index()
        if dest is not None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            out_df.to_csv(dest, index=False)
        payload = _json_safe(
            {
                "tail_method": res.tail_method,
                "threshold": float(res.threshold),
                "tail_mean_divergence": res.tail_mean_divergence,
                "metadata": res.metadata,
                "periods": out_df.to_dict("records"),
                **({"out_path": str(dest)} if dest is not None else {}),
            }
        )
        return json.dumps(payload, allow_nan=False)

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

        res = calibrate_met_errors(
            self._table(self.path(input_path)),
            met_col=met_col,
            reference_col=reference_col,
            reference_df=self._table(self.path(reference_path))
            if reference_path is not None
            else None,
            conditioning_cols=conditioning_cols,
            model_type=model_type,
            log_positive=log_positive,
            replace=replace,
        )
        return self._save_optional_csv(res.df, out_path, "calibrated table", res.summary())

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

        res = fuse_latent_blh(
            self._table(self.path(input_path)),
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
        return self._save_optional_csv(res.df, out_path, "fused BLH table", res.summary())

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
        """In-context group-Shapley decomposition (``normet chronos decompose``)."""
        if not met_vars:
            raise ValueError("give the meteorological covariates to attribute")
        return self._start_cli(
            "icn_decompose",
            ("chronos", "decompose"),
            data=data,
            example=example,
            label=label,
            flags=((interactions, "--interactions"),),
            tail=["--out", "icn_decomposition.csv", "--interactions-out", "icn_interactions.csv"],
            target=target,
            met_vars=met_vars,
            estimate=estimate,
            groups=self._groups_spec(groups),
            attribution=attribution,
            n_permutations=n_permutations,
            context_length=context_length,
            prediction_length=prediction_length,
            seed=seed,
            model_path=self.path(model_path) if model_path is not None else None,
        )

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
        """Second-order Shapley interaction indices (``normet analyse shapley``)."""
        if not covariates:
            raise ValueError("give the covariates to attribute")
        return self._start_cli(
            "shapley_interactions",
            ("analyse", "shapley"),
            data=data,
            example=example,
            label=label,
            tail=["--out", "interactions.csv", "--decomposition-out", "interactions_decomp.csv"],
            target=target,
            covariates=covariates,
            backend=backend,
            n_samples=n_samples,
            groups=self._groups_spec(groups),
            seed=seed,
        )

    def make_benchmark(
        self,
        family: str = "F1_additive",
        n_days: int | None = None,
        seed: int | None = None,
        evaluate: str | None = None,
        col: str | None = None,
        event_duration_hours: int | None = None,
        null_control: bool = False,
        met_memory_hours: float | None = None,
        missing_frac: float | None = None,
        missing_block_hours: int | None = None,
        nonstationary_weather_drift: float | None = None,
        label: str = "",
    ) -> str:
        """Generate a synthetic benchmark and optionally score a normalised table."""
        return self._start_cli(
            "benchmark",
            ("lab", "benchmark"),
            label=label,
            family=family,
            n_days=n_days,
            seed=seed,
            evaluate=self.path(evaluate) if evaluate is not None else None,
            col=col,
            event_duration_hours=event_duration_hours,
            flags=((null_control, "--null-control"),),
            met_memory_hours=met_memory_hours,
            missing_frac=missing_frac,
            missing_block_hours=missing_block_hours,
            nonstationary_weather_drift=nonstationary_weather_drift,
            out="benchmark",
        )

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
        """Add meteorological physics features (``normet physics features``)."""
        return self._start_cli(
            "met_features",
            ("physics", "features"),
            src=self.path(input_path),
            label=label,
            flags=(
                (include_memory, "--include-memory"),
                (include_stability, "--include-stability"),
            ),
            upper_temp=upper_temp_col,
            upper_height_m=upper_height_m,
            net_lw=net_lw_col,
            group_col=group_col,
            residence_tau_hours=residence_tau_hours,
            temp_unit=temp_unit,
            out=_OUTPUTS["met_features"],
        )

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
        """Joint multi-receptor footprint inversion (``normet transport invert-multisite``)."""
        if not footprints:
            raise ValueError("give at least one site -> footprint table")
        tail = [
            tok
            for site, p in footprints.items()
            for tok in ("--footprint", f"{site}={self.path(p)}")
        ]
        return self._start_cli(
            "invert_multisite",
            ("transport", "invert-multisite"),
            label=label,
            tail=tail,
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
        """Time-series cross-validation of a model of *target* (``normet audit cv``)."""
        return self._start_cli(
            "cv",
            ("audit", "cv"),
            data=data,
            example=example,
            label=label,
            tail=["--out", _OUTPUTS["cv"]],
            target=target,
            covariates=covariates,
            n_splits=n_splits,
            gap=gap,
            backend=backend,
        )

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
        """Covariate-conditioned Chronos gap imputation (``normet chronos impute``)."""
        if direction not in ("bidirectional", "forward", "backward"):
            raise ValueError(
                f"direction must be 'bidirectional', 'forward', or 'backward', got {direction!r}"
            )
        return self._start_cli(
            "impute",
            ("chronos", "impute"),
            data=data,
            example=example,
            label=label,
            flags=((calibrate, "--calibrate"),),
            tail=["--out", _OUTPUTS["impute"]],
            target=target,
            met_vars=met_vars,
            direction=direction,
            max_gap=max_gap,
            context_length=context_length,
            prediction_length=prediction_length,
            model_path=self.path(model_path) if model_path is not None else None,
        )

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
        target_aggregation: str | None = None,
        vintage_data: str | None = None,
        weather_source: str | None = None,
        thresholds: list[float] | None = None,
        site: str | None = None,
        lead_offsets: list[int] | None = None,
        context_length: int | None = None,
        prediction_length: int | None = None,
        model_path: str | None = None,
        label: str = "",
    ) -> str:
        """Rolling probabilistic Chronos backtest (``normet audit backtest``)."""
        return self._start_cli(
            "backtest",
            ("audit", "backtest"),
            data=data,
            example=example,
            label=label,
            flags=((calibrate, "--calibrate"),),
            tail=["--out", _OUTPUTS["backtest"]],
            target=target,
            met_vars=met_vars,
            horizon=horizon,
            stride=stride,
            calibration_frac=calibration_frac,
            target_aggregation=target_aggregation,
            vintage_data=self.path(vintage_data) if vintage_data is not None else None,
            weather_source=weather_source,
            thresholds=",".join(str(x) for x in thresholds) if thresholds else None,
            site=site,
            lead_offsets=",".join(str(x) for x in lead_offsets) if lead_offsets else None,
            context_length=context_length,
            prediction_length=prediction_length,
            model_path=self.path(model_path) if model_path is not None else None,
        )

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
        """Detect anomalous episodes (classical or conditional ``chronos``, ``normet analyse events``)."""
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
        return self._start_cli(
            "events",
            ("analyse", "events"),
            data=data,
            example=example,
            label=label,
            flags=((adaptive, "--adaptive"),),
            tail=["--out", _OUTPUTS["events"]],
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

    def _readings_of(self, job: dict[str, Any]) -> str:
        folder, kind = job["folder"], job["kind"]
        out = os.path.join(folder, _OUTPUTS.get(kind, ""))
        if kind == "do_all" and os.path.exists(os.path.join(folder, "run.joblib")):
            return self.read_run(os.path.join(folder, "run.joblib"))
        if not os.path.isfile(out):
            return ""
        if kind == "lab":
            with open(self.path(out), encoding="utf-8") as report:
                return report.read(4000)
        if kind == "autopilot":
            summary = self._read_optional_json(out)
            if summary:
                return json.dumps(
                    {k: summary[k] for k in ("selected_route", "epistemic_audit", "arbitration")}
                )
            return ""
        argv = job.get("argv", [])
        text = self.read_result(
            out, kind, cutoff=argv[argv.index("--cutoff") + 1] if "--cutoff" in argv else None
        )
        if kind == "icn_decompose" and os.path.isfile(
            extra := os.path.join(folder, "icn_interactions.csv")
        ):
            text += "\n\n" + self.read_result(extra, "shapley_interactions")
        return text

    def job_status(self, job_id: str) -> str:
        """Where a job is; once ended, its readings, the files it left, or its error."""
        job = self.store.status(job_id)
        lines = [
            f"Job {job['id']} ({job['kind']}{', ' + job['label'] if job.get('label') else ''}): {job['state']}"
            + (f" after {job['elapsed_s']} s" if job.get("elapsed_s") is not None else "")
            + (f", {job['ahead']} ahead of it" if job.get("ahead") else "")
            + ".",
            f"Command (run from {job['folder']}): {job['command']}",
        ]
        if job["state"] == "failed":
            lines += [
                "",
                "It failed. Its last output:",
                _cut(
                    self.store.text(job_id, "stderr.txt", tail=3000).strip()
                    or self.store.text(job_id, "stdout.txt", tail=1500).strip()
                    or "(nothing printed)"
                ),
            ]
        elif job["state"] == "done":
            lines += ["", "Files:", *(f"  {f}" for f in job["files"])]
            try:
                said = self._readings_of(job)
            except Exception as exc:  # noqa: BLE001
                said = f"(could not read its output: {type(exc).__name__}: {exc})"
            if said:
                lines += ["", said]
        elif job["state"] == "running" and (
            tail := self.store.text(job_id, "stderr.txt", tail=600).strip()
        ):
            lines += ["", "Latest log lines:", tail]
        return "\n".join(lines)

    def cancel_job(self, job_id: str) -> str:
        job = self.store.cancel(job_id)
        return f"Job {job['id']}: {job['state']}."

    def list_jobs(self, limit: int = 20) -> str:
        if not (ids := self.store.ids()[::-1][: max(1, int(limit))]):
            return "No jobs yet."
        return readings.table(
            ["id", "kind", "state", "label / command"],
            [
                [jid, j["kind"], j["state"], j.get("label") or j["command"][:60]]
                for jid in ids
                for j in [self.store.status(jid)]
            ],
        )

    # -- results --
    def _run(self, run: str) -> Any:
        from normet import load_run

        return load_run(self.path(run if run.endswith(".joblib") else run + ".joblib"))

    def read_run(self, run: str) -> str:
        """A saved do-all run (``run.joblib``): the model's fit and the normalised series."""
        r, parts = self._run(run), []
        if cfg := (r.metadata or {}).get("config") or {}:
            parts.append(
                "Run: "
                + json.dumps(
                    {
                        k: cfg.get(k)
                        for k in (
                            "target",
                            "covariates",
                            "engine",
                            "tree_backend",
                            "integration",
                            "climate",
                            "backend",
                            "n_samples",
                            "split_method",
                        )
                        if cfg.get(k)
                    },
                    default=str,
                )
            )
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
        return self._table(path) if os.path.isfile(path) and self._allowed(path) else None

    def read_result(self, path: str, kind: str, cutoff: str | None = None) -> str:
        """Read a result CSV/JSON according to its *kind*."""
        full, parent = self.path(path), os.path.dirname(self.path(path))
        if kind == "invert_multisite":
            if full.lower().endswith(".json"):
                with open(full, encoding="utf-8") as fh:
                    summary = json.load(fh)
                if not isinstance(summary, dict):
                    raise ValueError("expected a JSON object in inversion summary")
                return readings.inversion_reading(
                    summary,
                    site_metrics=self._read_optional_table(
                        os.path.join(parent, "site_metrics.csv")
                    ),
                    regions=self._read_optional_table(os.path.join(parent, "regions.csv")),
                )
            return readings.data_reading(self._table(full), name=os.path.basename(full))
        if kind == "world_model":
            return readings.world_model_reading(
                self._table(full),
                self._read_optional_json(os.path.join(parent, "world_model_summary.json")),
            )
        df = self._table(full)
        if kind in (
            "normalised",
            "do_all",
            "deweather",
            "normalise_path",
            "normalise_tracer",
            "simex_deweather",
            "normalise_iv",
            "climate_penalty",
            "shock_ssm",
        ):
            text = readings.normalised_reading(df)
            if (
                kind == "normalise_path"
                and os.path.isfile(side := os.path.join(parent, "path_summary.txt"))
                and self._allowed(side)
            ):
                with open(side, encoding="utf-8") as fh:
                    text = fh.read().strip() + "\n\n" + text
            elif (
                kind == "simex_deweather"
                and (side_j := self._read_optional_json(os.path.join(parent, "simex_summary.json")))
                is not None
            ):
                text = json.dumps(side_j, indent=2) + "\n\n" + text
            return text
        if kind in ("decomposition", "decompose", "icn_decompose"):
            return readings.decomposition_reading(df)
        if kind == "scm":
            if not cutoff:
                raise ValueError("an SCM result is read against its cutoff date: give cutoff=")
            return readings.scm_reading(df, cutoff)
        if kind == "benchmark":
            return readings.benchmark_reading(
                df,
                metadata=self._read_optional_json(os.path.join(parent, "metadata.json")),
                scores=self._read_optional_json(os.path.join(parent, "scores.json")),
            )
        if kind in _SIMPLE_READERS:
            return _SIMPLE_READERS[kind](df)
        raise ValueError(
            "kind is normalised, decomposition, scm, cv, impute, backtest, events, met_features, benchmark, invert_multisite, normalise_ox, normalise_regime, icn_decompose, or shapley_interactions"
        )

    def figure(
        self, source: str, kind: str, cutoff: str | None = None, dpi: int = 100
    ) -> tuple[str, bytes]:
        """One of the figures in :data:`FIGURES`, as ``(caption, png)``."""
        if kind not in FIGURES:
            raise ValueError(f"kind is one of {', '.join(FIGURES)}")
        import matplotlib as mpl
        from matplotlib.figure import Figure

        with mpl.rc_context(S.rc()):
            fig = Figure(figsize=(6.5, 3.2), layout="constrained")
            ax = fig.add_subplot()
            caption = (
                _draw_run(ax, self._run(source), kind)
                if (kind in ("model", "importance") or source.endswith(".joblib"))
                else _draw_table(fig, ax, self._table(self.path(source)), kind, cutoff)
            )
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=max(dpi, 150))
        return caption, buf.getvalue()

    def write_report(self, run: str, out: str | None = None) -> str:
        """The HTML report of a saved run, written beside it or to *out*."""
        from normet.reporting.report import generate_html

        r = self._run(run)
        base = run[: -len(".joblib")] if run.endswith(".joblib") else run
        return (
            f"Wrote {generate_html(r, self.path(out or base + '_report.html', must_exist=False))}."
        )


def _dated(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.set_index(pd.to_datetime(df["date"])).drop(columns="date")
        if "date" in df.columns
        else df
    )


def _normalised_axes(ax: Any, d: pd.DataFrame) -> None:
    ax.plot(d.index, d["observed"], lw=0.8, color=S.OBSERVED, alpha=0.6, label="observed")
    ax.plot(d.index, d["normalised"], lw=1.2, color=S.MODELLED, label="normalised")
    if isinstance(d.index, pd.DatetimeIndex):
        S.format_time_axis(ax)
    ax.margins(x=0)
    S.grid(ax)
    S.legend(ax, loc="upper right", ncols=2)


def _draw_run(ax: Any, run: Any, kind: str) -> str:
    if kind == "normalised":
        _normalised_axes(ax, run.result.resample("D").mean())
        return "Observed and meteorologically normalised series (daily means)."
    if kind == "model":
        from normet import ml_predict

        test = run.df_prep[run.df_prep["set"] == "testing"]
        test = test if len(test) else run.df_prep
        pred = ml_predict(run.model, test)
        ax.scatter(test["value"], pred, s=5, alpha=0.35, color=S.OBSERVED, edgecolors="none")
        lo, hi = (
            float(min(test["value"].min(), pred.min())),
            float(max(test["value"].max(), pred.max())),
        )
        ax.plot([lo, hi], [lo, hi], color=S.INK, lw=0.7, ls=(0, (4, 3)))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("observed")
        ax.set_ylabel("predicted")
        S.grid(ax)
        return f"Observed against predicted on {len(test):,} held-out rows; dashed: 1:1."
    if kind == "importance":
        if (fi := readings.feature_importance(run.model)) is None:
            raise ValueError("this run's model does not report feature importance")
        names, vals = fi
        order = sorted(range(len(vals)), key=lambda i: vals[i])[-15:]
        ax.barh([names[i] for i in order], [vals[i] for i in order], color=S.COMPONENT, height=0.65)
        ax.tick_params(axis="y", length=0)
        S.grid(ax, axis="x")
        return "The model's feature importance (largest 15)."
    return _draw_table(ax.figure, ax, run.result, kind, None)


def _draw_table(fig: Any, ax: Any, df: pd.DataFrame, kind: str, cutoff: str | None) -> str:
    df = _dated(df)
    if kind == "normalised":
        _normalised_axes(ax, df[["observed", "normalised"]].resample("D").mean())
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
