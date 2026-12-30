"""Steps 2-5: analysis worker wrappers, run handlers, and result tab renderers."""

from __future__ import annotations

import functools
import logging
from collections.abc import Sequence
from typing import Any

import pandas as pd
from PySide6.QtWidgets import QMainWindow, QMessageBox

from normet.agent.readings import separability_report  # noqa: F401
from normet.viz import style as S

from . import _chronos
from ._constants import TIME_VARS
from ._lists import _checked_items
from ._widgets import show_text_dialog

# Columns that say how the air dilutes and moves, for the thermal mediation audit.
_DISPERSION = frozenset(
    (
        *("ws", "wd", "wind_speed", "wind_direction", "u10", "v10", "u_wind", "v_wind"),
        *("blh", "pblh", "ventilation_coef", "tp", "precip", "rain", "sp", "pressure"),
    )
)

log = logging.getLogger(__name__)


def normalise_headline(result: pd.DataFrame, n_samples: int, n_resampled: int) -> str:
    """The Normalise tab's first line: how many rows, how the weather was averaged, over what.

    It reads the route ``normalise`` recorded on the result, so it does not call a
    deterministic average Monte-Carlo samples; a result without that record (Chronos,
    for example) keeps the panel's sample count.
    """
    recorded = result.attrs.get("normalise_integration")
    integ: dict[str, Any] = recorded if isinstance(recorded, dict) else {}
    route = integ.get("route")
    if route == "world_quadrature":
        return f"{len(result):,} timestamps, quantile quadrature with {integ['n_quad']} nodes, {n_resampled} resampled variables"
    if route == "exact":
        return f"{len(result):,} timestamps, the weather averaged exactly over every row, {n_resampled} resampled variables"
    if route == "quadrature":
        return f"{len(result):,} timestamps, the weather averaged over {integ.get('n_strata')} strata and {integ.get('n_anchors', 0)} anchor rows, {n_resampled} resampled variables"
    if route == "single_pass":
        return f"{len(result):,} timestamps, a single pass with nothing resampled"
    if route == "monte_carlo":
        n_samples = int(integ.get("n_samples", n_samples))
    return f"{len(result):,} timestamps, {n_samples} Monte-Carlo samples, {n_resampled} resampled variables"


def _long_term_columns(res: pd.DataFrame | None) -> pd.DataFrame | None:
    return (
        res
        if res is not None and "date_unix" in res.columns and "emi_base" in res.columns
        else None
    )


def events_call(
    frame: pd.DataFrame,
    column: str,
    *,
    method: str = "iqr",
    k: float = 3.0,
    min_length: int = 1,
    seed: int = 7_654_321,
) -> tuple[pd.Series, pd.DataFrame]:
    from normet import anomaly_scores, detect_events

    from . import _trend

    series = (
        _trend.long_term_series(frame)
        if column == "long-term"
        else _trend.trend_series(frame, column)
    )
    return anomaly_scores(series, method=method, seed=seed), detect_events(
        series, method=method, k=k, min_length=min_length, seed=seed
    )


def normalise_ox_frame(
    frame: pd.DataFrame,
    *,
    o3_col: str,
    no2_col: str,
    no_col: str | None,
    covariates: Sequence[str],
    variables_resample: Sequence[str] | None = None,
    unit: str = "ug_m3",
    method: str = "dml",
    backend: str = "lightgbm",
    cutoff_days: float = 30.0,
    n_splits: int = 5,
    n_samples: int = 300,
    n_cores: int | None = None,
    seed: int = 7_654_321,
) -> pd.DataFrame:
    from normet import normalise_ox_invariant

    res = normalise_ox_invariant(
        frame,
        o3_col=o3_col,
        no2_col=no2_col,
        no_col=no_col,
        covariates=list(covariates),
        variables_resample=list(variables_resample) if variables_resample else None,
        unit=unit,
        method=method,
        backend=backend,
        cutoff_days=cutoff_days,
        n_splits=n_splits,
        n_samples=n_samples,
        n_cores=n_cores,
        seed=seed,
        verbose=True,
    )
    species = res.species.copy()
    species["observed"], species["normalised"] = (
        species[f"{o3_col}_observed"],
        species[f"{o3_col}_normalised"],
    )
    return species


def normalise_regime_frame(
    frame: pd.DataFrame,
    target: str,
    precursors: Sequence[str],
    *,
    covariates: Sequence[str],
    variables_resample: Sequence[str] | None = None,
    method: str = "dml",
    backend: str = "lightgbm",
    cutoff_days: float = 30.0,
    n_splits: int = 5,
    n_samples: int = 300,
    n_cores: int | None = None,
    seed: int = 7_654_321,
) -> pd.DataFrame:
    from normet import normalise_regime_conditioned

    return normalise_regime_conditioned(
        frame,
        target,
        list(precursors),
        covariates=list(covariates),
        variables_resample=list(variables_resample) if variables_resample else None,
        method=method,
        backend=backend,
        cutoff_days=cutoff_days,
        n_splits=n_splits,
        n_samples=n_samples,
        n_cores=n_cores,
        seed=seed,
        verbose=True,
    ).normalised


def dml_normalise_frame(
    frame: pd.DataFrame,
    *,
    covariates: Sequence[str],
    variables_resample: Sequence[str] | None = None,
    backend: str = "lightgbm",
    cutoff_days: float = 30.0,
    n_splits: int = 5,
    n_samples: int = 300,
    n_cores: int | None = None,
    seed: int = 7_654_321,
    return_quantiles: Sequence[float] | None = None,
    control_variates: bool = False,
    block_mode: str = "independent",
    block_hours: int | None = None,
    method: str = "auto",
    n_strata: int = 160,
    n_anchors: int = 24,
) -> pd.DataFrame:
    from normet import dml_normalise

    return dml_normalise(
        frame,
        "value",
        covariates=list(covariates),
        variables_resample=list(variables_resample) if variables_resample else None,
        backend=backend,
        cutoff_days=cutoff_days,
        n_splits=n_splits,
        n_samples=n_samples,
        n_cores=n_cores,
        seed=seed,
        return_quantiles=tuple(return_quantiles) if return_quantiles else None,
        control_variates=control_variates,
        block_mode=block_mode,
        block_hours=block_hours,
        method=method,
        n_strata=int(n_strata),
        n_anchors=int(n_anchors),
        verbose=True,
    ).normalised


def world_model_frame(
    frame: pd.DataFrame,
    target: str,
    met_vars: Sequence[str],
    *,
    met_head: str = "gam",
    model_backend: str = "separable",
    background: float | str | None = None,
    bg_quantile: float = 0.05,
    n_samples: int = 100,
    seed: int = 7_654_321,
    method: str = "auto",
    met_interactions: bool | str = "auto",
    paired: bool = True,
    return_quantiles: Sequence[float] | None = None,
) -> pd.DataFrame:
    from normet import do_all

    out, _, _ = do_all(
        frame,
        target,
        covariates=list(met_vars),
        backend="world_model",
        model_config=dict(
            met_head=met_head,
            backend=model_backend,
            met_interactions=met_interactions,
            background=background,
            bg_quantile=bg_quantile,
        ),
        n_samples=n_samples,
        seed=seed,
        method=method,
        paired=paired,
        return_quantiles=tuple(return_quantiles) if return_quantiles else None,
    )
    return out


def icn_decompose_frame(
    model: Any,
    frame: pd.DataFrame,
    *,
    met_features: Sequence[str],
    groups: dict[str, list[str]] | None = None,
    attribution: str | None = None,
    return_interactions: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    from normet import icn_decompose
    from normet.foundation import add_calendar_covariates, to_indexed_frame

    res = icn_decompose(
        model,
        add_calendar_covariates(to_indexed_frame(frame)),
        "value",
        met_features=list(met_features),
        groups=groups,
        attribution=attribution,
        return_interactions=return_interactions,
    )
    return (res.decomposition, res.summary) if return_interactions else (res, None)


def shapley_interactions_frame(
    frame: pd.DataFrame, model: Any, **kwargs: Any
) -> tuple[pd.DataFrame, dict[str, Any]]:
    from normet import shapley_interactions

    res = shapley_interactions(frame, model, **kwargs)
    return res.decomposition, res.summary


def separability_call(
    df_norm: pd.DataFrame,
    df_met: pd.DataFrame,
    met_cols: Sequence[str],
    *,
    model: Any = None,
    seed: int = 7_654_321,
) -> Any:
    from normet import diagnose_normalisation

    return diagnose_normalisation(df_norm, df_met, met_cols=list(met_cols), model=model, seed=seed)


def _with_attr(res: Any, attr_key: str) -> pd.DataFrame:
    frame = res.df.copy()
    frame.attrs[attr_key] = res.summary()
    return frame


def normalise_path_frame(
    df: pd.DataFrame,
    target: str,
    dispersion_vars: Sequence[str],
    thermal_vars: Sequence[str],
    *,
    method: str = "standard",
    backend: str = "lightgbm",
    conditional_k: int | None = None,
    n_samples: int = 200,
    log_transform: bool = True,
    decouple_direct_thermal: bool = False,
    heating_base_c: float | None = None,
    include_warm_kink: bool = False,
    n_cores: int | None = None,
    seed: int = 7_654_321,
) -> pd.DataFrame:
    from normet import normalise_path_conditional

    res = normalise_path_conditional(
        df,
        target=target,
        dispersion_vars=list(dispersion_vars),
        thermal_vars=list(thermal_vars),
        method=method,
        backend=backend,
        conditional_k=conditional_k,
        n_samples=n_samples,
        log_transform=log_transform,
        compute_full_reference=True,
        decouple_direct_thermal=decouple_direct_thermal,
        heating_base_c=heating_base_c,
        include_warm_kink=include_warm_kink,
        n_cores=n_cores,
        seed=seed,
    )
    return _with_attr(res, "path_summary")


def normalise_tracer_frame(
    df: pd.DataFrame,
    target: str,
    tracer_col: str,
    *,
    bg_mode: str = "quantile",
    dispersion_vars: Sequence[str] | None = None,
) -> pd.DataFrame:
    from normet import normalise_tracer_ratio

    bg: float | str = 0.0 if bg_mode == "0.0" else bg_mode
    return _with_attr(
        normalise_tracer_ratio(
            df,
            target=target,
            tracer_col=tracer_col,
            target_bg=bg,
            tracer_bg=bg,
            dispersion_vars=list(dispersion_vars) if dispersion_vars else None,
        ),
        "tracer_summary",
    )


def simex_deweather_frame(
    df: pd.DataFrame,
    target: str,
    covariates: Sequence[str],
    noisy_var: str,
    noise_sd: float,
    *,
    noise_mode: str = "multiplicative",
    error_autocorr: float = 0.0,
    error_tau_hours: float | None = None,
    extrapolant: str = "quadratic",
    n_sim: int = 8,
    seed: int = 7_654_321,
) -> pd.DataFrame:
    from normet import simex_deweather

    return _with_attr(
        simex_deweather(
            df,
            target=target,
            covariates=list(covariates),
            noise_sd={noisy_var: float(noise_sd)},
            noise_mode=noise_mode,
            error_autocorr=float(error_autocorr),
            error_tau_hours=error_tau_hours,
            n_sim=int(n_sim),
            extrapolant=extrapolant,
            method="world_model",
            seed=seed,
        ),
        "simex_summary",
    )


def fuse_blh_call(
    df: pd.DataFrame,
    blh_col: str = "blh",
    *,
    proxy_cols: Sequence[str] | None = None,
    ws_col: str = "ws",
    temp_col: str = "t2m",
    model_type: str = "ridge",
    kalman_tau_hours: float = 4.0,
    replace: bool = False,
) -> Any:
    from normet import fuse_latent_blh

    return fuse_latent_blh(
        df,
        blh_col=blh_col,
        proxy_cols=list(proxy_cols) if proxy_cols else None,
        ws_col=ws_col,
        temp_col=temp_col,
        model_type=model_type,
        kalman_tau_hours=float(kalman_tau_hours),
        replace=bool(replace),
    )


def mediation_audit_call(
    df: pd.DataFrame,
    target: str,
    *,
    temp_col: str = "t2m",
    dispersion_vars: Sequence[str] | None = None,
    log_transform: bool = True,
) -> Any:
    from normet import audit_thermal_mediation

    return audit_thermal_mediation(
        df,
        target=target,
        temp_col=temp_col,
        dispersion_vars=list(dispersion_vars) if dispersion_vars else None,
        log_transform=log_transform,
    )


def diurnal_eiv_audit_call(
    df_norm: pd.DataFrame,
    df_met: pd.DataFrame,
    *,
    normalised_col: str = "normalised",
    observed_col: str = "observed",
) -> Any:
    from normet import audit_diurnal_eiv

    return audit_diurnal_eiv(
        df_norm, df_met, normalised_col=normalised_col, observed_col=observed_col
    )


def _event_stamp(value: Any, fmt: str) -> str:
    try:
        return pd.Timestamp(value).strftime(fmt)
    except (ValueError, TypeError):
        return str(value)


def events_table(events: pd.DataFrame, *, with_clock: bool) -> tuple[list[str], list[list[str]]]:
    fmt, rows = "%Y-%m-%d %H:%M" if with_clock else "%Y-%m-%d", []
    for ev in events.to_dict("records"):
        try:
            max_s, mean_s = f"{float(ev['max_score']):.2f}", f"{float(ev['mean_score']):.2f}"
        except (TypeError, ValueError):
            max_s = mean_s = "—"
        rows.append(
            [
                _event_stamp(ev["start"], fmt),
                _event_stamp(ev["end"], fmt),
                str(int(ev["n"])),
                max_s,
                mean_s,
            ]
        )
    return ["Start", "End", "Steps", "Max score", "Mean score"], rows


def _events_has_clock(scores: pd.Series) -> bool:
    if not isinstance(scores.index, pd.DatetimeIndex) or len(scores.index) < 3:
        return False
    med = pd.Series(scores.index).diff().median()
    return bool(pd.notna(med) and med < pd.Timedelta(days=1))


def events_verdict(
    events: pd.DataFrame,
    scores: pd.Series,
    *,
    method: str,
    k: float,
    min_length: int,
    with_clock: bool,
) -> tuple[tuple[str, str], list[str]]:
    t, fmt = (
        (0.0 if method == "isolation" else float(k)),
        ("%Y-%m-%d %H:%M" if with_clock else "%Y-%m-%d"),
    )
    lines = [f"Method {method}, threshold {t:g}, windows of at least {min_length} steps."]
    if not len(events):
        return (
            "ok",
            f"No events: no stretch of the {len(scores)}-step record crosses the threshold {t:g} for {min_length} running steps.",
        ), lines
    pct, top = 100.0 * int(events["n"].sum()) / max(len(scores), 1), events.iloc[0]
    lines.append(
        f"The largest window: {_event_stamp(top['start'], fmt)} to {_event_stamp(top['end'], fmt)}, {int(top['n'])} steps, max score {float(top['max_score']):.2f}."
    )
    return (
        "warn",
        f"Event windows flagged: {len(events)} ({pct:.1f}% of the record) — check the table against the shaded strip.",
    ), lines


@S.styled
def events_figure(
    scores: pd.Series, events: pd.DataFrame, *, threshold: float | None, name: str
) -> Any:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 2.6))
    S.line(ax, scores.index, scores.to_numpy(dtype=float), color=S.COMPONENT, lw=0.8)
    if threshold is not None:
        ax.axhline(threshold, color=S.INK, lw=0.8, ls=(0, (4, 3)), label=f"threshold {threshold:g}")
    for ev in events.to_dict("records"):
        ax.axvspan(ev["start"], ev["end"], color=S.MODELLED, alpha=0.16, lw=0)
    ax.set_ylabel("Anomaly score")
    ax.set_title(f"Anomaly scores — {name}", loc="center")
    if isinstance(scores.index, pd.DatetimeIndex):
        S.format_time_axis(ax)
    ax.margins(x=0)
    S.grid(ax, axis="y")
    if threshold is not None:
        S.legend(ax, loc="upper right")
    return fig


def _norm_detail(result: pd.DataFrame, n_samples: int) -> str:
    """How the weather was averaged, for the run history."""
    integ = result.attrs.get("normalise_integration")
    route = integ.get("route") if isinstance(integ, dict) else None
    return f"n_samples={n_samples}" if route in (None, "monte_carlo") else str(route)


class AnalyseRunMixin(QMainWindow):
    def _clear_results(self) -> None:
        """Forget every result: they were made with the table or the model before.

        A result kept across a new training would be read beside the new model's -- the
        multi-scale bands subtract the normalisation from the model's rolling ones.
        """
        from ._shell import _RESULT_TABS

        self.results.clear()
        self._multiscale_raw = self._unc_raw = self.chronos_check = None
        self._trend_raw = self._trend_table = self._trend_series = None
        self._decom_model = self._interaction_summary = self._holdout_r2 = self.cv_folds = None
        self._decom_views, self._model_views, self._normalised_with = {}, {}, {}
        self._trend_name, self._trend_note, self._trend_wanted = "", "", False
        for attr, _title, _placeholder in _RESULT_TABS:
            getattr(self, attr).reset()

    def _fit_backend(self) -> str:
        """The AutoML backend for an engine that fits its own models: the trained model's."""
        backend = str(self._trained_with.get("backend") or self.backend_combo.currentText())
        return "lightgbm" if backend == _chronos.BACKEND else backend

    def _met_features(self, *, fallback_selected: bool = False) -> list[str]:
        return [
            f
            for f in (
                (self.trained_features or self._selected_features())
                if fallback_selected
                else self.trained_features
            )
            if f not in TIME_VARS
        ]

    def _finish_tab(
        self, tab: Any, status: str, hist_key: str, detail: str, log_msg: str | None = None
    ) -> None:
        self.tabs.setCurrentWidget(tab)
        self.statusBar().showMessage(status)
        self._log_history(hist_key, detail)
        log.info(log_msg or f"{hist_key} finished ({detail})")

    def _run_normalise(self) -> None:
        engine = self.norm_engine.currentText()
        if engine in ("tracer_ratio", "simex_eiv", "path_conditional"):
            self._run_normalise_standalone(engine)
            return
        if not self._check_model():
            return
        if not (resample_vars := self._selected_norm_vars()):
            self.notify(
                "Tick at least one variable to resample under Normalise (usually the meteorological ones).",
                key="need-resample-vars",
            )
            return
        if engine in ("ox_invariant", "regime_conditioned", "dml") and self._model_is_chronos():
            self.notify(
                "The Double-ML and chemistry engines fit flaml or lightgbm models; train with one of them, or choose the standard engine.",
                key="chem-needs-automl",
            )
            return
        if engine == "world_model":
            if not (met_covs := self._met_features()):
                self.notify(
                    "The world-model engine needs the meteorological covariates: tick them on the Model page (and train once, so the window knows them).",
                    key="wm-needs-covariates",
                )
                return
            if set(resample_vars) != set(met_covs):
                self.notify(
                    "The world model resamples all meteorological predictors together. Choose Met only.",
                    key="wm-resample-all",
                )
                return
            wm_bg = self.wm_bg_combo.currentText() if hasattr(self, "wm_bg_combo") else "none"
            self.runner.submit(
                "normalise (world model)",
                world_model_frame,
                self._normalise_done,
                self._show_error,
                self.df_raw,
                self._model_target(),
                met_covs,
                background=None if wm_bg == "none" else wm_bg,
                n_samples=self.norm_samples.value(),
                seed=self.seed_spin.value(),
                method=self.norm_method.currentText(),
                paired=self.wm_paired.isChecked(),
                return_quantiles=(0.05, 0.25, 0.75, 0.95)
                if self.norm_quantiles.isChecked()
                else None,
            )
            return
        if self._model_is_chronos():
            self._run_normalise_chronos(resample_vars)
            return
        from normet import normalise

        quantiles = (0.05, 0.25, 0.75, 0.95) if self.norm_quantiles.isChecked() else None
        control_vars, block_mode, block_hours = (
            self.norm_control_vars.isChecked(),
            self.norm_block_mode.currentText(),
            int(self.norm_block_hours.value()) or None,
        )
        if block_mode == "markov" and (block_hours is None or block_hours <= 1):
            self.notify(
                "Markov block resampling needs a Block hours value above 1.",
                key="markov-needs-block-hours",
            )
            return
        covariates, met_covs = self.trained_features + list(TIME_VARS), self._met_features()
        common = dict(
            variables_resample=resample_vars,
            n_samples=self.norm_samples.value(),
            n_cores=self._n_cores(self.norm_cores),
            seed=self.seed_spin.value(),
        )
        dml_opts = dict(
            backend=self._fit_backend(),
            cutoff_days=float(self.norm_dml_cutoff.value()),
            n_splits=int(self.norm_dml_splits.value()),
        )
        std_opts = dict(
            covariates=covariates,
            return_quantiles=quantiles,
            control_variates=control_vars,
            block_mode=block_mode,
            block_hours=block_hours,
            method=self.norm_method.currentText(),
            n_strata=int(self.norm_strata.value()),
            n_anchors=int(self.norm_anchors.value()),
        )
        if engine == "ox_invariant":
            no_text = self.ox_no_combo.currentText()
            self.runner.submit(
                "normalise (Ox-NOx)",
                normalise_ox_frame,
                self._normalise_done,
                self._show_error,
                self.df_raw,
                o3_col=self.ox_o3_combo.currentText(),
                no2_col=self.ox_no2_combo.currentText(),
                no_col=None if no_text in ("", "(none)") else no_text,
                covariates=met_covs,
                unit=self.ox_unit_combo.currentText(),
                method="dml",
                **dml_opts,
                **common,
            )
        elif engine == "regime_conditioned":
            target = self._model_target()
            precursors = [c for c in _checked_items(self.regime_precursors) if c != target]
            if not precursors:
                self.notify(
                    "Tick at least one precursor under Normalise → Engine regime_conditioned.",
                    key="regime-needs-precursors",
                )
                return
            self.runner.submit(
                "normalise (regime)",
                normalise_regime_frame,
                self._normalise_done,
                self._show_error,
                self.df_raw,
                target,
                precursors,
                covariates=met_covs,
                method="dml",
                **dml_opts,
                **common,
            )
        elif engine == "dml":
            self.runner.submit(
                "normalise (dml)",
                dml_normalise_frame,
                self._normalise_done,
                self._show_error,
                self.df_prep,
                **std_opts,
                **dml_opts,
                **common,
            )
        else:
            self.runner.submit(
                "normalise",
                normalise,
                self._normalise_done,
                self._show_error,
                self.df_prep,
                self.model,
                **std_opts,
                verbose=True,
                **common,
            )

    def _run_normalise_standalone(self, engine: str) -> None:
        if self.df_raw is None:
            self.notify(
                "Load a dataset first.",
                key={
                    "tracer_ratio": "need-data-tracer",
                    "simex_eiv": "need-data-simex",
                    "path_conditional": "need-data-path",
                }[engine],
            )
            return
        target = self.target_combo.currentText()
        if engine == "tracer_ratio":
            tracer_col = self.tracer_col_combo.currentText()
            if not tracer_col or tracer_col == target:
                self.notify(
                    "Choose a conservative tracer column distinct from the target.",
                    key="tracer-needs-distinct",
                )
                return
            met_covs = [f for f in self._met_features(fallback_selected=True) if f != tracer_col]
            self.runner.submit(
                "normalise (tracer ratio)",
                normalise_tracer_frame,
                self._normalise_done,
                self._show_error,
                self.df_raw,
                target,
                tracer_col,
                bg_mode=self.tracer_bg_mode.currentText(),
                dispersion_vars=met_covs or None,
            )
        elif engine == "simex_eiv":
            noisy_var, met_covs = (
                self.simex_var_combo.currentText(),
                self._met_features(fallback_selected=True),
            )
            if noisy_var and noisy_var not in met_covs:
                met_covs.append(noisy_var)
            if not met_covs or not noisy_var:
                self.notify(
                    "Tick meteorological covariates and pick the noisy variable for SIMEX.",
                    key="simex-needs-covariates",
                )
                return
            self.runner.submit(
                "normalise (SIMEX EIV)",
                simex_deweather_frame,
                self._normalise_done,
                self._show_error,
                self.df_raw,
                target,
                met_covs,
                noisy_var,
                float(self.simex_noise_spin.value()),
                noise_mode=self.simex_mode_combo.currentText(),
                error_autocorr=float(self.simex_autocorr_spin.value()),
                extrapolant=self.simex_extrap_combo.currentText(),
                n_sim=int(self.simex_nsim_spin.value()),
                seed=self.seed_spin.value(),
            )
        else:
            if not (thermal := [c for c in _checked_items(self.path_thermal_vars) if c != target]):
                self.notify(
                    "Tick at least one bidirectional thermal variable under Normalise → path_conditional.",
                    key="path-needs-thermal",
                )
                return
            if not (
                disp := [
                    c
                    for c in (
                        self._selected_norm_vars() or self._met_features(fallback_selected=True)
                    )
                    if c not in TIME_VARS and c not in thermal and c != target
                ]
            ):
                self.notify(
                    "Need at least one pure dispersion variable distinct from Thermal vars.",
                    key="path-needs-disp",
                )
                return
            base_raw = float(self.path_heating_base_spin.value())
            self.runner.submit(
                "normalise (path conditional)",
                normalise_path_frame,
                self._normalise_done,
                self._show_error,
                self.df_raw,
                target,
                disp,
                thermal,
                method="standard",
                backend=self._fit_backend(),
                conditional_k=int(self.path_k_spin.value()) or None,
                n_samples=self.norm_samples.value(),
                log_transform=self.path_log_chk.isChecked(),
                decouple_direct_thermal=self.path_decouple_chk.isChecked(),
                heating_base_c=None if base_raw <= -49.9 else base_raw,
                n_cores=self._n_cores(self.norm_cores),
                seed=self.seed_spin.value(),
            )

    def _run_normalise_chronos(self, resample_vars: list[str]) -> None:
        met_vars = [v for v in resample_vars if v not in TIME_VARS]
        method = (
            self.chronos_norm_method.currentText()
            if hasattr(self, "chronos_norm_method")
            else "icn"
        )
        args = (
            self.model,
            self.df_prep,
            met_vars,
            self.norm_quantiles.isChecked(),
            self.norm_samples.value(),
        )
        if method != "icn":
            self.runner.submit(
                "de-weather (chronos)",
                _chronos.deweather,
                self._normalise_done,
                self._show_error,
                *args,
                method="deweather",
            )
            return
        bank = self.chronos_norm_bank.text().strip() if hasattr(self, "chronos_norm_bank") else ""
        use_bank = bool(bank) and getattr(self, "_icn_bank_load", False)
        started = self.runner.submit(
            "ICN (chronos)",
            _chronos.deweather,
            self._normalise_done,
            self._show_error,
            *args,
            method="icn",
            log_transform=bool(
                hasattr(self, "chronos_norm_log") and self.chronos_norm_log.isChecked()
            ),
            surprise_tau=float(self.chronos_norm_surprise.value()),
            save_bank=None if use_bank else (bank or None),
            bank_path=bank if use_bank else None,
            paired_mode=self.chronos_norm_pairing.currentText()
            if hasattr(self, "chronos_norm_pairing")
            else "auto",
            point_estimate=self.chronos_norm_point.currentText()
            if hasattr(self, "chronos_norm_point")
            else "median",
            debias=bool(
                hasattr(self, "chronos_norm_debias") and self.chronos_norm_debias.isChecked()
            ),
        )
        if started and use_bank:
            # A path left in the box is the next run's Save target: clear it, or that run
            # writes over the bank just loaded.
            self.chronos_norm_bank.clear()
            self._icn_bank_load = False

    def _normalise_done(self, result: pd.DataFrame) -> None:
        from normet import normalise_plot
        from normet.viz.plotting import profile_axes, usable_cycles

        self.results["normalise"], asked = result, self._asked()
        self._normalised_with = dict(asked)
        engine = asked.get("norm_engine", "standard")
        qcols = sorted(c for c in result.columns if c.startswith("q") and c[1:].isdigit())
        target = (
            asked.get("ox_o3") or "O3"
            if engine == "ox_invariant"
            else asked["target"]
            if engine in ("tracer_ratio", "simex_eiv", "path_conditional")
            else self._model_target()
        )
        n_samples = int(asked.get("norm_samples", self.norm_samples.value()))
        # Only the rolling Chronos route seeds rows, and it says so on the result.
        seeded = min(int(result.attrs.get("seeded_rows", 0)), len(result))
        projected = result.iloc[seeded:]
        # "Paired world-model estimate" adds the column, and then it is the one to look at.
        # ICN always has both: the level is the main line and the paired estimate a second one.
        icn = "icn_diagnostics" in result.attrs
        series = "paired" if "paired" in result.columns and not icn else "normalised"
        if all(f"paired_{c}" in result.columns for c in qcols) and series == "paired":
            qcols = [f"paired_{c}" for c in qcols]
        cycles = usable_cycles(projected.index) if len(projected) > 2 else []

        def render(d: pd.DataFrame):
            import matplotlib.pyplot as plt

            fig = plt.figure(figsize=(8, 4.8 if cycles else 3), layout="constrained")
            gs = fig.add_gridspec(
                2 if cycles else 1, max(1, len(cycles)), height_ratios=[1.5, 1] if cycles else None
            )
            ax = fig.add_subplot(gs[0, :])
            normalise_plot(
                d,
                normalised_col=series,
                ci_low=qcols[0] if len(qcols) >= 2 else None,
                ci_high=qcols[-1] if len(qcols) >= 2 else None,
                ylabel=S.formula(target),
                title=f"Meteorologically normalised {S.formula(target)}",
                ax=ax,
            )
            if icn:
                S.line(ax, d.index, d["paired"], color=S.SECONDARY, label="Paired (keeps events)")
                S.legend(ax, loc="upper right", ncols=4)
            for j, cycle in enumerate(cycles):
                axc = fig.add_subplot(gs[1, j])
                profile_axes(axc, projected["observed"], cycle, color=S.OBSERVED, label="Observed")
                profile_axes(
                    axc,
                    projected[series],
                    cycle,
                    color=S.MODELLED,
                    label="Normalised",
                    emphasis=True,
                )
                if j == 0:
                    axc.set_ylabel(S.formula(target))
            if seeded:
                ax.axvspan(
                    result.index[0],
                    result.index[seeded - 1],
                    color="#E5E5EA",
                    lw=0,
                    zorder=0,
                    label="seeded (= observed)",
                )
                S.legend(ax, loc="upper right", ncols=4)
            return fig

        lines = [
            normalise_headline(result, n_samples, len(asked.get("norm_vars") or []))
            + (
                f"   |   mean(normalised − observed) = {projected[series].mean() - projected['observed'].mean():+.2f}"
                if len(projected)
                else ""
            )
        ]
        if seeded:
            tail = (
                f" The mean above is over the remaining {len(projected):,} rows."
                if len(projected)
                else f" Nothing was projected: load a record longer than {self.model.context_length:,} rows."
            )
            lines.append(
                f"⚠ The first {seeded:,} rows ({100.0 * seeded / len(result):.0f}% of the record) are seeded with the observed values — Chronos needs that much history before it can project, so the curves coincide there by construction.{tail}"
            )
        self.tab_norm.show_timeseries(render, result, lines=lines)
        self._sync_enabled()
        self._finish_tab(
            self.tab_norm,
            "Normalisation done — the meteorologically normalised series is on the Normalise tab.",
            "normalise",
            _norm_detail(result, n_samples),
            f"Normalisation finished ({len(result)} rows)",
        )

    def _run_decompose(self) -> None:
        if not self._check_model():
            return
        from normet import decompose

        chronos = self._model_is_chronos()
        method, engine, options, met = (
            self.decom_method.currentText(),
            self.decom_engine.currentText(),
            {},
            self._met_features(),
        )
        if method == "meteorology" or engine == "icn":
            try:
                groups = self.decom_groups.groups(met)
            except ValueError as exc:
                QMessageBox.warning(self, "Groups", str(exc))
                return
            if groups:
                options["groups"] = groups
            if self.decom_attribution.currentText() != "auto":
                options["attribution"] = self.decom_attribution.currentText()
        interactions = self.decom_interactions.isChecked()
        if engine == "icn":
            if not chronos:
                self.notify(
                    "The ICN decomposition needs the chronos backend and a loaded estimator.",
                    key="icn-decompose-needs-chronos",
                )
                return
            self.runner.submit(
                "decompose (icn)",
                icn_decompose_frame,
                self._decompose_with_summary,
                self._show_error,
                self.model,
                self.df_prep,
                met_features=met,
                groups=options.get("groups"),
                attribution=options.get("attribution"),
                return_interactions=interactions,
            )
            return
        if interactions and not chronos and method == "meteorology":
            self.runner.submit(
                "decompose (shapley interactions)",
                shapley_interactions_frame,
                self._decompose_with_summary,
                self._show_error,
                self.df_prep,
                self.model,
                target="value",
                covariates=self.trained_features + list(TIME_VARS),
                seed=self.seed_spin.value(),
                **{k: v for k, v in options.items() if k != "attribution"},
            )
            return
        if chronos:
            options.update(target="value", backend=_chronos.BACKEND)
        self.runner.submit(
            f"decompose ({method})",
            decompose,
            self._decompose_plain,
            self._show_error,
            self.df_prep,
            self.model,
            method=method,
            covariates=met if chronos else self.trained_features + list(TIME_VARS),
            # A trained model's decomposition averages the weather deterministically;
            # only chronos draws, and only there is the (visible) Samples passed.
            **({"n_samples": self.decom_samples.value()} if chronos else {}),
            seed=self.seed_spin.value(),
            **options,
        )

    def _decompose_plain(self, frame: pd.DataFrame) -> None:
        self._interaction_summary = None
        self._decompose_done(frame)

    def _decompose_with_summary(self, result: tuple[pd.DataFrame, dict[str, Any] | None]) -> None:
        frame, self._interaction_summary = result
        self._decompose_done(frame)

    def _decompose_done(self, result: pd.DataFrame) -> None:
        from . import _decomp_plots as DP

        self.results["decompose"], asked = result, self._asked()
        method, target = (
            ("meteorology" if "met_total" in result.columns else "emission"),
            self._model_target(),
        )
        try:
            d = DP.indexed_result(result)
            if method == "emission":
                render = functools.partial(DP.emission_figure, target=target, cycles_from=result)
                comps = [(c, lbl) for c, lbl in DP.EMI_COMPONENTS if c in d.columns]
                dominant = max(comps, key=lambda cl: d[cl[0]].std())[1] if comps else "n/a"
                lines = [
                    f"emi_total = emi_base + {' + '.join(c for c, _ in comps)} — largest time-scale: {dominant}."
                ]
            else:
                render = functools.partial(DP.meteorology_figure, target=target, cycles_from=result)
                contribs = DP.met_contribution_columns(d)
                dominant = max(contribs, key=lambda c: d[c].std()) if contribs else "n/a"
                grouped = bool(str(asked.get("decom_groups") or "").strip())
                how = asked.get("decom_attribution", "auto")
                how = ("shapley" if grouped else "sequential") if how == "auto" else how
                lines = [
                    f"met_total = observed − normalised, split across {len(contribs)} {'groups' if grouped else 'meteorological variables'} ({how} attribution) — strongest: {dominant}."
                ]
            if (
                (summary := getattr(self, "_interaction_summary", None)) is not None
                and len(summary)
                and "mean_abs" in summary.columns
            ):
                lines.append(
                    "Pairwise interactions, largest |mean|: "
                    + ", ".join(
                        f"{r.term} ({r.mean:+.2f})"
                        for r in summary.sort_values("mean_abs", ascending=False)
                        .head(3)
                        .itertuples()
                    )
                )
            if self._decom_model is not self.model:
                self._decom_views, self._decom_model = {}, self.model
            self._decom_views[method] = (render, result, {"lines": lines})
            self.tab_decom.show_views(self._decom_views, method)
        except Exception:
            log.exception("Decomposition figure failed; falling back to a line plot")
            import matplotlib.pyplot as plt

            plot_df = result.set_index("date") if "date" in result.columns else result
            fig, ax = plt.subplots(figsize=(8, 3))
            for col in plot_df.columns:
                if pd.api.types.is_numeric_dtype(plot_df[col]):
                    S.line(ax, plot_df.index, plot_df[col], lw=0.7, label=col)
            if isinstance(plot_df.index, pd.DatetimeIndex):
                S.format_time_axis(ax)
            ax.margins(x=0)
            S.grid(ax)
            S.legend(ax, loc="upper right", ncols=3)
            self.tab_decom.show_result(fig)
        self._finish_tab(
            self.tab_decom, "Decomposition done.", "decompose", method, "Decomposition finished"
        )
        self._trend_wanted = (
            not getattr(self, "_restoring", False)
            and self.trend_after.isChecked()
            and method == "emission"
            and "emi_total" in result.columns
        )

    def _resolve_series(self, choice: str, *, for_events: bool) -> tuple[pd.DataFrame, str] | None:
        from . import _trend

        if choice.startswith("observed"):
            frame = self.df_prep
            column = (
                "value"
                if isinstance(frame, pd.DataFrame) and "value" in frame.columns
                else self._model_target()
            )
        elif choice.startswith("long-term"):
            if (res := self.results.get("decompose")) is None or _long_term_columns(res) is None:
                self.notify(
                    "The long-term trend needs the emission decomposition that separated it"
                    + ("" if for_events else " (its Trend (long-term) panel)")
                    + " -- run the emission decomposition first, or choose another series.",
                    key="need-decompose",
                )
                return None
            frame, column = res, "long-term"
        else:
            if (res := self.results.get("decompose")) is None:
                self.notify(
                    f"Run the decomposition first: {'events are flagged' if for_events else 'the trend is tested'} on its series.",
                    key="need-decompose",
                )
                return None
            if (
                column := "emi_total" if choice.startswith("emission") else "met_total"
            ) not in res.columns:
                self.notify(
                    f"The decomposition has no {column!r} in it: the emission part needs the emission method"
                    + ("" if for_events else " (on chronos, a flaml or lightgbm model)")
                    + ", the weather part the meteorology one.",
                    key="need-decompose",
                )
                return None
            frame = res
        try:
            series = (
                _trend.long_term_series(frame)
                if column == "long-term"
                else _trend.trend_series(frame, column)
            )
        except ValueError:
            self.notify(
                f"The table the window holds has no {column!r}: train again, or "
                + (
                    "score the observed target."
                    if for_events
                    else "test the decomposition's series."
                ),
                key="need-model",
            )
            return None
        if int(series.notna().sum()) < 15:
            self.notify(
                f"Fewer than 15 values in the series: the {'event search' if for_events else 'trend analysis'} needs more.",
                key="need-events" if for_events else "need-trend",
            )
            return None
        return frame, column

    def _trend_resolve(self) -> tuple[pd.DataFrame, str, str, int | None, str] | None:
        choice = self.trend_series.currentText()
        if (got := self._resolve_series(choice, for_events=False)) is None:
            return None
        frame, column = got
        target, aggregate = self._model_target(), self.tre_aggregate.currentText()
        name = (
            f"{target} (observed)"
            if choice.startswith("observed")
            else f"{target} — long-term trend (separated)"
            if column == "long-term"
            else f"{target} — emission part"
            if column == "emi_total"
            else f"{target} — weather part"
        )
        if (segment := self.tre_segments.value()) > 1:
            name += f", {segment} segments"
        period, note, choice_s = None, "", self.tre_seasonal.currentText()
        if aggregate == "monthly":
            name += ", monthly means"
            if choice_s not in ("auto", "none", "12"):
                self.notify(
                    f"On monthly means a {choice_s}-step cycle is {choice_s} months long: choose auto, 12 or none, or turn the aggregation off.",
                    key="trend-period-monthly",
                )
                return None
        # The separated long-term trend carries no calendar cycle: under auto the break
        # search takes it as it is rather than spend a slot per step of a cycle.
        if choice_s == "auto" and segment > 1 and column == "long-term":
            pass
        elif choice_s == "auto":
            from . import _trend

            # The cycle is the tested series' own: monthly means of an hourly record have a
            # year of 12 steps, not a day of 24.
            tested, _ = _trend.prepared_series(frame, column, aggregate)
            if isinstance(index := tested.index, pd.DatetimeIndex):
                n_obs = int(tested.notna().sum())
                period, note = _trend.auto_seasonal(index, n_obs)
                # The break search needs two whole cycles; the single-slope test falls
                # back to the classical one by itself.
                if segment > 1 and period is not None and n_obs < 2 * period:
                    period, note = (
                        None,
                        f"Seasonal period auto: fewer than two {period}-step cycles, so the "
                        "breaks were searched without removing one.",
                    )
        elif choice_s != "none":
            period = int(choice_s)
        return frame, column, name, period, note

    def _run_trend(self) -> None:
        if not self._check_model() or (got := self._trend_resolve()) is None:
            return
        from . import _trend

        frame, column, name, period, note = got
        segmented, aggregate = self.tre_segments.value() > 1, self.tre_aggregate.currentText()
        prev_trend = (
            self._trend_note,
            self._trend_name,
            getattr(self, "_trend_segmented", False),
            self._trend_table,
        )
        self._trend_note, self._trend_name, self._trend_segmented = note, name, segmented
        self._trend_table = (frame, column, aggregate)
        if segmented:
            ok = self.runner.submit(
                "trend (segmented)",
                _trend.trend_breaks_call,
                self._trend_breaks_done,
                self._show_error,
                frame,
                column,
                series_name=name,
                seasonal_period=period,
                max_segments=self.tre_segments.value(),
                n_bootstrap=self.tre_n_bootstrap.value(),
                seed=self.seed_spin.value(),
                aggregate=aggregate,
            )
        else:
            ok = self.runner.submit(
                "trend",
                _trend.trend_call,
                self._trend_done,
                self._show_error,
                frame,
                column,
                series_name=name,
                seasonal_period=period,
                n_bootstrap=self.tre_n_bootstrap.value(),
                seed=self.seed_spin.value(),
                aggregate=aggregate,
                block_length=self.tre_block.value() or None,
                bootstrap_scheme=self.tre_bootstrap.currentText(),
                replicate_estimator=self.tre_estimator.currentText(),
            )
        if not ok:
            self._trend_note, self._trend_name, self._trend_segmented, self._trend_table = (
                prev_trend
            )

    def _finish_trend(self, result: Any, *, segmented: bool) -> None:
        from . import _trend

        self._trend_wanted = False
        summary = result.summary()
        self.results["trend"] = summary
        # Sessions saved before the aggregation was kept hold the table and the column only.
        frame, column, aggregate = (*(self._trend_table or (None, "")), "none")[:3]
        thin, series = "", None
        if frame is not None:
            try:
                series, thin = _trend.prepared_series(frame, column, aggregate)
            except ValueError:
                log.debug("the trend's series could not be made again", exc_info=True)
        self._trend_series, self._trend_raw = series, result
        self.tab_trend.show_result(
            (_trend.trend_breaks_fig if segmented else _trend.trend_fig)(series, result)
            if series is not None
            else None,
            verdict=(_trend.trend_breaks_verdict if segmented else _trend.trend_verdict)(
                result, self._trend_name or column
            ),
            lines=[n for n in (self._trend_note, thin) if n] + list(result.notes),
            header=list(summary.columns) if segmented else ["metric", "value"],
            rows=[list(r) for r in summary.itertuples(index=False, name=None)],
        )
        label = "Segmented trend" if segmented else "Trend analysis"
        self._finish_tab(
            self.tab_trend,
            f"{label} done.",
            "trend",
            self._trend_name,
            f"{label} finished ({self._trend_name})",
        )

    def _trend_done(self, result: Any) -> None:
        self._finish_trend(result, segmented=False)

    def _trend_breaks_done(self, result: Any) -> None:
        self._finish_trend(result, segmented=True)

    def _run_separability(self) -> None:
        if not isinstance(result := self.results.get("normalise"), pd.DataFrame):
            self.notify(
                "Run the normalisation first: the check reads its observed and normalised columns.",
                key="sep-needs-normalise",
            )
            return
        if not (met := self._met_features()):
            self.notify(
                "The check needs the meteorological covariates: tick them on the Model page and train once.",
                key="sep-needs-covariates",
            )
            return
        self.runner.submit(
            "separability check",
            separability_call,
            self._separability_done,
            self._show_error,
            result,
            self.df_prep,
            met,
            model=self.model,
            seed=self.seed_spin.value(),
        )

    def _separability_done(self, diag: Any) -> None:
        from . import uilang

        self._separability_dialog = show_text_dialog(
            self,
            "Separability check",
            "Whether the normalised series' counterfactual holds up: how much weather was removed, whether the meteorology still explains what is left, and the residual separability bounds. The warnings are normet's own thresholds.",
            separability_report(diag, uilang.language()),
            size=(720, 560),
        )

    def _show_audit_dialog(self, title: str, intro: str, text: str) -> None:
        self._audit_dialog = show_text_dialog(self, title, intro, text, size=(720, 520))

    def _run_mediation_audit(self) -> None:
        if self.df_raw is None:
            self.notify("Load a dataset first.", key="med-needs-data")
            return
        target, numeric = (
            self.target_combo.currentText(),
            [c for c in self.df_raw.columns if pd.api.types.is_numeric_dtype(self.df_raw[c])],
        )
        if (
            temp_col := next(
                (c for c in numeric if c.lower() in ("t2m", "temp", "air_temp", "temperature")),
                None,
            )
        ) is None:
            self.notify(
                "No temperature column (t2m / temp / air_temp) found in the loaded table.",
                key="med-needs-temp",
            )
            return
        disp = [
            c for c in numeric if c.lower().removesuffix("_era5") in _DISPERSION and c != target
        ]
        self.runner.submit(
            "thermal mediation audit",
            mediation_audit_call,
            self._mediation_audit_done,
            self._show_error,
            self.df_raw,
            target,
            temp_col=temp_col,
            dispersion_vars=disp or None,
            log_transform=True,
        )

    def _mediation_audit_done(self, audit: Any) -> None:
        self._show_audit_dialog(
            "Thermal mediation audit (T→E→Y)",
            "Regression Kink Design (RKD/HDD) screening the temperature response for a heating-type kink. A kink fits winter space heating, but also semi-volatile partitioning (ammonium nitrate); confirm heating with independent evidence.",
            audit.summary(),
        )

    def _run_eiv_audit(self) -> None:
        if not isinstance(result := self.results.get("normalise"), pd.DataFrame):
            self.notify(
                "Run the normalisation first: the EIV audit compares afternoon vs. nocturnal deweathered series.",
                key="eiv-needs-normalise",
            )
            return
        if (met_df := self.df_raw if self.df_raw is not None else self.df_prep) is None:
            self.notify("Load the meteorological table first.", key="eiv-needs-met")
            return
        self.runner.submit(
            "diurnal EIV audit",
            diurnal_eiv_audit_call,
            self._eiv_audit_done,
            self._show_error,
            result,
            met_df,
        )

    def _eiv_audit_done(self, audit: Any) -> None:
        self._show_audit_dialog(
            "Diurnal well-mixed layer EIV audit",
            "Contrasts afternoon convective boundary layer anchor trends (13:00–16:00 LT) against nocturnal stable boundary layer trends and stability-proxy residual leakage.",
            audit.summary(),
        )

    def _events_resolve(self) -> tuple[pd.DataFrame, str] | None:
        return self._resolve_series(self.events_series.currentText(), for_events=True)

    def _run_events(self) -> None:
        if not self._check_model() or (got := self._events_resolve()) is None:
            return
        frame, column = got
        method, choice = self.events_method.currentText(), self.events_series.currentText()
        name = (
            "long-term trend"
            if choice.startswith("long-term")
            else "emi_total"
            if choice.startswith("emission")
            else "met_total"
            if choice.startswith("meteorology")
            else S.formula(self._model_target())
        )
        k, min_len = self.events_k.value(), self.events_min_len.value()
        prev_spec = getattr(self, "_events_spec", None)
        self._events_spec = (method, k, min_len, name)
        submitted = self.runner.submit(
            f"events ({method})",
            events_call,
            self._events_done,
            self._show_error,
            frame,
            column,
            method=method,
            k=k,
            min_length=min_len,
            seed=self.seed_spin.value(),
        )
        if not submitted and prev_spec is not None:
            self._events_spec = prev_spec

    def _events_done(self, got: tuple[pd.Series, pd.DataFrame]) -> None:
        scores, events = got
        method, k, min_length, name = self._events_spec
        self.results["events"] = events
        with_clock = _events_has_clock(scores)
        header, rows = events_table(events, with_clock=with_clock)
        verdict, lines = events_verdict(
            events, scores, method=method, k=k, min_length=min_length, with_clock=with_clock
        )
        self.tab_events.show_result(
            events_figure(
                scores, events, threshold=None if method == "isolation" else k, name=name
            ),
            verdict=verdict,
            lines=lines,
            header=header,
            rows=rows,
        )
        self._finish_tab(
            self.tab_events,
            "Event search done.",
            "events",
            method,
            f"Event search finished ({method}, {len(events)} windows)",
        )

    def _run_unc(self) -> None:
        if not self._check_model():
            return
        if self._model_is_chronos():
            self.notify(
                "Not available for chronos: its zero-shot forecasts carry no model form to vary, and the attribution needs several members each fitted to the record. Train with flaml or lightgbm.",
                key="need-model",
            )
            return
        from normet import decompose_uncertainty

        backend = self.unc_backend.currentText()
        self.runner.submit(
            "uncertainty decomposition",
            decompose_uncertainty,
            self._unc_done,
            self._show_error,
            self.df_raw,
            self._model_target(),
            backend=backend,
            covariates=self.trained_features + list(TIME_VARS),
            variables_resample=self._selected_norm_vars() or None,
            model_config=self._model_config(backend),
            n_samples=self.unc_samples.value(),
            n_models=self.unc_models.value(),
            seed=self.seed_spin.value(),
            n_cores=self._n_cores(self.norm_cores),
            verbose=True,
        )

    def _unc_done(self, result: Any) -> None:
        from . import _uncertainty

        self._unc_raw = result
        self.results["uncertainty"] = result.frame()
        summary = result.summary()
        self.tab_unc.show_result(
            result.plot(),
            verdict=_uncertainty.verdict(
                result,
                f"{result.target} ({result.n_models} members x {result.n_weather_draws} met draws)",
            ),
            lines=list(result.notes),
            header=list(summary.columns),
            rows=[list(r) for r in summary.itertuples(index=False, name=None)],
        )
        self._finish_tab(
            self.tab_unc,
            "Uncertainty decomposition done.",
            "uncertainty",
            f"n_models={result.n_models}",
            f"Uncertainty decomposition finished ({result})",
        )

    def _run_rolling(self) -> None:
        if not self._check_model():
            return
        if self._model_is_chronos():
            self.notify(
                "Not available for chronos — rolling normalisation needs a fitted flaml or lightgbm model (Chronos reads the calendar off the target's own history).",
                key="need-model",
            )
            return
        from normet import rolling

        self.runner.submit(
            "rolling",
            rolling,
            self._rolling_done,
            self._show_error,
            self.df_prep,
            self.model,
            covariates=self.trained_features + list(TIME_VARS),
            variables_resample=self._selected_norm_vars() or None,
            window_days=self.roll_window.value(),
            rolling_every=self.roll_step.value(),
            n_cores=self._n_cores(self.norm_cores),
            seed=self.seed_spin.value(),
        )

    def _rolling_done(self, result: pd.DataFrame) -> None:
        from normet import window_columns

        self.results["rolling"], asked = result, self._asked()
        rolling_cols, window, step = (
            window_columns(result),
            asked["roll_window"],
            asked["roll_step"],
        )
        self.tab_roll.show_timeseries(
            lambda d: self._rolling_figure(d, rolling_cols, window, step), result
        )
        self._finish_tab(
            self.tab_roll,
            "Rolling normalisation done.",
            "rolling",
            f"{len(rolling_cols)} windows",
            f"Rolling finished ({len(rolling_cols)} windows)",
        )

    @staticmethod
    @S.styled
    def _rolling_figure(result: pd.DataFrame, rolling_cols: list[str], window: int, step: int):
        import matplotlib.pyplot as plt

        mean = result[rolling_cols].mean(axis=1, skipna=True)
        std = (
            result[rolling_cols]
            .std(axis=1, skipna=True)
            .where(result[rolling_cols].notna().sum(axis=1) >= 2)
        )
        fig, ax = plt.subplots(figsize=(8, 3))
        dense = len(result) > 1500
        if "observed" in result.columns:
            S.line(
                ax,
                result.index,
                result["observed"],
                lw=0.5 if dense else 0.9,
                alpha=0.4,
                color=S.NEUTRAL,
                label="observed",
            )
        if std.notna().any():
            S.band(
                ax,
                mean.index,
                mean - std,
                mean + std,
                color=S.MODELLED,
                label="±1 SD across overlapping windows",
            )
        S.line(
            ax,
            mean.index,
            mean.values,
            lw=0.8 if dense else 1.3,
            color=S.MODELLED,
            label="rolling mean",
        )
        ax.set_title(
            f"Rolling normalisation — mean of {len(rolling_cols)} windows ({window} d window, {step} d step)"
        )
        if isinstance(result.index, pd.DatetimeIndex):
            S.format_time_axis(ax)
        ax.margins(x=0)
        S.grid(ax)
        S.legend(ax, loc="upper right", ncols=3)
        return fig

    def _run_multiscale(self) -> None:
        if not self._check_model():
            return
        if self._model_is_chronos():
            self.notify(
                "Not available for chronos — the multi-scale decomposition runs rolling normalisations, which need a fitted flaml or lightgbm model.",
                key="need-model",
            )
            return
        if "normalise" not in self.results:
            self.notify(
                "Multi-scale decomposition needs Y_∞ from the normalisation as its full-record baseline — run Normalise, then come back here.",
                key="need-normalise",
                actions=(("Run normalisation", self._run_normalise),),
            )
            return
        from normet.gui._multiscale import compute_multiscale

        # Y_inf stands beside this model's rolling normalisations, so it has to be the same
        # estimate over the whole record: the standard engine, the same variables averaged
        # out. Any other normalisation on the tab is left alone and Y_inf made here.
        resampled, was = self._selected_norm_vars(), self._normalised_with
        same = was.get("norm_engine", "standard") == "standard" and set(
            was.get("norm_vars") or []
        ) == set(resampled)
        self.runner.submit(
            "multi-scale decomposition",
            compute_multiscale,
            self._multiscale_done,
            self._show_error,
            df_prep=self.df_prep,
            model=self.model,
            covariates=self.trained_features + list(TIME_VARS),
            variables_resample=resampled or None,
            y_inf=self.results["normalise"]["normalised"] if same else None,
            fast_days=self.ms_fast.value(),
            meso_days=self.ms_meso.value(),
            slow_days=self.ms_slow.value(),
            n_cores=self._n_cores(self.norm_cores),
            seed=self.seed_spin.value(),
        )

    def _multiscale_done(self, result: dict) -> None:
        from ._multiscale_plots import available_bands, multiscale_figure

        self._multiscale_raw = result
        target, series = (
            self._model_target(),
            {k: v for k, v in result.items() if isinstance(v, pd.Series)},
        )
        bands, lines = available_bands(result), list(result.get("notes") or [])
        if bands:
            sigmas = {k: float(result[k].std()) for k, _ in bands}
            dom = max(sigmas, key=sigmas.get)
            verdict = (
                "ok",
                f"Dominant residual timescale: {dom} (σ={sigmas[dom]:.2f}) — {dict(bands)[dom]}",
            )
        else:
            verdict = (
                "warn",
                "No band was computable — see the notes for why each scale was skipped.",
            )
        if series:
            df_s = pd.DataFrame(series)
            self.tab_multiscale.show_timeseries(
                lambda d: multiscale_figure(
                    {**result, **{k: d[k] for k in series if k in d.columns}},
                    target=target,
                    sigma_from=result,
                ),
                df_s,
                verdict=verdict,
                lines=lines,
            )
            self.results["multiscale"] = df_s
        else:
            self.tab_multiscale.show_result(
                multiscale_figure(result, target=target), verdict=verdict, lines=lines
            )
        self._finish_tab(
            self.tab_multiscale,
            "Multi-scale decomposition done.",
            "multiscale",
            f"{len(bands)}/3 bands computed",
            f"Multi-scale decomposition finished ({len(bands)}/3 bands)",
        )

    def _run_pdp(self) -> None:
        if not self._check_model():
            return
        if not (variables := _checked_items(self.pdp_vars)):
            self.notify("Tick at least one variable for the PDP.", key="need-pdp-vars")
            return
        from normet import pdp

        if self._model_is_chronos():
            if not (met_vars := [v for v in variables if v not in TIME_VARS]):
                self.notify(
                    "Chronos PDP varies meteorological covariates only — tick at least one meteorological variable.",
                    key="need-pdp-vars",
                )
                return
            self.runner.submit(
                "pdp (chronos)",
                pdp,
                self._pdp_done,
                self._show_error,
                self.df_prep,
                self.model,
                var_list=met_vars,
                grid_points=self.pdp_grid.value(),
                target="value",
                n_anchors=6,
            )
            return
        self.runner.submit(
            "pdp",
            pdp,
            self._pdp_done,
            self._show_error,
            self.df_prep,
            self.model,
            var_list=variables,
            grid_points=self.pdp_grid.value(),
        )

    def _pdp_done(self, result: pd.DataFrame) -> None:
        from normet import pdp_grid as _pdp_grid

        self.results["pdp"] = result
        target = S.formula(self._model_target())
        self.tab_pdp.show_result(
            _pdp_grid(
                result,
                ylabel=f"Partial dependence of {target}" if target else "Partial dependence",
                data=self.df_prep,
            )
        )
        self._finish_tab(
            self.tab_pdp,
            "PDP done.",
            "pdp",
            f"{result['variable'].nunique()} variables",
            "PDP finished",
        )
