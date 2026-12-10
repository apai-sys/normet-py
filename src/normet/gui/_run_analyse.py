"""Steps 2-5: the run handlers and what each result tab shows.

Each pair is one step -- submit to the runner, then render the result and log
the command.  Mixed into :class:`~.main_window.MainWindow`.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Sequence
from typing import Any

import pandas as pd
from PySide6.QtWidgets import QMainWindow, QMessageBox

from normet.agent.readings import separability_report  # noqa: F401  (re-exported)
from normet.viz import style as S

from . import _chronos
from ._constants import TIME_VARS
from ._lists import _checked_items

log = logging.getLogger(__name__)


def _long_term_columns(res: pd.DataFrame | None) -> pd.DataFrame | None:
    """Where the separated long-term component can be read from: the emission
    decomposition's table, which is the only method that separates its
    ``date_unix`` contribution next to its base (the met method splits by
    meteorology, and a chronos run makes no emission part at all)."""
    if res is None:
        return None
    if "date_unix" in res.columns and "emi_base" in res.columns:
        return res
    return None


# -- events & anomalies --------------------------------------------------------------------


def events_call(
    frame: pd.DataFrame,
    column: str,
    *,
    method: str = "iqr",
    k: float = 3.0,
    min_length: int = 1,
    seed: int = 7_654_321,
) -> tuple[pd.Series, pd.DataFrame]:
    """The run as one worker task: per-timestamp scores for the strip, and the
    flagged windows for the table.

    ``column`` is a table column or ``"long-term"``, the separated long-term
    component; the task takes the table as it stands (the command log names it
    by the expression it is kept under), so a saved session repeats the search
    exactly as it ran -- the series is built the way the trend builds it. Both
    library calls score the same series with the same seed, and every method
    here is deterministic under it, so the shaded windows on the strip and the
    rows in the table are the same stretches, hour for hour. Scoring runs
    twice (``detect_events`` scores for itself); on a long record under
    ``stl_residual`` that is a second STL, which is why this pair lives on a
    worker thread rather than in the handler.
    """
    from normet import anomaly_scores, detect_events

    from . import _trend

    series = (
        _trend.long_term_series(frame)
        if column == "long-term"
        else _trend.trend_series(frame, column)
    )
    scores = anomaly_scores(series, method=method, seed=seed)
    events = detect_events(series, method=method, k=k, min_length=min_length, seed=seed)
    return scores, events


# -- the de-weathering engines -------------------------------------------------------------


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
    """Conserved Ox–NOx de-weathering as one worker task (``normalise_ox_invariant``).

    Returns the O3 block as the ``observed`` / ``normalised`` columns the
    Normalise tab plots. A module-level call rather than a closure, so the
    command log can name it and ``Save as Script`` repeats the engine that ran
    with the settings it ran with.
    """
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
    species["observed"] = species[f"{o3_col}_observed"]
    species["normalised"] = species[f"{o3_col}_normalised"]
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
    """Regime-conditioned de-weathering as one worker task (``normalise_regime_conditioned``).

    Module-level for the same reason as :func:`normalise_ox_frame`: the command
    log records the call, not a closure the script could not repeat.
    """
    from normet import normalise_regime_conditioned

    res = normalise_regime_conditioned(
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
    )
    return res.normalised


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
) -> pd.DataFrame:
    """Double-ML de-weathering as one worker task (``dml_normalise``).

    Targets the prepared frame's ``value`` column, which is what the window's
    other steps hand the de-weathering engines.
    """
    from normet import dml_normalise

    res = dml_normalise(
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
        verbose=True,
    )
    return res.normalised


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
    met_interactions: bool = False,
) -> pd.DataFrame:
    """The separable latent world model as one worker task.

    Fits :class:`~normet.world_model.SeparableWorldModel` on *frame*, de-weathers
    it, and returns the observed/normalised/factual frame the Normalise tab
    expects. The model brings its own fit, so the trained tabular model is not
    an argument; the meteorology the tab has ticked is.
    """
    from normet.world_model import WorldModelConfig, fit_world_model

    fitted = fit_world_model(
        frame,
        [target],
        list(met_vars),
        config=WorldModelConfig(
            met_head=met_head,
            backend=model_backend,
            met_interactions=met_interactions,
            background=background,
            bg_quantile=bg_quantile,
            seed=seed,
        ),
    )
    norm = fitted.normalise(frame, n_samples=n_samples, seed=seed, method=method)
    return norm.to_normet_frame(target)


def icn_decompose_frame(
    model: Any,
    frame: pd.DataFrame,
    *,
    met_features: Sequence[str],
    groups: dict[str, list[str]] | None = None,
    attribution: str | None = None,
    return_interactions: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    """ICN group-Shapley decomposition as one worker task (``icn_decompose``).

    Returns the decomposition and, when interactions were asked for, the
    summary the Shapley tab reads. A module-level call so the command log can
    name it -- a closure left ``decompose (icn)`` out of the saved script.
    """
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
    if return_interactions:
        return res.decomposition, res.summary
    return res, None


def shapley_interactions_frame(
    frame: pd.DataFrame, model: Any, **kwargs: Any
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Second-order Shapley interactions as one worker task.

    ``kwargs`` are ``shapley_interactions``' own (``target``, ``covariates``,
    ``n_samples``, ``seed``, ``groups``); they are what the command log
    renders, so the saved script repeats the same coalition evaluation.
    """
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
    """The counterfactual separability certificate of a normalised series.

    One worker task around :func:`normet.diagnose_normalisation`: the weather
    removal fraction, the correlations that flip sign (over-correction), the
    support and extrapolation of the resampling pool, and -- when a factual
    baseline can be built, from a ``factual`` column or the fitted ``model`` --
    the residual-correction score and the interaction bounds. It is a second
    pass over the record, which is why it is a task of its own rather than part
    of every normalisation.
    """
    from normet import diagnose_normalisation

    return diagnose_normalisation(
        df_norm,
        df_met,
        met_cols=list(met_cols),
        model=model,
        seed=seed,
    )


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
    """Path-conditional deweathering as one worker task (``normalise_path_conditional``)."""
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
    frame = res.df.copy()
    frame.attrs["path_summary"] = res.summary()
    return frame


def normalise_tracer_frame(
    df: pd.DataFrame,
    target: str,
    tracer_col: str,
    *,
    bg_mode: str = "quantile",
    dispersion_vars: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Conservative co-emitted tracer-ratio deweathering (``normalise_tracer_ratio``)."""
    from normet import normalise_tracer_ratio

    bg_spec: float | str = 0.0 if bg_mode == "0.0" else bg_mode
    res = normalise_tracer_ratio(
        df,
        target=target,
        tracer_col=tracer_col,
        target_bg=bg_spec,
        tracer_bg=bg_spec,
        dispersion_vars=list(dispersion_vars) if dispersion_vars else None,
    )
    frame = res.df.copy()
    frame.attrs["tracer_summary"] = res.summary()
    return frame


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
    """Model-agnostic SIMEX EIV debiasing (``simex_deweather``)."""
    from normet import simex_deweather

    res = simex_deweather(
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
    )
    frame = res.df.copy()
    frame.attrs["simex_summary"] = res.summary()
    return frame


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
    """Zero-sonde latent BLH RTS Kalman fusion as one helper (``fuse_latent_blh``)."""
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
    """RKD/HDD thermal mediation audit as one worker task (``audit_thermal_mediation``)."""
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
    """Diurnal well-mixed layer EIV leakage audit as one worker task (``audit_diurnal_eiv``)."""
    from normet import audit_diurnal_eiv

    return audit_diurnal_eiv(
        df_norm,
        df_met,
        normalised_col=normalised_col,
        observed_col=observed_col,
    )


def jepa_events_call(
    frame: pd.DataFrame,
    target: str,
    met_cols: Sequence[str],
    *,
    k: float = 3.0,
    min_length: int = 1,
    seed: int = 7_654_321,
) -> tuple[pd.Series, pd.DataFrame]:
    """AC-JEPA episodes as one worker task: per-timestamp innovations, then the
    stretches above ``k``.

    The score is the JEPA's latent innovation -- what the meteorology patch does
    not explain -- so a stagnation window the model saw in training scores low
    while an emission burst under ordinary weather scores high. The model is
    fitted on the record as it stands, so the scores are in-sample; that is the
    reading the Events tab makes with its other methods too (STL and isolation
    forests also see the whole record), and it is why a burst that dominates
    the fit can be under-stated.
    """
    from normet.world_model import LatentJEPA, detect_jepa_events

    work = frame.copy()
    if "date" in work.columns:
        work = work.set_index(pd.to_datetime(work.pop("date")))
    work = work[[target, *[c for c in met_cols if c in work.columns]]].dropna()
    if len(work) < 30:
        raise ValueError("the record is too short for the latent model: 30 rows at least")
    model = LatentJEPA(seed=seed)
    model.fit(work, [target], list(met_cols))
    scores = model.anomaly_scores(work)
    scores.name = "score"
    events = detect_jepa_events(
        work,
        [target],
        list(met_cols),
        threshold=float(k),
        min_length=int(min_length),
        jepa=model,
    )
    return scores, events


def _event_stamp(value: Any, fmt: str) -> str:
    """An event boundary to the stamp the table shows: a timestamp from
    Python, whatever string form the bridge handed back."""
    try:
        return pd.Timestamp(value).strftime(fmt)
    except (ValueError, TypeError):
        return str(value)


def events_table(events: pd.DataFrame, *, with_clock: bool) -> tuple[list[str], list[list[str]]]:
    """The event windows as the Events tab's table. *with_clock* puts the
    hour on the stamps: an hourly record's windows are hours, and day-only
    stamps would show two events on one day as if they were one."""
    fmt = "%Y-%m-%d %H:%M" if with_clock else "%Y-%m-%d"
    header = ["Start", "End", "Steps", "Max score", "Mean score"]
    rows: list[list[str]] = []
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
    return header, rows


def _events_has_clock(scores: pd.Series) -> bool:
    """True when the record steps are finer than a day: its event windows
    are hours, and day-only stamps would draw two events on one day as
    though they were one."""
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
    """The Events tab's verdict and its note lines.

    An event is not an error — a record with nothing anomalous at k=3 is a
    fine answer, and one with events says no more than *look here* — so the
    verdict counts what was flagged rather than scolding it. The note lines
    carry the run's settings and the largest window, the two things a reader
    of the table asks first.
    """
    t = 0.0 if method == "isolation" else float(k)
    fmt = "%Y-%m-%d %H:%M" if with_clock else "%Y-%m-%d"
    steps = int(events["n"].sum()) if len(events) else 0
    pct = 100.0 * steps / max(len(scores), 1)
    # One sentence, plain counts: the zh catalogue keys these strings by their
    # shape with the numbers lifted out, so no plural branches and no
    # thousands separators.
    lines = [f"Method {method}, threshold {t:g}, windows of at least {min_length} steps."]
    if len(events) == 0:
        return (
            (
                "ok",
                f"No events: no stretch of the {len(scores)}-step record crosses "
                f"the threshold {t:g} for {min_length} running steps.",
            ),
            lines,
        )
    top = events.iloc[0]
    lines.append(
        f"The largest window: {_event_stamp(top['start'], fmt)} to "
        f"{_event_stamp(top['end'], fmt)}, {int(top['n'])} steps, "
        f"max score {float(top['max_score']):.2f}."
    )
    return (
        (
            "warn",
            f"Event windows flagged: {len(events)} ({pct:.1f}% of the record) — "
            "check the table against the shaded strip.",
        ),
        lines,
    )


def events_figure(
    scores: pd.Series, events: pd.DataFrame, *, threshold: float | None, name: str
) -> Any:
    """The score strip: every timestamp's anomaly score with each flagged
    window shaded, so a table row is visible as the bump that made it. The
    threshold is drawn where one applies — isolation scores against the
    forest's own boundary and says so by leaving the line out — and the
    shading is then simply where the curve crosses it."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.plot(scores.index, scores.to_numpy(dtype=float), color=S.COMPONENT, lw=0.8)
    if threshold is not None:
        ax.axhline(threshold, color=S.INK, lw=0.8, ls=(0, (4, 3)), label=f"threshold {threshold:g}")
    for ev in events.to_dict("records"):
        ax.axvspan(ev["start"], ev["end"], color=S.MODELLED, alpha=0.15, lw=0)
    ax.set_ylabel("Anomaly score")
    ax.set_title(f"Anomaly scores — {name}")
    S.grid(ax, axis="y")
    if threshold is not None:
        S.legend(ax, loc="upper right")
    return fig


class AnalyseRunMixin(QMainWindow):
    def _run_normalise(self) -> None:
        engine = self.norm_engine.currentText()
        if engine == "tracer_ratio":
            if self.df_raw is None:
                self.notify("Load a dataset first.", key="need-data-tracer")
                return
            target = self.target_combo.currentText()
            tracer_col = self.tracer_col_combo.currentText()
            if not tracer_col or tracer_col == target:
                self.notify(
                    "Choose a conservative tracer column distinct from the target.",
                    key="tracer-needs-distinct",
                )
                return
            met_covs = [
                f
                for f in (self.trained_features or self._selected_features())
                if f not in TIME_VARS and f != tracer_col
            ]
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
            return

        if engine == "simex_eiv":
            if self.df_raw is None:
                self.notify("Load a dataset first.", key="need-data-simex")
                return
            target = self.target_combo.currentText()
            noisy_var = self.simex_var_combo.currentText()
            met_covs = [
                f
                for f in (self.trained_features or self._selected_features())
                if f not in TIME_VARS
            ]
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
            return

        if engine == "path_conditional":
            if self.df_raw is None:
                self.notify("Load a dataset first.", key="need-data-path")
                return
            target = self.target_combo.currentText()
            thermal = [c for c in _checked_items(self.path_thermal_vars) if c != target]
            if not thermal:
                self.notify(
                    "Tick at least one bidirectional thermal variable under Normalise → path_conditional.",
                    key="path-needs-thermal",
                )
                return
            selected = self._selected_norm_vars() or [
                f
                for f in (self.trained_features or self._selected_features())
                if f not in TIME_VARS
            ]
            disp = [c for c in selected if c not in TIME_VARS and c not in thermal and c != target]
            if not disp:
                self.notify(
                    "Need at least one pure dispersion variable distinct from Thermal vars.",
                    key="path-needs-disp",
                )
                return
            k_val = int(self.path_k_spin.value()) or None
            backend = "lightgbm" if self._is_chronos() else self.backend_combo.currentText()
            decouple = self.path_decouple_chk.isChecked()
            base_raw = float(self.path_heating_base_spin.value())
            heating_base = None if base_raw <= -49.9 else base_raw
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
                backend=backend,
                conditional_k=k_val,
                n_samples=self.norm_samples.value(),
                log_transform=self.path_log_chk.isChecked(),
                decouple_direct_thermal=decouple,
                heating_base_c=heating_base,
                n_cores=self._n_cores(self.norm_cores),
                seed=self.seed_spin.value(),
            )
            return

        if not self._check_model():
            return
        resample_vars = self._selected_norm_vars()
        if not resample_vars:
            self.notify(
                "Tick at least one variable to resample under Normalise (usually the meteorological ones).",
                key="need-resample-vars",
            )
            return
        if engine in ("ox_invariant", "regime_conditioned") and self._is_chronos():
            self.notify(
                "The chemistry engines build an AutoML model; choose flaml or lightgbm.",
                key="chem-needs-automl",
            )
            return
        if engine == "world_model":
            # The separable latent model brings its own fit: the trained model is
            # not used, only the covariates ticked for it. Its output is one
            # <species>_observed/_normalised block, renamed to the
            # observed/normalised frame the Normalise tab expects.
            target = self.target_combo.currentText()
            met_covariates = [f for f in self.trained_features if f not in TIME_VARS]
            if not met_covariates:
                self.notify(
                    "The world-model engine needs the meteorological covariates: tick them "
                    "on the Model page (and train once, so the window knows them).",
                    key="wm-needs-covariates",
                )
                return

            wm_bg_raw = self.wm_bg_combo.currentText() if hasattr(self, "wm_bg_combo") else "none"
            wm_bg = None if wm_bg_raw == "none" else wm_bg_raw
            self.runner.submit(
                "normalise (world model)",
                world_model_frame,
                self._normalise_done,
                self._show_error,
                self.df_raw,
                target,
                met_covariates,
                background=wm_bg,
                n_samples=self.norm_samples.value(),
                seed=self.seed_spin.value(),
                method=self.norm_method.currentText(),
            )
            return

        if self._is_chronos():
            met_vars = [v for v in resample_vars if v not in TIME_VARS]
            method = (
                self.chronos_norm_method.currentText()
                if hasattr(self, "chronos_norm_method")
                else "deweather"
            )
            if method == "icn":
                estimate = (
                    self.chronos_norm_estimate.currentText()
                    if hasattr(self, "chronos_norm_estimate")
                    else "level"
                )
                log_tf = bool(
                    hasattr(self, "chronos_norm_log") and self.chronos_norm_log.isChecked()
                )
                pairing = (
                    self.chronos_norm_pairing.currentText()
                    if hasattr(self, "chronos_norm_pairing")
                    else "auto"
                )
                point = (
                    self.chronos_norm_point.currentText()
                    if hasattr(self, "chronos_norm_point")
                    else "median"
                )
                debias = bool(
                    hasattr(self, "chronos_norm_debias") and self.chronos_norm_debias.isChecked()
                )
                bank = (
                    self.chronos_norm_bank.text().strip()
                    if hasattr(self, "chronos_norm_bank")
                    else ""
                )
                use_bank = bool(bank) and getattr(self, "_icn_bank_load", False)
                self.runner.submit(
                    f"ICN-v1 ({estimate}, chronos)",
                    _chronos.deweather,
                    self._normalise_done,
                    self._show_error,
                    self.model,
                    self.df_prep,
                    met_vars,
                    self.norm_quantiles.isChecked(),
                    self.norm_samples.value(),
                    method="icn",
                    estimate=estimate,
                    log_transform=log_tf,
                    surprise_tau=float(self.chronos_norm_surprise.value()),
                    save_bank=None if use_bank else (bank or None),
                    bank_path=bank if use_bank else None,
                    paired_mode=pairing,
                    point_estimate=point,
                    debias=debias,
                )
                self._icn_bank_load = False
            else:
                self.runner.submit(
                    "de-weather (chronos)",
                    _chronos.deweather,
                    self._normalise_done,
                    self._show_error,
                    self.model,
                    self.df_prep,
                    met_vars,
                    self.norm_quantiles.isChecked(),
                    self.norm_samples.value(),
                )
            return

        from normet import normalise

        quantiles = (0.05, 0.25, 0.75, 0.95) if self.norm_quantiles.isChecked() else None
        control_vars = self.norm_control_vars.isChecked()
        block_mode = self.norm_block_mode.currentText()
        block_hours = int(self.norm_block_hours.value()) or None
        if block_mode == "markov" and (block_hours is None or block_hours <= 1):
            self.notify(
                "Markov block resampling needs a Block hours value above 1.",
                key="markov-needs-block-hours",
            )
            return
        covariates = self.trained_features + list(TIME_VARS)
        met_covariates = [f for f in self.trained_features if f not in TIME_VARS]
        backend = self.backend_combo.currentText()
        if engine == "ox_invariant":
            o3_col = self.ox_o3_combo.currentText()
            no2_col = self.ox_no2_combo.currentText()
            # "(none)" is the explicit "no NO leg" choice; the old fallback
            # passed whatever column the combo happened to select.
            no_text = self.ox_no_combo.currentText()
            no_col = None if no_text in ("", "(none)") else no_text
            unit = self.ox_unit_combo.currentText()

            self.runner.submit(
                "normalise (Ox-NOx)",
                normalise_ox_frame,
                self._normalise_done,
                self._show_error,
                self.df_raw,
                o3_col=o3_col,
                no2_col=no2_col,
                no_col=no_col,
                covariates=met_covariates,
                variables_resample=resample_vars,
                unit=unit,
                method="dml",
                backend=backend,
                cutoff_days=float(self.norm_dml_cutoff.value()),
                n_splits=int(self.norm_dml_splits.value()),
                n_samples=self.norm_samples.value(),
                n_cores=self._n_cores(self.norm_cores),
                seed=self.seed_spin.value(),
            )
            return
        if engine == "regime_conditioned":
            precursors = _checked_items(self.regime_precursors)
            if not precursors:
                self.notify(
                    "Tick at least one precursor under Normalise → Engine regime_conditioned.",
                    key="regime-needs-precursors",
                )
                return
            target = self.target_combo.currentText()

            self.runner.submit(
                "normalise (regime)",
                normalise_regime_frame,
                self._normalise_done,
                self._show_error,
                self.df_raw,
                target,
                precursors,
                covariates=met_covariates,
                variables_resample=resample_vars,
                method="dml",
                backend=backend,
                cutoff_days=float(self.norm_dml_cutoff.value()),
                n_splits=int(self.norm_dml_splits.value()),
                n_samples=self.norm_samples.value(),
                n_cores=self._n_cores(self.norm_cores),
                seed=self.seed_spin.value(),
            )
            return
        if engine == "dml":
            self.runner.submit(
                "normalise (dml)",
                dml_normalise_frame,
                self._normalise_done,
                self._show_error,
                self.df_prep,
                covariates=covariates,
                variables_resample=resample_vars,
                backend=backend,
                cutoff_days=float(self.norm_dml_cutoff.value()),
                n_splits=int(self.norm_dml_splits.value()),
                n_samples=self.norm_samples.value(),
                n_cores=self._n_cores(self.norm_cores),
                seed=self.seed_spin.value(),
                return_quantiles=quantiles,
                control_variates=control_vars,
                block_mode=block_mode,
                block_hours=block_hours,
                method=self.norm_method.currentText(),
                n_strata=int(self.norm_strata.value()),
            )
            return
        self.runner.submit(
            "normalise",
            normalise,
            self._normalise_done,
            self._show_error,
            self.df_prep,
            self.model,
            covariates=covariates,
            variables_resample=resample_vars,
            n_samples=self.norm_samples.value(),
            n_cores=self._n_cores(self.norm_cores),
            seed=self.seed_spin.value(),
            return_quantiles=quantiles,
            control_variates=control_vars,
            block_mode=block_mode,
            block_hours=block_hours,
            verbose=True,
            method=self.norm_method.currentText(),
            n_strata=int(self.norm_strata.value()),
        )

    def _normalise_done(self, result: pd.DataFrame) -> None:
        self.results["normalise"] = result
        from normet import normalise_plot

        qcols = sorted(c for c in result.columns if c.startswith("q") and c[1:].isdigit())
        target = self.target_combo.currentText()
        # Legacy deweather() seeds the first context_length rows with observed
        # values because it lacks earlier context; ICN-v1 uses bidirectional
        # context instead, so it does not truncate the leading block.
        is_icn = (
            self._is_chronos()
            and hasattr(self, "chronos_norm_method")
            and self.chronos_norm_method.currentText() == "icn"
        )
        seeded = (
            min(int(self.model.context_length), len(result))
            if (self._is_chronos() and not is_icn)
            else 0
        )
        projected = result.iloc[seeded:]

        from normet.viz.plotting import profile_axes, usable_cycles

        # The cycles beneath the series: observed and normalised averaged by the hour of
        # the day, the day of the week and the month -- what the weather moved and what
        # it did not. From the record as it is, whatever resolution the series is shown at.
        cycles = usable_cycles(projected.index) if len(projected) > 2 else []

        def render(d: pd.DataFrame):
            import matplotlib.pyplot as plt

            fig = plt.figure(figsize=(8, 4.8 if cycles else 3), layout="constrained")
            gs = fig.add_gridspec(
                2 if cycles else 1,
                max(1, len(cycles)),
                height_ratios=[1.5, 1] if cycles else None,
            )
            ax = fig.add_subplot(gs[0, :])
            normalise_plot(
                d,
                ci_low=qcols[0] if len(qcols) >= 2 else None,
                ci_high=qcols[-1] if len(qcols) >= 2 else None,
                ylabel=S.formula(target),
                title=f"Meteorologically normalised {S.formula(target)}",
                ax=ax,
            )
            for j, cycle in enumerate(cycles):
                axc = fig.add_subplot(gs[1, j])
                profile_axes(axc, projected["observed"], cycle, color=S.OBSERVED, label="Observed")
                profile_axes(
                    axc,
                    projected["normalised"],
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

        n_rv = len(self._selected_norm_vars())
        lines = []
        if len(projected):
            delta = projected["normalised"].mean() - projected["observed"].mean()
            lines.append(
                f"{len(result):,} timestamps, {self.norm_samples.value()} Monte-Carlo samples, "
                f"{n_rv} resampled variables   |   mean(normalised − observed) = {delta:+.2f}"
            )
        else:
            lines.append(
                f"{len(result):,} timestamps, {self.norm_samples.value()} Monte-Carlo samples, "
                f"{n_rv} resampled variables"
            )
        if seeded:
            pct = 100.0 * seeded / len(result)
            lines.append(
                f"⚠ The first {seeded:,} rows ({pct:.0f}% of the record) are seeded with the "
                f"observed values — Chronos needs that much history before it can project, "
                f"so the curves coincide there by construction."
                + (
                    f" The mean above is over the remaining {len(projected):,} rows."
                    if len(projected)
                    else " Nothing was projected: load a record longer than "
                    f"{self.model.context_length:,} rows."
                )
            )
        self.tab_norm.show_timeseries(render, result, lines=lines)
        self._sync_enabled()
        self.tabs.setCurrentWidget(self.tab_norm)
        self.statusBar().showMessage(
            "Normalisation done — the meteorologically normalised series is on the Normalise tab."
        )
        self._log_history("normalise", f"n_samples={self.norm_samples.value()}")
        log.info("Normalisation finished (%d rows)", len(result))

    def _run_decompose(self) -> None:
        if not self._check_model():
            return
        from normet import decompose

        self._interaction_summary = None
        method = self.decom_method.currentText()
        options: dict[str, object] = {}
        met = [f for f in self.trained_features if f not in TIME_VARS]
        if method == "meteorology" or self.decom_engine.currentText() == "icn":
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
        if self.decom_engine.currentText() == "icn":
            if not self._is_chronos():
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
        if interactions and not self._is_chronos() and method == "meteorology":
            interaction_options = {
                key: value for key, value in options.items() if key != "attribution"
            }

            self.runner.submit(
                "decompose (shapley interactions)",
                shapley_interactions_frame,
                self._decompose_with_summary,
                self._show_error,
                self.df_prep,
                self.model,
                target="value",
                covariates=self.trained_features + list(TIME_VARS),
                n_samples=self.decom_samples.value(),
                seed=self.seed_spin.value(),
                **interaction_options,
            )
            return
        if self._is_chronos():
            # The zero-shot path: each coalition is a de-weathering of the
            # estimator's own, over the meteorology it was loaded with.
            options.update(target="value", backend=_chronos.BACKEND)
            covariates = met
        else:
            covariates = self.trained_features + list(TIME_VARS)
        self.runner.submit(
            f"decompose ({method})",
            decompose,
            self._decompose_done,
            self._show_error,
            self.df_prep,
            self.model,
            method=method,
            covariates=covariates,
            n_samples=self.decom_samples.value(),
            seed=self.seed_spin.value(),
            **options,
        )

    def _decompose_with_summary(self, result: tuple[pd.DataFrame, dict[str, Any] | None]) -> None:
        """A decomposition task that also returned its interaction summary."""
        frame, summary = result
        self._interaction_summary = summary
        self._decompose_done(frame)

    def _decompose_done(self, result: pd.DataFrame) -> None:
        self.results["decompose"] = result
        method = "meteorology" if "met_total" in result.columns else "emission"
        target = self.target_combo.currentText()

        from . import _decomp_plots as DP

        try:
            if method == "emission":
                # Its cycles from the record as it is, whatever resolution is shown.
                render = functools.partial(DP.emission_figure, target=target, cycles_from=result)
                d = DP.indexed_result(result)
                comps = [(c, lbl) for c, lbl in DP.EMI_COMPONENTS if c in d.columns]
                dominant = max(comps, key=lambda cl: d[cl[0]].std())[1] if comps else "n/a"
                lines = [
                    f"emi_total = emi_base + {' + '.join(c for c, _ in comps)} — "
                    f"largest time-scale: {dominant}."
                ]
            else:
                render = functools.partial(DP.meteorology_figure, target=target, cycles_from=result)
                d = DP.indexed_result(result)
                contribs = DP.met_contribution_columns(d)
                dominant = max(contribs, key=lambda c: d[c].std()) if contribs else "n/a"
                what = "groups" if self.decom_groups.text().strip() else "meteorological variables"
                how = self.decom_attribution.currentText()
                if how == "auto":
                    how = "shapley" if self.decom_groups.text().strip() else "sequential"
                lines = [
                    f"met_total = observed − normalised, split across {len(contribs)} "
                    f"{what} ({how} attribution) — strongest: {dominant}."
                ]
            summary = getattr(self, "_interaction_summary", None)
            if summary is not None and len(summary) and "mean_abs" in summary.columns:
                top = summary.sort_values("mean_abs", ascending=False).head(3)
                parts = [f"{row.term} ({row.mean:+.2f})" for row in top.itertuples()]
                lines.append("Pairwise interactions, largest |mean|: " + ", ".join(parts))
            # Each method's last result from this model, a Method selector to switch.
            if self._decom_model is not self.model:
                self._decom_views, self._decom_model = {}, self.model
            self._decom_views[method] = (render, result, {"lines": lines})
            self.tab_decom.show_views(self._decom_views, method)
        except Exception:
            log.exception("Decomposition figure failed; falling back to a line plot")
            import matplotlib.pyplot as plt

            plot_df = result.set_index("date") if "date" in result.columns else result
            fig, ax = plt.subplots(figsize=(8, 3))
            for column in plot_df.columns:
                if pd.api.types.is_numeric_dtype(plot_df[column]):
                    S.line(ax, plot_df.index, plot_df[column], lw=0.7, label=column)
            if isinstance(plot_df.index, pd.DatetimeIndex):
                S.format_time_axis(ax)
            ax.margins(x=0)
            S.grid(ax)
            S.legend(ax, loc="upper right", ncols=3)
            self.tab_decom.show_result(fig)

        self.tabs.setCurrentWidget(self.tab_decom)
        self.statusBar().showMessage("Decomposition done.")
        self._log_history("decompose", method)
        log.info("Decomposition finished")
        # The question a decomposition invites next: does its series trend? The box's
        # tick says so; the runner's own finished slot starts it, because this one
        # ends before the runner knows it is free.
        self._trend_wanted = (
            self.trend_after.isChecked() and method == "emission" and "emi_total" in result.columns
        )
        if getattr(self, "_restoring", False):
            self._trend_wanted = False

    def _trend_resolve(self) -> tuple[pd.DataFrame, str, str, int | None, str] | None:
        """The box's choice as a testable series: its table, the column, a name and
        the seasonal period (the auto's, spoken when it fell back to the
        classical). The column is ``"long-term"`` where the box points at the
        separated long-term component (a sum of the decomposition's columns,
        not one of them). Nothing the window can hold gives None; its why is
        said on screen."""
        target = self.target_combo.currentText()
        choice = self.trend_series.currentText()
        frame, column = self.df_prep, target
        if (
            choice.startswith("observed")
            and isinstance(frame, pd.DataFrame)
            and "value" in frame.columns
        ):
            # DataFrame the model was trained on has the target renamed to "value".
            column = "value"
        if choice.startswith("long-term"):
            res = self.results.get("decompose")
            long = _long_term_columns(res)
            if res is None or long is None:
                self.notify(
                    "The long-term trend needs the emission decomposition that "
                    "separated it (its Trend (long-term) panel) -- run the "
                    "emission decomposition first, or choose another series.",
                    key="need-decompose",
                )
                return None
            frame, column = res, "long-term"
        elif not choice.startswith("observed"):
            res = self.results.get("decompose")
            if res is None:
                self.notify(
                    "Run the decomposition first: the trend is tested on its series.",
                    key="need-decompose",
                )
                return None
            column = "emi_total" if choice.startswith("emission") else "met_total"
            if column not in res.columns:
                self.notify(
                    f"The decomposition has no {column!r} in it: the emission "
                    "part needs the emission method (on chronos, a flaml or "
                    "lightgbm model), the weather part the meteorology one.",
                    key="need-decompose",
                )
                return None
            frame = res
        if not isinstance(frame, pd.DataFrame) or (
            column != "long-term" and column not in frame.columns
        ):
            self.notify(
                f"The table the window holds has no {column!r}: train again, or "
                "test the decomposition's series.",
                key="need-model",
            )
            return None
        if column == "long-term":
            if frame["date_unix"].notna().sum() < 15:
                self.notify(
                    "Fewer than 15 values in the series: the trend analysis needs more.",
                    key="need-trend",
                )
                return None
        elif frame.dropna(subset=[column]).shape[0] < 15:
            self.notify(
                "Fewer than 15 values in the series: the trend analysis needs more.",
                key="need-trend",
            )
            return None
        name = (
            f"{target} (observed)"
            if choice.startswith("observed")
            else f"{target} — long-term trend (separated)"
            if column == "long-term"
            else f"{target} — emission part"
            if column == "emi_total"
            else f"{target} — weather part"
        )
        segment = self.tre_segments.value()
        if segment > 1:
            name += f", {segment} segments"
        period, note = None, ""
        choice_seasonal = self.tre_seasonal.currentText()
        if choice_seasonal == "auto":
            from . import _trend

            index = _trend._datetime_index(frame)
            if index is not None:
                n = int(
                    frame["date_unix"].notna().sum()
                    if column == "long-term"
                    else frame[column].notna().sum()
                )
                period, note = _trend.auto_seasonal(index, n)
        elif choice_seasonal != "none":
            period = int(choice_seasonal)
        return frame, column, name, period, note

    def _run_trend(self) -> None:
        if not self._check_model():
            return
        got = self._trend_resolve()
        if got is None:
            return
        frame, column, name, period, note = got
        from . import _trend

        self._trend_note = note
        self._trend_name = name
        self._trend_table = (frame, column)
        self._trend_segmented = self.tre_segments.value() > 1
        if self._trend_segmented:
            ok = self.runner.submit(
                "trend (segmented)",
                _trend.trend_breaks_call,
                self._trend_breaks_done,
                self._show_error,
                frame,
                column,
                series_name=name,
                max_segments=self.tre_segments.value(),
                n_bootstrap=self.tre_n_bootstrap.value(),
                seed=self.seed_spin.value(),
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
                aggregate=self.tre_aggregate.currentText(),
                block_length=self.tre_block.value() or None,
                bootstrap_scheme=self.tre_bootstrap.currentText(),
                replicate_estimator=self.tre_estimator.currentText(),
            )
        if not ok:
            self._trend_note = ""

    def _trend_done(self, result: pd.DataFrame) -> None:
        from . import _trend

        self._trend_wanted = False
        self.results["trend"] = result.summary()  # the Trend tab's light, export and session
        summary = result.summary()
        frame, column = self._trend_table or (None, "")
        try:
            series = _trend.trend_series(frame, column) if frame is not None else None
        except ValueError:
            series = None
        self._trend_series = series
        self._trend_raw = result
        verdict = _trend.trend_verdict(result, self._trend_name or column)
        lines = ([self._trend_note] if self._trend_note else []) + list(result.notes)
        rows = [list(r) for r in summary.itertuples(index=False, name=None)]
        self.tab_trend.show_result(
            _trend.trend_fig(series, result) if series is not None else None,
            verdict=verdict,
            lines=lines,
            header=["metric", "value"],
            rows=rows,
        )
        self.tabs.setCurrentWidget(self.tab_trend)
        self.statusBar().showMessage("Trend analysis done.")
        self._log_history("trend", self._trend_name)
        log.info("Trend analysis finished (%s)", self._trend_name)

    def _trend_breaks_done(self, result: Any) -> None:
        from . import _trend

        self._trend_wanted = False
        self.results["trend"] = result.summary()  # the Trend tab's light, export and session
        summary = result.summary()
        frame, column = self._trend_table or (None, "")
        if frame is None:
            series = None
        else:
            try:
                series = (
                    _trend.long_term_series(frame)
                    if column == "long-term"
                    else _trend.trend_series(frame, column)
                )
            except ValueError:
                series = None
        self._trend_series = series
        self._trend_raw = result
        verdict = _trend.trend_breaks_verdict(result, self._trend_name or column)
        lines = ([self._trend_note] if self._trend_note else []) + list(result.notes)
        rows = [list(r) for r in summary.itertuples(index=False, name=None)]
        self.tab_trend.show_result(
            _trend.trend_breaks_fig(series, result) if series is not None else None,
            verdict=verdict,
            lines=lines,
            header=list(summary.columns),
            rows=rows,
        )
        self.tabs.setCurrentWidget(self.tab_trend)
        self.statusBar().showMessage("Segmented trend done.")
        self._log_history("trend", self._trend_name)
        log.info("Segmented trend finished (%s)", self._trend_name)

    def _events_resolve(self) -> tuple[pd.DataFrame, str] | None:
        """The events box's series choice as the table and column to score:
        the trend box's four choices read against what the window holds.
        None, said on screen, when the choice points at nothing the window
        has; the score itself needs what the trend analysis needs. The task is
        given the table and column, not the built series, so the command log
        can name the table and a saved session repeats the search."""
        from . import _trend

        choice = self.events_series.currentText()
        if choice.startswith("observed"):
            frame = self.df_prep
            column = (
                "value"
                if isinstance(frame, pd.DataFrame) and "value" in frame.columns
                else self.target_combo.currentText()
            )
        elif choice.startswith("long-term"):
            res = self.results.get("decompose")
            if res is None or _long_term_columns(res) is None:
                self.notify(
                    "The long-term trend needs the emission decomposition that "
                    "separated it -- run the emission decomposition first, or "
                    "choose another series.",
                    key="need-decompose",
                )
                return None
            frame, column = res, "long-term"
        else:
            res = self.results.get("decompose")
            if res is None:
                self.notify(
                    "Run the decomposition first: events are flagged on its series.",
                    key="need-decompose",
                )
                return None
            column = "emi_total" if choice.startswith("emission") else "met_total"
            if column not in res.columns:
                self.notify(
                    f"The decomposition has no {column!r} in it: the emission "
                    "part needs the emission method, the weather part the "
                    "meteorology one.",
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
                "score the observed target.",
                key="need-model",
            )
            return None
        if int(series.notna().sum()) < 15:
            self.notify(
                "Fewer than 15 values in the series: the event search needs more.",
                key="need-events",
            )
            return None
        return frame, column

    def _run_separability(self) -> None:
        """File → Check separability: can the normalised series' counterfactual be trusted?"""
        result = self.results.get("normalise")
        if result is None or not isinstance(result, pd.DataFrame):
            self.notify(
                "Run the normalisation first: the check reads its observed and normalised columns.",
                key="sep-needs-normalise",
            )
            return
        met = [f for f in self.trained_features if f not in TIME_VARS]
        if not met:
            self.notify(
                "The check needs the meteorological covariates: tick them on the Model "
                "page and train once.",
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
        """The certificate, as text, in a dialog the analyst can copy from."""
        from PySide6.QtWidgets import (
            QApplication,
            QDialog,
            QDialogButtonBox,
            QLabel,
            QPlainTextEdit,
            QVBoxLayout,
        )

        from . import uilang

        text = separability_report(diag, uilang.language())
        dlg = QDialog(self)
        dlg.setWindowTitle("Separability check")
        dlg.resize(720, 560)
        lay = QVBoxLayout(dlg)
        note = QLabel(
            "Whether the normalised series' counterfactual holds up: how much weather was "
            "removed, whether the meteorology still explains what is left, and the residual "
            "separability bounds. The warnings are normet's own thresholds."
        )
        note.setWordWrap(True)
        lay.addWidget(note)
        view = QPlainTextEdit(text)
        view.setReadOnly(True)
        view.setProperty("normetKeepText", True)
        lay.addWidget(view)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        copy = buttons.addButton("Copy", QDialogButtonBox.ButtonRole.ActionRole)
        copy.clicked.connect(lambda: QApplication.clipboard().setText(text))
        buttons.rejected.connect(dlg.reject)
        lay.addWidget(buttons)
        self._separability_dialog = dlg
        dlg.open()

    def _show_audit_dialog(self, title: str, intro: str, text: str) -> None:
        from PySide6.QtWidgets import (
            QApplication,
            QDialog,
            QDialogButtonBox,
            QLabel,
            QPlainTextEdit,
            QVBoxLayout,
        )

        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.resize(720, 520)
        lay = QVBoxLayout(dlg)
        note = QLabel(intro)
        note.setWordWrap(True)
        lay.addWidget(note)
        view = QPlainTextEdit(text)
        view.setReadOnly(True)
        view.setProperty("normetKeepText", True)
        lay.addWidget(view)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        copy = buttons.addButton("Copy", QDialogButtonBox.ButtonRole.ActionRole)
        copy.clicked.connect(lambda: QApplication.clipboard().setText(text))
        buttons.rejected.connect(dlg.reject)
        lay.addWidget(buttons)
        self._audit_dialog = dlg
        dlg.open()

    def _run_mediation_audit(self) -> None:
        """File → Check thermal mediation (T→E→Y): RKD/HDD audit for over-adjustment risk."""
        if self.df_raw is None:
            self.notify("Load a dataset first.", key="med-needs-data")
            return
        target = self.target_combo.currentText()
        numeric = [c for c in self.df_raw.columns if pd.api.types.is_numeric_dtype(self.df_raw[c])]
        temp_col = next(
            (c for c in numeric if c.lower() in ("t2m", "temp", "air_temp", "temperature")), None
        )
        if temp_col is None:
            self.notify(
                "No temperature column (t2m / temp / air_temp) found in the loaded table.",
                key="med-needs-temp",
            )
            return
        disp = [
            c
            for c in numeric
            if c.lower() in ("ws", "wd", "blh", "tp", "ventilation_coef", "u_wind", "v_wind")
            and c != target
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
            "Regression Kink Design (RKD/HDD) separating non-smooth temperature-driven emissions "
            "(e.g. winter space heating) from smooth physical/chemical temperature effects.",
            audit.summary(),
        )

    def _run_eiv_audit(self) -> None:
        """File → Check EIV / nocturnal BLH: diurnal well-mixed layer leakage audit."""
        result = self.results.get("normalise")
        if result is None or not isinstance(result, pd.DataFrame):
            self.notify(
                "Run the normalisation first: the EIV audit compares afternoon vs. nocturnal "
                "deweathered series.",
                key="eiv-needs-normalise",
            )
            return
        met_df = self.df_raw if self.df_raw is not None else self.df_prep
        if met_df is None:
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
            "Contrasts afternoon convective boundary layer anchor trends (13:00–16:00 LT) "
            "against nocturnal stable boundary layer trends and stability-proxy residual leakage.",
            audit.summary(),
        )

    def _run_events(self) -> None:
        """Flag the record's event windows on a worker: score every
        timestamp, then the consecutive stretches above the threshold
        (``normet.detect_events``). IsolationForest and STL each cost a
        fit over the record, which is not the GUI thread's to spend."""
        if not self._check_model():
            return
        got = self._events_resolve()
        if got is None:
            return
        frame, column = got
        method = self.events_method.currentText()
        name = S.formula(self.target_combo.currentText())
        choice = self.events_series.currentText()
        if choice.startswith("long-term"):
            name = "long-term trend"
        elif choice.startswith("emission"):
            name = "emi_total"
        elif choice.startswith("meteorology"):
            name = "met_total"
        # Spoken at submit, like the trend's note: the panel's combos stay
        # live while the task runs, and the result must say what was asked.
        self._events_spec = (method, self.events_k.value(), self.events_min_len.value(), name)
        if method == "jepa":
            met_cols = [f for f in self.trained_features if f not in TIME_VARS]
            if not met_cols:
                self.notify(
                    "The latent (JEPA) method needs the meteorological covariates: tick "
                    "them on the Model page and train once.",
                    key="jepa-needs-covariates",
                )
                return
            self.runner.submit(
                "events (jepa)",
                jepa_events_call,
                self._events_done,
                self._show_error,
                self.df_prep,
                self.target_combo.currentText(),
                met_cols,
                k=self.events_k.value(),
                min_length=self.events_min_len.value(),
                seed=self.seed_spin.value(),
            )
            return
        self.runner.submit(
            f"events ({method})",
            events_call,
            self._events_done,
            self._show_error,
            frame,
            column,
            method=method,
            k=self.events_k.value(),
            min_length=self.events_min_len.value(),
            seed=self.seed_spin.value(),
        )

    def _events_done(self, got: tuple[pd.Series, pd.DataFrame]) -> None:
        """The Events tab: the score strip with the flagged windows shaded,
        the event table above it, and a verdict that counts what was
        flagged."""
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
        self.tabs.setCurrentWidget(self.tab_events)
        self.statusBar().showMessage("Event search done.")
        self._log_history("events", method)
        log.info("Event search finished (%s, %d windows)", method, len(events))

    def _run_unc(self) -> None:
        if not self._check_model():
            return
        if self._is_chronos():
            self.notify(
                "Not available for chronos: its zero-shot forecasts carry no "
                "model form to vary, and the attribution needs several members "
                "each fitted to the record. Train with flaml or lightgbm.",
                key="need-model",
            )
            return
        from normet import decompose_uncertainty

        variables_resample = self._selected_norm_vars() or None
        cfg = self._model_config(self.unc_backend.currentText())
        self.runner.submit(
            "uncertainty decomposition",
            decompose_uncertainty,
            self._unc_done,
            self._show_error,
            self.df_raw,
            self.target_combo.currentText(),
            backend=self.unc_backend.currentText(),
            covariates=self.trained_features + list(TIME_VARS),
            variables_resample=variables_resample,
            model_config=cfg,
            n_samples=self.unc_samples.value(),
            n_models=self.unc_models.value(),
            seed=self.seed_spin.value(),
            n_cores=self._n_cores(self.norm_cores),
            verbose=True,
        )

    def _unc_done(self, result: Any) -> None:
        from . import _uncertainty

        self._unc_raw = result
        self.results["uncertainty"] = result.frame()  # the tab's light, export and session
        summary = result.summary()
        # The run's own numbers, read off the result: a restored session re-shows
        # the saved run under its own settings, whatever the panel stands at now.
        name = f"{result.target} ({result.n_models} members x {result.n_weather_draws} met draws)"
        self.tab_unc.show_result(
            result.plot(),
            verdict=_uncertainty.verdict(result, name),
            lines=list(result.notes),
            header=list(summary.columns),
            rows=[list(r) for r in summary.itertuples(index=False, name=None)],
        )
        self.tabs.setCurrentWidget(self.tab_unc)
        self.statusBar().showMessage("Uncertainty decomposition done.")
        self._log_history("uncertainty", f"n_models={self.unc_models.value()}")
        log.info("Uncertainty decomposition finished (%s)", result)

    def _run_rolling(self) -> None:
        if not self._check_model():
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
            n_samples=self.roll_samples.value(),
            n_cores=self._n_cores(self.norm_cores),
            seed=self.seed_spin.value(),
        )

    def _rolling_done(self, result: pd.DataFrame) -> None:
        self.results["rolling"] = result
        from normet import window_columns

        rolling_cols = window_columns(result)
        window, step = self.roll_window.value(), self.roll_step.value()

        def render(d: pd.DataFrame):
            return self._rolling_figure(d, rolling_cols, window, step)

        self.tab_roll.show_timeseries(render, result)
        self.tabs.setCurrentWidget(self.tab_roll)
        self.statusBar().showMessage("Rolling normalisation done.")
        self._log_history("rolling", f"{len(rolling_cols)} windows")
        log.info("Rolling finished (%d windows)", len(rolling_cols))

    @staticmethod
    def _rolling_figure(result: pd.DataFrame, rolling_cols: list[str], window: int, step: int):
        """Mean of the rolling windows' series, ±1 SD where windows overlap."""
        import matplotlib.pyplot as plt

        mean = result[rolling_cols].mean(axis=1, skipna=True)
        overlap = result[rolling_cols].notna().sum(axis=1)
        std = result[rolling_cols].std(axis=1, skipna=True).where(overlap >= 2)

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
            f"Rolling normalisation — mean of {len(rolling_cols)} windows "
            f"({window} d window, {step} d step)"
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
        if "normalise" not in self.results:
            self.notify(
                "Multi-scale decomposition needs Y_∞ from the normalisation as its "
                "full-record baseline — run Normalise, then come back here.",
                key="need-normalise",
                actions=(("Run normalisation", self._run_normalise),),
            )
            return
        from normet.gui._multiscale import compute_multiscale

        y_inf = self.results["normalise"]["normalised"]
        self.runner.submit(
            "multi-scale decomposition",
            compute_multiscale,
            self._multiscale_done,
            self._show_error,
            df_prep=self.df_prep,
            model=self.model,
            covariates=self.trained_features + list(TIME_VARS),
            variables_resample=self._selected_norm_vars() or None,
            y_inf=y_inf,
            fast_days=self.ms_fast.value(),
            meso_days=self.ms_meso.value(),
            slow_days=self.ms_slow.value(),
            n_samples=self.ms_samples.value(),
            n_cores=self._n_cores(self.norm_cores),
            seed=self.seed_spin.value(),
        )

    def _multiscale_done(self, result: dict) -> None:
        from ._multiscale_plots import available_bands, multiscale_figure

        self._multiscale_raw = result
        target = self.target_combo.currentText()
        series = {k: v for k, v in result.items() if isinstance(v, pd.Series)}

        def render(d: pd.DataFrame):
            # The series at the resolution chosen; the bands' σ from the record as it is.
            drawn = {**result, **{k: d[k] for k in series if k in d.columns}}
            return multiscale_figure(drawn, target=target, sigma_from=result)

        bands = available_bands(result)
        lines = list(result.get("notes") or [])

        if bands:
            sigmas = {key: float(result[key].std()) for key, _ in bands}
            dominant = max(sigmas, key=sigmas.get)
            verdict = (
                "ok",
                f"Dominant residual timescale: {dominant} (σ={sigmas[dominant]:.2f}) — "
                f"{dict(bands)[dominant]}",
            )
        else:
            verdict = (
                "warn",
                "No band was computable — see the notes for why each scale was skipped.",
            )

        if series:
            self.tab_multiscale.show_timeseries(
                render, pd.DataFrame(series), verdict=verdict, lines=lines
            )
        else:
            self.tab_multiscale.show_result(
                multiscale_figure(result, target=target), verdict=verdict, lines=lines
            )
        self.tabs.setCurrentWidget(self.tab_multiscale)

        if series:
            self.results["multiscale"] = pd.DataFrame(series)

        self.statusBar().showMessage("Multi-scale decomposition done.")
        self._log_history("multiscale", f"{len(bands)}/3 bands computed")
        log.info("Multi-scale decomposition finished (%d/3 bands)", len(bands))

    def _run_pdp(self) -> None:
        if not self._check_model():
            return
        variables = _checked_items(self.pdp_vars)
        if not variables:
            self.notify("Tick at least one variable for the PDP.", key="need-pdp-vars")
            return
        from normet import pdp

        if self._is_chronos():
            met_vars = [v for v in variables if v not in TIME_VARS]
            if not met_vars:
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
        self.results["pdp"] = result
        from normet import pdp_grid as _pdp_grid

        # The tab names the figure; the shared y label says what is predicted.
        target = S.formula(self.target_combo.currentText())
        fig = _pdp_grid(
            result,
            ylabel=f"Partial dependence of {target}" if target else "Partial dependence",
            data=self.df_prep,  # each variable's deciles along its axis
        )
        self.tab_pdp.show_result(fig)
        self.tabs.setCurrentWidget(self.tab_pdp)
        self.statusBar().showMessage("PDP done.")
        self._log_history("pdp", f"{result['variable'].nunique()} variables")
        log.info("PDP finished")
