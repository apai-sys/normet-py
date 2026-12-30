"""Training, Chronos loading/fine-tuning, walk-forward CV, and Model tab renderers."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from PySide6 import QtWidgets as Qw

from normet.utils.columns import is_met
from normet.viz import style as S

from . import _chronos
from ._constants import TIME_VARS
from ._lists import _fill_checklist

log = logging.getLogger(__name__)
_STATS_HEADER = {"set": "Subset", "p_level": "Significance"}
_STATS_SET = {"training": "Training", "testing": "Testing", "all": "All"}
_BACKTEST_Q = (0.1, 0.5, 0.9)
_CV_COLUMNS = [
    ("fold", "Fold"),
    ("test_start", "Test starts"),
    ("test_end", "Test ends"),
    ("n_test", "Rows"),
    ("R2", "R2"),
    ("RMSE", "RMSE"),
    ("MB", "MB"),
]


def crps_reference(obs: Any, pred: Any) -> float | None:
    """Point-forecast CRPS reference (MAE), or None on error."""
    try:
        from normet.analysis import crps_observed

        return float(crps_observed(pred, obs))
    except Exception:
        log.exception("crps_observed failed")
        return None


def quantile_backtest(estimator: Any, df_prep: pd.DataFrame) -> tuple[list[list[str]], str] | None:
    """Score Chronos's last-horizon quantile forecast against observed tail."""
    try:
        from normet.analysis import crps_from_quantiles, crps_observed, pinball_loss

        indexed, horizon = _chronos.to_indexed_frame(df_prep), int(estimator.prediction_length)
        if len(indexed) <= int(estimator.context_length) + horizon:
            return None
        qf = estimator.predict_quantiles(
            indexed,
            "value",
            anchor=indexed.index[-horizon],
            horizon=horizon,
            quantiles=list(_BACKTEST_Q),
        )
        obs = indexed.loc[qf.index, "value"]
        crps = crps_from_quantiles(qf.to_numpy(dtype=float), obs, quantiles=list(_BACKTEST_Q))
        ref = crps_observed(qf[f"q{_BACKTEST_Q[1]}"], obs)
        rows = [
            ["Quantile backtest — CRPS", f"{crps:.3f}"],
            ["Quantile backtest — point reference", f"{ref:.3f}"],
        ] + [
            [f"Pinball loss, q{q}", f"{pinball_loss(qf[f'q{q}'], obs, q):.3f}"] for q in _BACKTEST_Q
        ]
        tail = (
            "beats the median's point reference"
            if crps <= ref
            else "does not beat the median's point reference"
        )
        verdict_tail = (
            "the spread earns its keep." if crps <= ref else "the spread costs more than it tells."
        )
        return (
            rows,
            f"Over the last {len(qf)} steps the band's CRPS {crps:.3f} {tail} {ref:.3f} — {verdict_tail}",
        )
    except Exception:
        log.exception("quantile backtest failed")
        return None


def _fold_day(value: Any) -> str:
    try:
        stamp = pd.Timestamp(value)
    except (ValueError, TypeError):
        return str(value)[:10]
    return str(value)[:10] if pd.isna(stamp) else stamp.strftime("%Y-%m-%d")


def flaml_search_seconds(trials: int, n_rows: int) -> float:
    """Estimated duration in seconds for a trial-bounded FLAML search."""
    return max(1.0, trials * (0.4 + 3.5e-5 * max(0, int(n_rows))))


def _fmt_cv(key: str, v: Any) -> str:
    if key in ("test_start", "test_end"):
        return _fold_day(v)
    try:
        return (
            str(int(float(v)))
            if key in ("fold", "n_test")
            else ("—" if pd.isna(f := float(v)) else f"{f:.3f}")
        )
    except (TypeError, ValueError):
        return "—"


def cv_table(folds: pd.DataFrame) -> tuple[list[str], list[list[str]]]:
    """Format walk-forward CV folds into header and string rows."""
    return [lbl for _, lbl in _CV_COLUMNS], [
        [_fmt_cv(k, rec.get(k)) for k, _ in _CV_COLUMNS] for rec in folds.to_dict("records")
    ]


_SPLIT_WORDS = {
    "random": "random split",
    "ts": "end-of-record split",
    "month_ts": "monthly-block split",
    "season_ts": "seasonal-block split",
}


def cv_verdict(
    folds: pd.DataFrame, holdout_r2: float | None, split: str = "random"
) -> tuple[tuple[str, str], list[str]]:
    """Walk-forward CV verdict comparing fold median R² against the model's own holdout."""
    import numpy as np

    r2 = (
        pd.to_numeric(folds["R2"], errors="coerce").dropna()
        if "R2" in folds
        else pd.Series(dtype=float)
    )
    if r2.empty:
        return ("warn", "Walk-forward CV produced no scorable folds — try fewer folds."), []
    med = float(r2.median())
    lines = [f"Across {len(r2)} folds R² ranged {float(r2.min()):.2f} to {float(r2.max()):.2f}."]
    held = None if holdout_r2 is None else float(holdout_r2)
    if held is not None and np.isfinite(held) and held - med > 0.1:
        return (
            "warn",
            f"Walk-forward CV — median fold R² = {med:.2f} against the {_SPLIT_WORDS.get(split, split)}'s {held:.2f}: the split flatters the model, trust the folds.",
        ), lines
    if med >= 0.7:
        return (
            "ok",
            f"Walk-forward CV — median fold R² = {med:.2f}: the fit holds on future-ordered folds.",
        ), lines
    if med >= 0.5:
        return (
            "warn",
            f"Walk-forward CV — median fold R² = {med:.2f}: consider more features or more search trials.",
        ), lines
    return (
        "error",
        f"Walk-forward CV — median fold R² = {med:.2f}: on future-ordered folds the fit is poor, revisit features/target.",
    ), lines


@S.styled
def cv_figure(folds: pd.DataFrame, holdout_r2: float | None, split: str = "random") -> Any:
    """Bar chart of per-fold R² with CV median and holdout-split reference lines."""
    import matplotlib.pyplot as plt
    import numpy as np

    r2 = pd.to_numeric(folds["R2"], errors="coerce") if "R2" in folds else pd.Series(dtype=float)
    fig, ax = plt.subplots(figsize=(8, 2.8))
    x = np.arange(len(folds))
    starts = folds["test_start"] if "test_start" in folds else pd.Series(list(range(len(folds))))
    ax.bar(x, np.nan_to_num(r2.to_numpy(dtype=float), nan=0.0), width=0.6, color=S.COMPONENT)
    if len(r2.dropna()):
        ax.axhline(
            float(r2.dropna().median()), color=S.INK, lw=0.8, ls=(0, (4, 3)), label="CV median"
        )
    if holdout_r2 is not None and np.isfinite(float(holdout_r2)):
        ax.axhline(
            float(holdout_r2),
            color=S.TERTIARY,
            lw=1.2,
            label=_SPLIT_WORDS.get(split, split).capitalize(),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [_fold_day(v) for v in starts], fontsize=S.SMALL_SIZE, rotation=0 if len(folds) <= 6 else 30
    )
    ax.set_ylabel("R²")
    ax.set_title(f"Walk-forward CV — {len(folds)} folds", loc="center")
    S.grid(ax, axis="y")
    S.legend(ax, loc="upper right")
    return fig


class TrainRunMixin(Qw.QMainWindow):
    def _run_train(self) -> None:
        if not self._check_data():
            return
        from normet import build_model

        target, features, backend = (
            self.target_combo.currentText(),
            self._selected_features(),
            self.backend_combo.currentText(),
        )
        if backend == _chronos.BACKEND:
            self._run_load_chronos(target, features)
            return
        prev_pending = self._pending_features
        self._pending_features = features
        if not self.runner.submit(
            f"train ({backend})",
            build_model,
            self._train_done,
            self._show_error,
            self.df_raw,
            target,
            backend=backend,
            covariates=features + list(TIME_VARS),
            split_method=self.split_combo.currentText(),
            train_fraction=self.train_fraction_spin.value(),
            model_config=self._model_config(backend),
            seed=self.seed_spin.value(),
            n_cores=self._n_cores(self.train_cores),
            verbose=True,
        ):
            self._pending_features = prev_pending
            return
        if backend == "flaml":
            self.task_clock.expect(flaml_search_seconds(self.budget_spin.value(), len(self.df_raw)))

    def _run_load_chronos(self, target: str, features: list[str]) -> None:
        met = [f for f in features if f not in TIME_VARS]
        if not met:
            self.notify(
                "Chronos conditions on meteorology through its covariate channel. Tick at least one meteorological feature — without any, the run is a plain forecast, not a de-weathering.",
                key="chronos-covariates",
                kind="warn",
                actions=(("Met only", self._check_met_only),),
            )
            return
        prev_pending = self._pending_features
        self._pending_features = features
        if self.runner.submit(
            f"load ({_chronos.BACKEND})",
            _chronos.load_estimator,
            self._train_done,
            self._show_error,
            self.df_raw,
            target,
            features,
            met,
            self._selected_device(),
        ):
            self.statusBar().showMessage("Loading Chronos — first run downloads the checkpoint…")
        else:
            self._pending_features = prev_pending

    def _render_chronos_model_tab(self) -> None:
        import matplotlib.pyplot as plt

        est, self._model_views = self.model, {}
        met = [f for f in self.trained_features if f not in TIME_VARS]
        try:
            shift = _chronos.sensitivity(est, self.df_prep, met)
            verdict = _chronos.verdict_for(shift)
            self.chronos_check = (shift, verdict)
            header, rows = (
                ["Diagnostic", "Value"],
                [
                    ["Mean absolute median shift", f"{shift['mean_abs_shift']:.3f}"],
                    ["Max absolute median shift", f"{shift['max_abs_shift']:.3f}"],
                    ["As % of prediction", f"{shift['pct_of_prediction']:.2f}%"],
                ],
            )
        except Exception as exc:
            self.chronos_check = None
            log.exception("Chronos covariate sensitivity failed")
            verdict, header, rows = (
                ("warn", f"Could not run the covariate-sensitivity check: {exc}"),
                None,
                None,
            )
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(
            0.5,
            0.5,
            "Chronos is zero-shot — no training curve,\nno held-out parity plot, no feature importance.\n\nThe table reports how far the forecast moves when the\nfuture meteorology is shuffled.",
            ha="center",
            va="center",
            color=S.NEUTRAL,
        )
        ax.axis("off")
        lines = [
            f"Checkpoint: {est.model_name}   |   device: {est.device}   |   context: {est.context_length} h   |   horizon: {est.prediction_length} h",
            f"Covariates: {len(met)} met + 6 calendar   |   rows: {len(self.df_prep):,}",
        ]
        if (bt := quantile_backtest(est, self.df_prep)) is not None:
            header, rows = header or ["Diagnostic", "Value"], (rows or []) + bt[0]
            lines.append(bt[1])
        self.tab_model.show_result(fig, verdict=verdict, lines=lines, header=header, rows=rows)
        self._log_history("load", f"chronos on {est.device}")

    def _model_is_chronos(self) -> bool:
        """Whether the model the window holds is a Chronos estimator, whatever the panel says."""
        return _chronos.is_chronos_model(self.model)

    def _steps_use_chronos(self) -> bool:
        """Whether the steps after training run on Chronos: the model decides once there is one."""
        return self._is_chronos() if self.model is None else self._model_is_chronos()

    def _model_target(self) -> str:
        """The target the model was trained on; the panel's choice before there is a model."""
        return str(self._trained_with.get("target") or self.target_combo.currentText())

    def _train_done(self, result: tuple[pd.DataFrame, object]) -> None:
        self._clear_results()
        self.df_prep, self.model = result
        self._trained_with = dict(self._asked())
        self.trained_features = list(self._pending_features)
        all_cols = self.trained_features + list(TIME_VARS)
        _fill_checklist(self.pdp_vars, all_cols, set(self.trained_features[:4]))
        self._reset_pdp_toggle_buttons()
        self.decom_groups.set_variables([f for f in self.trained_features if f not in TIME_VARS])
        self.param_panel.refit()
        _fill_checklist(
            self.norm_vars,
            all_cols,
            {f for f in self.trained_features if is_met(f)} or set(self.trained_features),
        )
        self._render_chronos_model_tab() if self._model_is_chronos() else self._render_model_tab()
        self._sync_enabled()
        self.tabs.setCurrentWidget(self.tab_model)
        self.statusBar().showMessage("Model trained — check its quality, then normalise.")
        log.info("Training finished")

    def _render_model_tab(self) -> None:
        import matplotlib.pyplot as plt
        import numpy as np

        from normet import ml_predict, modStats

        header, rows = None, None
        try:
            stats = modStats(self.df_prep, self.model).round(3)
            self.results["train"] = stats
            tbl = stats.reset_index() if stats.index.name or stats.index.nlevels > 1 else stats
            header = [_STATS_HEADER.get(str(c), str(c)) for c in tbl.columns]
            rows = [
                [_STATS_SET.get(v, v) if isinstance(v, str) else v for v in row]
                for row in tbl.itertuples(index=False)
            ]
        except Exception:
            log.exception("modStats failed")

        name = S.formula(self._model_target())
        test = (
            self.df_prep[self.df_prep["set"] == "testing"]
            if "set" in self.df_prep.columns
            else self.df_prep.iloc[:0]
        )
        held_out = len(test) > 0
        test = test if held_out else self.df_prep
        which = "test" if held_out else "in-sample"
        obs = pd.to_numeric(test["value"], errors="coerce").to_numpy(dtype=float)
        pred = np.asarray(ml_predict(self.model, test), dtype=float)
        scored = np.isfinite(obs) & np.isfinite(pred)
        obs, pred = obs[scored], pred[scored]
        ss_tot = float(((obs - obs.mean()) ** 2).sum())
        r2 = 1.0 - float(((obs - pred) ** 2).sum()) / ss_tot if ss_tot > 0 else float("nan")
        rmse = float(np.sqrt(((obs - pred) ** 2).mean()))

        @S.styled
        def _holdout_figure(_df: pd.DataFrame | None = None) -> Any:
            fig, (ax1, ax2) = plt.subplots(
                1, 2, figsize=(8, 3.4), gridspec_kw={"width_ratios": [1, 1.15]}
            )
            lo, hi = min(obs.min(), pred.min()), max(obs.max(), pred.max())
            pad = 0.03 * (hi - lo)
            lims = [lo - pad, hi + pad]
            if len(obs) > 2000:
                S.colorbar(
                    fig,
                    ax1.hexbin(
                        obs,
                        pred,
                        gridsize=45,
                        bins="log",
                        mincnt=1,
                        cmap="Blues",
                        extent=(*lims, *lims),
                        linewidths=0,
                        rasterized=True,
                    ),
                    ax1,
                    label="Count",
                )
            else:
                ax1.scatter(
                    obs, pred, s=5, alpha=0.35, color=S.OBSERVED, edgecolors="none", rasterized=True
                )
            ax1.plot(lims, lims, color=S.INK, lw=0.7, ls=(0, (4, 3)), label="1:1")
            slope = float(np.polyfit(obs, pred, 1)[0]) if len(obs) > 1 else float("nan")
            ax1.text(
                0.97,
                0.04,
                f"n = {len(obs):,}\nslope = {slope:.2f}\nbias = {float((pred - obs).mean()):+.2f}",
                transform=ax1.transAxes,
                ha="right",
                va="bottom",
                fontsize=S.SMALL_SIZE + 0.5,
                color=S.INK,
                linespacing=1.3,
            )
            ax1.set_xlim(lims)
            ax1.set_ylim(lims)
            ax1.set_aspect("equal", adjustable="box")
            ax1.set_xlabel(f"Observed {name} ({'test set' if held_out else 'training rows'})")
            ax1.set_ylabel(f"Predicted {name}")
            ax1.set_title(f"Parity — R²={r2:.3f}, RMSE={rmse:.2f}")
            S.grid(ax1)
            S.legend(ax1, loc="upper left")
            if (imp := self._feature_importance()) is not None:
                names, vals = imp
                order = np.argsort(vals)[-15:]
                ax2.barh(
                    [names[i] for i in order],
                    [vals[i] for i in order],
                    color=S.COMPONENT,
                    height=0.65,
                )
                ax2.set_title("Feature importance")
                ax2.set_xlabel("Importance")
                S.grid(ax2, axis="x")
                ax2.tick_params(axis="y", length=0)
                for side in ("top", "right"):
                    ax2.spines[side].set_visible(False)
            else:
                ax2.text(
                    0.5,
                    0.5,
                    "Feature importance not available\nfor this backend",
                    ha="center",
                    va="center",
                    color=S.NEUTRAL,
                )
                ax2.axis("off")
            return fig

        verdict = (
            (
                "warn",
                "No held-out rows: the scores below are of the rows the model was trained on, so they say nothing of its skill. Train with a train fraction below 1.",
            )
            if not held_out
            else ("warn", "The held-out rows do not vary, so R² is not defined for them.")
            if not np.isfinite(r2)
            else (
                "ok",
                f"Good fit — {which} R² = {r2:.2f}. The normalisation results should be reliable.",
            )
            if r2 >= 0.7
            else (
                "warn",
                f"Moderate fit — {which} R² = {r2:.2f}. Consider more features or more search trials.",
            )
            if r2 >= 0.5
            else (
                "error",
                f"Poor fit — {which} R² = {r2:.2f}. Normalised results will be noisy; revisit features/target.",
            )
        )
        lines = [
            f"Backend: {getattr(self.model, 'backend', '?')}   |   features: {len(self.trained_features)}   |   rows: {len(self.df_prep):,}"
        ]
        if (ref := crps_reference(obs, pred)) is not None:
            lines.append(
                f"The point forecast's CRPS reference: {ref:.2f} — a spread forecast must beat this to be worth its spread."
            )
        self._holdout_r2 = float(r2) if held_out else None
        self._model_views = {
            "Holdout": (
                _holdout_figure,
                pd.DataFrame(),
                {
                    "verdict": verdict,
                    "lines": lines,
                    "header": header,
                    "rows": rows,
                    "own_words": True,
                },
            )
        }
        self._show_model_view("Holdout")
        self._log_history("train", f"R2={r2:.3f}")

    def _show_model_view(self, key: str) -> None:
        views: dict = getattr(self, "_model_views", {})
        if len(views) > 1:
            self.tab_model.show_views(views, key, label="View")
        else:
            render, data, kwargs = views[key]
            self.tab_model.show_result(render(data), **kwargs)

    def _run_cv(self) -> None:
        if self.model is None or self._model_is_chronos():
            return
        from normet import cv_score

        # The folds score the model that was trained: its backend, its search and its
        # covariates (the calendar among them), not what the panel has been set to since.
        backend = str(self._trained_with.get("backend") or self.backend_combo.currentText())
        config = self._trained_with.get("model_config")
        config = dict(config) if config else self._model_config(backend)
        self.runner.submit(
            f"walk-forward CV ({backend})",
            cv_score,
            self._cv_done,
            self._show_error,
            self.df_prep,
            "value",
            backend=backend,
            covariates=list(self.trained_features) + list(TIME_VARS),
            n_splits=self.cv_folds_spin.value(),
            model_config=config,
            seed=int(self._trained_with.get("seed", self.seed_spin.value())),
            n_cores=self._n_cores(self.train_cores),
            verbose=True,
        )
        if backend == "flaml":
            self.task_clock.expect(
                flaml_search_seconds(
                    int(config.get("max_iter", 30)) * self.cv_folds_spin.value(),
                    len(self.df_prep),
                )
            )

    def _cv_done(self, folds: pd.DataFrame | None) -> None:
        if folds is None or folds.empty:
            self.notify(
                "Walk-forward CV produced no folds — the record is too short for the number of folds asked for.",
                key="cv-no-folds",
                kind="warn",
            )
            return
        self.cv_folds, holdout = folds, getattr(self, "_holdout_r2", None)
        header, rows = cv_table(folds)
        split = str(self._trained_with.get("split_method") or "random")
        verdict, lines = cv_verdict(folds, holdout, split)
        views: dict = getattr(self, "_model_views", {})
        views["Walk-forward CV"] = (
            lambda _df=None: cv_figure(folds, holdout, split),
            folds,
            {"verdict": verdict, "lines": lines, "header": header, "rows": rows, "own_words": True},
        )
        self._model_views = views
        self._show_model_view("Walk-forward CV")
        self._log_history("cv", f"{len(folds)} folds")
        self.statusBar().showMessage(
            "Walk-forward CV done — the Model tab compares split and folds."
        )

    def _feature_importance(self):
        model, names = self.model, self.trained_features + list(TIME_VARS)
        try:
            if hasattr(model, "feature_importance"):
                vals, fn = (
                    list(model.feature_importance()),
                    list(getattr(model, "feature_names", names)),
                )
                if len(vals) == len(fn):
                    return fn, vals
            automl = getattr(model, "model", model)
            est = getattr(automl, "model", automl)
            if (fi := getattr(est, "feature_importances_", None)) is not None:
                fn = getattr(automl, "feature_names_in_", None)
                fn = list(fn if fn is not None else getattr(est, "feature_names_in_", names))
                if len(fn) == len(fi):
                    return fn, list(fi)
        except Exception:
            log.debug("no feature importance from this model", exc_info=True)
        return None

    def _run_finetune(self) -> None:
        if not self._check_model() or not self._model_is_chronos():
            return
        self.runner.submit(
            f"fine-tune ({self.ft_mode.currentText()}, {self.ft_steps.value()} steps)",
            _chronos.finetune,
            self._finetune_done,
            self._show_error,
            self.model,
            self.df_prep,
            self.ft_mode.currentText(),
            self.ft_steps.value(),
            self.ft_model.text().strip() or None,
        )

    def _finetune_done(self, estimator: object) -> None:
        self._clear_results()
        self.model = estimator
        self._render_chronos_model_tab()
        self._sync_enabled()
        self.tabs.setCurrentWidget(self.tab_model)
        self.statusBar().showMessage("Fine-tuned — normalise again to use the tuned weights.")
        log.info("Fine-tuning finished")

    def _pick_ckpt_dir(self, folder: str | bool | None, caption: str) -> str | None:
        if isinstance(folder, str) and folder:
            return folder
        from .uilang import panel_caption

        return Qw.QFileDialog.getExistingDirectory(self, panel_caption(caption)) or None

    def _save_chronos_checkpoint(self, folder: str | bool | None = None) -> None:
        if (
            self._check_model()
            and self._model_is_chronos()
            and (chosen := self._pick_ckpt_dir(folder, "Save Chronos checkpoint folder"))
        ):
            self.runner.submit(
                "save chronos",
                _chronos.save_estimator,
                self._save_chronos_done,
                self._show_error,
                self.model,
                chosen,
            )

    def _save_chronos_done(self, saved_path: object) -> None:
        self.statusBar().showMessage(f"Saved Chronos checkpoint to {saved_path}")
        self._log_history("save_chronos", str(saved_path))
        log.info("Saved Chronos checkpoint to %s", saved_path)

    def _load_chronos_checkpoint(self, folder: str | bool | None = None) -> None:
        if (
            not self._check_data()
            or not self._is_chronos()
            or not (chosen := self._pick_ckpt_dir(folder, "Load Chronos checkpoint folder"))
        ):
            return
        features = self._selected_features()
        prev_pending = self._pending_features
        self._pending_features = features
        if self.runner.submit(
            f"load ({_chronos.BACKEND})",
            _chronos.load_saved_session,
            self._train_done,
            self._show_error,
            self.df_raw,
            self.target_combo.currentText(),
            features,
            chosen,
            self._selected_device(),
        ):
            self.statusBar().showMessage(f"Loading Chronos checkpoint from {chosen}…")
        else:
            self._pending_features = prev_pending
