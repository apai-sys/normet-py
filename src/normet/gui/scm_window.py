"""Synthetic Control (SCM) Studio — counterfactual analysis on panel data.

The synthetic-control workflow has genuinely different inputs from the
normalisation workflow (a long panel of many units instead of one site's
time series), so it lives in its own window, in the same design language
as the main one: parameter panel on the left (Data → Columns → Design →
Estimator → Inference), result tabs on the right with verdict banners.

Tabs
----
Panel          — outcome by unit, treated highlighted; balance check.
Fit            — observed vs. synthetic + effect path + donor weights
                 (``scm_dashboard``) with the ``scm_diagnostics`` verdict and the
                 pre-trend test of the same fit (``pre_trend_test``).
Fit Checks     — the fit's inference at a glance: the pre-trend test with its
                 event-study figure (``plot_event_study``), the conformal interval
                 of the post-cutoff ATT (``conformal_effect_interval``) and the
                 donor-weight stability (``loo_weight_stability``); once 'Placebo in
                 space' has been run, Abadie's RMSPE-ratio test (``rmspe_ratio_test``)
                 joins the Placebo Space tab.
Placebo Space  — each donor treated as a pseudo-treated unit; permutation
                 p-value and placebo bands (``placebo_in_space``).
Placebo Time   — fake earlier cutoffs; event-time bands (``placebo_in_time``).
Uncertainty    — jackknife / bootstrap effect bands (``uncertainty_bands``).
All Units      — ``scm_all`` batch: post-cutoff ATT of every unit ranked.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import QDate, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDateEdit,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from normet.utils._time import to_datetime_coerced
from normet.viz import style as S

from ._clock import TaskClock
from ._errors import read_error
from ._lists import ALL_TIP, _toggle_all
from ._widgets import (
    CanvasTab,
    NoWheelComboBox,
    NoWheelDoubleSpinBox,
    NoWheelSpinBox,
    SmoothProgress,
    hint_label,
    run_button,
)
from .workers import TaskRunner

log = logging.getLogger(__name__)

TREATED_COLOR = S.MODELLED
DONOR_COLOR = S.NEUTRAL

BACKEND_TIPS = {
    "scm": "Augmented SCM (ridge) — the recommended default.",
    "ascm": "Ridge ASCM (Ben-Michael 2021) — leak-free time-blocked CV.",
    "sdid": "Synthetic DiD (Arkhangelsky 2021) — unit + time weights.",
    "mlscm": "ML-augmented SCM (AutoML) — experimental, slower.",
    "abadie": "Classic Abadie SCM (simplex weights).",
    "did": "Difference-in-differences baseline.",
    "mcnnm": "Matrix-completion (MC-NNM) estimator.",
    "robust": "Robust SCM (de-noised donor matrix).",
    "bayesian": "Bayesian simplex SCM — needs pymc, gives credible bands.",
    "chronos": "Zero-shot Chronos-2 SCM (covariate-conditioned foundation model) — needs foundation extra.",
    "deweathered": "Two-stage deweather-then-SCM, propagating meteorological and matching uncertainty.",
    "transport": "SCM corrected for downwind spillover onto donors (needs an exposure column).",
    "jepa": "AC-JEPA latent SCM: donors ranked in weather-invariant latent space and each unit "
    "de-weathered with a pre-cutoff meteorological action (needs the covariates).",
}


#: A pre-cutoff R² a series unrelated to the donors can reach is no evidence: at or
#: above the verdict's own "moderate" line, the fit is not read as a check.
NO_CHECK_R2 = 0.5


def shuffled_pre_r2(fit: Callable[..., Any], design: dict, seed: int = 7_654_321) -> float:
    """The pre-cutoff R² *fit* gives the treated unit's pre-cutoff values shuffled in time.

    Shuffled, the series keeps its level and spread but has no relation to the
    donors left, so what R² the estimator still reaches is what this design gives
    for nothing. It rises with the number of donors for the pre-cutoff dates, for
    any estimator that weights donors to fit the pre-period, and fastest for
    augmented SCM ("scm"): its ridge model is fitted on the units' pre-cutoff
    values, the treated unit's own among them, and with as many donors as dates it
    reproduces almost any pre-period -- 0.997 on the bundled ULEZ panel (53 donors,
    27 months), against -0.05 with 5 donors.
    """
    from normet.causal import scm_diagnostics

    d = design["df"].copy()
    outcome = design["outcome_col"]
    pre = (d[design["unit_col"]] == design["treated_unit"]) & (
        pd.to_datetime(d[design["date_col"]]) < pd.Timestamp(design["cutoff_date"])
    )
    pre &= d[outcome].notna()
    d.loc[pre, outcome] = np.random.default_rng(seed).permutation(d.loc[pre, outcome].to_numpy())
    result = fit(
        df=d,
        date_col=design["date_col"],
        unit_col=design["unit_col"],
        outcome_col=outcome,
        treated_unit=design["treated_unit"],
        donors=design["donors"],
        cutoff_date=design["cutoff_date"],
    )
    return float(scm_diagnostics(result, cutoff_date=design["cutoff_date"])["pre_r2"])


def fit_verdict(diagnostics: dict, shuffled_r2: float | None = None) -> tuple[str, str]:
    """The Fit tab's verdict, from ``scm_diagnostics`` of a fit and, where it was
    computed, :func:`shuffled_pre_r2` of the same design.

    The pre-cutoff R² is read on the usual scale unless a shuffled series reaches
    :data:`NO_CHECK_R2` too, in which case it is not read at all.
    """
    pre_r2 = diagnostics.get("pre_r2", float("nan"))
    att = diagnostics.get("att", float("nan"))
    if shuffled_r2 is not None and shuffled_r2 >= NO_CHECK_R2:
        return (
            "warn",
            f"ATT = {att:+.2f}. The pre-treatment fit (R² = {pre_r2:.2f}) is no check on "
            f"this design: with the treated unit's pre-cutoff values shuffled it still fits "
            f"R² = {shuffled_r2:.2f}. Judge the effect by Placebo in space, and by whether "
            "other estimators agree.",
        )
    if pre_r2 >= 0.8:
        return ("ok", f"Good pre-treatment fit (R² = {pre_r2:.2f}) — ATT = {att:+.2f}.")
    if pre_r2 >= 0.5:
        return (
            "warn",
            f"Moderate pre-treatment fit (R² = {pre_r2:.2f}) — interpret ATT = {att:+.2f} with caution.",
        )
    return (
        "error",
        f"Poor pre-treatment fit (R² = {pre_r2:.2f}) — the counterfactual is unreliable.",
    )


def _pre_trend_of(result: dict, cutoff_date: str, alpha: float = 0.05) -> Any:
    """The pre-trend verdict of a finished fit, or None where it could not be
    computed: the test reads only the fitted synthetic, so it costs one OLS."""
    try:
        from normet.causal import pre_trend_test

        return pre_trend_test(result, cutoff_date, alpha=alpha)
    except Exception:
        log.exception("pre_trend_test failed")
        return None


def pre_trend_banner(verdict: str) -> tuple[str, str]:
    """A pre-trend verdict as the window's banner: its traffic light and its words."""
    head = verdict.split(":", 1)[0].strip()
    if head == "ok":
        return "ok", verdict
    if head == "fail":
        return "error", verdict
    return "warn", verdict


def conformal_banner(out: dict[str, float]) -> tuple[str, str]:
    """A conformal interval as the window's banner: significant at 5 % or not.

    One sentence on purpose: the banner's translator reads it sentence by sentence
    where no template matches the whole, and a sentence beginning in a number is
    not split from the one before it.
    """
    p = out["p_value"]
    words = (
        f"95 % conformal interval {out['low']:+.2f} to {out['high']:+.2f} "
        f"(ATT = {out['att']:+.2f})."
    )
    if p <= 0.05:
        return "ok", f"The average post-cutoff effect is significant (p = {p:.3f}): {words}"
    return "warn", f"The average post-cutoff effect is not significant (p = {p:.3f}): {words}"


def loo_banner(table: pd.DataFrame) -> tuple[str, str]:
    """A leave-one-donor-out table as the window's banner: the worst held-out donor."""
    if table is None or table.empty:
        return (
            "warn",
            "Leave-one-donor-out needs at least three donors: each refit keeps the rest.",
        )
    worst = table.sort_values("max_abs_drift", ascending=False).iloc[0]
    level = "ok" if float(worst["max_abs_drift"]) < 0.1 else "warn"
    return (
        level,
        f"Dropping {worst['dropped_donor']} moves a single weight by "
        f"{float(worst['max_abs_drift']):.3f} "
        f"(mean {float(worst['mean_abs_drift']):.3f}).",
    )


def donor_layout(
    df: pd.DataFrame,
    unit_col: str,
    treated: str,
    donors: list[str],
    lat_col: str,
    lon_col: str,
    weights: pd.Series | None = None,
) -> tuple[pd.DataFrame, dict]:
    """The donor pool placed around the treated unit: each donor's distance,
    bearing and sector, plus the pool's centroid offset and sector coverage."""
    from normet.causal.spatial import donor_spatial_summary, spatial_summary

    table = donor_spatial_summary(
        df, donors, treated, unit_col=unit_col, lat_col=lat_col, lon_col=lon_col, weights=weights
    )
    return table, spatial_summary(table, n_donors=len(donors))


def _checked(widget: QListWidget) -> list[str]:
    return [
        widget.item(i).text()
        for i in range(widget.count())
        if widget.item(i).checkState() == Qt.CheckState.Checked
    ]


#: The SCM Studio's examples: key -> (title, what it is).
SCM_EXAMPLES = {
    "ulez": (
        "London ULEZ, monthly NO₂ (2017–2020)",
        "The normet paper's case study: London Marylebone Road against UK traffic sites, "
        "the Ultra Low Emission Zone from April 2019.",
    ),
    "synthetic": (
        "Synthetic weekly SO₂ panel (2015–2016)",
        "A ~35 % step-down in the treated unit ('2+26 cities') from 2015-10-23 -- "
        "reproduces the tutorial.",
    ),
}

#: The fit's numbers (normet's SCM result keys), as the Fit tab's table names them.
_FIT_WORDS = {
    "pre_n": "Pre-period points",
    "pre_rmse": "Pre-period RMSE",
    "pre_mae": "Pre-period MAE",
    "pre_r2": "Pre-period R²",
    "post_n": "Post-period points",
    "att": "Mean effect (ATT)",
    "att_cum": "Cumulative effect",
    "post_rmse": "Post-period RMSE",
    "hhi": "Donor concentration (HHI)",
    "effective_n_donors": "Effective number of donors",
}


class SCMWindow(QMainWindow):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Normet — Synthetic Control Studio")
        self.resize(1340, 880)

        self.df: pd.DataFrame | None = None
        self._main_df: pd.DataFrame | None = None
        self.result: dict | None = None  # {"synthetic": df, "weights": ...}
        self.diagnostics: dict | None = None
        self._last_design: dict | None = None
        self._tab_data: dict[int, pd.DataFrame] = {}
        self._updating = False

        self.runner = TaskRunner(self)
        self.runner.started.connect(self._task_started)
        self.runner.finished.connect(self._task_finished)
        self.task_clock = TaskClock(self, self.runner)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_panel())
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 4, 4, 0)
        rv.addWidget(self._build_action_bar())
        rv.addWidget(self._build_tabs(), 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setCollapsible(0, False)
        splitter.setSizes([self.panel.least_width, 970])  # no gap: see StepPanel.least_width
        self.setCentralWidget(splitter)

        self.progress = SmoothProgress()
        self.progress.layout().setContentsMargins(0, 0, 8, 0)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setToolTip(
            "Abandon the running task: the UI unlocks now and the result is\n"
            "discarded when the background computation eventually finishes."
        )
        self.cancel_btn.clicked.connect(self._abandon)
        self.statusBar().addPermanentWidget(self.cancel_btn)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().showMessage(
            "Open a long panel (date, unit, outcome), or load an example from the File menu."
        )
        self._build_menu()

        self._sync_enabled()

    def _build_menu(self) -> None:
        """File: open a panel, the examples (as the main window's), close."""
        fm = self.menuBar().addMenu("&File")
        act = fm.addAction("&Open Data…", self._open_csv)
        act.setShortcut("Ctrl+O")
        ex_menu = fm.addMenu("Load &Example")
        for key, (title, tip) in SCM_EXAMPLES.items():
            act = ex_menu.addAction(title, lambda key=key: self.load_example(key))
            act.setToolTip(tip)
        ex_menu.setToolTipsVisible(True)
        fm.addSeparator()
        fm.addAction("&Close", self.close).setShortcut("Ctrl+W")

    # ------------------------------------------------------------- left panel
    def _build_panel(self) -> QWidget:
        # ---- Data
        data_box = QGroupBox("Panel data")
        dv = QVBoxLayout(data_box)
        b_open = QPushButton("Open Data…")
        b_open.setToolTip(
            "A long panel: one row per (date, unit) with the outcome in a column -- CSV or "
            "other delimited text, Excel, Parquet, Feather or JSON. The examples are under "
            "File → Load Example."
        )
        b_open.clicked.connect(self._open_csv)
        dv.addWidget(b_open)
        self.use_main_btn = QPushButton("Use main-window data")
        self.use_main_btn.setEnabled(False)
        self.use_main_btn.setToolTip(
            "Bring over the dataset loaded in the main window\n(needs a unit column with several distinct values)."
        )
        self.use_main_btn.clicked.connect(self._use_main_data)
        dv.addWidget(self.use_main_btn)
        self.file_label = hint_label("No panel loaded", small=False)
        dv.addWidget(self.file_label)

        # ---- Columns
        col_box = QGroupBox("Columns")
        cf = QFormLayout(col_box)
        cf.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.date_combo = NoWheelComboBox()
        self.unit_combo = NoWheelComboBox()
        self.outcome_combo = NoWheelComboBox()
        self.outcome_combo.setToolTip(
            "Tip: use a meteorologically normalised outcome (e.g. SO2wn from\n"
            "the Normalise step) so meteorological differences don't\n"
            "masquerade as effects."
        )
        cf.addRow("Date", self.date_combo)
        cf.addRow("Unit", self.unit_combo)
        cf.addRow("Outcome", self.outcome_combo)
        self.lat_combo = NoWheelComboBox()
        self.lat_combo.setToolTip(
            "Optional: the unit's latitude column. Needed only for the\n"
            "Spatial tab (donor layout around the treated unit)."
        )
        self.lon_combo = NoWheelComboBox()
        self.lon_combo.setToolTip(
            "Optional: the unit's longitude column. Needed only for the\n"
            "Spatial tab (donor layout around the treated unit)."
        )
        cf.addRow("Latitude", self.lat_combo)
        cf.addRow("Longitude", self.lon_combo)
        self.date_combo.currentTextChanged.connect(self._columns_changed)
        self.unit_combo.currentTextChanged.connect(self._columns_changed)
        self.outcome_combo.currentTextChanged.connect(self._redraw_panel_tab)

        # ---- Design
        design_box = QGroupBox("Design")
        gf = QFormLayout(design_box)
        gf.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.treated_combo = NoWheelComboBox()
        self.treated_combo.setToolTip("The unit that received the intervention.")
        self.treated_combo.currentTextChanged.connect(self._treated_changed)
        gf.addRow("Treated unit", self.treated_combo)
        self.cutoff_edit = QDateEdit()
        self.cutoff_edit.setCalendarPopup(True)
        self.cutoff_edit.setDisplayFormat("yyyy-MM-dd")
        self.cutoff_edit.setToolTip(
            "Intervention date: the synthetic control is fitted on data before it."
        )
        self.cutoff_edit.dateChanged.connect(lambda _d: self._redraw_panel_tab())
        gf.addRow("Cutoff date", self.cutoff_edit)
        gf.addRow(QLabel("Donor pool"))
        self.donor_list = QListWidget()
        self.donor_list.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.donor_list.setMinimumHeight(120)
        self.donor_list.setMaximumHeight(170)
        self.donor_list.setToolTip("Untreated units used to build the synthetic counterfactual.")
        gf.addRow(self.donor_list)
        b_all = QPushButton("All")
        b_all.setToolTip(ALL_TIP)
        b_all.clicked.connect(lambda: _toggle_all(self.donor_list))
        gf.addRow(b_all)
        from . import _chronos

        chronos_ok, chronos_why = _chronos.chronos_availability()
        self.sim_btn = QPushButton("Rank donors by similarity (Chronos-2)")
        self.sim_btn.setToolTip(
            "Embed every unit's outcome before the cutoff with Chronos-2 and rank the\n"
            "others by how alike their dynamics are to the treated unit's (cosine).\n"
            "Only the pre-period is read, so the effect cannot leak into the choice."
            if chronos_ok
            else f"Needs the foundation extra: {chronos_why}"
        )
        self.sim_btn.clicked.connect(self._run_similarity)
        self._chronos_ok = chronos_ok
        gf.addRow(self.sim_btn)
        keep = QHBoxLayout()
        self.sim_keep = NoWheelSpinBox()
        self.sim_keep.setRange(2, 500)
        self.sim_keep.setValue(10)
        self.sim_keep.setPrefix("Tick the top ")
        self.sim_tick_btn = QPushButton("Apply")
        self.sim_tick_btn.setToolTip(
            "Tick the most similar units as the donor pool, untick the rest."
        )
        self.sim_tick_btn.clicked.connect(self._tick_most_similar)
        keep.addWidget(self.sim_keep, 1)
        keep.addWidget(self.sim_tick_btn)
        gf.addRow(keep)
        self._similarity: pd.DataFrame | None = None
        self.spatial_btn = run_button(
            "▶  Show donor layout",
            "Place each checked donor around the treated unit by great-circle\ndistance and compass bearing: where the counterfactual is\n"
            "borrowed from, which the weights alone do not say.\nNeeds the Latitude/Longitude columns above.",
        )
        self.spatial_btn.clicked.connect(self._run_spatial)
        gf.addRow(self.spatial_btn)

        # ---- Estimator
        est_box = QGroupBox("Estimator")
        ef = QFormLayout(est_box)
        ef.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.backend_combo = NoWheelComboBox()
        for name, tip in BACKEND_TIPS.items():
            self.backend_combo.addItem(name)
            idx = self.backend_combo.count() - 1
            self.backend_combo.setItemData(idx, tip, Qt.ItemDataRole.ToolTipRole)
            if name == "chronos" and not self._chronos_ok:
                self.backend_combo.model().item(idx).setEnabled(False)
                self.backend_combo.setItemData(
                    idx,
                    f"Needs the foundation extra: {chronos_why}",
                    Qt.ItemDataRole.ToolTipRole,
                )
        self.backend_combo.setToolTip("Which synthetic-control estimator to use.")
        self.backend_combo.currentTextChanged.connect(self._backend_changed)
        ef.addRow("Backend", self.backend_combo)
        ef.addRow(QLabel("Covariates (deweathered)"))
        self.scm_covariates = QListWidget()
        self.scm_covariates.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.scm_covariates.setMaximumHeight(110)
        self.scm_covariates.setToolTip(
            "Predictors used by the stage-1 deweathering of every unit.\n"
            "Used by the deweathered and jepa backends."
        )
        ef.addRow(self.scm_covariates)
        self.deweather_method_combo = NoWheelComboBox()
        self.deweather_method_combo.addItems(["dml", "crossfit", "standard"])
        self.deweather_method_combo.setToolTip(
            "Stage-1 deweathering engine for the deweathered backend."
        )
        ef.addRow("Deweather method", self.deweather_method_combo)
        self.spillover_combo = NoWheelComboBox()
        self.spillover_combo.setToolTip(
            "Column carrying donor exposure F_j(t) from the treated zone.\n"
            "Used by the transport backend only."
        )
        ef.addRow("Spillover exposure", self.spillover_combo)
        self.ml_backend_combo = NoWheelComboBox()
        self.ml_backend_combo.addItems(["flaml", "lightgbm"])
        ef.addRow("ML backend", self.ml_backend_combo)
        self.ml_budget = NoWheelSpinBox()
        self.ml_budget.setRange(1, 500)
        self.ml_budget.setValue(20)
        self.ml_budget.setSuffix("")
        self.ml_budget.setToolTip(
            "AutoML search trials per fit (flaml). Placebo tests refit many\ntimes — keep this small."
        )
        ef.addRow("Search trials", self.ml_budget)
        self.bayes_draws = NoWheelSpinBox()
        self.bayes_draws.setRange(100, 10_000)
        self.bayes_draws.setValue(1000)
        self.bayes_draws.setToolTip("Posterior draws per chain (bayesian backend).")
        ef.addRow("Draws", self.bayes_draws)
        self.fit_btn = run_button(
            "▶  Run synthetic control",
            "Fit the counterfactual for the treated unit and show\nobserved vs. synthetic, the effect path and donor weights.",
        )
        self.fit_btn.clicked.connect(self._run_fit)
        ef.addRow(self.fit_btn)

        # ---- Inference
        inf_box = QGroupBox("Inference")
        inf = QFormLayout(inf_box)
        inf.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.placebo_space_btn = run_button(
            "▶  Placebo in space",
            "Treat each donor as if it were treated; the real effect should\nstand out from the placebo distribution (permutation p-value).",
        )
        self.placebo_space_btn.clicked.connect(self._run_placebo_space)
        inf.addRow(self.placebo_space_btn)

        self.pt_min_pre = NoWheelSpinBox()
        self.pt_min_pre.setRange(5, 100_000)
        self.pt_min_pre.setValue(30)
        self.pt_min_pre.setToolTip("Minimum pre-period length (rows per unit) for a fake cutoff.")
        inf.addRow("Min pre-period", self.pt_min_pre)
        self.pt_every = NoWheelSpinBox()
        self.pt_every.setRange(1, 10_000)
        self.pt_every.setValue(7)
        self.pt_every.setToolTip("Place a fake cutoff every N time steps.")
        inf.addRow("Placebo every", self.pt_every)
        self.placebo_time_btn = run_button(
            "▶  Placebo in time",
            "Re-run the fit at fake earlier cutoffs; a real intervention shows\nan effect only after the true cutoff.",
        )
        self.placebo_time_btn.clicked.connect(self._run_placebo_time)
        inf.addRow(self.placebo_time_btn)

        self.pt_alpha = NoWheelDoubleSpinBox()
        self.pt_alpha.setRange(0.001, 0.5)
        self.pt_alpha.setSingleStep(0.01)
        self.pt_alpha.setDecimals(3)
        self.pt_alpha.setValue(0.05)
        self.pt_alpha.setToolTip("Significance level for the pre-trend slope test.")
        inf.addRow("Pre-trend level", self.pt_alpha)
        self.pretrend_btn = run_button(
            "▶  Pre-trend + event study",
            "Was the fit parallel before the intervention? A slope test on the\npre-cutoff residuals, with the effect path on the event-time axis.",
        )
        self.pretrend_btn.clicked.connect(self._run_pretrend)
        inf.addRow(self.pretrend_btn)

        self.conf_perm = NoWheelSpinBox()
        self.conf_perm.setRange(100, 20_000)
        self.conf_perm.setValue(1000)
        self.conf_perm.setToolTip("Sub-samples for the conformal null distribution.")
        inf.addRow("Conformal draws", self.conf_perm)
        self.conf_btn = run_button(
            "▶  Conformal interval",
            "A finite-sample 95 % interval for the average post-cutoff effect\n(sub-sampling null, Chernozhukov, Wüthrich & Zhu 2021).",
        )
        self.conf_btn.clicked.connect(self._run_conformal)
        inf.addRow(self.conf_btn)

        self.loo_btn = run_button(
            "▶  Leave-one-donor-out",
            "Refit the control leaving out each donor in turn: how far the\nweights and the effect move when one donor drops.",
        )
        self.loo_btn.clicked.connect(self._run_loo)
        inf.addRow(self.loo_btn)

        self.unc_method = NoWheelComboBox()
        self.unc_method.addItems(["jackknife", "bootstrap"])
        self.unc_method.setToolTip(
            "jackknife: leave one donor out.\nbootstrap: resample donors B times."
        )
        inf.addRow("Band method", self.unc_method)
        self.unc_b = NoWheelSpinBox()
        self.unc_b.setRange(10, 2000)
        self.unc_b.setValue(100)
        self.unc_b.setToolTip("Bootstrap replicates (ignored for jackknife).")
        inf.addRow("B", self.unc_b)
        self.unc_btn = run_button(
            "▶  Uncertainty bands",
            "Donor-resampling uncertainty bands around the effect path.",
        )
        self.unc_btn.clicked.connect(self._run_uncertainty)
        inf.addRow(self.unc_btn)

        self.all_btn = run_button(
            "▶  All units (batch)",
            "Fit a synthetic control for every unit and rank the post-cutoff\neffects — the treated unit should be an outlier.",
        )
        self.all_btn.clicked.connect(self._run_all_units)
        inf.addRow(self.all_btn)

        self._run_buttons = [
            self.fit_btn,
            self.placebo_space_btn,
            self.placebo_time_btn,
            self.pretrend_btn,
            self.conf_btn,
            self.loo_btn,
            self.unc_btn,
            self.all_btn,
            self.spatial_btn,
        ]

        self._backend_changed(self.backend_combo.currentText())

        # A page per step, as the main window's (._pages.StepPanel).
        from ._pages import StepPanel

        self.panel = StepPanel(
            [
                ("Data", (data_box, col_box)),
                ("Design", (design_box,)),
                ("Estimator", (est_box,)),
                ("Inference", (inf_box,)),
            ]
        )
        return self.panel

    def _build_action_bar(self) -> QWidget:
        bar = QWidget()
        h = QHBoxLayout(bar)
        h.setContentsMargins(4, 0, 4, 0)
        self.exp_btn = QPushButton("⬇  Export current tab data")
        self.exp_btn.setToolTip("Export the data behind the current tab as CSV.")
        self.exp_btn.clicked.connect(self._export_current)
        self.exp_btn.setEnabled(False)
        h.addWidget(self.exp_btn)
        h.addStretch(1)
        return bar

    def _build_tabs(self) -> QTabWidget:
        self.tabs = QTabWidget()
        # Pages on the window's own ground, as the toolbars above their figures are: a
        # framed pane drew them lighter, and each toolbar as a grey band across it.
        self.tabs.setDocumentMode(True)
        self.tab_panel = CanvasTab("Load a panel CSV to preview the outcome by unit.")
        self.tabs.addTab(self.tab_panel, "Panel")
        self.tab_fit = CanvasTab("Run the synthetic control to see observed vs. synthetic here.")
        self.tabs.addTab(self.tab_fit, "Fit")
        self.tab_checks = CanvasTab(
            "Run 'Pre-trend + event study', 'Conformal interval' or 'Leave-one-donor-out' "
            "to inspect the fit's inference here."
        )
        self.tabs.addTab(self.tab_checks, "Fit Checks")
        self.tab_pspace = CanvasTab(
            "Run 'Placebo in space' to test the effect against the donor distribution."
        )
        self.tabs.addTab(self.tab_pspace, "Placebo Space")
        self.tab_ptime = CanvasTab("Run 'Placebo in time' to test against fake earlier cutoffs.")
        self.tabs.addTab(self.tab_ptime, "Placebo Time")
        self.tab_unc = CanvasTab(
            "Run 'Uncertainty bands' for donor-resampling bands around the effect."
        )
        self.tabs.addTab(self.tab_unc, "Uncertainty")
        self.tab_all = CanvasTab("Run 'All units' to rank every unit's pseudo-effect.")
        self.tabs.addTab(self.tab_all, "All Units")
        self.tab_sim = CanvasTab(
            "Rank donors by similarity (Chronos-2) to compare every unit's pre-period with the treated unit's."
        )
        self.tabs.addTab(self.tab_sim, "Similarity")
        self.tab_spatial = CanvasTab(
            "Run 'Show donor layout' to see where the donors sit around the treated unit."
        )
        self.tabs.addTab(self.tab_spatial, "Spatial")
        self.tabs.currentChanged.connect(lambda i: self.exp_btn.setEnabled(i in self._tab_data))
        return self.tabs

    # ---------------------------------------------------------------- data
    def offer_main_data(self, df: pd.DataFrame) -> None:
        """Called by the main window so its dataset can be reused here."""
        self._main_df = df
        self.use_main_btn.setEnabled(self._panel_candidate(df) is not None)

    @staticmethod
    def _panel_candidate(df: pd.DataFrame) -> str | None:
        """Return a plausible unit column (repeated categorical), else None."""
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]) or c.lower() == "date":
                continue
            nun = df[c].nunique(dropna=True)
            if 3 <= nun <= max(3, len(df) // 4):
                return c
        return None

    def _use_main_data(self) -> None:
        if self._main_df is not None:
            self._ingest(self._main_df.copy(), "main-window data")

    def _open_csv(self) -> None:
        from normet.io.tables import read_table

        from ._panel_inputs import TABLE_FILTER

        path, _ = QFileDialog.getOpenFileName(self, "Open panel data", "", TABLE_FILTER)
        if not path:
            return
        try:
            df = read_table(path)
        except Exception as exc:  # noqa: BLE001 - a file pandas cannot read, said as it is
            QMessageBox.critical(self, "Failed to read the file", read_error(path, exc))
            return
        self._ingest(df, os.path.basename(path))

    def load_example(self, key: str = "synthetic") -> None:
        """An example panel (``SCM_EXAMPLES``), set up as its source sets it up."""
        if key == "ulez":
            self._load_ulez()
            return
        from ._examples import (
            SCM_EXAMPLE_CUTOFF,
            SCM_EXAMPLE_OUTCOME,
            SCM_EXAMPLE_TREATED,
            make_scm_example,
        )

        self._ingest(make_scm_example(), "Example panel (synthetic weekly SO₂)")
        # Reproduce the tutorial design out of the box.
        self.outcome_combo.setCurrentText(SCM_EXAMPLE_OUTCOME)
        self.treated_combo.setCurrentText(SCM_EXAMPLE_TREATED)
        self.cutoff_edit.setDate(QDate.fromString(SCM_EXAMPLE_CUTOFF, "yyyy-MM-dd"))
        self.statusBar().showMessage(
            "Example loaded — '2+26 cities' steps down ~35 % after 2015-10-23. Click ▶ Run synthetic control."
        )

    def _load_ulez(self) -> None:
        """The normet paper's ULEZ design (its README's): monthly deweathered NO₂, January
        2017 to February 2020 (before COVID-19), London Marylebone Road (MY1) treated from
        April 2019, the traffic sites with a complete record as donors."""
        import normet as nm

        df = nm.datasets.load_scm().query("'2017-01-01' <= date < '2020-03-01'")
        df = df[df["type"].str.contains("Traffic")]
        counts = df.dropna(subset=["NO2_dw"]).groupby("code").size()
        donors = [c for c in counts[counts == df["date"].nunique()].index if c != "MY1"]
        df = df[df["code"].isin([*donors, "MY1"])].reset_index(drop=True)
        self._ingest(df, SCM_EXAMPLES["ulez"][0])
        self.unit_combo.setCurrentText("code")
        self.outcome_combo.setCurrentText("NO2_dw")
        self._columns_changed()
        self.treated_combo.setCurrentText("MY1")
        self.cutoff_edit.setDate(QDate(2019, 4, 1))
        self._redraw_panel_tab()
        self.statusBar().showMessage(
            f"ULEZ design: MY1 against {len(donors)} traffic-site donors, cutoff April 2019. "
            "Click ▶ Run synthetic control."
        )

    def _ingest(self, df: pd.DataFrame, label: str) -> None:
        self.df = df
        self.result = None
        self.diagnostics = None
        self._tab_data.clear()

        self._updating = True
        date_cols = [
            c for c in df.columns if c.lower() in ("date", "datetime", "time", "timestamp")
        ]
        obj_cols = [
            c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and c not in date_cols
        ]
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]

        self.date_combo.clear()
        self.date_combo.addItems(date_cols + [c for c in df.columns if c not in date_cols])
        self.unit_combo.clear()
        self.unit_combo.addItems(obj_cols + [c for c in df.columns if c not in obj_cols])
        cand = self._panel_candidate(df)
        if cand:
            self.unit_combo.setCurrentText(cand)
        self.outcome_combo.clear()
        self.outcome_combo.addItems(num_cols)
        wn = next((c for c in num_cols if c.lower().endswith("wn")), None)
        if wn:
            self.outcome_combo.setCurrentText(wn)
        self.lat_combo.clear()
        self.lat_combo.addItems([c for c in num_cols if c.lower() in ("lat", "latitude")])
        self.lon_combo.clear()
        self.lon_combo.addItems(
            [c for c in num_cols if c.lower() in ("lon", "long", "longitude", "lng")]
        )
        self._updating = False

        self.file_label.setText(f"{label}\n{len(df):,} rows × {df.shape[1]} columns")
        self.file_label.setStyleSheet("")
        self._columns_changed()
        self.statusBar().showMessage(
            "Panel loaded — check the columns, pick treated unit and cutoff, then ▶ Run synthetic control."
        )
        # macOS returns focus to the parent (main) window after the file
        # dialog closes; keep the Studio in front.
        self.raise_()
        self.activateWindow()

    # ------------------------------------------------------------- selectors
    def _columns_changed(self, _text: str = "") -> None:
        if self._updating or self.df is None:
            return
        self._updating = True
        try:
            unit_col = self.unit_combo.currentText()
            date_col = self.date_combo.currentText()
            units: list[str] = []
            if unit_col in self.df.columns:
                units = [str(u) for u in pd.unique(self.df[unit_col].dropna())]
            self.treated_combo.clear()
            self.treated_combo.addItems(units)
            self._rebuild_donors()
            outcome_col = self.outcome_combo.currentText()
            self.scm_covariates.clear()
            self.spillover_combo.clear()
            if unit_col in self.df.columns:
                for c in self.df.columns:
                    self.spillover_combo.addItem(str(c))
                    if c in (date_col, unit_col, outcome_col):
                        continue
                    if not pd.api.types.is_numeric_dtype(self.df[c]):
                        continue
                    item = QListWidgetItem(str(c))
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(Qt.CheckState.Checked)
                    self.scm_covariates.addItem(item)

            if date_col in self.df.columns:
                dates = to_datetime_coerced(self.df[date_col]).dropna()
                if len(dates):
                    lo, hi = dates.min(), dates.max()
                    self.cutoff_edit.setDateRange(
                        QDate(lo.year, lo.month, lo.day), QDate(hi.year, hi.month, hi.day)
                    )
                    mid = lo + (hi - lo) * 0.6
                    self.cutoff_edit.setDate(QDate(mid.year, mid.month, mid.day))
        finally:
            self._updating = False
        self._sync_enabled()
        self._redraw_panel_tab()

    def _treated_changed(self, _text: str = "") -> None:
        if not self._updating:
            self._rebuild_donors()
            self._redraw_panel_tab()

    def _rebuild_donors(self) -> None:
        treated = self.treated_combo.currentText()
        unit_col = self.unit_combo.currentText()
        self.donor_list.clear()
        if self.df is None or unit_col not in self.df.columns:
            return
        for u in pd.unique(self.df[unit_col].dropna()):
            u = str(u)
            if u == treated:
                continue
            item = QListWidgetItem(u)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.donor_list.addItem(item)

    def _backend_changed(self, backend: str) -> None:
        is_ml = backend == "mlscm"
        is_bayes = backend == "bayesian"
        self.ml_backend_combo.setEnabled(is_ml)
        self.ml_budget.setEnabled(is_ml)
        self.bayes_draws.setEnabled(is_bayes)
        self.scm_covariates.setEnabled(backend in ("deweathered", "jepa"))
        self.deweather_method_combo.setEnabled(backend == "deweathered")
        self.spillover_combo.setEnabled(backend == "transport")
        for b in (self.placebo_space_btn, self.placebo_time_btn, self.unc_btn, self.all_btn):
            b.setEnabled(not is_bayes and self.df is not None and not self.runner.busy)
            if is_bayes:
                b.setToolTip(
                    "Placebo / batch inference is not available for the bayesian backend\n— it provides its own posterior credible bands."
                )

    # ------------------------------------------------------------ panel tab
    def _redraw_panel_tab(self, *_args) -> None:
        if self._updating or self.df is None:
            return
        date_col = self.date_combo.currentText()
        unit_col = self.unit_combo.currentText()
        outcome = self.outcome_combo.currentText()
        if not all(c in self.df.columns for c in (date_col, unit_col, outcome)):
            return
        import matplotlib.pyplot as plt

        d = self.df[[date_col, unit_col, outcome]].copy()
        d[date_col] = to_datetime_coerced(d[date_col])
        d = d.dropna(subset=[date_col])
        try:
            wide = d.pivot_table(index=date_col, columns=unit_col, values=outcome, aggfunc="mean")
        except Exception:
            return
        treated = self.treated_combo.currentText()

        fig, ax = plt.subplots(figsize=(8, 3.4))
        cols = list(wide.columns)
        for c in cols:
            if str(c) == treated:
                continue
            ax.plot(wide.index, wide[c], color=DONOR_COLOR, lw=0.6, alpha=0.45)
        if treated in map(str, cols):
            tc = next(c for c in cols if str(c) == treated)
            ax.plot(wide.index, wide[tc], color=TREATED_COLOR, lw=1.4, label=f"treated: {treated}")
            S.legend(ax, loc="upper right")
        cutoff = pd.Timestamp(self.cutoff_edit.date().toPython())
        S.cutoff_line(ax, cutoff)
        ax.set_ylabel(S.formula(outcome))
        ax.set_title(f"{S.formula(outcome)} by unit ({wide.shape[1]} units)")
        S.format_time_axis(ax)
        ax.margins(x=0)
        S.grid(ax)

        n_cells = wide.shape[0] * wide.shape[1]
        missing = float(wide.isna().sum().sum()) / n_cells * 100 if n_cells else 0.0
        pre_rows = int((wide.index < cutoff).sum())
        if missing > 10:
            verdict = (
                "warn",
                f"Unbalanced panel — {missing:.1f} % of (date × unit) cells are missing.",
            )
        elif pre_rows < 10:
            verdict = (
                "warn",
                f"Only {pre_rows} pre-cutoff time steps — move the cutoff later for a better fit.",
            )
        else:
            verdict = (
                "ok",
                f"Balanced panel: {wide.shape[1]} units × {wide.shape[0]} time steps, "
                f"{pre_rows} pre-cutoff ({missing:.1f} % missing).",
            )
        self.tab_panel.show_result(fig, verdict=verdict)
        self._tab_data[self.tabs.indexOf(self.tab_panel)] = wide
        self.exp_btn.setEnabled(self.tabs.currentIndex() in self._tab_data)

    # --------------------------------------------------------------- helpers
    def _design(self) -> dict | None:
        """Collect and validate the current design; None (with a dialog) if invalid."""
        if self.df is None:
            QMessageBox.information(self, "No data", "Load a panel CSV first.")
            return None
        date_col = self.date_combo.currentText()
        unit_col = self.unit_combo.currentText()
        outcome = self.outcome_combo.currentText()
        treated = self.treated_combo.currentText()
        donors = _checked(self.donor_list)
        if not treated:
            QMessageBox.information(self, "No treated unit", "Pick the treated unit.")
            return None
        if len(donors) < 2:
            QMessageBox.information(self, "Donor pool too small", "Tick at least two donor units.")
            return None
        cutoff = self.cutoff_edit.date().toString("yyyy-MM-dd")
        # The ``deweathered`` / ``transport`` backends read their meteorological
        # covariates and the spillover exposure from this frame. Selecting only
        # (date, unit, outcome) left those columns out, so a staged fit failed
        # on missing columns although the controls above were filled in.
        columns = [date_col, unit_col, outcome]
        for name in [*self._scm_covariates(), self.spillover_combo.currentText()]:
            if name and name in self.df.columns and name not in columns:
                columns.append(name)
        d = self.df[columns].copy()
        d[date_col] = to_datetime_coerced(d[date_col])
        d = d.dropna(subset=[date_col])
        d[unit_col] = d[unit_col].astype(str)
        return {
            "df": d,
            "date_col": date_col,
            "unit_col": unit_col,
            "outcome_col": outcome,
            "treated_unit": treated,
            "donors": donors,
            "cutoff_date": cutoff,
        }

    def _scm_covariates(self) -> list[str]:
        return _checked(self.scm_covariates)

    def _ml_kwargs(self) -> dict:
        ml_backend = self.ml_backend_combo.currentText()
        if ml_backend == "flaml":
            model_config = {
                "max_iter": self.ml_budget.value(),
                "metric": "r2",
                "estimator_list": ["lgbm"],
                "task": "regression",
            }
        else:
            model_config = None
        return {"backend": ml_backend, "model_config": model_config}

    def _infer_kwargs(self) -> dict:
        """kwargs forwarded to run_scm-based inference helpers."""
        backend = self.backend_combo.currentText()
        kw: dict = {"scm_backend": backend}
        if backend == "mlscm":
            kw.update(self._ml_kwargs())
        return kw

    def _sync_enabled(self) -> None:
        busy = self.runner.busy
        has_df = self.df is not None
        self.fit_btn.setEnabled(not busy and has_df)
        self.sim_btn.setEnabled(not busy and has_df and self._chronos_ok)
        self.sim_tick_btn.setEnabled(not busy and self._similarity is not None)
        is_bayes = self.backend_combo.currentText() == "bayesian"
        for b in (self.placebo_space_btn, self.placebo_time_btn, self.unc_btn, self.all_btn):
            b.setEnabled(not busy and has_df and not is_bayes)
        # These read the finished fit, or refit the classic SCM themselves: the
        # bayesian backend gives its own credible bands, but all three still work.
        self.pretrend_btn.setEnabled(not busy and has_df and self.result is not None)
        self.conf_btn.setEnabled(not busy and has_df and self.result is not None)
        self.loo_btn.setEnabled(not busy and has_df)
        self.spatial_btn.setEnabled(
            not busy
            and has_df
            and bool(self.lat_combo.currentText())
            and bool(self.lon_combo.currentText())
        )
        self.cancel_btn.setEnabled(busy)

    def _task_started(self, name: str) -> None:
        for b in self._run_buttons:
            b.setEnabled(False)
        self.cancel_btn.setEnabled(True)

    def _task_finished(self) -> None:
        self._sync_enabled()

    def _abandon(self) -> None:
        if self.runner.busy:
            self.runner.abandon()
            self.statusBar().showMessage(
                "Task abandoned — it finishes in the background and its result is discarded."
            )

    def _show_error(self, tb: str) -> None:
        QMessageBox.critical(self, "Task failed", tb.splitlines()[-1] if tb else "Unknown error")
        log.error("%s", tb)

    def _show_tab(self, tab: CanvasTab, data: pd.DataFrame | None = None) -> None:
        idx = self.tabs.indexOf(tab)
        if data is not None:
            self._tab_data[idx] = data
        self.tabs.setCurrentWidget(tab)
        self.exp_btn.setEnabled(idx in self._tab_data)

    def _export_current(self) -> None:
        data = self._tab_data.get(self.tabs.currentIndex())
        if data is None:
            QMessageBox.information(self, "Nothing to export", "Run this tab's analysis first.")
            return
        name = self.tabs.tabText(self.tabs.currentIndex()).strip("").lower().replace(" ", "_")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export data", f"normet_scm_{name}.csv", "CSV (*.csv)"
        )
        if path:
            data.to_csv(path)
            self.statusBar().showMessage(f"Saved {os.path.basename(path)}")
        self.raise_()
        self.activateWindow()

    # ------------------------------------------------------------------ fit
    def _run_fit(self) -> None:
        design = self._design()
        if design is None:
            return
        backend = self.backend_combo.currentText()
        ml_kwargs = self._ml_kwargs()
        draws = self.bayes_draws.value()

        def job():
            if backend == "chronos":
                from normet.causal import run_scm

                synth = run_scm(
                    design["df"],
                    date_col=design["date_col"],
                    unit_col=design["unit_col"],
                    outcome_col=design["outcome_col"],
                    treated_unit=design["treated_unit"],
                    donors=design["donors"],
                    cutoff_date=design["cutoff_date"],
                    scm_backend="chronos",
                )
                return {"synthetic": synth, "weights": None}, None
            if backend == "deweathered":
                from normet.causal import deweathered_scm

                res = deweathered_scm(
                    design["df"],
                    date_col=design["date_col"],
                    unit_col=design["unit_col"],
                    outcome_col=design["outcome_col"],
                    treated_unit=design["treated_unit"],
                    donors=design["donors"],
                    cutoff_date=design["cutoff_date"],
                    covariates=self._scm_covariates(),
                    deweather_method=self.deweather_method_combo.currentText(),
                    scm_backend="ascm",
                )
                return {
                    "synthetic": res.synthetic,
                    "weights": None,
                    "att": res.att,
                    "att_se_total": res.att_se_total,
                }, None
            if backend == "jepa":
                from normet.world_model import jepa_scm

                covariates = self._scm_covariates()
                if not covariates:
                    raise ValueError("the jepa backend needs the covariates ticked")
                res = jepa_scm(
                    design["df"],
                    date_col=design["date_col"],
                    unit_col=design["unit_col"],
                    outcome_col=design["outcome_col"],
                    met_cols=covariates,
                    treated_unit=design["treated_unit"],
                    donors=design["donors"],
                    cutoff_date=design["cutoff_date"],
                )
                return {
                    "synthetic": res.synthetic,
                    "weights": res.weights,
                    "att": res.att,
                    "att_se_total": res.att_hac_se,
                    "att_pct": res.att_pct,
                    "pre_rmspe": res.pre_rmspe,
                }, None
            if backend == "transport":
                from normet.causal import transport_adjusted_scm

                res = transport_adjusted_scm(
                    design["df"],
                    date_col=design["date_col"],
                    unit_col=design["unit_col"],
                    outcome_col=design["outcome_col"],
                    treated_unit=design["treated_unit"],
                    donors=design["donors"],
                    cutoff_date=design["cutoff_date"],
                    spillover_exposure=self.spillover_combo.currentText(),
                    scm_backend="ascm",
                )
                return {
                    "synthetic": res.synthetic,
                    "weights": None,
                    "att_naive": res.att_naive,
                    "att_debiased": res.att_debiased,
                }, None
            if backend == "mlscm":
                from normet.causal import mlscm

                synth = mlscm(
                    design["df"],
                    date_col=design["date_col"],
                    unit_col=design["unit_col"],
                    outcome_col=design["outcome_col"],
                    treated_unit=design["treated_unit"],
                    donors=design["donors"],
                    cutoff_date=design["cutoff_date"],
                    **ml_kwargs,
                )
                return {"synthetic": synth, "weights": None}, None
            if backend == "bayesian":
                from normet.causal import bayesian_scm

                return bayesian_scm(
                    design["df"],
                    date_col=design["date_col"],
                    unit_col=design["unit_col"],
                    outcome_col=design["outcome_col"],
                    treated_unit=design["treated_unit"],
                    donors=design["donors"],
                    cutoff_date=design["cutoff_date"],
                    draws=draws,
                ), None
            from normet.causal import BACKENDS

            fit = BACKENDS[backend]
            result = fit(
                df=design["df"],
                date_col=design["date_col"],
                unit_col=design["unit_col"],
                outcome_col=design["outcome_col"],
                treated_unit=design["treated_unit"],
                donors=design["donors"],
                cutoff_date=design["cutoff_date"],
            )
            # One more fit, of a series the donors cannot explain: what pre-cutoff
            # R² this design gives for nothing (see shuffled_pre_r2).
            try:
                shuffled = shuffled_pre_r2(fit, design)
            except Exception:
                log.exception("Shuffled pre-cutoff baseline failed")
                shuffled = None
            return result, shuffled

        self._last_design = design
        self.runner.submit(f"synthetic control ({backend})", job, self._fit_done, self._show_error)

    def _fit_done(self, payload: tuple[dict, float | None]) -> None:
        result, shuffled_r2 = payload
        self.result = result
        design = self._last_design
        cutoff = design["cutoff_date"]
        backend = self.backend_combo.currentText()

        from normet import scm_dashboard
        from normet.causal import scm_diagnostics

        try:
            self.diagnostics = scm_diagnostics(result, cutoff_date=cutoff)
        except Exception:
            log.exception("scm_diagnostics failed")
            self.diagnostics = None

        if backend == "bayesian":
            from normet import plot_bayesian_scm

            fig = plot_bayesian_scm(
                result, cutoff_date=cutoff, title=f"Bayesian SCM — {design['treated_unit']}"
            )
        else:
            fig = scm_dashboard(
                result,
                cutoff_date=cutoff,
                diagnostics=self.diagnostics,
                title=f"{design['treated_unit']} vs. synthetic ({backend})",
                ylabel=S.formula(design.get("outcome_col") or "Outcome"),
            )

        verdict = None
        lines = []
        header = rows = None
        if self.diagnostics:
            d = self.diagnostics
            verdict = fit_verdict(d, shuffled_r2)
            keys = [
                "pre_n",
                "pre_rmse",
                "pre_mae",
                "pre_r2",
                "post_n",
                "att",
                "att_cum",
                "post_rmse",
                "hhi",
                "effective_n_donors",
            ]
            header = ["Metric", "Value"]
            rows = [
                [_FIT_WORDS.get(k, k), f"{d[k]:.3f}" if isinstance(d.get(k), float) else d.get(k)]
                for k in keys
                if k in d
            ]
            if shuffled_r2 is not None:
                rows.append(["Pre-period R², donors shuffled", f"{shuffled_r2:.3f}"])
            lines = ["Next: run the Inference tools (left) to test significance."]
            if backend == "scm":
                lines.insert(
                    0,
                    "Its donor weights balance the ridge model's residuals only; they do not "
                    "say which donors the synthetic unit is made of.",
                )
            # The fit's own parallel-trends check: scm_diagnostics already ran
            # pre_trend_test on the fitted synthetic and keeps it under "pre_trend".
            pre_trend = self.diagnostics.get("pre_trend")
            if pre_trend:
                rows.extend(
                    [
                        ["Pre-trend slope (per step)", f"{pre_trend['slope']:+.4f}"],
                        ["Pre-trend slope p-value", f"{pre_trend['p_slope']:.4f}"],
                        ["Pre-trend RMPE drift", f"{pre_trend['rmpe_drift']:.3f}"],
                    ]
                )
                lines.append(pre_trend["verdict"])

        self.tab_fit.show_result(
            fig, verdict=verdict, lines=lines, header=header, rows=rows, own_words=True
        )
        self._show_tab(self.tab_fit, result.get("synthetic"))
        no_check = shuffled_r2 is not None and shuffled_r2 >= NO_CHECK_R2
        self.statusBar().showMessage(
            "Fit done — run Placebo in space: on this design the pre-cutoff overlap is no check."
            if no_check
            else "Fit done — check the pre-cutoff overlap, then run Placebo / Uncertainty "
            "for significance."
        )

    # ------------------------------------------------------------- inference
    def _run_placebo_space(self) -> None:
        design = self._design()
        if design is None:
            return
        kwargs = self._infer_kwargs()

        def job():
            from normet.causal import effect_bands_space, placebo_in_space, rmspe_ratio_test

            out = placebo_in_space(
                design["df"],
                date_col=design["date_col"],
                unit_col=design["unit_col"],
                outcome_col=design["outcome_col"],
                treated_unit=design["treated_unit"],
                donors=design["donors"],
                cutoff_date=design["cutoff_date"],
                **kwargs,
            )
            bands = effect_bands_space(out, level=0.95, method="quantile")
            # Abadie's RMSPE-ratio test is arithmetic on the same effects: it rides
            # on this run instead of taking its own.
            try:
                rmspe = rmspe_ratio_test(out, design["cutoff_date"])
            except Exception:
                log.exception("rmspe_ratio_test failed")
                rmspe = None
            return out, bands, rmspe

        self._last_design = design
        self.runner.submit("placebo in space", job, self._placebo_space_done, self._show_error)

    def _placebo_space_done(self, payload) -> None:
        out, bands, rmspe = payload
        design = self._last_design
        cutoff = pd.Timestamp(design["cutoff_date"])
        import matplotlib.pyplot as plt

        from normet.causal import plot_effect_with_bands

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
        placebos = out.get("placebos") or {}
        for name, dfp in placebos.items():
            eff = dfp["effect"] if "effect" in dfp.columns else dfp.iloc[:, 0]
            ax1.plot(dfp.index, eff, color=DONOR_COLOR, lw=0.6, alpha=0.45)
        tr = out["treated"]
        ax1.plot(tr.index, tr["effect"], color=TREATED_COLOR, lw=1.4, label="treated")
        S.cutoff_line(ax1, cutoff)
        S.zero_line(ax1)
        ax1.set_title(f"Placebo effects ({len(placebos)} donors)")
        ax1.set_ylabel("Effect (observed − synthetic)")
        S.legend(ax1, loc="upper left")
        S.grid(ax1)
        ax1.margins(x=0)
        plot_effect_with_bands(
            bands, cutoff_date=cutoff, title="Effect with 95 % placebo bands", ax=ax2
        )
        S.outer_ticks([ax1, ax2])

        p = out.get("p_value", float("nan"))
        if p == p and p <= 0.05:
            verdict = (
                "ok",
                f"Effect is significant against the placebo distribution (p = {p:.3f}).",
            )
        elif p == p and p <= 0.15:
            verdict = (
                "warn",
                f"Borderline significance (p = {p:.3f}) — more donors or a longer post-period would help.",
            )
        else:
            verdict = (
                "warn",
                f"Effect is not distinguishable from placebo variation (p = {p:.3f}).",
            )

        lines = None
        if rmspe is not None:
            n = len(rmspe["placebo_ratios"])
            lines = [
                "Abadie's RMSPE-ratio test (post/pre RMSPE): treated "
                f"{rmspe['treated_ratio']:.2f}, rank {rmspe['rank']} of {n + 1}, "
                f"p = {rmspe['p_value']:.3f}."
            ]
        self.tab_pspace.show_result(fig, verdict=verdict, lines=lines)
        self._show_tab(self.tab_pspace, bands)
        self.statusBar().showMessage("Placebo-in-space done.")

    # ------------------------------------------------- fit checks (the fit's inference)
    def _fit_or_none(self) -> dict | None:
        """The finished fit and its design, or None with a dialog asking for a fit."""
        if self.result is None or self._last_design is None:
            QMessageBox.information(
                self,
                "No fit yet",
                "Run the synthetic control first — these checks read its effect.",
            )
            return None
        return self._last_design

    def _run_pretrend(self) -> None:
        design = self._fit_or_none()
        if design is None:
            return
        alpha = self.pt_alpha.value()
        result = self.result

        def job():
            return _pre_trend_of(result, design["cutoff_date"], alpha=alpha)

        self.runner.submit("pre-trend test", job, self._pretrend_done, self._show_error)

    def _pretrend_done(self, pre: Any) -> None:
        design = self._last_design
        if design is None or self.result is None:
            return
        fig: Any = None
        try:
            from normet.causal import plot_event_study

            fig = plot_event_study(
                self.result["synthetic"],
                cutoff_date=pd.Timestamp(design["cutoff_date"]),
                title=f"Event study — {design['treated_unit']}",
            )
        except Exception:
            log.exception("plot_event_study failed")
        if pre is None:
            self.tab_checks.show_result(
                fig,
                verdict=(
                    "warn",
                    "The pre-trend test could not be computed for this fit "
                    "(too few finite pre-period residuals).",
                ),
            )
        else:
            rows = [
                ["Pre-period slope (per step)", f"{pre.slope:+.4f}"],
                ["Slope p-value", f"{pre.p_slope:.4f}"],
                ["RMPE drift (last third vs. first two)", f"{pre.rmpe_drift:.3f}"],
                ["Pre-period points", pre.n_periods],
            ]
            self.tab_checks.show_result(
                fig,
                verdict=pre_trend_banner(pre.verdict),
                header=["Statistic", "Value"],
                rows=rows,
                own_words=True,
            )
        self._show_tab(self.tab_checks, self.result.get("synthetic"))
        self.statusBar().showMessage("Pre-trend done.")

    def _run_conformal(self) -> None:
        design = self._fit_or_none()
        if design is None:
            return
        n_perm = self.conf_perm.value()
        result = self.result

        def job():
            from normet.causal import conformal_effect_interval

            return conformal_effect_interval(result, design["cutoff_date"], n_perm=n_perm)

        self.runner.submit("conformal interval", job, self._conformal_done, self._show_error)

    def _conformal_done(self, out: dict[str, float]) -> None:
        import matplotlib.pyplot as plt

        att, low, high = out["att"], out["low"], out["high"]
        p = out["p_value"]
        fig, ax = plt.subplots(figsize=(8, 2.2), layout="constrained")
        ax.plot([low, high], [0.5, 0.5], color=S.MODELLED, lw=4, solid_capstyle="round")
        ax.plot(att, 0.5, marker="o", ms=8, color=S.INK)
        S.zero_line(ax)
        ax.set_yticks([])
        ax.set_title(f"Conformal interval for the average post-cutoff effect (p = {p:.3f})")
        S.grid(ax)
        rows = [
            ["Mean effect (ATT)", f"{att:+.3f}"],
            ["95 % conformal interval", f"{low:+.3f} to {high:+.3f}"],
            ["p-value (H0: effect = 0)", f"{p:.3f}"],
            ["Post-cutoff points", out["n_post"]],
            ["Sub-samples", out["n_perm"]],
        ]
        self.tab_checks.show_result(
            fig,
            verdict=conformal_banner(out),
            header=["Statistic", "Value"],
            rows=rows,
            own_words=True,
        )
        self._show_tab(
            self.tab_checks,
            pd.DataFrame(
                {
                    "statistic": ["att", "low", "high", "p_value", "n_post", "n_perm"],
                    "value": [att, low, high, p, out["n_post"], out["n_perm"]],
                }
            ),
        )
        self.statusBar().showMessage("Conformal interval done.")

    def _run_loo(self) -> None:
        design = self._design()
        if design is None:
            return

        def job():
            from normet.causal import loo_weight_stability

            return loo_weight_stability(
                design["df"],
                date_col=design["date_col"],
                unit_col=design["unit_col"],
                outcome_col=design["outcome_col"],
                treated_unit=design["treated_unit"],
                cutoff_date=design["cutoff_date"],
                donors=design["donors"],
            )

        self.runner.submit("leave-one-donor-out", job, self._loo_done, self._show_error)

    def _loo_done(self, table: pd.DataFrame) -> None:
        if table is not None and not table.empty:
            import matplotlib.pyplot as plt

            t = table.sort_values("mean_abs_drift", ascending=True)
            fig, ax = plt.subplots(figsize=(8, max(3, 0.25 * len(t) + 1)), layout="constrained")
            y = np.arange(len(t))
            ax.barh(
                y,
                t["mean_abs_drift"].to_numpy(dtype=float),
                color=S.MODELLED,
                alpha=0.75,
                label="mean |Δw|",
            )
            ax.scatter(
                t["max_abs_drift"].to_numpy(dtype=float),
                y,
                marker="|",
                s=24,
                color=S.INK,
                label="max |Δw|",
            )
            ax.set_yticks(y)
            ax.set_yticklabels(t["dropped_donor"].astype(str), fontsize=7)
            ax.set_xlabel("Weight drift (absolute change in the remaining donors' weights)")
            ax.set_title("Leave-one-donor-out: weight drift by held-out donor")
            S.legend(ax)
            S.grid(ax)
            header = ["Donor left out", "Mean |Δw|", "Max |Δw|", "Effect shift (ATT)"]
            rows = [
                [
                    str(r.dropped_donor),
                    f"{r.mean_abs_drift:.3f}",
                    f"{r.max_abs_drift:.3f}",
                    f"{r.effect_shift:+.3f}",
                ]
                for r in table.sort_values("max_abs_drift", ascending=False).itertuples()
            ]
            self.tab_checks.show_result(
                fig, verdict=loo_banner(table), header=header, rows=rows, own_words=True
            )
            self._show_tab(self.tab_checks, table)
        else:
            self.tab_checks.show_result(None, verdict=loo_banner(table))
            self._show_tab(self.tab_checks)
        self.statusBar().showMessage("Leave-one-donor-out done.")

    def _run_placebo_time(self) -> None:
        design = self._design()
        if design is None:
            return
        kwargs = self._infer_kwargs()
        min_pre = self.pt_min_pre.value()
        every = self.pt_every.value()

        def job():
            from normet.causal import effect_bands_time, placebo_in_time

            out = placebo_in_time(
                design["df"],
                date_col=design["date_col"],
                unit_col=design["unit_col"],
                outcome_col=design["outcome_col"],
                treated_unit=design["treated_unit"],
                donors=design["donors"],
                cutoff_date=design["cutoff_date"],
                min_pre_period=min_pre,
                placebo_every=every,
                **kwargs,
            )
            if not out.get("placebos"):
                return out, None
            bands = effect_bands_time(out, level=0.95, method="quantile", return_segments=True)
            return out, bands

        self._last_design = design
        self.runner.submit("placebo in time", job, self._placebo_time_done, self._show_error)

    def _placebo_time_done(self, payload) -> None:
        out, bands_dict = payload
        design = self._last_design
        cutoff = pd.Timestamp(design["cutoff_date"])
        if bands_dict is None:
            # Each fake cutoff needs the full post-period to fit before the
            # true cutoff, so it is only feasible when the cutoff sits late
            # in the sample.
            tr = out["treated"]
            n_post = int((tr.index >= cutoff).sum())
            self.tab_ptime.show_result(
                None,
                verdict=(
                    "warn",
                    f"No valid fake cutoffs: the {n_post}-step post-period must fit entirely "
                    f"before the true cutoff (with ≥ {self.pt_min_pre.value()} pre steps).",
                ),
                lines=[
                    "Reduce 'Min pre-period', or use placebo-in-time only when the cutoff "
                    "lies in the later part of the sample. Placebo-in-space (above) does "
                    "not have this constraint."
                ],
            )
            self._show_tab(self.tab_ptime)
            self.statusBar().showMessage("Placebo-in-time: no valid fake cutoffs for this design.")
            return
        import matplotlib.pyplot as plt

        from normet.causal import plot_effect_with_bands

        bands = bands_dict["bands"].copy()
        tr = out["treated"]
        post_eff = tr.loc[tr.index >= cutoff, "effect"].to_numpy()
        k = min(len(bands), len(post_eff))
        bands = bands.iloc[:k]
        bands["effect"] = post_eff[:k]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5))
        seg = bands_dict.get("segments")
        if seg is not None:
            for c in seg.columns:
                ax1.plot(seg.index, seg[c], color=DONOR_COLOR, lw=0.6, alpha=0.45)
        ax1.plot(bands.index, bands["effect"], color=TREATED_COLOR, lw=1.4, label="true cutoff")
        S.zero_line(ax1)
        ax1.set_title(
            f"Event-time effects: true cutoff vs. {len(bands_dict.get('cutoffs', []))} fake cutoffs"
        )
        ax1.set_xlabel("Event time (steps after cutoff)")
        ax1.set_ylabel("Effect (observed − synthetic)")
        S.legend(ax1, loc="upper left")
        S.grid(ax1)
        ax1.margins(x=0)
        plot_effect_with_bands(
            bands, cutoff_date=None, title="Effect with 95 % placebo-in-time bands", ax=ax2
        )

        p = out.get("p_value", float("nan"))
        n_plc = len(out.get("placebos") or {})
        min_p = 1.0 / (n_plc + 1) if n_plc else float("nan")
        if p == p and p <= 0.05:
            verdict = ("ok", f"Post-cutoff effect is significant vs. fake cutoffs (p = {p:.3f}).")
        elif p == p and abs(p - min_p) < 1e-9:
            verdict = (
                "warn",
                f"Effect is the largest among all {n_plc} fake cutoffs (p = {p:.3f} — the smallest "
                f"achievable with {n_plc} placebos; lower 'Placebo every' for more resolution).",
            )
        elif p == p:
            verdict = ("warn", f"Effect is not clearly larger than at fake cutoffs (p = {p:.3f}).")
        else:
            verdict = (
                "warn",
                "Too few valid fake cutoffs for a p-value — lower 'Min pre-period' or 'Placebo every'.",
            )

        self.tab_ptime.show_result(fig, verdict=verdict)
        self._show_tab(self.tab_ptime, bands)
        self.statusBar().showMessage("Placebo-in-time done.")

    def _run_uncertainty(self) -> None:
        design = self._design()
        if design is None:
            return
        kwargs = self._infer_kwargs()
        method = self.unc_method.currentText()
        n_b = self.unc_b.value()

        def job():
            from normet.causal import uncertainty_bands

            return uncertainty_bands(
                design["df"],
                date_col=design["date_col"],
                unit_col=design["unit_col"],
                outcome_col=design["outcome_col"],
                treated_unit=design["treated_unit"],
                donors=design["donors"],
                cutoff_date=design["cutoff_date"],
                method=method,
                B=n_b,
                **kwargs,
            )

        self._last_design = design
        self.runner.submit(
            f"uncertainty bands ({method})", job, self._uncertainty_done, self._show_error
        )

    def _uncertainty_done(self, out: dict) -> None:
        design = self._last_design
        method = self.unc_method.currentText()
        if out.get("low") is None:
            self.tab_unc.show_result(
                None,
                verdict=(
                    "warn",
                    "Not enough successful donor-resampled fits to form bands — "
                    "try the other method or more donors.",
                ),
            )
            self._show_tab(self.tab_unc)
            return
        from normet.causal import plot_uncertainty_bands

        from ._widgets import as_figure

        ret = plot_uncertainty_bands(
            out, cutoff_date=design["cutoff_date"], title=f"Effect with {method} bands"
        )
        fig = as_figure(ret)

        tr, low, high = out["treated"], out["low"], out["high"]
        post = tr.index >= pd.Timestamp(design["cutoff_date"])
        eff = tr.loc[post, "effect"]
        sig = ((low[post] > 0) | (high[post] < 0)).mean() * 100
        verdict = (
            "ok" if sig >= 50 else "warn",
            f"Mean post-cutoff effect {eff.mean():+.2f}; bands exclude zero on "
            f"{sig:.0f} % of post-cutoff days ({method}).",
        )
        export = pd.DataFrame({"effect": tr["effect"], "low": low, "high": high})
        self.tab_unc.show_result(fig, verdict=verdict)
        self._show_tab(self.tab_unc, export)
        self.statusBar().showMessage("Uncertainty bands done.")

    def _run_similarity(self) -> None:
        """Rank the other units by Chronos-2 similarity to the treated unit, pre-period only."""
        if self.df is None:
            return
        from . import _chronos

        treated = self.treated_combo.currentText()
        if not treated:
            QMessageBox.information(self, "No treated unit", "Pick the treated unit.")
            return
        args = (
            self.df,
            self.date_combo.currentText(),
            self.unit_combo.currentText(),
            self.outcome_combo.currentText(),
            treated,
            self.cutoff_edit.date().toString("yyyy-MM-dd"),
        )
        self.runner.submit(
            "donor similarity (chronos-2)",
            _chronos.donor_similarity,
            self._similarity_done,
            self._show_error,
            *args,
        )

    def _similarity_done(self, sim: pd.DataFrame) -> None:
        import matplotlib.pyplot as plt

        self._similarity = sim
        unit_col = sim.columns[0]
        top = sim.head(25).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6, max(3.0, 0.2 * len(top))))
        ax.barh(top[unit_col].astype(str), top["similarity"], color=S.COMPONENT, height=0.65)
        ax.set_xlabel(
            f"Similarity to {self.treated_combo.currentText()} before the cutoff (cosine)"
        )
        ax.set_title("Units ranked by Chronos-2 embedding similarity")
        S.grid(ax, axis="x")
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        self.tab_sim.show_result(
            fig,
            lines=[
                f"{len(sim)} units compared on the record before "
                f"{self.cutoff_edit.date().toString('yyyy-MM-dd')} only. Similar dynamics, "
                "not levels: the synthetic control still sets each donor's weight.",
            ],
            header=[str(unit_col), "Similarity"],
            rows=[[u, f"{v:.3f}"] for u, v in sim.head(15).itertuples(index=False)],
        )
        self._show_tab(self.tab_sim, sim)
        self._sync_enabled()

    def _tick_most_similar(self) -> None:
        if self._similarity is None:
            return
        keep = set(self._similarity.iloc[: self.sim_keep.value(), 0].astype(str))
        for i in range(self.donor_list.count()):
            item = self.donor_list.item(i)
            item.setCheckState(
                Qt.CheckState.Checked if item.text() in keep else Qt.CheckState.Unchecked
            )

    def _run_spatial(self) -> None:
        """Place the checked donors around the treated unit by distance and bearing."""
        if self.df is None:
            return
        treated = self.treated_combo.currentText()
        if not treated:
            QMessageBox.information(self, "No treated unit", "Pick the treated unit.")
            return
        lat_col = self.lat_combo.currentText()
        lon_col = self.lon_combo.currentText()
        if not lat_col or not lon_col:
            QMessageBox.information(
                self,
                "No coordinates",
                "The Spatial tab needs the panel's latitude and longitude columns —\n"
                "pick them in the Columns group.",
            )
            return
        donors = _checked(self.donor_list)
        if not donors:
            QMessageBox.information(self, "No donors", "Tick at least one donor in the pool.")
            return
        unit_col = self.unit_combo.currentText()
        weights = None
        if isinstance(self.result, dict) and self.result.get("weights") is not None:
            weights = self.result["weights"]
        self.runner.submit(
            "donor spatial layout",
            donor_layout,
            self._spatial_done,
            self._show_error,
            self.df,
            unit_col,
            treated,
            donors,
            lat_col,
            lon_col,
            weights,
        )

    def _spatial_done(self, payload: tuple[pd.DataFrame, dict]) -> None:
        import matplotlib.pyplot as plt

        table, s = payload
        treated = self.treated_combo.currentText()
        # Each donor as an (east, north) offset vector from the treated unit,
        # which is what a compass reading means on the ground.
        rad = np.deg2rad(table["bearing_deg"].to_numpy(dtype=float))
        d = table["distance_km"].to_numpy(dtype=float)
        east = d * np.sin(rad)
        north = d * np.cos(rad)
        finite = np.isfinite(d)

        fig, ax = plt.subplots(figsize=(6, 5))
        if "weight" in table.columns:
            w = table["weight"].abs().to_numpy(dtype=float)
            w_f = w[finite]
            wmax = float(np.nanmax(w_f)) if w_f.size and np.isfinite(w_f).any() else 0.0
            sizes = 30 + (
                230.0 * np.where(np.isfinite(w_f) & (w_f > 0), w_f, 0.0) / wmax if wmax > 0 else 0.0
            )
            ax.scatter(
                east[finite],
                north[finite],
                s=sizes,
                color=S.COMPONENT,
                alpha=0.85,
                edgecolor="white",
                zorder=3,
            )
        else:
            ax.scatter(
                east[finite],
                north[finite],
                s=60,
                color=S.COMPONENT,
                alpha=0.85,
                edgecolor="white",
                zorder=3,
            )
        for i, donor in enumerate(table.index):
            if finite[i]:
                ax.annotate(
                    str(donor),
                    (east[i], north[i]),
                    xytext=(4, 3),
                    textcoords="offset points",
                    fontsize=7,
                    color="0.35",
                )
        ax.scatter([0], [0], marker="*", s=220, color=S.INK, zorder=5)
        scale = max(
            float(np.nanmax(np.abs(east[finite]))) if finite.any() else 0.0,
            float(np.nanmax(np.abs(north[finite]))) if finite.any() else 0.0,
            1.0,
        )
        for a in range(0, 360, 45):  # the compass sectors, as faint spokes
            r = np.deg2rad(a)
            ax.plot([0, scale * np.sin(r)], [0, scale * np.cos(r)], color="0.85", lw=0.8, zorder=1)
        for label, (fx, fy) in {
            "N": (0, 1.12),
            "S": (0, -1.18),
            "E": (1.16, -0.04),
            "W": (-1.18, -0.04),
        }.items():
            ax.text(
                fx * scale, fy * scale, label, ha="center", va="center", fontsize=8, color="0.4"
            )
        if "weight" in table.columns and wmax > 0:
            handles = [
                plt.Line2D(
                    [],
                    [],
                    marker="o",
                    ls="",
                    ms=6 + 8 * f,
                    color=S.COMPONENT,
                    label=f"weight {f:.0%} of max",
                )
                for f in (0.5, 1.0)
            ]
            ax.legend(handles=handles, loc="best", fontsize=7)
        ax.set_aspect("equal")
        ax.set_xlabel("east (km)")
        ax.set_ylabel("north (km)")
        ax.set_title(f"Donor layout around {treated}")
        S.grid(ax)

        missing = int(s["n_donors_missing"])
        lines = [
            f"{int(s['n_donors_placed'])} of {len(table)} donors placed"
            + (f" — {missing} without a coordinate fix." if missing else "."),
        ]
        if np.isfinite(s["centroid_offset_km"]):
            lines.append(
                f"Pool centroid {s['centroid_offset_km']:.0f} km from the treated unit at "
                f"bearing {s['centroid_bearing_deg']:.0f}°; the donors span "
                f"{s['sector_fraction']:.0%} of the compass."
            )
        lines.append(
            "A reading of where the counterfactual is borrowed from — the weights say "
            "how much each donor contributes, this says where they sit."
        )
        cols = ["donor", "distance_km", "bearing_deg", "sector"] + (
            ["weight"] if "weight" in table.columns else []
        )
        rows = []
        for t in table.itertuples(index=True):
            row = [
                str(t.Index),
                "" if not np.isfinite(t.distance_km) else f"{t.distance_km:.0f}",
                "" if not np.isfinite(t.bearing_deg) else f"{t.bearing_deg:.0f}°",
                str(t.sector),
            ]
            if "weight" in table.columns:
                row.append("" if not np.isfinite(t.weight) else f"{t.weight:.3f}")
            rows.append(row)
        self.tab_spatial.show_result(fig, lines=lines, header=cols, rows=rows)
        self._show_tab(self.tab_spatial, table)
        self._sync_enabled()

    def _run_all_units(self) -> None:
        design = self._design()
        if design is None:
            return
        kwargs = self._infer_kwargs()

        def job():
            from normet.causal import scm_all

            return scm_all(
                design["df"],
                date_col=design["date_col"],
                unit_col=design["unit_col"],
                outcome_col=design["outcome_col"],
                donors=None,  # every unit uses all others as donors
                cutoff_date=design["cutoff_date"],
                **kwargs,
            )

        self._last_design = design
        self.runner.submit("all units (batch)", job, self._all_units_done, self._show_error)

    def _all_units_done(self, df_all: pd.DataFrame) -> None:
        design = self._last_design
        cutoff = pd.Timestamp(design["cutoff_date"])
        unit_col, date_col = design["unit_col"], design["date_col"]
        treated = design["treated_unit"]
        import matplotlib.pyplot as plt

        post = df_all[pd.to_datetime(df_all[date_col]) >= cutoff]
        att = post.groupby(unit_col)["effect"].mean().sort_values()

        fig, ax = plt.subplots(figsize=(6, max(3.0, 0.2 * len(att))))
        colors = [TREATED_COLOR if str(u) == treated else DONOR_COLOR for u in att.index]
        ax.barh([str(u) for u in att.index], att.values, color=colors, height=0.65)
        ax.axvline(0, color=S.REFERENCE, lw=0.6)
        ax.set_xlabel("Post-cutoff mean effect (observed − synthetic)")
        ax.set_title("Pseudo-effects: every unit fitted as if treated")
        S.grid(ax, axis="x")
        ax.tick_params(axis="y", length=0)
        if len(att) > 40:  # a long batch: one step below the tick labels, so each fits
            ax.tick_params(axis="y", labelsize=S.SMALL_SIZE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

        rank = int((att.abs() >= abs(att.get(treated, float("nan")))).sum())
        n = len(att)
        pseudo_p = rank / n if n else float("nan")
        if treated in att.index and pseudo_p <= 0.1:
            verdict = (
                "ok",
                f"'{treated}' has the #{rank} largest |effect| of {n} units (pseudo-p ≈ {pseudo_p:.2f}).",
            )
        elif treated in att.index:
            verdict = (
                "warn",
                f"'{treated}' ranks #{rank} of {n} by |effect| (pseudo-p ≈ {pseudo_p:.2f}) — weak evidence.",
            )
        else:
            verdict = ("warn", "Treated unit missing from the batch results.")

        table = att.rename("ATT").reset_index()
        self.tab_all.show_result(
            fig,
            verdict=verdict,
            header=[unit_col, "ATT"],
            rows=[
                [str(u), f"{v:+.3f}"] for u, v in att.sort_values(key=abs, ascending=False).items()
            ][:12],
        )
        self._show_tab(self.tab_all, table)
        self.statusBar().showMessage("Batch run done — the treated unit should be an outlier.")

    # ------------------------------------------------------------------ misc
    def closeEvent(self, event) -> None:  # noqa: N802
        self.runner.shutdown()
        super().closeEvent(event)
