"""Synthetic Control (SCM) Studio — counterfactual analysis on panel data."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from PySide6 import QtCore as Qc
from PySide6 import QtWidgets as Qw

from normet.utils._time import to_datetime_coerced
from normet.viz import style as S

from ._clock import TaskClock
from ._errors import read_error
from ._lists import ALL_TIP, _fill_checklist, _toggle_all
from ._widgets import (
    CanvasTab,
    cfg,
    hbox,
    hint_label,
    init_studio_chrome,
    make_btn,
    make_checklist,
    make_combo,
    make_form,
    make_spin,
    vbox,
)
from .workers import TaskRunner

log = logging.getLogger(__name__)
TREATED_COLOR, DONOR_COLOR, NO_CHECK_R2 = S.MODELLED, S.NEUTRAL, 0.5
BACKEND_TIPS = {
    # 1. Primary canonical panel estimators
    "ascm": "Ridge ASCM (Ben-Michael 2021) — recommended default, leak-free time-blocked CV.",
    "sdid": "Synthetic DiD (Arkhangelsky 2021) — joint unit + pre-period time weights.",
    "mcnnm": "Matrix-completion (MC-NNM, Athey 2021) — unbalanced panels & multi-factor baselines.",
    "did": "Difference-in-differences baseline (uniform donor & time weights).",
    # 2. Two-stage physical & meteorological coupling pipelines
    "deweathered": "Two-stage deweather-then-SCM pipeline, propagating meteorological + matching uncertainty.",
    "transport": "Downwind spillover-adjusted SCM pipeline (needs a plume exposure column).",
    # 3. Optional / experimental extensions
    "chronos": "Zero-shot Chronos SCM (covariate-conditioned foundation model) — needs foundation extra.",
    "bayesian": "Optional Bayesian Dirichlet simplex SCM — needs pymc, gives posterior credible bands.",
}
SCM_EXAMPLES = {
    "ulez": (
        "London ULEZ, monthly NO₂ (2017–2020)",
        "The normet paper's case study: London Marylebone Road against UK traffic sites, the Ultra Low Emission Zone from April 2019.",
    ),
    "synthetic": (
        "Synthetic weekly SO₂ panel (2015–2016)",
        "A ~35 % step-down in the treated unit ('2+26 cities') from 2015-10-23 -- reproduces the tutorial.",
    ),
}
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


_NO_BAYES = "Placebo / batch inference is not available for the bayesian backend\n— it provides its own posterior credible bands."


def _design_kw(design: dict, *, include_treated: bool = True) -> dict[str, Any]:
    kw = {k: design[k] for k in ("date_col", "unit_col", "outcome_col", "cutoff_date")}
    return (
        {**kw, "treated_unit": design["treated_unit"], "donors": design["donors"]}
        if include_treated
        else kw
    )


def shuffled_pre_r2(fit: Callable[..., Any], design: dict, seed: int = 7_654_321) -> float:
    from normet.causal import scm_diagnostics

    d, outcome = design["df"].copy(), design["outcome_col"]
    pre = (
        (d[design["unit_col"]] == design["treated_unit"])
        & (pd.to_datetime(d[design["date_col"]]) < pd.Timestamp(design["cutoff_date"]))
        & d[outcome].notna()
    )
    d.loc[pre, outcome] = np.random.default_rng(seed).permutation(d.loc[pre, outcome].to_numpy())
    return float(
        scm_diagnostics(fit(df=d, **_design_kw(design)), cutoff_date=design["cutoff_date"])[
            "pre_r2"
        ]
    )


def fit_verdict(diagnostics: dict, shuffled_r2: float | None = None) -> tuple[str, str]:
    pre_r2, att = diagnostics.get("pre_r2", float("nan")), diagnostics.get("att", float("nan"))
    if shuffled_r2 is not None and shuffled_r2 >= NO_CHECK_R2:
        return (
            "warn",
            f"ATT = {att:+.2f}. The pre-treatment fit (R² = {pre_r2:.2f}) is no check on this design: with the treated unit's pre-cutoff values shuffled it still fits R² = {shuffled_r2:.2f}. Judge the effect by Placebo in space, and by whether other estimators agree.",
        )
    if pre_r2 >= 0.8:
        return "ok", f"Good pre-treatment fit (R² = {pre_r2:.2f}) — ATT = {att:+.2f}."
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
    try:
        from normet.causal import pre_trend_test

        return pre_trend_test(result, cutoff_date, alpha=alpha)
    except Exception:
        log.exception("pre_trend_test failed")
        return None


def pre_trend_banner(verdict: str) -> tuple[str, str]:
    head = verdict.split(":", 1)[0].strip()
    return ("ok" if head == "ok" else "error" if head == "fail" else "warn"), verdict


def _fmt_p(p: Any) -> str:
    """Format a p-value for prose without ever printing 'p = 0.000'."""
    v = float(p)
    if v != v:
        return "= nan"
    return "< 0.001" if v < 0.001 else f"= {v:.3f}"


def _fmt_p_val(p: Any) -> str:
    """Format a bare p-value for table cells without printing '0.000'."""
    v = float(p)
    if v != v:
        return "nan"
    return "< 0.001" if v < 0.001 else f"{v:.3f}"


def _fmt_signed(v: Any) -> str:
    """Format a signed effect size (ATT / CI) without losing significant figures."""
    x = float(v)
    if x == 0.0:
        return "0"
    ax = abs(x)
    if ax < 1.0:
        return f"{x:+.3g}"
    if ax < 100.0:
        return f"{x:+.2f}"
    if ax < 1000.0:
        return f"{x:+.1f}"
    return f"{x:+,.0f}"


def conformal_banner(out: dict[str, Any]) -> tuple[str, str]:
    p = out["p_value"]
    if not np.isfinite(p):
        return (
            "warn",
            "Inference unavailable. The effect path does not support a significance test.",
        )
    kind = "conformal" if out.get("refit") else "Student-t"
    return (
        ("ok" if p <= 0.05 else "warn"),
        f"The average post-cutoff effect is {'significant' if p <= 0.05 else 'not significant'} (p {_fmt_p(p)}): 95 % {kind} interval {_fmt_signed(out['low'])} to {_fmt_signed(out['high'])} (ATT = {_fmt_signed(out['att'])}).",
    )


def loo_banner(table: pd.DataFrame) -> tuple[str, str]:
    if table is None or table.empty:
        return "warn", "Leave-one-donor-out needs at least three donors: each refit keeps the rest."
    worst = table.sort_values("max_abs_drift", ascending=False).iloc[0]
    return (
        ("ok" if float(worst["max_abs_drift"]) < 0.1 else "warn"),
        f"Dropping {worst['dropped_donor']} moves a single weight by {float(worst['max_abs_drift']):.3f} (mean {float(worst['mean_abs_drift']):.3f}).",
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
    from normet.causal.spatial import donor_spatial_summary, spatial_summary

    table = donor_spatial_summary(
        df, donors, treated, unit_col=unit_col, lat_col=lat_col, lon_col=lon_col, weights=weights
    )
    return table, spatial_summary(table, n_donors=len(donors))


def _checked(widget: Qw.QListWidget) -> list[str]:
    return [
        widget.item(i).text()
        for i in range(widget.count())
        if widget.item(i).checkState() == Qc.Qt.CheckState.Checked
    ]


class SCMWindow(Qw.QMainWindow):
    def __init__(self, parent: Qw.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Normet — Synthetic Control Studio")
        self.resize(1340, 880)
        self._fit_design: dict | None = None  # the design and backend of self.result
        self._similarity_for, self._spatial_for = ("", ""), ""
        self._own_tips: dict[Any, str] = {}
        self.df = self._main_df = self.result = self.diagnostics = self._last_design = (
            self._similarity
        ) = None
        self._tab_data: dict[int, pd.DataFrame] = {}
        self._updating = False
        self.runner = cfg(
            TaskRunner(self), on={"started": self._task_started, "finished": self._task_finished}
        )
        self.task_clock = TaskClock(self, self.runner)
        panel = self._build_panel()
        init_studio_chrome(
            self,
            panel,
            self._build_action_bar(),
            self._build_tabs(),
            sizes=[self.panel.least_width, 970],
            status="Open a long panel (date, unit, outcome), or load an example from the File menu.",
            cancel_tip="Abandon the running task: the UI unlocks now and the result is\ndiscarded when the background computation eventually finishes.",
            collapsible=False,
        )
        self._build_menu()
        self._sync_enabled()

    def _build_menu(self) -> None:
        fm = self.menuBar().addMenu("&File")
        fm.addAction("&Open Data…", self._open_csv).setShortcut("Ctrl+O")
        ex_menu = fm.addMenu("Load &Example")
        for key, (title, tip) in SCM_EXAMPLES.items():
            ex_menu.addAction(title, lambda k=key: self.load_example(k)).setToolTip(tip)
        ex_menu.setToolTipsVisible(True)
        fm.addSeparator()
        fm.addAction("&Close", self.close).setShortcut("Ctrl+W")

    def _build_panel(self) -> Qw.QWidget:
        from . import _chronos
        from ._pages import StepPanel

        data_box = Qw.QGroupBox("Panel data")
        self.use_main_btn = make_btn(
            "Use main-window data",
            self._use_main_data,
            enabled=False,
            tip="Bring over the dataset loaded in the main window\n(needs a unit column with several distinct values).",
        )
        self.file_label = hint_label("No panel loaded", small=False)
        vbox(
            make_btn(
                "Open Data…",
                self._open_csv,
                tip="A long panel: one row per (date, unit) with the outcome in a column -- CSV or other delimited text, Excel, Parquet, Feather or JSON. The examples are under File → Load Example.",
            ),
            self.use_main_btn,
            self.file_label,
            parent=data_box,
            margins=(8, 8, 8, 8),
        )

        col_box = Qw.QGroupBox("Columns")
        cf = make_form(col_box)
        self.date_combo, self.unit_combo = (
            make_combo(on_change=self._columns_changed),
            make_combo(on_change=self._columns_changed),
        )
        self.outcome_combo = make_combo(
            on_change=self._redraw_panel_tab,
            tip="Tip: use a meteorologically normalised outcome (e.g. SO2wn from\nthe Normalise step) so meteorological differences don't\nmasquerade as effects.",
        )
        self.lat_combo = make_combo(
            tip="Optional: the unit's latitude column. Needed only for the\nSpatial tab (donor layout around the treated unit)."
        )
        self.lon_combo = make_combo(
            tip="Optional: the unit's longitude column. Needed only for the\nSpatial tab (donor layout around the treated unit)."
        )
        for lbl, w in (
            ("Date", self.date_combo),
            ("Unit", self.unit_combo),
            ("Outcome", self.outcome_combo),
            ("Latitude", self.lat_combo),
            ("Longitude", self.lon_combo),
        ):
            cf.addRow(lbl, w)

        design_box = Qw.QGroupBox("Design")
        gf = make_form(design_box)
        self.treated_combo = make_combo(
            on_change=self._treated_changed, tip="The unit that received the intervention."
        )
        self.cutoff_edit = cfg(
            Qw.QDateEdit(),
            calendarPopup=True,
            displayFormat="yyyy-MM-dd",
            toolTip="Intervention date: the synthetic control is fitted on data before it.",
            on={"dateChanged": lambda _d: self._redraw_panel_tab()},
        )
        self.donor_list = make_checklist(
            min_h=120, max_h=170, tip="Untreated units used to build the synthetic counterfactual."
        )
        chronos_ok, chronos_why = _chronos.chronos_availability()
        self._chronos_ok = chronos_ok
        self.sim_btn = make_btn(
            "Rank donors by similarity (Chronos)",
            self._run_similarity,
            tip="Embed every unit's outcome before the cutoff with Chronos and rank the\nothers by how alike their dynamics are to the treated unit's (cosine).\nOnly the pre-period is read, so the effect cannot leak into the choice."
            if chronos_ok
            else f"Needs the foundation extra: {chronos_why}",
        )
        self.sim_keep = make_spin(2, 500, 10, prefix="Tick the top ")
        self.sim_tick_btn = make_btn(
            "Apply",
            self._tick_most_similar,
            tip="Tick the most similar units as the donor pool, untick the rest.",
        )
        self.spatial_btn = make_btn(
            "▶  Show donor layout",
            self._run_spatial,
            primary=True,
            tip="Place each checked donor around the treated unit by great-circle\ndistance and compass bearing: where the counterfactual is\nborrowed from, which the weights alone do not say.\nNeeds the Latitude/Longitude columns above.",
        )
        for row in (
            ("Treated unit", self.treated_combo),
            ("Cutoff date", self.cutoff_edit),
            (Qw.QLabel("Donor pool"),),
            (self.donor_list,),
            (make_btn("All", lambda: _toggle_all(self.donor_list), tip=ALL_TIP),),
            (self.sim_btn,),
            (hbox((self.sim_keep, 1), self.sim_tick_btn),),
            (self.spatial_btn,),
        ):
            gf.addRow(*row)

        est_box = Qw.QGroupBox("Estimator")
        ef = make_form(est_box)
        self.backend_combo = make_combo(tip="Which synthetic-control estimator to use.")
        for name, tip in BACKEND_TIPS.items():
            self.backend_combo.addItem(name)
            idx = self.backend_combo.count() - 1
            self.backend_combo.setItemData(idx, tip, Qc.Qt.ItemDataRole.ToolTipRole)
            if name == "chronos" and not chronos_ok:
                self.backend_combo.model().item(idx).setEnabled(False)
                self.backend_combo.setItemData(
                    idx,
                    f"Needs the foundation extra: {chronos_why}",
                    Qc.Qt.ItemDataRole.ToolTipRole,
                )
        self.scm_covariates = make_checklist(
            max_h=110,
            tip="Predictors used by the stage-1 deweathering of every unit.\nUsed by the deweathered backend.",
        )
        self.deweather_method_combo = make_combo(
            ("dml", "crossfit", "standard"),
            tip="Stage-1 deweathering engine for the deweathered backend.",
        )
        self.spillover_combo = make_combo(
            tip="Column carrying donor exposure F_j(t) from the treated zone.\nUsed by the transport backend only."
        )
        self.bayes_draws = make_spin(
            100, 10_000, 1000, tip="Posterior draws per chain (bayesian backend)."
        )
        self.fit_btn = make_btn(
            "▶  Run synthetic control",
            self._run_fit,
            primary=True,
            tip="Fit the counterfactual for the treated unit and show\nobserved vs. synthetic, the effect path and donor weights.",
        )
        for row in (
            ("Backend", self.backend_combo),
            (Qw.QLabel("Covariates (deweathered)"),),
            (self.scm_covariates,),
            ("Deweather method", self.deweather_method_combo),
            ("Spillover exposure", self.spillover_combo),
            ("Draws", self.bayes_draws),
            (self.fit_btn,),
        ):
            ef.addRow(*row)

        inf_box = Qw.QGroupBox("Inference")
        inf = make_form(inf_box)
        self.placebo_space_btn = make_btn(
            "▶  Placebo in space",
            self._run_placebo_space,
            primary=True,
            tip="Treat each donor as if it were treated; the real effect should\nstand out from the placebo distribution (permutation p-value).",
        )
        self.pt_min_pre = make_spin(
            5, 100_000, 30, tip="Minimum pre-period length (rows per unit) for a fake cutoff."
        )
        self.pt_every = make_spin(1, 10_000, 7, tip="Place a fake cutoff every N time steps.")
        self.placebo_time_btn = make_btn(
            "▶  Placebo in time",
            self._run_placebo_time,
            primary=True,
            tip="Re-run the fit at fake earlier cutoffs; a real intervention shows\nan effect only after the true cutoff.",
        )
        self.pt_alpha = make_spin(
            0.001,
            0.5,
            0.05,
            step=0.01,
            decimals=3,
            double=True,
            tip="Significance level for the pre-trend slope test.",
        )
        self.pretrend_btn = make_btn(
            "▶  Pre-trend + event study",
            self._run_pretrend,
            primary=True,
            tip="Was the fit parallel before the intervention? A slope test on the\npre-cutoff residuals, with the effect path on the event-time axis.",
        )
        self.conf_perm = make_spin(
            100,
            20_000,
            1000,
            tip="Circular shifts for the conformal null (all of them on a shorter record).",
        )
        self.conf_btn = make_btn(
            "▶  Conformal interval",
            self._run_conformal,
            primary=True,
            tip="A 95 % interval for the average post-cutoff effect that refits the\nsynthetic control under each null effect tested (Chernozhukov, Wüthrich & Zhu 2021).",
        )
        self.loo_btn = make_btn(
            "▶  Leave-one-donor-out",
            self._run_loo,
            primary=True,
            tip="Refit the control leaving out each donor in turn: how far the\nweights and the effect move when one donor drops.",
        )
        self.unc_method = make_combo(
            ("jackknife", "bootstrap"),
            tip="jackknife: leave one donor out.\nbootstrap: resample donors B times.",
        )
        self.unc_b = make_spin(10, 2000, 100, tip="Bootstrap replicates (ignored for jackknife).")
        self.unc_btn = make_btn(
            "▶  Uncertainty bands",
            self._run_uncertainty,
            primary=True,
            tip="Donor-resampling uncertainty bands around the effect path.",
        )
        self.all_btn = make_btn(
            "▶  All units (batch)",
            self._run_all_units,
            primary=True,
            tip="Fit a synthetic control for every unit and rank the post-cutoff\neffects — the treated unit should be an outlier.",
        )
        for row in (
            (self.placebo_space_btn,),
            ("Min pre-period", self.pt_min_pre),
            ("Placebo every", self.pt_every),
            (self.placebo_time_btn,),
            ("Pre-trend level", self.pt_alpha),
            (self.pretrend_btn,),
            ("Conformal draws", self.conf_perm),
            (self.conf_btn,),
            (self.loo_btn,),
            ("Band method", self.unc_method),
            ("B", self.unc_b),
            (self.unc_btn,),
            (self.all_btn,),
        ):
            inf.addRow(*row)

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
        self.backend_combo.currentTextChanged.connect(self._backend_changed)
        self._backend_changed(self.backend_combo.currentText())
        self.panel = StepPanel(
            [
                ("Data", (data_box, col_box)),
                ("Design", (design_box,)),
                ("Estimator", (est_box,)),
                ("Inference", (inf_box,)),
            ]
        )
        return self.panel

    def _build_action_bar(self) -> Qw.QWidget:
        self.exp_btn = make_btn(
            "⬇  Export current tab data",
            self._export_current,
            enabled=False,
            tip="Export the data behind the current tab as CSV.",
        )
        return hbox(self.exp_btn, None, margins=(4, 0, 4, 0), wrap=True)

    def _build_tabs(self) -> Qw.QTabWidget:
        self.tabs = cfg(
            Qw.QTabWidget(),
            documentMode=True,
            on={"currentChanged": lambda i: self.exp_btn.setEnabled(i in self._tab_data)},
        )
        for attr, title, ph in (
            ("tab_panel", "Panel", "Load a panel CSV to preview the outcome by unit."),
            ("tab_fit", "Fit", "Run the synthetic control to see observed vs. synthetic here."),
            (
                "tab_checks",
                "Fit Checks",
                "Run 'Pre-trend + event study', 'Conformal interval' or 'Leave-one-donor-out' to inspect the fit's inference here.",
            ),
            (
                "tab_pspace",
                "Placebo Space",
                "Run 'Placebo in space' to test the effect against the donor distribution.",
            ),
            (
                "tab_ptime",
                "Placebo Time",
                "Run 'Placebo in time' to test against fake earlier cutoffs.",
            ),
            (
                "tab_unc",
                "Uncertainty",
                "Run 'Uncertainty bands' for donor-resampling bands around the effect.",
            ),
            ("tab_all", "All Units", "Run 'All units' to rank every unit's pseudo-effect."),
            (
                "tab_sim",
                "Similarity",
                "Rank donors by similarity (Chronos) to compare every unit's pre-period with the treated unit's.",
            ),
            (
                "tab_spatial",
                "Spatial",
                "Run 'Show donor layout' to see where the donors sit around the treated unit.",
            ),
        ):
            tab = CanvasTab(ph)
            setattr(self, attr, tab)
            self.tabs.addTab(tab, title)
        return self.tabs

    def offer_main_data(self, df: pd.DataFrame) -> None:
        self._main_df = df
        self.use_main_btn.setEnabled(self._panel_candidate(df) is not None)

    @staticmethod
    def _panel_candidate(df: pd.DataFrame) -> str | None:
        return next(
            (
                c
                for c in df.columns
                if not pd.api.types.is_numeric_dtype(df[c])
                and c.lower() != "date"
                and 3 <= df[c].nunique(dropna=True) <= max(3, len(df) // 4)
            ),
            None,
        )

    def _use_main_data(self) -> None:
        if self._main_df is not None:
            self._ingest(self._main_df.copy(), "main-window data")

    def _open_csv(self) -> None:
        from normet.io.tables import read_table

        from ._panel_inputs import TABLE_FILTER

        if not (
            path := Qw.QFileDialog.getOpenFileName(self, "Open panel data", "", TABLE_FILTER)[0]
        ):
            return
        try:
            df = read_table(path)
        except Exception as exc:  # noqa: BLE001
            Qw.QMessageBox.critical(self, "Failed to read the file", read_error(path, exc))
            return
        self._ingest(df, os.path.basename(path))

    def load_example(self, key: str = "synthetic") -> None:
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
        self.outcome_combo.setCurrentText(SCM_EXAMPLE_OUTCOME)
        self.treated_combo.setCurrentText(SCM_EXAMPLE_TREATED)
        self.cutoff_edit.setDate(Qc.QDate.fromString(SCM_EXAMPLE_CUTOFF, "yyyy-MM-dd"))
        self.statusBar().showMessage(
            "Example loaded — '2+26 cities' steps down ~35 % after 2015-10-23. Click ▶ Run synthetic control."
        )

    def _load_ulez(self) -> None:
        import normet as nm

        df = nm.datasets.load_scm().query("'2017-01-01' <= date < '2020-03-01'")
        df = df[df["type"].str.contains("Traffic")]
        counts = df.dropna(subset=["NO2_dw"]).groupby("code").size()
        donors = [c for c in counts[counts == df["date"].nunique()].index if c != "MY1"]
        self._ingest(
            df[df["code"].isin([*donors, "MY1"])].reset_index(drop=True), SCM_EXAMPLES["ulez"][0]
        )
        self.unit_combo.setCurrentText("code")
        self.outcome_combo.setCurrentText("NO2_dw")
        self._columns_changed()
        self.treated_combo.setCurrentText("MY1")
        self.cutoff_edit.setDate(Qc.QDate(2019, 4, 1))
        self._redraw_panel_tab()
        self.statusBar().showMessage(
            f"ULEZ design: MY1 against {len(donors)} traffic-site donors, cutoff April 2019. Click ▶ Run synthetic control."
        )

    def _ingest(self, df: pd.DataFrame, label: str) -> None:
        self.df, self.result, self.diagnostics, self._updating = df, None, None, True
        self._last_design = self._fit_design = self._similarity = None
        self._tab_data.clear()
        for i in range(self.tabs.count()):  # what they show was made from the table before
            self.tabs.widget(i).reset()
        date_cols = [
            c for c in df.columns if c.lower() in ("date", "datetime", "time", "timestamp")
        ]
        obj_cols = [
            c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and c not in date_cols
        ]
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        for combo, items, pref in (
            (self.date_combo, date_cols + [c for c in df.columns if c not in date_cols], None),
            (
                self.unit_combo,
                obj_cols + [c for c in df.columns if c not in obj_cols],
                self._panel_candidate(df),
            ),
            (
                self.outcome_combo,
                num_cols,
                next((c for c in num_cols if c.lower().endswith("wn")), None),
            ),
            (self.lat_combo, [c for c in num_cols if c.lower() in ("lat", "latitude")], None),
            (
                self.lon_combo,
                [c for c in num_cols if c.lower() in ("lon", "long", "longitude", "lng")],
                None,
            ),
        ):
            combo.clear()
            combo.addItems(items)
            if pref:
                combo.setCurrentText(pref)
        self._updating = False
        cfg(
            self.file_label,
            text=f"{label}\n{len(df):,} rows × {df.shape[1]} columns",
            styleSheet="",
        )
        self._columns_changed()
        self.statusBar().showMessage(
            "Panel loaded — check the columns, pick treated unit and cutoff, then ▶ Run synthetic control."
        )
        self.raise_()
        self.activateWindow()

    def _columns_changed(self, _text: str = "") -> None:
        if self._updating or self.df is None:
            return
        self._updating, self._similarity = True, None
        try:
            unit_col, date_col, outcome_col = (
                self.unit_combo.currentText(),
                self.date_combo.currentText(),
                self.outcome_combo.currentText(),
            )
            self.treated_combo.clear()
            self.treated_combo.addItems(
                [str(u) for u in pd.unique(self.df[unit_col].dropna())]
                if unit_col in self.df.columns
                else []
            )
            self._rebuild_donors()
            self.spillover_combo.clear()
            covs = []
            if unit_col in self.df.columns:
                self.spillover_combo.addItems([str(c) for c in self.df.columns])
                covs = [
                    str(c)
                    for c in self.df.columns
                    if c not in (date_col, unit_col, outcome_col)
                    and pd.api.types.is_numeric_dtype(self.df[c])
                ]
            _fill_checklist(self.scm_covariates, covs, set(covs))
            if date_col in self.df.columns and len(
                dates := to_datetime_coerced(self.df[date_col]).dropna()
            ):
                lo, hi = dates.min(), dates.max()
                mid = lo + (hi - lo) * 0.6
                self.cutoff_edit.setDateRange(
                    Qc.QDate(lo.year, lo.month, lo.day), Qc.QDate(hi.year, hi.month, hi.day)
                )
                self.cutoff_edit.setDate(Qc.QDate(mid.year, mid.month, mid.day))
        finally:
            self._updating = False
        self._sync_enabled()
        self._redraw_panel_tab()

    def _treated_changed(self, _text: str = "") -> None:
        if not self._updating:
            self._similarity = None
            self._rebuild_donors()
            self._sync_enabled()
            self._redraw_panel_tab()

    def _rebuild_donors(self) -> None:
        treated, unit_col = self.treated_combo.currentText(), self.unit_combo.currentText()
        if self.df is None or unit_col not in self.df.columns:
            self.donor_list.clear()
            return
        donors = [str(u) for u in pd.unique(self.df[unit_col].dropna()) if str(u) != treated]
        _fill_checklist(self.donor_list, donors, set(donors))

    def _backend_changed(self, backend: str) -> None:
        is_bayes = backend == "bayesian"
        for w, on in (
            (self.bayes_draws, is_bayes),
            (self.scm_covariates, backend == "deweathered"),
            (self.deweather_method_combo, backend == "deweathered"),
            (self.spillover_combo, backend == "transport"),
        ):
            w.setEnabled(on)
        for b in (self.placebo_space_btn, self.placebo_time_btn, self.unc_btn, self.all_btn):
            b.setEnabled(not is_bayes and self.df is not None and not self.runner.busy)
            tip = self._own_tips.setdefault(b, b.toolTip())
            b.setToolTip(_NO_BAYES if is_bayes else tip)

    def _redraw_panel_tab(self, *_args) -> None:
        if self._updating or self.df is None:
            return
        date_col, unit_col, outcome = (
            self.date_combo.currentText(),
            self.unit_combo.currentText(),
            self.outcome_combo.currentText(),
        )
        if not all(c in self.df.columns for c in (date_col, unit_col, outcome)):
            return
        import matplotlib.pyplot as plt

        d = self.df[[date_col, unit_col, outcome]].copy()
        d[date_col] = to_datetime_coerced(d[date_col])
        try:
            wide = d.dropna(subset=[date_col]).pivot_table(
                index=date_col, columns=unit_col, values=outcome, aggfunc="mean"
            )
        except Exception:
            return
        treated = self.treated_combo.currentText()
        fig, ax = plt.subplots(figsize=(8, 3.4))
        for c in wide.columns:
            if str(c) != treated:
                ax.plot(wide.index, wide[c], color=DONOR_COLOR, lw=0.6, alpha=0.45)
        if (tc := next((c for c in wide.columns if str(c) == treated), None)) is not None:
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
        verdict = (
            ("warn", f"Unbalanced panel — {missing:.1f} % of (date × unit) cells are missing.")
            if missing > 10
            else (
                "warn",
                f"Only {pre_rows} pre-cutoff time steps — move the cutoff later for a better fit.",
            )
            if pre_rows < 10
            else (
                "ok",
                f"Balanced panel: {wide.shape[1]} units × {wide.shape[0]} time steps, {pre_rows} pre-cutoff ({missing:.1f} % missing).",
            )
        )
        self.tab_panel.show_result(fig, verdict=verdict)
        self._tab_data[self.tabs.indexOf(self.tab_panel)] = wide
        self.exp_btn.setEnabled(self.tabs.currentIndex() in self._tab_data)

    def _design(self) -> dict | None:
        if self.df is None:
            Qw.QMessageBox.information(self, "No data", "Load a panel CSV first.")
            return None
        date_col, unit_col, outcome = (
            self.date_combo.currentText(),
            self.unit_combo.currentText(),
            self.outcome_combo.currentText(),
        )
        treated, donors = self.treated_combo.currentText(), _checked(self.donor_list)
        if not treated:
            Qw.QMessageBox.information(self, "No treated unit", "Pick the treated unit.")
            return None
        if len(donors) < 2:
            Qw.QMessageBox.information(
                self, "Donor pool too small", "Tick at least two donor units."
            )
            return None
        cols = list(
            dict.fromkeys(
                [
                    date_col,
                    unit_col,
                    outcome,
                    *(
                        n
                        for n in [*self._scm_covariates(), self.spillover_combo.currentText()]
                        if n and n in self.df.columns
                    ),
                ]
            )
        )
        d = self.df[cols].copy()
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
            "cutoff_date": self.cutoff_edit.date().toString("yyyy-MM-dd"),
        }

    def _scm_covariates(self) -> list[str]:
        return _checked(self.scm_covariates)

    def _infer_kwargs(self) -> dict:
        """The backend and what it needs, so an inference refits what 'Run' fitted."""
        backend = self.backend_combo.currentText()
        kwargs: dict[str, Any] = {"scm_backend": backend}
        if backend == "transport":
            kwargs["spillover_exposure"] = self.spillover_combo.currentText()
        elif backend == "deweathered":
            kwargs["covariates"] = self._scm_covariates()
            kwargs["deweather_method"] = self.deweather_method_combo.currentText()
        return kwargs

    def _submit(self, design: dict, name: str, job: Any, done: Any) -> bool:
        """Start *job* on *design*; its result is read with that design, not the panel's."""
        prev_design = getattr(self, "_last_design", None)
        self._last_design = design
        if not self.runner.submit(name, job, done, self._show_error):
            if prev_design is not None:
                self._last_design = prev_design
            return False
        return True

    def _refit_design(self) -> dict | None:
        """The panel's design for an inference that refits donors, or None with a notice."""
        if self.backend_combo.currentText() == "bayesian":
            Qw.QMessageBox.information(self, "Not on the bayesian backend", _NO_BAYES)
            return None
        return self._design()

    def _sync_enabled(self) -> None:
        busy, has_df, is_bayes = (
            self.runner.busy,
            self.df is not None,
            self.backend_combo.currentText() == "bayesian",
        )
        self.fit_btn.setEnabled(not busy and has_df)
        self.sim_btn.setEnabled(not busy and has_df and self._chronos_ok)
        self.sim_tick_btn.setEnabled(not busy and self._similarity is not None)
        for b in (self.placebo_space_btn, self.placebo_time_btn, self.unc_btn, self.all_btn):
            b.setEnabled(not busy and has_df and not is_bayes)
        for b in (self.pretrend_btn, self.conf_btn):
            b.setEnabled(not busy and has_df and self.result is not None)
        self.loo_btn.setEnabled(not busy and has_df)
        self.spatial_btn.setEnabled(
            not busy
            and has_df
            and bool(self.lat_combo.currentText())
            and bool(self.lon_combo.currentText())
        )
        self.cancel_btn.setEnabled(busy)

    def _task_started(self, _name: str) -> None:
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
        Qw.QMessageBox.critical(self, "Task failed", tb.splitlines()[-1] if tb else "Unknown error")
        log.error("%s", tb)

    def _show_tab(self, tab: CanvasTab, data: pd.DataFrame | None = None) -> None:
        idx = self.tabs.indexOf(tab)
        if data is not None:
            self._tab_data[idx] = data
        self.tabs.setCurrentWidget(tab)
        self.exp_btn.setEnabled(idx in self._tab_data)

    def _finish_tab(
        self,
        tab: CanvasTab,
        fig: Any,
        *,
        data: pd.DataFrame | None = None,
        status: str = "",
        **kw: Any,
    ) -> None:
        tab.show_result(fig, **kw)
        self._show_tab(tab, data)
        if status:
            self.statusBar().showMessage(status)

    def _export_current(self) -> None:
        if (data := self._tab_data.get(self.tabs.currentIndex())) is None:
            Qw.QMessageBox.information(self, "Nothing to export", "Run this tab's analysis first.")
            return
        name = self.tabs.tabText(self.tabs.currentIndex()).lower().replace(" ", "_")
        if path := Qw.QFileDialog.getSaveFileName(
            self, "Export data", f"normet_scm_{name}.csv", "CSV (*.csv)"
        )[0]:
            data.to_csv(path)
            self.statusBar().showMessage(f"Saved {os.path.basename(path)}")
        self.raise_()
        self.activateWindow()

    def _run_fit(self) -> None:
        if (design := self._design()) is None:
            return
        backend, draws = (
            self.backend_combo.currentText(),
            self.bayes_draws.value(),
        )
        covs, dw_method, spill, kw = (
            self._scm_covariates(),
            self.deweather_method_combo.currentText(),
            self.spillover_combo.currentText(),
            _design_kw(design),
        )

        def job():
            if backend == "chronos":
                from normet.causal import run_scm

                return {
                    "synthetic": run_scm(df=design["df"], **kw, scm_backend="chronos"),
                    "weights": None,
                }, None
            if backend == "deweathered":
                from normet.causal import deweathered_scm

                r = deweathered_scm(
                    design["df"],
                    **kw,
                    covariates=covs,
                    deweather_method=dw_method,
                    scm_backend="ascm",
                )
                return {
                    "synthetic": r.synthetic,
                    "weights": None,
                    "att": r.att,
                    "att_se_total": r.att_se_total,
                }, None
            if backend == "transport":
                from normet.causal import transport_adjusted_scm

                r = transport_adjusted_scm(
                    design["df"], **kw, spillover_exposure=spill, scm_backend="ascm"
                )
                return {
                    "synthetic": r.synthetic,
                    "weights": None,
                    "att_naive": r.att_naive,
                    "att_debiased": r.att_debiased,
                }, None
            if backend == "bayesian":
                from normet.causal import bayesian_scm

                return bayesian_scm(design["df"], **kw, draws=draws), None
            from normet.causal import BACKENDS

            fit = BACKENDS[backend]
            result = fit(df=design["df"], **kw)
            try:
                shuffled = shuffled_pre_r2(fit, design)
            except Exception:
                log.exception("Shuffled pre-cutoff baseline failed")
                shuffled = None
            return result, shuffled

        design["fit"] = self._infer_kwargs()
        self._submit(design, f"synthetic control ({backend})", job, self._fit_done)

    def _fit_done(self, payload: tuple[dict, float | None]) -> None:
        from normet import scm_dashboard
        from normet.causal import scm_diagnostics

        result, shuffled_r2 = payload
        self.result, design = result, self._last_design
        self._fit_design = design
        cutoff, backend = design["cutoff_date"], design["fit"]["scm_backend"]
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
        verdict = header = rows = None
        lines: list[str] = []
        if d := self.diagnostics:
            verdict, header = fit_verdict(d, shuffled_r2), ["Metric", "Value"]
            rows = [
                [_FIT_WORDS[k], f"{d[k]:.3f}" if isinstance(d.get(k), float) else d.get(k)]
                for k in _FIT_WORDS
                if k in d
            ]
            if shuffled_r2 is not None:
                rows.append(["Pre-period R², donors shuffled", f"{shuffled_r2:.3f}"])
            lines = ["Next: run the Inference tools (left) to test significance."]
            if pt := d.get("pre_trend"):
                rows += [
                    ["Pre-trend slope (per step)", f"{pt['slope']:+.4f}"],
                    ["Pre-trend slope p-value", f"{pt['p_slope']:.4f}"],
                    ["Pre-trend RMPE drift", f"{pt['rmpe_drift']:.3f}"],
                ]
                lines.append(pt["verdict"])
        msg = (
            "Fit done — run Placebo in space: on this design the pre-cutoff overlap is no check."
            if (shuffled_r2 is not None and shuffled_r2 >= NO_CHECK_R2)
            else "Fit done — check the pre-cutoff overlap, then run Placebo / Uncertainty for significance."
        )
        self._finish_tab(
            self.tab_fit,
            fig,
            data=result.get("synthetic"),
            status=msg,
            verdict=verdict,
            lines=lines,
            header=header,
            rows=rows,
            own_words=True,
        )

    def _run_placebo_space(self) -> None:
        if (design := self._refit_design()) is None:
            return
        kwargs = self._infer_kwargs()

        def job():
            from normet.causal import effect_bands_space, placebo_in_space, rmspe_ratio_test

            out = placebo_in_space(design["df"], **_design_kw(design), **kwargs)
            bands = effect_bands_space(out, level=0.95, method="quantile")
            try:
                rmspe = rmspe_ratio_test(out, design["cutoff_date"])
            except Exception:
                log.exception("rmspe_ratio_test failed")
                rmspe = None
            return out, bands, rmspe

        self._submit(design, "placebo in space", job, self._placebo_space_done)

    def _placebo_space_done(self, payload) -> None:
        import matplotlib.pyplot as plt

        from normet.causal import plot_effect_with_bands

        out, bands, rmspe = payload
        cutoff = pd.Timestamp(self._last_design["cutoff_date"])
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
        placebos = out.get("placebos") or {}
        for dfp in placebos.values():
            ax1.plot(
                dfp.index,
                dfp["effect"] if "effect" in dfp.columns else dfp.iloc[:, 0],
                color=DONOR_COLOR,
                lw=0.6,
                alpha=0.45,
            )
        ax1.plot(
            out["treated"].index,
            out["treated"]["effect"],
            color=TREATED_COLOR,
            lw=1.4,
            label="treated",
        )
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
        verdict = (
            ("ok", f"Effect is significant against the placebo distribution (p {_fmt_p(p)}).")
            if p == p and p <= 0.05
            else (
                "warn",
                f"Borderline significance (p {_fmt_p(p)}) — more donors or a longer post-period would help.",
            )
            if p == p and p <= 0.15
            else ("warn", f"Effect is not distinguishable from placebo variation (p {_fmt_p(p)}).")
        )
        lines = (
            [
                f"Abadie's RMSPE-ratio test (post/pre RMSPE): treated {rmspe['treated_ratio']:.2f}, rank {rmspe['rank']} of {len(rmspe['placebo_ratios']) + 1}, p {_fmt_p(rmspe['p_value'])}."
            ]
            if rmspe is not None
            else None
        )
        self._finish_tab(
            self.tab_pspace,
            fig,
            data=bands,
            status="Placebo-in-space done.",
            verdict=verdict,
            lines=lines,
        )

    def _fit_or_none(self) -> dict | None:
        if self.result is None or self._fit_design is None:
            Qw.QMessageBox.information(
                self,
                "No fit yet",
                "Run the synthetic control first — these checks read its effect.",
            )
            return None
        return self._fit_design

    def _run_pretrend(self) -> None:
        if (design := self._fit_or_none()) is None:
            return
        alpha, result = self.pt_alpha.value(), self.result
        self.runner.submit(
            "pre-trend test",
            lambda: _pre_trend_of(result, design["cutoff_date"], alpha=alpha),
            self._pretrend_done,
            self._show_error,
        )

    def _pretrend_done(self, pre: Any) -> None:
        if (design := self._fit_design) is None or self.result is None:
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
            self._finish_tab(
                self.tab_checks,
                fig,
                data=self.result.get("synthetic"),
                status="Pre-trend done.",
                verdict=(
                    "warn",
                    "The pre-trend test could not be computed for this fit (too few finite pre-period residuals).",
                ),
            )
        else:
            rows = [
                ["Pre-period slope (per step)", f"{pre.slope:+.4f}"],
                ["Slope p-value", f"{pre.p_slope:.4f}"],
                ["RMPE drift (last third vs. first two)", f"{pre.rmpe_drift:.3f}"],
                ["Pre-period points", pre.n_periods],
            ]
            self._finish_tab(
                self.tab_checks,
                fig,
                data=self.result.get("synthetic"),
                status="Pre-trend done.",
                verdict=pre_trend_banner(pre.verdict),
                header=["Statistic", "Value"],
                rows=rows,
                own_words=True,
            )

    def _run_conformal(self) -> None:
        if (design := self._fit_or_none()) is None:
            return
        n_perm, result, kwargs = self.conf_perm.value(), self.result, design["fit"]

        def job():
            # The refitting interval of Chernozhukov, Wuthrich & Zhu (2021) redoes the
            # fit under each null effect tested. The Bayesian fit is too slow to refit,
            # so it gets the autocorrelation-robust Student-t interval of its effect path.
            if kwargs.get("scm_backend") == "bayesian":
                from normet.causal import conformal_effect_interval

                return conformal_effect_interval(result, design["cutoff_date"])
            from normet.causal import conformal_inference

            return conformal_inference(
                design["df"], **_design_kw(design), n_perm=n_perm, pointwise=False, **kwargs
            )

        self.runner.submit("conformal interval", job, self._conformal_done, self._show_error)

    def _conformal_done(self, out: dict[str, float]) -> None:
        import matplotlib.pyplot as plt

        att, low, high, p = out["att"], out["low"], out["high"], out["p_value"]
        kind = "conformal" if out.get("refit") else "Student-t (effect path only)"
        fig, ax = plt.subplots(figsize=(8, 2.2), layout="constrained")
        ax.plot([low, high], [0.5, 0.5], color=S.MODELLED, lw=4, solid_capstyle="round")
        ax.plot(att, 0.5, marker="o", ms=8, color=S.INK)
        S.zero_line(ax)
        ax.set_yticks([])
        ax.set_title(
            f"95 % {kind} interval for the average post-cutoff effect (p {_fmt_p(p)})"
            if np.isfinite(p)
            else f"{kind} inference unavailable"
        )
        S.grid(ax)
        rows = [
            ["Mean effect (ATT)", _fmt_signed(att)],
            [
                f"95 % {kind} interval",
                f"{_fmt_signed(low)} to {_fmt_signed(high)}"
                if np.isfinite([low, high]).all()
                else "Unavailable",
            ],
            ["p-value (H0: effect = 0)", _fmt_p_val(p) if np.isfinite(p) else "Unavailable"],
            ["Post-cutoff points", out["n_post"]],
        ]
        if out.get("refit"):
            rows.append(["Circular shifts", out["n_perm"]])
        data = pd.DataFrame(
            {
                "statistic": ["att", "low", "high", "p_value", "n_post"],
                "value": [att, low, high, p, out["n_post"]],
            }
        )
        self._finish_tab(
            self.tab_checks,
            fig,
            data=data,
            status="Conformal interval done.",
            verdict=conformal_banner(out),
            header=["Statistic", "Value"],
            rows=rows,
            own_words=True,
        )

    def _run_loo(self) -> None:
        if (design := self._design()) is None:
            return
        from normet.causal import BACKENDS

        asked = self.backend_combo.currentText()
        # Only the estimators that weigh the donors can say how the weights drift.
        design["loo_backend"] = backend = asked if asked in BACKENDS else "ascm"
        design["loo_asked"] = asked

        def job():
            from normet.causal import loo_weight_stability

            return loo_weight_stability(design["df"], **_design_kw(design), scm_backend=backend)

        self._submit(design, "leave-one-donor-out", job, self._loo_done)

    def _loo_done(self, table: pd.DataFrame) -> None:
        used, asked = self._last_design["loo_backend"], self._last_design["loo_asked"]
        lines = [f"Refitted with {used}."] + (
            [f"The {asked} backend gives no donor weights to compare, so {used} stands in for it."]
            if asked != used
            else []
        )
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
            rows = [
                [
                    str(r.dropped_donor),
                    f"{r.mean_abs_drift:.3f}",
                    f"{r.max_abs_drift:.3f}",
                    f"{r.effect_shift:+.3f}",
                ]
                for r in table.sort_values("max_abs_drift", ascending=False).itertuples()
            ]
            self._finish_tab(
                self.tab_checks,
                fig,
                data=table,
                status="Leave-one-donor-out done.",
                verdict=loo_banner(table),
                lines=lines,
                header=["Donor left out", "Mean |Δw|", "Max |Δw|", "Effect shift (ATT)"],
                rows=rows,
                own_words=True,
            )
        else:
            self._finish_tab(
                self.tab_checks, None, status="Leave-one-donor-out done.", verdict=loo_banner(table)
            )

    def _run_placebo_time(self) -> None:
        if (design := self._refit_design()) is None:
            return
        kwargs, min_pre, every = (
            self._infer_kwargs(),
            self.pt_min_pre.value(),
            self.pt_every.value(),
        )

        def job():
            from normet.causal import effect_bands_time, placebo_in_time

            out = placebo_in_time(
                design["df"],
                **_design_kw(design),
                min_pre_period=min_pre,
                placebo_every=every,
                **kwargs,
            )
            return out, (
                effect_bands_time(out, level=0.95, method="quantile", return_segments=True)
                if out.get("placebos")
                else None
            )

        design["min_pre"] = min_pre
        self._submit(design, "placebo in time", job, self._placebo_time_done)

    def _placebo_time_done(self, payload) -> None:
        out, bands_dict = payload
        cutoff = pd.Timestamp(self._last_design["cutoff_date"])
        if bands_dict is None:
            n_post = int((out["treated"].index >= cutoff).sum())
            self._finish_tab(
                self.tab_ptime,
                None,
                status="Placebo-in-time: no valid fake cutoffs for this design.",
                verdict=(
                    "warn",
                    f"No valid fake cutoffs: the {n_post}-step post-period must fit entirely before the true cutoff (with ≥ {self._last_design['min_pre']} pre steps).",
                ),
                lines=[
                    "Reduce 'Min pre-period', or use placebo-in-time only when the cutoff lies in the later part of the sample. Placebo-in-space (above) does not have this constraint."
                ],
            )
            return
        import matplotlib.pyplot as plt

        from normet.causal import plot_effect_with_bands

        bands = bands_dict["bands"].copy()
        post_eff = out["treated"].loc[out["treated"].index >= cutoff, "effect"].to_numpy()
        bands = bands.iloc[: min(len(bands), len(post_eff))]
        bands["effect"] = post_eff[: len(bands)]
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5))
        if (seg := bands_dict.get("segments")) is not None:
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
        p, n_plc = out.get("p_value", float("nan")), len(out.get("placebos") or {})
        min_p = 1.0 / (n_plc + 1) if n_plc else float("nan")
        verdict = (
            ("ok", f"Post-cutoff effect is significant vs. fake cutoffs (p {_fmt_p(p)}).")
            if p == p and p <= 0.05
            else (
                "warn",
                f"Effect is the largest among all {n_plc} fake cutoffs (p {_fmt_p(p)} — the smallest achievable with {n_plc} placebos; lower 'Placebo every' for more resolution).",
            )
            if p == p and abs(p - min_p) < 1e-9
            else ("warn", f"Effect is not clearly larger than at fake cutoffs (p {_fmt_p(p)}).")
            if p == p
            else (
                "warn",
                "Too few valid fake cutoffs for a p-value — lower 'Min pre-period' or 'Placebo every'.",
            )
        )
        self._finish_tab(
            self.tab_ptime, fig, data=bands, status="Placebo-in-time done.", verdict=verdict
        )

    def _run_uncertainty(self) -> None:
        if (design := self._refit_design()) is None:
            return
        kwargs, method, n_b = (
            self._infer_kwargs(),
            self.unc_method.currentText(),
            self.unc_b.value(),
        )

        def job():
            from normet.causal import uncertainty_bands

            return uncertainty_bands(
                design["df"], **_design_kw(design), method=method, B=n_b, **kwargs
            )

        design["bands"] = method
        self._submit(design, f"uncertainty bands ({method})", job, self._uncertainty_done)

    def _uncertainty_done(self, out: dict) -> None:
        design = self._last_design
        method = design["bands"]
        if out.get("low") is None:
            self._finish_tab(
                self.tab_unc,
                None,
                verdict=(
                    "warn",
                    "Not enough successful donor-resampled fits to form bands — try the other method or more donors.",
                ),
            )
            return
        from normet.causal import plot_uncertainty_bands

        from ._widgets import as_figure

        fig = as_figure(
            plot_uncertainty_bands(
                out, cutoff_date=design["cutoff_date"], title=f"Effect with {method} bands"
            )
        )
        tr, low, high = out["treated"], out["low"], out["high"]
        post = tr.index >= pd.Timestamp(design["cutoff_date"])
        sig = ((low[post] > 0) | (high[post] < 0)).mean() * 100
        att_p = out.get("att_p_value", float("nan"))
        if att_p == att_p:
            verdict = (
                "ok" if att_p <= 0.05 else "warn",
                f"Mean post-cutoff effect {_fmt_signed(out['att'])}, 95 % interval {_fmt_signed(out['att_low'])} to {_fmt_signed(out['att_high'])} (p {_fmt_p(att_p)}); the pointwise bands exclude zero on {sig:.0f} % of post-cutoff days ({method}).",
            )
        else:
            verdict = (
                "ok" if sig >= 50 else "warn",
                f"Mean post-cutoff effect {_fmt_signed(tr.loc[post, 'effect'].mean())}; bands exclude zero on {sig:.0f} % of post-cutoff days ({method}).",
            )
        self._finish_tab(
            self.tab_unc,
            fig,
            data=pd.DataFrame({"effect": tr["effect"], "low": low, "high": high}),
            status="Uncertainty bands done.",
            verdict=verdict,
        )

    def _run_similarity(self) -> None:
        if self.df is None:
            return
        from . import _chronos

        if not (treated := self.treated_combo.currentText()):
            Qw.QMessageBox.information(self, "No treated unit", "Pick the treated unit.")
            return
        cutoff = self.cutoff_edit.date().toString("yyyy-MM-dd")
        prev_sim = getattr(self, "_similarity_for", None)
        self._similarity_for = (treated, cutoff)
        submitted = self.runner.submit(
            "donor similarity (chronos)",
            _chronos.donor_similarity,
            self._similarity_done,
            self._show_error,
            self.df,
            self.date_combo.currentText(),
            self.unit_combo.currentText(),
            self.outcome_combo.currentText(),
            treated,
            cutoff,
        )
        if not submitted and prev_sim is not None:
            self._similarity_for = prev_sim

    def _similarity_done(self, sim: pd.DataFrame) -> None:
        import matplotlib.pyplot as plt

        treated, cutoff = self._similarity_for
        # The ranking is about one treated unit: another one picked since needs its own.
        self._similarity = sim if treated == self.treated_combo.currentText() else None
        unit_col, top = sim.columns[0], sim.head(25).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6, max(3.0, 0.2 * len(top))))
        ax.barh(top[unit_col].astype(str), top["similarity"], color=S.COMPONENT, height=0.65)
        ax.set_xlabel(f"Similarity to {treated} before the cutoff (cosine)")
        ax.set_title("Units ranked by Chronos embedding similarity")
        S.grid(ax, axis="x")
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        self._finish_tab(
            self.tab_sim,
            fig,
            data=sim,
            lines=[
                f"{len(sim)} units compared on the record before {cutoff} only. Similar dynamics, not levels: the synthetic control still sets each donor's weight."
            ],
            header=[str(unit_col), "Similarity"],
            rows=[[u, f"{v:.3f}"] for u, v in sim.head(15).itertuples(index=False)],
        )
        self._sync_enabled()

    def _tick_most_similar(self) -> None:
        if self._similarity is None:
            return
        keep = set(self._similarity.iloc[: self.sim_keep.value(), 0].astype(str))
        for i in range(self.donor_list.count()):
            it = self.donor_list.item(i)
            it.setCheckState(
                Qc.Qt.CheckState.Checked if it.text() in keep else Qc.Qt.CheckState.Unchecked
            )

    def _run_spatial(self) -> None:
        if self.df is None:
            return
        if not (treated := self.treated_combo.currentText()):
            Qw.QMessageBox.information(self, "No treated unit", "Pick the treated unit.")
            return
        lat_col, lon_col = self.lat_combo.currentText(), self.lon_combo.currentText()
        if not lat_col or not lon_col:
            Qw.QMessageBox.information(
                self,
                "No coordinates",
                "The Spatial tab needs the panel's latitude and longitude columns —\npick them in the Columns group.",
            )
            return
        if not (donors := _checked(self.donor_list)):
            Qw.QMessageBox.information(self, "No donors", "Tick at least one donor in the pool.")
            return
        # The fit's weights belong to its own treated unit and donors.
        fitted = self._fit_design
        same = fitted is not None and (fitted["treated_unit"], set(fitted["donors"])) == (
            treated,
            set(donors),
        )
        weights = self.result.get("weights") if same and isinstance(self.result, dict) else None
        prev_spatial = getattr(self, "_spatial_for", None)
        self._spatial_for = treated
        submitted = self.runner.submit(
            "donor spatial layout",
            donor_layout,
            self._spatial_done,
            self._show_error,
            self.df,
            self.unit_combo.currentText(),
            treated,
            donors,
            lat_col,
            lon_col,
            weights,
        )
        if not submitted and prev_spatial is not None:
            self._spatial_for = prev_spatial

    def _spatial_done(self, payload: tuple[pd.DataFrame, dict]) -> None:
        import matplotlib.pyplot as plt

        table, s = payload
        treated = self._spatial_for
        rad, d = (
            np.deg2rad(table["bearing_deg"].to_numpy(dtype=float)),
            table["distance_km"].to_numpy(dtype=float),
        )
        east, north, finite = d * np.sin(rad), d * np.cos(rad), np.isfinite(d)
        fig, ax = plt.subplots(figsize=(6, 5))
        has_w, wmax, sizes = "weight" in table.columns, 0.0, 60
        if has_w:
            w_f = table["weight"].abs().to_numpy(dtype=float)[finite]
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
        for a in range(0, 360, 45):
            r = np.deg2rad(a)
            ax.plot([0, scale * np.sin(r)], [0, scale * np.cos(r)], color="0.85", lw=0.8, zorder=1)
        for lbl, (fx, fy) in (
            ("N", (0, 1.12)),
            ("S", (0, -1.18)),
            ("E", (1.16, -0.04)),
            ("W", (-1.18, -0.04)),
        ):
            ax.text(fx * scale, fy * scale, lbl, ha="center", va="center", fontsize=8, color="0.4")
        if has_w and wmax > 0:
            ax.legend(
                handles=[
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
                ],
                loc="best",
                fontsize=7,
            )
        ax.set_aspect("equal")
        ax.set_xlabel("east (km)")
        ax.set_ylabel("north (km)")
        ax.set_title(f"Donor layout around {treated}")
        S.grid(ax)
        missing = int(s["n_donors_missing"])
        lines = [
            f"{int(s['n_donors_placed'])} of {len(table)} donors placed"
            + (f" — {missing} without a coordinate fix." if missing else ".")
        ]
        if np.isfinite(s["centroid_offset_km"]):
            lines.append(
                f"Pool centroid {s['centroid_offset_km']:.0f} km from the treated unit at bearing {s['centroid_bearing_deg']:.0f}°; the donors span {s['sector_fraction']:.0%} of the compass."
            )
        lines.append(
            "A reading of where the counterfactual is borrowed from — the weights say how much each donor contributes, this says where they sit."
        )
        cols = ["donor", "distance_km", "bearing_deg", "sector"] + (["weight"] if has_w else [])
        rows = [
            [
                str(t.Index),
                "" if not np.isfinite(t.distance_km) else f"{t.distance_km:.0f}",
                "" if not np.isfinite(t.bearing_deg) else f"{t.bearing_deg:.0f}°",
                str(t.sector),
            ]
            + (["" if not np.isfinite(t.weight) else f"{t.weight:.3f}"] if has_w else [])
            for t in table.itertuples(index=True)
        ]
        self._finish_tab(self.tab_spatial, fig, data=table, lines=lines, header=cols, rows=rows)
        self._sync_enabled()

    def _run_all_units(self) -> None:
        if (design := self._refit_design()) is None:
            return
        kwargs = self._infer_kwargs()

        def job():
            from normet.causal import scm_all

            return scm_all(
                design["df"], **_design_kw(design, include_treated=False), donors=None, **kwargs
            )

        self._submit(design, "all units (batch)", job, self._all_units_done)

    def _all_units_done(self, df_all: pd.DataFrame) -> None:
        import matplotlib.pyplot as plt

        design = self._last_design
        unit_col, date_col, treated = design["unit_col"], design["date_col"], design["treated_unit"]
        att = (
            df_all[pd.to_datetime(df_all[date_col]) >= pd.Timestamp(design["cutoff_date"])]
            .groupby(unit_col)["effect"]
            .mean()
            .sort_values()
        )
        fig, ax = plt.subplots(figsize=(6, max(3.0, 0.2 * len(att))))
        ax.barh(
            [str(u) for u in att.index],
            att.values,
            color=[TREATED_COLOR if str(u) == treated else DONOR_COLOR for u in att.index],
            height=0.65,
        )
        ax.axvline(0, color=S.REFERENCE, lw=0.6)
        ax.set_xlabel("Post-cutoff mean effect (observed − synthetic)")
        ax.set_title("Pseudo-effects: every unit fitted as if treated")
        S.grid(ax, axis="x")
        ax.tick_params(axis="y", length=0)
        if len(att) > 40:
            ax.tick_params(axis="y", labelsize=S.SMALL_SIZE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        n, rank = len(att), int((att.abs() >= abs(att.get(treated, float("nan")))).sum())
        pseudo_p = rank / n if n else float("nan")
        verdict = (
            (
                "ok",
                f"'{treated}' has the #{rank} largest |effect| of {n} units (pseudo-p ≈ {pseudo_p:.2f}).",
            )
            if treated in att.index and pseudo_p <= 0.1
            else (
                "warn",
                f"'{treated}' ranks #{rank} of {n} by |effect| (pseudo-p ≈ {pseudo_p:.2f}) — weak evidence.",
            )
            if treated in att.index
            else ("warn", "Treated unit missing from the batch results.")
        )
        self._finish_tab(
            self.tab_all,
            fig,
            data=att.rename("ATT").reset_index(),
            status="Batch run done — the treated unit should be an outlier.",
            verdict=verdict,
            header=[unit_col, "ATT"],
            rows=[
                [str(u), f"{v:+.3f}"] for u, v in att.sort_values(key=abs, ascending=False).items()
            ][:12],
        )

    def closeEvent(self, event) -> None:  # noqa: N802
        self.runner.shutdown()
        super().closeEvent(event)
