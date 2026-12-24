"""Steps 2-5 and multi-scale parameter boxes mixed into MainWindow."""

from __future__ import annotations

from typing import Any

from PySide6 import QtCore as Qc
from PySide6 import QtWidgets as Qw

from normet.core._choices import INTEGRATION_METHODS
from normet.utils.columns import is_met

from ._constants import TIME_VARS
from ._lists import ALL_TIP, _checked_items, _fill_checklist, _toggle_all
from ._widgets import (
    cfg,
    hbox,
    make_btn,
    make_check,
    make_checklist,
    make_combo,
    make_form,
    make_spin,
    toggle_button,
    vbox,
)

_SERIES_ITEMS = (
    "emission part (emi_total)",
    "long-term trend (separated)",
    "meteorology part (met_total)",
    "observed target",
)


_SAMPLES_TIP = (
    "Monte-Carlo resamples of the meteorological conditions.\nMore = smoother but slower."
)
_SAMPLES_UNUSED_TIP = (
    "Not used: this run averages the weather deterministically (exactly, or over\n"
    "strata), without draws. Samples counts with Method mc, control variates or\n"
    "block resampling, on the other engines, and on chronos."
)


def _add_rows(form: Any, *rows: Any) -> None:
    for r in rows:
        form.addRow(*r) if isinstance(r, tuple) else form.addRow(r)


def _subform(parent_form: Any) -> tuple[Qw.QWidget, Any]:
    w = cfg(Qw.QWidget(), visible=False)
    f = make_form(w, margins=(0, 0, 0, 0))
    parent_form.addRow(w)
    return w, f


class AnalysePanelMixin(Qw.QMainWindow):
    FORMAL_SHAPLEY_VARS = ("ws", "blh", "t2m", "rh2m", "sp", "tcc", "tp", "ssrd")

    def _build_normalise_box(self) -> Qw.QGroupBox:
        box = Qw.QGroupBox("Normalise")
        nf = make_form(box)
        self.norm_vars = make_checklist(
            max_h=110,
            tip="Which variables are resampled in the Monte-Carlo (their influence is\naveraged out of the target). Ticked = normalised away; unticked stay\nat their observed values. Lists every trained variable, including the\nauto-added time features — resampling those too removes trend and\nseasonality as well. Default (Met only) is the usual deweathering choice.",
        )
        self.norm_samples = make_spin(1, 10_000, 300, tip=_SAMPLES_TIP)
        self.norm_cores = make_spin(0, 64, 0, special="auto")
        self.norm_quantiles = make_check(
            "5–95 % quantile band", tip="Also return the Monte-Carlo quantiles and shade the band."
        )
        self.norm_engine = make_combo(
            (
                "standard",
                "dml",
                "ox_invariant",
                "regime_conditioned",
                "world_model",
                "path_conditional",
                "tracer_ratio",
                "simex_eiv",
            ),
            tip="standard: fitted model + exact empirical / deterministic quadrature weather integration (MC fallback).\ndml: orthogonal Double-ML — a smooth low-frequency nuisance basis is\npartialled out and each block is predicted out-of-fold, so short\nemission events are not absorbed by the model.\nox_invariant: conserved Ox = O3 + NO2 / NOx = NO + NO2 deweathering,\nrepartitioned by the photochemical NO2 fraction.\nregime_conditioned: deweather the target holding deweathered primary\nprecursors (NOx, CO, ...) at their emission-driven trajectories.\nworld_model: separable latent model — a monotone meteorological action\nin latent space; no trained model is needed beyond the covariates.\npath_conditional: resample pure dispersion variables conditionally on\nbidirectional thermal/radiative variables P(M_disp | M_dual), preserving\ntemperature-driven emissions (T -> E -> Y).\ntracer_ratio: algebraically cancel physical dispersion & BLH EIV via a\nco-emitted conservative primary tracer (CO, NOx, or Rn-222).\nsimex_eiv: model-agnostic Simulation-Extrapolation (SIMEX) debiasing for\nnoisy reanalysis covariates such as nocturnal ERA5 BLH.",
            on_change=self._norm_engine_changed,
        )
        self.norm_method = make_combo(
            INTEGRATION_METHODS,
            tip="auto: exact empirical integration on tree ensembles (including stratify_by and\nconditional_k) or deterministic strata quadrature, falling back to MC only for\nstochastic options (aggregate=False, return_mc_se, memory_save, balanced\nsampling, control variates, block resampling).\nfast / quantized: response-guided tail-refined weather strata (~8-10x faster than\n300-draw MC, zero MC variance, better P01-P99 accuracy).\nexact: exact empirical distribution integration over the full pool / k-NN\nmanifold (trees), or quantile quadrature (world model).\nmc: Monte Carlo resampling, kept for stochastic variance/draw options.",
        )
        self.norm_strata = make_spin(
            2,
            400,
            160,
            tip="Strata for the fast/auto track: 35 lower tail, 91 core, 34 upper tail.",
        )
        self.norm_anchors = make_spin(
            0,
            400,
            24,
            tip="Anchor rows for correcting the quadrature approximation. Zero disables correction.",
        )
        self.norm_control_vars = make_check(
            "Control variates (variance reduction)",
            tip="Subtract the Monte-Carlo mean of the resampled prediction and add the\nconditional prediction back (requires resampled variables).",
        )
        self.norm_block_mode = make_combo(
            ("independent", "markov"),
            tip="independent: draw weather blocks independently.\nmarkov: bridge between block ends (needs Block hours > 1).",
        )
        self.norm_block_hours = make_spin(
            0,
            24 * 30,
            0,
            special="off",
            tip="Length of the resampled blocks in hours; off = iid draws.",
        )
        _add_rows(
            nf,
            ("Resample vars", self.norm_vars),
            hbox(
                make_btn(
                    "Met only",
                    lambda: self._set_norm_vars_met_only(),
                    tip="Tick only the recognised meteorological variables.",
                ),
                make_btn("All", lambda: _toggle_all(self.norm_vars), tip=ALL_TIP),
                wrap=True,
            ),
            ("Samples", self.norm_samples),
            ("CPU cores", self.norm_cores),
            self.norm_quantiles,
            ("Engine", self.norm_engine),
            ("Method", hbox((self.norm_method, 2), (self.norm_strata, 1), wrap=True)),
            ("Anchor rows", self.norm_anchors),
            self.norm_control_vars,
            (
                "Block resampling",
                hbox((self.norm_block_mode, 2), (self.norm_block_hours, 1), wrap=True),
            ),
        )
        for changed in (
            self.norm_method.currentTextChanged,
            self.norm_control_vars.toggled,
            self.norm_block_hours.valueChanged,
        ):
            changed.connect(lambda *_: self._sync_samples())

        self._dml_box, dml_f = _subform(nf)
        self.norm_dml_cutoff = make_spin(
            1.0,
            3650.0,
            30.0,
            suffix=" d",
            double=True,
            tip="Smoothness bandwidth: the highest slow Fourier frequency removed as nuisance.",
        )
        self.norm_dml_splits = make_spin(
            2, 20, 5, tip="Contiguous out-of-fold blocks for the DML estimator."
        )
        _add_rows(dml_f, ("DML cutoff", self.norm_dml_cutoff), ("DML blocks", self.norm_dml_splits))

        self._ox_box, ox_f = _subform(nf)
        self.ox_o3_combo, self.ox_no2_combo, self.ox_no_combo, self.ox_unit_combo = (
            make_combo(),
            make_combo(),
            make_combo(),
            make_combo(("ug_m3", "ppb")),
        )
        _add_rows(
            ox_f,
            ("O3 column", self.ox_o3_combo),
            ("NO2 column", self.ox_no2_combo),
            ("NO column", self.ox_no_combo),
            ("Units", self.ox_unit_combo),
        )

        self._regime_box, reg_f = _subform(nf)
        self.regime_precursors = make_checklist(
            max_h=100,
            tip="Primary tracers (NOx, CO, ...) whose deweathered trajectories define\nthe chemical regime the target is conditioned on.",
        )
        reg_f.addRow("Precursors", self.regime_precursors)

        self._wm_box, wm_f = _subform(nf)
        self.wm_bg_combo = make_combo(
            ("none", "auto", "quantile"),
            tip="Explicit additive background C_bg subtracted before the separable log/power warp:\nnone: legacy zero-background fit.\nauto: pick C_bg in [0, q05] minimizing multiplicative residual interaction.\nquantile: subtract the 5th-percentile background floor.",
        )
        wm_f.addRow("WM background", self.wm_bg_combo)
        self.wm_paired = make_check(
            "Paired world-model estimate",
            checked=True,
            tip="Adds the paired column and plots it: the level with each hour's own residual put back.\nRead an event from it. Trends and cycles are read from the normalised column either way.",
        )
        wm_f.addRow(self.wm_paired)

        self._path_box, pf = _subform(nf)
        self.path_thermal_vars = make_checklist(
            max_h=96,
            tip="Bidirectional thermal/radiative variables held fixed at observed values\nand used for on-manifold kNN conditioning (e.g. t2m, ssrd, rh).",
        )
        self.path_k_spin = make_spin(
            0,
            2000,
            0,
            special="auto",
            tip="kNN neighbourhood size in standardised thermal_vars space (auto = 10% of pool).",
        )
        self.path_log_chk = make_check("Log-space (log1p)", checked=True)
        self.path_decouple_chk = make_check(
            "Decouple smooth T→Y (Estimand C)",
            tip="Remove smooth direct thermal/chemical response (T -> Y) via RKD while retaining\nnon-smooth kinked thermal emissions (T -> E -> Y) as mediated_normalised.",
        )
        self.path_heating_base_spin = make_spin(
            -50.0,
            40.0,
            -50.0,
            step=1.0,
            decimals=1,
            special="auto",
            suffix=" °C",
            enabled=False,
            double=True,
            tip="Heating degree-day threshold in °C for Estimand C (auto = grid-searched).",
        )
        self.path_decouple_chk.toggled.connect(self.path_heating_base_spin.setEnabled)
        _add_rows(
            pf,
            ("Thermal vars", self.path_thermal_vars),
            ("Conditioning k", self.path_k_spin),
            self.path_log_chk,
            self.path_decouple_chk,
            ("Heating base", self.path_heating_base_spin),
        )

        self._tracer_box, tr_f = _subform(nf)
        self.tracer_col_combo = make_combo(
            tip="Co-emitted conservative primary tracer sharing the same dilution operator\n(e.g. CO, traffic NOx, or Rn-222)."
        )
        self.tracer_bg_mode = make_combo(
            ("quantile", "rolling_quantile", "0.0"),
            tip="Background subtraction mode for target and tracer.",
        )
        _add_rows(
            tr_f, ("Tracer column", self.tracer_col_combo), ("Background", self.tracer_bg_mode)
        )

        self._simex_box, sx_f = _subform(nf)
        self.simex_var_combo = make_combo(
            tip="Noisy meteorological covariate to perturb (e.g. blh)."
        )
        self.simex_noise_spin = make_spin(
            0.01,
            5000.0,
            0.35,
            step=0.05,
            decimals=2,
            double=True,
            tip="Measurement-error SD (log-scale relative SD when multiplicative, e.g. 0.35 = ~35%).",
        )
        self.simex_mode_combo, self.simex_extrap_combo, self.simex_nsim_spin = (
            make_combo(("multiplicative", "additive")),
            make_combo(("quadratic", "rational", "linear")),
            make_spin(2, 40, 8),
        )
        self.simex_autocorr_spin = make_spin(
            0.0,
            0.99,
            0.0,
            step=0.05,
            decimals=2,
            special="0 (iid)",
            double=True,
            tip="Lag-1 AR(1) autocorrelation rho for persistent synoptic/nocturnal measurement errors\n(0 = white noise; e.g. 0.70 for multi-hour ERA5 SBL persistence).",
        )
        _add_rows(
            sx_f,
            ("Noisy variable", self.simex_var_combo),
            ("Noise SD", self.simex_noise_spin),
            ("Error model", self.simex_mode_combo),
            ("Extrapolant", self.simex_extrap_combo),
            ("Replicates", self.simex_nsim_spin),
            ("Error AR(1) ρ", self.simex_autocorr_spin),
        )

        self._norm_engine_changed(self.norm_engine.currentText())
        self._chronos_norm_box, cn_f = _subform(nf)
        self.chronos_norm_method = make_combo(
            ("icn", "deweather"),
            on_change=self._chronos_norm_method_changed,
            tip="icn: future-only In-Context Normalisation (ICN, recommended default, no target leakage).\ndeweather: legacy rolling Chronos covariate resampling.",
        )
        self.chronos_norm_estimate = make_combo(
            ("level", "paired"),
            tip="For ICN: counterfactual 'level' or event-preserving 'paired'.",
        )
        self.chronos_norm_pairing = make_combo(
            ("auto", "additive", "ratio", "log_ratio", "rank"),
            tip="For ICN: how each anchor's factual and counterfactual are paired.\nauto: from the data; additive: level; ratio: multiplicative;\nlog_ratio: ratio in log1p space; rank: move the observed value\nthrough the anchor's quantile fan (keeps a multiplicative shock\nwithout clipping).",
        )
        self.chronos_norm_point = make_combo(
            ("median", "quantile_mean"),
            tip="For ICN: the point estimate over each anchor's fan.\nmedian: the fan's median; quantile_mean: its mean, which removes\nthe median's downward bias on a skewed fan.",
        )
        self.chronos_norm_log = make_check(
            "Log-space (log1p)",
            tip="For ICN: run in log1p space (additive pairing, non-negative).",
        )
        self.chronos_norm_surprise = make_spin(
            0.0,
            100.0,
            0.0,
            step=0.5,
            decimals=2,
            special="off",
            double=True,
            tip="For ICN: gate each anchor's draws by exp(-(err/tau)^2), so\nhigh-error anchors contribute less. off = unweighted.",
        )
        self.chronos_norm_debias = make_check(
            "Debias residual (out-of-fold)",
            tip="For ICN: fit an out-of-fold residual corrector on the factual\nresiduals and shift level/paired/factual by the action contrast.\nCosts a second pass over the record on CPU; the correction is\ngated, so a record whose residuals carry no meteorological\nstructure, or that spans less than 45 days, is left as it is.",
        )
        self.chronos_norm_bank = cfg(
            Qw.QLineEdit(),
            placeholder_text="optional draw-bank file (.json.gz); Save writes it, Load re-aggregates it",
            tool_tip="ICN draws can outlive the GPU run: Save writes them, Load turns a\nsaved bank into a normalised series on CPU (no model pass). A path\ntyped here without Load… is treated as the Save target.",
        )
        self._icn_bank_load = False
        # A path the analyst types is a Save target, also after Load… filled the box.
        self.chronos_norm_bank.textEdited.connect(lambda _t: setattr(self, "_icn_bank_load", False))
        self.icn_bank_save_btn = make_btn(
            "Save…", self._choose_icn_bank_save, tip="Write this run's raw ICN draw bank."
        )
        self.icn_bank_load_btn = make_btn(
            "Load…",
            self._choose_icn_bank_load,
            tip="Re-aggregate a saved bank on the next Run normalisation, then clear.",
        )
        _add_rows(
            cn_f,
            ("Chronos mode", self.chronos_norm_method),
            ("ICN estimate", self.chronos_norm_estimate),
            ("ICN pairing", self.chronos_norm_pairing),
            ("ICN point", self.chronos_norm_point),
            self.chronos_norm_log,
            ("Surprise tau", self.chronos_norm_surprise),
            self.chronos_norm_debias,
            (
                "Draw bank",
                hbox(
                    (self.chronos_norm_bank, 1),
                    self.icn_bank_save_btn,
                    self.icn_bank_load_btn,
                    margins=(0, 0, 0, 0),
                    wrap=True,
                ),
            ),
        )
        self._chronos_norm_method_changed(self.chronos_norm_method.currentText())
        self.norm_button = make_btn(
            "▶  Run normalisation",
            self._run_normalise,
            primary=True,
            shortcut="Ctrl+1",
            tip="Remove the meteorological signal from the target\n(counterfactual under average meteorology).",
        )
        nf.addRow(self.norm_button)
        return box

    def _chronos_norm_method_changed(self, method: str) -> None:
        on = method == "icn"
        for w in (
            self.chronos_norm_estimate,
            self.chronos_norm_pairing,
            self.chronos_norm_point,
            self.chronos_norm_debias,
            self.chronos_norm_log,
            self.chronos_norm_surprise,
            self.chronos_norm_bank,
            self.icn_bank_save_btn,
            self.icn_bank_load_btn,
        ):
            w.setEnabled(on)

    def _choose_icn_bank_save(self) -> None:
        if path := Qw.QFileDialog.getSaveFileName(
            self, "Save ICN draw bank", "normet_icn_bank.json.gz", "Draw bank (*.json.gz *.json)"
        )[0]:
            self.chronos_norm_bank.setText(path)
            self._icn_bank_load = False

    def _choose_icn_bank_load(self) -> None:
        if path := Qw.QFileDialog.getOpenFileName(
            self, "Load ICN draw bank", "", "Draw bank (*.json.gz *.json)"
        )[0]:
            self.chronos_norm_bank.setText(path)
            self._icn_bank_load = True

    def _norm_engine_changed(self, engine: str) -> None:
        for name, box in (
            ("dml", self._dml_box),
            ("ox_invariant", self._ox_box),
            ("regime_conditioned", self._regime_box),
            ("world_model", self._wm_box),
            ("path_conditional", self._path_box),
            ("tracer_ratio", self._tracer_box),
            ("simex_eiv", self._simex_box),
        ):
            box.setVisible(engine == name)
        self._sync_samples()

    def _norm_draws(self) -> bool:
        """Whether the normalisation as the panel stands draws the weather, so Samples counts.

        The standard engine on a trained model draws only for mc, control variates or
        block resampling; otherwise it averages exactly or over strata. The other
        engines and chronos keep Samples: they may draw.
        """
        if self.norm_engine.currentText() == "world_model":
            return self.norm_method.currentText() == "mc"
        if self._steps_use_chronos() or self.norm_engine.currentText() != "standard":
            return True
        return (
            self.norm_method.currentText() == "mc"
            or self.norm_control_vars.isChecked()
            or self.norm_block_hours.value() > 0
        )

    def _sync_samples(self) -> None:
        """Offer a Samples box only where its step draws the weather.

        Normalise greys it when the run averages deterministically; Decompose shows it
        only on chronos's standard engine, the one decomposition that draws.
        """
        if hasattr(self, "norm_block_hours"):
            draws = self._norm_draws()
            world = self.norm_engine.currentText() == "world_model"
            for widget in (self.norm_control_vars, self.norm_block_mode, self.norm_block_hours):
                widget.setEnabled(not world)
            approx = self.norm_engine.currentText() in (
                "standard",
                "dml",
            ) and self.norm_method.currentText() in ("auto", "fast", "quantized")
            self.norm_strata.setEnabled(approx)
            self.norm_anchors.setEnabled(approx)
            cfg(
                self.norm_samples,
                enabled=draws,
                tool_tip=_SAMPLES_TIP if draws else _SAMPLES_UNUSED_TIP,
            )
        if hasattr(self, "decom_samples"):
            self._decom_form.setRowVisible(
                self.decom_samples,
                self._steps_use_chronos() and self.decom_engine.currentText() == "standard",
            )

    def _refresh_chem_columns(self, numeric: list[str]) -> None:
        """Offer the loaded table's columns to the chemistry and causal-physics selectors."""
        for combo, prefs, lead in (
            (self.ox_o3_combo, ("O3",), ()),
            (self.ox_no2_combo, ("NO2",), ()),
            (self.ox_no_combo, ("NO",), ("(none)",)),
            (self.tracer_col_combo, ("CO", "NOX", "NOx", "NO", "Rn222", "RN222"), ()),
            (self.simex_var_combo, ("blh", "BLH", "ws", "WS"), ()),
        ):
            combo.clear()
            combo.addItems([*lead, *numeric])
            for pref in prefs:
                if pref in numeric:
                    combo.setCurrentText(pref)
                    break
        for lw, defaults in (
            (self.regime_precursors, {"NO2", "NO", "NOX", "CO", "SO2"}),
            (
                self.path_thermal_vars,
                {"T2M", "TEMP", "AIR_TEMP", "TEMPERATURE", "SSRD", "SRAD", "RH", "D2M"},
            ),
        ):
            _fill_checklist(lw, numeric, {c for c in numeric if c.upper() in defaults})

    def _build_decompose_box(self) -> Qw.QGroupBox:
        from ._groups import GroupEditor

        box = Qw.QGroupBox("Decompose")
        df_ = self._decom_form = make_form(box)
        self.decom_engine = make_combo(
            ("standard", "icn"),
            on_change=lambda _: self._sync_samples(),
            tip="standard: nested normalisation of the trained AutoML model.\nicn: in-context group-Shapley with the loaded Chronos estimator,\nbatched over shared weather draws (needs the chronos backend).",
        )
        self.decom_interactions = make_check(
            "Pairwise interactions",
            tip="Also compute exact second-order Grabisch–Roubens indices\n(standard: Shapley attribution; icn: the in-context coalition bank).",
        )
        self.decom_method = make_combo(
            ("emission", "meteorology"),
            on_change=self._decom_method_changed,
            tip="emission: split the normalised series into time scales\n(trend / seasonal / weekly / diurnal / noise).\nmeteorology: split observed − normalised into the contribution\nof each individual meteorological variable.",
        )
        self.decom_attribution = make_combo(
            ("auto", "sequential", "shapley"),
            tip="How observed − normalised is split among the variables (meteorology only).\nsequential: fix them one at a time; the split depends on the order.\nshapley: average each one's effect over every order (2^k normalisations\nfor k variables or groups, up to 10).\nauto: shapley when groups are given, else sequential.",
        )
        self.formal_shapley_btn = make_btn(
            "Formal Shapley preset",
            self._formal_shapley_preset,
            tip="Set the decomposition to the project's formal eight-variable Shapley run:\nmeteorology, exact Shapley attribution over all 2^k coalitions (256 for\neight variables), each coalition's weather averaged deterministically,\nand each variable counted alone (no groups). Ticks the eight formal predictors\n(ws, blh, t2m, rh2m, sp, tcc, tp, ssrd) when no model is trained yet.",
        )
        self.decom_groups, self._decom_groups_label, self.decom_samples = (
            GroupEditor(),
            Qw.QLabel("Groups"),
            make_spin(
                1,
                10_000,
                300,
                tip="Chronos's weather draws per normalisation: each is a full forward pass.",
            ),
        )
        self.decom_button = make_btn(
            "▶  Run decomposition",
            self._run_decompose,
            primary=True,
            shortcut="Ctrl+2",
            tip="Split the observed series into additive contributions\n(nested normalisation).",
        )
        _add_rows(
            df_,
            ("Engine", self.decom_engine),
            self.decom_interactions,
            ("Method", self.decom_method),
            ("Attribution", self.decom_attribution),
            self.formal_shapley_btn,
            self._decom_groups_label,
            self.decom_groups,
            ("Samples", self.decom_samples),
        )
        self._decom_method_changed(self.decom_method.currentText())
        self._sync_samples()
        df_.addRow(self.decom_button)
        return box

    def _formal_shapley_preset(self) -> None:
        self.decom_method.setCurrentText("meteorology")
        self.decom_attribution.setCurrentText("shapley")
        self.decom_groups.clear()
        available = [self.feature_list.item(i).text() for i in range(self.feature_list.count())]
        missing = [v for v in self.FORMAL_SHAPLEY_VARS if v not in available]
        if getattr(self, "model", None) is not None:
            met = [f for f in self.trained_features if f not in TIME_VARS]
            source = "the trained model"
            selection = (
                "its eight meteorological predictors are the formal set"
                if set(met) == set(self.FORMAL_SHAPLEY_VARS)
                else "the formal protocol has eight predictors (ws, blh, t2m, rh2m, sp, tcc, tp, ssrd); tick those and train again to match it"
            )
        else:
            if missing:
                met, selection = (
                    [v for v in self.FORMAL_SHAPLEY_VARS if v in available],
                    f"the table has no {', '.join(missing)}; tick the eight formal predictors once they are loaded, then train",
                )
            else:
                met = list(self.FORMAL_SHAPLEY_VARS)
                _fill_checklist(self.feature_list, available, set(met))
                selection = "the eight formal predictors are ticked for the next training"
            source = "the features ticked for training"
        n = len(met)
        coalitions = (
            f"{2**n:,} coalition{'s' if n != 1 else ''} (exact)"
            if 0 < n <= 10
            else "too many for exact Shapley values — group or reduce the predictors"
        )
        self.statusBar().showMessage(
            f"Formal Shapley preset: meteorology, each coalition averaged deterministically, no groups; {n} variable{'s' if n != 1 else ''} in {source} → {coalitions}. {selection[:1].upper()}{selection[1:]}."
        )

    def _build_rolling_box(self) -> Qw.QGroupBox:
        box = Qw.QGroupBox("Rolling normalisation")
        self.roll_window, self.roll_step, self.roll_samples = (
            make_spin(1, 365, 14, suffix=" d"),
            make_spin(1, 365, 7, suffix=" d"),
            make_spin(1, 10_000, 100),
        )
        self.roll_button = make_btn(
            "▶  Run rolling normalisation",
            self._run_rolling,
            primary=True,
            shortcut="Ctrl+3",
            tip="Windowed re-normalisation — reveals slow changes in the\nemission signal. Resamples the variables ticked under Normalise.",
        )
        form = make_form(box)
        _add_rows(
            form,
            ("Window", self.roll_window),
            ("Step", self.roll_step),
            ("Samples", self.roll_samples),
            self.roll_button,
        )
        # Each window averages the weather deterministically: Samples would change
        # nothing. Kept, hidden, so saved sessions and configs still restore it.
        form.setRowVisible(self.roll_samples, False)
        return box

    def _build_multiscale_box(self) -> Qw.QGroupBox:
        box = cfg(
            Qw.QGroupBox("Multi-scale decomposition"),
            tool_tip="Differences Y_fast − Y_meso − Y_slow − Y_∞ isolate the meteorological residual specific to each timescale — like wavelet detail coefficients or MSTL's trend/seasonal/remainder.",
        )
        self.ms_fast, self.ms_meso, self.ms_slow, self.ms_samples = (
            make_spin(1, 3650, 14, suffix=" d"),
            make_spin(1, 3650, 90, suffix=" d"),
            make_spin(1, 3650, 365, suffix=" d"),
            make_spin(1, 10_000, 100),
        )
        self._ms_button_tip = "Runs rolling normalisation at three window widths and differences\nthem against each other and against the normalisation's Y_∞ — needs\nthe normalisation to have been run first, and is roughly 3× the cost\nof a single Rolling run."
        self.ms_button = make_btn(
            "▶  Multi-scale decomposition",
            self._run_multiscale,
            primary=True,
            shortcut="Ctrl+4",
            tip=self._ms_button_tip,
        )
        form = make_form(box)
        _add_rows(
            form,
            ("Fast window", self.ms_fast),
            ("Meso window", self.ms_meso),
            ("Slow window", self.ms_slow),
            ("Samples", self.ms_samples),
            self.ms_button,
        )
        # Three rolling runs, as deterministic as the Rolling box's: hidden likewise.
        form.setRowVisible(self.ms_samples, False)
        return box

    def _build_trend_box(self) -> Qw.QGroupBox:
        box = cfg(
            Qw.QGroupBox("Trend analysis"),
            tool_tip="Mann–Kendall and Theil–Sen on the series, with a block-bootstrap correction where its residuals are autocorrelated -- which is which p to quote said in the Trend tab. With more than one segment, a segmented fit instead: where the trend breaks, if it does.",
        )
        self.trend_series = make_combo(
            _SERIES_ITEMS,
            tip="Which series to test. The decomposition's parts need a decomposition first; the observed target only the model.\nThe emission part is the series the whole toolkit exists to trend: what weather does not explain. The long-term trend is the separated part of it: the recurring calendar cycles already taken out, so a cleaner fit -- the series the decomposition's Trend (long-term) panel draws.",
        )
        self.tre_seasonal = make_combo(
            ("auto", "none", "24", "7", "12"),
            tip="Sen's seasonal test pairs by calendar slot (hour 14 with hour 14, ...), which is the right test of a record that carries a repeating cycle.\nauto: from the record's step (hourly → 24, 30-minute → 48, daily → 7, monthly → 12), falling back to the classical test where the record is not a whole number of periods.\n24 hourly / 7 daily / 12 monthly where auto would guess wrong.\nWith Segments > 1 the cycle's slot means are fitted with one line and removed before the break search: a cycle left in hides breaks.",
        )
        self.tre_segments = make_spin(
            1,
            4,
            1,
            on_change=self._trend_segments_changed,
            tip="One segment: the single-slope test (Mann–Kendall, Theil-Sen).\nTwo or more: a segmented fit -- the record is split where the trend breaks, if it breaks, each segment reported with its own slope and interval; the break's p is the block bootstrap's, over the search.\nThe fit runs on the Series chosen above: the long-term trend is the cleaner input (the cycles are in their own components), the emission part it for the whole de-weathered signal. Raising this moves a still-default emission-part choice to the long-term trend.",
        )
        self.tre_n_bootstrap = make_spin(100, 20_000, 1000)
        self.tre_aggregate = make_combo(
            ("none", "monthly"),
            tip="Aggregate the series before testing. 'monthly' takes monthly means -- the scale a 12-point block bootstrap and the project's trend intervals are written for.",
        )
        self.tre_bootstrap = make_combo(
            ("moving", "residual"),
            tip="moving: resample contiguous blocks of the series (the default, repairs serial correlation in the values).\nresidual: resample blocks of the fitted trend's residuals and add them back -- the trend is preserved (the published protocol, with 12-month blocks and 2,000 replicates).",
        )
        self.tre_estimator = make_combo(
            ("ols", "theil-sen"),
            tip="Slope recomputed in each bootstrap draw. OLS is O(n) and suits a long record; Theil-Sen is robust but O(n^2) per draw, so use it on a monthly or otherwise short series (the published protocol uses Theil-Sen).",
        )
        self.tre_block = make_spin(
            0,
            1000,
            0,
            special="auto",
            tip="Bootstrap block length in points. 12 on a monthly series is twelve months (the published protocol); auto uses the Politis-Romano/week rule.",
        )
        self.trend_after = make_check(
            "Run after each emission decomposition",
            tip="Each finished emission decomposition starts the test of its emission part, in the background, under this box's settings; the Segments row says whether it is the single-slope test or the segmented fit.",
        )
        self.trend_button = make_btn(
            "▶  Run trend analysis",
            self._run_trend,
            primary=True,
            shortcut="Ctrl+5",
            tip="One segment: Mann–Kendall, Theil–Sen slope and its interval, the block-bootstrap correction where the record is autocorrelated.\nTwo or more: the segmented fit -- where the trend breaks, each segment with its own slope and interval. Seconds, not minutes.",
        )
        _add_rows(
            make_form(box),
            ("Series", self.trend_series),
            ("Seasonal period", self.tre_seasonal),
            ("Segments", self.tre_segments),
            ("Bootstrap replicates", self.tre_n_bootstrap),
            ("Aggregation", self.tre_aggregate),
            ("Bootstrap scheme", self.tre_bootstrap),
            ("Replicate slope", self.tre_estimator),
            ("Block length", self.tre_block),
            self.trend_after,
            self.trend_button,
        )
        return box

    def _trend_segments_changed(self, value: int) -> None:
        if value > 1 and self.trend_series.currentText().startswith("emission"):
            self.trend_series.setCurrentText("long-term trend (separated)")

    def _build_events_box(self) -> Qw.QGroupBox:
        box = cfg(
            Qw.QGroupBox("Events & anomalies"),
            tool_tip="Scores every timestamp for how far it strays from the record's normal behaviour, then flags the consecutive stretches above a threshold -- the smoke episodes, the plume events. The scores and the flagged windows land on the Events tab.",
        )
        self.events_series = make_combo(
            _SERIES_ITEMS,
            tip="Which series to score. The decomposition's parts need a decomposition first; the observed target only the model.\nAnomalies of the emission part are departures from the meteorologically normal -- events the weather did not cause.",
        )
        self.events_method = make_combo(
            ("iqr", "isolation", "stl_residual"),
            on_change=self._events_method_changed,
            tip="iqr: |value - median| / IQR, the robust univariate score; the threshold below is in multiples of it.\nisolation: an IsolationForest over the value and its lags, which catches shapes a univariate score cannot -- a spike train, a level shift. It scores against its own boundary: the threshold row does not apply.\nstl_residual: the score of the seasonal-decomposition residual -- what stands out against the record's own cycle, not against its whole distribution.",
        )
        self.events_k = make_spin(
            1.0,
            10.0,
            3.0,
            step=0.5,
            double=True,
            tip="The threshold, in multiples of the IQR (of the residual IQR under stl_residual): 3 flags what sits beyond median + 3*IQR.\nLower flags more; on an autocorrelated hourly record even k=3 flags the tails of ordinary weather -- raise it, or raise the minimum length, until only the episodes remain.",
        )
        self.events_min_len = make_spin(
            1,
            240,
            3,
            tip="Shortest flagged stretch, in steps of the record (hours for an hourly one). 1 keeps single-step spikes; 3 reads as episodes rather than instrument flickers.",
        )
        self.events_button = make_btn(
            "▶  Find events",
            self._run_events,
            primary=True,
            shortcut="Ctrl+6",
            tip="Score every timestamp and flag the consecutive stretches above the threshold. iqr is instant; isolation and stl_residual fit a model over the record first and take a few seconds more.",
        )
        _add_rows(
            make_form(box),
            ("Series", self.events_series),
            ("Method", self.events_method),
            ("Threshold k", self.events_k),
            ("Min length", self.events_min_len),
            self.events_button,
        )
        return box

    def _events_method_changed(self, method: str) -> None:
        self.events_k.setEnabled(method != "isolation")

    def _build_unc_box(self) -> Qw.QGroupBox:
        box = cfg(
            Qw.QGroupBox("Uncertainty decomposition"),
            tool_tip="Of the band a model's estimate carries, how much is the met resampling and how much the model form? An ensemble of members, each trained on its own seed, predicts the same shared met draws; the per-date spread splits orthogonally into weather, model and their interaction. Minutes, not seconds: every member is a fresh fit.",
        )
        self.unc_samples = make_spin(
            2,
            10_000,
            300,
            tip="Met resamples shared by every member (the weather factor).\nThe Normalise page's count, kept here so the two agree.",
        )
        self.unc_models = make_spin(
            2,
            30,
            4,
            tip="Ensemble members, each trained on its own seed (the model-form factor). Two is the floor: with one member there is no model-form variance to attribute. The cost is this many fits, so the default stays small.",
        )
        self.unc_backend = make_combo(
            ("lightgbm", "flaml"),
            tip="How each member is trained. lightgbm: a fast random search on every member.\nflaml: an AutoML search per member, at the cost of its budget each.",
        )
        self.unc_button = make_btn(
            "▶  Run uncertainty decomposition",
            self._run_unc,
            primary=True,
            shortcut="Ctrl+7",
            tip="Split the total per-date spread into weather, model form and their\ninteraction, each member on the same met draws.",
        )
        _add_rows(
            make_form(box),
            ("Samples", self.unc_samples),
            ("Models", self.unc_models),
            ("Member backend", self.unc_backend),
            self.unc_button,
        )
        return box

    def _build_pdp_box(self) -> Qw.QGroupBox:
        box = Qw.QGroupBox("Partial dependence")
        self.pdp_vars = make_checklist(
            max_h=120, tip="Filled with the trained features after training."
        )
        self.pdp_grid = make_spin(5, 500, 50)
        self.pdp_time_btn = cfg(
            toggle_button(
                "Time variables",
                "Toggle date_unix / day_julian / weekday / hour:\nclick to tick all of them, click again to untick.",
            ),
            size_policy=(Qw.QSizePolicy.Policy.Expanding, Qw.QSizePolicy.Policy.Fixed),
            on={"toggled": lambda c: self._toggle_pdp_vars(c, TIME_VARS)},
        )
        self.pdp_met_btn = cfg(
            toggle_button(
                "Met only",
                "Toggle the recognised meteorological variables:\nclick to tick all of them, click again to untick.",
            ),
            size_policy=(Qw.QSizePolicy.Policy.Expanding, Qw.QSizePolicy.Policy.Fixed),
            on={"toggled": lambda c: self._toggle_pdp_vars(c, None)},
        )
        self.pdp_button = make_btn(
            "▶  Compute PDP",
            self._run_pdp,
            primary=True,
            shortcut="Ctrl+8",
            tip="Partial-dependence curves: how the model's prediction\nresponds to each variable.",
        )
        vbox(
            Qw.QLabel("Variables"),
            self.pdp_vars,
            hbox(Qw.QLabel("Grid points"), self.pdp_grid, stretch=True),
            hbox((self.pdp_time_btn, 1), (self.pdp_met_btn, 1), margins=(0, 0, 0, 0)),
            self.pdp_button,
            parent=box,
        )
        return box

    def _set_norm_vars_met_only(self) -> None:
        for i in range(self.norm_vars.count()):
            it = self.norm_vars.item(i)
            it.setCheckState(
                Qc.Qt.CheckState.Checked if is_met(it.text()) else Qc.Qt.CheckState.Unchecked
            )

    def _selected_norm_vars(self) -> list[str]:
        return _checked_items(self.norm_vars)

    def _toggle_pdp_vars(self, checked: bool, names: tuple[str, ...] | None) -> None:
        state = Qc.Qt.CheckState.Checked if checked else Qc.Qt.CheckState.Unchecked
        for i in range(self.pdp_vars.count()):
            it = self.pdp_vars.item(i)
            if (it.text() in names) if names is not None else is_met(it.text()):
                it.setCheckState(state)

    def _reset_pdp_toggle_buttons(self) -> None:
        for btn in (self.pdp_time_btn, self.pdp_met_btn):
            btn.blockSignals(True)
            btn.setChecked(False)
            btn.blockSignals(False)

    def _decom_method_changed(self, method: str) -> None:
        on = method == "meteorology"
        self.decom_attribution.setEnabled(on)
        self._decom_form.setRowVisible(self._decom_groups_label, on)
        self._decom_form.setRowVisible(self.decom_groups, on)
        if on and (panel := getattr(self, "param_panel", None)) is not None:
            panel.refit()
