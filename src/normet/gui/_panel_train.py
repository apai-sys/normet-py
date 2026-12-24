"""Step 1's parameter box: backend, split, budget, seed, device, and fine-tuning."""

from __future__ import annotations

from PySide6 import QtCore as Qc
from PySide6 import QtWidgets as Qw

from . import _chronos
from ._lists import _checked_items
from ._widgets import (
    cfg,
    hbox,
    hint_label,
    make_btn,
    make_checklist,
    make_combo,
    make_form,
    make_spin,
)


class TrainPanelMixin(Qw.QMainWindow):
    def _build_train_box(self) -> Qw.QGroupBox:
        box = Qw.QGroupBox("Train model")
        form = self._train_form = make_form(box)
        self.backend_combo = make_combo(
            ("flaml", "lightgbm", _chronos.BACKEND),
            on_change=self._train_backend_changed,
            tip="flaml = AutoML search (uses the search trials below).\nlightgbm = LightGBM with random hyperparameter search.\nchronos = zero-shot foundation model; nothing is trained.",
        )
        chronos_ok, chronos_why = _chronos.chronos_availability()
        if not chronos_ok:
            cfg(self.backend_combo.model().item(2), enabled=False, tool_tip=chronos_why)
        form.addRow("Backend", self.backend_combo)

        self.split_combo, self._split_label = (
            make_combo(
                ("random", "ts", "month_ts", "season_ts"), tip="How the train/test split is drawn."
            ),
            Qw.QLabel("Split method"),
        )
        self.train_fraction_spin, self._train_fraction_label = (
            make_spin(0.1, 0.95, 0.75, step=0.05, double=True),
            Qw.QLabel("Training fraction"),
        )
        self.budget_spin, self._budget_label = (
            make_spin(1, 500, 30, tip="AutoML search trials (flaml backend)."),
            Qw.QLabel("Search trials"),
        )
        self._budget_values, self._prev_backend = {"flaml": 30, "lightgbm": 6}, "flaml"
        self._norm_samples_parked, self._decom_samples_parked, self._norm_samples_is_chronos = (
            _chronos.DEFAULT_SAMPLES,
            _chronos.DEFAULT_SAMPLES,
            False,
        )

        self.estimator_list = make_checklist(
            max_h=96,
            tip="AutoML estimators flaml may try (searched within the search trials).\nlgbm is the fastest and usually sufficient; tick more to widen the search.",
        )
        for name, tip in (
            ("lgbm", "LightGBM (default, fast)"),
            ("xgboost", "XGBoost"),
            ("xgb_limitdepth", "XGBoost, depth-limited"),
            ("rf", "Random forest"),
            ("extra_tree", "Extra trees"),
            ("histgb", "Histogram gradient boosting (sklearn)"),
        ):
            item = Qw.QListWidgetItem(name)
            item.setFlags(item.flags() | Qc.Qt.ItemFlag.ItemIsUserCheckable)
            cfg(
                item,
                check_state=Qc.Qt.CheckState.Checked
                if name == "lgbm"
                else Qc.Qt.CheckState.Unchecked,
                tool_tip=tip,
            )
            self.estimator_list.addItem(item)
        self._estimator_label, self.seed_spin, self._seed_label = (
            Qw.QLabel("Estimators"),
            make_spin(0, 2_147_483_647, 7_654_321),
            Qw.QLabel("Seed"),
        )
        self.train_cores, self._train_cores_label = (
            make_spin(
                0,
                64,
                0,
                special="auto",
                tip="CPU threads for model training & walk-forward CV.\nauto: LightGBM uses available cores (up to 8); FLAML uses cpu_count − 1 (up to 8).",
            ),
            Qw.QLabel("CPU cores"),
        )
        self._chronos_hint = cfg(
            hint_label(
                "Chronos is zero-shot — nothing is trained, so there is no budget, search space or train/test split. The first run downloads about 500 MB of weights. Meteorology enters through the model's covariate channel; the ticked features below are what it sees."
            ),
            visible=False,
        )
        self._device_label = cfg(Qw.QLabel("Device"), visible=False)
        self.device_combo = cfg(
            make_combo(
                ("auto", "cpu", "cuda", "mps"),
                tip="Where Chronos runs.\nauto: CUDA, else Apple Silicon (mps), else CPU.\nEvery Monte-Carlo sample is a full forward pass, so this is the difference between minutes and hours.",
            ),
            visible=False,
        )
        self.train_button = make_btn(
            "▶  Train model",
            self._run_train,
            primary=True,
            shortcut="Ctrl+Return",
            tip="Prepare the data and train the machine-learning model.\nEverything below needs a trained model.",
        )
        self.train_hint = hint_label("Open data to train the model.", small=True)
        self.cv_folds_spin, self._cv_folds_label = (
            make_spin(
                2,
                10,
                5,
                tip="Walk-forward folds. Each fold trains on all data before its test block\nand scores the block after it, so no future hour is ever in training.",
            ),
            Qw.QLabel("CV folds"),
        )
        self.lgb_rounds, self._lgb_rounds_label = (
            make_spin(
                50,
                20_000,
                400,
                tip="Boosting rounds for the final LightGBM fit (num_boost_round). Early stopping may end it sooner.",
            ),
            Qw.QLabel("LGB rounds"),
        )
        self.lgb_early, self._lgb_early_label = (
            make_spin(
                0,
                500,
                30,
                tip="Rounds without improvement before a LightGBM fit stops (0: no early stopping). 30 is the project protocol.",
            ),
            Qw.QLabel("LGB early stop"),
        )
        self.lgb_cv_folds, self._lgb_cv_label = (
            make_spin(
                2,
                10,
                5,
                tip="Folds the LightGBM hyperparameter search cross-validates on. Separate from the walk-forward CV below, which scores the chosen form.",
            ),
            Qw.QLabel("LGB search folds"),
        )
        self.cv_button = make_btn(
            "▶  Walk-forward CV",
            self._run_cv,
            primary=True,
            tip="Retrain on expanding windows and score each future block.\nChecks the single split's R² against future-ordered evidence.\nNeeds a trained model, and takes that training time once per fold.",
        )

        for row in (
            (self._split_label, self.split_combo),
            (self._train_fraction_label, self.train_fraction_spin),
            (self._budget_label, self.budget_spin),
            (self._estimator_label, self.estimator_list),
            (self._seed_label, self.seed_spin),
            (self._train_cores_label, self.train_cores),
            self._chronos_hint,
            (self._device_label, self.device_combo),
            self.train_button,
            self.train_hint,
            (self._cv_folds_label, self.cv_folds_spin),
            (self._lgb_rounds_label, self.lgb_rounds),
            (self._lgb_early_label, self.lgb_early),
            (self._lgb_cv_label, self.lgb_cv_folds),
            self.cv_button,
        ):
            form.addRow(*row) if isinstance(row, tuple) else form.addRow(row)
        for w in (
            self.lgb_rounds,
            self.lgb_early,
            self.lgb_cv_folds,
            self._lgb_rounds_label,
            self._lgb_early_label,
            self._lgb_cv_label,
        ):
            w.setVisible(False)

        self._ft_box = cfg(Qw.QWidget(), visible=False)
        ft = make_form(self._ft_box, margins=(0, 0, 0, 0))
        self.ft_mode = make_combo(
            ("lora", "full"),
            tip="lora: train small adapters, leave the base weights alone (needs peft).\nfull: update all 119M parameters; overfits a single site's record more easily.",
        )
        if not _chronos.can_lora():
            self.ft_mode.model().item(0).setEnabled(False)
            self.ft_mode.setCurrentText("full")
        self.ft_model = cfg(
            Qw.QLineEdit(_chronos.finetune_checkpoint()),
            tool_tip="Checkpoint the fine-tune adapts. Chronos-3 has no fit(), so this\ndefaults to amazon/chronos-2; the returned model runs that checkpoint.",
        )
        self.ft_steps = make_spin(
            1,
            100_000,
            300,
            tip="Optimiser steps. On a CPU this takes a while; a GPU or Apple Silicon helps.",
        )
        self.ft_button = make_btn(
            "▶  Fine-tune Chronos",
            self._run_finetune,
            primary=True,
            tip="Adapt the loaded checkpoint to this site's own record. The tuned weights\nreplace the model for this session; Load Chronos again to go back.",
        )
        self.ft_save_button, self.ft_load_button = (
            make_btn("Save checkpoint…", self._save_chronos_checkpoint),
            make_btn("Load checkpoint…", self._load_chronos_checkpoint),
        )
        for row in (
            ("Fine-tune", self.ft_mode),
            ("Base checkpoint", self.ft_model),
            ("Steps", self.ft_steps),
            self.ft_button,
            hbox(self.ft_save_button, self.ft_load_button, wrap=True),
        ):
            ft.addRow(*row) if isinstance(row, tuple) else ft.addRow(row)
        form.addRow(self._ft_box)
        return box

    def _train_backend_changed(self, backend: str) -> None:
        is_chronos = backend == _chronos.BACKEND
        for w in (
            self._budget_label,
            self.budget_spin,
            self._estimator_label,
            self.estimator_list,
            self._split_label,
            self.split_combo,
            self._train_fraction_label,
            self.train_fraction_spin,
            self._seed_label,
            self.seed_spin,
            self._train_cores_label,
            self.train_cores,
            self._cv_folds_label,
            self.cv_folds_spin,
            self.cv_button,
        ):
            w.setVisible(not is_chronos)
        for w in (self._chronos_hint, self._ft_box, self._device_label, self.device_combo):
            w.setVisible(is_chronos)
        self.train_button.setText("▶  Load Chronos" if is_chronos else "▶  Train model")
        self._sync_step_backend()
        for w in (
            self._lgb_rounds_label,
            self.lgb_rounds,
            self._lgb_early_label,
            self.lgb_early,
            self._lgb_cv_label,
            self.lgb_cv_folds,
        ):
            w.setVisible(backend == "lightgbm")
        if is_chronos:
            return
        self._budget_values[self._prev_backend] = self.budget_spin.value()
        self._prev_backend = backend
        self._budget_label.setText("Search trials")
        cfg(
            self.budget_spin,
            range=(1, 500),
            suffix="",
            tool_tip="AutoML search trials (flaml backend)."
            if backend == "flaml"
            else "Random hyperparameter-search trials (LightGBM backend).",
            value=self._budget_values.get(backend, 30 if backend == "flaml" else 6),
        )
        self._estimator_label.setVisible(backend == "flaml")
        self.estimator_list.setVisible(backend == "flaml")

    def _sync_step_backend(self) -> None:
        """Set the pages after training for the backend their steps run on.

        That is the model's once there is one: choosing another backend on the Model
        page changes what the next training makes, not what the window holds.
        """
        if not hasattr(self, "decom_samples") or not hasattr(self, "_chronos_norm_box"):
            return
        chronos = self._steps_use_chronos()
        self._chronos_norm_box.setVisible(chronos)
        if chronos != self._norm_samples_is_chronos:
            self._norm_samples_parked, r1 = self.norm_samples.value(), self._norm_samples_parked
            self.norm_samples.setValue(r1)
            self._decom_samples_parked, r2 = self.decom_samples.value(), self._decom_samples_parked
            self.decom_samples.setValue(r2)
            self._norm_samples_is_chronos = chronos
        self._sync_samples()
        cfg(
            self.decom_method.model().item(0),
            enabled=not chronos,
            tool_tip="Not on chronos: it reads the calendar off the target's own history."
            if chronos
            else "",
        )
        if chronos:
            self.decom_method.setCurrentText("meteorology")

    def _selected_estimators(self) -> list[str]:
        return _checked_items(self.estimator_list)

    def _model_config(self, backend: str | None = None) -> dict:
        current = self.backend_combo.currentText()
        backend = backend or current
        budget = (
            self.budget_spin.value()
            if backend == current
            else self._budget_values.get(backend, 30 if backend == "flaml" else 6)
        )
        if backend == "flaml":
            return {"max_iter": budget, "estimator_list": self._selected_estimators() or ["lgbm"]}
        if backend == "lightgbm":
            return {
                "n_trials": budget,
                "cv_folds": self.lgb_cv_folds.value(),
                "nrounds": self.lgb_rounds.value(),
                "early_stopping_rounds": self.lgb_early.value(),
            }
        return {}

    def _selected_device(self) -> str | None:
        return None if (choice := self.device_combo.currentText()) == "auto" else choice

    def _is_chronos(self) -> bool:
        return self.backend_combo.currentText() == _chronos.BACKEND
