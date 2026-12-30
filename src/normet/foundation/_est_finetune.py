"""LoRA and full fine-tuning, adapter persistence, and checkpoint loading for ChronosEstimator."""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _est() -> Any:
    from . import estimator

    return estimator


def pipeline_for_finetune(self: Any, model_name: str) -> Any:
    if self.model_name == model_name and self._pipeline is not None:
        pipe = self._pipeline
    else:
        auto = _est()._is_auto_device(self.device)
        self.device = _est().resolve_device(self.device)
        pipe, self.device = _est()._load_pipeline_on(model_name, self.device, auto)
        if self.model_name == model_name:
            self._pipeline, self._quantiles = pipe, np.asarray(pipe.quantiles, dtype=float)
    if _est()._pipeline_family(pipe) == "chronos-3":
        raise ValueError(
            f"{model_name!r} is a Chronos-3 checkpoint; Chronos3Pipeline.fit() is not implemented, "
            f"so it cannot be fine-tuned. Pass a Chronos-2 checkpoint through model_name (for example {_est().FINETUNE_MODEL!r})."
        )
    if not hasattr(pipe, "fit"):
        raise ValueError(
            f"{model_name!r} loaded a {type(pipe).__name__}, which has no fit(); only "
            f"a Chronos-2 checkpoint can be fine-tuned. Pass one through model_name (for example {_est().FINETUNE_MODEL!r})."
        )
    return pipe


def validate_finetune_frames(
    self: Any, seq: Sequence[pd.DataFrame], target: str, all_covs: Sequence[str], label: str
) -> None:
    for f in seq:
        if target not in f.columns:
            raise KeyError(f"target column absent from {label}: {target!r}")
        self._check_index(f.index)
        missing = [c for c in all_covs if c not in f.columns]
        if missing:
            raise KeyError(f"covariate columns absent from {label}: {missing}")


def finetune(
    self: Any,
    df: pd.DataFrame,
    target: str,
    *,
    mode: str = "lora",
    model_name: str | None = None,
    prediction_length: int | None = None,
    covariates: Sequence[str] | None = None,
    past_only_covariates: Sequence[str] | None = None,
    validation_df: pd.DataFrame | None = None,
    learning_rate: float | None = None,
    num_steps: int = 1000,
    batch_size: int = 32,
    output_dir: str | Path | None = None,
    lora_config: Mapping[str, Any] | None = None,
    min_past: int | None = None,
    callbacks: Sequence[Any] | None = None,
    **trainer_kwargs: Any,
) -> Any:
    """Adapt the checkpoint to one site's record and return a new estimator."""
    return self.finetune_multisite(
        [df],
        target,
        mode=mode,
        model_name=model_name,
        prediction_length=prediction_length,
        covariates=covariates,
        past_only_covariates=past_only_covariates,
        validation_frames=[validation_df] if validation_df is not None else None,
        learning_rate=learning_rate,
        num_steps=num_steps,
        batch_size=batch_size,
        output_dir=output_dir,
        lora_config=lora_config,
        min_past=min_past,
        callbacks=callbacks,
        **trainer_kwargs,
    )


def finetune_multisite(
    self: Any,
    frames: Mapping[str, pd.DataFrame] | Sequence[pd.DataFrame],
    target: str,
    *,
    mode: str = "lora",
    model_name: str | None = None,
    prediction_length: int | None = None,
    covariates: Sequence[str] | None = None,
    past_only_covariates: Sequence[str] | None = None,
    validation_frames: Mapping[str, pd.DataFrame] | Sequence[pd.DataFrame] | None = None,
    learning_rate: float | None = None,
    num_steps: int = 1000,
    batch_size: int = 32,
    output_dir: str | Path | None = None,
    lora_config: Mapping[str, Any] | None = None,
    min_past: int | None = None,
    callbacks: Sequence[Any] | None = None,
    **trainer_kwargs: Any,
) -> Any:
    """Adapt the checkpoint jointly across several site frames and return a new estimator."""
    target_model = model_name or _est().FINETUNE_MODEL
    if mode not in ("lora", "full"):
        raise ValueError(f"mode must be 'lora' or 'full', got {mode!r}")
    if min_past is not None and int(min_past) < 1:
        raise ValueError(f"min_past must be >= 1, got {min_past}")
    seq = list(frames.values()) if isinstance(frames, Mapping) else list(frames)
    if not seq:
        raise ValueError("frames is empty; nothing to fine-tune on")
    for f in seq:
        if target not in f.columns:
            raise KeyError(f"target column absent from frame: {target!r}")
    if mode == "lora" and importlib.util.find_spec("peft") is None:
        raise ImportError(
            "mode='lora' requires peft. Install it with `pip install peft`, or "
            "pass mode='full' if you meant to update every parameter."
        )
    horizon = int(prediction_length or self.prediction_length)
    cols, past_only_cols = self._resolve_cols(seq[0], target, covariates, past_only_covariates)
    all_covs = [*cols, *past_only_cols]
    self._validate_finetune_frames(seq, target, all_covs, "frame")
    inputs = self._training_inputs_many(seq, target, cols, horizon, past_only_cols=past_only_cols)
    validation: list[Any] | None = None
    if validation_frames is not None:
        val_seq = (
            list(validation_frames.values())
            if isinstance(validation_frames, Mapping)
            else list(validation_frames)
        )
        if not val_seq:
            raise ValueError("validation_frames is empty")
        self._validate_finetune_frames(val_seq, target, all_covs, "validation frame")
        validation = self._training_inputs_many(
            val_seq, target, cols, horizon, past_only_cols=past_only_cols
        )

    lr = (1e-5 if mode == "lora" else 1e-6) if learning_rate is None else learning_rate
    _est().log.info(
        "Fine-tuning %s (%s) on %d series (%d rows) for horizon %d, %d steps at lr %g",
        target_model,
        mode,
        len(seq),
        sum(len(f) for f in seq),
        horizon,
        num_steps,
        lr,
    )
    fit_kwargs: dict[str, Any] = dict(trainer_kwargs)
    if min_past is not None:
        fit_kwargs["min_past"] = int(min_past)
    if callbacks is not None:
        fit_kwargs["callbacks"] = list(callbacks)
    tuned = self._pipeline_for_finetune(target_model).fit(
        inputs,
        prediction_length=horizon,
        validation_inputs=validation,
        finetune_mode=mode,
        lora_config=dict(lora_config) if lora_config is not None else None,
        context_length=self.context_length,
        learning_rate=lr,
        num_steps=num_steps,
        batch_size=batch_size,
        output_dir=output_dir,
        **fit_kwargs,
    )
    out = _est().ChronosEstimator(
        model_name=target_model,
        prediction_length=self.prediction_length,
        context_length=self.context_length,
        met_covariates=cols,
        use_calendar=self.use_calendar,
        device=self.device,
        batch_size=self.batch_size,
        min_context_coverage=self.min_context_coverage,
        past_only_covariates=past_only_cols or None,
    )
    out._pipeline, out._quantiles, out.target_col, out.feature_cols = (
        tuned,
        np.asarray(tuned.quantiles, dtype=float),
        target,
        list(cols),
    )
    return out


def save(self: Any, path: str | Path) -> Path:
    """Persist the loaded/fine-tuned Chronos pipeline and ``normet_estimator.json`` metadata."""
    if self._pipeline is None:
        raise RuntimeError("No Chronos pipeline is loaded to save. Load or finetune() first.")
    dest = Path(path)
    dest.mkdir(parents=True, exist_ok=True)
    self._pipeline.save_pretrained(dest)
    meta = {
        "schema_version": 1,
        "model_name": self.model_name,
        "prediction_length": self.prediction_length,
        "context_length": self.context_length,
        "met_covariates": self.met_covariates,
        "past_only_covariates": self.past_only_covariates,
        "use_calendar": self.use_calendar,
        "batch_size": self.batch_size,
        "min_context_coverage": self.min_context_coverage,
        "target_col": self.target_col,
        "feature_cols": self.feature_cols,
    }
    (dest / "normet_estimator.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
    )
    return dest


def load(cls: type[Any], path: str | Path, *, device: str | None = None) -> Any:
    """Load a saved :class:`ChronosEstimator` directory or PEFT LoRA adapter."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Saved Chronos estimator directory not found: {src}")
    meta_path = src / "normet_estimator.json"
    meta: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )
    pipeline, landed = _est()._load_pipeline_on(
        str(src), _est().resolve_device(device), _est()._is_auto_device(device)
    )
    est = cls(
        model_name=str(meta.get("model_name", src)),
        prediction_length=int(meta.get("prediction_length", 168)),
        context_length=int(meta.get("context_length", 2048)),
        met_covariates=meta.get("met_covariates"),
        use_calendar=bool(meta.get("use_calendar", True)),
        device=landed,
        batch_size=int(meta.get("batch_size", 32)),
        min_context_coverage=float(meta.get("min_context_coverage", 0.25)),
        past_only_covariates=meta.get("past_only_covariates"),
    )
    est._pipeline, est._quantiles = pipeline, np.asarray(pipeline.quantiles, dtype=float)
    est.target_col, est.feature_cols = (
        meta.get("target_col"),
        list(meta.get("feature_cols") or []),
    )
    return est


def training_inputs(
    self: Any,
    df: pd.DataFrame,
    target: str,
    cols: Sequence[str],
    horizon: int,
    past_only_cols: Sequence[str] = (),
) -> list[Any]:
    return self._training_inputs_many([df], target, cols, horizon, past_only_cols=past_only_cols)


def training_inputs_many(
    self: Any,
    frames: Sequence[pd.DataFrame],
    target: str,
    cols: Sequence[str],
    horizon: int,
    past_only_cols: Sequence[str] = (),
) -> list[Any]:
    from chronos.chronos2 import preprocess

    all_cols = list(dict.fromkeys([*cols, *past_only_cols]))
    items = [
        {
            "target": frame[target].to_numpy(np.float32),
            "past_covariates": {
                c: _est()._as_category_values(frame[c])
                if _est()._is_categorical(frame[c])
                else frame[c].to_numpy(np.float32)
                for c in all_cols
            },
        }
        for frame in frames
    ]
    return list(
        preprocess.from_list_of_dicts(
            items, prediction_length=horizon, known_covariates_names=list(cols)
        )
    )
