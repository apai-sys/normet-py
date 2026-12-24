"""Unified Chronos/ICN run specification, conflict validation, and manifest metadata."""

from __future__ import annotations

import hashlib
import os
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ..core.exceptions import ConfigError
from .estimator import (
    CHRONOS_BACKEND,
    CHRONOS_DEFAULT_SAMPLES,
    DEFAULT_MODEL,
    _pipeline_family,
    resolve_n_samples,
)

__all__ = [
    "CHRONOS_METHODS",
    "CHRONOS_ESTIMATES",
    "CHRONOS_TASK_MODES",
    "CHRONOS_LEGACY_SPECS",
    "ChronosRunSpec",
    "resolve_chronos_run_spec",
    "resolve_model_revision",
    "chronos_manifest_metadata",
]

CHRONOS_METHODS = ("deweather", "icn")
CHRONOS_ESTIMATES = ("level", "paired")
CHRONOS_TASK_MODES = ("historical_deweather", "origin_forecast", "pre_intervention_frozen")
CHRONOS_LEGACY_SPECS = ("stack_v0",)

_ICN_DESIGN_OVERRIDE_KEYS = frozenset(
    {
        "intervene",
        "pool",
        "gap_h",
        "block_h",
        "stride",
        "direction",
        "aggregate",
        "lead_tau",
        "min_context",
        "support_min_frac",
        "log_transform",
        "surprise_tau",
        "paired_mode",
        "point_estimate",
        "gap_covariates",
        "climatology_empty_policy",
    }
)

_ICN_ONLY_KEYS = frozenset(
    {
        "icn_design",
        "paired_mode",
        "surprise_tau",
        "gap_h",
        "block_h",
        "stride",
        "direction",
        "aggregate",
        "lead_tau",
        "support_min_frac",
        "gap_covariates",
        "climatology_empty_policy",
        "debias",
        "cross_learning",
    }
)


def _norm_choice(value: Any, allowed: tuple[str, ...], name: str) -> str:
    text = str(value).strip().lower()
    if text not in allowed:
        opts = ", ".join(repr(v) for v in allowed)
        raise ConfigError(f"`{name}` must be one of ({opts}), got {value!r}.")
    return text


def _hash_frame_light(df: pd.DataFrame | None) -> str | None:
    if df is None or df.empty:
        return None
    try:
        vals = pd.util.hash_pandas_object(df, index=True).to_numpy(dtype="uint64")
        return hashlib.sha256(vals.tobytes()).hexdigest()[:16]
    except Exception:
        return None


def resolve_model_revision(
    estimator: Any | None = None,
    *,
    model_name: str | None = None,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return portable model identity and revision metadata without leaking local paths."""
    name = str(getattr(estimator, "model_name", None) or model_name or DEFAULT_MODEL)
    pipe = getattr(estimator, "_pipeline", None)
    family = (
        _pipeline_family(pipe)
        if pipe is not None
        else ("chronos-3" if "chronos-3" in name.lower() else "chronos-2")
    )
    revision: str | None = None

    if pipe is not None:
        inner = getattr(pipe, "model", None)
        cfg = getattr(inner, "config", None)
        for attr in ("_commit_hash", "revision", "commit_hash"):
            cand = (
                getattr(cfg, attr, None) or getattr(inner, attr, None) or getattr(pipe, attr, None)
            )
            if isinstance(cand, str) and cand.strip():
                revision = cand.strip()
                break
        if revision is None:
            name_or_path = getattr(cfg, "_name_or_path", None) or getattr(
                inner, "name_or_path", None
            )
            if isinstance(name_or_path, str) and "/snapshots/" in name_or_path:
                revision = name_or_path.split("/snapshots/", 1)[1].split("/", 1)[0]
        if (
            revision is None
            and model_path is None
            and hasattr(pipe, "from_pretrained")
            and "/" in name
            and not Path(name).exists()
        ):
            hf_cache_env = os.environ.get("HF_HUB_CACHE")
            hf_hub = (
                Path(hf_cache_env)
                if hf_cache_env
                else Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
                / "hub"
            )
            ref_main = hf_hub / f"models--{name.replace('/', '--')}" / "refs" / "main"
            if ref_main.is_file():
                try:
                    cand_rev = ref_main.read_text(encoding="utf-8").strip()
                except OSError:
                    cand_rev = ""
                if cand_rev:
                    revision = cand_rev

    if revision is None and model_path is not None:
        p = Path(model_path)
        for cfg_name in ("normet_meta.json", "config.json", "adapter_config.json"):
            cand_file = p / cfg_name
            if cand_file.is_file():
                revision = f"local:{hashlib.sha256(cand_file.read_bytes()).hexdigest()[:12]}"
                break
        if revision is None:
            revision = f"local:{p.name}"

    return {
        "model_name": name,
        "model_family": family,
        "model_revision": revision,
        "from_local_path": bool(model_path is not None),
    }


@dataclass(frozen=True)
class ChronosRunSpec:
    """Canonical resolved run specification shared by Python, CLI, GUI, MCP, and multisite."""

    method: str = "deweather"
    task_mode: str = "historical_deweather"
    estimate: str = "level"
    model_name: str = DEFAULT_MODEL
    model_path: str | None = None
    device: str | None = None
    context_length: int = 2048
    prediction_length: int = 168
    batch_size: int = 32
    min_context_coverage: float = 0.25
    use_calendar: bool = True
    covariates: tuple[str, ...] = ()
    met_features: tuple[str, ...] = ()
    past_only_covariates: tuple[str, ...] = ()
    n_samples: int = CHRONOS_DEFAULT_SAMPLES
    seed: int = 7_654_321
    log_transform: bool = False
    quantiles: tuple[float, ...] | None = None
    pool_source: str = "self"
    pool_mode: str = "record_trajectory"
    direction: str = "bidirectional"
    intervene: str = "future_only"
    burn_in: int | None = None
    head: str = "backcast"
    min_context: int | None = None
    point_estimate: str = "median"
    freeze_at: str | None = None
    cross_learning: bool = True
    debias: bool = False
    legacy_spec: str | None = None
    design: Any = None
    estimator_kwargs: dict[str, Any] = field(default_factory=dict)

    def to_manifest_dict(
        self,
        *,
        estimator: Any | None = None,
        target: str | Sequence[str] | None = None,
        diagnostics: Mapping[str, Any] | None = None,
        pool_frame: pd.DataFrame | None = None,
        calendar_added: bool | None = None,
        valid_timestamps: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Serialize a portable, checksum-friendly provenance record of this run."""
        identity = resolve_model_revision(
            estimator, model_name=self.model_name, model_path=self.model_path
        )
        design_dict = dict(self.design.__dict__) if self.design is not None else None
        payload: dict[str, Any] = {
            "spec_version": 1,
            "method": self.method,
            "task_mode": self.task_mode,
            "estimate": self.estimate,
            "legacy_spec": self.legacy_spec,
            **identity,
            "device": getattr(estimator, "device", self.device),
            "context_length": int(getattr(estimator, "context_length", self.context_length)),
            "prediction_length": int(
                getattr(estimator, "prediction_length", self.prediction_length)
            ),
            "input_roles": {
                "target": [target] if isinstance(target, str) else (list(target) if target else []),
                "known_future_covariates": list(self.covariates),
                "met_features": list(self.met_features),
                "past_only_covariates": list(self.past_only_covariates),
                "use_calendar": bool(self.use_calendar),
                "calendar_added": bool(calendar_added)
                if calendar_added is not None
                else bool(
                    self.use_calendar and self.method == "icn" and self.legacy_spec != "stack_v0"
                ),
            },
            "direction": self.direction,
            "intervene": self.intervene,
            "burn_in": self.burn_in,
            "head": self.head if self.method == "deweather" else None,
            "min_context": self.min_context,
            "point_estimate": self.point_estimate,
            "freeze_at": self.freeze_at,
            "pool": {
                "source": self.pool_source,
                "mode": self.pool_mode,
                "rows": int(len(pool_frame)) if pool_frame is not None else None,
                "hash": _hash_frame_light(pool_frame),
            },
            "sampling": {
                "n_samples": int(getattr(self.design, "n_resamples", self.n_samples)),
                "seed": int(getattr(self.design, "seed", self.seed)),
                "cross_learning": bool(self.cross_learning),
            },
            "log_transform": bool(self.log_transform),
            "debias": bool(self.debias),
            "quantiles": list(self.quantiles) if self.quantiles is not None else None,
            "design": design_dict,
        }
        if diagnostics is not None:
            payload["diagnostics"] = {
                k: diagnostics[k]
                for k in (
                    "design_hash",
                    "n_anchors",
                    "n_anchors_candidate",
                    "n_anchors_used",
                    "n_anchors_skipped",
                    "anchor_skip_reasons",
                    "covered_hours",
                    "uncovered_hours",
                    "total_hours",
                    "overlap_summary",
                    "valid_timestamps",
                    "external_pool",
                    "support",
                    "quantile_semantics",
                    "task_mode",
                    "freeze_at",
                )
                if k in diagnostics
            }
        if valid_timestamps is not None:
            payload.setdefault("diagnostics", {})["valid_timestamps"] = dict(valid_timestamps)
        return payload


def resolve_chronos_run_spec(
    *,
    method: str | None = None,
    chronos_mode: str | None = None,
    default_method: str = "deweather",
    task_mode: str | None = None,
    estimate: str | None = None,
    model_config: Mapping[str, Any] | None = None,
    covariates: Sequence[str] | None = None,
    variables_resample: Sequence[str] | None = None,
    past_only_covariates: Sequence[str] | None = None,
    n_samples: int | None = None,
    seed: int = 7_654_321,
    log_transform: bool = False,
    quantiles: Sequence[float] | None = None,
    default_quantiles: Sequence[float] | None = None,
    resample_df: pd.DataFrame | None = None,
    pool: Any = None,
    estimator: Any = None,
    freeze_at: str | pd.Timestamp | None = None,
    legacy_spec: str | None = None,
    debias: bool | None = None,
    cross_learning: bool | None = None,
) -> tuple[ChronosRunSpec, dict[str, Any]]:
    """Resolve and validate a Chronos/ICN run specification across every frontend.

    Returns ``(spec, runtime)`` where ``runtime`` holds non-serialisable live
    objects (``estimator``, ``pipeline``, ``pool_obj``, ``model_path``).
    Conflicting options raise :class:`ConfigError` instead of silently picking one.
    """
    from .in_context import ICNDesign, MetPool

    mc = dict(model_config or {})

    mc_method = mc.pop("method", None)
    mc_estimate = mc.pop("estimate", None)
    mc_task_mode = mc.pop("task_mode", None)
    mc_freeze_at = mc.pop("freeze_at", None)
    mc_legacy = mc.pop("legacy_spec", None)
    mc_model_path = mc.pop("model_path", None)
    mc_estimator = mc.pop("estimator", None)
    mc_pipeline = mc.pop("pipeline", None)
    mc_icn_design = mc.pop("icn_design", None)
    mc_pool = mc.pop("pool", None)
    mc_cross_learning = mc.pop("cross_learning", None)
    mc_debias = mc.pop("debias", None)
    mc_past_only = mc.pop("past_only_covariates", None)
    mc_burn_in = mc.pop("burn_in", None)
    mc_head = mc.pop("head", None)

    # 1. Resolve method and detect conflicts
    method_sources: list[tuple[str, str]] = []
    if method is not None:
        method_sources.append(("method", _norm_choice(method, CHRONOS_METHODS, "method")))
    if chronos_mode is not None:
        method_sources.append(
            ("chronos_mode", _norm_choice(chronos_mode, CHRONOS_METHODS, "chronos_mode"))
        )
    if mc_method is not None:
        method_sources.append(
            (
                "model_config['method']",
                _norm_choice(mc_method, CHRONOS_METHODS, "model_config['method']"),
            )
        )
    distinct_methods = {val for _, val in method_sources}
    if len(distinct_methods) > 1:
        detail = ", ".join(f"{src}={val!r}" for src, val in method_sources)
        raise ConfigError(f"Conflicting Chronos methods specified: {detail}.")
    resolved_method = (
        method_sources[0][1]
        if method_sources
        else _norm_choice(default_method, CHRONOS_METHODS, "default_method")
    )

    # 2. Resolve task_mode and freeze_at
    tm_sources: list[tuple[str, str]] = []
    if task_mode is not None:
        tm_sources.append(("task_mode", _norm_choice(task_mode, CHRONOS_TASK_MODES, "task_mode")))
    if mc_task_mode is not None:
        tm_sources.append(
            (
                "model_config['task_mode']",
                _norm_choice(mc_task_mode, CHRONOS_TASK_MODES, "model_config['task_mode']"),
            )
        )
    design_map = mc_icn_design if isinstance(mc_icn_design, Mapping) else {}
    if design_map.get("task_mode") is not None:
        tm_sources.append(
            (
                "icn_design['task_mode']",
                _norm_choice(
                    design_map["task_mode"], CHRONOS_TASK_MODES, "icn_design['task_mode']"
                ),
            )
        )
    if len({v for _, v in tm_sources}) > 1:
        detail = ", ".join(f"{src}={val!r}" for src, val in tm_sources)
        raise ConfigError(f"Conflicting Chronos task modes specified: {detail}.")
    resolved_task_mode = tm_sources[0][1] if tm_sources else "historical_deweather"

    design_freeze = (
        design_map.get("freeze_at") if design_map else getattr(mc_icn_design, "freeze_at", None)
    )
    freezes = [f for f in (freeze_at, mc_freeze_at, design_freeze) if f is not None]
    if len({pd.Timestamp(f) for f in freezes}) > 1:
        raise ConfigError(
            f"Conflicting freeze_at timestamps: {' vs '.join(repr(f) for f in freezes)}."
        )
    raw_freeze = freezes[0] if freezes else None
    resolved_freeze = pd.Timestamp(raw_freeze).isoformat() if raw_freeze is not None else None
    if resolved_task_mode == "pre_intervention_frozen" and resolved_freeze is None:
        raise ConfigError("task_mode='pre_intervention_frozen' requires `freeze_at` timestamp.")

    # 3. Resolve legacy_spec
    if legacy_spec is not None and mc_legacy is not None and str(legacy_spec) != str(mc_legacy):
        raise ConfigError(f"Conflicting legacy_spec values: {legacy_spec!r} vs {mc_legacy!r}.")
    raw_legacy = legacy_spec if legacy_spec is not None else mc_legacy
    resolved_legacy: str | None = None
    if raw_legacy is not None:
        resolved_legacy = _norm_choice(raw_legacy, CHRONOS_LEGACY_SPECS, "legacy_spec")
        warnings.warn(
            f"ChronosRunSpec(legacy_spec={resolved_legacy!r}) selects deprecated pre-unification "
            "stack_dialect behaviour and will be removed in a future release.",
            DeprecationWarning,
            stacklevel=3,
        )

    # 4. Resolve estimate and detect conflicts
    est_sources: list[tuple[str, str]] = []
    if estimate is not None:
        est_sources.append(("estimate", _norm_choice(estimate, CHRONOS_ESTIMATES, "estimate")))
    if mc_estimate is not None:
        est_sources.append(
            (
                "model_config['estimate']",
                _norm_choice(mc_estimate, CHRONOS_ESTIMATES, "model_config['estimate']"),
            )
        )
    if len({v for _, v in est_sources}) > 1:
        detail = ", ".join(f"{src}={val!r}" for src, val in est_sources)
        raise ConfigError(f"Conflicting Chronos estimate options: {detail}.")
    resolved_estimate = est_sources[0][1] if est_sources else "level"
    if resolved_method == "deweather" and resolved_estimate != "level":
        raise ConfigError("estimate='paired' requires method='icn', not method='deweather'.")

    # 5. Resolve live estimator and pool
    est_obj = estimator if estimator is not None else mc_estimator
    if estimator is not None and mc_estimator is not None and estimator is not mc_estimator:
        raise ConfigError("Conflicting estimator objects provided via estimator and model_config.")

    pool_mode_override: str | None = None
    mc_pool_obj: Any = None
    if isinstance(mc_pool, str):
        pool_mode_override = mc_pool
    elif mc_pool is not None:
        mc_pool_obj = mc_pool

    explicit_pool_sources: list[tuple[str, Any]] = []
    if resample_df is not None:
        explicit_pool_sources.append(("resample_df", resample_df))
    if pool is not None:
        explicit_pool_sources.append(("pool", pool))
    if mc_pool_obj is not None:
        explicit_pool_sources.append(("model_config['pool']", mc_pool_obj))
    if len(explicit_pool_sources) > 1:
        names = ", ".join(name for name, _ in explicit_pool_sources)
        raise ConfigError(f"Conflicting external reference pools provided via: {names}.")
    pool_obj = explicit_pool_sources[0][1] if explicit_pool_sources else None
    if pool_obj is None:
        pool_source = "self"
    elif isinstance(pool_obj, MetPool):
        pool_source = "external_pool"
    else:
        pool_source = "external_frame"

    # 6. Resolve covariates / met / past_only
    cov_list = list(dict.fromkeys(str(c) for c in (covariates or ())))
    met_list = (
        list(dict.fromkeys(str(c) for c in variables_resample))
        if variables_resample
        else list(cov_list)
    )
    if not met_list:
        raise ValueError(
            "the chronos backend needs meteorological covariates to condition on: "
            "pass variables_resample (or covariates)"
        )
    kept_covs = cov_list + [c for c in met_list if c not in cov_list]
    if (
        past_only_covariates is not None
        and mc_past_only is not None
        and list(past_only_covariates) != list(mc_past_only)
    ):
        raise ConfigError(
            "Conflicting past_only_covariates provided via argument and model_config."
        )
    raw_po = past_only_covariates if past_only_covariates is not None else mc_past_only
    po_tuple = tuple(dict.fromkeys(str(c) for c in (raw_po or ())))

    # 7. Resolve n_samples, cross_learning, debias, quantiles
    eff_samples = int(resolve_n_samples(n_samples, CHRONOS_BACKEND))
    eff_cross = (
        bool(cross_learning)
        if cross_learning is not None
        else (bool(mc_cross_learning) if mc_cross_learning is not None else True)
    )
    eff_debias = (
        bool(debias)
        if debias is not None
        else (bool(mc_debias) if mc_debias is not None else False)
    )
    if resolved_method == "deweather" and eff_debias:
        raise ConfigError("debias=True requires method='icn'.")

    if quantiles is not None:
        resolved_quantiles: tuple[float, ...] | None = tuple(
            dict.fromkeys(float(q) for q in quantiles)
        )
    elif default_quantiles is not None:
        if mc_pipeline is None or hasattr(mc_pipeline, "forecast_quantiles_batch"):
            resolved_quantiles = tuple(dict.fromkeys(float(q) for q in default_quantiles))
        else:
            resolved_quantiles = None
    else:
        resolved_quantiles = None

    # 8. Separate ICN design overrides vs ChronosEstimator kwargs
    design_kw: dict[str, Any] = {}
    if resolved_method == "icn":
        for k in list(mc):
            if k in _ICN_DESIGN_OVERRIDE_KEYS and k != "pool":
                design_kw[k] = mc.pop(k)
        if pool_mode_override is not None:
            design_kw["pool"] = pool_mode_override
        if "log_transform" in design_kw:
            if bool(design_kw["log_transform"]) != bool(log_transform) and log_transform:
                raise ConfigError(
                    "Conflicting log_transform: argument is True while model_config['log_transform'] is False."
                )
            log_transform = bool(design_kw["log_transform"])
    else:
        bad_icn = [k for k in _ICN_ONLY_KEYS if k in mc]
        if mc_icn_design is not None:
            bad_icn.append("icn_design")
        if bad_icn:
            raise ConfigError(
                f"ICN-only option(s) {sorted(set(bad_icn))} cannot be used with method='deweather'."
            )
        if pool_obj is not None:
            raise ConfigError(
                "External reference pool (resample_df/pool) is only supported with method='icn', "
                "not method='deweather'."
            )
        if resolved_freeze is not None and resolved_task_mode != "pre_intervention_frozen":
            warnings.warn(
                "freeze_at has no effect with method='deweather'; use method='icn' with "
                "task_mode='pre_intervention_frozen'.",
                UserWarning,
                stacklevel=3,
            )
        if resolved_task_mode == "pre_intervention_frozen":
            raise ConfigError(
                "task_mode='pre_intervention_frozen' requires method='icn'; "
                "legacy rolling deweather conditions on post-freeze observations."
            )
        if po_tuple:
            raise ConfigError("past_only_covariates requires method='icn', not method='deweather'.")

    est_context = int(mc.get("context_length", getattr(est_obj, "context_length", 2048)))
    est_pred = int(mc.get("prediction_length", getattr(est_obj, "prediction_length", 168)))
    est_model_name = str(mc.get("model_name", getattr(est_obj, "model_name", DEFAULT_MODEL)))
    est_device = mc.get("device", getattr(est_obj, "device", None))
    est_batch = int(mc.get("batch_size", getattr(est_obj, "batch_size", 32)))
    est_min_cov = float(
        mc.get("min_context_coverage", getattr(est_obj, "min_context_coverage", 0.25))
    )
    est_use_cal = bool(mc.get("use_calendar", getattr(est_obj, "use_calendar", True)))

    # 9. Resolve ICNDesign or deweather parameters + enforce task_mode temporal boundaries
    resolved_design: Any = None
    if resolved_method == "icn":
        if isinstance(mc_icn_design, ICNDesign):
            if design_kw:
                conflict_keys = [
                    k for k, v in design_kw.items() if getattr(mc_icn_design, k, None) != v
                ]
                if conflict_keys:
                    raise ConfigError(
                        f"Conflicting ICN design fields between icn_design and model_config: {conflict_keys}."
                    )
            if log_transform and not mc_icn_design.log_transform and resolved_legacy != "stack_v0":
                raise ConfigError(
                    "Conflicting log_transform: log_transform=True disagrees with icn_design.log_transform=False."
                )
            if (
                resolved_task_mode != "historical_deweather"
                and mc_icn_design.task_mode != resolved_task_mode
            ):
                if mc_icn_design.task_mode != "historical_deweather":
                    raise ConfigError(
                        f"Conflicting task_mode: {resolved_task_mode!r} vs icn_design.task_mode={mc_icn_design.task_mode!r}."
                    )
                if mc_icn_design.direction != "forward":
                    raise ConfigError(
                        f"task_mode={resolved_task_mode!r} forbids direction={mc_icn_design.direction!r}; "
                        "only direction='forward' is causally valid."
                    )
                from dataclasses import replace as _dc_replace

                mc_icn_design = _dc_replace(
                    mc_icn_design, task_mode=resolved_task_mode, freeze_at=resolved_freeze
                )
            elif mc_icn_design.task_mode != "historical_deweather":
                resolved_task_mode = mc_icn_design.task_mode
                resolved_freeze = mc_icn_design.freeze_at
            resolved_design = mc_icn_design
            if n_samples is not None and eff_samples != resolved_design.n_resamples:
                warnings.warn(
                    f"n_samples={eff_samples} is ignored: the given ICNDesign sets "
                    f"n_resamples={resolved_design.n_resamples}.",
                    UserWarning,
                    stacklevel=3,
                )
            log_transform = bool(resolved_design.log_transform)
        else:
            if resolved_legacy == "stack_v0":
                overrides: dict[str, Any] = {
                    "context_length": est_context,
                    "n_resamples": eff_samples,
                    "seed": int(seed),
                }
                if isinstance(mc_icn_design, Mapping):
                    overrides.update(mc_icn_design)
                overrides.update(design_kw)
                overrides["log_transform"] = False  # stack_v0 pre-transforms df_prep externally
                resolved_design = ICNDesign(**overrides)
            else:
                overrides = {
                    "context_length": est_context,
                    "n_resamples": eff_samples,
                    "seed": int(seed),
                    "log_transform": bool(log_transform),
                    "task_mode": resolved_task_mode,
                    "freeze_at": resolved_freeze,
                }
                if resolved_task_mode in ("origin_forecast", "pre_intervention_frozen"):
                    overrides["direction"] = "forward"
                if "prediction_length" in mc:
                    bh = int(mc["prediction_length"])
                    overrides.update({"block_h": bh, "stride": max(1, bh // 2)})
                if isinstance(mc_icn_design, Mapping):
                    overrides.update(mc_icn_design)
                overrides.update(design_kw)
                if log_transform and not overrides.get("log_transform", False):
                    raise ConfigError(
                        "Conflicting log_transform: argument is True while icn_design specifies False."
                    )
                log_transform = bool(overrides.get("log_transform", False))
                eff_dir = overrides.get("direction", "bidirectional")
                eff_int = overrides.get("intervene", "future_only")
                if resolved_task_mode in ("origin_forecast", "pre_intervention_frozen"):
                    if eff_dir != "forward":
                        raise ConfigError(
                            f"task_mode={resolved_task_mode!r} forbids direction={eff_dir!r}; "
                            "only direction='forward' is causally valid."
                        )
                    if eff_int == "past_future":
                        raise ConfigError(
                            f"task_mode={resolved_task_mode!r} forbids intervene='past_future'."
                        )
                try:
                    resolved_design = ICNDesign.v1(**overrides)
                except ValueError as exc:
                    raise ConfigError(str(exc)) from exc

        if resolved_task_mode in ("origin_forecast", "pre_intervention_frozen"):
            if resolved_design.direction != "forward":
                raise ConfigError(
                    f"task_mode={resolved_task_mode!r} forbids direction={resolved_design.direction!r}; "
                    "only direction='forward' is causally valid."
                )
            if resolved_design.intervene == "past_future":
                raise ConfigError(
                    f"task_mode={resolved_task_mode!r} forbids intervene='past_future'."
                )
        if resolved_task_mode == "pre_intervention_frozen" and eff_debias:
            raise ConfigError(
                "debias=True is forbidden under task_mode='pre_intervention_frozen' because "
                "out-of-fold residual debiasing reads post-freeze target observations."
            )
        resolved_direction = resolved_design.direction
        resolved_intervene = resolved_design.intervene
        resolved_pool_mode = resolved_design.pool
        resolved_point_est = resolved_design.point_estimate
        resolved_min_ctx = resolved_design.min_context
        resolved_burn_in = None
        resolved_head = "backcast"
    else:
        resolved_intervene = str(mc.pop("intervene", "future_only"))
        resolved_head = str(
            mc_head
            if mc_head is not None
            else (
                "nan"
                if resolved_task_mode in ("origin_forecast", "pre_intervention_frozen")
                else "backcast"
            )
        )
        resolved_burn_in = None if mc_burn_in is None else int(mc_burn_in)
        resolved_min_ctx = None if mc.get("min_context") is None else int(mc.pop("min_context"))
        resolved_point_est = str(mc.pop("point_estimate", "mean"))
        if resolved_task_mode in ("origin_forecast", "pre_intervention_frozen"):
            if resolved_head == "backcast":
                raise ConfigError(
                    f"task_mode={resolved_task_mode!r} forbids head='backcast' (uses future observations)."
                )
            if resolved_intervene == "past_future":
                raise ConfigError(
                    f"task_mode={resolved_task_mode!r} forbids intervene='past_future'."
                )
        resolved_direction = "forward" if resolved_head != "backcast" else "bidirectional"
        resolved_pool_mode = "record_pointwise"

    spec = ChronosRunSpec(
        method=resolved_method,
        task_mode=resolved_task_mode,
        estimate=resolved_estimate,
        model_name=est_model_name,
        model_path=str(mc_model_path) if mc_model_path is not None else None,
        device=est_device,
        context_length=est_context,
        prediction_length=est_pred,
        batch_size=est_batch,
        min_context_coverage=est_min_cov,
        use_calendar=est_use_cal,
        covariates=tuple(kept_covs),
        met_features=tuple(met_list),
        past_only_covariates=po_tuple,
        n_samples=eff_samples,
        seed=int(seed),
        log_transform=bool(log_transform),
        quantiles=resolved_quantiles,
        pool_source=pool_source,
        pool_mode=resolved_pool_mode,
        direction=resolved_direction,
        intervene=resolved_intervene,
        burn_in=resolved_burn_in,
        head=resolved_head,
        min_context=resolved_min_ctx,
        point_estimate=resolved_point_est,
        freeze_at=resolved_freeze,
        cross_learning=eff_cross,
        debias=eff_debias,
        legacy_spec=resolved_legacy,
        design=resolved_design,
        estimator_kwargs=dict(mc),
    )
    runtime = {
        "estimator": est_obj,
        "pipeline": mc_pipeline,
        "pool_obj": pool_obj,
        "model_path": mc_model_path,
    }
    return spec, runtime


def chronos_manifest_metadata(
    spec: ChronosRunSpec,
    *,
    estimator: Any | None = None,
    target: str | Sequence[str] | None = None,
    diagnostics: Mapping[str, Any] | None = None,
    pool_frame: pd.DataFrame | None = None,
    calendar_added: bool | None = None,
    valid_timestamps: Mapping[str, Any] | None = None,
    kind: str = "chronos_deweather",
    data_hash: str | None = None,
    data_shape: tuple[int, int] | None = None,
    result_shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Build a top-level portable manifest dictionary for ``manifest_output``."""
    import sys
    from datetime import datetime, timezone

    from ..utils.cache import dependency_versions
    from ..utils.provenance import _normet_version, source_fingerprint

    meta: dict[str, Any] = {
        "kind": kind,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "normet_version": _normet_version(),
        "source_sha256": source_fingerprint(),
        "python_version": sys.version.split()[0],
        "dependencies": dict(dependency_versions()),
        "seed": int(spec.seed),
        "chronos_run_spec": spec.to_manifest_dict(
            estimator=estimator,
            target=target,
            diagnostics=diagnostics,
            pool_frame=pool_frame,
            calendar_added=calendar_added,
            valid_timestamps=valid_timestamps,
        ),
    }
    if data_hash is not None:
        meta["data_hash"] = data_hash
    if data_shape is not None:
        meta["data_shape"] = list(data_shape)
    if result_shape is not None:
        meta["result_shape"] = list(result_shape)
    return meta
