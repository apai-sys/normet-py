"""Draw bank version migration, lossless fan codecs and gzip persistence."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ._icn_records import ICNDesign, _DirResult


def _design_hash(design: ICNDesign) -> str:
    d = dict(design.__dict__)
    if float(d.get("surprise_tau", 0.0)) == 0.0:
        d.pop("surprise_tau", None)
    if d.get("paired_mode", "auto") == "auto":
        d.pop("paired_mode", None)
    if d.get("point_estimate", "median") == "median":
        d.pop("point_estimate", None)
    if d.get("gap_covariates", "require") == "require":
        d.pop("gap_covariates", None)
    if d.get("climatology_empty_policy", "fallback") == "fallback":
        d.pop("climatology_empty_policy", None)
    if d.get("task_mode", "historical_deweather") == "historical_deweather":
        d.pop("task_mode", None)
    if d.get("freeze_at") is None:
        d.pop("freeze_at", None)
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode("utf-8")).hexdigest()[
        :12
    ]


def _design_from_json(raw: Mapping[str, Any]) -> ICNDesign:
    """Rebuild a saved design; banks written before 2027 also name ``intervene``."""
    design = dict(raw)
    if (intervene := design.pop("intervene", "future_only")) != "future_only":
        raise ValueError(f"This draw bank was built with intervene={intervene!r}, since removed.")
    return ICNDesign(**design)


def _sanitise_float(v: float) -> float | None:
    fv = float(v)
    return fv if np.isfinite(fv) else None


def _restore_float(v: Any) -> float:
    return float("nan") if v is None else float(v)


def _enc_pairs(m: Mapping[int, list[tuple[float, int]]]) -> dict[str, list[list[Any]]]:
    return {
        str(h): [[_sanitise_float(v), int(lead)] for v, lead in items] for h, items in m.items()
    }


def _dec_pairs(m: Mapping[str, Any]) -> dict[int, list[tuple[float, int]]]:
    return {int(h): [(_restore_float(v), int(lead)) for v, lead in items] for h, items in m.items()}


def _enc_vals(m: Mapping[int, list[float]]) -> dict[str, list[float | None]]:
    return {str(h): [_sanitise_float(v) for v in vals] for h, vals in m.items()}


def _dec_vals(m: Mapping[str, Any]) -> dict[int, list[float]]:
    return {int(h): [_restore_float(v) for v in vals] for h, vals in m.items()}


def _enc_fans(m: Mapping[int, list[np.ndarray]]) -> dict[str, str]:
    """Base64 of each hour's ``(draws, levels)`` array, as little-endian doubles."""
    return {
        str(h): base64.b64encode(np.concatenate(blocks).astype("<f8").tobytes()).decode("ascii")
        for h, blocks in m.items()
    }


def _dec_fans(m: Mapping[str, str], n_levels: int) -> dict[int, list[np.ndarray]]:
    return {
        int(h): [np.frombuffer(base64.b64decode(raw), dtype="<f8").reshape(-1, n_levels)]
        for h, raw in m.items()
    }


def _dec_fans_v2(m: Mapping[str, Any]) -> tuple[tuple[float, ...], dict[int, list[np.ndarray]]]:
    """Read a version 2 bank, which holds only the levels that were requested for it."""
    by_level = {float(q): _dec_pairs(hm) for q, hm in m.items()}
    levels = tuple(sorted(by_level))
    hours = by_level[levels[0]] if levels else {}
    return levels, {
        h: [np.array([[v for v, _ in by_level[q][h]] for q in levels], dtype=float).T]
        for h in hours
    }


def _dir_to_json(r: _DirResult) -> dict[str, Any]:
    return {
        "level_draws": _enc_pairs(r.level_draws),
        "paired_draws": _enc_pairs(r.paired_draws),
        "anchor_count": {str(h): int(c) for h, c in r.anchor_count.items()},
        "anchor_values": _enc_vals(r.anchor_values),
        "mc_vars": _enc_vals(r.mc_vars),
        "low_support": [[int(a), _sanitise_float(x)] for a, x in r.low_support],
        "fan_levels": list(r.fan_levels),
        "quantile_draws": _enc_fans(r.quantile_draws),
        "paired_quantile_draws": _enc_fans(r.paired_quantile_draws),
        "factual_errors": _enc_vals(r.factual_errors),
        "factual_draws": _enc_pairs(r.factual_draws),
        "n_anchors_candidate": int(r.n_anchors_candidate),
        "n_anchors_used": int(r.n_anchors_used),
        "n_anchors_skipped": int(r.n_anchors_skipped),
        "skip_reasons": {str(k): int(v) for k, v in r.skip_reasons.items()},
        "observed_support_scores": [
            {k: (_sanitise_float(v) if isinstance(v, float) else v) for k, v in entry.items()}
            for entry in r.observed_support_scores
        ],
        "sampled_draws_meta": list(r.sampled_draws_meta),
        "gap_imputations": int(r.gap_imputations),
    }


def _dir_from_json(d: Mapping[str, Any]) -> _DirResult:
    low_support = [(int(a), _restore_float(x)) for a, x in d["low_support"]]
    anchor_count = {int(h): int(c) for h, c in d["anchor_count"].items()}
    n_used = int(d.get("n_anchors_used", 0))
    n_skipped = int(d.get("n_anchors_skipped", len(low_support)))
    n_cand = int(d.get("n_anchors_candidate", n_used + n_skipped))
    obs_scores = [
        {
            k: (_restore_float(v) if k in ("marginal", "joint", "score") else v)
            for k, v in entry.items()
        }
        for entry in d.get("observed_support_scores", [])
    ]
    if "fan_levels" in d:
        levels = tuple(float(q) for q in d["fan_levels"])
        fans = _dec_fans(d["quantile_draws"], len(levels))
        paired_fans = _dec_fans(d["paired_quantile_draws"], len(levels))
    else:
        levels, fans = _dec_fans_v2(d["quantile_draws"])
        _, paired_fans = _dec_fans_v2(d["paired_quantile_draws"])
    return _DirResult(
        level_draws=_dec_pairs(d["level_draws"]),
        paired_draws=_dec_pairs(d["paired_draws"]),
        anchor_count=anchor_count,
        anchor_values=_dec_vals(d["anchor_values"]),
        mc_vars=_dec_vals(d["mc_vars"]),
        low_support=low_support,
        quantile_draws=fans,
        paired_quantile_draws=paired_fans,
        fan_levels=levels,
        factual_errors=_dec_vals(d.get("factual_errors", {})),
        factual_draws=_dec_pairs(d.get("factual_draws", {})),
        n_anchors_candidate=n_cand,
        n_anchors_used=n_used,
        n_anchors_skipped=n_skipped,
        skip_reasons={str(k): int(v) for k, v in d.get("skip_reasons", {}).items()},
        observed_support_scores=obs_scores,
        sampled_draws_meta=list(d.get("sampled_draws_meta", [])),
        gap_imputations=int(d.get("gap_imputations", 0)),
    )


def _write_bank(out_path: Path, payload: dict[str, Any], manifest_meta: dict[str, Any]) -> Path:
    """Write a versioned gzip archive and its provenance sidecar atomically."""
    from ..utils.provenance import manifest_output

    sidecar = Path(str(out_path) + ".provenance.json")
    with (
        manifest_output(out_path, sidecar, manifest_meta) as tmp,
        gzip.open(tmp, "wt", encoding="utf-8") as fh,
    ):
        json.dump(payload, fh, allow_nan=False)
    return out_path


def _read_bank(path: str | Path, *, verify: bool) -> dict[str, Any]:
    """Read the verified stream itself when a manifest exists."""
    p = Path(path)
    sidecar = Path(str(p) + ".provenance.json")
    if verify and sidecar.exists():
        from ..utils.provenance import _verified_archive

        with (
            _verified_archive(p, sidecar) as (raw_fh, _),
            gzip.open(raw_fh, "rt", encoding="utf-8") as fh,
        ):
            payload = json.load(fh)
    else:
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
    return payload


def _bank_index(payload: Mapping[str, Any]) -> pd.DatetimeIndex:
    index_name, index_freq, index_tz = (
        payload.get("index_name"),
        payload.get("index_freq"),
        payload.get("index_tz"),
    )
    idx = (
        pd.DatetimeIndex(pd.to_datetime(payload["index_iso"], utc=True))
        .tz_convert(index_tz)
        .rename(index_name)
        if index_tz is not None
        else pd.DatetimeIndex(payload["index_iso"], name=index_name)
    )
    if index_freq is not None:
        try:
            idx = pd.DatetimeIndex(idx, freq=index_freq).rename(index_name)
        except Exception:
            pass
    return idx
