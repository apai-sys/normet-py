"""-causal_ema-: the fast path is a different rounding of the same filter.

``photochemical_dose`` and ``wet_scavenging_memory`` accumulate
``s[t] = d*s[t-1] + (1-d)*x[t]``. The default path runs a constant-decay
segment through ``scipy.signal.lfilter`` (direct-form-II transposed), which is
the same filter mathematically but not bit for bit: measured over 400
randomised segments it differs on 285 of them by at most 4.5e-13, which is far
below any screening threshold but does mean a pre-optimisation run is not
reproduced exactly.

These tests pin both facts, so the gap is documented rather than discovered:
the default stays inside its bound, and ``exact_order=True`` reproduces the
original loop bit for bit.
-"""

from __future__ import annotations

import numpy as np
import pytest

from normet.utils.featureeng import _causal_ema

#: The bound measured across 400 randomised trials, rounded up for headroom.
_DOCUMENTED_MAX_ABS_DIFF = 1e-12


def _reference(
    values: np.ndarray, decay: np.ndarray | float, reset: np.ndarray | None = None
) -> np.ndarray:
    """The pre-optimisation loop, verbatim: one row at a time, no vectorising."""
    n = len(values)
    out = np.empty(n, dtype=np.float64)
    acc = float("nan")
    d_arr = np.broadcast_to(np.asarray(decay, dtype=np.float64), (n,))
    r_arr = np.zeros(n, dtype=bool) if reset is None else np.asarray(reset, dtype=bool)
    for t in range(n):
        if t == 0 or r_arr[t]:
            acc = float(values[t])
        else:
            d_t = float(d_arr[t])
            acc = d_t * acc + (1.0 - d_t) * float(values[t])
        out[t] = acc
    return out


def _trials() -> list[tuple[np.ndarray, np.ndarray]]:
    """The shapes that matter: scalar, constant and jittered decay, wide range."""
    rng = np.random.default_rng(0)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for trial in range(60):
        n = int(rng.integers(2, 300))
        kind = trial % 3
        if kind == 0:
            decay = np.full(n, float(rng.uniform(0.0, 1.0)))
        elif kind == 1:
            decay = np.full(n, float(rng.uniform(0.9, 0.999999)))
        else:
            # Jittered around a constant: still constant in exact arithmetic,
            # different in the last bit, so the segment stays on the fast path.
            decay = np.abs(rng.normal(0.97, 1e-9, n))
        values = rng.normal(0.0, 1.0, n) * rng.uniform(0.1, 1000.0)
        out.append((values, decay))
    return out


def test_exact_order_reproduces_the_original_loop_bit_for_bit() -> None:
    """``exact_order=True`` must equal the pre-optimisation loop exactly."""
    for values, decay in _trials():
        np.testing.assert_array_equal(
            _causal_ema(values, decay, exact_order=True),
            _reference(values, decay),
        )


def test_exact_order_reproduces_segmented_resets_bit_for_bit() -> None:
    rng = np.random.default_rng(5)
    n = 400
    reset = np.zeros(n, dtype=bool)
    reset[[0, 37, 210, 399]] = True
    values = rng.normal(0.0, 1.0, n)
    decay = np.full(n, 0.93)
    np.testing.assert_array_equal(
        _causal_ema(values, decay, reset=reset, exact_order=True),
        _reference(values, decay, reset=reset),
    )


def test_the_default_path_stays_inside_its_documented_bound() -> None:
    """The default is allowed to differ, but only at rounding level.

    This is the test the docstring promises: a change to the fast path that
    moves results further than ~1e-12 fails here rather than surfacing as a
    mystery drift in a screening count.
    """
    worst = 0.0
    for values, decay in _trials():
        got = _causal_ema(values, decay)
        ref = _reference(values, decay)
        worst = max(worst, float(np.nanmax(np.abs(got - ref))))
    assert worst <= _DOCUMENTED_MAX_ABS_DIFF, (
        f"fast path drifted {worst:.3e} from the loop, above the documented "
        f"{_DOCUMENTED_MAX_ABS_DIFF:.0e}"
    )


def test_a_nan_bearing_segment_is_identical_either_way() -> None:
    """NaN segments already fall back to the loop, so they must match exactly."""
    rng = np.random.default_rng(9)
    values = rng.normal(0.0, 1.0, 80)
    values[[11, 40]] = np.nan
    decay = np.full(80, 0.9)
    np.testing.assert_array_equal(
        _causal_ema(values, decay),
        _reference(values, decay),
    )


@pytest.mark.parametrize("n", [0, 1, 2])
def test_degenerate_lengths(n: int) -> None:
    values = np.arange(n, dtype=float)
    got = _causal_ema(values, 0.5)
    np.testing.assert_array_equal(got, _reference(values, 0.5))


def test_reset_length_is_validated() -> None:
    with pytest.raises(ValueError, match="must match"):
        _causal_ema(np.arange(10.0), 0.9, reset=np.array([True, False]))
