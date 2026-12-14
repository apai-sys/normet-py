"""mlscm: the linear base carries the donors' path where a learner cannot extrapolate."""

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("flaml.automl")

from normet.causal.mlscm import mlscm  # noqa: E402


def _drift_panel() -> tuple[pd.DataFrame, str]:
    # The treated unit is 3 + 0.6 * D0 + 0.4 * D1 plus noise; after the cutoff every
    # donor climbs past the range it held before.
    rng = np.random.default_rng(11)
    T, J, cut = 300, 6, 220
    t = np.arange(T)
    D = 20 + rng.normal(0, 2, J) + 2 * np.sin(2 * np.pi * t[:, None] / (30 + 7 * np.arange(J)))
    D = D + rng.normal(0, 0.3, (T, J)) + np.where(t[:, None] >= cut, 0.08 * (t[:, None] - cut), 0.0)
    y = 3 + 0.6 * D[:, 0] + 0.4 * D[:, 1] + rng.normal(0, 0.3, T)
    dates = pd.date_range("2023-01-01", periods=T, freq="D")
    paths = {f"D{j}": D[:, j] for j in range(J)} | {"T": y}
    df = pd.concat(
        [pd.DataFrame({"date": dates, "ID": k, "value": v}) for k, v in paths.items()],
        ignore_index=True,
    )
    return df, str(dates[cut].date())


def _fit(df: pd.DataFrame, cut: str, **kw) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mlscm(
            df,
            date_col="date",
            unit_col="ID",
            outcome_col="value",
            treated_unit="T",
            donors=[f"D{j}" for j in range(6)],
            cutoff_date=cut,
            model_config={"max_iter": 4},
            **kw,
        )


def test_mlscm_linear_base_extrapolates_where_the_learner_cannot():
    df, cut = _drift_panel()
    post = lambda out: out.index >= pd.Timestamp(cut)  # noqa: E731
    based, pure = _fit(df, cut), _fit(df, cut, base=None)
    att_based = float(based.loc[post(based), "effect"].mean())
    att_pure = float(pure.loc[post(pure), "effect"].mean())
    # no effect: the base tracks the donors' climb, the learner stays at the top of
    # the range it was trained on
    assert abs(att_based) < 0.3
    assert att_pure > 1.0


def test_mlscm_rejects_an_unknown_base():
    df, cut = _drift_panel()
    with pytest.raises(ValueError, match="base"):
        _fit(df, cut, base="ridge")
