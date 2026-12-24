"""Two OpenMP runtimes in one process must not segfault the test suite.

``torch`` ships its own ``libomp.dylib`` and ``lib_lightgbm.dylib`` links the
conda one, so a process that imports torch first and lightgbm second loads two
OpenMP runtimes. The second runtime's setup dereferences state the first one
owns and the process dies with SIGSEGV (measured on macOS arm64: exit 139),
which pytest reports as a crash rather than a failure -- the whole session's
results are lost, and a combined run looks like a mystery regression.

``tests/conftest.py`` pins ``OMP_NUM_THREADS=1`` in ``pytest_configure`` for
this reason. These tests keep the pin honest and would catch it being dropped.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_the_run_pins_openmp_to_one_thread() -> None:
    """A pin set after the runtimes load is too late, so it must already be here."""
    assert os.environ.get("OMP_NUM_THREADS") == "1", (
        "tests/conftest.py::pytest_configure must set OMP_NUM_THREADS=1 before "
        "torch and lightgbm are imported; without it a combined run segfaults."
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="the duplicate runtime is macOS-only")
def test_torch_then_lightgbm_train_survives_in_a_fresh_process() -> None:
    """The exact import order that used to kill the process, in a child of its own.

    Run in a subprocess so a regression is a normal assertion failure here, not
    a SIGSEGV that takes the whole pytest session with it.
    """
    pytest.importorskip("torch")
    pytest.importorskip("lightgbm")
    script = """
import numpy as np, pandas as pd
import torch                     # loads torch/lib/libomp.dylib
import lightgbm as lgb           # loads the conda libomp: the second runtime

rng = np.random.default_rng(0)
n = 600
df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
df["y"] = 2.0 * df["a"] + df["b"] + rng.normal(0, 0.1, n)
ds = lgb.Dataset(df[["a", "b"]], label=df["y"])
bst = lgb.train(
    {"objective": "huber", "alpha": 1.5, "verbose": -1, "num_threads": 1}, ds, 20
)
print(round(float(bst.predict(df[["a", "b"]].iloc[:1])[0]), 3))
"""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "OMP_NUM_THREADS": "1"}
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=300
    )
    assert out.returncode == 0, f"child died (rc={out.returncode}): {out.stderr[-800:]}"
    assert out.stdout.strip(), "the child trained but printed no prediction"


@pytest.mark.skipif(sys.platform != "darwin", reason="the duplicate runtime is macOS-only")
@pytest.mark.parametrize("first", ["torch", "lightgbm"])
def test_an_explicit_thread_count_survives_beside_torch(first: str) -> None:
    """``n_cores=2`` overrides OMP_NUM_THREADS, and used to end the process or hang it."""
    pytest.importorskip("torch")
    pytest.importorskip("lightgbm")
    script = f"""
import {first}
import torch
torch.randn(400, 400) @ torch.randn(400, 400)
import numpy as np, pandas as pd
from normet.backends.lgb_backend import train_lgb
rng = np.random.default_rng(0)
n, cols = 3000, list("abcdef")
df = pd.DataFrame({{c: rng.normal(size=n) for c in cols}}).assign(value=rng.normal(size=n))
for _ in range(3):
    model = train_lgb(
        df, covariates=cols, model_config=dict(n_trials=2, cv_folds=3, nrounds=60), n_cores=2
    )
    for threads in (2, None):
        model.predict(df[cols], num_threads=threads)
        model.predict_contrib(df[cols], num_threads=threads)
print("done")
"""
    env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=120
    )
    assert out.returncode == 0, f"child died (rc={out.returncode}): {out.stderr[-800:]}"
    assert out.stdout.strip() == "done"
