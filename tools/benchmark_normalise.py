"""Isolated, repeatable normalisation benchmark for macOS and Linux."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

# Absolute RMSE in the synthetic response's units. Keep the budgets independent
# of any comparison file so a bad baseline cannot legitimise a broken result.
BUDGETS = {"exact": 1e-10, "quadrature": 0.02, "monte_carlo": 0.35}
SEED = 731
DRAWS = 300


def measure(case, rows, repeats):
    import resource

    import numpy as np
    import pandas as pd

    from normet import normalise

    def weather(w):
        return 3 * np.sin(w) + 0.1 * np.square(w)

    def response(hour, phase, effect):
        angle = hour * np.pi / 12
        return 20 + np.sin(angle) + (1 + 0.2 * np.cos(angle + phase)) * effect

    class Model:
        backend = "flaml"
        feature_names_in_ = np.array(["ws", "hour", "phase"], dtype=object)
        feature_importances_ = np.ones(3)

        def predict(self, X):
            return response(
                np.asarray(X["hour"]), np.asarray(X["phase"]), weather(np.asarray(X["ws"]))
            )

    prep = time.perf_counter()
    dates = pd.date_range("2020", periods=rows, freq="h")
    ws = np.random.default_rng(SEED).gamma(2, 1.5, rows)
    hours = dates.hour.to_numpy()
    phase = np.linspace(0, 2 * np.pi, rows)
    frame = pd.DataFrame(
        dict(date=dates, ws=ws, hour=hours, phase=phase, value=response(hours, phase, weather(ws)))
    )
    pool = frame.iloc[:128] if case == "exact" else frame
    # The mean over the empirical reference population is known independently
    # at *each* hour. Averaging the output first would hide temporal errors.
    truth = response(hours, phase, weather(pool.ws.to_numpy()).mean())
    model = Model()
    preparation_seconds = time.perf_counter() - prep
    previous = None
    durations = []
    for i in range(repeats + 1):
        start = time.perf_counter()
        out = normalise(
            frame,
            model,
            covariates=["ws", "hour", "phase"],
            variables_resample=["ws"],
            resample_df=pool,
            seed=SEED,
            n_cores=1,
            n_samples=DRAWS,
            method="mc" if case == "monte_carlo" else "auto",
        )
        elapsed = time.perf_counter() - start
        if i:
            durations.append(elapsed)
        if not pd.DatetimeIndex(out.index).equals(dates):
            raise ValueError(f"{case}: output timestamps changed")
        values = out["normalised"].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"{case}: non-finite estimates")
        delta = values - truth
        if previous is not None and not np.allclose(previous, values, rtol=0, atol=1e-12):
            raise ValueError(f"{case}: inconsistent seeded repeats")
        previous = values.copy()

    monthly_bias = pd.Series(delta, index=dates).resample("MS").mean().abs()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        route=out.attrs["normalise_integration"]["route"],
        preparation_seconds=preparation_seconds,
        seconds=statistics.median(durations),
        max_monthly_bias=float(monthly_bias.max()),
        timings=durations,
        peak_mib=peak / (2**20 if sys.platform == "darwin" else 1024),
        rmse=float(np.sqrt(np.mean(delta**2))),
        p99_abs=float(np.quantile(np.abs(delta), 0.99)),
        max_abs=float(np.max(np.abs(delta))),
    )


def regressions(report, baseline=None, *, max_slowdown=1.5, max_memory_ratio=1.3):
    errors = []
    if baseline is not None and baseline.get("failures"):
        raise ValueError("Cannot use a failed benchmark as a baseline")
    if baseline is not None and (
        report["settings"] != baseline["settings"]
        or report["cases"].keys() != baseline["cases"].keys()
    ):
        raise ValueError("Incompatible benchmark settings or cases")
    for name, case in report["cases"].items():
        route = name.split("/")[0]
        if case["route"] != route:
            errors.append(f"{name} routed to {case['route']}")
        if not 0 <= case["rmse"] <= BUDGETS[route]:
            errors.append(f"{name} RMSE exceeds {BUDGETS[route]}")
        for metric, ratio in (("seconds", max_slowdown), ("peak_mib", max_memory_ratio)):
            value = case[metric]
            if not math.isfinite(value) or value <= 0 or not math.isfinite(ratio) or ratio <= 0:
                raise ValueError(f"Invalid {metric} measurement or budget")
            if baseline is not None:
                ref = baseline["cases"][name]
                if ref["route"] != route or not math.isfinite(ref[metric]) or ref[metric] <= 0:
                    raise ValueError(f"Invalid reference for {name}")
                if value > ref[metric] * ratio:
                    errors.append(f"{name} {metric} increased to {value / ref[metric]:.2f}x")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[8760])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument(
        "--source-root", type=Path, help="Run workers against a different checkout's src directory"
    )
    parser.add_argument("--max-slowdown", type=float, default=1.5)
    parser.add_argument("--max-memory-ratio", type=float, default=1.3)
    parser.add_argument("--worker", choices=BUDGETS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.rows) < 256:
        parser.error("need at least one timed repeat and 256 rows")
    if args.source_root and not (args.source_root / "normet" / "__init__.py").is_file():
        parser.error("source root must contain normet/__init__.py")
    if args.worker:
        if args.source_root:
            sys.path.insert(0, str(args.source_root.resolve()))
        print(json.dumps(measure(args.worker, args.rows[0], args.repeats), allow_nan=False))
        return
    if not args.output or (args.baseline and args.baseline.resolve() == args.output.resolve()):
        parser.error("give an output path distinct from the baseline")
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    cases = {}
    for size in args.rows:
        for case in BUDGETS:
            cmd = [
                sys.executable,
                __file__,
                "--worker",
                case,
                "--rows",
                str(size),
                "--repeats",
                str(args.repeats),
            ]
            if args.source_root:
                cmd.extend(["--source-root", str(args.source_root)])
            cases[f"{case}/{size}"] = json.loads(subprocess.check_output(cmd, env=env, text=True))
    from normet.utils._atomic import atomic_output
    from normet.utils.provenance import make_run

    meta = make_run(None, kind="normalise_benchmark", seed=SEED).metadata
    if args.source_root:
        from normet.utils.provenance import source_fingerprint

        meta["source_sha256"] = source_fingerprint(args.source_root / "normet")
        meta["normet_version"] = "source checkout"
    report = dict(
        settings=dict(
            schema=1,
            rows=args.rows,
            repeats=args.repeats,
            draws=DRAWS,
            seed=SEED,
            arch=platform.machine(),
            os=platform.system(),
            protocol=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        ),
        environment={
            k: meta[k]
            for k in (
                "timestamp",
                "source_sha256",
                "normet_version",
                "dependencies",
                "platform",
                "python_version",
            )
        },
        cases=cases,
    )
    reference = json.loads(args.baseline.read_text()) if args.baseline else None
    if reference:
        report["baseline_source_sha256"] = reference["environment"]["source_sha256"]
        report["limits"] = {"time_ratio": args.max_slowdown, "memory_ratio": args.max_memory_ratio}
    report["failures"] = regressions(
        report, reference, max_slowdown=args.max_slowdown, max_memory_ratio=args.max_memory_ratio
    )
    result = json.dumps(report, indent=2, allow_nan=False)
    with atomic_output(args.output) as tmp:
        tmp.write_text(result + "\n", encoding="utf-8")
    print(result)
    if report["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
