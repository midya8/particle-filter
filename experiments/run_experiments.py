"""Runs the experiments and writes assets/results.json.

    python3 experiments/run_experiments.py            # everything
    python3 experiments/run_experiments.py 1 2        # a subset

1   particle count sweep and PF against EKF on the Kitagawa model
2   resampling schemes compared at a fixed particle count
3   one tracking run for the figure
"""
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from particle import BootstrapFilter, EKF

T = 100


def kitagawa(seed, T=T):
    """The classic nonlinear model: drift 0.5x + 25x/(1+x^2) + 8 cos(1.2 t),
    observed through y = x^2 / 20 + noise, both noises standard normal."""
    rng = np.random.default_rng(seed)
    x = np.empty(T + 1)
    x[0] = 1.0
    for t in range(1, T + 1):
        x[t] = (0.5 * x[t - 1] + 25 * x[t - 1] / (1 + x[t - 1] ** 2)
                + 8 * np.cos(1.2 * t) + rng.normal(0, 1.0))
    y = x[1:] ** 2 / 20 + rng.normal(0, 1.0, T)
    return x, y


def dynamics_fn():
    steps = itertools.count(1)

    def dyn(x, r):
        t = next(steps)
        return (0.5 * x + 25 * x / (1 + x ** 2) + 8 * np.cos(1.2 * t)
                + r.normal(0, 1, len(x)))

    return dyn


def run_pf(y, n, seed, scheme="systematic", threshold=0.5, return_ess=False):
    pf = BootstrapFilter(n, resample_scheme=scheme,
                         resample_threshold=threshold,
                         rng=np.random.default_rng(seed))
    call = pf.run_with_state if return_ess else pf.run
    args = (y, dynamics_fn(),
            lambda x, yy: -0.5 * (yy - x ** 2 / 20) ** 2 - 0.5 * np.log(2 * np.pi),
            lambda n_: np.random.default_rng(seed).normal(1.0, 3.0, n_))
    return call(*args)


def run_ekf(y):
    ekf = EKF(q=1.0, r=1.0)
    return ekf.run(
        y,
        lambda x, t: 0.5 * x + 25 * x / (1 + x ** 2) + 8 * np.cos(1.2 * (t + 1)),
        lambda x: 0.5 + 25 * (1 - x ** 2) / (1 + x ** 2) ** 2,
        lambda x: x ** 2 / 20,
        lambda x: x / 10,
        1.0, 4.0,
    )


def exp1():
    seeds = 20
    n_sweep = {}
    for n in [200, 500, 1000, 2000, 5000]:
        errs = []
        for s in range(seeds):
            x, y = kitagawa(1000 + s)
            est = run_pf(y, n, 1000 + s)
            errs.append(np.sqrt(np.mean((est - x[1:]) ** 2)))
        n_sweep[str(n)] = float(np.mean(errs))
    pf_rmse, ekf_rmse, pf_mae, ekf_mae = [], [], [], []
    for s in range(seeds):
        x, y = kitagawa(2000 + s)
        pf_est = run_pf(y, 2000, 2000 + s)
        ekf_est = run_ekf(y)
        pf_rmse.append(np.sqrt(np.mean((pf_est - x[1:]) ** 2)))
        ekf_rmse.append(np.sqrt(np.mean((ekf_est - x[1:]) ** 2)))
        pf_mae.append(np.mean(np.abs(pf_est - x[1:])))
        ekf_mae.append(np.mean(np.abs(ekf_est - x[1:])))
    return {
        "exp1_n_sweep": n_sweep,
        "exp1_pf_vs_ekf": {
            "pf (2000 particles) rmse": float(np.mean(pf_rmse)),
            "ekf rmse": float(np.mean(ekf_rmse)),
            "pf mae": float(np.mean(pf_mae)),
            "ekf mae": float(np.mean(ekf_mae)),
        },
    }


def exp2():
    out = {}
    for scheme in ["multinomial", "systematic", "residual"]:
        errs = []
        for s in range(20):
            x, y = kitagawa(3000 + s)
            est = run_pf(y, 1000, 3000 + s, scheme=scheme)
            errs.append(np.sqrt(np.mean((est - x[1:]) ** 2)))
        out[scheme] = float(np.mean(errs))
    return {"exp2_resampling": out}


def exp3():
    x, y = kitagawa(7)
    est, ess = run_pf(y, 2000, 7, return_ess=True)
    return {"exp3_track": {"true": x[1:].tolist(), "pf": est.tolist(),
                           "ekf": run_ekf(y).tolist()},
            "exp3_ess": ess.tolist()}


def main():
    which = set(sys.argv[1:]) or {"1", "2", "3"}
    out = {}
    if os.path.exists("assets/results.json"):
        out = json.loads(Path("assets/results.json").read_text())
    if "1" in which:
        out.update(exp1())
        print("exp1 done", json.dumps({k: round(v, 3) for k, v in out["exp1_n_sweep"].items()}),
              json.dumps({k: round(v, 3) for k, v in out["exp1_pf_vs_ekf"].items()}))
    if "2" in which:
        out.update(exp2())
        print("exp2 done", json.dumps({k: round(v, 3) for k, v in out["exp2_resampling"].items()}))
    if "3" in which:
        out.update(exp3())
        print("exp3 done")
    Path("assets").mkdir(exist_ok=True)
    Path("assets/results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
