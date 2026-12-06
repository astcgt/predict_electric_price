"""Naive estimator family (no learning): weighted means of the past 7 days' prices -> LP/MILP.
CPU only; refines the floor established in 00_headroom. Preregistration: results/010_S1_PTO_PREREGISTRATION.md (control family)."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bess.data import load_market, split, cv_folds
from bess.evaluator import run_rollout, append_ledger
from bess.solvers import solve_exact
from bess.battery import project, eta_of

m = load_market(); sp = split(); P = m.trading_prices()
OUT = Path("results/01_naive_family"); OUT.mkdir(parents=True, exist_ok=True)


def est(name):
    if name.startswith("mean"):
        k = int(name[4:]); w = np.r_[np.ones(k), np.zeros(7 - k)]
    elif name.startswith("ewma"):
        lam = float(name[4:]); w = lam ** np.arange(7)
    elif name == "median7":
        return lambda pp: np.median(pp, 1)
    elif name == "trim7":
        return lambda pp: np.sort(pp, 1)[:, 1:6].mean(1)
    elif name == "wk_blend":   # same weekday last week + mean of others
        w = np.r_[np.ones(6), 2.0]
    elif name == "shape7_level1":  # 7-day shape with yesterday's daily mean level
        return lambda pp: pp.mean(1) - pp.mean() + pp[:, 0].mean()
    else:
        raise ValueError(name)
    w = w / w.sum()
    return lambda pp: pp @ w


def sched(fn, battery):
    eta = eta_of(battery)
    def f(**o):
        r = solve_exact(fn(o["past_realized_da_prices"]), o["initial_energy"], battery)
        return project(r["actions"], o["initial_energy"], eta)
    return f


names = ["mean1", "mean2", "mean3", "mean4", "mean5", "mean6", "mean7", "ewma0.5", "ewma0.7", "ewma0.85",
         "median7", "trim7", "wk_blend", "shape7_level1"]
segs = {f"dev_fold_{i}": te for i, (_, te) in enumerate(cv_folds())}
segs.update({f"holdout_{i}": b for i, b in enumerate(sp["holdout_blocks"])})
res = {}
for n in names:
    fn = est(n)
    for b in ("lossless", "lossy"):
        tot = {"dev": 0.0, "hold": 0.0}
        for sname, days in segs.items():
            rr = run_rollout(sched(fn, b), m, days, b)
            tot["dev" if sname.startswith("dev") else "hold"] += rr["total_revenue"]
            append_ledger({"exp": "01_naive", "strategy": n, "config": "none", "seed": 0, "segment": sname,
                           "battery": b, "n_days": int(len(days)), "total_revenue": rr["total_revenue"]})
        res[f"{n}|{b}"] = tot
        print(n, b, {k: round(v) for k, v in tot.items()}, flush=True)
json.dump(res, open(OUT / "naive_family.json", "w"), indent=1)
