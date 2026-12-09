"""140-A1 descriptive probe (prereg results/140_CHAIN_PE_CYCLES_PREREGISTRATION.md, section A): why the forecast-based terminal values
leave the schedule unchanged. Along the incumbent (ctrl24) rollout, at the actual start-of-day SoC of every decision day that has a
tomorrow forecast, re-solve with the PWL terminal lambda x DP-value(tomorrow forecast) for src in {fc, lag, true} and lambda in
{0.25, 0.5, 1} and count the days whose 24-h schedule changes; also record the first-slab marginal value (lambda = 1) of the terminal,
i.e. what the DP says the first 1.25 MWh left in the battery is worth tomorrow. Writes results/140_chain/probe.json.
usage: python scripts/140_probe.py [--procs N]
"""
from __future__ import annotations
import argparse, json, site, sys
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from lib100 import B, Blend, rollout_custom
from lib140 import KNOTS, STEP, T100, schedule_pwl, terminal_from_prices, tomorrow_forecasts
from bess.battery import eta_of
from bess.data import cv_folds, load_market
from bess.solvers import GridDP
OUT = ROOT / "results/140_chain/probe.json"
LAMB = (0.25, 0.5, 1.0); SRCS = ("fc", "lag", "true")
_G = {}


def init():
    _G["market"] = load_market(); _G["folds"] = cv_folds(); _G["blend"] = Blend(_G["market"], _G["folds"])


def run_fold(i):
    market, folds, blend = _G["market"], _G["folds"], _G["blend"]; te = folds[i][1]
    res = {}
    for b in B:
        P = blend.pred(b, "ens"); dp = GridDP(eta_of(b), STEP); kidx = T100.knot_idx(dp)
        row_of = {int(d): r for r, d in enumerate(blend.days)}
        TM = {"fc": tomorrow_forecasts(blend, b, "lag1_fc"), "lag": tomorrow_forecasts(blend, b, "lag1")}
        TM["true"] = np.full_like(TM["fc"], np.nan)
        for r, d in enumerate(blend.days):
            nxt = row_of.get(int(d) + 1)
            if nxt is not None and blend.fold_of[nxt] == blend.fold_of[r]:
                TM["true"][r] = blend.Y[nxt]
        log = {"days_with_tomorrow": 0, "changed": {f"{s}_l{l:g}": 0 for s in SRCS for l in LAMB}, "first_slab": {s: [] for s in SRCS},
               "changed_days_true_l0.5": []}

        def day_fn(o):
            r = blend.row(o); p = P[r]; s0 = float(o["initial_energy"])
            base = schedule_pwl(p, s0, b, None)
            if o["days_remaining"] > 0 and not np.isnan(TM["fc"][r, 0]):
                log["days_with_tomorrow"] += 1
                for s in SRCS:
                    V1 = terminal_from_prices(dp, kidx, TM[s][r], 1.0)
                    log["first_slab"][s].append(float((V1[1] - V1[0]) / (KNOTS[1] - KNOTS[0])))
                    for l in LAMB:
                        a = schedule_pwl(p, s0, b, l * V1)
                        if np.abs(a - base).max() > 1e-6:
                            log["changed"][f"{s}_l{l:g}"] += 1
                            if s == "true" and l == 0.5:
                                log["changed_days_true_l0.5"].append(int(o["day"]) if "day" in o else r)
            return base

        rollout_custom(market, te, b, day_fn)
        res[b] = {"days_with_tomorrow": log["days_with_tomorrow"], "changed": log["changed"],
                  "first_slab_marginal_value_mean": {s: float(np.mean(v)) for s, v in log["first_slab"].items()},
                  "changed_days_true_l0.5": log["changed_days_true_l0.5"]}
    return i, res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=5); a = ap.parse_args()
    with Pool(a.procs, initializer=init) as pool:
        allres = dict(pool.map(run_fold, range(10)))
    out = {"per_fold": {str(i): allres[i] for i in range(10)}, "summary": {}}
    for b in B:
        n = sum(allres[i][b]["days_with_tomorrow"] for i in range(10))
        ch = {k: int(sum(allres[i][b]["changed"][k] for i in range(10))) for k in allres[0][b]["changed"]}
        fs = {s: float(np.mean([allres[i][b]["first_slab_marginal_value_mean"][s] for i in range(10)])) for s in SRCS}
        out["summary"][b] = {"days_with_tomorrow": n, "days_changed": ch, "first_slab_marginal_value_mean_lambda1": fs,
                             "folds_with_change_true_l0.5": [i for i in range(10) if allres[i][b]["changed"]["true_l0.5"] > 0]}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
