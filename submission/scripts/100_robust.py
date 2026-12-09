"""100-R1 split-conformal robust scheduling on the incumbent blend (CPU; prereg 100).

Per fold / seed variant / battery: half-widths from the TRAINING folds' out-of-fold absolute residuals of the blend, per hour:
  R1s  symmetric: w_h = quantile_alpha(|resid_h|) * kappa; sell at p_hat - w, buy at p_hat + w (box worst case; DP with asymmetric prices)
  R1q  signed quantiles: lo_h = quantile_(1-alpha)/2(resid_h), hi_h = quantile_(1+alpha)/2(resid_h) (resid = truth - p_hat);
       sell at p_hat + kappa*lo_h, buy at p_hat + kappa*hi_h
  R0   kappa = 0 control: must reproduce the 90r3 fold totals (<= $0.01)
alpha in {0.5, 0.7, 0.9}, kappa in {0.25, 0.5, 1}. Writes results/100_robust/table.json (+ DONE when gates pass).
usage: python scripts/100_robust.py [--folds ...] [--procs N]
"""
from __future__ import annotations
import argparse, json, site, sys, time
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from lib100 import B, SV, Blend, incumbent_fold_totals, rollout_custom, write_table
from bess.battery import eta_of, project
from bess.data import load_market, cv_folds
from bess.solvers import GridDP, solve_milp
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]
OUT = ROOT / "results/100_robust"; STEP = 0.0125
ALPHAS = (0.5, 0.7, 0.9); KAPPAS = (0.25, 0.5, 1.0)
_G = {}


def init():
    _G["market"] = load_market(); _G["folds"] = cv_folds(); _G["blend"] = Blend(_G["market"], _G["folds"])
    _G["dp"] = {b: GridDP(eta_of(b), STEP) for b in B}


def run_fold(i):
    init(); market, folds, blend = _G["market"], _G["folds"], _G["blend"]
    tr, te = folds[i]; res = {}; t0 = time.time()
    tr_rows = blend.fold_of != i
    for b in B:
        dp = _G["dp"][b]; eta = eta_of(b)
        for sv in SV:
            P = blend.pred(b, sv); resid = (blend.Y - P)[tr_rows]                      # (Ntr,24) truth - forecast
            variants = {"R0:ctrl": None}
            for a in ALPHAS:
                w = np.quantile(np.abs(resid), a, axis=0)
                lo = np.quantile(resid, (1 - a) / 2, axis=0); hi = np.quantile(resid, (1 + a) / 2, axis=0)
                for k in KAPPAS:
                    variants[f"R1s:a{a:g}_k{k:g}"] = (-k * w, k * w)
                    variants[f"R1q:a{a:g}_k{k:g}"] = (k * lo, k * hi)
            for name, var in variants.items():
                def day_fn(o, var=var):
                    r = blend.row(o); p = P[r]; s0 = float(o["initial_energy"])
                    lo, hi = (0.0, 0.0) if var is None else var
                    if b == "lossless":                       # GridDP is exact for the lossless problem (control reproduces the table)
                        sol = dp.solve(p + lo, s0, prices_charge=p + hi)
                    else:                                     # lossy: exact MILP with split sell/buy prices (same matrices as the original when lo=hi=0)
                        sol = solve_milp(p + lo, s0, prices_charge=p + hi)
                    return project(np.asarray(sol["actions"][:24], dtype=float), s0, eta)
                res[f"{name}|{b}|{sv}"] = rollout_custom(market, te, b, day_fn)["total"]
    print(f"[fold {i}] done in {time.time() - t0:.0f}s", flush=True)
    return i, res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--folds", default="0,1,2,3,4,5,6,7,8,9"); ap.add_argument("--procs", type=int, default=10); a = ap.parse_args()
    folds = [int(x) for x in a.folds.split(",")]
    OUT.mkdir(parents=True, exist_ok=True); parts = OUT / "parts"; parts.mkdir(exist_ok=True)
    todo = [i for i in folds if not (parts / f"fold_{i}.json").exists()]
    with Pool(min(a.procs, max(1, len(todo)))) as pool:
        for i, res in pool.imap_unordered(run_fold, todo):
            (parts / f"fold_{i}.json").write_text(json.dumps(res))
    table = {}; allres = {i: json.load(open(parts / f"fold_{i}.json")) for i in folds if (parts / f"fold_{i}.json").exists()}
    for i, res in allres.items():
        for key, tot in res.items():
            name, b, sv = key.split("|")
            table.setdefault(name, {"folds": {}})["folds"].setdefault(f"dev_fold_{i}/{sv}", {})[b] = tot
    inc = incumbent_fold_totals(); diffs = [abs(table["R0:ctrl"]["folds"][f"dev_fold_{i}/{sv}"][b] - inc[b][f"dev_fold_{i}/{sv}"]) for i in allres for sv in SV for b in B]
    ens_diffs = [abs(table["R0:ctrl"]["folds"][f"dev_fold_{i}/ens"][b] - inc[b][f"dev_fold_{i}/ens"]) for i in allres for b in B]
    ctrl_ok = bool(ens_diffs) and max(ens_diffs) <= 0.01                    # prereg G0: the /ens table within $0.01
    over = [(n, k, b) for n in table for k, v in table[n]["folds"].items() for b in B if v[b] > HEAD[f"{b}|{k.split('/')[0]}"]["oracle_full"] + 0.01]
    rec = write_table(OUT, table, {"ctrl_repro": ctrl_ok, "complete": len(allres) == 10, "oracle_ge_all": not over},
                      {"ctrl_max_abs_diff": max(ens_diffs) if ens_diffs else None, "ctrl_max_abs_diff_all_cells": max(diffs) if diffs else None, "over_oracle": over[:10], "control_names": ["R0:ctrl"], "n_folds": len(allres),
                       "note": "lossless GridDP(1.0, 0.0125) with split sell/buy prices (exact for the lossless objective); lossy exact MILP with split prices. Two lossless seed-1 cells differ from the 90r3 table (<= $2.53) because that table's per-seed cells came from CPU re-inference while this one uses the stored GPU predictions (see results/100_terminal/check.json (c))"})
    tot = {n: {b: sum(v[b] for k, v in table[n]["folds"].items() if k.endswith("/ens")) for b in B} for n in table}; base = tot["R0:ctrl"]
    print(f"ctrl max|diff| /ens {rec['ctrl_max_abs_diff']} (all cells {rec['ctrl_max_abs_diff_all_cells']}): {'PASS' if ctrl_ok else 'FAIL'}")
    for n in sorted(tot, key=lambda n: -(tot[n]["lossy"] - base["lossy"])):
        print(f"  {n:<20} lossless {tot[n]['lossless']:>8.0f} ({tot[n]['lossless'] - base['lossless']:+6.0f})  lossy {tot[n]['lossy']:>8.0f} ({tot[n]['lossy'] - base['lossy']:+6.0f})")


if __name__ == "__main__":
    main()
