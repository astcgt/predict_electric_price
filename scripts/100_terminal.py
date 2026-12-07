"""100-T learned terminal value of the midnight SoC (CPU; prereg results/100_TERMINAL_ROBUST_RETRAIN_PREREGISTRATION.md).

Daily schedule on the incumbent blend's day-0 forecast with a concave piecewise-linear terminal value V(s_24) on the knots
{0,1.25,2.5,3.75,5} MWh: lossless = exact LP, lossy = exact MILP, both with the PWL terminal (solve_lp/solve_milp terminal_pwl; the
GridDP(0.0125) is only an approximation for the lossy battery, ~$5/fold below the MILP table, and breaks lossless ties differently).
T2/T3 value functions are sampled at the knots and concavified (PAVA on the slab increments) before use:
  T0  V = 0                                    control: must reproduce the 90r3 /ens, /0, /1 fold totals (<= $0.01)
  T1  V = v * s, v in {5,10,20,30} $/MWh        constant marginal value (Exp18 control)
  T2  V = lambda * DP value of TOMORROW's TRUE prices  UPPER BOUND only (G4: never a candidate)
  T3  V = lambda * DP value of tomorrow's same-day-type 7-day anchor (decision-time information)
  T4  V = lambda * ridge-learned V(s) at 5 grid points (targets = T2 values of TRAINING-fold days; features = blend forecast, tomorrow anchor,
      net-load forecast, calendar), projected to increasing-concave; alpha in {1,10,100}
Last day of a block (days_remaining == 0): terminal 0 for every variant. Writes results/100_terminal/table.json (+ DONE when gates pass).
usage: python scripts/100_terminal.py [--folds 0,1,...] [--procs N]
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
from lib100 import B, SV, Blend, incumbent_fold_totals, rollout_custom, tomorrow_daytype_anchor, write_table
from bess.battery import eta_of, project
from bess.data import load_market, cv_folds
from bess.features import calendar_vector
from bess.solvers import GridDP, solve_lp, solve_milp
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]
OUT = ROOT / "results/100_terminal"; STEP = 0.0125
KNOTS = np.array([0.0, 1.25, 2.5, 3.75, 5.0])
V_CONST = (5.0, 10.0, 20.0, 30.0); LAMB = (0.25, 0.5, 0.75, 1.0); ALPHAS = (1.0, 10.0, 100.0)
_G = {}


def init():
    _G["market"] = load_market(); _G["folds"] = cv_folds(); _G["blend"] = Blend(_G["market"], _G["folds"])
    _G["dp"] = {b: GridDP(eta_of(b), STEP) for b in B}


def knot_idx(dp):
    return np.array([int(np.argmin(np.abs(dp.grid - k))) for k in KNOTS])


def concave_from_increments(inc, dp):
    """4 increments (value of each 1.25 MWh slab) -> non-negative, non-increasing (PAVA) -> V on the grid (V(0)=0)."""
    inc = np.maximum(np.asarray(inc, dtype=float), 0.0)
    # pool-adjacent-violators for a non-increasing sequence
    blocks = [[inc[0], 1]]
    for x in inc[1:]:
        blocks.append([x, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            a, b = blocks.pop(), blocks.pop()
            blocks.append([(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1]])
    inc = np.concatenate([[v] * n for v, n in blocks])
    return np.concatenate([[0.0], np.cumsum(inc)])                                  # V at the 5 knots


def features_for(blend, b, sv, r, market):
    o = blend.obs[r]
    p = blend.pred(b, sv)[r]; anc = tomorrow_daytype_anchor(o)
    fc = np.asarray(o["net_load_forecast"], dtype=float).reshape(24)
    return np.concatenate([p, anc, fc, calendar_vector(o["month"], o["day"], o["weekday"])])


def run_fold(i):
    init(); market, folds, blend = _G["market"], _G["folds"], _G["blend"]
    tr, te = folds[i]; res = {}
    t0 = time.time()
    for b in B:
        dp = _G["dp"][b]; eta = eta_of(b); kidx = knot_idx(dp)
        # T2 targets (tomorrow's true-price DP value over the grid) for every dev day that has a tomorrow
        def v_true(r):
            d = int(blend.days[r])
            return dp.values(market.price[d + 1 + 7]) if d + 1 + 7 < len(market.price) else None
        for sv in SV:
            P = blend.pred(b, sv)
            # ---- T4 ridge fits on TRAINING-fold days only
            tr_rows = np.where(blend.fold_of != i)[0]
            F, Yt = [], []
            for r in tr_rows:
                V = v_true(r)
                if V is None:
                    continue
                F.append(features_for(blend, b, sv, r, market)); Yt.append(np.diff(V[kidx]))
            F, Yt = np.array(F), np.array(Yt)
            mu, sd = F.mean(0), F.std(0) + 1e-6; Fz = (F - mu) / sd
            ridge = {}
            for a in ALPHAS:
                A = Fz.T @ Fz + a * np.eye(Fz.shape[1]); W = np.linalg.solve(A, Fz.T @ (Yt - Yt.mean(0)))
                ridge[a] = (W, Yt.mean(0))

            def terminal(o, variant):
                """V at the 5 knots (concave, V(0)=0) or None (no terminal term). Last day of the block: None for every variant."""
                if o["days_remaining"] == 0:
                    return None
                r = blend.row(o)
                kind = variant[0]
                if kind == "T0":
                    return None
                if kind == "T0b":
                    return np.zeros(len(KNOTS))                                           # zero PWL through the extended solver path
                if kind == "T1":
                    return variant[1] * KNOTS
                if kind == "T2":
                    V = v_true(r); return None if V is None else variant[1] * concave_from_increments(np.diff(V[kidx]), dp)
                if kind == "T3":
                    V = dp.values(tomorrow_daytype_anchor(o)); return variant[1] * concave_from_increments(np.diff(V[kidx]), dp)
                if kind == "T4":
                    W, ym = ridge[variant[1]]
                    inc = ((features_for(blend, b, sv, r, market) - mu) / sd) @ W + ym
                    return variant[2] * concave_from_increments(inc, dp)
                raise ValueError(variant)

            def schedule(p, s0, Vk):
                # exact LP / MILP with the concave PWL terminal (same HiGHS solvers as the incumbent table -> control reproduces every cell)
                pwl = None if Vk is None else (KNOTS, Vk)
                sol = solve_lp(p, s0, terminal_pwl=pwl, time_limit=20.0) if b == "lossless" else solve_milp(p, s0, terminal_pwl=pwl)
                a = sol["actions"][:24] if sol.get("actions") is not None else np.zeros(24)
                return project(np.asarray(a, dtype=float), s0, eta)

            variants = {"T0:ctrl": ("T0",), "T0b:zero_pwl": ("T0b",)}
            variants.update({f"T1:v{v:g}": ("T1", v) for v in V_CONST})
            variants.update({f"T2:oracle_tomorrow_l{l:g}": ("T2", l) for l in (0.5, 1.0)})
            variants.update({f"T3:daytype_l{l:g}": ("T3", l) for l in LAMB})
            variants.update({f"T4:ridge_a{a:g}_l{l:g}": ("T4", a, l) for a in ALPHAS for l in LAMB})
            for name, var in variants.items():
                def day_fn(o, var=var):
                    r = blend.row(o); p = P[r]; s0 = float(o["initial_energy"])
                    return schedule(p, s0, terminal(o, var))
                rec = rollout_custom(market, te, b, day_fn)
                res[f"{name}|{b}|{sv}"] = rec["total"]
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
    # aggregate
    table = {}; allres = {i: json.load(open(parts / f"fold_{i}.json")) for i in folds if (parts / f"fold_{i}.json").exists()}
    for i, res in allres.items():
        for key, tot in res.items():
            name, b, sv = key.split("|")
            table.setdefault(name, {"folds": {}})["folds"].setdefault(f"dev_fold_{i}/{sv}", {})[b] = tot
    inc = incumbent_fold_totals(); diffs = []
    for i in allres:
        for sv in SV:
            for b in B:
                diffs.append(abs(table["T0:ctrl"]["folds"][f"dev_fold_{i}/{sv}"][b] - inc[b][f"dev_fold_{i}/{sv}"]))
    ens_diffs = [abs(table["T0:ctrl"]["folds"][f"dev_fold_{i}/ens"][b] - inc[b][f"dev_fold_{i}/ens"]) for i in allres for b in B]
    ctrl_ok = bool(ens_diffs) and max(ens_diffs) <= 0.01                    # prereg G0: the /ens table within $0.01
    zero_pwl = max(abs(table["T0b:zero_pwl"]["folds"][k][b] - table["T0:ctrl"]["folds"][k][b]) for k in table["T0:ctrl"]["folds"] for b in B)
    # G3: no variant may beat the perfect-foresight oracle of its fold
    over = [(n, k, b) for n in table for k, v in table[n]["folds"].items() for b in B if v[b] > HEAD[f"{b}|{k.split('/')[0]}"]["oracle_full"] + 0.01]
    # upper bound: T2 is reported but flagged; the nested scorer must skip it (names starting with "T2:")
    gates = {"ctrl_repro": ctrl_ok, "complete": len(allres) == 10, "oracle_ge_all": not over}
    rec = write_table(OUT, table, gates, {"ctrl_max_abs_diff": max(ens_diffs) if ens_diffs else None, "ctrl_max_abs_diff_all_cells": max(diffs) if diffs else None, "zero_pwl_max_abs_diff_vs_ctrl": zero_pwl, "over_oracle": over[:10],
                                          "upper_bound_names": [n for n in table if n.startswith("T2:")], "control_names": ["T0:ctrl", "T0b:zero_pwl"],
                                          "note": "T2 uses tomorrow's true prices: upper bound only (prereg G4), excluded from candidate pools; lossy via exact MILP with PWL terminal", "n_folds": len(allres)})
    tot = {n: {b: sum(v[b] for k, v in table[n]["folds"].items() if k.endswith("/ens")) for b in B} for n in table}
    base = tot["T0:ctrl"]
    print(f"ctrl max|diff| /ens {rec['ctrl_max_abs_diff']} (all cells {rec['ctrl_max_abs_diff_all_cells']}): {'PASS' if ctrl_ok else 'FAIL'}; zero-PWL path vs ctrl max|diff| {zero_pwl:.4f}; over-oracle cells {len(over)}")
    for n in sorted(tot, key=lambda n: -(tot[n]["lossless"] - base["lossless"])):
        print(f"  {n:<28} lossless {tot[n]['lossless']:>8.0f} ({tot[n]['lossless'] - base['lossless']:+6.0f})  lossy {tot[n]['lossy']:>8.0f} ({tot[n]['lossy'] - base['lossy']:+6.0f})")


if __name__ == "__main__":
    main()
