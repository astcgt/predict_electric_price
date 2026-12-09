"""140-A1 (prereg results/140_CHAIN_PE_CYCLES_PREREGISTRATION.md): ceiling of the load-then-price chain. 'Tomorrow' price forecasts
for day d+1 available on day d come from the 130 lag cells (lag1_fc = chain with a PERFECT load model, upper bound; lag1 = chain with a
persistence load model, feasible), blended with the incumbent weights (lossy: tl_spo_a0.5 has no lag cell -> dfl_44 takes its weight);
'true' = tomorrow's realized prices (reference, = 100-T T2). Two uses on top of the incumbent /ens day-0 forecast: T = lambda x DP value
of the tomorrow forecast as a concave PWL terminal (lambda 0.25/0.5/1), H48 = 48-hour LP/MILP executing day 1. Last day of a block: plain
24 h. Gates G4: ctrl24 reproduces the incumbent /ens fold totals (<= TOL) and T:true_l0.5 reproduces results/100_terminal/table.json
T2:oracle_tomorrow_l0.5 (<= TOL). Stop rule: if the best lag1_fc variant gains < Y_cpu, no load model / no GPU A2.
Writes results/140_chain/ceiling.json.   usage: python scripts/140_chain.py [--procs N]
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
from lib100 import B, Blend, incumbent_fold_totals, rollout_custom
from lib140 import STEP, T100, schedule_48h, schedule_pwl, terminal_from_prices, tomorrow_forecasts
from bess.battery import eta_of
from bess.data import cv_folds, load_market
from bess.solvers import GridDP
OUT = ROOT / "results/140_chain/ceiling.json"
TOL = 0.01; Y_MIN = 100.0
LAMB = (0.25, 0.5, 1.0); SRCS = ("fc", "lag", "true")
_G = {}


def init():
    _G["market"] = load_market(); _G["folds"] = cv_folds(); _G["blend"] = Blend(_G["market"], _G["folds"])


def run_fold(i):
    market, folds, blend = _G["market"], _G["folds"], _G["blend"]; te = folds[i][1]; t0 = time.time()
    res = {}
    for b in B:
        eta = eta_of(b); P = blend.pred(b, "ens"); dp = GridDP(eta, STEP); kidx = T100.knot_idx(dp)
        row_of = {int(d): r for r, d in enumerate(blend.days)}
        TM = {"fc": tomorrow_forecasts(blend, b, "lag1_fc"), "lag": tomorrow_forecasts(blend, b, "lag1")}
        TM["true"] = np.full_like(TM["fc"], np.nan)
        for r, d in enumerate(blend.days):
            nxt = row_of.get(int(d) + 1)
            if nxt is not None and blend.fold_of[nxt] == blend.fold_of[r]:
                TM["true"][r] = blend.Y[nxt]
        # tomorrow-forecast quality on this fold's days (descriptive)
        rows = [blend.row(market.obs(int(d), 5.0, 0)) for d in te]
        for src in ("fc", "lag"):
            ok = [r for r in rows if not np.isnan(TM[src][r, 0])]
            res[f"mae_tomorrow:{src}|{b}"] = float(np.mean([np.abs(TM[src][r] - TM["true"][r]).mean() for r in ok]))
        variants = {"ctrl24": None}
        for src in SRCS:
            for lam in LAMB:
                variants[f"T:{src}_l{lam:g}"] = ("T", src, lam)
            variants[f"H48:{src}"] = ("H", src, None)
        for name, var in variants.items():
            def day_fn(o, var=var):
                r = blend.row(o); p = P[r]; s0 = float(o["initial_energy"])
                if var is None or o["days_remaining"] == 0 or np.isnan(TM[var[1]][r, 0]):
                    return schedule_pwl(p, s0, b, None)
                if var[0] == "T":
                    return schedule_pwl(p, s0, b, terminal_from_prices(dp, kidx, TM[var[1]][r], var[2]))
                return schedule_48h(p, TM[var[1]][r], s0, b)
            rec = rollout_custom(market, te, b, day_fn)
            res[f"{name}|{b}"] = rec["total"]
    print(f"[fold {i}] {time.time() - t0:.0f}s", flush=True)
    return i, res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=10); args = ap.parse_args()
    t0 = time.time(); inc = incumbent_fold_totals()
    T2 = json.load(open(ROOT / "results/100_terminal/table.json"))["table"]["T2:oracle_tomorrow_l0.5"]["folds"]
    with Pool(args.procs, initializer=init) as pool:
        allres = dict(pool.map(run_fold, range(10)))
    names = sorted({k.split("|")[0] for k in allres[0] if not k.startswith("mae_tomorrow")})
    tot = {n: {b: float(sum(allres[i][f"{n}|{b}"] for i in range(10))) for b in B} for n in names}
    per_fold = {n: {b: [allres[i][f"{n}|{b}"] for i in range(10)] for b in B} for n in names}
    inc_f = {b: [inc[b][f"dev_fold_{i}/ens"] for i in range(10)] for b in B}
    g_ctrl = {b: float(max(abs(per_fold["ctrl24"][b][i] - inc_f[b][i]) for i in range(10))) for b in B}
    g_t2 = {b: float(max(abs(per_fold["T:true_l0.5"][b][i] - T2[f"dev_fold_{i}/ens"][b]) for i in range(10))) for b in B}
    gates = {"G4_ctrl24_vs_incumbent_max_abs": g_ctrl, "G4_T_true_l0.5_vs_100_terminal_max_abs": g_t2,
             "pass": bool(all(v <= TOL for v in g_ctrl.values()) and all(v <= TOL for v in g_t2.values()))}
    seeds = {b: {sv: sum(v for k, v in inc[b].items() if k.endswith("/" + sv)) for sv in ("0", "1")} for b in B}
    Y = {b: float(max(Y_MIN, 2 * abs(seeds[b]["0"] - seeds[b]["1"]))) for b in B}
    out = {"void": not gates["pass"], "gates": gates, "Y_cpu": Y, "incumbent_ens": {b: float(sum(inc_f[b])) for b in B},
           "mae_tomorrow_forecast": {b: {src: float(np.mean([allres[i][f"mae_tomorrow:{src}|{b}"] for i in range(10)])) for src in ("fc", "lag")} for b in B},
           "variants": {}, "time_s": time.time() - t0}
    if gates["pass"]:
        for n in names:
            e = {}
            for b in B:
                d = tot[n][b] - sum(inc_f[b]); pf = [per_fold[n][b][i] - inc_f[b][i] for i in range(10)]
                e[b] = {"total": tot[n][b], "delta_vs_incumbent": float(d), "per_fold_delta": pf, "folds_positive": int(sum(x > 0 for x in pf)),
                        "verdict": "無差異" if abs(d) < Y[b] else ("低於對照" if d < 0 else ("高於對照" if (d >= 2 * Y[b] and sum(x > 0 for x in pf) >= 7) else "值得補種子"))}
            out["variants"][n] = e
        best_fc = {b: max((out["variants"][n][b]["delta_vs_incumbent"], n) for n in names if "fc" in n) for b in B}
        out["stop_rule"] = {b: {"best_perfect_load_chain_variant": best_fc[b][1], "delta": best_fc[b][0], "reaches_Y": bool(best_fc[b][0] >= Y[b])} for b in B}
        out["stop_rule"]["build_load_model_and_A2"] = bool(any(out["stop_rule"][b]["reaches_Y"] for b in B))
    OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != "variants"}, indent=1, ensure_ascii=False))
    if gates["pass"]:
        for n in names:
            print(f"{n:16s}", "  ".join(f"{b} {out['variants'][n][b]['delta_vs_incumbent']:+8.1f} ({out['variants'][n][b]['folds_positive']}/10) {out['variants'][n][b]['verdict']}" for b in B))


if __name__ == "__main__":
    main()
