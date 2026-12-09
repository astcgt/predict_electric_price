"""140-D (prereg results/140_CHAIN_PE_CYCLES_PREREGISTRATION.md), CPU, on the incumbent blend's dev /ens out-of-fold forecasts.
D0 (descriptive): cycles per day and the one-fill gap of every member alone (dfl_44, e5fourier_dfl / e1full_mse, tl_spo, tf_03, mean7,
    daytype) against the blend -> does blending / the anchor flatten the cycles?
D1 (lossy only; the lossless LP is invariant to a positive rescale and a constant shift): within-day sharpening p' = m + k (p - m),
    k in {1.1, 1.25, 1.5}; k = 1 must reproduce the incumbent fold totals (gate).
D2 (both batteries): trade bonus m in {0.5, 1, 2} $/MWh (buy at p - m, sell at p + m; the reverse of Exp22 Q3); m = 0 must reproduce
    the incumbent fold totals and the mean charged MWh/day must be non-decreasing in m (gates G5).
Nested selection: each fold's k / m chosen on the other 9 folds. Writes results/140_cycles/{d0.json,table.json}.
usage: python scripts/140_cycles.py [--procs N]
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
from lib100 import B, Blend, incumbent_fold_totals
from lib140 import D130, sharpen, solve_margin
from bess.battery import S_MAX, eta_of, project
from bess.data import cv_folds, load_market
from bess.evaluator import run_rollout
from bess.solvers import solve_exact, solve_milp
OUT = ROOT / "results/140_cycles"; TOL = 0.01; Y_MIN = 100.0
KS = (1.0, 1.1, 1.25, 1.5); MS = (0.0, 0.5, 1.0, 2.0)
MEMBERS = {"lossless": ["cbest", "ebest", "tlspo", "tf03"], "lossy": ["cbest", "ebest", "tlspo", "tf03"]}
_G = {}


def init():
    _G["market"] = load_market(); _G["folds"] = cv_folds(); _G["blend"] = Blend(_G["market"], _G["folds"])


def roll(market, blend, te, b, P, day_fn):
    r = run_rollout(lambda **o: day_fn(o, P[blend.row(o)], float(o["initial_energy"])), market, te, b)
    eta = eta_of(b)
    return {"total": float(r["total_revenue"]), "charge_mwh": float(eta * np.maximum(r["actions"], 0).sum()), "n": int(len(te))}


def run_fold(i):
    market, folds, blend = _G["market"], _G["folds"], _G["blend"]; te = folds[i][1]; t0 = time.time(); res = {}
    for b in B:
        eta = eta_of(b)
        exact = lambda o, p, s0: project(solve_exact(p, s0, b)["actions"], s0, eta)
        capped = lambda o, p, s0: project(D130.solve_capped(p, s0, b, D130.ONE_FILL_MWH), s0, eta)
        # D0: members + anchors + blend, uncapped and one-fill capped
        preds = {a: blend.oof.pred(a, b, "ens") for a in MEMBERS[b]}
        preds.update({"mean7": blend.oof.anch["mean7"], "daytype": blend.oof.anch["daytype"], "blend": blend.pred(b, "ens")})
        for name, P in preds.items():
            res[f"D0:{name}|{b}"] = roll(market, blend, te, b, P, exact)
            res[f"D0cap:{name}|{b}"] = roll(market, blend, te, b, P, capped)
        P = preds["blend"]
        if b == "lossy":
            for k in KS:
                res[f"D1:k{k:g}|{b}"] = roll(market, blend, te, b, P, lambda o, p, s0, k=k: project(solve_milp(sharpen(p, k), s0)["actions"], s0, eta))
        for m in MS:
            res[f"D2:m{m:g}|{b}"] = roll(market, blend, te, b, P, lambda o, p, s0, m=m: solve_margin(p, s0, b, m))
    print(f"[fold {i}] {time.time() - t0:.0f}s", flush=True)
    return i, res


def nested(rows, inc_f):
    """rows: {tag: [10 fold totals]} -> nested total (each fold picks the tag with the best sum over the other 9 folds) and picks."""
    tags = list(rows); M = np.array([rows[t] for t in tags]); tot, picks = 0.0, []
    for j in range(10):
        k = int(np.argmax(M.sum(1) - M[:, j])); tot += M[k, j]; picks.append(tags[k])
    return float(tot), picks


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=10); args = ap.parse_args(); t0 = time.time()
    inc = incumbent_fold_totals()
    with Pool(args.procs, initializer=init) as pool:
        allres = dict(pool.map(run_fold, range(10)))
    inc_f = {b: [inc[b][f"dev_fold_{i}/ens"] for i in range(10)] for b in B}
    seeds = {b: {sv: sum(v for k, v in inc[b].items() if k.endswith("/" + sv)) for sv in ("0", "1")} for b in B}
    Y = {b: float(max(Y_MIN, 2 * abs(seeds[b]["0"] - seeds[b]["1"]))) for b in B}
    def agg(prefix, b):
        return {k.split("|")[0][len(prefix):]: {"total": float(sum(allres[i][k]["total"] for i in range(10))),
                                                 "per_fold": [allres[i][k]["total"] for i in range(10)],
                                                 "cycles_per_day": float(sum(allres[i][k]["charge_mwh"] for i in range(10)) / 282 / S_MAX)}
                for k in allres[0] if k.startswith(prefix) and k.endswith("|" + b) and not k.startswith(prefix + "cap")}
    d0 = {}
    for b in B:
        unc, cap = agg("D0:", b), agg("D0cap:", b)
        d0[b] = {n: {"total": unc[n]["total"], "cycles_per_day": unc[n]["cycles_per_day"], "capped_total": cap[n]["total"],
                     "one_fill_gap": unc[n]["total"] - cap[n]["total"]} for n in unc}
    gates = {}
    for b in B:
        g = {}
        d2 = agg("D2:", b); g["m0_vs_incumbent_max_abs"] = float(max(abs(d2["m0"]["per_fold"][i] - inc_f[b][i]) for i in range(10)))
        ch = [d2[f"m{m:g}"]["cycles_per_day"] for m in MS]; g["throughput_monotone_in_m"] = bool(all(ch[j + 1] >= ch[j] - 1e-9 for j in range(len(ch) - 1)))
        if b == "lossy":
            d1 = agg("D1:", b); g["k1_vs_incumbent_max_abs"] = float(max(abs(d1["k1"]["per_fold"][i] - inc_f[b][i]) for i in range(10)))
        g["pass"] = bool(g["m0_vs_incumbent_max_abs"] <= TOL and g["throughput_monotone_in_m"] and g.get("k1_vs_incumbent_max_abs", 0.0) <= TOL)
        gates[b] = g
    out = {"void": not all(gates[b]["pass"] for b in B), "gates": gates, "Y_cpu": Y, "incumbent_ens": {b: float(sum(inc_f[b])) for b in B}, "d0": d0, "table": {}, "time_s": time.time() - t0}
    if not out["void"]:
        for b in B:
            tab = {}
            for prefix in (("D1:",) if b == "lossy" else ()) + ("D2:",):
                a = agg(prefix, b)
                cands = {t: v for t, v in a.items() if t not in ("k1", "m0")}
                for t, v in a.items():
                    d = v["total"] - sum(inc_f[b]); pf = [v["per_fold"][i] - inc_f[b][i] for i in range(10)]
                    tab[prefix + t] = {"total": v["total"], "delta_vs_incumbent": float(d), "cycles_per_day": v["cycles_per_day"], "per_fold_delta": pf,
                                       "folds_positive": int(sum(x > 0 for x in pf)),
                                       "verdict": "控制" if t in ("k1", "m0") else ("無差異" if abs(d) < Y[b] else ("低於對照" if d < 0 else ("高於對照" if (d >= 2 * Y[b] and sum(x > 0 for x in pf) >= 7) else "值得補種子")))}
                nt, picks = nested({t: v["per_fold"] for t, v in cands.items()}, inc_f[b])
                tab[prefix + "nested"] = {"total": nt, "delta_vs_incumbent": float(nt - sum(inc_f[b])), "picks": picks}
            out["table"][b] = tab
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "d0.json").write_text(json.dumps(d0, indent=1)); (OUT / "table.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(gates, indent=1)); print("Y", Y)
    for b in B:
        print("==", b, "incumbent", round(sum(inc_f[b])))
        for n, v in d0[b].items():
            print(f"  D0 {n:8s} total {v['total']:9.0f} cycles/day {v['cycles_per_day']:.2f} one-fill gap {v['one_fill_gap']:8.0f}")
        for n, v in out["table"].get(b, {}).items():
            print(f"  {n:12s} d={v['delta_vs_incumbent']:+8.1f}", f"cycles {v['cycles_per_day']:.2f} ({v['folds_positive']}/10) {v['verdict']}" if "cycles_per_day" in v else v.get("picks"))


if __name__ == "__main__":
    main()
