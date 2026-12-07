"""100 A5 affine price-level stress test for the phase-3 variants (prereg: R2 / R1 / T report the minimum gain over mean7 under
identity, x0.7, x1.5, +20, +50 applied to the whole price series; models see the transformed history). Same machinery as
scripts/95_a5_shipped.py (dev 10 folds, dev-fold checkpoints, seeds (0,1) ensemble).
Items: incumbent blend (control: must reproduce results/90a_generalization/a5_shipped.json under every transform), the incumbent with
its neural members swapped for the R2 price-augmentation-trained versions (results/100_robust/*__r2_aug), each base / R2 member alone,
and the R1 conformal box wrapper (alpha 0.5, kappa 0.25, symmetric and signed) on the incumbent's transformed out-of-fold forecasts
(identity control: must reproduce results/100_robust/table.json /ens totals). T is not stressed: no T variant with decision-time
information beat the control on dev (table 100_terminal). Writes results/100_robust/a5.json.
usage: python scripts/100_a5.py
"""
from __future__ import annotations
import dataclasses, glob, json, re, site, sys, time
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import bess.combo as C
from bess.battery import eta_of, project
from bess.cv import evaluate_forecaster
from bess.data import load_market, cv_folds
from bess.solvers import GridDP, solve_milp
from lib100 import B, rollout_custom
TRANSFORMS = {"identity": (1.0, 0.0), "x0.7": (0.7, 0.0), "x1.5": (1.5, 0.0), "+20": (1.0, 20.0), "+50": (1.0, 50.0)}
SEEDS = (0, 1)
R2 = {"90c_hpsearch/dfl_44": "100_robust/dfl_44__r2_aug", "90e_embed/e5fourier_dfl": "100_robust/e5fourier_dfl__r2_aug",
      "90e_embed/e1full_mse": "100_robust/e1full_mse__r2_aug"}
R1 = {"R1s:a0.5_k0.25": ("s", 0.5, 0.25), "R1q:a0.5_k0.25": ("q", 0.5, 0.25)}
OUT = ROOT / "results/100_robust/a5.json"


def rdir(src):
    exp, name = src.split("/", 1)
    hits = [p for p in glob.glob(str(ROOT / "results" / exp / f"{name}_*")) if re.search(rf"/{re.escape(name)}_[0-9a-f]{{8}}$", p)]
    assert len(hits) == 1, (src, hits)
    return hits[0]


def main():
    market = load_market(); folds = cv_folds()
    H = json.load(open(ROOT / "results/91_holdout2/holdout2.json"))["batteries"]
    E = json.load(open(ROOT / "results/91_holdout2/entrants.json"))["entrants"]
    mem = json.load(open(ROOT / "results/90h_combo/table.json"))["members"]
    picks = {b: H[b]["pick"] for b in B}; specs = {b: next(e for e in E[b] if e["name"] == picks[b])["spec"] for b in B}
    mean7_fn = lambda obs: np.stack([o["past_realized_da_prices"].mean(1) for o in obs])[:, None, :, None]
    days = np.concatenate([te for _, te in folds]); fold_of = np.concatenate([np.full(len(te), i) for i, (_, te) in enumerate(folds)])
    obs_all = [market.obs(int(d), 5.0, 0) for d in days]; row = {(o["month"], o["day"]): r for r, o in enumerate(obs_all)}
    srcs = sorted({mem[p["name"]][b] for b in B for p in specs[b]["parts"] if p["type"] == "member"})
    dp = {b: GridDP(eta_of(b), 0.0125) for b in B}
    res = {"picks": picks, "r2_swap": R2, "transforms": {}}
    for tname, (a, c) in TRANSFORMS.items():
        mk = dataclasses.replace(market, price=a * market.price + c); t0 = time.time()
        Y = np.stack([mk.price[int(d) + 7] for d in days])
        tot = {k: {b: 0.0 for b in B} for k in ("incumbent", "incumbent_r2", "mean7")}
        for s in srcs:
            tot[f"member:{s}"] = {b: 0.0 for b in B}
            if s in R2:
                tot[f"member:{R2[s]}"] = {b: 0.0 for b in B}
        P = {b: np.zeros((len(days), 24)) for b in B}                       # incumbent's transformed OOF forecasts (ens)
        for i, (tr, te) in enumerate(folds):
            fname = f"dev_fold_{i}"; rows = np.where(fold_of == i)[0]
            loaded = {}
            def fn_of(src):
                if src not in loaded:
                    loaded[src] = C.CachedForecast(C.load_forecast_fn(rdir(src), fname, SEEDS))
                return loaded[src]
            for variant, swap in (("incumbent", {}), ("incumbent_r2", R2)):
                fns = {}
                for b in B:
                    for part in specs[b]["parts"]:
                        if part["type"] == "member":
                            fns.setdefault(part["name"], {})[b] = fn_of(swap.get(mem[part["name"]][b], mem[part["name"]][b]))
                ctx = C.Context(fns, hist_days=2)
                for b in B:
                    kind, obj = C.build2(specs[b], ctx, b)
                    rec, pred = C.evaluate(kind, obj, mk, te, b)
                    tot[variant][b] += rec["total"]
                    if variant == "incumbent":
                        P[b][rows] = pred
            for s in srcs + [R2[s] for s in srcs if s in R2]:
                ev = evaluate_forecaster(fn_of(s), mk, te, B, 1, 0.0)
                for b in B:
                    tot[f"member:{s}"][b] += ev[b]["total_revenue"]
            for b in B:
                tot["mean7"][b] += evaluate_forecaster(mean7_fn, mk, te, (b,), 1, 0.0)[b]["total_revenue"]
        # R1 conformal box wrapper on the incumbent's transformed OOF forecasts (half-widths from the training folds' residuals)
        for vname, (kind, alpha, kappa) in R1.items():
            tot[vname] = {b: 0.0 for b in B}
            for b in B:
                eta = eta_of(b)
                for i, (tr, te) in enumerate(folds):
                    resid = (Y - P[b])[fold_of != i]
                    if kind == "s":
                        w = np.quantile(np.abs(resid), alpha, axis=0); lo, hi = -kappa * w, kappa * w
                    else:
                        lo, hi = kappa * np.quantile(resid, (1 - alpha) / 2, axis=0), kappa * np.quantile(resid, (1 + alpha) / 2, axis=0)
                    def day_fn(o, lo=lo, hi=hi):
                        p = P[b][row[(o["month"], o["day"])]]; s0 = float(o["initial_energy"])
                        sol = dp[b].solve(p + lo, s0, prices_charge=p + hi) if b == "lossless" else solve_milp(p + lo, s0, prices_charge=p + hi)
                        return project(np.asarray(sol["actions"][:24], dtype=float), s0, eta)
                    tot[vname][b] += rollout_custom(mk, te, b, day_fn)["total"]
        res["transforms"][tname] = {k: {b: round(v[b], 2) for b in B} for k, v in tot.items()}
        res["transforms"][tname]["minus_mean7"] = {k: {b: round(tot[k][b] - tot["mean7"][b]) for b in B} for k in tot if k != "mean7"}
        print(f"A5 {tname} ({time.time() - t0:.0f}s): " + "; ".join(f"{k} {tot[k]['lossless'] - tot['mean7']['lossless']:+.0f}/{tot[k]['lossy'] - tot['mean7']['lossy']:+.0f}"
              for k in tot if k != "mean7"), flush=True)
    # controls
    ref = json.load(open(ROOT / "results/90a_generalization/a5_shipped.json"))["transforms"]
    ctrl_inc = max(abs(res["transforms"][t]["incumbent"][b] - ref[t]["pick"][b]) for t in TRANSFORMS for b in B)
    T = json.load(open(ROOT / "results/100_robust/table.json"))["table"]
    ctrl_r1 = max(abs(res["transforms"]["identity"][v][b] - sum(x[b] for k, x in T[v]["folds"].items() if k.endswith("/ens"))) for v in R1 for b in B)
    # hard control: the incumbent must reproduce a5_shipped.json under every transform (same CPU re-inference path). The R1 identity
    # difference to the table is reported only: the table was built from stored GPU predictions, this script re-infers on CPU
    # (prereg amendment 2, item 7).
    res["controls"] = {"incumbent_vs_a5_shipped_max_abs_diff": round(ctrl_inc, 4), "r1_identity_vs_table_max_abs_diff_reported_only": round(ctrl_r1, 4),
                       "pass": bool(ctrl_inc <= 0.01)}
    res["min_over_transforms_minus_mean7"] = {k: {b: min(res["transforms"][t]["minus_mean7"][k][b] for t in TRANSFORMS) for b in B}
                                              for k in res["transforms"]["identity"]["minus_mean7"]}
    res["plus50_minus_mean7"] = {k: res["transforms"]["+50"]["minus_mean7"][k] for k in res["transforms"]["+50"]["minus_mean7"]}
    OUT.write_text(json.dumps(res, indent=1))
    print("controls", res["controls"]); print("min over transforms (minus mean7):", json.dumps(res["min_over_transforms_minus_mean7"]))


if __name__ == "__main__":
    main()
