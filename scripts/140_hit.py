"""140-C0 / C1 (prereg results/140_CHAIN_PE_CYCLES_PREREGISTRATION.md), CPU.
C0: structure of the incumbent's charge-side overpayment (regret component of scripts/130_diag.py): per-hour overpay_h = p_h x
(charge_blend_h - charge_oracle_h) against the same-start-SoC daily oracle; shares of the top 10% / 20% days, share from hours with
negative realized prices, Spearman with regret. Both batteries (lossy is the charge-dominated one).
C1: dfl_44 has three stored dev seeds (results/90c_hpsearch): 10-fold rollout of the 2-seed ensemble (0,1) against the 3-seed ensemble
(0,1,2); the 3-seed total must reproduce the stored summary /ens fold totals (<= TOL). Condition for C3 (extra seeds on GPU):
ens3 - ens2 >= C3_MIN in either battery. Writes results/140_hit/{c0.json,c1.json}.   usage: python scripts/140_hit.py
"""
from __future__ import annotations
import glob, json, re, site, sys, time
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from lib100 import B, Blend
from bess.battery import S_MAX, eta_of, project
from bess.data import cv_folds, load_market
from bess.evaluator import run_rollout
from bess.solvers import solve_exact
OUT = ROOT / "results/140_hit"; TOL = 0.01; C3_MIN = 50.0


def blend_rollout(market, blend, b, P):
    """Consecutive-day rollouts of a (282,24) forecast over the 10 folds -> per-day actions, start SoC, revenue (blend row order)."""
    eta = eta_of(b); acts, s0s, rev = {}, {}, {}
    for fi, (_, te) in enumerate(blend.oof.folds):
        def sched(**o):
            a = solve_exact(P[blend.row(o)], o["initial_energy"], b)["actions"]; return project(a, o["initial_energy"], eta)
        r = run_rollout(sched, market, te, b)
        for n_, d in enumerate(te):
            row = blend.row(market.obs(int(d), 5.0, 0))
            s0s[row] = 5.0 if n_ == 0 else float(np.clip(r["energies"][n_ - 1][-1], 0.0, S_MAX))
            acts[row] = r["actions"][n_]; rev[row] = float(r["daily_revenue"][n_])
    n = len(blend.days)
    return np.stack([acts[r] for r in range(n)]), np.array([s0s[r] for r in range(n)]), np.array([rev[r] for r in range(n)])


def main():
    t0 = time.time(); market = load_market(); folds = cv_folds(); blend = Blend(market, folds); pr = blend.Y
    c0 = {}
    for b in B:
        eta = eta_of(b); P = blend.pred(b, "ens")
        acts, s0s, rev = blend_rollout(market, blend, b, P)
        orc = np.stack([project(solve_exact(pr[r], s0s[r], b)["actions"], s0s[r], eta) for r in range(len(pr))])
        orev = -(pr * orc).sum(1); regret = orev - rev
        over_h = pr * (np.maximum(acts, 0) - np.maximum(orc, 0))                       # per-hour charge-side overpay
        over = over_h.sum(1); pos = np.maximum(over, 0)
        srt = np.sort(over)[::-1]; n = len(over)
        c0[b] = {"charge_side_overpay_total": float(over.sum()), "regret_total": float(regret.sum()),
                 "share_top10pct_days_of_positive": float(srt[:n // 10].sum() / pos.sum()), "share_top20pct_days_of_positive": float(srt[:n // 5].sum() / pos.sum()),
                 "days_positive": int((over > 0).sum()), "days_negative": int((over < 0).sum()),
                 "share_from_negative_price_hours": float(over_h[pr < 0].sum() / over.sum()) if over.sum() else None,
                 "negative_price_hours": int((pr < 0).sum()), "blend_charge_mwh_in_negative_hours": float(np.maximum(acts, 0)[pr < 0].sum()),
                 "oracle_charge_mwh_in_negative_hours": float(np.maximum(orc, 0)[pr < 0].sum()),
                 "spearman_overpay_vs_regret": float(spearmanr(over, regret).correlation),
                 "negative_hour_forecast": {"true_negative_hours": int((pr < 0).sum()), "predicted_negative_hours": int((P < 0).sum()),
                                            "recall": float(((P < 0) & (pr < 0)).sum() / max((pr < 0).sum(), 1)), "precision": float(((P < 0) & (pr < 0)).sum() / max((P < 0).sum(), 1)),
                                            "mae_on_negative_hours": float(np.abs(P - pr)[pr < 0].mean()), "mae_on_other_hours": float(np.abs(P - pr)[pr >= 0].mean()),
                                            "mean_bias_on_negative_hours": float((P - pr)[pr < 0].mean()),
                                            "blend_charge_share_of_negative_hours": float((np.maximum(acts, 0)[pr < 0] > 1e-6).mean()),
                                            "oracle_charge_share_of_negative_hours": float((np.maximum(orc, 0)[pr < 0] > 1e-6).mean())},
                 "mean_charge_price_blend": float((pr * np.maximum(acts, 0)).sum() / np.maximum(acts, 0).sum()),
                 "mean_charge_price_oracle": float((pr * np.maximum(orc, 0)).sum() / np.maximum(orc, 0).sum()),
                 "top10_days": [{"row": int(i), "month": int(blend.obs[i]["month"]), "day": int(blend.obs[i]["day"]), "overpay": round(float(over[i]), 1), "regret": round(float(regret[i]), 1)} for i in np.argsort(-over)[:10]]}
        print("C0", b, json.dumps({k: v for k, v in c0[b].items() if k != "top10_days"}, indent=0)[:900], flush=True)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "c0.json").write_text(json.dumps(c0, indent=1))
    # ---- C1: dfl_44 2-seed vs 3-seed ensemble
    d = [p for p in glob.glob(str(ROOT / "results/90c_hpsearch/dfl_44_*")) if re.search(r"/dfl_44_[0-9a-f]{8}$", p)]
    assert len(d) == 1; d = Path(d[0]); summ = json.load(open(d / "summary.json"))
    preds = {s: np.concatenate([np.load(d / f"dev_fold_{i}_seed{s}_pred.npy") for i in range(10)]) for s in (0, 1, 2)}
    P2 = (preds[0] + preds[1]) / 2; P3 = (preds[0] + preds[1] + preds[2]) / 3
    c1 = {"stored_dir": str(d.relative_to(ROOT))}
    for b in B:
        eta = eta_of(b); tot = {}
        for tag, P in (("ens2", P2), ("ens3", P3)):
            per = []
            for fi, (_, te) in enumerate(folds):
                def sched(**o):
                    a = solve_exact(P[blend.row(o)], o["initial_energy"], b)["actions"]; return project(a, o["initial_energy"], eta)
                per.append(float(run_rollout(sched, market, te, b)["total_revenue"]))
            tot[tag] = per
        # the stored /ens of dfl_44 was written when only seeds 0 and 1 existed (the Runner keeps an existing ens json), so the
        # reproduction gate is ens2 == stored /ens; ens3 is new information
        g = float(max(abs(tot["ens2"][i] - summ["folds"][f"dev_fold_{i}/ens"][b]) for i in range(10)))
        pf = [tot["ens3"][i] - tot["ens2"][i] for i in range(10)]
        c1[b] = {"ens2_total": float(sum(tot["ens2"])), "ens3_total": float(sum(tot["ens3"])), "ens3_minus_ens2": float(sum(pf)), "per_fold": pf,
                 "folds_positive": int(sum(x > 0 for x in pf)), "gate_ens2_vs_stored_ens_max_abs": g, "gate_pass": g <= TOL,
                 "note": "stored /ens = seeds (0,1); the third seed was added later without recomputing the ensemble"}
    c1["C3_condition_met"] = bool(all(c1[b]["gate_pass"] for b in B) and any(c1[b]["ens3_minus_ens2"] >= C3_MIN for b in B))
    (OUT / "c1.json").write_text(json.dumps(c1, indent=1))
    print("C1", json.dumps({b: {k: v for k, v in c1[b].items() if k != "per_fold"} for b in B}, indent=1), "C3:", c1["C3_condition_met"], f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
