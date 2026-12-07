"""090-B: how reachable is 99% of perfect foresight on dev, given the forecast errors we actually have?
B1 residual scaling: price_hat(k) = p + k*(oof - p) for k in 0..1 (tf_03 and tl_spo_a0 dev ensembles) -> revenue/oracle curve, k*
B2 iid Gaussian noise on the true prices, sigma in $/MWh -> revenue/oracle, sigma*
B3 per-day decomposition of the oracle - tl_spo gap (share carried by the worst 5/10/20 % of days)
B4 top-2 / bottom-2 hour hit rates of the forecasts
Writes results/90b_ceiling/ceiling.json.  usage: python scripts/90b_ceiling.py [--quick]
"""
from __future__ import annotations
import argparse, glob, json, sys, site, time
from pathlib import Path
import numpy as np
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bess.data import load_market, cv_folds
from bess.cv import evaluate_forecaster
OUT = ROOT / "results/90b_ceiling"; OUT.mkdir(parents=True, exist_ok=True)
SRC = {"tf03": "results/10_s1/tf_03_*", "tlspo": "results/21_s2b/tl_spo_a0_*"}
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]
B = ("lossless", "lossy")


def oof(src):
    d = [p for p in glob.glob(str(ROOT / src)) if Path(p).is_dir()]
    assert len(d) == 1, d
    out = {}
    for i in range(10):
        preds = [np.load(f"{d[0]}/dev_fold_{i}_seed{s}_pred.npy") for s in (0, 1)]
        out[i] = np.mean(preds, 0)                     # (n_days, 24) ens forecast of the test fold
    return out


def fixed_fc(P, test_days, market):
    lookup = {int(d): i for i, d in enumerate(test_days)}
    def day_of(o):
        k = np.where((market.month == o["month"]) & (market.dom == o["day"]))[0]
        return int([i for i in k if i >= 7][0]) - 7
    return lambda obs: np.stack([P[lookup[day_of(o)]] for o in obs])[:, None, :, None]


def rev(P_by_fold, market, folds, batteries=B):
    tot = {b: 0.0 for b in batteries}; daily = {b: [] for b in batteries}
    for i, (tr, te) in enumerate(folds):
        ev = evaluate_forecaster(fixed_fc(P_by_fold[i], te, market), market, te, batteries, 1, 0.0)
        for b in batteries:
            tot[b] += ev[b]["total_revenue"]; daily[b].append(ev[b]["daily_revenue"])
    return tot, {b: np.concatenate(v) for b, v in daily.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    market = load_market(); folds = cv_folds()
    truth = {i: np.stack([market.price[int(d) + 7] for d in te]) for i, (tr, te) in enumerate(folds)}
    oracle = {b: sum(HEAD[f"{b}|dev_fold_{i}"]["oracle_full"] for i in range(10)) for b in B}
    mean7 = {b: sum(HEAD[f"{b}|dev_fold_{i}"]["mean7"] for i in range(10)) for b in B}
    res = {"oracle_dev": oracle, "mean7_dev": mean7, "B1": {}, "B2": {}, "B3": {}, "B4": {}}
    ks = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] if not a.quick else [0.0, 0.5, 1.0]
    t0 = time.time()
    daily_at_k1 = {}
    for name, src in SRC.items():
        P = oof(src)
        curve = {}
        for k in ks:
            Pk = {i: truth[i] + k * (P[i] - truth[i]) for i in P}
            tot, daily = rev(Pk, market, folds)
            curve[str(k)] = {b: {"total": round(tot[b]), "pct_oracle": round(100 * tot[b] / oracle[b], 3)} for b in B}
            if k == 1.0:
                daily_at_k1[name] = daily
            print(f"B1 {name} k={k}: " + " ".join(f"{b} {tot[b]:,.0f} ({100*tot[b]/oracle[b]:.2f}%)" for b in B) + f"  [{time.time()-t0:.0f}s]", flush=True)
        # k* for 99 % by linear interpolation on the curve
        kstar = {}
        for b in B:
            xs = [float(k) for k in curve]; ys = [curve[k][b]["pct_oracle"] for k in curve]
            kstar[b] = None
            for j in range(1, len(xs)):
                if ys[j - 1] >= 99.0 >= ys[j]:
                    kstar[b] = round(xs[j - 1] + (ys[j - 1] - 99.0) / (ys[j - 1] - ys[j]) * (xs[j] - xs[j - 1]), 3); break
        res["B1"][name] = {"curve": curve, "k_star_99pct": kstar, "k_star_98pct": None}
        for b in B:
            xs = [float(k) for k in curve]; ys = [curve[k][b]["pct_oracle"] for k in curve]
            for j in range(1, len(xs)):
                if ys[j - 1] >= 98.0 >= ys[j]:
                    res["B1"][name]["k_star_98pct"] = res["B1"][name].get("k_star_98pct") or {}
                    res["B1"][name]["k_star_98pct"][b] = round(xs[j - 1] + (ys[j - 1] - 98.0) / (ys[j - 1] - ys[j]) * (xs[j] - xs[j - 1]), 3); break
        # B4 hit rates (ens forecast vs truth): top-2 and bottom-2 hours
        hit_top, hit_bot, n = 0, 0, 0
        for i in P:
            for d in range(len(P[i])):
                ft, tt = set(np.argsort(P[i][d])[-2:]), set(np.argsort(truth[i][d])[-2:])
                fb, tb = set(np.argsort(P[i][d])[:2]), set(np.argsort(truth[i][d])[:2])
                hit_top += len(ft & tt); hit_bot += len(fb & tb); n += 2
        mae = float(np.mean([np.abs(P[i] - truth[i]).mean() for i in P]))
        res["B4"][name] = {"top2_hit_rate": round(hit_top / n, 4), "bottom2_hit_rate": round(hit_bot / n, 4), "mae": round(mae, 3)}
    # B2 iid noise
    sig = [1, 2, 3, 5, 8, 12] if not a.quick else [3]
    rng = np.random.default_rng(0)
    for s in sig:
        tots = {b: [] for b in B}
        for rep in range(2 if not a.quick else 1):
            Pn = {i: truth[i] + s * rng.standard_normal(truth[i].shape) for i in truth}
            tot, _ = rev(Pn, market, folds)
            for b in B:
                tots[b].append(tot[b])
        res["B2"][str(s)] = {b: {"total": round(float(np.mean(tots[b]))), "pct_oracle": round(100 * float(np.mean(tots[b])) / oracle[b], 3)} for b in B}
        print(f"B2 sigma={s}: " + " ".join(f"{b} {np.mean(tots[b]):,.0f} ({100*np.mean(tots[b])/oracle[b]:.2f}%)" for b in B), flush=True)
    sstar = {}
    for b in B:
        xs = [float(s) for s in res["B2"]]; ys = [res["B2"][s][b]["pct_oracle"] for s in res["B2"]]
        sstar[b] = None
        for j in range(1, len(xs)):
            if ys[j - 1] >= 99.0 >= ys[j]:
                sstar[b] = round(xs[j - 1] + (ys[j - 1] - 99.0) / (ys[j - 1] - ys[j]) * (xs[j] - xs[j - 1]), 2); break
    res["B2"]["sigma_star_99pct"] = sstar
    # B3 per-day decomposition of the oracle gap for tl_spo (k=1 daily revenue vs per-day oracle revenue)
    # per-day oracle: solve the full-block oracle is not per-day separable; use the per-fold oracle_full totals and the
    # per-day 24h oracle (lookahead_1) from headroom is not stored per day -> compute daily 24h oracle here (s0 carried from oracle rollout)
    from bess.solvers import solve_exact
    for b in B:
        gaps = []
        d_rev = daily_at_k1["tlspo"][b]
        idx = 0
        for i, (tr, te) in enumerate(folds):
            s = 5.0
            for d in te:
                p = market.price[int(d) + 7]
                r = solve_exact(p, s, b, time_limit=20)
                a_ = r["actions"]; s = float(np.clip(r["energies"][-1], 0, 5.0)) if "energies" in r else float(np.clip(s + (a_ * (0.95 if b == "lossy" else 1.0)).sum(), 0, 5.0))
                gaps.append(float(-(p * a_).sum()) - d_rev[idx]); idx += 1
        g = np.sort(np.array(gaps))[::-1]; tot = g.sum()
        res["B3"][b] = {"n_days": len(g), "gap_total_vs_daily24h_oracle": round(float(tot)),
                        "share_worst_5pct": round(float(g[:max(1, len(g) // 20)].sum() / tot), 3),
                        "share_worst_10pct": round(float(g[:len(g) // 10].sum() / tot), 3),
                        "share_worst_20pct": round(float(g[:len(g) // 5].sum() / tot), 3),
                        "median_daily_gap": round(float(np.median(g)), 1), "max_daily_gap": round(float(g[0]), 1)}
    (OUT / "ceiling.json").write_text(json.dumps(res, indent=1))
    (OUT / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(json.dumps({k: v for k, v in res.items() if k in ("B3", "B4")}, indent=1))
    print("k*:", {n: res["B1"][n]["k_star_99pct"] for n in SRC}, "sigma*:", sstar)


if __name__ == "__main__":
    main()
