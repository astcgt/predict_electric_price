"""Why do MSE-trained forecasts earn less than mean7? Rank/shape diagnostics on OOF predictions.
Preregistration: results/060_DIAGNOSTICS_PREREGISTRATION.md"""
import sys, json, glob
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bess.data import load_market, cv_folds
from bess.solvers import solve_lp

m = load_market(); P = m.trading_prices()
folds = cv_folds()
OUT = Path("results/06_diagnostics"); OUT.mkdir(parents=True, exist_ok=True)


def oof(name_glob):
    d = sorted(glob.glob(f"results/10_s1/{name_glob}"))[0]
    preds, days = [], []
    for i, (_, te) in enumerate(folds):
        preds.append(np.load(f"{d}/dev_fold_{i}_seed0_pred.npy")); days.append(te)
    return np.concatenate(preds), np.concatenate(days)


days_all = np.concatenate([te for _, te in folds])
truth = P[days_all]
mean7 = np.stack([m.obs(int(d), 0.0, 1)["past_realized_da_prices"].mean(1) for d in days_all])
cands = {"mean7": mean7}
for label, g in (("ridge_a100", "ridge_h1_a100_*"), ("ridge_resid_a1000", "ridge_resid_h1_a1000_*"),
                 ("tf_08", "tf_08_*"), ("mlp_10", "mlp_10_*"), ("nbeats_02", "nbeats_02_*")):
    try:
        pr, dd = oof(g); assert np.array_equal(dd, days_all); cands[label] = pr
    except Exception as e:
        print("skip", label, e)
oracle_day = np.array([solve_lp(t, 0.0)["revenue"] for t in truth])
res = {}
daily = {}
for name, pr in cands.items():
    rev = np.array([-(truth[i] * solve_lp(pr[i], 0.0)["actions"]).sum() for i in range(len(truth))])
    regret = oracle_day - rev
    rho = np.array([spearmanr(pr[i], truth[i]).correlation for i in range(len(truth))])
    top2 = np.array([len(set(np.argsort(pr[i])[-2:]) & set(np.argsort(truth[i])[-2:])) for i in range(len(truth))])
    bot2 = np.array([len(set(np.argsort(pr[i])[:2]) & set(np.argsort(truth[i])[:2])) for i in range(len(truth))])
    spread_ratio = (pr.max(1) - pr.min(1)) / (truth.max(1) - truth.min(1))
    mae = np.abs(pr - truth).mean(1)
    res[name] = {"revenue_myopic_s0": float(rev.sum()), "regret_total": float(regret.sum()),
                 "spearman_mean": float(np.nanmean(rho)), "top2_hits_mean": float(top2.mean()), "bot2_hits_mean": float(bot2.mean()),
                 "spread_ratio_median": float(np.median(spread_ratio)), "mae": float(mae.mean()),
                 "corr_regret_vs": {"mae": float(spearmanr(regret, mae).correlation), "spearman": float(spearmanr(regret, rho).correlation),
                                    "top2": float(spearmanr(regret, top2).correlation), "bot2": float(spearmanr(regret, bot2).correlation),
                                    "spread_ratio": float(spearmanr(regret, spread_ratio).correlation)}}
    print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[name].items() if k != "corr_regret_vs"}),
          "corr", {k: round(v, 2) for k, v in res[name]["corr_regret_vs"].items()}, flush=True)
    daily.setdefault(name, {})
    daily[name] = {"regret": regret.round(2).tolist(), "top2": top2.tolist(), "spearman": np.round(rho, 4).tolist(),
                   "spread_ratio": np.round(spread_ratio, 4).tolist(), "mae": np.round(mae, 3).tolist()}
res["oracle_myopic_s0_total"] = float(oracle_day.sum())
daily["oracle_day"] = oracle_day.round(2).tolist(); daily["days"] = days_all.tolist()
json.dump(daily, open(OUT / "daily.json", "w"))
json.dump(res, open(OUT / "diagnostics.json", "w"), indent=1)
