"""050 S5(c): online recalibration of the S1 winner (10_s1/tf_03) on the dev folds.

Variants (preregistered in 050): BiasCorrected(shrink in {0.25, 0.5, 1.0}) [stateless, rebuilt from the 9 inputs]
and OnlineFineTune(lr 1e-4, 5 steps/day) [stateful replay buffer], each applied to the 2-seed ensemble of the
fold's tf_03 checkpoints; 'base' re-evaluates the plain ensemble (must reproduce the 10_s1 ens numbers).
A fresh stateful object is created per fold x battery so no state leaks between rollouts.
CPU only. Preregistration: results/050_S5_MPC_ONLINE_PREREGISTRATION.md (part c). Output: results/51_s5_online/online.json
"""
from __future__ import annotations
import glob, json, site, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.append(site.getusersitepackages())
import numpy as np, torch
torch.set_num_threads(4)
from bess.data import load_market, cv_folds
from bess.models import build_model
from bess.train import ForecastEnsemble, predict_obs
from bess.online import BiasCorrected, OnlineFineTune
from bess.cv import evaluate_forecaster

SRC = glob.glob(str(ROOT / "results/10_s1/tf_03_*/ckpt"))[0]
SEEDS = (0, 1)
OUT = ROOT / "results/51_s5_online"; OUT.mkdir(exist_ok=True)

def main():
    market = load_market()
    res = json.load(open(OUT / "online.json")) if (OUT / "online.json").exists() else {}


    def members(fname):
        out = []
        for s in SEEDS:
            ck = torch.load(f"{SRC}/{fname}_seed{s}.pt.final", map_location="cpu", weights_only=False)
            m = build_model(ck["cfg"]); m.load_state_dict(ck["state"]); m.eval()
            out.append((m, ck["norm"], ck["cfg"]))
        return out


    def variants(mem):
        ens = ForecastEnsemble(mem)
        k = mem[0][2]["hist_days"]
        v = {"base": lambda: ens}
        for s in (0.25, 0.5, 1.0):
            v[f"bias{s}"] = (lambda s=s: BiasCorrected(ens, k, shrink=s))
        v["finetune"] = lambda: FineTuneEnsemble(mem)
        return v


    class FineTuneEnsemble:
        """One OnlineFineTune per seed member. A single-observation call is the stateful daily path (buffer update +
        predict); a batched call (used by evaluate_forecaster for the MAE pass) is pure: predict with the current
        weights and touch no state, so it cannot leak future prices into the rollout."""
        def __init__(self, mem):
            self.fts = [OnlineFineTune(m, n, c, lr=1e-4, steps=5) for m, n, c in mem]

        def __call__(self, obs_list):
            if len(obs_list) == 1:
                return np.mean([f(obs_list) for f in self.fts], 0)
            return np.mean([predict_obs(f.model, f.norm, f.cfg, obs_list, "cpu") for f in self.fts], 0)


    for i, (train_days, test_days, *_) in enumerate(cv_folds()):
        fname = f"dev_fold_{i}"
        mem = members(fname)
        for name, make in variants(mem).items():
            for b in ("lossless", "lossy"):
                key = f"{name}|{b}|{fname}"
                if key in res:
                    continue
                t0 = time.time()
                ev = evaluate_forecaster(make(), market, test_days, (b,), 1, 0.0)
                res[key] = {"total": ev[b]["total_revenue"], "daily": ev[b]["daily_revenue"].tolist(), "mae": ev["mae"], "n_days": int(len(test_days))}
                (OUT / "online.json").write_text(json.dumps(res))
                print(f"{key}: ${ev[b]['total_revenue']:.0f} mae={ev['mae']:.2f} ({time.time()-t0:.0f}s)", flush=True)

    tot = {}
    for key, r in res.items():
        name, b, _ = key.split("|")
        tot.setdefault(f"{name}|{b}", 0.0); tot[f"{name}|{b}"] += r["total"]
    json.dump({"per_fold": res, "totals": tot}, open(OUT / "online.json", "w"), indent=0)
    print(json.dumps(tot, indent=1))
    Path(OUT / "DONE").touch()



if __name__ == "__main__":
    main()
