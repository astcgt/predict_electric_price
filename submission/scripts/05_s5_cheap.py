"""S5 cheap parts (CPU): terminal-value sweep on mean7 and online bias correction of mean7.
Preregistration: results/050_S5_MPC_ONLINE_PREREGISTRATION.md"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bess.data import load_market, split, cv_folds
from bess.evaluator import run_rollout, append_ledger
from bess.cv import pto_scheduler
from bess.online import BiasCorrected

m = load_market(); sp = split()
OUT = Path("results/05_s5_cheap"); OUT.mkdir(parents=True, exist_ok=True)
mean7 = lambda obs: np.stack([o["past_realized_da_prices"].mean(1) for o in obs])[:, None, :, None]
segs = {f"dev_fold_{i}": te for i, (_, te) in enumerate(cv_folds())}
res = {}
for b in ("lossless", "lossy"):
    for v in (0, 5, 10, 15, 20, 30, 40):
        tot = sum(run_rollout(pto_scheduler(mean7, b, 1, float(v)), m, d, b)["total_revenue"] for d in segs.values())
        res[f"mean7_tv{v}|{b}"] = tot
        append_ledger({"exp": "05_s5", "strategy": f"mean7_tv{v}", "config": "none", "seed": 0, "segment": "dev_all", "battery": b, "total_revenue": tot})
        print(b, "terminal value", v, round(tot), flush=True)
    for sh in (0.25, 0.5, 1.0):
        fc = BiasCorrected(mean7, hist_days=1, shrink=sh)
        tot = sum(run_rollout(pto_scheduler(fc, b), m, d, b)["total_revenue"] for d in segs.values())
        res[f"mean7_bias{sh}|{b}"] = tot
        append_ledger({"exp": "05_s5", "strategy": f"mean7_bias{sh}", "config": "none", "seed": 0, "segment": "dev_all", "battery": b, "total_revenue": tot})
        print(b, "bias shrink", sh, round(tot), flush=True)
json.dump(res, open(OUT / "cheap.json", "w"), indent=1)
