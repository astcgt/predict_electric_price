"""110-C3 (descriptive): can 'high confidence -> more leverage' add anything? Share of the incumbent's /ens dev hours that already sit at the
power limit |p| = 2.5 MWh, share of idle hours, and daily energy throughput relative to one full cycle (5 MWh charged), over the 282 dev days.
usage: python scripts/110_c3_leverage.py -> results/110_conf/c3_leverage.json"""
from __future__ import annotations
import json, site, sys
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from lib100 import B, Blend
from bess.battery import eta_of, project, P_MAX, S_MAX
from bess.data import load_market, cv_folds
from bess.evaluator import run_rollout
from bess.solvers import solve_exact

mk = load_market(); folds = cv_folds(); bl = Blend(mk, folds); out = {}
for b in B:
    P = bl.pred(b, "ens"); eta = eta_of(b); acts = []
    for i, (_, te) in enumerate(folds):
        def f(**o):
            r = solve_exact(P[bl.row(o)], o["initial_energy"], b, terminal_value=0.0, time_limit=20.0)
            return project(r["actions"][:24], o["initial_energy"], eta)
        acts.append(run_rollout(f, mk, te, b)["actions"])
    A = np.concatenate(acts).reshape(-1, 24)
    at = np.isclose(np.abs(A), P_MAX, atol=1e-6); idle = np.abs(A) < 1e-6; mid = ~at & ~idle
    out[b] = {"n_days": int(len(A)), "share_hours_at_power_limit": round(float(at.mean()), 3), "share_hours_idle": round(float(idle.mean()), 3),
              "share_hours_partial": round(float(mid.mean()), 3), "mean_charge_mwh_per_day": round(float(np.clip(A, 0, None).sum(1).mean()), 2),
              "share_days_charge_ge_one_full_cycle": round(float((np.clip(A, 0, None).sum(1) >= S_MAX - 1e-6).mean()), 3),
              "note": "partial hours are mostly the hour that tops up / empties the 5 MWh store; more size is impossible inside P_MAX and S_MAX"}
(ROOT / "results/110_conf/c3_leverage.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
