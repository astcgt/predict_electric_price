"""110-M descriptive diagnostic: why can a supply-curve member have lower MAE than mean7 but earn less? Per member over the 282 dev days:
MAE, within-day rank correlation with the truth (Spearman per day, averaged), peak/trough-hour hit rates, share of tied hours, and the
within-day spread (max-min) of the forecast vs the truth. Also the share of days whose net-load forecast leaves the revealed range (s4 > 0).
usage: python scripts/110_m_diag.py -> results/110_supply/m_diag.json"""
from __future__ import annotations
import json, site, sys
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from lib100 import Blend
from bess.data import load_market, cv_folds
from bess.supply import VARIANTS, supply_forecast, extrapolation_gw

mk = load_market(); bl = Blend(mk, cv_folds()); Y = bl.Y
cands = {"mean7": bl.oof.anch["mean7"], "daytype": bl.oof.anch["daytype"], "incumbent_lossless": bl.pred("lossless", "ens"),
         **{n: np.stack([supply_forecast(o, **kw) for o in bl.obs]) for n, kw in VARIANTS.items()}}
out = {}
for n, P in cands.items():
    rho = np.nanmean([spearmanr(P[d], Y[d]).correlation for d in range(len(Y))])
    ties = np.mean([1 - len(np.unique(np.round(P[d], 6))) / 24 for d in range(len(Y))])
    out[n] = {"mae": round(float(np.abs(P - Y).mean()), 2), "within_day_spearman": round(float(rho), 3),
              "peak_hour_hit": round(float(np.mean(P.argmax(1) == Y.argmax(1))), 3), "trough_hour_hit": round(float(np.mean(P.argmin(1) == Y.argmin(1))), 3),
              "share_tied_hours": round(float(ties), 3), "mean_spread_forecast": round(float((P.max(1) - P.min(1)).mean()), 1),
              "mean_spread_truth": round(float((Y.max(1) - Y.min(1)).mean()), 1)}
s4 = np.array([extrapolation_gw(o) for o in bl.obs])
out["_s4"] = {"share_days_s4_pos": round(float((s4 > 0).mean()), 3), "p67": float(np.percentile(s4, 67))}
(ROOT / "results/110_supply/m_diag.json").write_text(json.dumps(out, indent=1))
for n, v in out.items():
    print(f"{n:<20}", v)
