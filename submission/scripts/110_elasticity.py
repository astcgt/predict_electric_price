"""110-E (descriptive, no candidate): how much does net load move the day-ahead price in the course data (2024, 366 days)?
(1) 2-GW binned price curve vs the net-load forecast; (2) within-day slope (day-demeaned price on day-demeaned net-load forecast) by month;
(3) local slope of the 7-day monotone PWL supply curve at today's forecast, by net-load level; (4) the battery's own price impact
under these slopes (2.5 MW). Writes results/110_supply/elasticity.json and report/figures/fig18_supply_curve.png.
usage: python scripts/110_elasticity.py"""
from __future__ import annotations
import json, site, sys
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from bess.data import load_market
from bess.supply import pwl_fit

mk = load_market(); N = 366
F = np.stack([mk.fc[d + 7] for d in range(N)]) / 1000.0; P = np.stack([mk.price[d + 7] for d in range(N)])   # GW, $/MWh
months = np.array([mk.obs(d, 5.0, 0)["month"] for d in range(N)])
out = {"n_days": N, "corr_price_forecast": float(np.corrcoef(F.ravel(), P.ravel())[0, 1])}
edges = np.arange(-10, 46, 2.0); idx = np.digitize(F.ravel(), edges)
out["binned"] = [{"lo_gw": float(edges[k - 1]), "n": int((idx == k).sum()), "median": float(np.median(P.ravel()[idx == k])),
                  "p10": float(np.percentile(P.ravel()[idx == k], 10)), "p90": float(np.percentile(P.ravel()[idx == k], 90))}
                 for k in np.unique(idx) if (idx == k).sum() >= 20 and 0 < k < len(edges)]
Fd = F - F.mean(1, keepdims=True); Pd = P - P.mean(1, keepdims=True)
out["within_day_slope_by_month"] = {}
for m in range(1, 13):
    s = months == m; x, y = Fd[s].ravel(), Pd[s].ravel(); b = float((x * y).sum() / (x * x).sum())
    out["within_day_slope_by_month"][m] = {"slope_usd_per_mwh_per_gw": round(b, 2), "r2": round(1 - float(((y - b * x) ** 2).sum() / (y * y).sum()), 2),
                                           "mean_price": round(float(P[s].mean()), 1), "mean_gw": round(float(F[s].mean()), 1)}
x, y = Fd.ravel(), Pd.ravel(); out["within_day_slope_all"] = round(float((x * y).sum() / (x * x).sum()), 2)
# local slope of the 7-day monotone PWL at today's forecast (finite difference +-0.5 GW), by level
lev, slo = [], []
for d in range(N):
    o = mk.obs(d, 5.0, 0); X = np.asarray(o["past_net_load_forecasts"]).ravel(); Y = np.asarray(o["past_realized_da_prices"]).ravel()
    m = pwl_fit(X, Y, np.ones_like(X))
    if m[0] != "pwl":
        continue
    from bess.supply import pwl_eval
    xt = F[d] * 1000.0
    s = (pwl_eval(m, xt + 500) - pwl_eval(m, xt - 500))
    lev.append(F[d]); slo.append(s)
lev, slo = np.concatenate(lev), np.concatenate(slo)
e2 = np.arange(-8, 44, 4.0); k2 = np.digitize(lev, e2)
out["local_slope_by_level"] = [{"lo_gw": float(e2[k - 1]), "n": int((k2 == k).sum()), "median_slope": round(float(np.median(slo[k2 == k])), 2),
                                "p90_slope": round(float(np.percentile(slo[k2 == k], 90)), 2)} for k in np.unique(k2) if 0 < k < len(e2) and (k2 == k).sum() >= 20]
bat = 2.5 / 1000.0
out["battery_price_impact_usd_per_mwh"] = {"at_median_within_day_slope": round(out["within_day_slope_all"] * bat, 4),
                                          "at_p99_local_slope": round(float(np.percentile(slo, 99)) * bat, 4),
                                          "note": "2.5 MW = 0.0025 GW; the course evaluator settles at the given prices, so the battery is a price-taker by construction"}
(ROOT / "results/110_supply").mkdir(parents=True, exist_ok=True)
(ROOT / "results/110_supply/elasticity.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("corr_price_forecast", "within_day_slope_all", "battery_price_impact_usd_per_mwh", "local_slope_by_level")}, indent=0))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].scatter(F.ravel(), P.ravel(), s=2, alpha=0.15, color="#4a6fa5", label="hourly (forecast GW, price)")
c = np.array([[r["lo_gw"] + 1, r["median"], r["p10"], r["p90"]] for r in out["binned"]])
ax[0].plot(c[:, 0], c[:, 1], color="#c0392b", lw=2, label="median per 2 GW bin"); ax[0].fill_between(c[:, 0], c[:, 2], c[:, 3], color="#c0392b", alpha=0.15, label="10-90 %")
ax[0].set_ylim(-80, 250); ax[0].set_xlabel("day-ahead net-load forecast (GW)"); ax[0].set_ylabel("day-ahead price ($/MWh)"); ax[0].legend(fontsize=8); ax[0].set_title("Price vs net load (2024)")
mm = out["within_day_slope_by_month"]
ax[1].bar(range(1, 13), [mm[m]["slope_usd_per_mwh_per_gw"] for m in range(1, 13)], color="#4a6fa5")
for m in range(1, 13):
    ax[1].text(m, mm[m]["slope_usd_per_mwh_per_gw"] + 0.05, f"R²{mm[m]['r2']:.2f}", ha="center", fontsize=7)
ax[1].set_xlabel("month"); ax[1].set_ylabel("$/MWh per GW"); ax[1].set_title("Within-day slope of price on net load")
fig.tight_layout(); fig.savefig(ROOT / "report/figures/fig18_supply_curve.png", dpi=130); print("fig saved")
