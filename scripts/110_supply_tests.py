"""110 gate G3 and implementation checks for bess/supply.py: PAVA equals sklearn isotonic; the supply forecasts read only the nine legal
inputs (changing today's realized price and net load leaves them unchanged); monotone PWL has non-negative slopes.
usage: python scripts/110_supply_tests.py  -> results/110_supply/tests.json"""
from __future__ import annotations
import json, site, sys
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from sklearn.isotonic import IsotonicRegression
from bess.data import load_market
from bess.supply import VARIANTS, pava, pwl_fit, supply_forecast

mk = load_market(); rng = np.random.default_rng(0); out = {}
# 1. PAVA == sklearn (weighted, with ties)
mx = 0.0
for t in range(200):
    x = np.round(rng.normal(size=60), 1); y = x ** 3 + rng.normal(size=60); w = rng.uniform(0.2, 2, 60)
    kx, ky = pava(x, y, w); q = np.linspace(-3, 3, 41)
    ir = IsotonicRegression(out_of_bounds="clip").fit(x, y, sample_weight=w)
    mx = max(mx, float(np.abs(np.interp(q, kx, ky) - ir.predict(q)).max()))
out["pava_vs_sklearn_maxdiff"] = mx
# 2. legality: perturb today's realized price and net load -> forecasts unchanged
viol = 0
for i in range(0, 366, 7):
    o = mk.obs(i, 5.0, 0); k = i + 7
    saved = (mk.price[k].copy(), mk.load[k].copy())
    base = {n: supply_forecast(o, **kw) for n, kw in VARIANTS.items()}
    mk.price[k] += 1000.0; mk.load[k] += 5000.0
    o2 = mk.obs(i, 5.0, 0)
    viol += sum(int(not np.allclose(base[n], supply_forecast(o2, **kw))) for n, kw in VARIANTS.items())
    mk.price[k], mk.load[k] = saved
out["legality_violations"] = viol
# 3. PWL slopes >= 0, iso monotone
neg = 0
for i in range(0, 366, 5):
    o = mk.obs(i, 5.0, 0)
    m = pwl_fit(np.asarray(o["past_net_load_forecasts"]).ravel(), np.asarray(o["past_realized_da_prices"]).ravel(), np.ones(168))
    neg += int(m[0] == "pwl" and (m[2][1:] < -1e-9).any())
out["pwl_negative_slopes"] = neg
out["pass"] = bool(mx < 1e-8 and viol == 0 and neg == 0)
(ROOT / "results/110_supply/tests.json").write_text(json.dumps(out, indent=1)); print(out)
