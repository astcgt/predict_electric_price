"""110-M: merit-order ("supply curve") price forecasts fitted each day on the revealed 7 days only.

The day-ahead price is set by the marginal unit of the bid stack, so within a few days the price is close to a monotone function of
net load (load minus wind and solar); the function shifts with fuel prices and hydro conditions. Each day we fit
price = g(net-load forecast) on the 24 x 7 = 168 revealed (forecast, price) pairs and evaluate g at today's net-load forecast.
The forecast (not the realized net load) is the regressor because today's input is a forecast.

fit  = "iso": weighted isotonic regression (pool-adjacent-violators), linear interpolation between pooled points, flat outside;
       "pwl": monotone piecewise-linear with knots at the 0/25/50/75/100 % quantiles of x (segment slopes >= 0), linear outside.
hres = add the (weighted) mean residual of each hour over the 7 days (the part of the hourly profile net load does not explain).
hl   = recency half-life in days for the sample weights (None = uniform).
Inputs: only the observation dict of the nine legal inputs (works for reconstructed days with fewer than 7 history columns).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear


def pava(x, y, w):
    """Weighted isotonic (non-decreasing) fit. Returns (knots_x, knots_y) for np.interp (flat extrapolation)."""
    o = np.argsort(x, kind="mergesort"); x, y, w = x[o], y[o], w[o]
    # merge ties in x first (weighted mean), so the step function is well defined
    ux, inv = np.unique(x, return_inverse=True)
    sw = np.bincount(inv, w); sy = np.bincount(inv, w * y)
    vals, wts, cnt = [], [], []
    for v, ww in zip(sy / sw, sw):
        vals.append(v); wts.append(ww); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnt.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2)); wts.append(w1 + w2); cnt.append(c1 + c2)
    fy = np.repeat(vals, cnt)
    return ux, fy


def _pwl_basis(x, k):
    """Columns: 1, then one increment per segment; first segment extends linearly below k0, last above k_end."""
    cols = [np.ones_like(x)]
    n = len(k) - 1
    for j in range(n):
        lo, hi = k[j], k[j + 1]
        z = x - lo
        if j > 0:
            z = np.maximum(z, 0.0)
        if j < n - 1:
            z = np.minimum(z, hi - lo)
        cols.append(z)
    return np.stack(cols, 1)


def pwl_fit(x, y, w, q=(0, 25, 50, 75, 100)):
    k = np.unique(np.percentile(x, q))
    if len(k) < 2:
        return ("const", float(np.average(y, weights=w)))
    A = _pwl_basis(x, k); sw = np.sqrt(w)
    lb = np.r_[-np.inf, np.zeros(len(k) - 1)]
    r = lsq_linear(A * sw[:, None], y * sw, bounds=(lb, np.full(len(lb), np.inf)), method="bvls")
    return ("pwl", k, r.x)


def pwl_eval(model, x):
    if model[0] == "const":
        return np.full_like(np.asarray(x, float), model[1])
    _, k, c = model
    return _pwl_basis(np.asarray(x, float), k) @ c


def supply_forecast(o, fit="iso", hres=False, hl=None):
    """(24,) $/MWh forecast for today from one observation dict."""
    X = np.asarray(o["past_net_load_forecasts"], dtype=float)          # (24, n) col 0 = yesterday
    Y = np.asarray(o["past_realized_da_prices"], dtype=float)
    n = X.shape[1]
    wd = np.ones(n) if hl is None else 0.5 ** (np.arange(n) / float(hl))
    W = np.broadcast_to(wd, X.shape)
    x, y, w = X.ravel(), Y.ravel(), W.ravel()
    xt = np.asarray(o["net_load_forecast"], dtype=float).reshape(24)
    if fit == "iso":
        kx, ky = pava(x, y, w)
        g = lambda v: np.interp(v, kx, ky)
    elif fit == "pwl":
        m = pwl_fit(x, y, w)
        g = lambda v: pwl_eval(m, v)
    else:
        raise ValueError(fit)
    p = g(xt)
    if hres:
        R = Y - g(X.ravel()).reshape(X.shape)                            # (24, n) residual per hour and day
        p = p + (R * wd).sum(1) / wd.sum()
    return p


VARIANTS = {f"sc_{fit}{'_h' if h else ''}{'_r2' if hl else ''}": dict(fit=fit, hres=h, hl=hl)
            for fit in ("iso", "pwl") for h in (False, True) for hl in (None, 2.0)}


def supply_fn(name="sc_iso"):
    """forecast fn(obs_list) -> (B,1,24,1), the shape used by bess.combo anchors."""
    kw = VARIANTS[name]

    def fn(obs_list):
        return np.stack([supply_forecast(o, **kw) for o in obs_list])[:, None, :, None]
    fn.__name__ = name
    return fn


def extrapolation_gw(o):
    """110-C s4: mean distance (GW) of today's net-load forecast outside the range of the 168 revealed forecasts."""
    X = np.asarray(o["past_net_load_forecasts"], dtype=float); xt = np.asarray(o["net_load_forecast"], dtype=float).reshape(24)
    lo, hi = X.min(), X.max()
    return float(np.mean(np.maximum(xt - hi, 0) + np.maximum(lo - xt, 0)) / 1000.0)
