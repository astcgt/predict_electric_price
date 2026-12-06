"""Feature construction from the nine official inputs (single code path for train & deploy)."""
from __future__ import annotations

import numpy as np

from .data import us_holiday

MONTH_DAYS = np.cumsum([0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def calendar_vector(month, day, weekday):
    doy = MONTH_DAYS[month - 1] + day - 1
    a = 2 * np.pi * doy / 366.0
    v = [np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)]
    dow = np.zeros(7); dow[weekday - 1] = 1.0
    v += dow.tolist()
    v += [us_holiday(month, day, weekday), 1.0 if weekday in (1, 7) else 0.0]
    return np.asarray(v, dtype=np.float32)


CAL_DIM = 13


def fit_norm(market, train_days):
    """Scalar standardisation statistics from training trading days only."""
    k = np.asarray(train_days) + 7
    return {"fc_mean": float(market.fc[k].mean()), "fc_std": float(market.fc[k].std()),
            "load_mean": float(market.load[k].mean()), "load_std": float(market.load[k].std()),
            "price_mean": float(market.price[k].mean()), "price_std": float(market.price[k].std())}


def obs_to_inputs(o, hist_days, norm, dr_cap=30):
    """Structured, normalised model inputs from one observation dict.

    today: (24,1)  normalised net-load forecast
    hist:  (k,24,3) [fc, load, price] for yesterday .. k days ago (normalised)
    cal:   (CAL_DIM,)
    extra: (24*2+2,) 7-day mean & std price profile (normalised) + yesterday's load-forecast
           error summary; cheap aggregate statistics of the full legal window
    """
    fc = (np.asarray(o["net_load_forecast"], dtype=float).reshape(24) - norm["fc_mean"]) / norm["fc_std"]
    pf = (np.asarray(o["past_net_load_forecasts"], dtype=float) - norm["fc_mean"]) / norm["fc_std"]   # (24,7)
    pl = (np.asarray(o["past_realized_net_load"], dtype=float) - norm["load_mean"]) / norm["load_std"]
    pp = (np.asarray(o["past_realized_da_prices"], dtype=float) - norm["price_mean"]) / norm["price_std"]
    hist = np.stack([pf[:, :hist_days].T, pl[:, :hist_days].T, pp[:, :hist_days].T], -1)  # (k,24,3)
    extra = np.concatenate([pp.mean(1), pp.std(1), [float((pl[:, 0] - pf[:, 0]).mean()),
                                                     float((pl[:, 0] - pf[:, 0]).std())]])
    return {"today": fc.reshape(24, 1).astype(np.float32), "hist": hist.astype(np.float32),
            "cal": calendar_vector(o["month"], o["day"], o["weekday"]),
            "extra": extra.astype(np.float32),
            "soc": np.asarray([o["initial_energy"] / 5.0], dtype=np.float32),
            "days_remaining": np.asarray([min(o["days_remaining"], dr_cap) / dr_cap], dtype=np.float32),
            "base": np.asarray(o["past_realized_da_prices"], dtype=float).mean(1).astype(np.float32)}


def flatten_inputs(x, include_state=False):
    parts = [x["today"].reshape(-1), x["hist"].reshape(-1), x["cal"], x["extra"]]
    if include_state:
        parts += [x["soc"], x["days_remaining"]]
    return np.concatenate(parts).astype(np.float32)


def stack_inputs(list_of_inputs):
    return {k: np.stack([d[k] for d in list_of_inputs]) for k in list_of_inputs[0]}


def target_shift(norm, base, target_mode):
    """Per-day shift ($, shape (24,)) subtracted before scaling: price mean or the mean7 profile."""
    if target_mode == "resid_mean7":
        return base
    return np.full(24, norm["price_mean"], dtype=np.float32)


def targets(market, day_indices, norm, horizon=1, bases=None, target_mode="mean"):
    """Normalised price targets (B,H,24) for days d..d+H-1; mask (B,H) marks availability.

    A horizon-h target is only used when day d+h itself belongs to day_indices, so a
    multi-day model never trains on prices of a held-out block."""
    n = market.n_days
    B = len(day_indices)
    allowed = set(int(d) for d in day_indices)
    y = np.zeros((B, horizon, 24), np.float32)
    mask = np.zeros((B, horizon), np.float32)
    for b, d in enumerate(day_indices):
        for h in range(horizon):
            if d + h < n and (h == 0 or int(d + h) in allowed):
                shift = target_shift(norm, None if bases is None else bases[b], target_mode)
                y[b, h] = (market.price[d + h + 7] - shift) / norm["price_std"]
                mask[b, h] = 1.0
    return y, mask


def build_dataset(market, day_indices, hist_days, norm, horizon=1, s0=5.0, days_remaining=30, target_mode="mean"):
    xs = [obs_to_inputs(market.obs(int(d), s0, days_remaining), hist_days, norm) for d in day_indices]
    X = stack_inputs(xs)
    y, mask = targets(market, day_indices, norm, horizon, X["base"], target_mode)
    X["y"] = y; X["mask"] = mask
    X["price"] = np.stack([market.price[int(d) + 7] for d in day_indices]).astype(np.float32)
    return X
