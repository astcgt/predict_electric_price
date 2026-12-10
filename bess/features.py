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


def fit_norm(market, train_days, robust=False, winsor=None):
    """Scalar standardisation statistics from training trading days only.
    100-P2 robust=True: price centre/scale = median / 1.4826*MAD; 100-P4 winsor=(lo, hi) quantiles: stores price clip bounds."""
    k = np.asarray(train_days) + 7
    pr = market.price[k]
    if robust:
        med = float(np.median(pr)); mad = float(np.median(np.abs(pr - med))) * 1.4826
        p_mean, p_std = med, max(mad, 1e-3)
    else:
        p_mean, p_std = float(pr.mean()), float(pr.std())
    norm = {"fc_mean": float(market.fc[k].mean()), "fc_std": float(market.fc[k].std()),
            "load_mean": float(market.load[k].mean()), "load_std": float(market.load[k].std()),
            "price_mean": p_mean, "price_std": p_std}
    if winsor:
        norm["p_lo"], norm["p_hi"] = float(np.quantile(pr, winsor[0])), float(np.quantile(pr, winsor[1]))
    az = np.arcsinh(pr / ASINH_SCALE)                                   # 100-P1 asinh target statistics (always stored; cheap)
    norm["as_mean"], norm["as_std"] = float(az.mean()), float(max(az.std(), 1e-3))
    return norm


ASINH_SCALE = 20.0      # 100-P1: price -> asinh(price / 20): ~linear below 20 $/MWh, logarithmic for spikes


TODAY_CHANNELS = ("m7", "s7", "med7", "y1", "fca", "dt", "sc", "y7")     # 090-E1 per-hour baseline channels (all from the nine inputs); 110 adds sc; 130 adds y7


def lowpass24(x, k):
    """Keep the mean and the first k daily harmonics of a 24-point curve (k >= 12 returns the curve unchanged)."""
    X = np.fft.rfft(np.asarray(x, dtype=float))
    X[int(k) + 1:] = 0.0
    return np.fft.irfft(X, 24)


def _load_channel(ch, o, norm, fc, pf):
    """200: channels derived from the net-load forecast only (fc, pf normalised; col 0 of pf = yesterday). None if ch is not one of them.
    fcz within-day z-score, fcr within-day rank / 23, fcd hourly ramp (hour 1 continues yesterday's hour 24), tmn / tmx circular signed
    hour distance to the day's trough / peak (/ 12), fl<K> / fh<K> low-pass (first K daily harmonics) and its residual, fa1..fa3 harmonic
    amplitudes, fp1s / fp1c sine / cosine of the first harmonic's phase, feb 7-day mean per-hour forecast error (realised - forecast,
    2-harmonic smooth, / fc_std), fxr forecast minus the 5-harmonic daily Fourier extrapolation of the 7 realised days (/ fc_std),
    fw7 forecast minus the forecast 7 days ago."""
    h = np.arange(24)
    if ch == "fcz":
        return (fc - fc.mean()) / (fc.std() + 1e-6)
    if ch == "fcr":
        return np.argsort(np.argsort(fc, kind="stable"), kind="stable") / 23.0
    if ch == "fcd":
        return fc - np.r_[pf[23, 0], fc[:-1]]
    if ch in ("tmn", "tmx"):
        a = int(np.argmin(fc)) if ch == "tmn" else int(np.argmax(fc))
        return ((h - a + 12) % 24 - 12) / 12.0
    if len(ch) >= 3 and ch[:2] in ("fl", "fh") and ch[2:].isdigit():
        lp = lowpass24(fc, int(ch[2:]))
        return lp if ch[1] == "l" else fc - lp
    if ch in ("fa1", "fa2", "fa3"):
        return np.full(24, np.abs(np.fft.rfft(fc)[int(ch[2])]) * 2.0 / 24.0)
    if ch in ("fp1s", "fp1c"):
        ang = float(np.angle(np.fft.rfft(fc)[1]))
        return np.full(24, np.sin(ang) if ch == "fp1s" else np.cos(ang))
    if ch in ("feb", "fxr"):
        raw_fc = np.asarray(o["net_load_forecast"], dtype=float).reshape(24)
        raw_pf = np.asarray(o["past_net_load_forecasts"], dtype=float); raw_pl = np.asarray(o["past_realized_net_load"], dtype=float)
        if ch == "feb":
            return lowpass24((raw_pl - raw_pf).mean(1), 2) / norm["fc_std"]
        return (raw_fc - lowpass24(raw_pl.mean(1), 5)) / norm["fc_std"]     # daily harmonics fitted on 7 whole days = harmonics of the mean profile
    if ch == "fw7":
        return fc - pf[:, 6]
    return None


def today_extra(o, norm, channels):
    """Per-hour baseline channels (24, len(channels)) in normalised units: m7/s7/med7 = 7-day mean/std/median price profile,
    y1 = yesterday's price, y7 = the price 7 days ago, fca = today's net-load forecast minus the 7-day mean forecast profile,
    dt = same day-type (weekend vs weekday) mean price over the past 7 days (falls back to the 7-day mean)."""
    pp = (np.asarray(o["past_realized_da_prices"], dtype=float) - norm["price_mean"]) / norm["price_std"]   # (24,7) col 0 = yesterday
    pf = (np.asarray(o["past_net_load_forecasts"], dtype=float) - norm["fc_mean"]) / norm["fc_std"]
    fc = (np.asarray(o["net_load_forecast"], dtype=float).reshape(24) - norm["fc_mean"]) / norm["fc_std"]
    cols = []
    for ch in channels:
        if ch == "m7":
            cols.append(pp.mean(1))
        elif ch == "s7":
            cols.append(pp.std(1))
        elif ch == "med7":
            cols.append(np.median(pp, 1))
        elif ch == "y1":
            cols.append(pp[:, 0])
        elif ch == "y7":                                                          # 130: price 7 days ago (same weekday last week)
            cols.append(pp[:, 6])
        elif ch == "fca":
            cols.append(fc - pf.mean(1))
        elif ch == "sc":                                                          # 110-N: 7-day isotonic supply-curve price at today's forecast
            from .supply import supply_forecast
            cols.append((supply_forecast(o, "iso") - norm["price_mean"]) / norm["price_std"])
        elif ch == "dt":
            off = int(o.get("hist_offset", 0))                                    # 130: history window shifted back by `off` days (default 0)
            wk = [((o["weekday"] - 1 - j - off) % 7) + 1 for j in range(1, 8)]    # weekday code of past day j (1 = Sunday)
            same = [j for j in range(7) if (wk[j] in (1, 7)) == (o["weekday"] in (1, 7))]
            cols.append(pp[:, same].mean(1) if same else pp.mean(1))
        elif ch == "px7":                                                         # 220: per-hour maximum price of the past 7 days
            cols.append(pp.max(1))
        elif ch == "fx7":                                                         # 220: forecast minus the per-hour maximum of the 7 past forecasts
            cols.append(fc - pf.max(1))
        elif ch == "er1":                                                         # 220: yesterday's realised net load minus yesterday's forecast
            cols.append((np.asarray(o["past_realized_net_load"], dtype=float)[:, 0] - np.asarray(o["past_net_load_forecasts"], dtype=float)[:, 0]) / norm["fc_std"])
        elif ch == "fpk":                                                         # 220: today's forecast peak minus the highest forecast peak of the past 7 days (constant over the day)
            cols.append(np.full(24, fc.max() - pf.max()))
        elif ch == "ppk":                                                         # 220: yesterday's price peak minus the median daily price peak of the past 7 days (constant over the day)
            cols.append(np.full(24, pp[:, 0].max() - np.median(pp.max(0))))
        elif _load_channel(ch, o, norm, fc, pf) is not None:                      # 200: net-load shape / spectrum / regularity channels
            cols.append(_load_channel(ch, o, norm, fc, pf))
        else:
            raise ValueError(ch)
    return np.stack(cols, 1).astype(np.float32)


def obs_to_inputs(o, hist_days, norm, dr_cap=30, today_channels=None, hist_clip=None):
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
    pp_h = np.clip(pp, -hist_clip, hist_clip) if hist_clip else pp                       # 100-P5 spike clipping of the price history tokens
    hist = np.stack([pf[:, :hist_days].T, pl[:, :hist_days].T, pp_h[:, :hist_days].T], -1)  # (k,24,3)
    extra = np.concatenate([pp.mean(1), pp.std(1), [float((pl[:, 0] - pf[:, 0]).mean()),
                                                     float((pl[:, 0] - pf[:, 0]).std())]])
    today = fc.reshape(24, 1).astype(np.float32)
    if today_channels:
        today = np.concatenate([today, today_extra(o, norm, today_channels)], 1)
    return {"today": today, "hist": hist.astype(np.float32),
            "cal": calendar_vector(o["month"], o["day"], o["weekday"]),
            "cal_idx": np.asarray([o["month"] - 1, o["weekday"] - 1, int(us_holiday(o["month"], o["day"], o["weekday"]))], dtype=np.int64),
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


def price_to_target(price, norm, shift, target_mode, winsor=False):
    """$ prices (24,) -> normalised target. 100-P4 winsor clips to the training [p_lo, p_hi]; 100-P1 'asinh' uses asinh(p/20)."""
    pr = np.asarray(price, dtype=float)
    if winsor:
        pr = np.clip(pr, norm["p_lo"], norm["p_hi"])
    if target_mode == "asinh":
        return (np.arcsinh(pr / ASINH_SCALE) - norm["as_mean"]) / norm["as_std"]
    return (pr - shift) / norm["price_std"]


def target_to_price(out, norm, shift, target_mode):
    """Inverse of price_to_target for model outputs (any shape broadcastable with shift)."""
    if target_mode == "asinh":
        return ASINH_SCALE * np.sinh(out * norm["as_std"] + norm["as_mean"])
    return out * norm["price_std"] + shift


def targets(market, day_indices, norm, horizon=1, bases=None, target_mode="mean", winsor=False):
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
                y[b, h] = price_to_target(market.price[d + h + 7], norm, shift, target_mode, winsor)
                mask[b, h] = 1.0
    return y, mask


def build_dataset(market, day_indices, hist_days, norm, horizon=1, s0=5.0, days_remaining=30, target_mode="mean", today_channels=None,
                  hist_clip=None, winsor=False):
    xs = [obs_to_inputs(market.obs(int(d), s0, days_remaining), hist_days, norm, today_channels=today_channels, hist_clip=hist_clip) for d in day_indices]
    X = stack_inputs(xs)
    y, mask = targets(market, day_indices, norm, horizon, X["base"], target_mode, winsor)
    X["y"] = y; X["mask"] = mask
    X["price"] = np.stack([market.price[int(d) + 7] for d in day_indices]).astype(np.float32)
    return X
