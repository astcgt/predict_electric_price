"""200 helpers (prereg results/200_LOAD_FOURIER_PREREGISTRATION.md): low-pass truncation of the net-load forecast at the observation
level (today's forecast and the 7-day forecast history), a Market whose observations are low-passed (training and evaluation of the
lp variants), load extrapolation methods for the diagnostics, and the variant table."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
from bess.data import Market
from bess.features import lowpass24
from bess.fourier import design
FRAME = ROOT / "results/200_frame"
MEMBERS = ("dfl_44", "e5fourier_dfl", "e1full_mse", "tl_spo_a0.5")


def lp_obs(o, k):
    """Copy of the observation with the net-load forecast curves (today and the 7 past days) low-passed to k daily harmonics."""
    o2 = dict(o)
    o2["net_load_forecast"] = lowpass24(np.asarray(o["net_load_forecast"], float).reshape(24), k).reshape(24, 1)
    pf = np.asarray(o["past_net_load_forecasts"], float)
    o2["past_net_load_forecasts"] = np.stack([lowpass24(pf[:, j], k) for j in range(pf.shape[1])], 1)
    return o2


class LowpassMarket(Market):
    def __init__(self, base, k):
        super().__init__(base.month, base.dom, base.dow, base.fc, base.load, base.price); self.k = int(k)

    def obs(self, i, s0, days_remaining):
        return lp_obs(Market.obs(self, i, s0, days_remaining), self.k)


def k_rule():
    d = json.load(open(FRAME / "raw_diag.json"))["A1"]
    return int(d["K_a"]), int(d["K_b"])


def variants():
    """name -> {"channels": [...]} or {"lp": K}; K_a / K_b come from the load-only rule evaluated in the diagnostics stage."""
    ka, kb = k_rule()
    return {"lpa": {"lp": ka}, "lpb": {"lp": kb}, "shape2": {"channels": ["fcz", "fcr"]}, "shape5": {"channels": ["fcz", "fcr", "fcd", "tmn", "tmx"]},
            "spec": {"channels": [f"fl{ka}", f"fh{ka}", "fa1", "fa2", "fa3", "fp1s", "fp1c"]}, "reg": {"channels": ["feb", "fxr", "fw7"]}}


def fourier_extrap(hist, k_d, trend):
    """hist (L, 24) oldest first -> next-day (24,) by least squares on daily harmonics (+ optional linear trend); no weekly term."""
    H = np.asarray(hist, float); n = H.shape[0] * 24
    X = design(np.arange(n), k_d, 0, trend, k_d >= 12); beta = np.linalg.lstsq(X if k_d < 12 else design(np.arange(n), 11, 0, trend, True), H.reshape(-1), rcond=None)[0]
    return (design(np.arange(n, n + 24), k_d, 0, trend, False) if k_d < 12 else design(np.arange(n, n + 24), 11, 0, trend, True)) @ beta
