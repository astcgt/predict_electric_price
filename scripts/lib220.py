"""220 helpers (prereg results/220_SPIKE_BLACK_SWAN_PREREGISTRATION.md): the descriptive spike label, event grouping, the member variants of
the retraining stage and the W1 control wrapper."""
from __future__ import annotations
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
FRAME = ROOT / "results/220_spike"
MEMBERS = ("dfl_44", "e5fourier_dfl", "e1full_mse", "tl_spo_a0.5")
SPIKE_USD = 150.0; SPIKE_SENS = (100.0, 150.0, 200.0)      # descriptive label: realised daily maximum price at or above this
SCAR = ["px7", "fx7", "er1", "fpk", "ppk"]; SPIKE_W = {"q": 0.9, "k": 3.0}
Y_DEV = {"lossless": 110.8, "lossy": 100.0}; B = ("lossless", "lossy")
TEST_SCALE = 0.70 * 367.0 / 282.0; GAP_FIRST = {"lossless": 305.0, "lossy": 171.0}


def variants():
    return {"scar": {"channels": SCAR}, "over": {"spike_w": SPIKE_W}, "scar_over": {"channels": SCAR, "spike_w": SPIKE_W}}


def w1():
    from bess.online import HourBias
    return HourBias(0.25, m=5)


def spike_days(market, days, thr=SPIKE_USD):
    """Boolean mask over `days` (trading-day indices): realised daily maximum price >= thr."""
    return market.price[np.asarray(days, int) + 7].max(1) >= thr


def events(days, mask, gap=2):
    """Groups of spike days (trading-day indices) whose neighbours are at most `gap` days apart."""
    d = [int(x) for x, m in zip(days, mask) if m]; out = []
    for x in sorted(d):
        if out and x - out[-1][-1] <= gap:
            out[-1].append(x)
        else:
            out.append([x])
    return out
