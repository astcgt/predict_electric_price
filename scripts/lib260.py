"""260 helpers (prereg results/260_TURNING_POINT_SPECIALIST_PREREGISTRATION.md): turning-point specialists for the lossless track.
A specialist is a TokenTransformer with three logits per hour (0 buy, 1 idle, 2 sell) trained with cross-entropy only. Labels:
  or   the hours the daily perfect-foresight lossless LP trades (start energy 0, terminal value 0) on the day's real prices
  tb   the day's two highest hours = sell, two lowest = buy (the 100-H4 definition as a stand-alone target)
The score s = P(sell) - P(buy) enters the decision as  q = W1(blend forecast) + lam * sd24(W1 forecast) * s."""
from __future__ import annotations
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
EXP = "260_tp"; OUT = ROOT / "results" / EXP; BAT = "lossless"
SEEDS = (0, 1); LAMS = (0.1, 0.25, 0.5, 1.0); LABELS = ("or", "tb"); EPS_ACT = 0.05
H4_DIR = "100_head/dfl_44__h4_peak_l0.1"
CFGS = {
    "tp44": {"model": "transformer", "hist_days": 2, "d_model": 64, "nhead": 4, "layers": 2, "ff_mult": 2, "dropout": 0.0, "wd": 0.1, "lr": 1e-3,
             "epochs": 100, "batch": 32, "input_noise": 0.0, "target_mode": "mean", "zero_init": 1, "head": "today_linear", "dec_layers": 1,
             "n_out": 3, "loss": "tp_ce"},
    "tpe1": {"model": "transformer", "hist_days": 2, "d_model": 128, "nhead": 4, "layers": 3, "head": "today_linear", "dec_layers": 1, "dropout": 0.1,
             "wd": 0.01, "lr": 3e-4, "epochs": 100, "batch": 32, "today_channels": ["m7", "s7", "med7", "y1", "fca", "dt"], "n_out": 3, "loss": "tp_ce"},
}


def net_dir(cfgname, label):
    return OUT / f"{cfgname}__{label}"


def oracle_actions(price):
    """Daily perfect-foresight lossless schedule (24,), MWh, > 0 = charge."""
    from bess.solvers import solve_exact
    return np.asarray(solve_exact(np.asarray(price, float), 0.0, BAT, terminal_value=0.0)["actions"][:24], float)


def label_day(price, kind):
    """(24,) int64 classes: 0 buy, 1 idle, 2 sell."""
    price = np.asarray(price, float); lab = np.ones(24, np.int64)
    if kind == "or":
        a = oracle_actions(price); lab[a > EPS_ACT] = 0; lab[a < -EPS_ACT] = 2
    elif kind == "tb":
        o = np.argsort(price, kind="stable"); lab[o[:2]] = 0; lab[o[-2:]] = 2
    else:
        raise ValueError(kind)
    return lab


def labels(market, days, kind):
    return np.stack([label_day(market.price[int(d) + 7], kind) for d in days])


def _inputs(cfg, norm, obs_list):
    from bess.features import obs_to_inputs, stack_inputs
    return stack_inputs([obs_to_inputs(o, cfg["hist_days"], norm, today_channels=cfg.get("today_channels"), hist_clip=cfg.get("hist_clip")) for o in obs_list])


def probs_members(members, obs_list):
    """Mean class probabilities (B,24,3) of [(model, norm, cfg)] specialists."""
    import torch
    from bess.train import to_torch
    out = []
    with torch.no_grad():
        for m, norm, cfg in members:
            dev = next(m.parameters()).device
            lg = m(to_torch(_inputs(cfg, norm, obs_list), dev))[:, 0]                       # (B,24,3)
            out.append(torch.softmax(lg.double(), -1).cpu().numpy())
    return np.mean(out, 0)


def probs_h4(members, obs_list):
    """100-H4 peak head as pseudo class probabilities (B,24,3): [sigmoid(bottom-2 logit), 0, sigmoid(top-2 logit)] (not normalised)."""
    import torch
    from bess.train import to_torch
    out = []
    with torch.no_grad():
        for m, norm, cfg in members:
            m(to_torch(_inputs(cfg, norm, obs_list), next(m.parameters()).device))
            pk = torch.sigmoid(m.peak_logits.double()).cpu().numpy()                        # (B,24,2): top-2, bottom-2
            out.append(np.stack([pk[..., 1], np.zeros_like(pk[..., 0]), pk[..., 0]], -1))
    return np.mean(out, 0)


class DayCache:
    """Memoises a per-day function of the observation (state-independent) by calendar date and history width."""
    def __init__(self, fn):
        self.fn, self.cache = fn, {}

    def __call__(self, o):
        k = (int(o["month"]), int(o["day"]), int(np.asarray(o["past_realized_da_prices"]).shape[1]))
        if k not in self.cache:
            self.cache[k] = np.asarray(self.fn([o])[0], float)
        return self.cache[k]


def score(P):
    """s = P(sell) - P(buy), (24,)."""
    return P[..., 2] - P[..., 0]


class Plus:
    """q = inner(o, p) + lam * sd24(inner forecast) * s(o); inner (the hour-bias correction) only ever sees the price blend p."""
    def __init__(self, inner, probs_of_day, lam):
        self.inner, self.pf, self.lam = inner, probs_of_day, float(lam)

    def reset(self):
        if self.inner is not None:
            self.inner.reset()

    def __call__(self, o, p_hat):
        q = np.asarray(p_hat, float) if self.inner is None else self.inner(o, p_hat)
        return q + self.lam * float(np.std(q)) * score(self.pf(o))


def auc(pos_scores, neg_scores):
    """Mann-Whitney AUC; nan when a side is empty."""
    a, b = np.asarray(pos_scores, float), np.asarray(neg_scores, float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b)))
