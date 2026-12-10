"""Decision-focused learning (S2): batched torch DP solvers + SPO+/PFYL/soft-DP losses.

Prices are handled in $ (de-normalised); the model outputs normalised prices.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F

from .battery import P_MAX, P_MIN, S_MAX


class TorchGridDP:
    """Batched exact DP over an energy grid (hard max) and entropic soft DP (differentiable)."""

    def __init__(self, eta, step, device):
        self.eta = eta
        g = torch.arange(0.0, S_MAX + 1e-9, step, device=device, dtype=torch.float32)
        self.grid = g
        d = g[None, :] - g[:, None]                                  # s' - s
        act = torch.where(d >= 0, d / eta, d * eta)
        self.valid = (act >= P_MIN - 1e-6) & (act <= P_MAX + 1e-6)
        self.act = torch.where(self.valid, act, torch.zeros_like(act))
        self.neg = torch.where(self.valid, torch.zeros_like(act), torch.full_like(act, -1e9))

    def s0_index(self, s0):
        return torch.argmin((self.grid[None, :] - s0[:, None]).abs(), 1)

    @torch.no_grad()
    def solve(self, prices, s0):
        """prices (B,T) in $, s0 (B,) -> actions (B,T) maximising -sum(price*a)."""
        B, T = prices.shape
        G = len(self.grid)
        V = torch.zeros(B, G, device=prices.device)
        choice = torch.zeros(T, B, G, dtype=torch.long, device=prices.device)
        for t in range(T - 1, -1, -1):
            Q = -prices[:, t, None, None] * self.act[None] + V[:, None, :] + self.neg[None]   # (B,G_from,G_to)
            V, choice[t] = Q.max(2)
        j = self.s0_index(s0)
        acts = []
        ar = torch.arange(B, device=prices.device)
        for t in range(T):
            k = choice[t, ar, j]
            acts.append(self.act[j, k])
            j = k
        return torch.stack(acts, 1)

    def soft_value(self, prices, s0, tau):
        """Entropic soft optimum V_0(s0); differentiable in prices. -dV/dprice = expected actions."""
        B, T = prices.shape
        G = len(self.grid)
        V = torch.zeros(B, G, device=prices.device)
        for t in range(T - 1, -1, -1):
            Q = -prices[:, t, None, None] * self.act[None] + V[:, None, :] + self.neg[None]
            V = tau * torch.logsumexp(Q / tau, 2)
        j = self.s0_index(s0)
        return V[torch.arange(B, device=prices.device), j]

    def soft_actions(self, prices, s0, tau, create_graph=True):
        p = prices if prices.requires_grad else prices.detach().requires_grad_(True)
        v = self.soft_value(p, s0, tau).sum()
        g, = torch.autograd.grad(v, p, create_graph=create_graph)
        return -g                                                     # expected actions (B,T)


def sample_s0(B, device, gen=None, cum=(0.6, 0.8)):
    """Training start SoC: 0 if u < cum[0], 2.5 if u < cum[1], else 5 MWh (default 60/20/20). One uniform draw per sample
    whatever the thresholds, so runs that differ only in `cum` see the same random stream (270 ablation)."""
    u = torch.rand(B, device=device, generator=gen)
    return torch.where(u < cum[0], torch.zeros(B, device=device),
                       torch.where(u < cum[1], torch.full((B,), 2.5, device=device), torch.full((B,), 5.0, device=device)))


class _SPOPlus(torch.autograd.Function):
    @staticmethod
    def forward(ctx, c_hat, c, s0, dp):
        w_c = dp.solve(c, s0)                       # argmin c^T w  (as max revenue)
        w_mix = dp.solve(2 * c_hat - c, s0)
        # SPO+ = -min_w (2c_hat - c)^T w + 2 c_hat^T w*(c) - c^T w*(c)   with min c^T w  <=> cost = price*action
        loss = (-((2 * c_hat - c) * w_mix).sum(1) + 2 * (c_hat * w_c).sum(1) - (c * w_c).sum(1))
        ctx.save_for_backward(w_c, w_mix)
        return loss

    @staticmethod
    def backward(ctx, g):
        w_c, w_mix = ctx.saved_tensors
        return g[:, None] * 2 * (w_c - w_mix), None, None, None


def spo_plus(c_hat, c, s0, dp):
    return _SPOPlus.apply(c_hat, c, s0, dp)


class _PFYL(torch.autograd.Function):
    """Perturbed Fenchel-Young loss (Berthet et al. 2020) with Gaussian perturbations."""
    @staticmethod
    def forward(ctx, c_hat, c, s0, dp, sigma, n_samples):
        w_c = dp.solve(c, s0)
        B, T = c_hat.shape
        eps = torch.randn(n_samples, B, T, device=c_hat.device)
        w_pert = torch.stack([dp.solve(c_hat + sigma * eps[k], s0) for k in range(n_samples)]).mean(0)
        # loss value is not needed exactly; use regret surrogate for logging
        loss = ((c_hat * (w_c - w_pert)).sum(1))
        ctx.save_for_backward(w_c, w_pert)
        return loss

    @staticmethod
    def backward(ctx, g):
        w_c, w_pert = ctx.saved_tensors
        return g[:, None] * (w_c - w_pert), None, None, None, None, None


def pfyl(c_hat, c, s0, dp, sigma=5.0, n_samples=8):
    return _PFYL.apply(c_hat, c, s0, dp, sigma, n_samples)


def make_dfl_loss(cfg, norm, device):
    """Return loss_fn(model, xb, yb, mb, idx, cfg, X) implementing cfg['loss'] = 'dfl:<kind>'.

    kinds: spo, pfyl, softdp, nce, ltr_pair, ltr_list. cfg['dfl_alpha'] mixes in MSE: alpha*MSE + (1-alpha)*DFL/scale.
    cfg['dfl_eta'] chooses the surrogate battery (1.0 or 0.95); cfg['dfl_step'] grid step.
    """
    kind = cfg["loss"].split(":")[1]
    eta = float(cfg.get("dfl_eta", 1.0))
    step = float(cfg.get("dfl_step", 0.5 if eta == 1.0 else 0.0625))
    dp = TorchGridDP(eta, step, device)
    alpha = float(cfg.get("dfl_alpha", 0.0))
    tau = float(cfg.get("dfl_tau", 5.0))
    sigma = float(cfg.get("dfl_sigma", 5.0))
    scale = norm["price_std"] * 5.0            # ~ $ of one 5 MWh trade at one sd of price
    s0_cum = tuple(float(x) for x in cfg.get("s0_cum", (0.6, 0.8)))   # cumulative P(s0=0), P(s0<=2.5); see sample_s0
    gen = torch.Generator(device=device); gen.manual_seed(int(cfg.get("seed", 0)) + 99)

    assert cfg.get("target_mode", "mean") != "asinh", "DFL losses de-normalise linearly; use MSE backbones for asinh targets"

    def loss_fn(model, xb, yb, mb, idx, cfg_, X):
        out = model(xb)                                          # (B,H,24,n_out)
        pred_n = out[:, 0, :, 0]
        sw = mb[:, 0]                                            # per-sample weight (mask x recency weight; 1 for day-0 by default)
        shift = xb["base"] if cfg_.get("target_mode", "mean") == "resid_mean7" else norm["price_mean"]
        c_hat = pred_n * norm["price_std"] + shift
        c = yb[:, 0] * norm["price_std"] + shift
        s0 = sample_s0(len(c), c.device, gen, s0_cum)
        if kind in ("nce", "ltr_pair", "ltr_list"):
            # 090-G2 (Tang & Khalil 2022, PyEPO): solution pool = true-optimal schedules of the batch (one shared s0 so every
            # pool solution is feasible for every sample); cost(c_hat, w) = sum(c_hat * w) (charging at high price = high cost)
            s0 = s0[:1].expand(len(c))
            with torch.no_grad():
                pool = dp.solve(c, s0)                                   # (B,T)
            cost = c_hat @ pool.T                                        # (B,B): predicted cost of sample i under solution j
            own = cost.diagonal()[:, None]
            if kind == "nce":
                d = (own - cost).mean(1)
            elif kind == "ltr_pair":
                d = (own - cost + float(cfg_.get("ltr_margin", 1.0))).clamp(min=0.0).mean(1)
            else:
                d = -(-cost / float(cfg_.get("ltr_temp", 10.0))).log_softmax(1).diagonal()
        elif kind == "spo":
            d = spo_plus(c_hat, c, s0, dp)
        elif kind == "pfyl":
            d = pfyl(c_hat, c, s0, dp, sigma, int(cfg_.get("dfl_samples", 8)))
        elif kind == "softdp":
            a_soft = dp.soft_actions(c_hat, s0, tau)             # expected schedule under predicted prices
            d = (c * a_soft).sum(1)                              # realized cost (= -revenue)
        else:
            raise ValueError(kind)
        dfl = (d * sw).sum() / sw.sum().clamp(min=1e-6) / scale
        if alpha > 0:
            se = (pred_n - yb[:, 0]) ** 2
            if cfg_.get("extreme_w"):                                                    # 140-C2 extreme-hour weighting of the MSE part
                from .train import extreme_weights
                se = se * extreme_weights(yb[:, 0], cfg_["extreme_w"])
            mse = se.mean(1).mul(sw).sum() / sw.sum().clamp(min=1e-6)
            return alpha * mse + (1 - alpha) * dfl
        return dfl
    return loss_fn
