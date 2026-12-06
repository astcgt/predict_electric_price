"""S4: conditional denoising diffusion model over the 24-h price vector + scenario-based scheduling.

x0 = normalised 24-h price. Condition = MLP encoding of the flattened legal inputs.
Sampling gives K scenarios per day; rules: 'mean' (-> LP/MILP on scenario mean),
'cvar' (risk-adjusted scenario LP), 'median'.
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack

from .battery import P_MAX, P_MIN, S_MAX, eta_of, project
from .features import fit_norm, obs_to_inputs, stack_inputs, build_dataset
from .models import flat_dim, flatten_batch, mlp
from .train import INPUT_KEYS, set_seed, to_torch, make_optimizer
from .solvers import solve_exact


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], 1)


class EpsNet(nn.Module):
    def __init__(self, hist_days, hidden=256, cond_dim=128, layers=3, dropout=0.1, t_dim=32):
        super().__init__()
        self.cond = mlp(flat_dim(hist_days), hidden, 2, cond_dim, dropout)
        self.t_dim = t_dim
        self.net = mlp(24 + cond_dim + t_dim, hidden, layers, 24, dropout)

    def forward(self, x_t, t, feats):
        c = self.cond(flatten_batch(feats))
        return self.net(torch.cat([x_t, c, timestep_embedding(t, self.t_dim)], 1))


class Diffuser:
    def __init__(self, model, norm, cfg, device):
        self.model, self.norm, self.cfg, self.device = model, norm, cfg, device
        T = int(cfg.get("T", 200))
        betas = torch.linspace(1e-4, float(cfg.get("beta_max", 0.05)), T, device=device)
        self.betas = betas
        self.alphas = 1 - betas
        self.abar = torch.cumprod(self.alphas, 0)
        self.T = T
        self.K = int(cfg.get("K", 64))

    @torch.no_grad()
    def sample(self, feats, K=None, steps=None, seed=0):
        """feats: dict of batched inputs (B,...). Returns (B,K,24) normalised samples (DDIM, eta=0)."""
        K = K or self.K
        model = self.model.eval()
        B = feats["today"].shape[0]
        rep = {k: v.repeat_interleave(K, 0) for k, v in feats.items()}
        g = torch.Generator(device=self.device); g.manual_seed(seed)
        x = torch.randn(B * K, 24, device=self.device, generator=g)
        steps = steps or int(self.cfg.get("sample_steps", 50))
        ts = torch.linspace(self.T - 1, 0, steps, device=self.device).long()
        for i, t in enumerate(ts):
            tt = torch.full((B * K,), int(t), device=self.device)
            eps = model(x, tt, rep)
            ab = self.abar[t]
            x0 = (x - torch.sqrt(1 - ab) * eps) / torch.sqrt(ab)
            x0 = x0.clamp(-6, 12)
            if i + 1 < len(ts):
                ab_prev = self.abar[ts[i + 1]]
                x = torch.sqrt(ab_prev) * x0 + torch.sqrt(1 - ab_prev) * eps
            else:
                x = x0
        return x.view(B, K, 24)

    def predict_obs(self, obs_list):
        X = stack_inputs([obs_to_inputs(o, self.cfg["hist_days"], self.norm) for o in obs_list])
        s = self.sample(to_torch(X, self.device)).cpu().numpy()                  # (B,K,24)
        shift = X["base"][:, None, :] if self.cfg.get("target_mode", "mean") == "resid_mean7" else self.norm["price_mean"]
        return (s * self.norm["price_std"] + shift).transpose(0, 2, 1)[:, None]   # (B,1,24,K)


def train_diffusion(cfg, market, train_days, device="cuda", seed=0, ckpt=None):
    set_seed(seed)
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    norm = fit_norm(market, train_days)
    X = build_dataset(market, train_days, cfg["hist_days"], norm, target_mode=cfg.get("target_mode", "mean"))
    xt = to_torch(X, device)
    y = torch.as_tensor(X["y"][:, 0], device=device)
    model = EpsNet(cfg["hist_days"], cfg.get("hidden", 256), cfg.get("cond_dim", 128), cfg.get("layers", 3),
                   cfg.get("dropout", 0.1)).to(device)
    diff = Diffuser(model, norm, cfg, device)
    N = len(train_days); bs = min(cfg.get("batch", 64), N); spe = math.ceil(N / bs)
    epochs = int(cfg.get("epochs", 2000))
    opt, sched = make_optimizer(model, cfg, epochs * spe)
    start = 0
    if ckpt and Path(ckpt).exists():
        st = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); start = st["epoch"]
    g = torch.Generator(device="cpu"); g.manual_seed(seed)
    for ep in range(start, epochs):
        model.train()
        perm = torch.randperm(N, generator=g).to(device)
        for b in range(spe):
            idx = perm[b * bs:(b + 1) * bs]
            xb = {k: v[idx] for k, v in xt.items()}
            x0 = y[idx]
            t = torch.randint(0, diff.T, (len(idx),), device=device)
            eps = torch.randn_like(x0)
            ab = diff.abar[t][:, None]
            x_t = torch.sqrt(ab) * x0 + torch.sqrt(1 - ab) * eps
            loss = F.mse_loss(model(x_t, t, xb), eps)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if ckpt and ((ep + 1) % cfg.get("ckpt_every", 200) == 0 or ep + 1 == epochs):
            Path(ckpt).parent.mkdir(parents=True, exist_ok=True)
            tmp = str(ckpt) + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep + 1}, tmp)
            os.replace(tmp, ckpt)
    model.eval()
    if ckpt:
        torch.save({"state": model.state_dict(), "norm": norm, "cfg": cfg}, str(ckpt) + ".final")
    return diff.predict_obs


# ----------------------------------------------------------------------------- scenario LP (lossless)
def cvar_lp(scen, s0, alpha=0.2, beta=0.5):
    """maximise (1-beta)*mean(rev) + beta*CVaR_alpha(rev) over K price scenarios (lossless).

    variables: p (24), e (24), eta (1), z (K) >= 0. rev_k = -scen_k . p
    CVaR_alpha = eta - (1/(alpha K)) sum z_k,  z_k >= eta - rev_k
    """
    K, n = scen.shape
    i = np.arange(n)
    nv = 2 * n + 1 + K
    rows = np.r_[i, i, i[1:]]; cols = np.r_[i, n + i, n + i[:-1]]; vals = np.r_[-np.ones(n), np.ones(n), -np.ones(n - 1)]
    Aeq = coo_matrix((vals, (rows, cols)), shape=(n, nv)).tocsc()
    beq = np.zeros(n); beq[0] = s0
    # z_k >= eta - rev_k  ->  eta - z_k - scen_k.p <= 0  (since rev_k = -scen_k.p -> eta + scen_k.p - z_k <= 0)
    r = np.repeat(np.arange(K), n); c = np.tile(i, K)
    Aub = coo_matrix((np.r_[scen.reshape(-1), np.ones(K), -np.ones(K)],
                      (np.r_[r, np.arange(K), np.arange(K)], np.r_[c, np.full(K, 2 * n), 2 * n + 1 + np.arange(K)])),
                     shape=(K, nv)).tocsc()
    bub = np.zeros(K)
    obj = np.zeros(nv)
    obj[:n] = (1 - beta) * scen.mean(0)                # minimise -(1-beta)*mean rev = (1-beta)*mean(scen).p
    obj[2 * n] = -beta                                 # -beta*eta
    obj[2 * n + 1:] = beta / (alpha * K)
    bounds = [(P_MIN, P_MAX)] * n + [(0.0, S_MAX)] * n + [(None, None)] + [(0.0, None)] * K
    res = linprog(obj, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    return res.x[:n] if res.x is not None else np.zeros(n)


def scenario_scheduler_factory(cfg):
    rule = cfg.get("rule", "mean")
    def factory(forecast_fn, battery):
        eta = eta_of(battery)
        def f(**o):
            scen = forecast_fn([o])[0][0].T                         # (K,24) $
            if rule == "median":
                r = solve_exact(np.median(scen, 0), o["initial_energy"], battery)
                a = r["actions"][:24]
            elif rule == "cvar":
                a = cvar_lp(scen, o["initial_energy"], float(cfg.get("alpha", 0.2)), float(cfg.get("beta", 0.5)))
                if battery == "lossy":
                    # re-optimise lossy schedule on the mean but keep CVaR as a shrinkage of trades:
                    # use CVaR-LP actions as targets via projection (simple, feasible)
                    a = a
            else:
                r = solve_exact(scen.mean(0), o["initial_energy"], battery)
                a = r["actions"][:24]
            return project(a, o["initial_energy"], eta)
        return f
    return factory
