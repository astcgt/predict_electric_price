"""S3: direct scheduling policy trained by revenue backprop through a feasible battery layer.

The network maps the nine inputs (+ SoC, days_remaining) to 24 proposed actions; a
differentiable sequential projection makes them feasible by construction; the loss is the
negative realized revenue over multi-day differentiable rollouts (SoC carried day to day).
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn

from .battery import P_MAX, eta_of, torch_project
from .features import fit_norm, obs_to_inputs, stack_inputs
from .models import build_model
from .train import INPUT_KEYS, set_seed, to_torch, make_optimizer


class Policy:
    def __init__(self, model, norm, cfg, device):
        self.model, self.norm, self.cfg, self.device = model, norm, cfg, device
        self.model.eval()

    @torch.no_grad()
    def raw_actions(self, obs, battery):
        cap = max(1, int(self.cfg.get("window", 7)) - 1)
        x = stack_inputs([obs_to_inputs(obs, self.cfg["hist_days"], self.norm, dr_cap=cap)])
        xt = to_torch(x, self.device)
        if self.cfg.get("battery_flag"):
            xt["days_remaining"] = torch.cat([xt["days_remaining"],
                                              torch.full_like(xt["days_remaining"], 1.0 if battery == "lossy" else 0.0)], 1)
        out = self.model(xt)[:, 0, :, 0]
        return (P_MAX * torch.tanh(out))[0].cpu().numpy()


def load_policy(path, device="cpu"):
    st = torch.load(path, map_location="cpu", weights_only=False)
    cfg = st["cfg"]
    model = build_model(cfg, include_state=True)
    model.load_state_dict(st["state"])
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    return Policy(model.to(dev), st["norm"], cfg, dev)


def _windows(train_days, L, rng, B):
    """Sample B windows of L consecutive training days (contiguous in the data)."""
    td = np.asarray(sorted(train_days))
    starts = [d for d in td if d + L - 1 in set(td.tolist()) and np.all(np.isin(np.arange(d, d + L), td))]
    starts = np.asarray(starts)
    return starts[rng.integers(0, len(starts), B)]


def train_policy(cfg, market, train_days, device="cuda", seed=0, ckpt=None, log=None):
    set_seed(seed)
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    norm = fit_norm(market, train_days)
    battery = cfg.get("battery", "lossless")
    eta = eta_of(battery)
    k = cfg["hist_days"]
    # per-day static inputs (state fields overwritten at rollout time)
    xs = [obs_to_inputs(market.obs(int(d), 5.0, 30), k, norm) for d in range(market.n_days)]
    X = to_torch(stack_inputs(xs), device)                       # all days; indexed by trading-day idx
    prices = torch.as_tensor(market.trading_prices(), device=device, dtype=torch.float32)
    model = build_model({**cfg, "horizon": 1, "n_out": 1}, include_state=True).to(device)
    L = int(cfg.get("window", 7))
    B = int(cfg.get("batch", 32))
    epochs = int(cfg.get("epochs", 300))
    steps_per_epoch = max(1, len(train_days) // B)
    opt, sched = make_optimizer(model, cfg, epochs * steps_per_epoch)
    rng = np.random.default_rng(seed)
    start = 0
    if ckpt and Path(ckpt).exists():
        st = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start = st["epoch"]; rng = np.random.default_rng(seed + 7919 * start)
    scale = norm["price_std"] * 5.0
    t0 = time.time()
    noise = float(cfg.get("input_noise", 0.0))
    rev_log = []
    for ep in range(start, epochs):
        model.train()
        ep_rev = []
        for _ in range(steps_per_epoch):
            starts = _windows(train_days, L, rng, B)
            s = torch.as_tensor(rng.choice([0.0, 2.5, 5.0], B, p=[0.5, 0.2, 0.3]), device=device, dtype=torch.float32)
            total = 0.0
            for j in range(L):
                days = starts + j
                xb = {kk: v[days] for kk, v in X.items()}
                xb["soc"] = (s / 5.0)[:, None]
                xb["days_remaining"] = torch.full((B, 1), (L - 1 - j) / max(1, L - 1), device=device)
                if noise > 0:
                    xb = {kk: (v + noise * torch.randn_like(v) if kk in ("today", "hist") else v) for kk, v in xb.items()}
                raw = P_MAX * torch.tanh(model(xb)[:, 0, :, 0])
                p, e = torch_project(raw, s, eta)
                total = total - (prices[days] * p).sum(1)
                s = e[:, -1]
            # total = realized revenue of the window (positive is good) -> minimise its negative
            loss = -total.mean() / scale / L
            # mild penalty keeping proposals inside the box so tanh saturation does not kill gradients
            loss = loss + float(cfg.get("sat_penalty", 1e-3)) * (raw.abs() / P_MAX).pow(8).mean()
            ep_rev.append(float(total.mean()) / L)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.get("clip", 1.0))
            opt.step(); sched.step()
        rev_log.append(float(np.mean(ep_rev)))
        if ckpt and ((ep + 1) % cfg.get("ckpt_every", 25) == 0 or ep + 1 == epochs):
            Path(ckpt).parent.mkdir(parents=True, exist_ok=True)
            tmp = str(ckpt) + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep + 1}, tmp)
            os.replace(tmp, ckpt)
    model.eval()
    pol = Policy(model, norm, cfg, device)
    # gate G2 (030 prereg): training-window revenue must rise over training
    if len(rev_log) >= 10:
        first, last = np.mean(rev_log[:5]), np.mean(rev_log[-5:])
        print(f"[policy] train-window daily revenue first5={first:.1f} last5={last:.1f}", flush=True)
        if last <= first:
            print("[policy] WARNING G2: training revenue did not increase", flush=True)
    if ckpt:
        torch.save({"state": model.state_dict(), "norm": norm, "cfg": cfg, "train_rev_log": rev_log}, str(ckpt) + ".final")
    return pol
