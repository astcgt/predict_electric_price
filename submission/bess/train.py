"""Generic trainer for price forecasters with checkpoint/resume and pluggable losses."""
from __future__ import annotations

import math
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .features import build_dataset, fit_norm, obs_to_inputs, stack_inputs
from .models import build_model

INPUT_KEYS = ("today", "hist", "cal", "cal_idx", "extra", "soc", "days_remaining", "base")


def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_torch(X, device):
    return {k: torch.as_tensor(X[k], device=device) for k in INPUT_KEYS if k in X}


def quantiles_of(cfg):
    q = cfg.get("quantiles")
    return None if not q else [float(v) for v in q]


def point_loss(pred, y, mask, cfg):
    """pred (B,H,24,n_out), y (B,H,24), mask (B,H)."""
    loss_name = cfg.get("loss", "mse")
    w = mask[:, :, None]
    if cfg.get("quantiles"):
        qs = torch.tensor(quantiles_of(cfg), device=pred.device)
        e = y[..., None] - pred                                   # (B,H,24,Q)
        l = torch.maximum(qs * e, (qs - 1) * e).mean(-1)
    elif loss_name == "mse":
        l = (pred[..., 0] - y) ** 2
    elif loss_name == "mae":
        l = (pred[..., 0] - y).abs()
    elif loss_name.startswith("huber"):
        delta = float(loss_name[5:] or 1.0)
        l = F.huber_loss(pred[..., 0], y, reduction="none", delta=delta)
    elif loss_name == "mse+rank":
        # 090-G1: MSE + lambda * pairwise hour-ranking hinge weighted by the true price gap (learning-to-rank the hours)
        l = (pred[..., 0] - y) ** 2
        pz, tz = pred[:, 0, :, 0], y[:, 0]
        dp = pz[:, :, None] - pz[:, None, :]; dy = tz[:, :, None] - tz[:, None, :]
        wgt = dy.clamp(min=0.0)
        r = (wgt * (float(cfg.get("rank_margin", 0.1)) - dp).clamp(min=0.0)).sum((1, 2)) / wgt.sum((1, 2)).clamp(min=1e-6)
        return (l * w).sum() / w.expand_as(l).sum().clamp(min=1.0) + float(cfg.get("rank_lambda", 1.0)) * r.mean()
    else:
        raise ValueError(loss_name)
    return (l * w).sum() / w.expand_as(l).sum().clamp(min=1.0)


def make_optimizer(model, cfg, steps):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("wd", 1e-4),
                            betas=(0.9, 0.98))
    warm = max(1, int(0.05 * steps))
    sched_name = cfg.get("sched", "cosine")
    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        if sched_name == "cosine":
            p = (step - warm) / max(1, steps - warm)
            return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
        return 1.0
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def train_forecaster(cfg, market, train_days, device="cuda", seed=0, ckpt=None, loss_fn=None,
                     extra_batch=None, log=None, init_state=None):
    """Train cfg on train_days. loss_fn(model, xb, yb, mb, batch_idx, cfg) overrides point loss.

    ckpt: path for resume (saved every ckpt_every epochs). Returns (model, norm, info).
    """
    set_seed(seed)
    device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    norm = fit_norm(market, train_days)
    H = cfg.get("horizon", 1)
    X = build_dataset(market, train_days, cfg["hist_days"], norm, horizon=H, target_mode=cfg.get("target_mode", "mean"),
                      today_channels=cfg.get("today_channels"))
    xt = to_torch(X, device)
    yt = torch.as_tensor(X["y"], device=device)
    mt = torch.as_tensor(X["mask"], device=device)
    n_out = len(cfg["quantiles"]) if cfg.get("quantiles") else cfg.get("n_out", 1)
    cfg = {**cfg, "n_out": n_out}
    model = build_model(cfg, include_state=cfg.get("include_state", False)).to(device)
    if init_state is not None:
        model.load_state_dict(init_state)
    N = len(train_days)
    bs = min(cfg.get("batch", 32), N)
    steps_per_epoch = math.ceil(N / bs)
    epochs = cfg.get("epochs", 200)
    opt, sched = make_optimizer(model, cfg, epochs * steps_per_epoch)
    start_epoch = 0
    if ckpt and Path(ckpt).exists():
        st = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start_epoch = st["epoch"]
        torch.set_rng_state(st["rng"])
        if log: log(f"resumed {ckpt} at epoch {start_epoch}")
    g = torch.Generator(device="cpu"); g.manual_seed(seed * 1000 + 17)
    for _ in range(start_epoch):          # keep permutation stream aligned after resume
        torch.randperm(N, generator=g)
    t0 = time.time()
    hist = []
    for ep in range(start_epoch, epochs):
        model.train()
        perm = torch.randperm(N, generator=g).to(device)
        tot = 0.0
        for b in range(steps_per_epoch):
            idx = perm[b * bs:(b + 1) * bs]
            xb = {k: v[idx] for k, v in xt.items()}
            yb, mb = yt[idx], mt[idx]
            if cfg.get("input_noise", 0) > 0:
                xb = {k: (v + cfg["input_noise"] * torch.randn_like(v) if k in ("today", "hist") else v)
                      for k, v in xb.items()}
            opt.zero_grad(set_to_none=True)
            if loss_fn is None:
                loss = point_loss(model(xb), yb, mb, cfg)
            else:
                loss = loss_fn(model, xb, yb, mb, idx, cfg, X)
            aux = model.moe_aux_loss() if hasattr(model, "moe_aux_loss") else None       # None for dense FFN models
            if aux is not None:
                loss = loss + float(cfg.get("moe_aux", 0.01)) * aux
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.get("clip", 1.0))
            opt.step(); sched.step()
            tot += float(loss)
        hist.append(tot / steps_per_epoch)
        if ckpt and ((ep + 1) % cfg.get("ckpt_every", 25) == 0 or ep + 1 == epochs):
            Path(ckpt).parent.mkdir(parents=True, exist_ok=True)
            tmp = str(ckpt) + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": ep + 1, "rng": torch.get_rng_state()}, tmp)
            os.replace(tmp, ckpt)
    model.eval()
    return model, norm, {"train_loss": hist, "train_time_s": time.time() - t0, "epochs_run": epochs - start_epoch}


@torch.no_grad()
def predict_obs(model, norm, cfg, obs_list, device=None):
    """Return de-normalised predictions (B,H,24,n_out) for a list of observation dicts."""
    device = device or next(model.parameters()).device
    X = stack_inputs([obs_to_inputs(o, cfg["hist_days"], norm, today_channels=cfg.get("today_channels")) for o in obs_list])
    out = model(to_torch(X, device)).cpu().numpy()                        # (B,H,24,n_out)
    if cfg.get("target_mode", "mean") == "resid_mean7":
        return out * norm["price_std"] + X["base"][:, None, :, None]
    return out * norm["price_std"] + norm["price_mean"]


class ForecastEnsemble:
    """Average of several (model, norm, cfg) forecasters; callable on an observation list."""
    def __init__(self, members):
        self.members = members

    def __call__(self, obs_list):
        preds = [predict_obs(m, n, c, obs_list) for m, n, c in self.members]
        return np.mean(preds, 0)
