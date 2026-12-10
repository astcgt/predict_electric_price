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

from .features import build_dataset, fit_norm, obs_to_inputs, stack_inputs, target_to_price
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


def extreme_weights(y, beta, k=2):
    """140-C2: (B,H,24) weights 1 + beta on the true k highest and k lowest hours of each day (the hours the battery trades)."""
    r = y.argsort(-1).argsort(-1)
    ext = (r < k) | (r >= y.shape[-1] - k)
    return 1.0 + float(beta) * ext.to(y.dtype)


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
        if cfg.get("extreme_w"):
            l = l * extreme_weights(y, cfg["extreme_w"])
    elif loss_name == "mae":
        l = (pred[..., 0] - y).abs()
    elif loss_name.startswith("huber"):
        delta = float(loss_name[5:] or 1.0)
        l = F.huber_loss(pred[..., 0], y, reduction="none", delta=delta)
    elif loss_name == "mse+shape":
        # 100-H1: shape (zero-mean within the day) and level (daily mean) fitted separately; level weight cfg['level_lambda']
        pz, tz = pred[..., 0], y
        ls = ((pz - pz.mean(-1, keepdim=True)) - (tz - tz.mean(-1, keepdim=True))) ** 2
        ll = (pz.mean(-1) - tz.mean(-1)) ** 2                                              # (B,H)
        return (ls * w).sum() / w.expand_as(ls).sum().clamp(min=1.0) + float(cfg.get("level_lambda", 0.1)) * (ll * mask).sum() / mask.sum().clamp(min=1.0)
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
    norm = fit_norm(market, train_days, robust=cfg.get("norm") == "robust", winsor=cfg.get("winsor"))
    H = cfg.get("horizon", 1)
    X = build_dataset(market, train_days, cfg["hist_days"], norm, horizon=H, target_mode=cfg.get("target_mode", "mean"),
                      today_channels=cfg.get("today_channels"), hist_clip=cfg.get("hist_clip"), winsor=bool(cfg.get("winsor")))
    xt = to_torch(X, device)
    yt = torch.as_tensor(X["y"], device=device)
    mt = torch.as_tensor(X["mask"], device=device)
    # 100-P3 recency weighting of training days: w = 0.5 ** ((latest - d) / half_life), mean-normalised; stored in X["sw"]
    hl = cfg.get("recency_half_life")
    td = np.asarray(train_days, dtype=float)
    sw = (0.5 ** ((td.max() - td) / float(hl))) if hl else np.ones(len(td))
    spk = cfg.get("spike_w")                   # 220: {"q": 0.9, "k": 3.0}: training days whose realised daily maximum price is at or above the q-quantile of the training days get weight k
    if spk:
        dmax = np.asarray(market.price)[np.asarray(train_days, dtype=int) + 7].max(1)
        sw = sw * np.where(dmax >= np.quantile(dmax, float(spk["q"])), float(spk["k"]), 1.0)
    X["sw"] = (sw / sw.mean()).astype(np.float32)
    swt = torch.as_tensor(X["sw"], device=device)
    aug = cfg.get("price_aug")                 # 100-R2: {"a": [lo, hi], "c": [lo, hi]} random affine price-level augmentation per batch
    if aug:
        assert cfg.get("target_mode", "mean") in ("mean", "resid_mean7") and not cfg.get("revin"), "price_aug: normalised-unit affine map assumes mean/std targets"
        rk = torch.as_tensor([0] + [{"m7": 1, "med7": 1, "y1": 1, "y7": 1, "dt": 1, "sc": 1, "s7": 2}.get(ch, 0) for ch in (cfg.get("today_channels") or [])], device=device)
        ag = torch.Generator(device="cpu"); ag.manual_seed(seed * 7919 + 5)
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
            if aug:
                xb, yb = augment_prices(xb, yb, norm, rk, aug, ag, device)
            opt.zero_grad(set_to_none=True)
            mbw = mb * swt[idx][:, None]                                                   # sample weights ride on the mask
            if loss_fn is None:
                loss = point_loss(model(xb), yb, mbw, cfg)
            else:
                loss = loss_fn(model, xb, yb, mbw, idx, cfg, X)
            if cfg.get("peak_lambda") and getattr(model, "peak_logits", None) is not None:
                loss = loss + float(cfg["peak_lambda"]) * peak_aux_loss(model.peak_logits, yb)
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


def augment_prices(xb, yb, norm, rk, aug, gen, device):
    """100-R2 robust training: one random affine price map p -> a*p + c per batch, applied consistently to the normalised
    price history (hist[...,2]), the price-like today channels (rk 1 = shift+scale, 2 = scale only), the mean7 base and the target."""
    a = float(torch.empty(1).uniform_(aug["a"][0], aug["a"][1], generator=gen)); c = float(torch.empty(1).uniform_(aug["c"][0], aug["c"][1], generator=gen))
    mu, sd = norm["price_mean"], norm["price_std"]
    shift = (a * mu + c - mu) / sd                       # z -> a*z + shift  for shift+scale quantities
    hist = xb["hist"].clone(); hist[..., 2] = a * hist[..., 2] + shift
    today = xb["today"]
    if today.shape[-1] > 1:
        today = torch.where(rk == 1, a * today + shift, torch.where(rk == 2, a * today, today))
    out = {**xb, "hist": hist, "today": today, "base": a * xb["base"] + c}
    return out, a * yb + shift


def peak_aux_loss(logits, y):
    """100-H4: BCE on 'hour is among today's top-2' / 'bottom-2' from the day-0 target; logits (B,24,2), y (B,H,24)."""
    t = y[:, 0]
    top = (t >= t.topk(2, dim=1).values[:, -1:]).float(); bot = (t <= (-t).topk(2, dim=1).values[:, -1:].neg()).float()
    return F.binary_cross_entropy_with_logits(logits, torch.stack([top, bot], -1))


@torch.no_grad()
def predict_obs(model, norm, cfg, obs_list, device=None):
    """Return de-normalised predictions (B,H,24,n_out) for a list of observation dicts."""
    device = device or next(model.parameters()).device
    X = stack_inputs([obs_to_inputs(o, cfg["hist_days"], norm, today_channels=cfg.get("today_channels"), hist_clip=cfg.get("hist_clip")) for o in obs_list])
    out = model(to_torch(X, device)).cpu().numpy()                        # (B,H,24,n_out)
    tm = cfg.get("target_mode", "mean")
    if tm == "resid_mean7":
        return out * norm["price_std"] + X["base"][:, None, :, None]
    return target_to_price(out, norm, norm["price_mean"], tm)


class ForecastEnsemble:
    """Average of several (model, norm, cfg) forecasters; callable on an observation list."""
    def __init__(self, members):
        self.members = members

    def __call__(self, obs_list):
        preds = [predict_obs(m, n, c, obs_list) for m, n, c in self.members]
        return np.mean(preds, 0)
