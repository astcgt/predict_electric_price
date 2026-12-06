"""090-F: policy-gradient RL (PPO) for the daily scheduling MDP.

F1 'direct':  Gaussian policy over 24 pre-squash actions u; schedule = torch_project(P_MAX * tanh(u)); reward = realised revenue.
F2 'belief':  Gaussian policy over a 24-h price belief c_hat (normalised units); schedule = DP(c_hat) (exact grid DP, no
              gradient through it); reward = realised revenue. The gradient is the score-function (policy) gradient, so this is
              RL proper, unlike S3 (bess.policy), which back-propagates revenue through the projection.
Episodes = `window` consecutive training days with SoC carry (s0 sampled); gamma = 1 inside an episode; GAE(lambda); clipped
PPO objective with a value baseline. Gate G2 (prereg 090): mean training return of the first 5 iterations must be below the
mean of the last 5, otherwise the config is void.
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
from .dfl import TorchGridDP
from .features import fit_norm, obs_to_inputs, stack_inputs
from .models import build_model, flat_dim, flatten_batch, mlp
from .policy import _windows
from .solvers import solve_exact
from .train import set_seed, to_torch


class PPOPolicy:
    def __init__(self, actor, norm, cfg, device):
        self.actor, self.norm, self.cfg, self.device = actor, norm, cfg, device
        self.actor.eval()

    @torch.no_grad()
    def raw_actions(self, obs, battery):
        cap = max(1, int(self.cfg.get("window", 7)) - 1)
        x = stack_inputs([obs_to_inputs(obs, self.cfg["hist_days"], self.norm, dr_cap=cap)])
        mu = self.actor(to_torch(x, self.device))[:, 0, :, 0][0].cpu().numpy()
        if self.cfg.get("variant", "direct") == "belief":
            c_hat = self.norm["price_mean"] + self.norm["price_std"] * mu
            r = solve_exact(c_hat, obs["initial_energy"], battery, time_limit=20.0)
            return r["actions"][:24] if r.get("actions") is not None else np.zeros(24)
        return P_MAX * np.tanh(mu)


def load_ppo_policy(path, device="cpu"):
    st = torch.load(path, map_location="cpu", weights_only=False)
    cfg = st["cfg"]
    actor = build_model({**cfg, "horizon": 1, "n_out": 1}, include_state=True)
    actor.load_state_dict(st["state"])
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    return PPOPolicy(actor.to(dev), st["norm"], cfg, dev)


def train_ppo(cfg, market, train_days, device="cuda", seed=0, ckpt=None, log=print):
    set_seed(seed)
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    norm = fit_norm(market, train_days)
    battery = cfg.get("battery", "lossless"); eta = eta_of(battery); k = cfg["hist_days"]
    variant = cfg.get("variant", "direct")
    xs = [obs_to_inputs(market.obs(int(d), 5.0, 30), k, norm) for d in range(market.n_days)]
    X = to_torch(stack_inputs(xs), device)
    prices = torch.as_tensor(market.trading_prices(), device=device, dtype=torch.float32)
    actor = build_model({**cfg, "horizon": 1, "n_out": 1}, include_state=True).to(device)
    critic = mlp(flat_dim(k, True), int(cfg.get("hidden", 256)), 2, 1, 0.0).to(device)
    log_std = nn.Parameter(torch.full((24,), math.log(float(cfg.get("init_std", 0.5 if variant == "direct" else 0.3))), device=device))
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()) + [log_std], lr=float(cfg.get("lr", 3e-4)))
    L = int(cfg.get("window", 7)); B = int(cfg.get("batch", 128)); iters = int(cfg.get("epochs", 300))
    K = int(cfg.get("ppo_epochs", 4)); mb = int(cfg.get("minibatch", 256)); clip = float(cfg.get("ppo_clip", 0.2))
    lam = float(cfg.get("gae_lambda", 0.95)); ent_coef = float(cfg.get("ent_coef", 0.0)); vf_coef = 0.5
    dp = TorchGridDP(eta, 0.5 if eta == 1.0 else 0.0625, device) if variant == "belief" else None
    scale = norm["price_std"] * 5.0
    rng = np.random.default_rng(seed)
    start, rev_log = 0, []
    if ckpt and Path(ckpt).exists():
        st = torch.load(ckpt, map_location=device, weights_only=False)
        actor.load_state_dict(st["actor"]); critic.load_state_dict(st["critic"]); log_std.data.copy_(st["log_std"]); opt.load_state_dict(st["opt"])
        start, rev_log = st["iter"], st["rev_log"]; rng = np.random.default_rng(seed + 7919 * start)
    t0 = time.time()

    def obs_batch(days, s, j):
        xb = {kk: v[days] for kk, v in X.items()}
        xb["soc"] = (s / 5.0)[:, None]
        xb["days_remaining"] = torch.full((len(days), 1), (L - 1 - j) / max(1, L - 1), device=device)
        return xb

    def step_env(u, s, days):
        if variant == "direct":
            a, e = torch_project(P_MAX * torch.tanh(u), s, eta)
            s_next = e[:, -1]
        else:
            a = dp.solve(norm["price_mean"] + norm["price_std"] * u, s)
            s_next = (s + (eta * a.clamp(min=0.0) + a.clamp(max=0.0) / eta).sum(1)).clamp(0.0, 5.0)
        r = -(prices[days] * a).sum(1) / scale
        return r, s_next

    for it in range(start, iters):
        # ---------------- rollout (no grad)
        actor.eval()
        starts = torch.as_tensor(_windows(train_days, L, rng, B), device=device)
        s = torch.as_tensor(rng.choice([0.0, 2.5, 5.0], B, p=[0.5, 0.2, 0.3]), device=device, dtype=torch.float32)
        D, S, U, LP, V, R = [], [], [], [], [], []
        with torch.no_grad():
            for j in range(L):
                days = starts + j; xb = obs_batch(days, s, j)
                mu = actor(xb)[:, 0, :, 0]; std = log_std.exp()
                u = mu + std * torch.randn_like(mu)
                lp = torch.distributions.Normal(mu, std).log_prob(u).sum(1)
                v = critic(flatten_batch(xb, True)).squeeze(1)
                r, s_next = step_env(u, s, days)
                D.append(days); S.append(s); U.append(u); LP.append(lp); V.append(v); R.append(r)
                s = s_next
        R_t = torch.stack(R); V_t = torch.stack(V)                             # (L,B)
        adv = torch.zeros_like(R_t); last = torch.zeros(B, device=device)
        for j in reversed(range(L)):
            v_next = V_t[j + 1] if j + 1 < L else torch.zeros(B, device=device)
            delta = R_t[j] + v_next - V_t[j]
            last = delta + lam * last; adv[j] = last
        ret = adv + V_t
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        flat = lambda T: torch.cat([t for t in T], 0)
        D_f, S_f, U_f, LP_f = flat(D), flat(S), flat(U), flat(LP)
        J_f = torch.cat([torch.full((B,), j, device=device) for j in range(L)])
        adv_f, ret_f = adv.reshape(-1), ret.reshape(-1)
        # ---------------- PPO update
        actor.train(); n = len(D_f)
        for _ in range(K):
            perm = torch.randperm(n, device=device)
            for i0 in range(0, n, mb):
                idx = perm[i0:i0 + mb]
                xb = {kk: v[D_f[idx]] for kk, v in X.items()}
                xb["soc"] = (S_f[idx] / 5.0)[:, None]
                xb["days_remaining"] = ((L - 1 - J_f[idx]).float() / max(1, L - 1))[:, None]
                mu = actor(xb)[:, 0, :, 0]; std = log_std.exp()
                dist = torch.distributions.Normal(mu, std)
                lp = dist.log_prob(U_f[idx]).sum(1)
                ratio = (lp - LP_f[idx]).exp()
                surr = torch.minimum(ratio * adv_f[idx], ratio.clamp(1 - clip, 1 + clip) * adv_f[idx]).mean()
                v = critic(flatten_batch(xb, True)).squeeze(1)
                loss = -surr + vf_coef * (v - ret_f[idx]).pow(2).mean() - ent_coef * dist.entropy().sum(1).mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()) + [log_std], float(cfg.get("clip", 1.0)))
                opt.step()
        daily_rev = float(R_t.sum(0).mean()) * scale / L
        rev_log.append(daily_rev)
        if log and (it + 1) % 25 == 0:
            log(f"[ppo/{variant}/{battery}] iter {it + 1}/{iters} train daily revenue {daily_rev:.1f} std {float(log_std.exp().mean()):.3f} ({time.time() - t0:.0f}s)", flush=True)
        if ckpt and ((it + 1) % int(cfg.get("ckpt_every", 50)) == 0 or it + 1 == iters):
            Path(ckpt).parent.mkdir(parents=True, exist_ok=True)
            tmp = str(ckpt) + ".tmp"
            torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "log_std": log_std.data, "opt": opt.state_dict(),
                        "iter": it + 1, "rev_log": rev_log}, tmp)
            os.replace(tmp, ckpt)
    actor.eval()
    g2 = None
    if len(rev_log) >= 10:
        first, last = float(np.mean(rev_log[:5])), float(np.mean(rev_log[-5:]))
        g2 = last > first
        print(f"[ppo] G2 train daily revenue first5={first:.1f} last5={last:.1f} -> {'PASS' if g2 else 'FAIL (config void)'}", flush=True)
    if ckpt:
        torch.save({"state": actor.state_dict(), "norm": norm, "cfg": cfg, "train_rev_log": rev_log, "g2_pass": g2}, str(ckpt) + ".final")
    return PPOPolicy(actor, norm, cfg, device)
