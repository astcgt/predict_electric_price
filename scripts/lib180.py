"""180 harness additions (prereg results/180_RL_ONLINE_PREREGISTRATION.md): R1 decision-focused online fine-tuning (GuardedFineTune
with the SPO+ loss of bess.dfl instead of MSE), R3 Exp3 bandit over strategies (partial feedback), the catalogue and the GS gates.
R2 (SpoBias) lives in bess.online so it can be deployed."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from bess.dfl import TorchGridDP, spo_plus
from bess.features import obs_to_inputs, stack_inputs
from bess.online import GuardedFineTune, HourBias, LevelCal, LevelScaleCal, SpoBias, StrategyHedge
from bess.train import to_torch

DFL_SURROGATE = {"lossless": (1.0, 0.5), "lossy": (0.95, 0.0625)}


class OnlineSPOFineTune(GuardedFineTune):
    """R1: W6 with SPO+ (decision-focused) loss; c_hat = de-normalised forecast ($), c = realised price, s0 = that day's actual
    start SoC; loss scaled by price_std x 5 as in training."""
    def __init__(self, members, battery, lr=1e-5, steps=3, guard=3.0, buffer=400):
        eta, step = DFL_SURROGATE[battery]; self.dp = TorchGridDP(eta, step, torch.device("cpu"))
        super().__init__(members, lr=lr, steps=steps, guard=guard, buffer=buffer)

    def reset(self):
        super().reset(); self.s0s = []

    def observe(self, o):
        """Keep the start-SoC list aligned with the replay buffer: a guarded (skipped) day adds no buffer entry and no SoC."""
        super().observe(o)
        assert len(self.s0s) == len(self.buffer), (len(self.s0s), len(self.buffer))

    def _update(self):
        """Called by GuardedFineTune.observe right after the buffer grows; the SoC of the newest entry is appended in observe()
        before the parent call returns only if we add it first, so take it from the pending obs here."""
        if len(self.s0s) < len(self.buffer):
            self.s0s.append(float(self.pending["initial_energy"]))
        buf = self.buffer[-self.buffer_n:]; s0 = self.s0s[-len(buf):]
        if len(buf) < 2:
            return
        assert len(s0) == len(buf)
        s0t = torch.as_tensor(s0, dtype=torch.float32)
        for (m, norm, cfg), opt in zip(self.members, self.opts):
            X = stack_inputs([obs_to_inputs(ob, cfg["hist_days"], norm, today_channels=cfg.get("today_channels"), hist_clip=cfg.get("hist_clip")) for ob, _ in buf])
            c = torch.as_tensor(np.stack([y for _, y in buf]), dtype=torch.float32); xt = to_torch(X, "cpu")
            scale = float(norm["price_std"]) * 5.0
            m.train()
            for _ in range(self.steps):
                opt.zero_grad()
                c_hat = m(xt)[:, 0, :, 0] * float(norm["price_std"]) + float(norm["price_mean"])
                loss = spo_plus(c_hat, c, s0t, self.dp).mean() / scale
                loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()


class Exp3Bandit:
    """R3: Exp3 over the arms {W0, W1 s0.25, W2 h7, W3 h14}; only the chosen arm's realised revenue (recomputed from yesterday's
    actual s0 and price, identical to the executed schedule) is observed. Rewards are mapped to [0, 1] by a running mean / sd
    (0.5 + (r - mean) / (4 sd), clipped), gamma = 0.1, eta = sqrt(ln K / (K T))."""
    pairs = []; pending = None

    def __init__(self, battery, horizon, gamma=0.1, seed=0, time_limit=20.0):
        from bess.solvers import solve_exact
        from bess.battery import eta_of, project
        self._solve, self._project, self.eta_b = solve_exact, project, eta_of(battery)
        self.b, self.T, self.gamma, self.seed, self.tl = battery, int(horizon), float(gamma), int(seed), time_limit
        self.reset()

    def reset(self):
        self.arms = {"W0": None, "W1": HourBias(0.25), "W2": LevelCal(7), "W3": LevelScaleCal(14)}
        K = len(self.arms); self.w = np.ones(K); self.eta = np.sqrt(np.log(K) / (K * self.T)); self.rng = np.random.default_rng(self.seed)
        self.pending_arm = None; self.rewards = []; self.picks = {k: 0 for k in self.arms}

    def _rev(self, p, s0, y):
        r = self._solve(np.asarray(p, float), s0, self.b, terminal_value=0.0, time_limit=self.tl)
        a = r["actions"][:24] if r.get("actions") is not None else np.zeros(24)
        return float(-(y * self._project(np.asarray(a, float), s0, self.eta_b)).sum())

    def __call__(self, o, p_hat, **_):
        p = np.asarray(p_hat, float)
        if self.pending_arm is not None:
            i, probs, fc, s0 = self.pending_arm; y = np.asarray(o["past_realized_da_prices"], float)[:, 0]
            r = self._rev(fc, s0, y); self.rewards.append(r)
            mu = float(np.mean(self.rewards)); sd = float(np.std(self.rewards)) if len(self.rewards) > 1 else 0.0
            x = 0.5 if sd == 0 else float(np.clip(0.5 + (r - mu) / (4 * sd), 0.0, 1.0))
            self.w[i] *= np.exp(self.eta * x / probs[i]); self.w /= self.w.max()
        outs = {k: (p.copy() if a is None else a(o, p)) for k, a in self.arms.items()}
        K = len(self.w); probs = (1 - self.gamma) * self.w / self.w.sum() + self.gamma / K
        i = int(self.rng.choice(K, p=probs)); name = list(self.arms)[i]; self.picks[name] += 1
        self.pending_arm = (i, probs, outs[name], float(o["initial_energy"]))
        return outs[name]


def catalogue(b, horizon):
    return {"W1:s0.25": (lambda: HourBias(0.25), None), "W3:h14": (lambda: LevelScaleCal(14), None),
            "G2:hedge": (lambda: StrategyHedge(b, "hedge"), None),
            "R2:lr0.2": (lambda: SpoBias(b, 0.2), ["W1:s0.25"]), "R2:lr1.0": (lambda: SpoBias(b, 1.0), ["W1:s0.25"]),
            "R3:exp3": (lambda: Exp3Bandit(b, horizon, seed=0), ["G2:hedge"])}


def extra_of(wr):
    if isinstance(wr, SpoBias):
        return {"beta_final_mean": float(wr.beta.mean()), "beta_final_absmax": float(np.abs(wr.beta).max()), "n_steps": wr.n_steps}
    if isinstance(wr, Exp3Bandit):
        return {"picks": dict(wr.picks)}
    return {}


def gs_gates(market, days, b, raw_fn, rollout_fn):
    """GS: SpoBias with lr 0 reproduces W0 day by day; SPO+ subgradient at a perfect forecast is 0 on 20 random days."""
    w0_tot, w0_daily = rollout_fn(market, days, b, raw_fn)
    z_tot, z_daily = rollout_fn(market, days, b, raw_fn, SpoBias(b, 0.0))
    g = SpoBias(b, 1.0); rng = np.random.default_rng(0); worst = 0.0
    for d in rng.choice(days, size=min(20, len(days)), replace=False):
        y = market.price[int(d) + 7]; s0 = float(rng.choice([0.0, 2.5, 5.0]))
        grad = 2.0 * (g._sched(y, s0) - g._sched(2.0 * y - y, s0)); worst = max(worst, float(np.abs(grad).max()))
    return {"lr0_max_abs_daily": float(np.max(np.abs(np.asarray(z_daily) - np.asarray(w0_daily)))), "perfect_grad_max_abs": worst}
