"""S5b: online recalibration during the evaluation run, using the realized prices revealed daily.

Stateless variant: rebuild up to (7 - hist_days) labelled (features, price) pairs for the
preceding days from the nine inputs alone, and correct the forecaster's per-hour bias.
Stateful variant: keep a replay buffer across calls and take a few SGD steps per day.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .features import obs_to_inputs, stack_inputs, calendar_vector
from .train import predict_obs, to_torch


def past_day_obs(o, j):
    """Reconstruct the observation dict of day d-j (1 <= j) from today's inputs; needs j + k <= 7
    for a model with k history days. Calendar of d-j is derived by stepping back j days."""
    month, day, weekday = o["month"], o["day"], o["weekday"]
    lengths = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    for _ in range(j):
        day -= 1
        weekday = 7 if weekday == 1 else weekday - 1
        if day == 0:
            month = 12 if month == 1 else month - 1
            day = lengths[month - 1]
    sl = slice(j, 7)
    pf, pl, pp = o["past_net_load_forecasts"], o["past_realized_net_load"], o["past_realized_da_prices"]
    return dict(month=month, day=day, weekday=weekday, initial_energy=o["initial_energy"],
                days_remaining=o["days_remaining"] + j,
                net_load_forecast=pf[:, j - 1].reshape(24, 1),
                past_net_load_forecasts=pf[:, sl], past_realized_net_load=pl[:, sl],
                past_realized_da_prices=pp[:, sl]), pp[:, j - 1]


class BiasCorrected:
    """Stateless per-hour bias correction from the last m reconstructable days."""
    def __init__(self, forecast_fn, hist_days, shrink=0.5, m=None):
        self.f, self.k, self.shrink = forecast_fn, hist_days, shrink
        self.m = m or max(1, 7 - hist_days)

    def __call__(self, obs_list):
        out = []
        for o in obs_list:
            pairs = []
            for j in range(1, self.m + 1):
                if j + self.k > 7:
                    break
                po, truth = past_day_obs(o, j)
                # pad history to k days is already guaranteed by j + k <= 7
                po["past_net_load_forecasts"] = po["past_net_load_forecasts"][:, :7] if po["past_net_load_forecasts"].shape[1] >= self.k else None
                pairs.append((po, truth))
            preds_past = self.f([p for p, _ in pairs])            # (m,1,24,n)
            resid = np.mean([preds_past[i, 0, :, 0] - t for i, (_, t) in enumerate(pairs)], 0)
            pred = self.f([o])
            pred = pred.copy()
            pred[0, 0, :, 0] -= self.shrink * resid
            out.append(pred[0])
        return np.stack(out)


class OnlineFineTune:
    """Stateful: replay buffer of (features, price) pairs; a few SGD steps per day on a copy of the model."""
    def __init__(self, model, norm, cfg, lr=1e-4, steps=5, buffer=60, device="cpu"):
        import copy
        self.model = copy.deepcopy(model).to(device)
        self.norm, self.cfg, self.device = norm, cfg, device
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.steps, self.buffer_n = steps, buffer
        self.buffer = []          # list of (inputs dict, normalised price)
        self.pending = None       # inputs of the day whose price will be revealed tomorrow

    def _update(self):
        if len(self.buffer) < 4:
            return
        self.model.train()
        X = stack_inputs([b[0] for b in self.buffer[-self.buffer_n:]])
        y = torch.as_tensor(np.stack([b[1] for b in self.buffer[-self.buffer_n:]]), device=self.device)
        xt = to_torch(X, self.device)
        for _ in range(self.steps):
            self.opt.zero_grad()
            pred = self.model(xt)[:, 0, :, 0]
            loss = nn.functional.mse_loss(pred, y)
            loss.backward(); self.opt.step()
        self.model.eval()

    def __call__(self, obs_list):
        assert len(obs_list) == 1
        o = obs_list[0]
        if self.pending is not None:
            truth = (o["past_realized_da_prices"][:, 0] - self.norm["price_mean"]) / self.norm["price_std"]
            self.buffer.append((self.pending, truth.astype(np.float32)))
            self._update()
        self.pending = obs_to_inputs(o, self.cfg["hist_days"], self.norm)
        return predict_obs(self.model, self.norm, self.cfg, obs_list, self.device)


# ----------------------------------------------------------------------------- 150: stateful online wrappers
# Every wrapper below sees, on day d, only the nine legal inputs of day d plus its own state from earlier calls of the same
# run; the realised prices of day d-1 arrive through past_realized_da_prices[:, 0] on day d. State is per run (one object per
# consecutive-day rollout); `reset()` empties it. All of them map a raw day-0 forecast p_hat (24,) to an adjusted one.
def _ew_weights(n, half_life):
    age = np.arange(n)[::-1]                                     # oldest pair first in the list -> largest age
    return 0.5 ** (age / float(half_life))


class OnlineBase:
    def __init__(self):
        self.reset()

    def reset(self):
        self.pairs = []            # [(p_hat_raw (24,), y (24,))] for revealed days of this run, oldest first
        self.pending = None        # raw forecast of the most recent day whose price is not revealed yet
        self.last_date = None

    def observe(self, o):
        """Fold yesterday's realised price into the state (called at the start of every call)."""
        if self.pending is not None:
            y = np.asarray(o["past_realized_da_prices"], float)[:, 0]
            self.pairs.append((self.pending, y))
            self.pending = None
        self.last_date = (int(o["month"]), int(o["day"]))

    def adjust(self, p_hat):
        return p_hat

    def __call__(self, o, p_hat, **extra):
        self.observe(o)
        p = np.asarray(p_hat, float).copy()
        out = self.adjust(p, **extra) if extra else self.adjust(p)
        self.pending = p
        return np.asarray(out, float)


class HourBias(OnlineBase):
    """W1 (stateful form): p' = p_hat - shrink x mean per-hour residual (p_hat - y) of the last m revealed days of this run."""
    def __init__(self, shrink, m=5):
        self.shrink, self.m = float(shrink), int(m); super().__init__()

    def adjust(self, p):
        if not self.pairs:
            return p
        r = np.mean([ph - y for ph, y in self.pairs[-self.m:]], 0)
        return p - self.shrink * r


class HourBiasPlus(HourBias):
    """230: the hour-bias correction with optional increments. clip: every revealed residual is clipped per hour to [-clip, clip]
    before averaging. analog: an AnalogMember; order 'after' adds its increment mix x (analog forecast - p_hat) to the corrected forecast
    (the correction still learns from the residuals of p_hat alone), order 'before' corrects the mixed forecast instead. With clip None
    and analog None this is HourBias."""
    def __init__(self, shrink=0.25, m=5, clip=None, analog=None, order="after"):
        assert order in ("after", "before")
        self.clip = None if clip is None else float(clip); self.analog = analog; self.order = order; super().__init__(shrink, m)

    def reset(self):
        super().reset()
        if self.analog is not None:
            self.analog.reset()

    def adjust(self, p):
        if not self.pairs:
            return p
        res = [ph - y for ph, y in self.pairs[-self.m:]]
        if self.clip is not None:
            res = [np.clip(r, -self.clip, self.clip) for r in res]
        return p - self.shrink * np.mean(res, 0)

    def __call__(self, o, p_hat, **extra):
        p = np.asarray(p_hat, float)
        if self.analog is None:
            return super().__call__(o, p)
        mixed = np.asarray(self.analog(o, p), float)             # (1 - mix) p + mix x; the analog library grows inside this call
        if self.order == "before":
            return super().__call__(o, mixed)
        return super().__call__(o, p) + (mixed - p)


class LevelCal(OnlineBase):
    """W2: p' = p_hat - b, b = exponentially weighted mean (half-life in days) of the daily mean residual p_hat - y."""
    def __init__(self, half_life):
        self.h = float(half_life); super().__init__()

    def adjust(self, p):
        if not self.pairs:
            return p
        w = _ew_weights(len(self.pairs), self.h)
        r = np.array([(ph - y).mean() for ph, y in self.pairs])
        return p - float((w * r).sum() / w.sum())


class LevelScaleCal(OnlineBase):
    """W3: p' = mean(p_hat) - b + a (p_hat - mean(p_hat)); a = EW regression slope of the within-day deviations of y on those
    of p_hat, clipped to [0.7, 1.5]; b as LevelCal."""
    def __init__(self, half_life, a_lo=0.7, a_hi=1.5):
        self.h, self.lo, self.hi = float(half_life), a_lo, a_hi; super().__init__()

    def adjust(self, p):
        if not self.pairs:
            return p
        w = _ew_weights(len(self.pairs), self.h)
        r = np.array([(ph - y).mean() for ph, y in self.pairs]); b = float((w * r).sum() / w.sum())
        num = den = 0.0
        for wi, (ph, y) in zip(w, self.pairs):
            dp, dy = ph - ph.mean(), y - y.mean()
            num += wi * float(dp @ dy); den += wi * float(dp @ dp)
        a = float(np.clip(num / den, self.lo, self.hi)) if den > 0 else 1.0
        return p.mean() - b + a * (p - p.mean())


class NegCal:
    """W5 (stateless, fitted outside): p' = p_hat - c on hours with p_hat < thr."""
    def __init__(self, c, thr=0.0):
        self.c, self.thr = float(c), float(thr)

    def __call__(self, o, p_hat):
        p = np.asarray(p_hat, float).copy(); m = p < self.thr
        p[m] -= self.c
        return p


class ExpertSelect(OnlineBase):
    """W4: experts = named day-0 forecasts; each day score every expert by the counterfactual revenue its forecast would have
    earned yesterday (schedule from yesterday's actual start SoC, settled at yesterday's realised prices); the exponentially
    weighted score difference to the blend picks (mode 'ftl') or weights (mode 'hedge', softmax(score / tau)) today's forecast."""
    def __init__(self, battery, half_life, mode="ftl", tau=20.0, time_limit=20.0):
        from .solvers import solve_exact
        from .battery import eta_of, project
        self._solve, self._project, self.eta = solve_exact, project, eta_of(battery)
        self.b, self.h, self.mode, self.tau, self.tl = battery, float(half_life), mode, float(tau), time_limit
        super().__init__()

    def reset(self):
        super().reset()
        self.scores = []            # per revealed day: {expert: revenue - revenue_blend}
        self.pending_experts = None

    def observe(self, o):
        if self.pending_experts is not None:
            y = np.asarray(o["past_realized_da_prices"], float)[:, 0]
            fc, s0 = self.pending_experts
            rev = {}
            for k, p in fc.items():
                r = self._solve(np.asarray(p, float), s0, self.b, terminal_value=0.0, time_limit=self.tl)
                a = r["actions"][:24] if r.get("actions") is not None else np.zeros(24)
                rev[k] = float(-(y * self._project(np.asarray(a, float), s0, self.eta)).sum())
            self.scores.append({k: rev[k] - rev["blend"] for k in rev})
            self.pending_experts = None
        super().observe(o)

    def __call__(self, o, p_hat, experts=None):
        self.observe(o)
        fc = {"blend": np.asarray(p_hat, float), **{k: np.asarray(v, float) for k, v in (experts or {}).items()}}
        self.pending = fc["blend"]; self.pending_experts = (fc, float(o["initial_energy"]))
        if not self.scores:
            return fc["blend"].copy()
        w = _ew_weights(len(self.scores), self.h)
        S = {k: float(sum(wi * s.get(k, 0.0) for wi, s in zip(w, self.scores))) for k in fc}
        if self.mode == "ftl":
            best = max(S, key=lambda k: (S[k], k == "blend"))
            return fc[best].copy()
        z = np.array([S[k] / self.tau for k in fc]); z = np.exp(z - z.max()); z /= z.sum()
        return sum(zi * fc[k] for zi, k in zip(z, fc))


class GuardedFineTune:
    """W6: a few AdamW steps per day on copies of the member networks, MSE on the normalised price of the revealed days of this
    run (replay buffer), skipped on spike days (yesterday's max |price| above `guard` x the median of the previous 7 days'
    maxima). forecast(obs_list) averages the (fine-tuned) members like ForecastEnsemble."""
    def __init__(self, members, lr=1e-5, steps=3, guard=3.0, buffer=400, device="cpu"):
        import copy
        self.members = [(copy.deepcopy(m).to(device), n, c) for m, n, c in members]
        for m, _, _ in self.members:
            m.eval()
        self.opts = [torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4) for m, _, _ in self.members]
        self.steps, self.guard, self.buffer_n, self.device = steps, float(guard), buffer, device
        self.reset()

    def reset(self):
        self.buffer = []           # [(obs dict, y (24,))]
        self.pending = None
        self.n_updates = self.n_skipped = 0

    def observe(self, o):
        if self.pending is not None:
            pp = np.asarray(o["past_realized_da_prices"], float)
            y = pp[:, 0]
            med = float(np.median(np.abs(pp[:, 1:]).max(0))) if pp.shape[1] > 1 else float(np.abs(y).max())
            if np.abs(y).max() > self.guard * max(med, 1e-9):
                self.n_skipped += 1
            else:
                self.buffer.append((self.pending, y)); self._update(); self.n_updates += 1
            self.pending = None
        self.pending = o

    def _update(self):
        buf = self.buffer[-self.buffer_n:]
        if len(buf) < 2:
            return
        for (m, norm, cfg), opt in zip(self.members, self.opts):
            X = stack_inputs([obs_to_inputs(ob, cfg["hist_days"], norm, today_channels=cfg.get("today_channels"), hist_clip=cfg.get("hist_clip")) for ob, _ in buf])
            yt = torch.as_tensor(np.stack([(y - norm["price_mean"]) / norm["price_std"] for _, y in buf]), dtype=torch.float32, device=self.device)
            xt = to_torch(X, self.device)
            m.train()
            for _ in range(self.steps):
                opt.zero_grad()
                loss = nn.functional.mse_loss(m(xt)[:, 0, :, 0], yt)
                loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()

    @torch.no_grad()
    def forecast(self, obs_list):
        return np.mean([predict_obs(m, n, c, obs_list, self.device) for m, n, c in self.members], 0)


class StrategyHedge:
    """170 (G2): W4 machinery over strategies: experts = the current outputs of W1 s0.25, W2 h7 and W3 h14 on the raw blend; the raw
    blend is the 'blend' expert (W0). mode 'hedge' (softmax of EW counterfactual revenue / tau) or 'ftl'."""
    pairs = []; pending = None

    def __init__(self, battery, mode="hedge", tau=20.0, half_life=14):
        self.inner = ExpertSelect(battery, half_life, mode, tau=tau); self.reset()

    def reset(self):
        self.inner.reset(); self.ws = {"W1": HourBias(0.25), "W2": LevelCal(7), "W3": LevelScaleCal(14)}
        self.weight_log = []

    def __call__(self, o, p_hat, **_):
        e = {k: w(o, p_hat) for k, w in self.ws.items()}
        out = self.inner(o, p_hat, experts=e)
        if self.inner.scores:          # record today's weights / pick (same formula as ExpertSelect)
            w = _ew_weights(len(self.inner.scores), self.inner.h); keys = ["blend", *e]
            S = {k: float(sum(wi * s.get(k, 0.0) for wi, s in zip(w, self.inner.scores))) for k in keys}
            if self.inner.mode == "ftl":
                best = max(S, key=lambda k: (S[k], k == "blend")); self.weight_log.append({k: float(k == best) for k in keys})
            else:
                z = np.array([S[k] / self.inner.tau for k in keys]); z = np.exp(z - z.max()); z /= z.sum()
                self.weight_log.append(dict(zip(keys, map(float, z))))
        else:
            self.weight_log.append({"blend": 1.0})
        return out

    def mean_weights(self):
        keys = ["blend", "W1", "W2", "W3"]
        return {k: float(np.mean([d.get(k, 0.0) for d in self.weight_log])) for k in keys}


class SpoBias(OnlineBase):
    """180 (R2): p' = p_hat + beta, beta (24,) in $/MWh learned online by one SPO+ subgradient step per revealed day:
    beta <- clip(beta - lr x 2 (w*(y) - w*(2 (p_hat + beta) - y)), +-clip), with w* the exact schedule from that day's actual
    start SoC (the same surrogate as the SPO+ training loss in bess.dfl, settled on the realised price). lr = 0 is W0."""
    def __init__(self, battery, lr=0.2, clip=20.0, time_limit=20.0):
        from .solvers import solve_exact
        from .battery import eta_of, project
        self._solve, self._project, self.eta = solve_exact, project, eta_of(battery)
        self.b, self.lr, self.clip, self.tl = battery, float(lr), float(clip), time_limit
        super().__init__()

    def reset(self):
        super().reset(); self.beta = np.zeros(24); self.pending_s0 = None; self.pending_beta = None; self.n_steps = 0

    def _sched(self, c, s0):
        r = self._solve(np.asarray(c, float), s0, self.b, terminal_value=0.0, time_limit=self.tl)
        a = r["actions"][:24] if r.get("actions") is not None else np.zeros(24)
        return self._project(np.asarray(a, float), s0, self.eta)

    def observe(self, o):
        if self.pending is not None and self.pending_s0 is not None:
            y = np.asarray(o["past_realized_da_prices"], float)[:, 0]
            c_hat = self.pending + self.pending_beta
            grad = 2.0 * (self._sched(y, self.pending_s0) - self._sched(2.0 * c_hat - y, self.pending_s0))
            self.beta = np.clip(self.beta - self.lr * grad, -self.clip, self.clip); self.n_steps += 1
        super().observe(o)

    def __call__(self, o, p_hat, **_):
        self.observe(o)
        p = np.asarray(p_hat, float).copy()
        self.pending, self.pending_s0, self.pending_beta = p.copy(), float(o["initial_energy"]), self.beta.copy()
        return p + self.beta


class AnalogMember:
    """190 A:grow as a blend member: K nearest days by the standardised 24-h net-load-forecast shape (RMS distance in sd units, +1 if
    the weekend/weekday type differs); analog forecast = today's 7-day mean price profile + weighted mean of the neighbours'
    (price - their own 7-day mean), w ~ 1/(d + 0.1); output = (1 - mix) x p_hat + mix x analog forecast. The library starts from the
    stored training days (fc (n,24) net-load forecasts, weekend (n,), dev (n,24) price minus 7-day mean) and grows by one day per call
    with the days revealed in this run; the standardisation constants stay those of the stored library."""
    WEEKEND = (1, 7)

    def __init__(self, fc, weekend, dev, K=15, mix=0.15):
        self.fc0 = np.asarray(fc, float); self.we0 = np.asarray(weekend, float); self.dev0 = np.asarray(dev, float)
        assert self.fc0.shape == self.dev0.shape and self.fc0.shape[1] == 24 and len(self.we0) == len(self.fc0)
        self.mu, self.sd = self.fc0.mean(0), self.fc0.std(0) + 1e-9
        self.K, self.mix = int(K), float(mix); self.reset()

    def reset(self):
        self.Z = [(f - self.mu) / self.sd for f in self.fc0]; self.we = list(self.we0); self.dev = list(self.dev0)
        self.pend = None; self.pairs = []; self.pending = None

    @staticmethod
    def _key(o):
        return np.asarray(o["net_load_forecast"], float).reshape(24), float(int(o["weekday"]) in AnalogMember.WEEKEND), np.asarray(o["past_realized_da_prices"], float).mean(1)

    def __call__(self, o, p_hat, **_):
        if self.pend is not None:                                  # yesterday's price is now revealed: add that day to the library
            f, we, m7 = self.pend; y = np.asarray(o["past_realized_da_prices"], float)[:, 0]
            self.Z.append((f - self.mu) / self.sd); self.we.append(we); self.dev.append(y - m7)
        f, we, m7 = self._key(o); z = (f - self.mu) / self.sd
        d = np.sqrt(((np.stack(self.Z) - z) ** 2).mean(1)) + np.array([0.0 if w == we else 1.0 for w in self.we])
        nn_ = np.argsort(d)[:self.K]; w = 1.0 / (d[nn_] + 0.1); w /= w.sum()
        x = m7 + sum(wi * self.dev[i] for wi, i in zip(w, nn_))
        self.pend = (f, we, m7)
        return (1 - self.mix) * np.asarray(p_hat, float) + self.mix * x



# ----------------------------------------------------------------------------- 250: in-run decision-focused fine-tuning (deployable)
_DFL_SURROGATE = {"lossless": (1.0, 0.5), "lossy": (0.95, 0.0625)}        # (eta, grid step) of the SPO+ dispatch surrogate, as in training


class SpoFineTuneBlend:
    """In-run fine-tuning of the blend's member networks with the SPO+ loss, followed by an inner forecast wrapper (the hour-bias
    correction). Every day: the day revealed since the last call (its nine inputs, its realised price, its actual start SoC) joins
    a replay buffer (skipped when its peak |price| exceeds `guard` x the median peak of the six days before it), then `steps`
    AdamW steps on the last `buffer` days are taken on private copies of every member, the blend is recomputed on the tuned
    members and passed to `inner`. members: {alias: [(model, norm, cfg), ...]}; make_blend(members) -> f(obs) -> (24,) forecast.
    reset() restores the shipped weights, fresh optimisers and the seeded dropout stream, so a new run never inherits an old one.
    Updates run on one thread and consume a private torch RNG stream (kept in the object, so a snapshot copy replays exactly).
    minibatch: each step uses that many buffer days; the buffer is shuffled once a day and the steps take consecutive, non-overlapping
    slices of the shuffle (the same days for every member); with fewer buffer days than that, all of them (full batch).
    every: update on every k-th buffered day only. tune: aliases whose members are tuned (default all).
    time_guard = (share, total_seconds): no update on a day when the cumulative update time already exceeds
    share x total_seconds x (days seen / days of the run); the days of the run come from days_remaining at the first call.
    If an update fails, the object goes back to the shipped weights and stops tuning; the inner wrapper keeps running on the
    forecast it is handed. freeze_after: no updates after that many run days."""
    pairs = []; pending = None

    def __init__(self, members, make_blend, battery, inner=None, lr=1e-4, steps=3, guard=3.0, buffer=100, freeze_after=None, seed=0,
                 time_guard=None, minibatch=None, every=1, tune=None):
        import copy
        from .dfl import TorchGridDP
        self.members = {a: [(copy.deepcopy(m), n, c) for m, n, c in mem] for a, mem in members.items()}
        for mem in self.members.values():
            for m, _, _ in mem:
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(True)
        self.pristine = {a: [copy.deepcopy(m.state_dict()) for m, _, _ in mem] for a, mem in self.members.items()}
        eta, step = _DFL_SURROGATE[battery]; self.dp = TorchGridDP(eta, step, torch.device("cpu"))
        self.blend = make_blend(self.members); self.inner = inner
        self.lr, self.steps, self.guard, self.buffer_n, self.seed = float(lr), int(steps), float(guard), int(buffer), int(seed)
        self.freeze_after = None if freeze_after is None else int(freeze_after); self.time_guard = time_guard
        self.minibatch = None if minibatch is None else int(minibatch); self.every = max(1, int(every)); self.tune = list(self.members) if tune is None else list(tune)
        self.reset()

    def reset(self):
        for a, mem in self.members.items():
            for (m, _, _), sd in zip(mem, self.pristine[a]):
                m.load_state_dict(sd); m.eval()
        self.opts = {a: [torch.optim.AdamW(m.parameters(), lr=self.lr, weight_decay=1e-4) for m, _, _ in mem] for a, mem in self.members.items()}
        keep = torch.get_rng_state(); torch.manual_seed(self.seed); self.rng_state = torch.get_rng_state(); torch.set_rng_state(keep)
        self.buffer = []; self.s0s = []; self.prev = None          # prev = the obs of the latest call, waiting for its price
        self.n_days = self.n_updates = self.n_skipped = self.n_time_skips = self.n_failed = self.n_steps_days = 0
        self.update_s = 0.0; self.dead = False; self.run_days = None
        if self.inner is not None and hasattr(self.inner, "reset"):
            self.inner.reset()

    def gap(self):
        """Harness only: the next call is not the next calendar day. Weights and buffer stay; the unmatched day is dropped."""
        self.prev = None
        if self.inner is not None:
            self.inner.pending = None

    def _observe(self, o):
        if self.run_days is None:
            self.run_days = int(o["days_remaining"]) + 1
        if self.prev is not None:
            pp = np.asarray(o["past_realized_da_prices"], float); y = pp[:, 0]
            med = float(np.median(np.abs(pp[:, 1:]).max(0))) if pp.shape[1] > 1 else float(np.abs(y).max())
            if np.abs(y).max() > self.guard * max(med, 1e-9):
                self.n_skipped += 1
            else:
                self.buffer.append((self.prev, y)); self.s0s.append(float(self.prev["initial_energy"]))
                self.buffer = self.buffer[-self.buffer_n:]; self.s0s = self.s0s[-self.buffer_n:]
                self._update(); self.n_updates += 1
        self.prev = o; self.n_days += 1

    def _update(self):
        import time
        from .dfl import spo_plus
        if self.dead or self.steps <= 0 or len(self.buffer) < 2 or (self.freeze_after is not None and self.n_days >= self.freeze_after):
            return
        if self.n_updates % self.every != 0:                       # n_updates counts the buffered days so far (this one not yet)
            return
        if self.time_guard is not None and self.update_s > float(self.time_guard[0]) * float(self.time_guard[1]) * max(self.n_days, 1) / max(self.run_days or 1, 1):
            self.n_time_skips += 1
            return
        t0 = time.perf_counter(); threads = torch.get_num_threads(); keep = torch.get_rng_state()
        try:
            torch.set_num_threads(1); torch.set_rng_state(self.rng_state)
            buf = self.buffer; s0t = torch.as_tensor(self.s0s, dtype=torch.float32)
            c = torch.as_tensor(np.stack([y for _, y in buf]), dtype=torch.float32); n = len(buf); mb = self.minibatch
            idx = None
            if mb is not None and n > mb:
                perm = torch.randperm(n); idx = [perm[torch.arange(k * mb, (k + 1) * mb) % n] for k in range(self.steps)]
            for a in self.tune:
                for (m, norm, cfg), opt in zip(self.members[a], self.opts[a]):
                    X = stack_inputs([obs_to_inputs(ob, cfg["hist_days"], norm, today_channels=cfg.get("today_channels"), hist_clip=cfg.get("hist_clip")) for ob, _ in buf])
                    xt = to_torch(X, "cpu"); scale = float(norm["price_std"]) * 5.0
                    m.train()
                    for k in range(self.steps):
                        opt.zero_grad()
                        xb, cb, sb = (xt, c, s0t) if idx is None else ({kk: v[idx[k]] for kk, v in xt.items()}, c[idx[k]], s0t[idx[k]])
                        c_hat = m(xb)[:, 0, :, 0] * float(norm["price_std"]) + float(norm["price_mean"])
                        loss = spo_plus(c_hat, cb, sb, self.dp).mean() / scale
                        loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
                    m.eval()
            self.rng_state = torch.get_rng_state(); self.n_steps_days += 1
        except Exception:
            self.n_failed += 1; self.dead = True
            for a, mem in self.members.items():
                for (m, _, _), sd in zip(mem, self.pristine[a]):
                    m.load_state_dict(sd); m.eval()
        finally:
            torch.set_rng_state(keep); torch.set_num_threads(threads); self.update_s += time.perf_counter() - t0

    def __call__(self, o, p_hat, **_):
        self._observe(o)
        p = np.asarray(p_hat, float) if self.dead else np.asarray(self.blend(o), float)
        return p if self.inner is None else np.asarray(self.inner(o, p), float)
