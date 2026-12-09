"""160 harness additions (prereg results/160_FOURIER_COMBOS_PREREGISTRATION.md) on top of lib150: Fourier experts (stateless F1,
stateful F1s, residual F2), simple experts (mean7 / lag7 standalone), wrapper composition (Chain), calibrated-expert hedging (C1),
expanded-expert hedging (C3) and the R2 member directories (C5). All wrappers follow the 150 protocol: wrapper(o, p_hat[, experts])."""
from __future__ import annotations
import numpy as np
from lib150 import DEV_DIRS, FWD_DIRS
from bess.fourier import extrapolate, hist_from_obs
from bess.online import ExpertSelect, HourBias, LevelScaleCal, OnlineBase

F1_GRID = [(kd, kw, tr) for kd in (2, 3, 5) for kw in (0, 1) for tr in (0, 1)]
F1_DEFAULT = (3, 1, 0)
F2_GRID = [((2, 0), 5, 0.25), ((4, 0), 5, 0.25), ((2, 1), 5, 0.25), ((2, 0), None, 0.25), ((4, 0), None, 0.25), ((2, 1), None, 0.25),
           ((2, 0), None, 0.5)]
R2_DEV_DIRS = {**DEV_DIRS, "cbest": {b: "100_robust/dfl_44__r2_aug" for b in ("lossless", "lossy")},
               "ebest": {"lossless": "100_robust/e5fourier_dfl__r2_aug", "lossy": "100_robust/e1full_mse__r2_aug"}}
R2_FWD_DIRS = {**FWD_DIRS, "cbest": {b: "120_r2_forward/dfl_44__r2_aug" for b in ("lossless", "lossy")},
               "ebest": {"lossless": "120_r2_forward/e5fourier_dfl__r2_aug", "lossy": "120_r2_forward/e1full_mse__r2_aug"}}


def f1_name(cfg):
    kd, kw, tr = cfg
    return f"kd{kd}_kw{kw}_tr{tr}"


class Stateless:
    """Base for wrappers without state (so Chain / rollout can call reset)."""
    pairs = []; pending = None

    def reset(self):
        pass


class FourierExpert(Stateless):
    """F1: truncated Fourier extrapolation of the seven revealed days; w = 1 standalone, else the mix (1-w) p_hat + w f."""
    def __init__(self, cfg=F1_DEFAULT, w=1.0):
        self.kd, self.kw, self.tr = cfg; self.w = float(w)

    def forecast(self, o):
        return extrapolate(hist_from_obs(o), self.kd, self.kw, bool(self.tr))

    def __call__(self, o, p_hat, **_):
        f = self.forecast(o)
        return f if self.w >= 1.0 else (1 - self.w) * np.asarray(p_hat, float) + self.w * f


class FourierStateful(OnlineBase):
    """F1s: the window grows with the run (seven days before the run + every revealed day of it, at most 35 days)."""
    def __init__(self, cfg=F1_DEFAULT, w=1.0, max_days=35):
        self.kd, self.kw, self.tr = cfg; self.w = float(w); self.max_days = int(max_days); super().__init__()

    def reset(self):
        super().reset(); self.hist = None

    def forecast(self, o):
        pp = hist_from_obs(o)
        if self.hist is None:
            self.hist = pp.copy()
        else:
            self.hist = np.vstack([self.hist, pp[-1:]])[-self.max_days:]
            assert np.allclose(self.hist[-7:], pp), "run not consecutive: observation window disagrees with the kept history"
        return extrapolate(self.hist, self.kd, self.kw, bool(self.tr))

    def __call__(self, o, p_hat, **_):
        self.observe(o); f = self.forecast(o)
        p = np.asarray(p_hat, float); self.pending = p.copy()
        return f if self.w >= 1.0 else (1 - self.w) * p + self.w * f


class FourierResidual(OnlineBase):
    """F2: Fourier extrapolation (no trend) of the per-hour residuals p_hat - y of the last m revealed days (m None = all);
    p' = p_hat - shrink x r_hat. With the full daily harmonic set this is HourBias (W1) on the same window."""
    def __init__(self, harmonics=(2, 0), m=None, shrink=0.25):
        self.kd, self.kw = harmonics; self.m = m; self.s = float(shrink); super().__init__()

    def adjust(self, p):
        if not self.pairs:
            return p
        R = np.stack([ph - y for ph, y in (self.pairs if self.m is None else self.pairs[-self.m:])])
        return p - self.s * extrapolate(R, self.kd, self.kw, False)


class SimpleExpert(Stateless):
    """mean7 or lag7 standalone (the degenerate Fourier comparators)."""
    def __init__(self, kind):
        self.kind = kind

    def __call__(self, o, p_hat, **_):
        pp = np.asarray(o["past_realized_da_prices"], float)
        return pp.mean(1) if self.kind == "mean7" else pp[:, 6].copy()


class Chain:
    """Apply wrappers in order; each keeps its own state (pending = its own input). Experts are passed to ExpertSelect-type stages."""
    pairs = []; pending = None

    def __init__(self, *stages):
        self.stages = stages

    def reset(self):
        for s in self.stages:
            s.reset()

    def __call__(self, o, p_hat, experts=None):
        q = np.asarray(p_hat, float)
        for s in self.stages:
            q = s(o, q, experts=experts) if isinstance(s, (ExpertSelect, CalibratedHedge, ExpandedHedge)) else s(o, q)
        return q


class CalibratedHedge:
    """C1: every expert (and the blend) passes through its own LevelScaleCal(h) state before the hedge weighs them."""
    pairs = []; pending = None

    def __init__(self, battery, half_life=14, tau=20.0):
        self.h = half_life; self.inner = ExpertSelect(battery, 14, "hedge", tau=tau); self.reset()

    def reset(self):
        self.cals = {}; self.inner.reset()

    def cal(self, k):
        if k not in self.cals:
            self.cals[k] = LevelScaleCal(self.h)
        return self.cals[k]

    def __call__(self, o, p_hat, experts=None):
        q = self.cal("blend")(o, p_hat)
        ce = {k: self.cal(k)(o, v) for k, v in (experts or {}).items()}
        return self.inner(o, q, experts=ce)


class ExpandedHedge:
    """C3: W4h hedge whose expert set also holds F1 (default), F1s (no trend) and the W3 h14-calibrated blend."""
    pairs = []; pending = None

    def __init__(self, battery, tau=20.0):
        self.inner = ExpertSelect(battery, 14, "hedge", tau=tau); self.f1 = FourierExpert(F1_DEFAULT); self.reset()

    def reset(self):
        self.inner.reset(); self.f1s = FourierStateful(F1_DEFAULT); self.w3 = LevelScaleCal(14)

    def __call__(self, o, p_hat, experts=None):
        e = dict(experts or {})
        e["f1"] = self.f1(o, p_hat); e["f1s"] = self.f1s(o, p_hat); e["blend_w3"] = self.w3(o, p_hat)
        return self.inner(o, p_hat, experts=e)


def catalogue(b):
    """name -> (factory, needs_experts, components). Components name the single-strategy cells a combination is judged against."""
    cat = {"mean7": (lambda: SimpleExpert("mean7"), False, None), "lag7": (lambda: SimpleExpert("lag7"), False, None),
           "W1:s0.25": (lambda: HourBias(0.25), False, None), "W1:s0.25_all": (lambda: HourBias(0.25, m=10 ** 6), False, None),
           "W3:h14": (lambda: LevelScaleCal(14), False, None), "W4h:h14": (lambda: ExpertSelect(b, 14, "hedge", tau=20.0), True, None),
           "F1:default": (lambda: FourierExpert(F1_DEFAULT), False, None)}
    for w in (0.1, 0.2, 0.3):
        cat[f"F1mix:w{w}"] = (lambda w=w: FourierExpert(F1_DEFAULT, w), False, None)
    for tr in (0, 1):
        cat[f"F1s:tr{tr}"] = (lambda tr=tr: FourierStateful((3, 1, tr)), False, None)
    cat["F1smix:w0.2"] = (lambda: FourierStateful(F1_DEFAULT, 0.2), False, None)
    for harm, m, s in F2_GRID:
        cat[f"F2:kd{harm[0]}_kw{harm[1]}_m{'all' if m is None else m}_s{s}"] = (lambda harm=harm, m=m, s=s: FourierResidual(harm, m, s), False, None)
    cat["C1:W3h14>W4h"] = (lambda: CalibratedHedge(b), True, ["W3:h14", "W4h:h14"])
    cat["C2:W3h14>W1s0.25"] = (lambda: Chain(LevelScaleCal(14), HourBias(0.25)), False, ["W3:h14", "W1:s0.25"])
    cat["C3:W4h+F1+F1s+W3"] = (lambda: ExpandedHedge(b), True, ["W4h:h14", "F1:default", "F1s:tr0", "W3:h14"])
    cat["C4:F2>W3h14"] = (lambda: Chain(FourierResidual((2, 0), None, 0.25), LevelScaleCal(14)), False, ["F2:kd2_kw0_mall_s0.25", "W3:h14"])
    return cat
