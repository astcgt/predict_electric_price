"""170 harness additions (prereg results/170_ONLINE_SCREEN_PREREGISTRATION.md): gated level/scale calibration (G1), strategy-level
hedging over wrapper outputs (G2), the multi-block forward runs (fwd_t members rolled over calendar-contiguous blocks without
resetting state) and the candidate catalogue. Wrapper protocol as in 150: wrapper(o, p_hat[, experts])."""
from __future__ import annotations
import numpy as np
from bess.online import ExpertSelect, HourBias, LevelCal, LevelScaleCal, OnlineBase, StrategyHedge, _ew_weights

LONG_RUNS = {"long_3": (3, (3, 4, 5)), "long_6": (6, (6, 7, 8)), "long_4": (4, (4, 5)), "long_7": (7, (7, 8))}   # fwd_t members -> blocks


class GatedLevelScale(LevelScaleCal):
    """G1: W3 h14 applied only when the EW mean daily residual b is significant: |b| > z x se, se = EW sd / sqrt(n_eff)."""
    def __init__(self, z, half_life=14):
        self.z = float(z); super().__init__(half_life)

    def reset(self):
        super().reset(); self.n_open = 0; self.n_days = 0

    def adjust(self, p):
        self.n_days += 1
        if len(self.pairs) < 2:
            return p
        w = _ew_weights(len(self.pairs), self.h); w = w / w.sum()
        r = np.array([(ph - y).mean() for ph, y in self.pairs]); b = float((w * r).sum())
        var = float((w * (r - b) ** 2).sum()); n_eff = 1.0 / float((w ** 2).sum())
        se = np.sqrt(var / n_eff) if var > 0 else 0.0
        if abs(b) <= self.z * se or se == 0.0:
            return p
        self.n_open += 1
        return super().adjust(p)


def catalogue(b):
    """name -> (factory, needs_member_experts, components)"""
    return {"W1:s0.25": (lambda: HourBias(0.25), False, None), "W3:h14": (lambda: LevelScaleCal(14), False, None),
            "W4h:h14": (lambda: ExpertSelect(b, 14, "hedge", tau=20.0), True, None),
            "G1:z2": (lambda: GatedLevelScale(2.0), False, ["W3:h14"]), "G1:z3": (lambda: GatedLevelScale(3.0), False, ["W3:h14"]),
            "G2:hedge": (lambda: StrategyHedge(b, "hedge"), False, ["W1:s0.25", "W3:h14", "W4h:h14"]),
            "G2:ftl": (lambda: StrategyHedge(b, "ftl"), False, ["W1:s0.25", "W3:h14", "W4h:h14"])}


def extra_of(wr):
    if isinstance(wr, GatedLevelScale):
        return {"open_frac": wr.n_open / max(wr.n_days, 1)}
    if isinstance(wr, StrategyHedge):
        return {"mean_weights": wr.mean_weights()}
    return {}
