"""130 information ablation: a Market whose nine inputs are presented as they would be at a different information time
(prereg results/130_INFO_ABLATION_PREREGISTRATION.md). Training, prediction and the rollout all read inputs through obs();
settlement still uses the true prices of the target day, so only the information set changes.

  lag  : history window ends `lag` days earlier (lag 1 = decide on day k-1 for day k: realized days k-8..k-2)
  fc   : "target"   = the target day's own net-load forecast (what the evaluator gives us: cells ctrl, lag1_fc)
         "decision" = the forecast of the decision day k-lag (the newest one that exists on day k-lag: cell lag1)
         "none"     = the 7-day mean forecast profile of the window (no target-day information at all: cell nofc)
The target day's month / day / weekday are kept (tomorrow's date is known); hist_offset tells the dt channel how far the
window is shifted. Day 0 has no eighth prior day, so lag cells fall back to lag 0 there (fallback_days records it) and the
scoring script drops day 0 from every cell."""
from __future__ import annotations
import numpy as np
from bess.data import Market, N_HIST

FC_MODES = ("target", "decision", "none")


class InfoMarket(Market):
    def __init__(self, base: Market, lag=0, fc="target"):
        super().__init__(base.month, base.dom, base.dow, base.fc, base.load, base.price)
        assert lag in (0, 1, 2) and fc in FC_MODES, (lag, fc)
        self.lag, self.fc_src = int(lag), fc
        self.fallback_days = set()

    def obs(self, i, s0, days_remaining):
        j = max(int(i) - self.lag, 0)
        if j != int(i) - self.lag:
            self.fallback_days.add(int(i))
        o = Market.obs(self, j, s0, days_remaining)                       # the nine inputs as known on day j
        k = int(i) + N_HIST
        o["month"], o["day"], o["weekday"] = int(self.month[k]), int(self.dom[k]), int(self.dow[k])
        o["hist_offset"] = int(i) - j
        if self.fc_src == "target":
            o["net_load_forecast"] = self.fc[k].reshape(24, 1).copy()
        elif self.fc_src == "none":
            o["net_load_forecast"] = np.asarray(o["past_net_load_forecasts"], dtype=float).mean(1).reshape(24, 1).copy()
        return o                                                           # "decision": keep day j's own forecast


def wrap(market, info):
    return InfoMarket(market, lag=info.get("lag", 0), fc=info.get("fc", "target"))
