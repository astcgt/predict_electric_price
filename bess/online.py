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
