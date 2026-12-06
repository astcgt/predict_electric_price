"""Deployment: build the nine-argument schedulers from saved_models/manifest.json (CPU only).

manifest = {"kind": "forecast"|"policy", "members": ["saved_models/m0.pt", ...],
            "time_limit_s": 10, "horizon_used": 1, "terminal_value": 0.0, "online_bias_shrink": 0.0}
Each member file: {"state": state_dict, "norm": {...}, "cfg": {...}}.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch

from .battery import P_MAX, S_MAX, eta_of, project, validate
from .features import obs_to_inputs, stack_inputs
from .models import build_model
from .solvers import GridDP, solve_exact
from .train import to_torch

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def _load_member(path):
    st = torch.load(path, map_location="cpu", weights_only=False)
    cfg = st["cfg"]
    include_state = cfg.get("kind") == "policy" or cfg.get("include_state", False)
    n_out = len(cfg["quantiles"]) if cfg.get("quantiles") else cfg.get("n_out", 1)
    model = build_model({**cfg, "n_out": n_out}, include_state=include_state)
    model.load_state_dict(st["state"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, st["norm"], cfg


@lru_cache(maxsize=1)
def _manifest():
    man = json.loads((ROOT / "saved_models" / "manifest.json").read_text())
    members = [_load_member(ROOT / m) for m in man["members"]]
    return man, members


@torch.no_grad()
def _forecast(members, o, kind="forecast"):
    """Mean over members of the day-0 (and day-1 if available) price forecast, in $ (H,24)."""
    preds = []
    for model, norm, cfg in members:
        X = stack_inputs([obs_to_inputs(o, cfg["hist_days"], norm)])
        out = model(to_torch(X, "cpu")).numpy()[0, :, :, 0]            # (H,24)
        if cfg.get("target_mode", "mean") == "resid_mean7":
            out = out * norm["price_std"] + X["base"][0][None]
        else:
            out = out * norm["price_std"] + norm["price_mean"]
        preds.append(out[:1] if out.shape[0] == 1 else out)
    H = min(p.shape[0] for p in preds)
    return np.mean([p[:H] for p in preds], 0)


@torch.no_grad()
def _policy_raw(members, o, battery):
    outs = []
    for model, norm, cfg in members:
        cap = max(1, int(cfg.get("window", 7)) - 1)
        X = stack_inputs([obs_to_inputs(o, cfg["hist_days"], norm, dr_cap=cap)])
        outs.append((P_MAX * torch.tanh(model(to_torch(X, "cpu"))[:, 0, :, 0])).numpy()[0])
    return np.mean(outs, 0)


def _check_inputs(month, day, weekday, initial_energy, days_remaining, fc, pf, pl, pp):
    if not (1 <= int(month) <= 12 and 1 <= int(day) <= 31 and 1 <= int(weekday) <= 7):
        raise ValueError("bad calendar inputs")
    if not np.isfinite(initial_energy) or not -1e-6 <= float(initial_energy) <= S_MAX + 1e-6:
        raise ValueError("initial_energy outside [0,5]")
    for name, arr, shape in (("net_load_forecast", fc, (24,)), ("past_net_load_forecasts", pf, (24, 7)),
                             ("past_realized_net_load", pl, (24, 7)), ("past_realized_da_prices", pp, (24, 7))):
        if arr.shape != shape or not np.isfinite(arr).all():
            raise ValueError(f"{name} must be finite with shape {shape}")


def schedule(battery, month, day, weekday, initial_energy, days_remaining, net_load_forecast,
             past_net_load_forecasts, past_realized_net_load, past_realized_da_prices):
    eta = eta_of(battery)
    s0 = float(np.clip(float(initial_energy), 0.0, S_MAX))
    try:
        fc = np.asarray(net_load_forecast, dtype=float).reshape(24)
        pf = np.asarray(past_net_load_forecasts, dtype=float).reshape(24, 7)
        pl = np.asarray(past_realized_net_load, dtype=float).reshape(24, 7)
        pp = np.asarray(past_realized_da_prices, dtype=float).reshape(24, 7)
        _check_inputs(month, day, weekday, initial_energy, days_remaining, fc, pf, pl, pp)
        o = dict(month=int(month), day=int(day), weekday=int(weekday), initial_energy=s0,
                 days_remaining=int(max(0, int(days_remaining))), net_load_forecast=fc.reshape(24, 1),
                 past_net_load_forecasts=pf, past_realized_net_load=pl, past_realized_da_prices=pp)
        man, members = _manifest()
        if man.get("kind") == "policy":
            a = _policy_raw(members, o, battery)
        else:
            p = _forecast(members, o)                                   # (H,24)
            h = 1 if o["days_remaining"] == 0 else min(int(man.get("horizon_used", 1)), p.shape[0])
            tv = float(man.get("terminal_value", 0.0)) if o["days_remaining"] > 0 else 0.0
            r = solve_exact(p[:h].reshape(-1), s0, battery, terminal_value=tv, time_limit=float(man.get("time_limit_s", 10)))
            if r.get("actions") is None:
                r = GridDP(eta, 0.0125).solve(p[:h].reshape(-1), s0)
            a = np.asarray(r["actions"][:24], dtype=float)
        a = project(a, s0, eta)
        validate(a, s0, eta)
        return a.reshape(24, 1)
    except Exception:
        return np.zeros((24, 1))
