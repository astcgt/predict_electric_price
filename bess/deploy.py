"""Deployment: build the nine-argument schedulers from saved_models/manifest.json (CPU only).

manifest = {"kind": "forecast"|"policy", "members": ["saved_models/m0.pt", ...],
            optional per-battery lists "members_lossless" / "members_lossy" (override "members" for that battery),
            "time_limit_s": 10, "horizon_used": 1, "terminal_value": 0.0,
            "online_bias_shrink": 0.0  (>0: stateless per-hour bias correction rebuilt from the nine inputs, bess.online),
            "mean7_blend": 0.0,       (w>0: forecast = w*mean7 + (1-w)*model)
            optional "combo": {battery: {"spec": <frozen bess.combo spec>, "members": {"tf03": [paths], "tlspo": [paths], ...}}}
            (080: the spec is rebuilt with bess.combo.build; its logical member names map to the listed files; no caching)}
Each member file: {"state": state_dict, "norm": {...}, "cfg": {...}}.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch

from .battery import P_MAX, S_MAX, eta_of, project, validate
from .features import obs_to_inputs, stack_inputs, target_to_price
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
    cache = {}
    def load(path):
        if path not in cache:
            cache[path] = _load_member(ROOT / path)
        return cache[path]
    members = {b: [load(m) for m in man.get(f"members_{b}", man.get("members", []))] for b in ("lossless", "lossy")}
    combos = {}
    for b, ent in man.get("combo", {}).items():
        from .combo import Context, build
        fns = {}
        for logical, paths in ent["members"].items():
            mem = [load(p) for p in paths]
            fns[logical] = (lambda obs_list, mem=mem: np.stack([_forecast(mem, o) for o in obs_list])[:, :, :, None])
        hist = max(cfg["hist_days"] for paths in ent["members"].values() for _, _, cfg in [load(p) for p in paths]) if ent["members"] else 2
        combos[b] = build(ent["spec"], Context(fns, hist_days=hist), b)
    return man, members, combos


def _forecast_fn(members, man):
    """obs_list -> (B,H,24,1) $ forecast, with the optional mean7 blend and online bias correction of the manifest."""
    def raw(obs_list):
        return np.stack([_forecast(members, o) for o in obs_list])[:, :, :, None]
    w = float(man.get("mean7_blend", 0.0))
    if w > 0:
        def blended(obs_list, raw=raw):
            m7 = np.stack([np.asarray(o["past_realized_da_prices"], float).mean(1) for o in obs_list])[:, None, :, None]
            p = raw(obs_list)
            return w * m7 + (1 - w) * p[:, :1] if p.shape[1] == 1 else np.concatenate([w * m7 + (1 - w) * p[:, :1], p[:, 1:]], 1)
        fn = blended
    else:
        fn = raw
    shrink = float(man.get("online_bias_shrink", 0.0))
    if shrink > 0:
        from .online import BiasCorrected
        fn = BiasCorrected(fn, max(cfg["hist_days"] for _, _, cfg in members), shrink=shrink)
    return fn


@torch.no_grad()
def _forecast(members, o, kind="forecast"):
    """Mean over members of the day-0 (and day-1 if available) price forecast, in $ (H,24)."""
    preds = []
    for model, norm, cfg in members:
        X = stack_inputs([obs_to_inputs(o, cfg["hist_days"], norm, today_channels=cfg.get("today_channels"), hist_clip=cfg.get("hist_clip"))])   # 090 E1 channels; 100 P5 clip
        out = model(to_torch(X, "cpu")).numpy()[0, :, :, 0]            # (H,24)
        tm = cfg.get("target_mode", "mean")
        if tm == "resid_mean7":
            out = out * norm["price_std"] + X["base"][0][None]
        else:
            out = target_to_price(out, norm, norm["price_mean"], tm)      # 100-P1 asinh inverse when needed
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
        man, all_members, combos = _manifest()
        members = all_members[battery]
        if battery in combos:
            kind, obj = combos[battery]
            if kind == "scheduler":
                a = np.asarray(obj(**o), dtype=float)
            else:
                p = obj([o])[0, 0, :, 0]
                r = solve_exact(p, s0, battery, terminal_value=0.0, time_limit=float(man.get("time_limit_s", 10)))
                if r.get("actions") is None:
                    r = GridDP(eta, 0.0125).solve(p, s0)
                a = np.asarray(r["actions"][:24], dtype=float)
        elif man.get("kind") == "policy":
            a = _policy_raw(members, o, battery)
        else:
            p = _forecast_fn(members, man)([o])[0, :, :, 0]             # (H,24)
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
