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
import os
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch

from .battery import FEAS_TOL, P_MAX, S_MAX, eta_of, project, validate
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
        combos[b] = build(ent["spec"], Context(fns, hist_days=hist), b) + (fns,)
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


def _scalar(x, name):
    """Evaluator scalars may arrive as Python numbers, numpy scalars or 1-element arrays; anything else is an error."""
    v = np.asarray(x, dtype=float).reshape(-1)
    if v.size != 1 or not np.isfinite(v[0]):
        raise ValueError(f"{name} must be one finite number, got {x!r}")
    return float(v[0])


def _check_inputs(month, day, weekday, initial_energy, fc, pf, pl, pp):
    if not (1 <= month <= 12 and 1 <= day <= 31 and 1 <= weekday <= 7):
        raise ValueError(f"bad calendar inputs month={month} day={day} weekday={weekday}")
    if not -1e-6 <= initial_energy <= S_MAX + 1e-6:
        raise ValueError(f"initial_energy {initial_energy} outside [0,5]")
    for name, arr, shape in (("net_load_forecast", fc, (24,)), ("past_net_load_forecasts", pf, (24, 7)),
                             ("past_realized_net_load", pl, (24, 7)), ("past_realized_da_prices", pp, (24, 7))):
        if arr.shape != shape or not np.isfinite(arr).all():
            raise ValueError(f"{name} must be finite with shape {shape}")


# ----------------------------------------------------------------------------- 150: online adaptation inside one evaluation run
# manifest "online" (or "online_lossless" / "online_lossy"): {"type": "hour_bias", "shrink": s, "m": 5} | {"type": "level",
# "half_life": h} | {"type": "level_scale", "half_life": h} | {"type": "neg", "c": c, "thr": t} | {"type": "expert", "half_life": h,
# "mode": "ftl"|"hedge", "tau": 20} | {"type": "strategy_hedge", "mode": "hedge"|"ftl", "tau": 20, "half_life": 14}
# (170: hedge over the outputs of the W1 / W2 / W3 wrappers and the raw forecast) | {"type": "spo_bias", "lr": 0.2, "clip": 20}
# (180: per-hour bias learned by SPO+ subgradient steps on the revealed days) | {"type": "analog_member", "K": 15, "mix": 0.15}
# (190: analog-day forecast from a stored library of training days that grows with the revealed days, mixed into the blend) |
# {"type": "spo_finetune", "lr": 1e-4, "steps": 3, "guard": 3.0, "buffer": 100, "minibatch": 25, "freeze_after": null, "time_guard": [0.4, 2400],
# "inner": {"type": "hour_bias", ...}} (250: SPO+ fine-tuning of private copies of the member networks on the revealed days; the
# inner wrapper runs on the tuned blend). The wrapper keeps state across the calls of one run (allowed by the handout: the algorithm may
# update its models with information supplied by the evaluator). The state is reset when the calls are not consecutive days
# (date or days_remaining), a repeated call with the same date replays from the snapshot taken before the first one (so repeated
# calls are deterministic), and any failure inside the wrapper falls back to the raw forecast and clears the state. Never zeros.
_ONLINE = {}
_ONLINE_FALLBACKS = {}
_MONTH_LEN = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def _next_days(m, d):
    """Possible (month, day) of the day after (m, d); both Feb 28 -> Feb 29 and Feb 28 -> Mar 1 are accepted."""
    out = []
    if d < _MONTH_LEN[m - 1]:
        out.append((m, d + 1))
    if d >= _MONTH_LEN[m - 1] or (m == 2 and d == 28):
        out.append((m % 12 + 1, 1))
    return out


def _make_online(spec, battery):
    from .online import ExpertSelect, HourBias, LevelCal, LevelScaleCal, NegCal, SpoBias, StrategyHedge
    t = spec["type"]
    if t == "hour_bias":
        if spec.get("clip") is not None:                                       # 230: residuals clipped per hour to [-clip, clip] before averaging
            from .online import HourBiasPlus
            return HourBiasPlus(spec.get("shrink", 0.25), spec.get("m", 5), clip=float(spec["clip"]))
        return HourBias(spec.get("shrink", 0.25), spec.get("m", 5))
    if t == "level":
        return LevelCal(spec.get("half_life", 7))
    if t == "level_scale":
        return LevelScaleCal(spec.get("half_life", 7))
    if t == "neg":
        return NegCal(spec["c"], spec.get("thr", 0.0))
    if t == "expert":
        return ExpertSelect(battery, spec.get("half_life", 14), spec.get("mode", "ftl"), spec.get("tau", 20.0))
    if t == "strategy_hedge":
        return StrategyHedge(battery, spec.get("mode", "hedge"), spec.get("tau", 20.0), spec.get("half_life", 14))
    if t == "spo_bias":
        return SpoBias(battery, spec.get("lr", 0.2), spec.get("clip", 20.0))
    if t == "analog_member":
        from .online import AnalogMember
        lib = np.load(ROOT / spec.get("library", "saved_models/analog_library.npz"))
        return AnalogMember(lib["fc"], lib["weekend"], lib["dev"], spec.get("K", 15), spec.get("mix", 0.15))
    if t == "spo_finetune":                                                    # 250: in-run SPO+ fine-tuning of private member copies
        from .combo import Context, build
        from .online import SpoFineTuneBlend
        man = _manifest()[0]; ent = man["combo"][battery]
        members = {logical: [_load_member(ROOT / p) for p in paths] for logical, paths in ent["members"].items()}   # fresh copies, not the cached ones

        def make_blend(mem):
            fns = {a: (lambda obs_list, m=m: np.stack([_forecast(m, o) for o in obs_list])[:, :, :, None]) for a, m in mem.items()}
            hist = max(cfg["hist_days"] for m in mem.values() for _, _, cfg in m)
            kind, obj = build(ent["spec"], Context(fns, hist_days=hist), battery)
            if kind != "forecast":
                raise ValueError("spo_finetune needs a forecast combo")
            return lambda o: np.asarray(obj([o])[0, 0, :, 0], dtype=float)
        inner = _make_online(spec["inner"], battery) if spec.get("inner") else None
        tg = spec.get("time_guard")
        return SpoFineTuneBlend(members, make_blend, battery, inner=inner, lr=spec.get("lr", 1e-4), steps=spec.get("steps", 3), guard=spec.get("guard", 3.0),
                                buffer=spec.get("buffer", 100), freeze_after=spec.get("freeze_after"), seed=spec.get("seed", 0),
                                time_guard=None if tg is None else (float(tg[0]), float(tg[1])), minibatch=spec.get("minibatch"),
                                every=spec.get("every", 1), tune=spec.get("tune"))
    raise ValueError(f"unknown online type {t}")


def _online_apply(battery, spec, o, p, fns):
    import copy
    key = (int(o["month"]), int(o["day"]), int(o["days_remaining"]))
    st = _ONLINE.get(battery)
    try:
        if st is None:
            st = _ONLINE[battery] = {"w": _make_online(spec, battery), "last": None, "snap": None}
        w = st["w"]
        if st["last"] is not None:
            if key == st["last"] and st["snap"] is not None:
                w = st["w"] = copy.deepcopy(st["snap"])                       # repeated call: replay from before the first one
            elif not (key[2] == st["last"][2] - 1 and key[:2] in _next_days(*st["last"][:2])):
                w.reset()                                                      # not the next day of the same run: new run
        st["snap"] = copy.deepcopy(w)
        if spec["type"] == "expert":
            from .combo import daytype_fn, mean7_fn
            ex = {"mean7": mean7_fn([o])[0, 0, :, 0], "daytype": daytype_fn([o])[0, 0, :, 0]}
            for name, f in fns.items():
                ex[name] = np.asarray(f([o])[0, 0, :, 0], dtype=float)
            q = w(o, p, experts=ex)
        else:
            q = w(o, p)
        st["last"] = key
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.shape != (24,) or not np.isfinite(q).all():
            raise FloatingPointError("online wrapper produced a bad forecast")
        return q
    except Exception:
        _ONLINE.pop(battery, None)                                             # explicit fallback: raw forecast, state cleared
        _ONLINE_FALLBACKS[battery] = _ONLINE_FALLBACKS.get(battery, 0) + 1     # counted so that a check can require zero
        if os.environ.get("BESS_ONLINE_STRICT"):                               # checks only: fail loudly instead of falling back
            raise
        return np.asarray(p, dtype=float)


def _solve(p, s0, battery, eta, man):
    """Exact daily LP/MILP on the forecast p; if HiGHS returns no solution at all, the grid DP (always feasible) solves it instead."""
    if not np.isfinite(p).all():
        raise FloatingPointError(f"non-finite price forecast for the {battery} battery: {p}")
    r = solve_exact(p, s0, battery, terminal_value=0.0, time_limit=float(man.get("time_limit_s", 10)))
    if r.get("actions") is None:
        r = GridDP(eta, 0.0125).solve(p, s0)
    return np.asarray(r["actions"][:24], dtype=float)


def schedule(battery, month, day, weekday, initial_energy, days_remaining, net_load_forecast,
             past_net_load_forecasts, past_realized_net_load, past_realized_da_prices):
    """Nine official inputs -> feasible (24,1) schedule. Errors are raised, not hidden: a broken package or malformed input
    fails visibly (the course Validator reports it) instead of silently trading zero."""
    eta = eta_of(battery)
    month, day, weekday = (int(_scalar(v, n)) for v, n in ((month, "month"), (day, "day"), (weekday, "weekday")))
    ie = _scalar(initial_energy, "initial_energy")
    dr = int(_scalar(days_remaining, "days_remaining"))
    fc = np.asarray(net_load_forecast, dtype=float).reshape(24)
    pf = np.asarray(past_net_load_forecasts, dtype=float).reshape(24, 7)
    pl = np.asarray(past_realized_net_load, dtype=float).reshape(24, 7)
    pp = np.asarray(past_realized_da_prices, dtype=float).reshape(24, 7)
    _check_inputs(month, day, weekday, ie, fc, pf, pl, pp)
    s0 = float(np.clip(ie, 0.0, S_MAX))
    o = dict(month=month, day=day, weekday=weekday, initial_energy=s0,
             days_remaining=max(0, dr), net_load_forecast=fc.reshape(24, 1),
             past_net_load_forecasts=pf, past_realized_net_load=pl, past_realized_da_prices=pp)
    man, all_members, combos = _manifest()
    members = all_members[battery]
    if battery in combos:
        kind, obj, fns = combos[battery]
        if kind == "scheduler":
            a = np.asarray(obj(**o), dtype=float)
        else:
            p = np.asarray(obj([o])[0, 0, :, 0], dtype=float)
            spec = man.get(f"online_{battery}", man.get("online"))
            if spec:
                p = _online_apply(battery, spec, o, p, fns)
            a = _solve(p, s0, battery, eta, man)
    elif man.get("kind") == "policy":
        a = _policy_raw(members, o, battery)
    else:
        p = _forecast_fn(members, man)([o])[0, :, :, 0]             # (H,24)
        h = 1 if o["days_remaining"] == 0 else min(int(man.get("horizon_used", 1)), p.shape[0])
        tv = float(man.get("terminal_value", 0.0)) if o["days_remaining"] > 0 else 0.0
        pv = p[:h].reshape(-1)
        if not np.isfinite(pv).all():
            raise FloatingPointError(f"non-finite price forecast for the {battery} battery")
        r = solve_exact(pv, s0, battery, terminal_value=tv, time_limit=float(man.get("time_limit_s", 10)))
        if r.get("actions") is None:
            r = GridDP(eta, 0.0125).solve(pv, s0)
        a = np.asarray(r["actions"][:24], dtype=float)
    if a.size < 24 or not np.isfinite(a[:24]).all():
        raise FloatingPointError(f"{battery}: scheduler produced a non-finite or short schedule")
    a = project(a.reshape(-1)[:24], s0, eta)        # sequential clip with a 1e-6 MWh interior margin
    validate(a, s0, eta, tol=FEAS_TOL)              # official tolerance 1e-7 (course announcement)
    return a.reshape(24, 1)
