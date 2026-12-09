"""Shared helpers for the 140 CPU wrappers (prereg results/140_CHAIN_PE_CYCLES_PREREGISTRATION.md): 130 out-of-fold forecasts of
the lag cells as 'tomorrow' forecasts, the tomorrow blend, PWL terminal values from a tomorrow forecast, margin (trade-bonus)
schedulers and the one-fill-capped scheduler of scripts/130_diag.py."""
from __future__ import annotations
import importlib.util, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
from lib100 import B, Blend, tomorrow_daytype_anchor
from bess.battery import P_MAX, S_MAX, eta_of, project
from bess.solvers import GridDP, solve_exact, solve_lp, solve_milp


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


T100 = _load("t100", "scripts/100_terminal.py")          # KNOTS, knot_idx, concave_from_increments, STEP
D130 = _load("d130", "scripts/130_diag.py")              # solve_capped, ONE_FILL_MWH
KNOTS, STEP = T100.KNOTS, T100.STEP
# weights of the tomorrow blend (prereg A1): lossless = incumbent weights; lossy = tl_spo_a0.5 (no lag cell) replaced by dfl_44
TOMORROW_W = {"lossless": {"dfl_44": 0.375, "e5fourier_dfl": 0.5, "anchor": 0.125},
              "lossy": {"dfl_44": 0.375, "e1full_mse": 0.375, "anchor": 0.25}}


def oof_130(cell_name, n_folds=10, seeds=(0, 1)):
    """(282,24) /ens out-of-fold forecasts of a 130 cell, fold order = lib100.Blend.days order."""
    dirs = json.load(open(ROOT / "results/130_info/configs/dirs.json")); d = ROOT / dirs[cell_name]
    return np.concatenate([np.mean([np.load(d / f"dev_fold_{i}_seed{s}_pred.npy") for s in seeds], 0) for i in range(n_folds)])


def tomorrow_forecasts(blend, b, cell):
    """Forecast of day d+1 available on day d for every blend row (NaN where d+1 is not in the same block): members = 130 cell
    '<backbone>__<cell>' predictions for day d+1, anchor = tomorrow's day-type mean of the revealed 7 days."""
    w = TOMORROW_W[b]; n = len(blend.days)
    row_of = {int(d): r for r, d in enumerate(blend.days)}
    mem = {k: oof_130(f"{k}__{cell}") for k in w if k != "anchor"}
    TM = np.full((n, 24), np.nan)
    for r, d in enumerate(blend.days):
        nxt = row_of.get(int(d) + 1)
        if nxt is None or blend.fold_of[nxt] != blend.fold_of[r]:
            continue
        TM[r] = sum(w[k] * mem[k][nxt] for k in mem) + w["anchor"] * tomorrow_daytype_anchor(blend.obs[r])
    return TM


def terminal_from_prices(dp, kidx, prices, lam):
    """lam x concavified DP value function of a 24-h price vector at the 5 knots (100-T machinery)."""
    V = dp.values(np.asarray(prices, dtype=float))
    return lam * T100.concave_from_increments(np.diff(V[kidx]), dp)


def schedule_pwl(p, s0, b, Vk):
    eta = eta_of(b); pwl = None if Vk is None else (KNOTS, Vk)
    sol = solve_lp(p, s0, terminal_pwl=pwl, time_limit=20.0) if b == "lossless" else solve_milp(p, s0, terminal_pwl=pwl)
    a = sol["actions"][:24] if sol.get("actions") is not None else np.zeros(24)
    return project(np.asarray(a, dtype=float), s0, eta)


def schedule_48h(p_today, p_tomorrow, s0, b):
    sol = solve_exact(np.r_[p_today, p_tomorrow], s0, b, time_limit=60.0)
    a = sol["actions"][:24] if sol.get("actions") is not None else np.zeros(24)
    return project(np.asarray(a, dtype=float), s0, eta_of(b))


def solve_margin(prices, s0, b, m):
    """Trade bonus m >= 0 $/MWh: buy at p - m, sell at p + m (the reverse of Exp22 Q3). m = 0 is the original problem.
    Both batteries go through the exclusive-mode MILP (lossless with eta = 1): a split c/d LP would collect the bonus by charging
    and discharging in the same hour."""
    p = np.asarray(prices, dtype=float).reshape(-1); eta = eta_of(b)
    sol = solve_milp(p + m, s0, eta=eta, prices_charge=p - m)
    a = sol["actions"][:24] if sol.get("actions") is not None else np.zeros(24)
    return project(np.asarray(a, dtype=float), s0, eta)


def sharpen(p, k):
    m = p.mean(); return m + k * (p - m)


def fold_rollout(market, blend, b, days, day_fn):
    from bess.evaluator import run_rollout
    r = run_rollout(lambda **o: day_fn(o), market, days, b)
    return r
