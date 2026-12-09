"""Shared harness for 150 (prereg results/150_LOSSY_GAP_PREREGISTRATION.md): the shipped blends rebuilt from the per-fold member
checkpoints through bess.combo (the deploy path), re-inferred on CPU under an affine price transform, and rolled out block by
block with an online wrapper applied to the day-0 forecast. Two fold sets: 'dev' (10 leave-one-block-out folds, 282 days) and
'fwd' (7 forward folds, 198 days, members trained only on earlier blocks)."""
from __future__ import annotations
import dataclasses, glob, json, re
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
from lib100 import B, incumbent_specs, incumbent_fold_totals, rollout_custom
import bess.combo as C
from bess.battery import eta_of, project
from bess.data import cv_folds, load_market, split
from bess.online import ExpertSelect, GuardedFineTune, HourBias, LevelCal, LevelScaleCal, NegCal
from bess.solvers import solve_exact

TRANSFORMS = {"identity": (1.0, 0.0), "x0.7": (0.7, 0.0), "x1.5": (1.5, 0.0), "+20": (1.0, 20.0), "+50": (1.0, 50.0)}
SEEDS = (0, 1)
# alias -> {battery: results dir} ; the shipped specs name their members cbest / ebest / tlspo
DEV_DIRS = {"cbest": {"lossless": "90c_hpsearch/dfl_44", "lossy": "90c_hpsearch/dfl_44"},
            "ebest": {"lossless": "90e_embed/e5fourier_dfl", "lossy": "90e_embed/e1full_mse"},
            "tlspo": {"lossless": "21_s2b/tl_spo_a0", "lossy": "21_s2b/tl_spo_a0.5"}}
FWD_DIRS = {"cbest": {"lossless": "100_forward/dfl_44", "lossy": "100_forward/dfl_44"},
            "ebest": {"lossless": "100_forward/e5fourier_dfl", "lossy": "100_forward/e1full_mse"},
            "tlspo": {"lossy": "100_forward/tl_spo_a0.5"}}
EXPERT_NAME = {"cbest": "dfl_44", "ebest": {"lossless": "e5fourier_dfl", "lossy": "e1full_mse"}, "tlspo": "tl_spo_a0.5"}


def rdir(exp_name):
    exp, name = exp_name.split("/")
    hits = [p for p in glob.glob(str(ROOT / "results" / exp / f"{name}_*")) if re.search(rf"/{re.escape(name)}_[0-9a-f]{{8}}$", p)]
    assert len(hits) == 1, (exp_name, hits)
    return Path(hits[0])


class FoldSet:
    def __init__(self, kind):
        assert kind in ("dev", "fwd")
        self.kind = kind; self.market = load_market()
        if kind == "dev":
            self.folds = [(i, f"dev_fold_{i}", np.asarray(te)) for i, (_, te) in enumerate(cv_folds())]
            inc = incumbent_fold_totals()
            self.stored = {b: {i: inc[b][f"dev_fold_{i}/ens"] for i, _, _ in self.folds} for b in B}
            self.dirs = DEV_DIRS
        else:
            blocks = split()["dev_blocks"]
            self.folds = [(t, f"fwd_{t}", np.asarray(blocks[t])) for t in range(3, 10)]
            rows = json.load(open(ROOT / "results/100_forward/forward.json"))["rows"]["incumbent"]
            self.stored = {b: {t: rows[f"fwd_{t}/ens/{b}"] for t, _, _ in self.folds} for b in B}
            self.dirs = FWD_DIRS
        self.specs = {b: incumbent_specs()[b]["spec"] for b in B}

    def aliases(self, b):
        return [p["name"] for p in self.specs[b]["parts"] if p["type"] == "member"]

    def load_members(self, b, fname):
        """alias -> [(model, norm, cfg) per seed]"""
        return {a: C.load_members(rdir(self.dirs[a][b]), fname, SEEDS) for a in self.aliases(b)}


def transformed(market, tname):
    a, c = TRANSFORMS[tname]
    return dataclasses.replace(market, price=a * market.price + c)


def blend_fns(spec, members, b, cached=True):
    """(blend_fn, {alias: member_fn}) on obs lists, (B,H,24,1) $; members are ForecastEnsembles (optionally memoised)."""
    fns = {}
    for a, mem in members.items():
        f = C.ForecastEnsemble(mem)
        fns[a] = C.CachedForecast(f) if cached else f
    kind, fn = C.build(spec, C.Context(fns, hist_days=2), b)
    assert kind == "forecast"
    return fn, fns


def day0(fn, o):
    return np.asarray(fn([o])[0, 0, :, 0], float)


def schedule(p, s0, b, time_limit=20.0):
    r = solve_exact(np.asarray(p, float), s0, b, terminal_value=0.0, time_limit=time_limit)
    a = r["actions"][:24] if r.get("actions") is not None else np.zeros(24)
    return project(np.asarray(a, float), s0, eta_of(b))


def rollout(market, days, b, forecast_of_day, wrapper=None, experts_of_day=None, log=None):
    """Consecutive-day rollout; forecast_of_day(o) -> raw (24,) forecast; wrapper(o, p_hat[, experts]) -> adjusted forecast.
    Returns (total, daily list, n_days)."""
    if wrapper is not None and hasattr(wrapper, "reset"):
        wrapper.reset()
        assert not getattr(wrapper, "pairs", []) and getattr(wrapper, "pending", None) is None   # G1: state empty at run start
    rec = {"adj_minus_raw_mean": []}

    def day_fn(o):
        p = forecast_of_day(o)
        if wrapper is None:
            q = p
        elif experts_of_day is not None:
            q = wrapper(o, p, experts=experts_of_day(o))
        else:
            q = wrapper(o, p)
        rec["adj_minus_raw_mean"].append(float(np.mean(q - p)))
        return schedule(q, float(o["initial_energy"]), b)

    r = rollout_custom(market, days, b, day_fn)
    if log is not None:
        log.update(rec)
    return r["total"], r["daily"]


def oracle_daily(market, days, b):
    """Daily perfect-foresight rollout (the G2 ceiling for a consecutive run)."""
    def day_fn(o):
        k = int(np.where((market.month == o["month"]) & (market.dom == o["day"]))[0][-1])
        return schedule(market.price[k], float(o["initial_energy"]), b)
    return rollout_custom(market, days, b, day_fn)["total"]


def wrapper_catalogue(b, members_uncached=None):
    """name -> factory() of a fresh wrapper (rebuilt per rollout). W1 is the stateful per-hour bias on the run's own revealed days:
    the stateless deploy form (BiasCorrected, reconstructing past days from the nine inputs) cannot serve the lossy blend because
    e1full_mse's today channels need all seven history columns. W5 needs the nested constant (NegCal, fitted in 150_online.py)."""
    cat = {"W1:s0.25": lambda: HourBias(0.25), "W1:s0.5": lambda: HourBias(0.5),
           "W2:h3": lambda: LevelCal(3), "W2:h7": lambda: LevelCal(7), "W2:h14": lambda: LevelCal(14),
           "W3:h7": lambda: LevelScaleCal(7), "W3:h14": lambda: LevelScaleCal(14),
           "W4f:h7": lambda: ExpertSelect(b, 7, "ftl"), "W4f:h14": lambda: ExpertSelect(b, 14, "ftl"),
           "W4h:h14": lambda: ExpertSelect(b, 14, "hedge", tau=20.0)}
    return cat


def neg_bias(P, Y, thr):
    """Mean (forecast - truth) over hours with forecast < thr; 0 when there are none."""
    m = P < thr
    return float((P[m] - Y[m]).mean()) if m.any() else 0.0
