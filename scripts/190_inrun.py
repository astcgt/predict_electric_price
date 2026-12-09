"""190-S/F (prereg results/190_FRAME_SHIFT_COUPLING_PREREGISTRATION.md): the seasonal-shift testbed and the in-run learning candidates.
Tasks: 'S' one testbed run x battery (static, per-seed statics, matched references, periodic refits, wrappers, H / N / L / A, fine-tunes
on REV and STL), 'T' one cell of the staleness table (member set k on block t, static), 'I' one dev / forward fold x transform with
the family defaults. Writes results/190_frame/raw_inrun.json.
usage: python scripts/190_inrun.py [--procs 16] [--only S|T|I]
"""
from __future__ import annotations
import argparse, json, site, sys, time
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from lib100 import B, incumbent_specs
from lib150 import FoldSet, blend_fns, day0, oracle_daily, rollout, transformed
from lib180 import OnlineSPOFineTune
from lib190 import RUNS, Analog, HeadRidge, Renorm, RollingRidge, Segmented, library_days, load_set
from bess.data import load_market, split
from bess.online import GuardedFineTune, HourBias, LevelScaleCal, StrategyHedge
OUT = ROOT / "results/190_frame"; LAMS = (1000.0, 100.0, 10.0)
mean7 = lambda o: np.asarray(o["past_realized_da_prices"], float).mean(1)
_G = {}


def init():
    torch.set_num_threads(1); torch.manual_seed(0)
    _G["market"] = load_market(); _G["specs"] = {b: incumbent_specs()[b]["spec"] for b in B}; _G["devb"] = split()["dev_blocks"]


def per_block(daily, n_blocks):
    d = np.asarray(daily); L = len(d) // n_blocks
    return [float(d[i * L:(i + 1) * L].sum()) if i < n_blocks - 1 else float(d[i * L:].sum()) for i in range(n_blocks)]


def finetune_wrapper(spec, b, base, kind, lr):
    torch.manual_seed(0)
    fts = {a: (OnlineSPOFineTune(mem, b, lr=lr) if kind == "spo" else GuardedFineTune(mem, lr=lr)) for a, mem in base.items()}
    fn, _ = blend_fns(spec, {a: ft.members for a, ft in fts.items()}, b, cached=False)

    class FT:
        pairs = []; pending = None

        def reset(self_):
            pass

        def __call__(self_, o, p_hat):
            for ft in fts.values():
                ft.observe(o)
            return day0(fn, o)
    return FT(), fts


def candidates(mk, spec, b, base, lib, days, full):
    """name -> factory() of a fresh wrapper. full = every setting (testbed runs); else the family defaults only."""
    cat = {"H:all_l100": lambda: HeadRidge(base, 100.0).bind(spec, b), "N:load_a0.5": lambda: Renorm(base, "load", 0.5).bind(spec, b),
           "L:win": lambda: RollingRidge(mk, lib, days, mode="win"), "A:grow_K15": lambda: Analog(mk, lib, days, K=15)}
    if full:
        cat.update({"W1:s0.25": lambda: HourBias(0.25), "W3:h14": lambda: LevelScaleCal(14), "G2:hedge": lambda: StrategyHedge(b, "hedge"),
                    "H:gate_noupdate": lambda: HeadRidge(base, None).bind(spec, b), "N:gate_a0": lambda: Renorm(base, "load", 0.0).bind(spec, b)})
        for lam in LAMS:
            cat[f"H:all_l{lam:g}"] = lambda lam=lam: HeadRidge(base, lam).bind(spec, b)
            if b == "lossy":
                cat[f"H:mse_l{lam:g}"] = lambda lam=lam: HeadRidge(base, lam, only_mse=True).bind(spec, b)
        for kind in ("load", "price"):
            for a in (0.5, 1.0):
                cat[f"N:{kind}_a{a:g}"] = lambda kind=kind, a=a: Renorm(base, kind, a).bind(spec, b)
        for mode in ("glob", "w5", "win"):
            cat[f"L:{mode}"] = lambda mode=mode: RollingRidge(mk, lib, days, mode=mode)
        cat["L:win_alone"] = lambda: RollingRidge(mk, lib, days, mode="win", standalone=True)
        cat["L:glob_alone"] = lambda: RollingRidge(mk, lib, days, mode="glob", standalone=True)
        cat["L:frozen_alone"] = lambda: RollingRidge(mk, lib, days, mode="glob", standalone=True, grow=False)
        for K in (5, 15):
            cat[f"A:grow_K{K}"] = lambda K=K: Analog(mk, lib, days, K=K)
        cat["A:frozen_K15"] = lambda: Analog(mk, lib, days, K=15, grow=False)
        cat["A:grow_K15_alone"] = lambda: Analog(mk, lib, days, K=15, standalone=True)
        cat["A:frozen_K15_alone"] = lambda: Analog(mk, lib, days, K=15, standalone=True, grow=False)
    return cat


def run_S(run, b):
    t0 = time.time(); mk = _G["market"]; spec = _G["specs"][b]; R = RUNS[run]; blocks = R["blocks"]; nb = len(blocks)
    days = np.concatenate([np.asarray(_G["devb"][k]) for k in blocks]); assert np.all(np.diff(days) == 1)
    static = Segmented(mk, spec, b, blocks, [R["static"]] * nb); out = {"task": "S", "run": run, "battery": b, "n_days": int(len(days)), "cells": {}, "info": {}}

    def put(name, tot, daily, **extra):
        out["cells"][name] = {"total": float(tot), "per_block": per_block(daily, nb), **extra}

    put("W0", *rollout(mk, days, b, static))
    for s in (0, 1):
        put(f"W0:seed{s}", *rollout(mk, days, b, Segmented(mk, spec, b, blocks, [R["static"]] * nb, seeds=(s,))))
    put("matched", *rollout(mk, days, b, Segmented(mk, spec, b, blocks, R["matched"])))
    if "matched2" in R:
        put("matched_lobo", *rollout(mk, days, b, Segmented(mk, spec, b, blocks, R["matched2"])))
    for name, sets in R["refit"].items():
        put(f"F1:{name}", *rollout(mk, days, b, Segmented(mk, spec, b, blocks, sets)))
        put(f"F1:{name}+W1", *rollout(mk, days, b, Segmented(mk, spec, b, blocks, sets), HourBias(0.25)))
    put("mean7", *rollout(mk, days, b, mean7)); out["info"]["oracle_daily"] = float(oracle_daily(mk, days, b))
    base = load_set(spec, b, *R["static"]); lib = library_days(*R["static"])
    for name, factory in candidates(mk, spec, b, base, lib, days, True).items():
        w = factory(); tot, daily = rollout(mk, days, b, static, w); extra = {}
        if isinstance(w, HeadRidge):
            extra = {"max_rel_change": w.max_rel_change, "n_adapted": len(w.state)}
        put(name, tot, daily, **extra)
    if run in ("REV", "STL"):
        for name, kind in (("W6:mse_lr1e-4", "mse"), ("R1:spo_lr1e-4", "spo"), ("R1:spo_lr1e-4_rep", "spo")):
            w, fts = finetune_wrapper(spec, b, base, kind, 1e-4); tot, daily = rollout(mk, days, b, static, w)
            put(name, tot, daily, n_skipped=int(sum(ft.n_skipped for ft in fts.values()) // len(fts)))
    out["time_s"] = time.time() - t0; c = out["cells"]
    print(f"[S {run} {b}] W0 {c['W0']['total']:.0f} matched {c['matched']['total']:.0f} C {c['matched']['total'] - c['W0']['total']:+.0f} seeds {c['W0:seed0']['total'] - c['W0:seed1']['total']:+.0f} | "
          + " ".join(f"{k}={v['total'] - c['W0']['total']:+.0f}" for k, v in c.items() if k not in ("W0", "matched", "W0:seed0", "W0:seed1", "mean7") and "alone" not in k)
          + f" | alone vs mean7: " + " ".join(f"{k}={v['total'] - c['mean7']['total']:+.0f}" for k, v in c.items() if "alone" in k) + f" ({out['time_s']:.0f}s)", flush=True)
    return out


def run_T(k, t, b):
    mk = _G["market"]; spec = _G["specs"][b]; days = np.asarray(_G["devb"][t])
    tot, daily = rollout(mk, days, b, Segmented(mk, spec, b, (t,), [("fwd", f"fwd_{k}")]))
    return {"task": "T", "k": k, "t": t, "battery": b, "total": float(tot), "oracle_daily": float(oracle_daily(mk, days, b))}


def run_I(kind, fi, b, tname):
    t0 = time.time(); fs = _G.setdefault(f"fs_{kind}", FoldSet(kind)); fid, fname, days = fs.folds[fi]; mk = transformed(fs.market, tname); spec = fs.specs[b]
    members = fs.load_members(b, fname); fn, _ = blend_fns(spec, members, b); raw = lambda o: day0(fn, o)
    out = {"task": "I", "kind": kind, "fold": int(fid), "battery": b, "transform": tname, "cells": {}}
    tot, _ = rollout(mk, days, b, raw); out["cells"]["W0"] = float(tot)
    if tname == "identity":
        out["G0_ctrl_minus_stored"] = float(tot - fs.stored[b][fid])
    lib = library_days(kind, fname)
    for name, factory in candidates(mk, spec, b, members, lib, days, False).items():
        out["cells"][name] = float(rollout(mk, days, b, raw, factory())[0])
    out["oracle_daily"] = float(oracle_daily(mk, days, b)); out["time_s"] = time.time() - t0
    print(f"[I {kind} {fid} {b} {tname}] " + " ".join(f"{k}={v - out['cells']['W0']:+.0f}" for k, v in out["cells"].items() if k != "W0") + f" ({out['time_s']:.0f}s)", flush=True)
    return out


def dispatch(task):
    return {"S": run_S, "T": run_T, "I": run_I}[task[0]](*task[1:])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=16); ap.add_argument("--only", default=None); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [("S", r, b) for r in RUNS for b in ("lossy", "lossless")]
    tasks += [("I", kind, fi, b, tn) for kind, n in (("dev", 10), ("fwd", 7)) for fi in range(n) for b in B for tn in ("identity", "x0.7")]
    tasks += [("T", k, t, b) for t in range(4, 10) for k in range(3, t + 1) for b in B]
    if a.only:
        tasks = [t for t in tasks if t[0] == a.only]
    with Pool(a.procs, initializer=init) as pool:
        res = pool.map(dispatch, tasks, chunksize=1)
    name = "raw_inrun.json" if not a.only else f"raw_inrun_{a.only}.json"
    (OUT / name).write_text(json.dumps(res)); print("written", name, len(res), flush=True)


if __name__ == "__main__":
    main()
