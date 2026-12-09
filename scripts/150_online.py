"""150 (prereg results/150_LOSSY_GAP_PREREGISTRATION.md): online-adaptation and shift-robustness candidates W0-W6 on the shipped
blends, two fold sets (dev 10 folds / fwd 7 folds) x five affine price transforms x two batteries. Per (fold set, fold) task:
re-infer the members under each transform, roll the block out with every wrapper, record totals, per-day revenue and the G1/G2
gates. W5's nested constant is fitted on the other folds' transformed forecasts (pass 1 over all folds, no rollout).
Writes results/150_online/{raw_<kind>.json, table.json}.
usage: python scripts/150_online.py [--kind dev|fwd|both] [--procs N] [--no-w6] [--folds 0,1]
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
torch.set_num_threads(1)
from lib100 import B
from lib150 import (EXPERT_NAME, FoldSet, SEEDS, TRANSFORMS, blend_fns, day0, neg_bias, oracle_daily, rollout, transformed,
                    wrapper_catalogue)
from bess.online import GuardedFineTune
import bess.combo as C
OUT = ROOT / "results/150_online"; OUT.mkdir(exist_ok=True)
TOL = 0.01
Y = {"dev": {"lossless": 110.84513580982457, "lossy": 100.0}, "fwd": {"lossless": 260.3760598960507, "lossy": 211.0}}
W5_THR = (0.0, 5.0); W6 = {"W6:lr1e-5": 1e-5, "W6:lr1e-4": 1e-4}; W6_T = ("identity", "+50")
_G = {}


def init(kind):
    _G["fs"] = FoldSet(kind)


def pass1(args):
    """Transformed blend day-0 forecasts and truths of one fold (for the nested W5 constants)."""
    fi, tname = args
    fs = _G["fs"]; _, fname, days = fs.folds[fi]; mk = transformed(fs.market, tname)
    out = {}
    for b in B:
        fn, _ = blend_fns(fs.specs[b], fs.load_members(b, fname), b)
        obs = [mk.obs(int(d), 5.0, 0) for d in days]
        P = np.stack([day0(fn, o) for o in obs]); Yt = np.stack([mk.price[int(d) + 7] for d in days])
        out[b] = (P, Yt)
    return fi, tname, out


def run_task(args):
    fi, w5c, do_w6 = args
    fs = _G["fs"]; fid, fname, days = fs.folds[fi]; t0 = time.time()
    res = {"fold": fid, "n_days": int(len(days)), "cells": {}, "gates": {}, "diag": {}}
    for tname in TRANSFORMS:
        mk = transformed(fs.market, tname)
        for b in B:
            members = fs.load_members(b, fname)
            fn, mfns = blend_fns(fs.specs[b], members, b)
            anchors = {"mean7": C.mean7_fn, "daytype": C.daytype_fn}
            raw = lambda o, fn=fn: day0(fn, o)

            def experts_of(o, mfns=mfns, anchors=anchors, b=b):
                e = {k: day0(f, o) for k, f in anchors.items()}
                for a, f in mfns.items():
                    nm = EXPERT_NAME[a]; nm = nm[b] if isinstance(nm, dict) else nm
                    e[nm] = day0(f, o)
                return e
            key = lambda w: f"{tname}|{b}|{w}"
            orc = oracle_daily(mk, days, b)
            res["gates"][f"{tname}|{b}|oracle_daily"] = orc
            tot, daily = rollout(mk, days, b, raw)
            res["cells"][key("W0")] = {"total": tot, "daily": daily}
            if tname == "identity":
                res["gates"][f"{b}|G0_ctrl_minus_stored"] = tot - fs.stored[b][fid]
            for name, factory in wrapper_catalogue(b).items():
                log = {}
                tot, daily = rollout(mk, days, b, raw, factory(), experts_of if name.startswith("W4") else None, log)
                res["cells"][key(name)] = {"total": tot, "daily": daily, "adj_mean": float(np.mean(log["adj_minus_raw_mean"]))}
            for thr in W5_THR:
                from bess.online import NegCal
                c = w5c[f"{tname}|{b}|thr{thr:g}"][str(fid)]
                w5 = NegCal(c, thr)
                tot, daily = rollout(mk, days, b, raw, w5)
                res["cells"][key(f"W5:thr{thr:g}")] = {"total": tot, "daily": daily, "c": c}
            if do_w6 and tname in W6_T:
                for name, lr in W6.items():
                    fts = {a: GuardedFineTune(mem, lr=lr) for a, mem in members.items()}
                    fn6, _ = blend_fns(fs.specs[b], {a: ft.members for a, ft in fts.items()}, b, cached=False)

                    class FT:        # wrapper protocol: observe yesterday -> update all members, then the blend reads the updated nets
                        def reset(self_):
                            for ft in fts.values():
                                ft.reset()
                        pairs = []; pending = None

                        def __call__(self_, o, p_hat):
                            for ft in fts.values():
                                ft.observe(o)
                            return day0(fn6, o)
                    tot, daily = rollout(mk, days, b, raw, FT())
                    res["cells"][key(name)] = {"total": tot, "daily": daily, "n_updates": sum(ft.n_updates for ft in fts.values()) // len(fts),
                                               "n_skipped": sum(ft.n_skipped for ft in fts.values()) // len(fts)}
    res["time_s"] = time.time() - t0
    print(f"[{fs.kind} fold {fid}] done in {res['time_s']:.0f}s; G0 {[round(res['gates'][f'{b}|G0_ctrl_minus_stored'], 4) for b in B]}", flush=True)
    return fid, res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--kind", default="both"); ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--no-w6", action="store_true"); ap.add_argument("--folds", default=None); a = ap.parse_args()
    for kind in (("dev", "fwd") if a.kind == "both" else (a.kind,)):
        fs = FoldSet(kind); nf = len(fs.folds)
        sel = list(range(nf)) if a.folds is None else [int(x) for x in a.folds.split(",")]
        with Pool(a.procs, initializer=init, initargs=(kind,)) as pool:
            p1 = pool.map(pass1, [(fi, t) for fi in range(nf) for t in TRANSFORMS])
            PY = {(fi, t): out for fi, t, out in p1}
            w5c = {}
            for t in TRANSFORMS:
                for b in B:
                    for thr in W5_THR:
                        w5c[f"{t}|{b}|thr{thr:g}"] = {}
                        for fi in range(nf):
                            others = [PY[(fj, t)][b] for fj in range(nf) if fj != fi]
                            P = np.concatenate([o[0] for o in others]); Yt = np.concatenate([o[1] for o in others])
                            w5c[f"{t}|{b}|thr{thr:g}"][str(fs.folds[fi][0])] = neg_bias(P, Yt, thr)
            results = dict(pool.map(run_task, [(fi, w5c, not a.no_w6) for fi in sel]))
        rec = {"kind": kind, "Y": Y[kind], "w5_constants": w5c, "folds": {str(k): v for k, v in results.items()},
               "stored_ctrl": {b: {str(k): v for k, v in fs.stored[b].items()} for b in B}}
        (OUT / f"raw_{kind}.json").write_text(json.dumps(rec))
        print(kind, "written", flush=True)


if __name__ == "__main__":
    main()
