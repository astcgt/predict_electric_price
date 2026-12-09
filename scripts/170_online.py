"""170 runner (prereg results/170_ONLINE_SCREEN_PREREGISTRATION.md). Single-block cells (dev 10 / fwd 7 folds): W0 and the catalogue
(W1, W3, W4h, G1 z2/z3, G2 hedge/ftl) under five transforms, both batteries. Long runs: fwd_t members rolled over contiguous blocks
without resetting state (long_3 {3,4,5}, long_6 {6,7,8}, long_4 {4,5}, long_7 {7,8}); G0L = the first block's W0 daily revenue
equals the single-block W0. Writes results/170_online/{raw_dev.json, raw_fwd.json, raw_long.json}.
usage: python scripts/170_online.py [--kind dev|fwd|long|all] [--procs N]"""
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
from lib150 import EXPERT_NAME, FoldSet, TRANSFORMS, blend_fns, day0, oracle_daily, rollout, transformed
from lib170 import LONG_RUNS, catalogue, extra_of
from bess.data import split
import bess.combo as C
OUT = ROOT / "results/170_online"; OUT.mkdir(exist_ok=True)
Y = {"dev": {"lossless": 110.84513580982457, "lossy": 100.0}, "fwd": {"lossless": 260.3760598960507, "lossy": 211.0}}
_G = {}


def init(kind):
    _G["fs"] = FoldSet("fwd" if kind == "long" else kind)


def cells_for(fs, fname, days, tname, b, res, prefix, first_block_days=None):
    mk = transformed(fs.market, tname)
    members = fs.load_members(b, fname); fn, mfns = blend_fns(fs.specs[b], members, b)
    anchors = {"mean7": C.mean7_fn, "daytype": C.daytype_fn}; raw = lambda o, fn=fn: day0(fn, o)

    def experts_of(o, mfns=mfns, anchors=anchors, b=b):
        e = {k: day0(f, o) for k, f in anchors.items()}
        for a, f in mfns.items():
            nm = EXPERT_NAME[a]; nm = nm[b] if isinstance(nm, dict) else nm
            e[nm] = day0(f, o)
        return e
    key = lambda w: f"{prefix}{tname}|{b}|{w}"
    res["gates"][key("oracle_daily")] = oracle_daily(mk, days, b)
    tot, daily = rollout(mk, days, b, raw); res["cells"][key("W0")] = {"total": tot, "daily": daily}
    if first_block_days is not None:        # G0L: the long run's first block must equal the single-block W0 day by day
        _, d1 = rollout(mk, first_block_days, b, raw)
        res["gates"][key("G0L_max_abs_daily")] = float(np.max(np.abs(np.asarray(daily[:len(d1)]) - np.asarray(d1))))
    for name, (factory, needs_e, comps) in catalogue(b).items():
        wr = factory(); log = {}
        tot, daily = rollout(mk, days, b, raw, wr, experts_of if needs_e else None, log)
        res["cells"][key(name)] = {"total": tot, "daily": daily, "adj_mean": float(np.mean(log["adj_minus_raw_mean"])), **extra_of(wr)}
        if comps:
            res["cells"][key(name)]["components"] = comps
    return tot


def run_single(fi):
    fs = _G["fs"]; fid, fname, days = fs.folds[fi]; t0 = time.time()
    res = {"fold": fid, "n_days": int(len(days)), "cells": {}, "gates": {}}
    for tname in TRANSFORMS:
        for b in B:
            cells_for(fs, fname, days, tname, b, res, "")
            if tname == "identity":
                res["gates"][f"{b}|G0_ctrl_minus_stored"] = res["cells"][f"identity|{b}|W0"]["total"] - fs.stored[b][fid]
    res["time_s"] = time.time() - t0
    print(f"[{fs.kind} fold {fid}] {res['time_s']:.0f}s G0 {[round(res['gates'][f'{b}|G0_ctrl_minus_stored'], 4) for b in B]}", flush=True)
    return fid, res


def run_long(name):
    fs = _G["fs"]; t, blocks = LONG_RUNS[name]; db = split()["dev_blocks"]
    days = np.concatenate([np.asarray(db[k]) for k in blocks]); assert np.all(np.diff(days) == 1)
    fname = f"fwd_{t}"; t0 = time.time()
    res = {"run": name, "member_fold": t, "blocks": list(blocks), "n_days": int(len(days)), "cells": {}, "gates": {}}
    for tname in TRANSFORMS:
        for b in B:
            cells_for(fs, fname, days, tname, b, res, "", first_block_days=np.asarray(db[blocks[0]]))
    res["time_s"] = time.time() - t0
    print(f"[long {name}] {res['time_s']:.0f}s G0L {[round(res['gates'][f'identity|{b}|G0L_max_abs_daily'], 4) for b in B]}", flush=True)
    return name, res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--kind", default="all"); ap.add_argument("--procs", type=int, default=6); a = ap.parse_args()
    kinds = ("dev", "fwd", "long") if a.kind == "all" else (a.kind,)
    for kind in kinds:
        with Pool(a.procs, initializer=init, initargs=(kind,)) as pool:
            if kind == "long":
                results = dict(pool.map(run_long, list(LONG_RUNS)))
                rec = {"kind": kind, "Y_long": {"lossless": Y["fwd"]["lossless"] * (280 / 198) ** 0.5, "lossy": Y["fwd"]["lossy"] * (280 / 198) ** 0.5},
                       "runs": results}
            else:
                fs = FoldSet(kind); results = dict(pool.map(run_single, range(len(fs.folds))))
                rec = {"kind": kind, "Y": Y[kind], "folds": {str(k): v for k, v in results.items()},
                       "stored_ctrl": {b: {str(k): v for k, v in fs.stored[b].items()} for b in B}}
        (OUT / f"raw_{kind}.json").write_text(json.dumps(rec)); print(kind, "written", flush=True)


if __name__ == "__main__":
    main()
