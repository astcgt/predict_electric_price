"""180 runner (prereg results/180_RL_ONLINE_PREREGISTRATION.md). Single-block cells (dev 10 / fwd 7): W0, W1, W3, G2 hedge, R2 SpoBias
lr 0.2 / 1.0, R3 Exp3 (seed 0; seed 1 at identity) under five transforms; R1 SPO+ fine-tune lr 1e-5 / 1e-4 at identity and +50.
Long runs (170's four): everything except R1 at identity only. GS gates per fold at identity. Writes results/180_rl/raw_*.json.
usage: python scripts/180_rl.py [--kind dev|fwd|long|all] [--procs N] [--no-r1]"""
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
from lib150 import FoldSet, TRANSFORMS, blend_fns, day0, oracle_daily, rollout, transformed
from lib170 import LONG_RUNS
from lib180 import Exp3Bandit, OnlineSPOFineTune, catalogue, extra_of, gs_gates
from bess.data import split
OUT = ROOT / "results/180_rl"; OUT.mkdir(exist_ok=True)
Y = {"dev": {"lossless": 110.84513580982457, "lossy": 100.0}, "fwd": {"lossless": 260.3760598960507, "lossy": 211.0}}
R1 = {"R1:spo_lr1e-5": 1e-5, "R1:spo_lr1e-4": 1e-4}; R1_T = ("identity", "+50")
_G = {}


def init(kind):
    _G["fs"] = FoldSet("fwd" if kind == "long" else kind)


def cells_for(fs, fname, days, tname, b, res, do_r1, long=False, only_r1=False):
    mk = transformed(fs.market, tname); members = fs.load_members(b, fname); fn, _ = blend_fns(fs.specs[b], members, b)
    raw = lambda o, fn=fn: day0(fn, o); key = lambda w: f"{tname}|{b}|{w}"
    res["gates"][key("oracle_daily")] = oracle_daily(mk, days, b)
    tot, daily = rollout(mk, days, b, raw); res["cells"][key("W0")] = {"total": tot, "daily": daily}
    if only_r1:
        if do_r1 and tname in R1_T and (not long or tname == "identity"):
            _r1(fs, members, b, mk, days, raw, res, key)
        return
    if tname == "identity":
        res["gates"][key("GS")] = gs_gates(mk, days, b, raw, rollout)
    for name, (factory, comps) in catalogue(b, len(days)).items():
        wr = factory(); log = {}
        tot, daily = rollout(mk, days, b, raw, wr, None, log)
        res["cells"][key(name)] = {"total": tot, "daily": daily, "adj_mean": float(np.mean(log["adj_minus_raw_mean"])), **extra_of(wr)}
        if comps:
            res["cells"][key(name)]["components"] = comps
    if tname == "identity":
        wr = Exp3Bandit(b, len(days), seed=1); tot, daily = rollout(mk, days, b, raw, wr)
        res["cells"][key("R3:exp3_seed1")] = {"total": tot, "daily": daily, **extra_of(wr), "components": ["G2:hedge"]}
    if do_r1 and tname in R1_T and (not long or tname == "identity"):
        _r1(fs, members, b, mk, days, raw, res, key)


def _r1(fs, members, b, mk, days, raw, res, key):
    for name, lr in R1.items():
        fts = {a: OnlineSPOFineTune(mem, b, lr=lr) for a, mem in members.items()}
        fn6, _ = blend_fns(fs.specs[b], {a: ft.members for a, ft in fts.items()}, b, cached=False)

        class FT:
            pairs = []; pending = None

            def reset(self_):
                for ft in fts.values():
                    ft.reset()

            def __call__(self_, o, p_hat):
                for ft in fts.values():
                    ft.observe(o)
                return day0(fn6, o)
        tot, daily = rollout(mk, days, b, raw, FT())
        res["cells"][key(name)] = {"total": tot, "daily": daily, "n_updates": sum(ft.n_updates for ft in fts.values()) // len(fts),
                                   "n_skipped": sum(ft.n_skipped for ft in fts.values()) // len(fts), "components": ["W0"]}


def run_single(args):
    fi, do_r1, only_r1 = args; fs = _G["fs"]; fid, fname, days = fs.folds[fi]; t0 = time.time()
    res = {"fold": fid, "n_days": int(len(days)), "cells": {}, "gates": {}}
    for tname in TRANSFORMS:
        for b in B:
            cells_for(fs, fname, days, tname, b, res, do_r1, only_r1=only_r1)
            if tname == "identity":
                res["gates"][f"{b}|G0_ctrl_minus_stored"] = res["cells"][f"identity|{b}|W0"]["total"] - fs.stored[b][fid]
    res["time_s"] = time.time() - t0
    print(f"[{fs.kind} fold {fid}] {res['time_s']:.0f}s G0 {[round(res['gates'][f'{b}|G0_ctrl_minus_stored'], 4) for b in B]}", flush=True)
    return fid, res


def run_long(args):
    name, do_r1, only_r1 = args; fs = _G["fs"]; t, blocks = LONG_RUNS[name]; db = split()["dev_blocks"]
    days = np.concatenate([np.asarray(db[k]) for k in blocks]); assert np.all(np.diff(days) == 1); t0 = time.time()
    res = {"run": name, "member_fold": t, "blocks": list(blocks), "n_days": int(len(days)), "cells": {}, "gates": {}}
    for tname in TRANSFORMS:
        for b in B:
            cells_for(fs, f"fwd_{t}", days, tname, b, res, do_r1, long=True, only_r1=only_r1)
            if tname == "identity" and not only_r1:
                _, d1 = rollout(transformed(fs.market, tname), np.asarray(db[blocks[0]]), b, (lambda o, fn=blend_fns(fs.specs[b], fs.load_members(b, f"fwd_{t}"), b)[0]: day0(fn, o)))
                res["gates"][f"identity|{b}|G0L_max_abs_daily"] = float(np.max(np.abs(np.asarray(res["cells"][f"identity|{b}|W0"]["daily"][:len(d1)]) - np.asarray(d1))))
    res["time_s"] = time.time() - t0
    print(f"[long {name}] {res['time_s']:.0f}s G0L {[round(res['gates'][f'identity|{b}|G0L_max_abs_daily'], 4) if f'identity|{b}|G0L_max_abs_daily' in res['gates'] else None for b in B]}", flush=True)
    return name, res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--kind", default="all"); ap.add_argument("--procs", type=int, default=6); ap.add_argument("--no-r1", action="store_true"); ap.add_argument("--only-r1", action="store_true"); a = ap.parse_args()
    for kind in (("dev", "fwd", "long") if a.kind == "all" else (a.kind,)):
        with Pool(a.procs, initializer=init, initargs=(kind,)) as pool:
            if kind == "long":
                results = dict(pool.map(run_long, [(n, not a.no_r1, a.only_r1) for n in LONG_RUNS]))
                rec = {"kind": kind, "Y_long": {"lossless": Y["fwd"]["lossless"] * (280 / 198) ** 0.5, "lossy": Y["fwd"]["lossy"] * (280 / 198) ** 0.5}, "runs": results}
            else:
                fs = FoldSet(kind); results = dict(pool.map(run_single, [(i, not a.no_r1, a.only_r1) for i in range(len(fs.folds))]))
                rec = {"kind": kind, "Y": Y[kind], "folds": {str(k): v for k, v in results.items()}, "stored_ctrl": {b: {str(k): v for k, v in fs.stored[b].items()} for b in B}}
        if a.only_r1 and (OUT / f"raw_{kind}.json").exists():
            old = json.loads((OUT / f"raw_{kind}.json").read_text()); store = old["runs"] if kind == "long" else old["folds"]
            for k, v in results.items():
                tgt = store[str(k)] if kind != "long" else store[k]
                for ck, cv in v["cells"].items():
                    if ck.split("|")[2].startswith("R1:"):
                        tgt["cells"][ck] = cv
                tgt["r1_rerun"] = "SoC/buffer alignment fix"
            rec = old
        (OUT / f"raw_{kind}.json").write_text(json.dumps(rec)); print(kind, "written", flush=True)


if __name__ == "__main__":
    main()
