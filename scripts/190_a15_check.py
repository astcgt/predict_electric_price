"""190 packaging check for the analog member (a15lossy): the packaged library stays at the training-data price scale while the test run is at
about 0.7x; 190_inrun scaled the library together with the run in its x0.7 cells. Rolls out dev 10 + forward 7 folds at x0.7 and identity
with the library built from the untransformed market (deploy condition) and from the transformed market, next to W1 and the G2 hedge.
Writes results/190_frame/raw_a15_scale_check.json. usage: python scripts/190_a15_check.py
"""
import sys, json, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import torch; torch.set_num_threads(1)
from multiprocessing import Pool
from bess.online import AnalogMember, HourBias, StrategyHedge
from lib150 import FoldSet, blend_fns, day0, rollout, transformed
import lib190 as L

def arrays(mk, days):
    obs = [mk.obs(int(d), 5.0, 0) for d in days]
    fc = np.stack([np.asarray(o["net_load_forecast"], float).reshape(24) for o in obs]); we = np.array([float(int(o["weekday"]) in (1, 7)) for o in obs])
    dev = np.stack([mk.price[int(d) + 7].astype(float) - np.asarray(o["past_realized_da_prices"], float).mean(1) for d, o in zip(days, obs)])
    return fc, we, dev

def cell(task):
    kind, fi, b, tn = task; fs = FoldSet(kind); fid, fname, days = fs.folds[fi]; mk = transformed(fs.market, tn); spec = fs.specs[b]
    fn, _ = blend_fns(spec, fs.load_members(b, fname), b); raw = lambda o: day0(fn, o); lib = L.library_days(kind, fname)
    out = {"kind": kind, "fold": int(fid), "battery": b, "transform": tn, "W0": float(rollout(mk, days, b, raw)[0])}
    out["A_fixed_library"] = float(rollout(mk, days, b, raw, AnalogMember(*arrays(fs.market, lib), K=15, mix=0.15))[0])      # library at the training-data scale (deploy condition)
    out["A_scaled_library"] = float(rollout(mk, days, b, raw, AnalogMember(*arrays(mk, lib), K=15, mix=0.15))[0])           # library transformed with the run (as read in 190_inrun)
    out["W1"] = float(rollout(mk, days, b, raw, HourBias(0.25, 5))[0]); out["G2"] = float(rollout(mk, days, b, raw, StrategyHedge(b, "hedge", 20.0, 14))[0])
    return out

if __name__ == "__main__":
    tasks = [(kind, fi, b, tn) for kind, n in (("dev", 10), ("fwd", 7)) for fi in range(n) for b in ("lossy", "lossless") for tn in ("x0.7", "identity")]
    with Pool(16) as pool:
        res = pool.map(cell, tasks, chunksize=1)
    json.dump(res, open("results/190_frame/raw_a15_scale_check.json", "w"))
    for b in ("lossy", "lossless"):
        for tn in ("x0.7", "identity"):
            for kind in ("dev", "fwd"):
                rs = [r for r in res if r["battery"] == b and r["transform"] == tn and r["kind"] == kind]
                print(b, tn, kind, {k: round(sum(r[k] - r["W0"] for r in rs)) for k in ("A_fixed_library", "A_scaled_library", "W1", "G2")}, "pos fixed", sum(r["A_fixed_library"] > r["W0"] for r in rs), "/", len(rs))
