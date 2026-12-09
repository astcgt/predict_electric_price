"""160 F0 residual diagnostic, rerun with 5,000 permutations: the runner's 500-permutation version has a p-value floor of 1/501, which
is above the Bonferroni threshold 0.05/60, so 'no block significant' there is unattainable by construction (method error, disclosed
in the audit). Recomputes the dev identity blend day-0 forecasts and overwrites results/160_fourier/diag.json.
usage: python scripts/160_diag.py [--procs N] [--n-perm 5000]"""
from __future__ import annotations
import argparse, importlib.util, json, site, sys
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
from lib150 import FoldSet, blend_fns, day0
spec = importlib.util.spec_from_file_location("r160", ROOT / "scripts/160_fourier.py"); r160 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r160)
_G = {}


def init():
    _G["fs"] = FoldSet("dev")


def fold_forecasts(fi):
    fs = _G["fs"]; fid, fname, days = fs.folds[fi]; obs = [fs.market.obs(int(d), 5.0, 0) for d in days]
    out = {"truth": np.stack([fs.market.price[int(d) + 7] for d in days]).tolist()}
    for b in B:
        fn, _ = blend_fns(fs.specs[b], fs.load_members(b, fname), b); out[b] = np.stack([day0(fn, o) for o in obs]).tolist()
    return fi, out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=5); ap.add_argument("--n-perm", type=int, default=5000); a = ap.parse_args()
    r160.N_PERM = a.n_perm
    with Pool(a.procs, initializer=init) as pool:
        F = dict(pool.map(fold_forecasts, range(10)))
    diag = {b: r160.f0_diag([F[i][b] for i in range(10)], [F[i]["truth"] for i in range(10)]) for b in B}
    (ROOT / "results/160_fourier/diag.json").write_text(json.dumps({"kind": "dev", "transform": "identity", "n_perm": a.n_perm,
        "residual": "blend day-0 forecast minus truth", "p_floor": 1.0 / (a.n_perm + 1), "per_battery": diag}, indent=1))
    for b in B:
        print(b, "alpha", round(diag[b]["alpha_bonferroni"], 5), "significant blocks", diag[b]["n_blocks_significant"])


if __name__ == "__main__":
    main()
