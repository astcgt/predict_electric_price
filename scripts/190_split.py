"""190-D split-price blends (prereg results/190_FRAME_SHIFT_COUPLING_PREREGISTRATION.md): the buy-price vector A and the sell-price
vector B come from different sources (blend, members, anchors), each shifted to the blend's daily mean (level alignment), solved by
the exclusive-mode MILP for both batteries (lossless with eta = 1). Dev 10 folds on the stored out-of-fold forecasts; nested choice
of (A, B) per fold from the other nine. Gates GD: (blend, blend) vs the stored W0 fold totals; (X, X) unaligned vs X alone through
solve_exact. Writes results/190_frame/raw_split.json.
usage: python scripts/190_split.py [--procs 10]
"""
from __future__ import annotations
import argparse, itertools, json, site, sys, time
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from lib100 import B, Blend, incumbent_fold_totals, rollout_custom
from bess.battery import eta_of, project
from bess.data import load_market, cv_folds
from bess.solvers import solve_milp, solve_exact
OUT = ROOT / "results/190_frame"
SOURCES = {"lossless": ("blend", "dfl_44", "e5fourier_dfl", "daytype", "mean7"),
           "lossy": ("blend", "tl_spo_a0.5", "dfl_44", "e1full_mse", "daytype", "mean7")}
_G = {}


def init():
    _G["market"] = load_market(); _G["folds"] = cv_folds(); _G["blend"] = Blend(_G["market"], _G["folds"])


def source(bl, b, name):
    if name == "blend":
        return bl.pred(b, "ens")
    if name in ("daytype", "mean7"):
        return bl.oof.anch[name]
    alias = {"dfl_44": "cbest", "e5fourier_dfl": "ebest", "e1full_mse": "ebest", "tl_spo_a0.5": "tlspo"}[name]
    return bl.oof.pred(alias, b, "ens")


def run_fold(args):
    fi, b = args; t0 = time.time(); m = _G["market"]; bl = _G["blend"]; eta = eta_of(b)
    days = np.asarray(_G["folds"][fi][1]); W0 = bl.pred(b, "ens"); S = {n: source(bl, b, n) for n in SOURCES[b]}
    out = {"fold": fi, "battery": b, "cells": {}, "gates": {}}

    def roll(A, Bv, align=True, exact=False):
        def day_fn(o):
            r = bl.row(o); s0 = float(o["initial_energy"])
            if exact:
                sol = solve_exact(Bv[r], s0, b, terminal_value=0.0, time_limit=20.0)
            else:
                lvl = W0[r].mean(); buy = A[r] - A[r].mean() + lvl if align else A[r]; sell = Bv[r] - Bv[r].mean() + lvl if align else Bv[r]
                sol = solve_milp(sell, s0, eta=eta, prices_charge=buy)
            a = sol["actions"][:24] if sol.get("actions") is not None else np.zeros(24)
            return project(np.asarray(a, float), s0, eta)
        return rollout_custom(m, days, b, day_fn)["total"]

    for na, nb in itertools.product(SOURCES[b], SOURCES[b]):
        out["cells"][f"{na}|{nb}"] = roll(S[na], S[nb])
    for n in SOURCES[b]:
        out["gates"][f"same_unaligned_minus_exact|{n}"] = roll(S[n], S[n], align=False) - roll(S[n], S[n], exact=True)
    out["time_s"] = time.time() - t0
    print(f"[split fold {fi} {b}] blend|blend {out['cells']['blend|blend']:.2f} best {max(out['cells'], key=out['cells'].get)} {max(out['cells'].values()):.2f} ({out['time_s']:.0f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=10); a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    with Pool(a.procs, initializer=init) as pool:
        res = pool.map(run_fold, [(fi, b) for b in B for fi in range(10)], chunksize=1)
    stored = incumbent_fold_totals(); rec = {"cells": res, "summary": {}}
    for b in B:
        c = sorted([r for r in res if r["battery"] == b], key=lambda r: r["fold"]); keys = list(c[0]["cells"])
        M = np.array([[r["cells"][k] for k in keys] for r in c])                       # (10 folds, combos)
        w0 = np.array([stored[b][f"dev_fold_{r['fold']}/ens"] for r in c]); ctrl = M[:, keys.index("blend|blend")]
        nested = []; picks = []
        for i in range(len(c)):
            j = int(np.delete(M, i, 0).sum(0).argmax()); picks.append(keys[j]); nested.append(M[i, j])
        tot = M.sum(0); best = int(tot.argmax())
        rec["summary"][b] = {"W0_stored": float(w0.sum()), "ctrl_blend_blend": float(ctrl.sum()), "GD_ctrl_minus_stored_max_abs": float(np.abs(ctrl - w0).max()),
                             "GD_same_source_max_abs": float(max(abs(v) for r in c for v in r["gates"].values())),
                             "nested_total": float(np.sum(nested)), "nested_delta_vs_ctrl": float(np.sum(nested) - ctrl.sum()), "nested_per_fold_delta": (np.array(nested) - ctrl).tolist(),
                             "picks": picks, "best_in_sample": keys[best], "best_in_sample_delta": float(tot[best] - ctrl.sum()),
                             "table_delta_vs_ctrl": {k: float(tot[j] - ctrl.sum()) for j, k in enumerate(keys)}}
        s = rec["summary"][b]; print(b, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items() if k not in ("table_delta_vs_ctrl", "nested_per_fold_delta")})
    (OUT / "raw_split.json").write_text(json.dumps(rec))


if __name__ == "__main__":
    main()
