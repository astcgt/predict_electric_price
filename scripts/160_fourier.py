"""160 runner (prereg results/160_FOURIER_COMBOS_PREREGISTRATION.md). Pass 1 (per fold x transform, no rollout): transformed blend
day-0 forecasts and truths, the F1 accuracy grid, mean7 / lag7 MAE, the GF equivalence gate. F0 residual diagnostics on the dev
identity residuals (within-block statistics against permutation / sign-flip nulls). Main pass (per fold): W0, the single-strategy
components, F1 (default + nested pick), F1 mixes, F1s, F2, the combinations C1-C4, and on the R2 member set W0 and W3 (C5).
Writes results/160_fourier/{diag.json, raw_dev.json, raw_fwd.json}.
usage: python scripts/160_fourier.py [--kind dev|fwd|both] [--procs N] [--folds 0,1] [--no-r2]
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
from lib150 import EXPERT_NAME, FoldSet, TRANSFORMS, blend_fns, day0, oracle_daily, rollout, transformed
from lib160 import F1_GRID, F1_DEFAULT, FourierExpert, R2_DEV_DIRS, R2_FWD_DIRS, catalogue, f1_name
from bess.fourier import equivalence_gate, extrapolate, hist_from_obs
from bess.online import LevelScaleCal
import bess.combo as C
OUT = ROOT / "results/160_fourier"; OUT.mkdir(exist_ok=True)
Y = {"dev": {"lossless": 110.84513580982457, "lossy": 100.0}, "fwd": {"lossless": 260.3760598960507, "lossy": 211.0}}
N_PERM = 500
_G = {}


def init(kind):
    _G["fs"] = FoldSet(kind)


def pass1(args):
    fi, tname = args
    fs = _G["fs"]; fid, fname, days = fs.folds[fi]; mk = transformed(fs.market, tname)
    obs = [mk.obs(int(d), 5.0, 0) for d in days]
    Yt = np.stack([mk.price[int(d) + 7] for d in days])
    out = {"fold": fid, "truth": Yt.tolist(), "blend": {}, "mae": {}}
    for b in B:
        fn, _ = blend_fns(fs.specs[b], fs.load_members(b, fname), b)
        P = np.stack([day0(fn, o) for o in obs]); out["blend"][b] = P.tolist(); out["mae"][f"blend|{b}"] = float(np.abs(P - Yt).mean())
    H = [hist_from_obs(o) for o in obs]
    out["mae"]["mean7"] = float(np.abs(np.stack([h.mean(0) for h in H]) - Yt).mean())
    out["mae"]["lag7"] = float(np.abs(np.stack([h[0] for h in H]) - Yt).mean())
    for cfg in F1_GRID:
        F = np.stack([extrapolate(h, cfg[0], cfg[1], bool(cfg[2])) for h in H])
        out["mae"][f"F1:{f1_name(cfg)}"] = float(np.abs(F - Yt).mean())
    rng = np.random.default_rng(fid)
    gf = [equivalence_gate(H[i]) for i in rng.choice(len(H), size=min(20, len(H)), replace=False)]
    out["GF_max_dev"] = {"mean7": float(max(g[0] for g in gf)), "lag7": float(max(g[1] for g in gf))}
    return fi, tname, out


def _stats(R):
    """R (n_days, 24) residuals of one contiguous block -> the six F0 statistics."""
    dm = R.mean(1); dm = dm - dm.mean()
    ac = lambda x, k: float((x[:-k] * x[k:]).sum() / max((x * x).sum(), 1e-12))
    Rc = R - R.mean(0)
    hour_ac1 = float(np.mean([ac(Rc[:, h], 1) for h in range(24)]))
    x = R.reshape(-1) - R.mean(); pw = np.abs(np.fft.rfft(x)) ** 2; pw[0] = 0.0; n = len(x); tot = pw.sum()
    idx = lambda period: int(round(n / period))
    return {"dm_ac1": ac(dm, 1), "dm_ac7": ac(dm, 7), "hour_ac1": hour_ac1,
            "pow24": float(pw[idx(24)] / tot), "pow12": float(pw[idx(12)] / tot), "pow168": float(pw[idx(168)] / tot)}


def f0_diag(P, Yt):
    """P, Yt lists per dev fold of (n,24). Permutation null (days shuffled within the block) for the temporal statistics; day
    sign-flip null for the 24 h / 12 h power (those two are invariant to the day order, so the permutation null is degenerate)."""
    rng = np.random.default_rng(160); out = {"blocks": [], "n_perm": N_PERM}
    PERM = ("dm_ac1", "dm_ac7", "hour_ac1", "pow168"); FLIP = ("pow24", "pow12")
    for P_, Y_ in zip(P, Yt):
        R = np.asarray(P_) - np.asarray(Y_); obs = _stats(R); null = {k: [] for k in obs}
        for _ in range(N_PERM):
            sp = _stats(R[rng.permutation(len(R))]); sf = _stats(R * rng.choice([-1.0, 1.0], size=(len(R), 1)))
            for k in PERM:
                null[k].append(sp[k])
            for k in FLIP:
                null[k].append(sf[k])
        p = {k: float((np.sum(np.asarray(null[k]) >= obs[k]) + 1) / (N_PERM + 1)) for k in obs}     # one-sided, upper
        hour_mean_var = float(np.var(R.mean(0)) / np.var(R)); lag1_r2 = float(1 - np.mean((R[1:] - R[:-1]) ** 2) / np.mean((R - R.mean()) ** 2))
        out["blocks"].append({"n_days": int(len(R)), "stats": obs, "p_upper": p, "null_mean": {k: float(np.mean(v)) for k, v in null.items()},
                              "share_var_hour_mean": hour_mean_var, "lag1_persistence_r2": lag1_r2})
    alpha = 0.05 / (len(P) * 6)
    out["alpha_bonferroni"] = alpha
    out["n_blocks_significant"] = {k: int(sum(bl["p_upper"][k] < alpha for bl in out["blocks"])) for k in out["blocks"][0]["stats"]}
    out["null_note"] = "permutation of day order within the block for dm_ac1/dm_ac7/hour_ac1/pow168; random day sign flips for pow24/pow12"
    return out


def run_task(args):
    fi, f1_pick, do_r2 = args
    fs = _G["fs"]; fid, fname, days = fs.folds[fi]; t0 = time.time()
    r2dirs = R2_DEV_DIRS if fs.kind == "dev" else R2_FWD_DIRS
    res = {"fold": fid, "n_days": int(len(days)), "cells": {}, "gates": {}, "f1_pick": {}}
    for tname in TRANSFORMS:
        mk = transformed(fs.market, tname); cfg_pick = tuple(f1_pick[tname][str(fid)]); res["f1_pick"][tname] = f1_name(cfg_pick)
        for b in B:
            members = fs.load_members(b, fname); fn, mfns = blend_fns(fs.specs[b], members, b)
            anchors = {"mean7": C.mean7_fn, "daytype": C.daytype_fn}; raw = lambda o, fn=fn: day0(fn, o)

            def experts_of(o, mfns=mfns, anchors=anchors, b=b):
                e = {k: day0(f, o) for k, f in anchors.items()}
                for a, f in mfns.items():
                    nm = EXPERT_NAME[a]; nm = nm[b] if isinstance(nm, dict) else nm
                    e[nm] = day0(f, o)
                return e
            key = lambda w: f"{tname}|{b}|{w}"
            res["gates"][f"{tname}|{b}|oracle_daily"] = oracle_daily(mk, days, b)
            tot, daily = rollout(mk, days, b, raw); res["cells"][key("W0")] = {"total": tot, "daily": daily}
            if tname == "identity":
                res["gates"][f"{b}|G0_ctrl_minus_stored"] = tot - fs.stored[b][fid]
            cat = catalogue(b); cat[f"F1:nested"] = (lambda c=cfg_pick: FourierExpert(c), False, None)
            for name, (factory, needs_e, comps) in cat.items():
                log = {}
                tot, daily = rollout(mk, days, b, raw, factory(), experts_of if needs_e else None, log)
                res["cells"][key(name)] = {"total": tot, "daily": daily, "adj_mean": float(np.mean(log["adj_minus_raw_mean"]))}
                if comps:
                    res["cells"][key(name)]["components"] = comps
            if do_r2:
                r2m = {a: C.load_members(__import__("lib150").rdir(r2dirs[a][b]), fname, (0, 1)) for a in fs.aliases(b)}
                fn2, _ = blend_fns(fs.specs[b], r2m, b); raw2 = lambda o, fn2=fn2: day0(fn2, o)
                tot, daily = rollout(mk, days, b, raw2); res["cells"][key("R2:W0")] = {"total": tot, "daily": daily}
                tot, daily = rollout(mk, days, b, raw2, LevelScaleCal(14))
                res["cells"][key("C5:R2>W3h14")] = {"total": tot, "daily": daily, "components": ["R2:W0", "W3:h14"]}
    res["time_s"] = time.time() - t0
    print(f"[{fs.kind} fold {fid}] done in {res['time_s']:.0f}s; G0 {[round(res['gates'][f'{b}|G0_ctrl_minus_stored'], 4) for b in B]}", flush=True)
    return fid, res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--kind", default="both"); ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--folds", default=None); ap.add_argument("--no-r2", action="store_true"); a = ap.parse_args()
    for kind in (("dev", "fwd") if a.kind == "both" else (a.kind,)):
        fs = FoldSet(kind); nf = len(fs.folds); fids = [fs.folds[i][0] for i in range(nf)]
        sel = list(range(nf)) if a.folds is None else [int(x) for x in a.folds.split(",")]
        with Pool(a.procs, initializer=init, initargs=(kind,)) as pool:
            p1 = {(fi, t): out for fi, t, out in pool.map(pass1, [(fi, t) for fi in range(nf) for t in TRANSFORMS])}
            f1_pick, acc = {}, {}
            for t in TRANSFORMS:
                f1_pick[t] = {}
                for fi in range(nf):
                    others = [p1[(fj, t)]["mae"] for fj in range(nf) if fj != fi]
                    best = min(F1_GRID, key=lambda c: sum(m[f"F1:{f1_name(c)}"] for m in others))
                    f1_pick[t][str(fids[fi])] = list(best)
                acc[t] = {str(fids[fi]): p1[(fi, t)]["mae"] for fi in range(nf)}
            gf = {"mean7": max(p1[k]["GF_max_dev"]["mean7"] for k in p1), "lag7": max(p1[k]["GF_max_dev"]["lag7"] for k in p1)}
            gf["pass"] = gf["mean7"] <= 1e-6 and gf["lag7"] <= 1e-6
            print(kind, "GF", gf, flush=True)
            if kind == "dev":
                diag = {b: f0_diag([p1[(fi, "identity")]["blend"][b] for fi in range(nf)], [p1[(fi, "identity")]["truth"] for fi in range(nf)]) for b in B}
                (OUT / "diag.json").write_text(json.dumps({"kind": "dev", "transform": "identity", "residual": "blend day-0 forecast minus truth",
                                                           "per_battery": diag}, indent=1))
                print("F0 diag written", {b: diag[b]["n_blocks_significant"] for b in B}, flush=True)
            results = dict(pool.map(run_task, [(fi, f1_pick, not a.no_r2) for fi in sel]))
        rec = {"kind": kind, "Y": Y[kind], "GF": gf, "f1_pick": f1_pick, "mae": acc, "folds": {str(k): v for k, v in results.items()},
               "stored_ctrl": {b: {str(k): v for k, v in fs.stored[b].items()} for b in B}}
        (OUT / f"raw_{kind}.json").write_text(json.dumps(rec))
        print(kind, "written", flush=True)


if __name__ == "__main__":
    main()
