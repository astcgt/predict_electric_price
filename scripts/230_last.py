"""230 (prereg results/230_LOSSY_LAST_UPLOAD_PREREGISTRATION.md): increments on top of the hour-bias correction W1 for the last lossy upload.
Every cell rolls out W0 (blend), W1 (HourBias 0.25, m 5), A (analog member on W0, the a15 package) and the candidates
  K1 A+       W1 + 0.15 x (analog forecast - p_hat)          K2 CLIP    W1 with residuals clipped at +-c
  K3 A+CLIP   both                                           K4 A>W1    analog mixed in before W1 (descriptive)
on dev 10 folds and forward 7 folds x {identity, x0.7} and on the five 190 testbed runs. The analog library is the member set's training
days at the training-data price scale (the deploy condition). c = 0.95 quantile of the lossy blend's absolute dev out-of-fold residual (one constant).
Stages: run (CPU), score. Writes results/230_last/raw.json, table.json.   usage: python scripts/230_last.py --stage run|score [--procs 16]
"""
from __future__ import annotations
import argparse, json, math, site, sys, time
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results/230_last"; BAT = "lossy"; MIX = 0.15; K = 15; CLIP_Q = 0.95; GAP = 73618.79 - 73604.78
TEST_DAYS, TEST_SPREAD = 367, 0.70
RUN_BLOCKS = {"REV": (0, 1, 2), "LONG3": (3, 4, 5), "STL": (6, 7, 8), "STALE4": (6, 7, 8), "STALE5": (6, 7, 8)}
CANDS = ("K1:A+", "K2:CLIP", "K3:A+CLIP"); DESCR = ("K4:A>W1", "A")
_G = {}


def init(clip):
    import torch
    torch.set_num_threads(1); torch.manual_seed(0)
    from bess.data import load_market, split
    from lib100 import incumbent_specs
    _G.update(market=load_market(), spec=incumbent_specs()[BAT]["spec"], devb=split()["dev_blocks"], clip=float(clip))


def arrays(mk, days):
    obs = [mk.obs(int(d), 5.0, 0) for d in days]
    fc = np.stack([np.asarray(o["net_load_forecast"], float).reshape(24) for o in obs]); we = np.array([float(int(o["weekday"]) in (1, 7)) for o in obs])
    dev = np.stack([mk.price[int(d) + 7].astype(float) - np.asarray(o["past_realized_da_prices"], float).mean(1) for d, o in zip(days, obs)])
    return fc, we, dev


def wrappers(lib_arrays, gates):
    from bess.online import AnalogMember, HourBias, HourBiasPlus
    am = lambda mix=MIX: AnalogMember(*lib_arrays, K=K, mix=mix); c = _G["clip"]
    cat = {"W1": lambda: HourBias(0.25, 5), "A": lambda: am(), "K1:A+": lambda: HourBiasPlus(0.25, 5, analog=am()), "K2:CLIP": lambda: HourBiasPlus(0.25, 5, clip=c),
           "K3:A+CLIP": lambda: HourBiasPlus(0.25, 5, clip=c, analog=am()), "K4:A>W1": lambda: HourBiasPlus(0.25, 5, analog=am(), order="before")}
    if gates:
        cat.update({"GK:A+mix0": lambda: HourBiasPlus(0.25, 5, analog=am(0.0)), "GK:CLIPinf": lambda: HourBiasPlus(0.25, 5, clip=np.inf), "GK:plain": lambda: HourBiasPlus(0.25, 5)})
    return cat


def per_block(daily, nb):
    d = np.asarray(daily); L = len(d) // nb
    return [float(d[i * L:(i + 1) * L].sum()) if i < nb - 1 else float(d[i * L:].sum()) for i in range(nb)]


def run_I(kind, fi, tname):
    from lib150 import FoldSet, blend_fns, day0, oracle_daily, rollout, transformed
    from lib190 import library_days
    t0 = time.time(); fs = _G.setdefault(f"fs_{kind}", FoldSet(kind)); fid, fname, days = fs.folds[fi]; mk = transformed(fs.market, tname)
    fn, _ = blend_fns(fs.specs[BAT], fs.load_members(BAT, fname), BAT); raw = lambda o: day0(fn, o); lib = library_days(kind, fname)
    assert not set(np.asarray(lib).tolist()) & set(np.asarray(days).tolist()), "GL: library must not contain the tested days"
    out = {"task": "I", "kind": kind, "fold": int(fid), "transform": tname, "cells": {}, "daily": {}}
    tot, daily = rollout(mk, days, BAT, raw); out["cells"]["W0"] = float(tot); out["daily"]["W0"] = [float(x) for x in daily]
    for name, f in wrappers(arrays(fs.market, lib), gates=(kind == "dev" and tname == "identity")).items():
        tot, daily = rollout(mk, days, BAT, raw, f()); out["cells"][name] = float(tot); out["daily"][name] = [float(x) for x in daily]
    out["oracle_daily"] = float(oracle_daily(mk, days, BAT)); out["time_s"] = time.time() - t0
    print(f"[I {kind} {fid} {tname}] " + " ".join(f"{k}={v - out['cells']['W1']:+.0f}" for k, v in out["cells"].items() if k != "W1") + f" ({out['time_s']:.0f}s)", flush=True)
    return out


def run_S(run):
    from lib150 import oracle_daily, rollout
    from lib190 import RUNS, Segmented, library_days
    t0 = time.time(); mk = _G["market"]; spec = _G["spec"]; R = RUNS[run]; blocks = R["blocks"]; nb = len(blocks)
    days = np.concatenate([np.asarray(_G["devb"][k]) for k in blocks]); lib = library_days(*R["static"])
    assert not set(np.asarray(lib).tolist()) & set(days.tolist()), "GL: library must not contain the tested days"
    static = Segmented(mk, spec, BAT, blocks, [R["static"]] * nb); out = {"task": "S", "run": run, "cells": {}, "per_block": {}}
    tot, daily = rollout(mk, days, BAT, static); out["cells"]["W0"] = float(tot); out["per_block"]["W0"] = per_block(daily, nb)
    for name, f in wrappers(arrays(mk, lib), gates=False).items():
        tot, daily = rollout(mk, days, BAT, static, f()); out["cells"][name] = float(tot); out["per_block"][name] = per_block(daily, nb)
    out["oracle_daily"] = float(oracle_daily(mk, days, BAT)); out["time_s"] = time.time() - t0
    print(f"[S {run}] " + " ".join(f"{k}={v - out['cells']['W1']:+.0f}" for k, v in out["cells"].items() if k != "W1") + f" ({out['time_s']:.0f}s)", flush=True)
    return out


def dispatch(task):
    return run_I(*task[1:]) if task[0] == "I" else run_S(task[1])


def stage_run(procs):
    from bess.data import cv_folds, load_market
    from lib100 import Blend
    mk = load_market(); bl = Blend(mk, cv_folds()); clip = float(np.quantile(np.abs(bl.pred(BAT, "ens") - bl.Y), CLIP_Q))
    tasks = [("S", r) for r in RUN_BLOCKS] + [("I", kind, fi, tn) for kind, n in (("dev", 10), ("fwd", 7)) for fi in range(n) for tn in ("identity", "x0.7")]
    with Pool(procs, initializer=init, initargs=(clip,)) as pool:
        res = pool.map(dispatch, tasks, chunksize=1)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "raw.json").write_text(json.dumps({"clip": clip, "cells": res})); print("written raw.json", len(res), "clip", round(clip, 3), flush=True)


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def stage_score():
    R = json.load(open(OUT / "raw.json")); cells = R["cells"]; I = [c for c in cells if c["task"] == "I"]; S = {c["run"]: c for c in cells if c["task"] == "S"}
    T = {"clip": R["clip"], "gates": {}, "candidates": {}, "blocks": {}, "readings": {}}
    # ---- gates
    r170 = {k: json.load(open(ROOT / f"results/170_online/raw_{k}.json"))["folds"] for k in ("dev", "fwd")}
    g0 = max(abs(c["cells"][n] - r170[c["kind"]][str(c["fold"])]["cells"][f"identity|{BAT}|{s}"]["total"]) for c in I if c["transform"] == "identity" for n, s in (("W0", "W0"), ("W1", "W1:s0.25")))
    r190 = {x["run"]: x for x in json.load(open(ROOT / "results/190_frame/raw_inrun.json")) if x["task"] == "S" and x["battery"] == BAT}
    g0s = max(abs(S[r]["cells"][n] - r190[r]["cells"][s]["total"]) for r in S for n, s in (("W0", "W0"), ("W1", "W1:s0.25"), ("A", "A:grow_K15")))
    gk = max(max(abs(a - w) for a, w in zip(c["daily"][g], c["daily"]["W1"])) for c in I if "GK:plain" in c["cells"] for g in ("GK:A+mix0", "GK:CLIPinf", "GK:plain"))
    g2 = max(max(v for v in c["cells"].values()) - c["oracle_daily"] for c in cells)
    T["gates"] = {"G0_folds_max_abs": g0, "G0_runs_max_abs_W0_W1_A": g0s, "GK_max_abs": gk, "G2_max_excess": g2, "pass": bool(g0 <= 0.01 and max(abs(S[r]["cells"][n] - r190[r]["cells"][s]["total"]) for r in S for n, s in (("W0", "W0"), ("W1", "W1:s0.25"))) <= 0.01 and gk == 0.0 and g2 <= 1e-6)}
    # ---- one value per 28-day dev block: within a source type first, then across the source types present
    fold = lambda kind, tn, name, base: {c["fold"]: c["cells"][name] - c["cells"][base] for c in I if c["kind"] == kind and c["transform"] == tn}

    def pooled(name, base):
        out = []
        for blk in range(10):
            src = [fold(k, "identity", name, base)[blk] for k in ("dev", "fwd") if blk in fold(k, "identity", name, base)]
            rb = [S[r]["per_block"][name][bl.index(blk)] - S[r]["per_block"][base][bl.index(blk)] for r, bl in RUN_BLOCKS.items() if blk in bl]
            if rb:
                src.append(float(np.mean(rb)))
            out.append(float(np.mean(src)))
        return out

    def pooled07(name, base):
        return [float(np.mean([fold(k, "x0.7", name, base)[blk] for k in ("dev", "fwd") if blk in fold(k, "x0.7", name, base)])) for blk in range(10)]
    w1_gain = pooled("W1", "W0"); gained = [i for i, x in enumerate(w1_gain) if x > 0]; nb = TEST_DAYS / 28.2
    T["blocks"]["W1_minus_W0"] = w1_gain; T["blocks"]["W1_gained_blocks"] = gained; T["blocks"]["W1_minus_W0_x0.7"] = pooled07("W1", "W0")
    T["readings"]["W1_vs_W0_test_scale"] = float(np.mean(w1_gain) * TEST_SPREAD * nb)
    for name in CANDS + DESCR:
        d = np.asarray(pooled(name, "W1")); d7 = np.asarray(pooled07(name, "W1")); dt = d * TEST_SPREAD; m, s = dt.mean(), dt.std(ddof=1); mu = nb * m; sd = math.sqrt(nb * s ** 2 + nb ** 2 * s ** 2 / len(dt))
        rec = {"blocks_vs_W1": d.tolist(), "blocks_vs_W1_x0.7": d7.tolist(), "mean_test": float(mu), "sd_test": float(sd), "p_gt_gap_rank_only": phi((mu - GAP) / sd), "pos": int((d > 0).sum()),
               "x0.7_mean_test": float(d7.mean() * nb), "x0.7_pos": int((d7 > 0).sum()), "sum_on_W1_gained_blocks": float(d[gained].sum()),
               "dev_identity": float(sum(fold("dev", "identity", name, "W1").values())), "fwd_identity": float(sum(fold("fwd", "identity", name, "W1").values())),
               "dev_x0.7": float(sum(fold("dev", "x0.7", name, "W1").values())), "fwd_x0.7": float(sum(fold("fwd", "x0.7", name, "W1").values())),
               "runs": {r: float(S[r]["cells"][name] - S[r]["cells"]["W1"]) for r in S}}
        rec["qualifies"] = bool(rec["mean_test"] > GAP and rec["x0.7_mean_test"] > 0 and rec["sum_on_W1_gained_blocks"] > 0 and rec["pos"] >= 6)
        T["candidates"][name] = rec
    ok = [n for n in CANDS if T["candidates"][n]["qualifies"]]; pool_ = ok or list(CANDS)
    T["selection"] = {"qualified": ok, "pick": max(pool_, key=lambda n: T["candidates"][n]["p_gt_gap_rank_only"]), "rule": "qualified candidate with the highest rank-only P(delta > gap); if none qualifies, the highest of K1-K3 (coin-flip wording)"}
    if not T["gates"]["pass"]:
        T["selection"] = {"void": True}
    (OUT / "table.json").write_text(json.dumps(T, indent=1, ensure_ascii=False))
    print("gates", json.dumps(T["gates"])); print("W1-W0 blocks", [round(x) for x in w1_gain], "test scale", round(T["readings"]["W1_vs_W0_test_scale"]), "gained", gained)
    for n, r in T["candidates"].items():
        print(f"{n:10s} mean_test {r['mean_test']:+6.1f} sd {r['sd_test']:5.1f} P {r['p_gt_gap_rank_only']:.2f} pos {r['pos']}/10 | x0.7 {r['x0.7_mean_test']:+6.1f} pos {r['x0.7_pos']} | on W1-gained {r['sum_on_W1_gained_blocks']:+6.1f} | "
              f"dev {r['dev_identity']:+5.0f} fwd {r['fwd_identity']:+5.0f} dev.7 {r['dev_x0.7']:+5.0f} fwd.7 {r['fwd_x0.7']:+5.0f} runs {' '.join(f'{k}:{v:+.0f}' for k, v in r['runs'].items())} | {'合格' if r['qualifies'] else ''}")
        print("            blocks", [round(x, 1) for x in r["blocks_vs_W1"]])
    print("selection", json.dumps(T["selection"], ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=("run", "score")); ap.add_argument("--procs", type=int, default=16); a = ap.parse_args()
    stage_run(a.procs) if a.stage == "run" else stage_score()


if __name__ == "__main__":
    main()
