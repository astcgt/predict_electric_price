"""240 (prereg results/240_LOSSLESS_LAST_UPLOAD_PREREGISTRATION.md): what to stack on the hour-bias correction W1 for the last lossless upload.
Every cell rolls out W0 (blend), W1 (HourBias 0.25, m 5) and the candidates
  K1 CLIP           W1 with residuals clipped at +-c (c = 0.95 quantile of the lossless blend's absolute dev out-of-fold residual)
  K2 FT5+W1         SPO+ in-run fine-tuning of the members (lr 1e-5, 3 steps a day, guard 3, buffer 400) with W1 on the fine-tuned blend
  K3 FT4+W1         the same at lr 1e-4            K4 / K5   K2 / K3 with the clipped W1
  FT5, FT4          fine-tuning alone (descriptive; reproduces 190's R1 cells on REV and STL)
on dev 10 folds and forward 7 folds x {identity, x0.7} and on the five 190 testbed runs. One thread per process, seed 0.
Stages: run (CPU), score, runs07 (amendment 1: the five runs at 0.7x spread). Writes results/240_last/raw.json, table.json.   usage: python scripts/240_last.py --stage run|score [--procs 20]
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
OUT = ROOT / "results/240_last"; BAT = "lossless"; CLIP_Q = 0.95; GAP = 84738.91 - 84568.74
TEST_DAYS, TEST_SPREAD = 367, 0.70
RUN_BLOCKS = {"REV": (0, 1, 2), "LONG3": (3, 4, 5), "STL": (6, 7, 8), "STALE4": (6, 7, 8), "STALE5": (6, 7, 8)}
LR = {"FT5": 1e-5, "FT4": 1e-4}
CANDS = ("K1:CLIP", "K2:FT5+W1", "K3:FT4+W1", "K4:FT5+W1+CLIP", "K5:FT4+W1+CLIP"); DESCR = ("FT5", "FT4")
FT_OF = {"K2:FT5+W1": "FT5", "K3:FT4+W1": "FT4", "K4:FT5+W1+CLIP": "FT5", "K5:FT4+W1+CLIP": "FT4"}
_G = {}


def init(clip):
    import torch
    torch.set_num_threads(1); torch.manual_seed(0)
    from bess.data import load_market, split
    from lib100 import incumbent_specs
    _G.update(market=load_market(), spec=incumbent_specs()[BAT]["spec"], devb=split()["dev_blocks"], clip=float(clip))


def plain(gates):
    from bess.online import HourBias, HourBiasPlus
    c = _G["clip"]; cat = {"W1": lambda: HourBias(0.25, 5), "K1:CLIP": lambda: HourBiasPlus(0.25, 5, clip=c)}
    if gates:
        cat["GK:CLIPinf"] = lambda: HourBiasPlus(0.25, 5, clip=np.inf)
    return cat


def ft_cells():
    from bess.online import HourBias, HourBiasPlus
    c = _G["clip"]
    return {"FT5": (1e-5, None), "FT4": (1e-4, None), "K2:FT5+W1": (1e-5, lambda: HourBias(0.25, 5)), "K3:FT4+W1": (1e-4, lambda: HourBias(0.25, 5)),
            "K4:FT5+W1+CLIP": (1e-5, lambda: HourBiasPlus(0.25, 5, clip=c)), "K5:FT4+W1+CLIP": (1e-4, lambda: HourBiasPlus(0.25, 5, clip=c))}


def ft_wrapper(spec, base, lr, inner):
    """Members fine-tuned in the run (private copies); the blend spec is rebuilt on them; `inner` (W1 or clipped W1) sees the fine-tuned forecast."""
    import torch
    from lib150 import blend_fns, day0
    from lib180 import OnlineSPOFineTune
    torch.manual_seed(0)
    fts = {a: OnlineSPOFineTune(mem, BAT, lr=lr) for a, mem in base.items()}
    fn, _ = blend_fns(spec, {a: ft.members for a, ft in fts.items()}, BAT, cached=False)

    class FT:
        pairs = []; pending = None

        def reset(self_):
            if inner is not None:
                inner.reset()

        def __call__(self_, o, p_hat):
            for ft in fts.values():
                ft.observe(o)
            p = day0(fn, o)
            return p if inner is None else inner(o, p)
    return FT(), fts


def per_block(daily, nb):
    d = np.asarray(daily); L = len(d) // nb
    return [float(d[i * L:(i + 1) * L].sum()) if i < nb - 1 else float(d[i * L:].sum()) for i in range(nb)]


def run_I(kind, fi, tname):
    from lib150 import FoldSet, blend_fns, day0, oracle_daily, rollout, transformed
    t0 = time.time(); fs = _G.setdefault(f"fs_{kind}", FoldSet(kind)); fid, fname, days = fs.folds[fi]; mk = transformed(fs.market, tname)
    members = fs.load_members(BAT, fname); fn, _ = blend_fns(fs.specs[BAT], members, BAT); raw = lambda o: day0(fn, o)
    out = {"task": "I", "kind": kind, "fold": int(fid), "transform": tname, "cells": {}, "daily": {}, "info": {}}
    tot, daily = rollout(mk, days, BAT, raw); out["cells"]["W0"] = float(tot); out["daily"]["W0"] = [float(x) for x in daily]
    for name, f in plain(gates=(kind == "dev" and tname == "identity")).items():
        tot, daily = rollout(mk, days, BAT, raw, f()); out["cells"][name] = float(tot); out["daily"][name] = [float(x) for x in daily]
    for name, (lr, inner) in ft_cells().items():
        w, fts = ft_wrapper(fs.specs[BAT], members, lr, inner() if inner else None); tot, daily = rollout(mk, days, BAT, raw, w)
        out["cells"][name] = float(tot); out["daily"][name] = [float(x) for x in daily]; out["info"][name] = {"n_skipped": int(sum(ft.n_skipped for ft in fts.values()) // len(fts))}
    out["oracle_daily"] = float(oracle_daily(mk, days, BAT)); out["time_s"] = time.time() - t0
    print(f"[I {kind} {fid} {tname}] " + " ".join(f"{k}={v - out['cells']['W1']:+.0f}" for k, v in out["cells"].items() if k != "W1") + f" ({out['time_s']:.0f}s)", flush=True)
    return out


def run_S(run, tname="identity"):
    from lib150 import oracle_daily, rollout, transformed
    from lib190 import RUNS, Segmented, load_set
    t0 = time.time(); mk = transformed(_G["market"], tname); spec = _G["spec"]; R = RUNS[run]; blocks = R["blocks"]; nb = len(blocks)
    days = np.concatenate([np.asarray(_G["devb"][k]) for k in blocks]); base = load_set(spec, BAT, *R["static"])
    static = Segmented(mk, spec, BAT, blocks, [R["static"]] * nb); out = {"task": "S", "run": run, "transform": tname, "cells": {}, "per_block": {}, "info": {}}
    tot, daily = rollout(mk, days, BAT, static); out["cells"]["W0"] = float(tot); out["per_block"]["W0"] = per_block(daily, nb)
    for name, f in plain(gates=False).items():
        tot, daily = rollout(mk, days, BAT, static, f()); out["cells"][name] = float(tot); out["per_block"][name] = per_block(daily, nb)
    for name, (lr, inner) in ft_cells().items():
        w, fts = ft_wrapper(spec, base, lr, inner() if inner else None); t1 = time.time(); tot, daily = rollout(mk, days, BAT, static, w)
        out["cells"][name] = float(tot); out["per_block"][name] = per_block(daily, nb)
        out["info"][name] = {"n_skipped": int(sum(ft.n_skipped for ft in fts.values()) // len(fts)), "time_s": time.time() - t1}
    out["oracle_daily"] = float(oracle_daily(mk, days, BAT)); out["time_s"] = time.time() - t0
    print(f"[S {run} {tname}] " + " ".join(f"{k}={v - out['cells']['W1']:+.0f}" for k, v in out["cells"].items() if k != "W1") + f" ({out['time_s']:.0f}s)", flush=True)
    return out


def dispatch(task):
    return run_I(*task[1:]) if task[0] == "I" else run_S(*task[1:])


def stage_run(procs):
    from bess.data import cv_folds, load_market
    from lib100 import Blend
    mk = load_market(); bl = Blend(mk, cv_folds()); clip = float(np.quantile(np.abs(bl.pred(BAT, "ens") - bl.Y), CLIP_Q))
    tasks = [("S", r) for r in RUN_BLOCKS] + [("I", kind, fi, tn) for kind, n in (("dev", 10), ("fwd", 7)) for fi in range(n) for tn in ("identity", "x0.7")]
    with Pool(procs, initializer=init, initargs=(clip,)) as pool:
        res = pool.map(dispatch, tasks, chunksize=1)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "raw.json").write_text(json.dumps({"clip": clip, "cells": res})); print("written raw.json", len(res), "clip", round(clip, 3), flush=True)


def stage_runs07(procs):
    """Amendment 1: the five long runs at 0.7x spread (kill-test for the lr 1e-4 fine-tune option)."""
    clip = json.load(open(OUT / "raw.json"))["clip"]
    with Pool(min(procs, 5), initializer=init, initargs=(clip,)) as pool:
        res = pool.map(dispatch, [("S", r, "x0.7") for r in RUN_BLOCKS], chunksize=1)
    bar = GAP / (TEST_DAYS / 28.2); T = {"bar_per_block_x0.7": bar, "cells": res, "summary": {}}
    for name in CANDS + DESCR:
        d = [c["per_block"][name][i] - c["per_block"]["W1"][i] for c in res for i in range(3)]
        T["summary"][name] = {"per_block_mean": float(np.mean(d)), "total": float(np.sum(d)), "pos": int(np.sum(np.asarray(d) > 0)), "runs": {c["run"]: float(c["cells"][name] - c["cells"]["W1"]) for c in res}, "blocks": d}
        print(f"{name:15s} per-block mean {np.mean(d):+6.1f} (bar {bar:+.1f}) total {np.sum(d):+6.0f} pos {int(np.sum(np.asarray(d) > 0))}/15 runs " + " ".join(f"{c['run']}:{c['cells'][name] - c['cells']['W1']:+.0f}" for c in res))
    T["summary"]["W1_minus_W0"] = {c["run"]: float(c["cells"]["W1"] - c["cells"]["W0"]) for c in res}; T["g2_max_excess"] = max(max(c["cells"].values()) - c["oracle_daily"] for c in res)
    T["kill"] = {n: bool(T["summary"][n]["per_block_mean"] < bar) for n in ("K3:FT4+W1", "K5:FT4+W1+CLIP")}
    (OUT / "raw_runs07.json").write_text(json.dumps(T)); print("W1-W0", T["summary"]["W1_minus_W0"], "kill", T["kill"], "G2", T["g2_max_excess"], flush=True)


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def stage_score():
    R = json.load(open(OUT / "raw.json")); cells = R["cells"]; I = [c for c in cells if c["task"] == "I"]; S = {c["run"]: c for c in cells if c["task"] == "S"}
    T = {"clip": R["clip"], "gap": GAP, "gates": {}, "candidates": {}, "blocks": {}, "readings": {}, "additivity": {}, "run_blocks": {}}
    # ---- gates
    r170 = {k: json.load(open(ROOT / f"results/170_online/raw_{k}.json"))["folds"] for k in ("dev", "fwd")}
    g0 = max(abs(c["cells"][n] - r170[c["kind"]][str(c["fold"])]["cells"][f"identity|{BAT}|{s}"]["total"]) for c in I if c["transform"] == "identity" for n, s in (("W0", "W0"), ("W1", "W1:s0.25")))
    r190 = {x["run"]: x for x in json.load(open(ROOT / "results/190_frame/raw_inrun.json")) if x["task"] == "S" and x["battery"] == BAT}
    g0s = max(abs(S[r]["cells"][n] - r190[r]["cells"][s]["total"]) for r in S for n, s in (("W0", "W0"), ("W1", "W1:s0.25")))
    g0f = max(abs(S[r]["cells"]["FT4"] - r190[r]["cells"]["R1:spo_lr1e-4"]["total"]) for r in ("REV", "STL"))
    gk = max(max(abs(a - w) for a, w in zip(c["daily"]["GK:CLIPinf"], c["daily"]["W1"])) for c in I if "GK:CLIPinf" in c["cells"])
    g2 = max(max(v for v in c["cells"].values()) - c["oracle_daily"] for c in cells)
    T["gates"] = {"G0_folds_max_abs": g0, "G0_runs_max_abs_W0_W1": g0s, "G0_FT4_REV_STL_max_abs": g0f, "GK_max_abs": gk, "G2_max_excess": g2,
                  "pass": bool(g0 <= 0.01 and g0s <= 0.01 and g0f <= 0.01 and gk == 0.0 and g2 <= 1e-6)}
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
    nb = TEST_DAYS / 28.2; w1_gain = pooled("W1", "W0")
    T["blocks"]["W1_minus_W0"] = w1_gain; T["blocks"]["W1_minus_W0_x0.7"] = pooled07("W1", "W0")
    T["readings"]["W1_vs_W0_test_scale"] = float(np.mean(w1_gain) * TEST_SPREAD * nb); T["readings"]["bar_per_block_identity"] = GAP / (TEST_SPREAD * nb); T["readings"]["bar_per_block_x0.7"] = GAP / nb
    for name in CANDS + DESCR:
        d = np.asarray(pooled(name, "W1")); d7 = np.asarray(pooled07(name, "W1")); dt = d * TEST_SPREAD; m, s = dt.mean(), dt.std(ddof=1); mu = nb * m; sd = math.sqrt(nb * s ** 2 + nb ** 2 * s ** 2 / len(dt))
        rec = {"blocks_vs_W1": d.tolist(), "blocks_vs_W1_x0.7": d7.tolist(), "mean_test": float(mu), "sd_test": float(sd), "p_gt_gap_rank_only": phi((mu - GAP) / sd) if sd > 0 else 0.0, "pos": int((d > 0).sum()),
               "x0.7_mean_test": float(d7.mean() * nb), "x0.7_pos": int((d7 > 0).sum()),
               "dev_identity": float(sum(fold("dev", "identity", name, "W1").values())), "fwd_identity": float(sum(fold("fwd", "identity", name, "W1").values())),
               "dev_x0.7": float(sum(fold("dev", "x0.7", name, "W1").values())), "fwd_x0.7": float(sum(fold("fwd", "x0.7", name, "W1").values())),
               "dev_identity_folds": [fold("dev", "identity", name, "W1")[k] for k in range(10)],
               "runs": {r: float(S[r]["cells"][name] - S[r]["cells"]["W1"]) for r in S}}
        T["candidates"][name] = rec
        T["run_blocks"][name] = {r: [S[r]["per_block"][name][i] - S[r]["per_block"]["W1"][i] for i in range(3)] for r in S}
    k1 = T["candidates"]["K1:CLIP"]
    for name in CANDS[1:]:
        r = T["candidates"][name]
        r["qualifies_abc"] = bool(r["mean_test"] > 0 and r["mean_test"] > k1["mean_test"] and r["x0.7_mean_test"] > 0 and r["p_gt_gap_rank_only"] > k1["p_gt_gap_rank_only"])
    for ft in DESCR:
        alone = {"pooled": float(np.sum(pooled(ft, "W0"))), "dev": float(sum(fold("dev", "identity", ft, "W0").values())), "fwd": float(sum(fold("fwd", "identity", ft, "W0").values())), "runs": float(sum(S[r]["cells"][ft] - S[r]["cells"]["W0"] for r in S))}
        st = f"K2:{ft}+W1" if ft == "FT5" else f"K3:{ft}+W1"
        stack = {"pooled": float(np.sum(pooled(st, "W1"))), "dev": float(sum(fold("dev", "identity", st, "W1").values())), "fwd": float(sum(fold("fwd", "identity", st, "W1").values())), "runs": float(sum(S[r]["cells"][st] - S[r]["cells"]["W1"] for r in S))}
        T["additivity"][ft] = {"alone_vs_W0": alone, "stacked_vs_W1": stack}
    ok = [n for n in CANDS[1:] if T["candidates"][n]["qualifies_abc"]]
    if ok:
        best = max(ok, key=lambda n: T["candidates"][n]["p_gt_gap_rank_only"]); pb = T["candidates"][best]["p_gt_gap_rank_only"]
        near5 = [n for n in ok if FT_OF[n] == "FT5" and pb - T["candidates"][n]["p_gt_gap_rank_only"] < 0.02]
        pick = max(near5, key=lambda n: T["candidates"][n]["p_gt_gap_rank_only"]) if near5 else best
    else:
        pick = "K1:CLIP"
    T["selection"] = {"qualified_abc": ok, "pick_before_packaging_gates": pick, "fallback": "K1:CLIP", "any_mean_above_gap": bool(any(T["candidates"][n]["mean_test"] > GAP for n in CANDS)),
                      "rule": "K1 is the fallback; a fine-tune candidate replaces it if its pooled mean is > 0 and above K1's, its x0.7 mean is > 0, its rank-only P(delta > gap) is above K1's, and the fine-tune packaging gates pass; lr 1e-5 preferred within 0.02 of the best P"}
    if not T["gates"]["pass"]:
        T["selection"] = {"void": True}
    (OUT / "table.json").write_text(json.dumps(T, indent=1, ensure_ascii=False))
    print("gates", json.dumps(T["gates"])); print("W1-W0 blocks", [round(x) for x in w1_gain], "test scale", round(T["readings"]["W1_vs_W0_test_scale"]), "| bar per block", round(T["readings"]["bar_per_block_identity"], 1))
    for n, r in T["candidates"].items():
        print(f"{n:15s} mean_test {r['mean_test']:+7.1f} sd {r['sd_test']:6.1f} P {r['p_gt_gap_rank_only']:.3f} pos {r['pos']}/10 | x0.7 {r['x0.7_mean_test']:+7.1f} pos {r['x0.7_pos']} | "
              f"dev {r['dev_identity']:+5.0f} fwd {r['fwd_identity']:+5.0f} dev.7 {r['dev_x0.7']:+5.0f} fwd.7 {r['fwd_x0.7']:+5.0f} runs {' '.join(f'{k}:{v:+.0f}' for k, v in r['runs'].items())} | {'合格(a-c)' if r.get('qualifies_abc') else ''}")
        print("                blocks", [round(x, 1) for x in r["blocks_vs_W1"]], "| run blocks", {k: [round(x) for x in v] for k, v in T["run_blocks"][n].items()})
    print("additivity", json.dumps(T["additivity"])); print("selection", json.dumps(T["selection"], ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=("run", "score", "runs07")); ap.add_argument("--procs", type=int, default=20); a = ap.parse_args()
    {"run": lambda: stage_run(a.procs), "score": stage_score, "runs07": lambda: stage_runs07(a.procs)}[a.stage]()


if __name__ == "__main__":
    main()
