"""250 (prereg results/250_LOSSLESS_FINETUNE_SHOT_PREREGISTRATION.md): data exploration behind the in-run fine-tuning package (lossless).
The packaged setting is fixed: SPO+ fine-tuning at lr 1e-4, 3 steps a day, guard 3, replay buffer capped at 100 days, with the clipped hour-bias
correction W1 on the tuned blend (bess.online.SpoFineTuneBlend). Exploration (descriptive; X2 decides one switch, freeze after run day 84 or not):
  X1  block x member-set table of the phase-240 readings (staleness distance, position in the run)            -- no new compute
  X2  runs chained across the hold-out gaps (CH3/CH4/CH5: forward member sets 3/4/5 over blocks t..9); at a gap weights and buffer stay and
      the unmatched day is dropped, so no hold-out day is scored or used as a target; cells W1, clipped W1, FT (cap 100), FT (cap 400),
      FT frozen after run day 84
  X3  the five 84-day runs again with daily revenue, forecasts and schedules logged: where the gain comes from
  X4  price-shape drift of each block from the member set's training blocks versus the W1 gain and the fine-tune gain
Stages: run (CPU, one thread per process), analyze. Writes results/250_shot/explore_raw.json, explore_summary.json.
usage: python scripts/250_explore.py --stage run|analyze [--procs 24]
"""
from __future__ import annotations
import argparse, json, site, sys, time
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results/250_shot"; P240 = ROOT / "results/240_last"; BAT = "lossless"; GAP = 84738.91 - 84568.74; NB = 367 / 28.2
RUN_BLOCKS = {"REV": (0, 1, 2), "LONG3": (3, 4, 5), "STL": (6, 7, 8), "STALE4": (6, 7, 8), "STALE5": (6, 7, 8)}
CHAINS = {"CH3": (("fwd", "fwd_3"), ((3, 4, 5), (6, 7, 8), (9,))), "CH4": (("fwd", "fwd_4"), ((4, 5), (6, 7, 8), (9,))), "CH5": (("fwd", "fwd_5"), ((5,), (6, 7, 8), (9,)))}
FT = {"FT100": dict(buffer=100), "FT400": dict(buffer=400), "FTfreeze84": dict(buffer=100, freeze_after=84),
      # amendment 1 (40-minute budget): cheaper update rules. M25 is the packaged one, the others are descriptive alternatives
      "M25": dict(buffer=100, minibatch=25), "B25": dict(buffer=25), "E4": dict(buffer=100, every=4), "Csmall": dict(buffer=100, tune=["cbest"]),
      "M25freeze84": dict(buffer=100, minibatch=25, freeze_after=84)}
CHEAP = ("M25", "B25", "E4", "Csmall")
SET_OF_RUN = {"REV": ("sets", "rev"), "LONG3": ("fwd", "fwd_3"), "STL": ("fwd", "fwd_3"), "STALE4": ("fwd", "fwd_4"), "STALE5": ("fwd", "fwd_5")}
_G = {}


def init(clip):
    import torch
    torch.set_num_threads(1); torch.manual_seed(0)
    from bess.data import load_market, split
    from lib100 import incumbent_specs
    _G.update(market=load_market(), spec=incumbent_specs()[BAT]["spec"], devb=split()["dev_blocks"], clip=float(clip))


def wrapper_of(cell, base):
    from bess.online import HourBias, HourBiasPlus, SpoFineTuneBlend
    from lib150 import blend_fns, day0
    c = _G["clip"]
    if cell == "W1":
        return HourBias(0.25, 5)
    if cell == "CLIPW1":
        return HourBiasPlus(0.25, 5, clip=c)
    make_blend = lambda mem: (lambda o, fn=blend_fns(_G["spec"], mem, BAT, cached=False)[0]: day0(fn, o))
    return SpoFineTuneBlend(base, make_blend, BAT, inner=HourBiasPlus(0.25, 5, clip=c), lr=1e-4, steps=3, guard=3.0, **FT[cell])


def roll(mk, segs, raw_fn, w):
    """Consecutive rollout over contiguous segments; SoC carries across a gap, the wrapper keeps its state but drops the unmatched day."""
    from bess.evaluator import run_rollout
    from lib150 import schedule
    if w is not None:
        w.reset()
    s = 5.0; daily, acts, fq, fp = [], [], [], []
    for i, seg in enumerate(segs):
        if i > 0 and w is not None:
            w.gap() if hasattr(w, "gap") else setattr(w, "pending", None)

        def day_fn(**o):
            p = np.asarray(raw_fn(o), float); q = p if w is None else np.asarray(w(o, p), float)
            fp.append(p.tolist()); fq.append(q.tolist())
            return schedule(q, float(o["initial_energy"]), BAT)
        r = run_rollout(day_fn, mk, np.asarray(seg), BAT, s0=s); s = float(r["end_energy"])
        daily += [float(x) for x in r["daily_revenue"]]; acts += np.asarray(r["actions"]).tolist()
    return daily, acts, fq, fp


def job(task):
    from lib150 import oracle_daily, transformed
    from lib190 import RUNS, Segmented, load_set
    kind, name, tname, cell = task; t0 = time.time(); mk = transformed(_G["market"], tname); spec = _G["spec"]; devb = _G["devb"]
    if kind == "R":
        src = RUNS[name]["static"]; groups = (RUN_BLOCKS[name],)
    else:
        src, groups = CHAINS[name]
    blocks = [k for g in groups for k in g]; segs = [np.concatenate([np.asarray(devb[k]) for k in g]) for g in groups]
    for sg in segs:
        assert np.all(np.diff(sg) == 1)
    static = Segmented(mk, spec, BAT, blocks, [src] * len(blocks)); out = {"kind": kind, "name": name, "transform": tname, "cell": cell, "blocks": blocks}
    if cell == "base":                                            # W0, W1, clipped W1 and the daily oracle in one job
        res = {}
        for c in ("W0", "W1", "CLIPW1"):
            d, a, fq, fp = roll(mk, segs, static, None if c == "W0" else wrapper_of(c, None)); res[c] = {"daily": d, "acts": a, "fq": fq}
            if c == "W0":
                res[c]["fp"] = fp
        out["cells"] = res; out["days"] = [int(x) for sg in segs for x in sg]
        if kind == "R":
            out["oracle_daily"] = float(oracle_daily(mk, segs[0], BAT))
    else:
        w = wrapper_of(cell, load_set(spec, BAT, *src)); d, a, fq, fp = roll(mk, segs, static, w)
        out["cells"] = {cell: {"daily": d, "acts": a, "fq": fq, "n_updates": w.n_updates, "n_skipped": w.n_skipped, "n_failed": w.n_failed, "update_s": w.update_s}}
    out["time_s"] = time.time() - t0
    print(f"[{kind} {name} {tname} {cell}] " + " ".join(f"{c}={sum(v['daily']):.0f}" for c, v in out["cells"].items()) + f" ({out['time_s']:.0f}s)", flush=True)
    return out


def stage_run(procs):
    clip = json.load(open(P240 / "raw.json"))["clip"]
    tasks = [("C", n, tn, c) for c in ("FT400", "FT100", "FTfreeze84") for n in CHAINS for tn in ("identity", "x0.7")]
    tasks += [("R", n, tn, "FT100") for n in RUN_BLOCKS for tn in ("identity", "x0.7")]
    tasks += [(k, n, tn, "base") for k, names in (("C", CHAINS), ("R", RUN_BLOCKS)) for n in names for tn in ("identity", "x0.7")]
    with Pool(procs, initializer=init, initargs=(clip,)) as pool:
        res = pool.map(job, tasks, chunksize=1)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "explore_raw.json").write_text(json.dumps({"clip": clip, "jobs": res})); print("written explore_raw.json", len(res), flush=True)


def stage_run2(procs):
    """Amendment 1: the cheaper update rules on the five 84-day runs, and the packaged one (M25) on the chains."""
    clip = json.load(open(P240 / "raw.json"))["clip"]
    tasks = [("C", n, tn, c) for c in ("M25", "M25freeze84") for n in CHAINS for tn in ("identity", "x0.7")] + [("R", n, tn, c) for c in CHEAP for n in RUN_BLOCKS for tn in ("identity", "x0.7")]
    with Pool(procs, initializer=init, initargs=(clip,)) as pool:
        res = pool.map(job, tasks, chunksize=1)
    (OUT / "explore_raw2.json").write_text(json.dumps({"clip": clip, "jobs": res})); print("written explore_raw2.json", len(res), flush=True)


def stage_analyze2():
    raw = json.load(open(OUT / "explore_raw.json")); raw2 = json.load(open(OUT / "explore_raw2.json")); J = {}
    for j in raw["jobs"] + raw2["jobs"]:
        J.setdefault((j["kind"], j["name"], j["transform"]), {"blocks": j["blocks"], "cells": {}})["cells"].update(j["cells"])
    bar = GAP / NB; T = {"bar_per_block_x0.7": bar, "runs": {}, "chains": {}, "gates": {}}
    nine = lambda tn, c: [float(np.mean([np.sum(np.asarray(J[("R", r, tn)]["cells"][c]["daily"][bl.index(b) * 28:(bl.index(b) + 1) * 28]) - np.asarray(J[("R", r, tn)]["cells"]["W1"]["daily"][bl.index(b) * 28:(bl.index(b) + 1) * 28])) for r, bl in RUN_BLOCKS.items() if b in bl])) for b in range(9)]
    for tn in ("identity", "x0.7"):
        T["runs"][tn] = {}
        for c in ("FT100",) + CHEAP:
            v = nine(tn, c); T["runs"][tn][c] = {"nine_blocks": v, "mean": float(np.mean(v)), "pos": int(np.sum(np.asarray(v) > 0)), "runs": {r: float(np.sum(J[("R", r, tn)]["cells"][c]["daily"]) - np.sum(J[("R", r, tn)]["cells"]["W1"]["daily"])) for r in RUN_BLOCKS},
                                 "update_s_per_run_mean": float(np.mean([J[("R", r, tn)]["cells"][c]["update_s"] for r in RUN_BLOCKS])), "n_failed": int(sum(J[("R", r, tn)]["cells"][c]["n_failed"] for r in RUN_BLOCKS))}
    # GH': M25 equals the full-batch setting on the first 25 run days
    T["gates"]["GH_M25_first25_max_abs"] = float(max(np.abs(np.asarray(J[("R", r, tn)]["cells"]["M25"]["daily"][:25]) - np.asarray(J[("R", r, tn)]["cells"]["FT100"]["daily"][:25])).max() for r in RUN_BLOCKS for tn in ("identity", "x0.7")))
    T["gates"]["n_failed_updates"] = int(sum(v.get("n_failed", 0) for j in J.values() for v in j["cells"].values())); T["gates"]["pass"] = bool(T["gates"]["GH_M25_first25_max_abs"] <= 0.01 and T["gates"]["n_failed_updates"] == 0)
    m = {c: T["runs"]["x0.7"][c]["mean"] for c in CHEAP}
    pick = "M25" if m["M25"] >= bar else (max((c for c in CHEAP if m[c] >= bar), key=lambda c: m[c]) if any(m[c] >= bar for c in CHEAP) else "M25")
    T["selection"] = {"pick": pick, "M25_above_bar": bool(m["M25"] >= bar), "any_above_bar": bool(any(v >= bar for v in m.values())), "picked_by_comparison": bool(pick != "M25"),
                      "rule": "M25 if its x0.7 nine-block mean is at or above the bar; else the best alternative at or above the bar; else M25 with the shortfall stated"}
    for tn in ("identity", "x0.7"):
        rec = {"chains": {}, "H": {}}
        for c in ("M25", "M25freeze84", "FT100"):
            late = {}
            for ch in CHAINS:
                j = J[("C", ch, tn)]; bl = j["blocks"]; d = np.asarray(j["cells"][c]["daily"]) - np.asarray(j["cells"]["W1"]["daily"]); pb = [float(d[i * 28:(i + 1) * 28].sum()) if i < len(bl) - 1 else float(d[i * 28:].sum()) for i in range(len(bl))]
                rec["chains"].setdefault(ch, {"blocks": bl})[c] = pb
                for i, b in enumerate(bl):
                    if i * 28 >= 84:
                        late.setdefault(b, []).append(pb[i])
            vals = {b: float(np.mean(v)) for b, v in sorted(late.items())}; rec["H"][c] = {"per_block": vals, "mean": float(np.mean(list(vals.values())))}
        T["chains"][tn] = rec
    T["switch"] = {"H_x0.7_M25": T["chains"]["x0.7"]["H"]["M25"]["mean"], "H_identity_M25": T["chains"]["identity"]["H"]["M25"]["mean"], "freeze_after_84": bool(T["chains"]["x0.7"]["H"]["M25"]["mean"] < 0)}
    (OUT / "explore_summary2.json").write_text(json.dumps(T, indent=1)); print("gates", json.dumps(T["gates"]), "bar", round(bar, 1))
    for tn in ("identity", "x0.7"):
        for c, r in T["runs"][tn].items():
            print(f"{tn:8s} {c:7s} nine-block mean {r['mean']:+6.1f} pos {r['pos']}/9 {[round(x) for x in r['nine_blocks']]} runs {' '.join(f'{k}:{v:+.0f}' for k, v in r['runs'].items())} update {r['update_s_per_run_mean']:.0f}s/run")
        for ch in CHAINS:
            print(f"{tn:8s} {ch} " + " | ".join(f"{c} {[round(x) for x in T['chains'][tn]['chains'][ch][c]]}" for c in ("M25", "M25freeze84", "FT100")))
        print(f"{tn:8s} H: " + " ".join(f"{c} {v['mean']:+.1f} {dict((b, round(x)) for b, x in v['per_block'].items())}" for c, v in T["chains"][tn]["H"].items()))
    print("selection", json.dumps(T["selection"])); print("switch", json.dumps(T["switch"]))


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float); ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def stage_analyze():
    from bess.data import cv_folds, load_market, split
    from lib190 import library_days
    mk = load_market(); devb = split()["dev_blocks"]; raw = json.load(open(OUT / "explore_raw.json"))
    J = {}
    for j in raw["jobs"]:
        J.setdefault((j["kind"], j["name"], j["transform"]), {"blocks": j["blocks"], "cells": {}})["cells"].update(j["cells"])
        if "days" in j:
            J[(j["kind"], j["name"], j["transform"])]["days"] = j["days"]
        if "oracle_daily" in j:
            J[(j["kind"], j["name"], j["transform"])]["oracle_daily"] = j["oracle_daily"]
    R240 = json.load(open(P240 / "raw.json")); S240 = {("identity", c["run"]): c for c in R240["cells"] if c["task"] == "S"}
    S240.update({("x0.7", c["run"]): c for c in json.load(open(P240 / "raw_runs07.json"))["cells"]}); I240 = [c for c in R240["cells"] if c["task"] == "I"]
    T = {"gates": {}, "X1": {}, "X2": {}, "X3": {}, "X4": {}}
    blk = lambda daily, i: float(np.sum(daily[i * 28:(i + 1) * 28])) if True else None
    # ---- gates: the deployable class reproduces the phase-240 cells; chains reproduce their cold-start prefix; nothing above the daily oracle
    gh = max(abs(sum(J[("R", r, tn)]["cells"][c]["daily"]) - S240[(tn, r)]["cells"][k]) for r in RUN_BLOCKS for tn in ("identity", "x0.7") for c, k in (("W0", "W0"), ("W1", "W1"), ("CLIPW1", "K1:CLIP"), ("FT100", "K5:FT4+W1+CLIP")))
    gc = max(abs(sum(J[("C", "CH3", tn)]["cells"][c]["daily"][:84]) - S240[(tn, "LONG3")]["cells"][k]) for tn in ("identity", "x0.7") for c, k in (("W1", "W1"), ("FT100", "K5:FT4+W1+CLIP"), ("FT400", "K5:FT4+W1+CLIP"), ("FTfreeze84", "K5:FT4+W1+CLIP")))
    g2 = max(max(sum(v["daily"]) for v in J[("R", r, tn)]["cells"].values()) - J[("R", r, tn)]["oracle_daily"] for r in RUN_BLOCKS for tn in ("identity", "x0.7"))
    nfail = sum(v.get("n_failed", 0) for j in J.values() for v in j["cells"].values())
    T["gates"] = {"GH_runs_max_abs": gh, "GC_chain_prefix_max_abs": gc, "G2_max_excess": g2, "n_failed_updates": nfail, "pass": bool(gh <= 0.01 and gc <= 0.01 and g2 <= 1e-6 and nfail == 0)}
    # ---- X1: block x member-set table (phase-240 readings; K5 = FT4+W1+CLIP against W1, and W1 against W0)
    last_train = {"rev": None, **{f"fwd_{t}": t - 1 for t in range(3, 10)}}
    rows = []
    for tn in ("identity", "x0.7"):
        for r, bl in RUN_BLOCKS.items():
            c = S240[(tn, r)]; st = SET_OF_RUN[r][1]
            for i, b in enumerate(bl):
                rows.append({"transform": tn, "source": r, "set": st, "block": b, "position": i, "dist": None if last_train[st] is None else b - last_train[st],
                             "ft": c["per_block"]["K5:FT4+W1+CLIP"][i] - c["per_block"]["W1"][i], "w1": c["per_block"]["W1"][i] - c["per_block"]["W0"][i]})
        for c in I240:
            if c["transform"] == tn:
                rows.append({"transform": tn, "source": c["kind"], "set": f"{c['kind']}_{c['fold']}", "block": c["fold"], "position": 0, "dist": 1 if c["kind"] == "fwd" else 0,
                             "ft": c["cells"]["K5:FT4+W1+CLIP"] - c["cells"]["W1"], "w1": c["cells"]["W1"] - c["cells"]["W0"]})
    T["X1"]["rows"] = rows
    for tn in ("identity", "x0.7"):
        rr = [r for r in rows if r["transform"] == tn]
        by_block = {b: {"fresh_dev": [r["ft"] for r in rr if r["source"] == "dev" and r["block"] == b], "forward_dist1": [r["ft"] for r in rr if r["dist"] == 1 and r["position"] == 0 and r["block"] == b],
                        "stale_dist2plus_or_warm": [r["ft"] for r in rr if r["source"] not in ("dev", "fwd") and not (r["dist"] == 1 and r["position"] == 0) and r["block"] == b]} for b in range(10)}
        cold = [r for r in rr if r["position"] == 0 and r["dist"] is not None]
        T["X1"][tn] = {"by_block": by_block, "cold_start_by_dist": {str(d): [round(r["ft"], 1) for r in cold if r["dist"] == d] for d in sorted({r["dist"] for r in cold})},
                       "mean_fresh_dev": float(np.mean([r["ft"] for r in rr if r["source"] == "dev"])), "mean_forward_cold": float(np.mean([r["ft"] for r in rr if r["source"] == "fwd"])),
                       "mean_run_first_block": float(np.mean([r["ft"] for r in rr if r["source"] in RUN_BLOCKS and r["position"] == 0])),
                       "mean_run_later_blocks": float(np.mean([r["ft"] for r in rr if r["source"] in RUN_BLOCKS and r["position"] > 0]))}
    # ---- X2: horizon. per-block differences against W1 on the chains; blocks from run day 85 on; one value per distinct block
    for tn in ("identity", "x0.7"):
        rec = {"chains": {}, "H": {}}
        late = {c: {} for c in FT}
        for ch, (_, groups) in CHAINS.items():
            j = J[("C", ch, tn)]; bl = j["blocks"]; w1 = j["cells"]["W1"]["daily"]; rec["chains"][ch] = {"blocks": bl}
            for c in list(FT) + ["CLIPW1"]:
                d = np.asarray(j["cells"][c]["daily"]) - np.asarray(w1); pb = [float(d[i * 28:(i + 1) * 28].sum()) if i < len(bl) - 1 else float(d[i * 28:].sum()) for i in range(len(bl))]
                rec["chains"][ch][c] = pb
                if c in FT:
                    for i, b in enumerate(bl):
                        if i * 28 >= 84:
                            late[c].setdefault(b, []).append(pb[i])
        for c in FT:
            vals = {b: float(np.mean(v)) for b, v in sorted(late[c].items())}; rec["H"][c] = {"per_block": vals, "mean": float(np.mean(list(vals.values()))), "n_distinct_blocks": len(vals)}
        cold = {b: float(np.mean([S240[(tn, r)]["per_block"]["K5:FT4+W1+CLIP"][bl.index(b)] - S240[(tn, r)]["per_block"]["W1"][bl.index(b)] for r, bl in RUN_BLOCKS.items() if b in bl])) for b in (6, 7, 8)}
        warm = {b: float(np.mean([rec["chains"][ch]["FT100"][J[("C", ch, tn)]["blocks"].index(b)] for ch in CHAINS])) for b in (6, 7, 8)}
        rec["warm_vs_cold_blocks_6_8"] = {"cold_start": cold, "warm_chained": warm, "warm_mean": float(np.mean(list(warm.values()))), "cold_mean": float(np.mean(list(cold.values())))}
        d400 = []
        for ch in CHAINS:
            j = J[("C", ch, tn)]; a = np.asarray(j["cells"]["FT400"]["daily"]) - np.asarray(j["cells"]["FT100"]["daily"]); d400.append({"chain": ch, "total_from_day_101": float(a[100:].sum()), "per_block_from_day_101": float(a[100:].sum() / (len(a[100:]) / 28)), "before_day_101_max_abs": float(np.abs(a[:100]).max())})
        rec["cap400_minus_cap100"] = d400
        rec["update_seconds"] = {ch: {c: J[("C", ch, tn)]["cells"][c]["update_s"] for c in FT} for ch in CHAINS}
        T["X2"][tn] = rec
    T["X2"]["switch"] = {"H_x0.7_FT100": T["X2"]["x0.7"]["H"]["FT100"]["mean"], "H_identity_FT100": T["X2"]["identity"]["H"]["FT100"]["mean"], "freeze_after_84": bool(T["X2"]["x0.7"]["H"]["FT100"]["mean"] < 0),
                         "rule": "freeze after run day 84 iff the x0.7 horizon reading of the packaged setting is negative"}
    # ---- X3: where the gain comes from (five 84-day runs; weights 1, 1, 1/3, 1/3, 1/3 so that blocks 6-8 count once)
    wt = {"REV": 1.0, "LONG3": 1.0, "STL": 1 / 3, "STALE4": 1 / 3, "STALE5": 1 / 3}
    for tn in ("identity", "x0.7"):
        scale = 0.7 if tn == "x0.7" else 1.0; per_run = {}; pool = []
        for r in RUN_BLOCKS:
            j = J[("R", r, tn)]; days = np.asarray(j["days"]); c = j["cells"]; d = np.asarray(c["FT100"]["daily"]) - np.asarray(c["W1"]["daily"]); dc = np.asarray(c["FT100"]["daily"]) - np.asarray(c["CLIPW1"]["daily"])
            price = scale * mk.price[days + 7]; spread = price.max(1) - price.min(1); wk = np.isin(mk.dow[days + 7], (1, 7)); month = mk.month[days + 7]
            fq, fc, fp = np.asarray(c["FT100"]["fq"]), np.asarray(c["CLIPW1"]["fq"]), np.asarray(c["W0"]["fp"]); a_ft, a_w1 = np.asarray(c["FT100"]["acts"]), np.asarray(c["W1"]["acts"])
            order = np.argsort(-d); top10 = float(d[order[:10]].sum()); t3 = np.quantile(spread, [1 / 3, 2 / 3]); terc = np.digitize(spread, t3)
            ft_change, w1_change = fq - fc, fc - fp
            per_run[r] = {"total_vs_W1": float(d.sum()), "total_vs_clipped_W1": float(dc.sum()), "days_changed": int((np.abs(d) > 1e-9).sum()), "n_days": int(len(d)), "days_pos": int((d > 1e-9).sum()), "days_neg": int((d < -1e-9).sum()),
                          "top10_days_sum": top10, "top10_share_of_total": float(top10 / d.sum()) if abs(d.sum()) > 1e-9 else None, "bottom10_days_sum": float(d[order[-10:]].sum()),
                          "weekend": float(d[wk].sum()), "weekday": float(d[~wk].sum()), "n_weekend": int(wk.sum()),
                          "by_month": {int(m): float(d[month == m].sum()) for m in np.unique(month)}, "by_spread_tercile": [float(d[terc == k].sum()) for k in range(3)],
                          "spike_days": int((price.max(1) >= 150 * scale).sum()), "on_spike_days": float(d[price.max(1) >= 150 * scale].sum()),
                          "by_third": [float(d[i * 28:(i + 1) * 28].sum()) for i in range(3)], "cum_by_week": [float(d[:k].sum()) for k in range(7, 85, 7)],
                          "mean_abs_ft_change_by_hour": np.abs(ft_change).mean(0).round(3).tolist(), "mean_ft_change_by_hour": ft_change.mean(0).round(3).tolist(), "mean_w1_change_by_hour": w1_change.mean(0).round(3).tolist(),
                          "corr_ft_change_vs_w1_change": float(np.corrcoef(ft_change.ravel(), w1_change.ravel())[0, 1]), "mean_abs_ft_change": float(np.abs(ft_change).mean()), "mean_abs_w1_change": float(np.abs(w1_change).mean()),
                          "mean_abs_ft_change_by_third": [float(np.abs(ft_change[i * 28:(i + 1) * 28]).mean()) for i in range(3)],
                          "days_schedule_differs": int((np.abs(a_ft - a_w1).max(1) > 1e-6).sum()), "forecast_mae_static": float(np.abs(fp - price).mean()), "forecast_mae_clipped_W1": float(np.abs(fc - price).mean()), "forecast_mae_ft": float(np.abs(fq - price).mean()),
                          "n_skipped": c["FT100"]["n_skipped"], "update_s": c["FT100"]["update_s"]}
            pool.append((wt[r], per_run[r]))
        W = lambda key: float(sum(w * p[key] for w, p in pool))
        T["X3"][tn] = {"per_run": per_run, "pooled_weighted": {"total_vs_W1": W("total_vs_W1"), "total_vs_clipped_W1": W("total_vs_clipped_W1"), "top10_days_sum": W("top10_days_sum"), "top10_share": W("top10_days_sum") / W("total_vs_W1"),
                                                                "weekend": W("weekend"), "weekday": W("weekday"), "on_spike_days": W("on_spike_days"), "by_spread_tercile": [float(sum(w * p["by_spread_tercile"][k] for w, p in pool)) for k in range(3)],
                                                                "by_third": [float(sum(w * p["by_third"][k] for w, p in pool)) for k in range(3)], "days_changed_share": float(sum(w * p["days_changed"] for w, p in pool) / sum(w * p["n_days"] for w, p in pool)),
                                                                "corr_ft_change_vs_w1_change_mean": float(np.mean([p["corr_ft_change_vs_w1_change"] for _, p in pool]))}}
    # ---- X4: price-shape drift. shape of a block = mean over its days of the within-day z-scored hourly price
    def shape(days):
        p = mk.price[np.asarray(days) + 7].astype(float); z = (p - p.mean(1, keepdims=True)) / np.maximum(p.std(1, keepdims=True), 1e-9)
        return z.mean(0)
    S = {b: shape(devb[b]) for b in range(10)}; folds = cv_folds()

    def train_days(st):
        if st.startswith("dev_"):
            return np.asarray(folds[int(st.split("_")[1])][0])
        return library_days("fwd", st) if st.startswith("fwd_") else library_days("sets", st)
    pts = {}
    for r in rows:
        key = (r["transform"], r["set"], r["block"], r["position"])
        if key not in pts:
            pts[key] = {**r, "drift": float(np.sqrt(np.mean((S[r["block"]] - shape(train_days(r["set"]))) ** 2)))}
    for tn in ("identity", "x0.7"):
        pp = [v for k, v in pts.items() if k[0] == tn]; dr = np.array([v["drift"] for v in pp]); ft = np.array([v["ft"] for v in pp]); w1 = np.array([v["w1"] for v in pp])
        cold = [v for v in pp if v["position"] == 0]
        T["X4"][tn] = {"n_points": len(pp), "spearman_drift_vs_ft": spearman(dr, ft), "spearman_drift_vs_w1": spearman(dr, w1), "spearman_w1_vs_ft": spearman(w1, ft),
                       "cold_only": {"n_points": len(cold), "spearman_drift_vs_ft": spearman(np.array([v["drift"] for v in cold]), np.array([v["ft"] for v in cold])), "spearman_drift_vs_w1": spearman(np.array([v["drift"] for v in cold]), np.array([v["w1"] for v in cold]))},
                       "drift_fresh_dev_mean": float(np.mean([v["drift"] for v in pp if v["source"] == "dev"])), "drift_forward_mean": float(np.mean([v["drift"] for v in pp if v["source"] == "fwd"])),
                       "drift_runs_mean": float(np.mean([v["drift"] for v in pp if v["source"] in RUN_BLOCKS])), "points": [{k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()} for v in pp]}
    (OUT / "explore_summary.json").write_text(json.dumps(T, indent=1))
    print("gates", json.dumps(T["gates"]))
    for tn in ("identity", "x0.7"):
        x1 = T["X1"][tn]; print(f"X1 {tn}: fresh dev {x1['mean_fresh_dev']:+.1f}/block, forward cold {x1['mean_forward_cold']:+.1f}, run first block {x1['mean_run_first_block']:+.1f}, run later blocks {x1['mean_run_later_blocks']:+.1f}; cold start by distance {x1['cold_start_by_dist']}")
        print("   by block (fresh | forward | stale-or-warm):", {b: tuple([round(float(np.mean(v)), 0) if v else None for v in x1["by_block"][b].values()]) for b in range(10)})
        x2 = T["X2"][tn]
        for ch in CHAINS:
            print(f"X2 {tn} {ch} blocks {x2['chains'][ch]['blocks']}: " + " | ".join(f"{c} {[round(x) for x in x2['chains'][ch][c]]}" for c in ("FT100", "FT400", "FTfreeze84", "CLIPW1")))
        print(f"X2 {tn} H: " + " ".join(f"{c} {x2['H'][c]['mean']:+.1f} {dict((b, round(v)) for b, v in x2['H'][c]['per_block'].items())}" for c in FT), "| warm vs cold 6-8:", round(x2["warm_vs_cold_blocks_6_8"]["warm_mean"], 1), round(x2["warm_vs_cold_blocks_6_8"]["cold_mean"], 1), "| cap400-cap100 from day 101:", [round(d["per_block_from_day_101"], 1) for d in x2["cap400_minus_cap100"]])
        x3 = T["X3"][tn]["pooled_weighted"]; print(f"X3 {tn}: total {x3['total_vs_W1']:+.0f} (vs clipped W1 {x3['total_vs_clipped_W1']:+.0f}), top-10 days {x3['top10_days_sum']:+.0f} share {x3['top10_share']:.2f}, weekend {x3['weekend']:+.0f} weekday {x3['weekday']:+.0f}, spike days {x3['on_spike_days']:+.0f}, spread terciles {[round(x) for x in x3['by_spread_tercile']]}, thirds {[round(x) for x in x3['by_third']]}, days changed {x3['days_changed_share']:.2f}, corr(ft change, w1 change) {x3['corr_ft_change_vs_w1_change_mean']:+.2f}")
        x4 = T["X4"][tn]; print(f"X4 {tn}: n {x4['n_points']} spearman drift~ft {x4['spearman_drift_vs_ft']:+.2f} drift~w1 {x4['spearman_drift_vs_w1']:+.2f} w1~ft {x4['spearman_w1_vs_ft']:+.2f} | cold only n {x4['cold_only']['n_points']} drift~ft {x4['cold_only']['spearman_drift_vs_ft']:+.2f} | drift fresh {x4['drift_fresh_dev_mean']:.3f} forward {x4['drift_forward_mean']:.3f} runs {x4['drift_runs_mean']:.3f}")
    print("switch", json.dumps(T["X2"]["switch"]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=("run", "analyze", "run2", "analyze2")); ap.add_argument("--procs", type=int, default=24); a = ap.parse_args()
    {"run": lambda: stage_run(a.procs), "analyze": stage_analyze, "run2": lambda: stage_run2(a.procs), "analyze2": stage_analyze2}[a.stage]()


if __name__ == "__main__":
    main()
