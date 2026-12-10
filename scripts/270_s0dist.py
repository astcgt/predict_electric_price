"""270 (prereg results/270_S0_DIST_ABLATION_PREREGISTRATION.md): training start-SoC distribution of the SPO+ members, everything else fixed.
  C  60/20/20 (the paired control: results/190_adv/<member>__ctl_*, reproduced by gate GI)
  Z  s0 = 0 for every training sample                                  s0_cum = (1, 1)
  E  deployment share over a full-year run: 0 MWh 365/366, 5 MWh 1/366  s0_cum = (365/366, 365/366)
Only the dfl:spo members change (dfl_44, e5fourier_dfl, tl_spo_a0.5); e1full_mse (MSE) is the control in every arm.
Evaluation = the final2 pipelines on dev leave-one-block-out folds: lossless blend -> in-run SPO+ fine-tune (M25) -> clipped hour bias;
lossy blend -> clipped hour bias. Descriptive cells W0 (blend) and CLIPW1 (blend -> clipped hour bias).
Stages: train (GPU; one member, arms Z and E, dev 10 folds x seeds 0,1), gate (GPU; inert C retrain on fold 0 seed 0, three members),
a0 (CPU; full-year start-SoC replay), eval (CPU), score (CPU).
usage: python scripts/270_s0dist.py --stage train|gate|a0|eval|score [--member dfl_44] [--procs 20]
"""
from __future__ import annotations
import argparse, glob, json, os, re, site, subprocess, sys, time
_us = site.getusersitepackages()                      # python -I drops the user site-packages where torch lives
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
EXP = "270_s0dist"; OUT = ROOT / "results" / EXP; CTL_EXP = "190_adv"; FRAME = ROOT / "results/270_frame"
SPO_MEMBERS = ("dfl_44", "e5fourier_dfl", "tl_spo_a0.5")
ARMS = {"Z": (1.0, 1.0), "E": (365.0 / 366.0, 365.0 / 366.0)}
P_EXPECT = {"C": (0.6, 0.2, 0.2), "Z": (1.0, 0.0, 0.0), "E": (365.0 / 366.0, 0.0, 1.0 / 366.0)}
Y_DEV = {"lossless": 110.8, "lossy": 100.0}; B = ("lossless", "lossy"); SEEDSETS = ((0, 1), (0,), (1,)); TOL = 0.01
ALIAS = {"cbest": {"lossless": "dfl_44", "lossy": "dfl_44"}, "ebest": {"lossless": "e5fourier_dfl", "lossy": "e1full_mse"}, "tlspo": {"lossy": "tl_spo_a0.5"}}
CLIP = {"lossless": 23.2987441522995, "lossy": 17.838400490197756}   # the final2 manifests (results/240_last, results/230_last raw.json)
FINAL2 = {"lossless": "FT", "lossy": "CLIPW1"}
GC_REF = {"lossless": -10.139361350244144, "lossy": 12.422418554284377}        # 190A/210: paired control minus stored members, dev total
SMOKE = False


def member_cfg(name):
    hits = [p for p in glob.glob(str(ROOT / "results/100_forward" / f"{name}_*" / "config.json")) if re.search(rf"/{re.escape(name)}_[0-9a-f]{{8}}/config\.json$", p)]
    assert len(hits) == 1, (name, hits)
    return json.load(open(hits[0]))


def dev_folds():
    from bess.data import cv_folds, split
    hold = set(np.concatenate(split()["holdout_blocks"]).tolist()); out = [(np.asarray(tr), np.asarray(te), f"dev_fold_{i}") for i, (tr, te) in enumerate(cv_folds())]
    for tr, te, _ in out:
        assert not (set(tr.tolist()) | set(te.tolist())) & hold, "GH: hold-out days must not appear"
        assert not set(tr.tolist()) & set(te.tolist())
    return out


def make_runner(member, arm, seeds, device, folds):
    import torch
    import bess.dfl as D
    from bess.cv import Runner
    from bess.dfl import make_dfl_loss
    from bess.features import fit_norm
    from bess.train import point_loss, predict_obs, train_forecaster

    class S0Runner(Runner):
        def fit(self, train_days, seed, ckpt, fname):
            cfg = self.cfg; dev = torch.device(self.device)
            assert str(cfg.get("loss", "")).startswith("dfl:spo")
            base = make_dfl_loss({**cfg, "seed": seed}, fit_norm(self.market, train_days), dev)
            orig = D.sample_s0; cnt = {"0": 0, "2.5": 0, "5": 0, "other": 0}

            def counting(n, device, gen=None, cum=(0.6, 0.8)):           # value-neutral: counts the draws for gate GV
                s = orig(n, device, gen, cum)
                cnt["0"] += int((s == 0.0).sum()); cnt["2.5"] += int((s == 2.5).sum()); cnt["5"] += int((s == 5.0).sum())
                cnt["other"] += int(n - (s == 0.0).sum() - (s == 2.5).sum() - (s == 5.0).sum())
                return s

            def loss_fn(model, xb, yb, mb, idx, cfg_, X):          # same call path as the 190_adv control
                return base(model, xb, yb, mb, idx, cfg_, X)
            D.sample_s0 = counting
            try:
                model, norm, info = train_forecaster(cfg, self.market, train_days, self.device, seed, None, loss_fn=loss_fn)
            finally:
                D.sample_s0 = orig
            Path(ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": model.state_dict(), "norm": norm, "cfg": cfg}, str(ckpt) + ".final")
            (self.dir / f"{fname}_seed{seed}_diag.json").write_text(json.dumps({"s0_counts": cnt, "s0_cum": cfg.get("s0_cum"), "train_time_s": info["train_time_s"],
                                                                               "final_loss": info["train_loss"][-1]}))
            return (lambda obs: predict_obs(model, norm, cfg, obs)), info

    cfg = {**member_cfg(member), "name": f"{member}__{arm}"}
    if arm in ARMS:
        cfg["s0_cum"] = list(ARMS[arm])
    if SMOKE:
        cfg["epochs"] = 3
    r = S0Runner(OUT.name, cfg, seeds, device, mode="dev"); r.folds = folds
    return r


def stage_train(member, seeds, device, arms, folds_sel=None, tag="train"):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    folds = dev_folds()
    if folds_sel:
        folds = [f for f in folds if f[2] in folds_sel]
    if SMOKE:
        folds = [(tr, te[:3], f) for tr, te, f in folds]
    t0 = time.time()
    for arm in arms:
        r = make_runner(member, arm, seeds, device, folds); r.run()
        print(f"[{EXP}/{member}] {arm} done ({time.time() - t0:.0f}s)", flush=True)
    (OUT / f"DONE_{tag}_{member}").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


# ----------------------------------------------------------------------------- CPU
_G = {}


def _dir(member, arm):
    from lib150 import rdir
    if arm == "C" or member not in SPO_MEMBERS:
        return rdir(f"{CTL_EXP}/{member}__ctl")
    return rdir(f"{EXP}/{member}__{arm}")


def _init():
    import torch
    torch.set_num_threads(1)
    from bess.data import load_market
    from lib150 import incumbent_specs
    if "mk" not in _G:
        _G["mk"] = load_market(); _G["folds"] = {f: te for _, te, f in dev_folds()}; _G["specs"] = {x: incumbent_specs()[x]["spec"] for x in B}


def _members(spec, b, arm, fname, seeds):
    import bess.combo as C
    from lib150 import DEV_DIRS, rdir
    out = {}
    for a in [p["name"] for p in spec["parts"] if p["type"] == "member"]:
        d = rdir(DEV_DIRS[a][b]) if arm == "stored" else _dir(ALIAS[a][b], arm)
        out[a] = C.load_members(d, fname, seeds)
    return out


def _roll(mk, days, b, raw_fn, w):
    from bess.evaluator import run_rollout
    from lib150 import schedule
    if w is not None:
        w.reset()

    def day_fn(**o):
        p = np.asarray(raw_fn(o), float); q = p if w is None else np.asarray(w(o, p), float)
        return schedule(q, float(o["initial_energy"]), b)
    r = run_rollout(day_fn, mk, np.asarray(days), b)
    return [float(x) for x in r["daily_revenue"]], [float(e[0]) for e in r["energies"]]


def eval_cell(task):
    _init()
    from bess.online import HourBiasPlus, SpoFineTuneBlend
    from lib150 import blend_fns, day0, oracle_daily
    arm, fname, b, seeds, kind = task
    mk = _G["mk"]; days = _G["folds"][fname]; spec = _G["specs"][b]; t0 = time.time()
    fn, _ = blend_fns(spec, _members(spec, b, arm, fname, seeds), b, cached=True); raw = lambda o: day0(fn, o)
    out = {"arm": arm, "fold": fname, "battery": b, "seeds": list(seeds), "kind": kind, "cells": {}}
    if kind == "base":
        for c in ("W0", "CLIPW1"):
            d, s0 = _roll(mk, days, b, raw, None if c == "W0" else HourBiasPlus(0.25, 5, clip=CLIP[b]))
            out["cells"][c] = {"daily": d, "start_soc": s0}
        if arm == "C" and len(seeds) == 2:
            out["oracle_daily"] = float(oracle_daily(mk, days, b))
    else:                                              # FT / FT_rep: the lossless final2 pipeline
        base = _members(spec, b, arm, fname, seeds)
        make_blend = lambda mem: (lambda o, f=blend_fns(spec, mem, b, cached=False)[0]: day0(f, o))
        w = SpoFineTuneBlend(base, make_blend, b, inner=HourBiasPlus(0.25, 5, clip=CLIP[b]), lr=1e-4, steps=3, guard=3.0, buffer=100, minibatch=25, seed=0)
        d, s0 = _roll(mk, days, b, raw, w)
        out["cells"]["FT"] = {"daily": d, "start_soc": s0, "n_updates": w.n_updates, "n_skipped": w.n_skipped, "n_failed": w.n_failed}
    out["time_s"] = time.time() - t0
    print(f"[{arm} {fname} {b} {seeds} {kind}] " + " ".join(f"{c}={sum(v['daily']):.0f}" for c, v in out["cells"].items()) + f" ({out['time_s']:.0f}s)", flush=True)
    return out


def stage_eval(procs):
    from multiprocessing import Pool
    tasks = []
    fn = [f"dev_fold_{i}" for i in range(10)]
    for b in B:
        for f in fn:
            tasks.append(("stored", f, b, (0, 1), "base"))
            for arm in ("C", "Z", "E"):
                for s in SEEDSETS:
                    tasks.append((arm, f, b, s, "base"))
                    if b == "lossless":
                        tasks.append((arm, f, b, s, "FT"))
    tasks.append(("C", "dev_fold_0", "lossless", (0, 1), "FT_rep"))
    tasks.sort(key=lambda t: t[4] == "base")              # long fine-tune jobs first
    with Pool(procs) as pool:
        res = pool.map(eval_cell, tasks, chunksize=1)
    FRAME.mkdir(parents=True, exist_ok=True)
    (FRAME / "raw.json").write_text(json.dumps({"cells": res})); print("written raw.json", len(res), flush=True)


def stage_a0():
    """Full-year (366-day) consecutive replay, day 1 at 5 MWh, single-day LP/MILP with terminal value 0: start-SoC distribution."""
    from bess.data import load_market, N_HIST
    from bess.evaluator import run_rollout
    from lib150 import schedule
    mk = load_market(); out = {}
    for b in B:
        for name in ("mean7", "oracle"):
            def day_fn(**o):
                k = int(np.where((mk.month == o["month"]) & (mk.dom == o["day"]))[0][-1])
                p = mk.price[k] if name == "oracle" else np.asarray(o["past_realized_da_prices"], float).mean(1)
                return schedule(p, float(o["initial_energy"]), b)
            r = run_rollout(day_fn, mk, np.arange(mk.n_days), b)
            s0 = np.asarray([e[0] for e in r["energies"]])
            out[f"{b}|{name}"] = {"n_days": int(len(s0)), "first_day_soc": float(s0[0]), "share_zero_after_day1": float(np.mean(s0[1:] < 0.01)),
                                  "share_5_all": float(np.mean(s0 > 4.99)), "share_between_all": float(np.mean((s0 >= 0.01) & (s0 <= 4.99))), "total": float(r["total_revenue"])}
            print(b, name, out[f"{b}|{name}"], flush=True)
    FRAME.mkdir(parents=True, exist_ok=True); (FRAME / "a0.json").write_text(json.dumps(out, indent=1))


def verdict(d, y, both_pos):
    return ("高於對照" if both_pos else "值得補種子") if d > 2 * y else "值得補種子" if d > y else "低於對照" if d < -y else "無差異"


def shape(vals):
    if max(abs(v) for v in vals) < 1e-6:
        return {"degenerate_all_zero": True, "values": [float(v) for v in vals]}
    txt = subprocess.run(["postflight", "shape", "--values=" + " ".join(f"{v:.4f}" for v in vals)], capture_output=True, text=True).stdout
    g = lambda pat: float(re.search(pat, txt).group(1))
    rec = {"values": [float(v) for v in vals], "n": len(vals), "sd": g(r"sd = ([\d.]+)"), "max_gap": g(r"最大相鄰間隔 = ([\d.]+)"),
           "main_group_sd": g(r"主群 sd = ([\d.]+)"), "ratio": g(r"最大間隔 ÷ 主群 sd = ([\d.]+|inf)｜"), "critical": g(r"臨界值.*?= ([\d.]+)\n")}
    rec["multimodal"] = rec["ratio"] > rec["critical"]
    return rec


def binom_ok(k, n, p, z=3.29):                         # two-sided 99.9% normal interval for a share (exact when p is 0 or 1)
    if p in (0.0, 1.0):
        return k == round(n * p)
    sd = (p * (1 - p) / n) ** 0.5
    return abs(k / n - p) <= z * sd + 0.5 / n


def stage_score():
    R = json.load(open(FRAME / "raw.json")); A0 = json.load(open(FRAME / "a0.json"))
    dev = [f"dev_fold_{i}" for i in range(10)]
    cell = {}
    for c in R["cells"]:
        for name, v in c["cells"].items():
            cell[(c["arm"], c["fold"], c["battery"], tuple(c["seeds"]), name if c["kind"] != "FT_rep" else "FT_rep")] = v
    orc = {(c["fold"], c["battery"]): c["oracle_daily"] for c in R["cells"] if "oracle_daily" in c}
    T = {"gates": {}, "primary": {}, "descriptive": {}, "standalone": {}, "member_mae": {}, "a0": A0}; S = {}
    # GI: inert retrain == 190_adv control predictions
    pick = lambda exp, m, name: [q for q in glob.glob(str(ROOT / "results" / exp / f"{m}__{name}_*" / "dev_fold_0_seed0_pred.npy")) if re.search(rf"/{re.escape(m)}__{re.escape(name)}_[0-9a-f]{{8}}/", q)]
    gi = {}; gv = {}
    for m in SPO_MEMBERS:
        d, c = pick(EXP, m, "inert"), pick(CTL_EXP, m, "ctl"); assert len(d) == 1 and len(c) == 1, (m, d, c)
        gi[m] = float(np.abs(np.load(d[0]) - np.load(c[0])).max())
        dgC = json.load(open(Path(d[0]).parent / "dev_fold_0_seed0_diag.json"))["s0_counts"]; nC = sum(dgC.values())
        gv[f"{m}|C"] = {"counts": dgC, "pass": bool(dgC["other"] == 0 and all(binom_ok(dgC[k], nC, p) for k, p in zip(("0", "2.5", "5"), P_EXPECT["C"])))}
        for arm in ARMS:
            ad = _dir(m, arm); dg = [json.load(open(q)) for q in sorted(glob.glob(str(ad / "*_diag.json")))]; assert len(dg) == 20, (m, arm, len(dg))
            tot = {k: sum(x["s0_counts"][k] for x in dg) for k in ("0", "2.5", "5", "other")}; n = sum(tot.values())
            pv = pick(EXP, m, arm); assert len(pv) == 1
            diff = float(np.abs(np.load(pv[0]) - np.load(c[0])).max())
            ok = tot["other"] == 0 and tot["2.5"] == 0 and binom_ok(tot["0"], n, P_EXPECT[arm][0]) and binom_ok(tot["5"], n, P_EXPECT[arm][2]) and diff > 0
            gv[f"{m}|{arm}"] = {"counts": tot, "n": n, "share_5": tot["5"] / n, "fold0_seed0_pred_max_abs_diff_vs_control": diff, "pass": bool(ok)}
    T["gates"]["GI"] = {"inert_max_abs": gi, "pass": bool(max(gi.values()) == 0.0)}
    T["gates"]["GV"] = {"cells": gv, "pass": bool(all(v["pass"] for v in gv.values()))}
    rep = cell[("C", "dev_fold_0", "lossless", (0, 1), "FT_rep")]["daily"]; org = cell[("C", "dev_fold_0", "lossless", (0, 1), "FT")]["daily"]
    T["gates"]["GD"] = {"max_abs_daily_diff": float(np.abs(np.asarray(rep) - np.asarray(org)).max()), "pass": bool(rep == org)}
    T["gates"]["GH"] = True                             # asserted in dev_folds()
    nf = int(sum(v.get("n_failed", 0) for v in cell.values())); T["gates"]["FT_failed_updates"] = nf
    soc_after = [x for k, v in cell.items() if k[0] != "stored" for x in v["start_soc"][1:]]
    soc_first = [v["start_soc"][0] for k, v in cell.items() if k[0] != "stored"]
    T["dev_start_soc"] = {"share_zero_after_first_day": float(np.mean(np.asarray(soc_after) < 0.01)), "first_day_all_5": bool(all(abs(x - 5.0) < 1e-9 for x in soc_first))}
    for b in B:
        cells_b = ("W0", "CLIPW1") + (("FT",) if b == "lossless" else ())
        tot = lambda arm, s, c, sl=slice(None): sum(sum(cell[(arm, f, b, s, c)]["daily"][sl]) for f in dev)
        gc = tot("C", (0, 1), "W0") - tot("stored", (0, 1), "W0")
        T["gates"][f"GC|{b}"] = {"ctl_minus_stored": gc, "reference_190A": GC_REF[b], "pass": bool(abs(gc - GC_REF[b]) <= TOL)}
        T["gates"][f"G2|{b}"] = bool(all(sum(v["daily"]) <= orc[(k[1], b)] + 1e-6 for k, v in cell.items() if k[2] == b and k[3] == (0, 1) and k[0] != "stored"))
        for c in cells_b:
            for a1, a0 in (("Z", "C"), ("E", "C"), ("Z", "E")):
                d = {s: tot(a1, s, c) - tot(a0, s, c) for s in SEEDSETS}; ya = max(Y_DEV[b], abs(d[(0,)] - d[(1,)]))
                pf = [sum(cell[(a1, f, b, (0, 1), c)]["daily"]) - sum(cell[(a0, f, b, (0, 1), c)]["daily"]) for f in dev]
                first = tot(a1, (0, 1), c, slice(0, 1)) - tot(a0, (0, 1), c, slice(0, 1))
                rec = {"delta": d[(0, 1)], "delta_seed0": d[(0,)], "delta_seed1": d[(1,)], "Y_A": ya, "ratio_to_Y_A": abs(d[(0, 1)]) / ya,
                       "verdict": verdict(d[(0, 1)], ya, d[(0,)] > 0 and d[(1,)] > 0), "per_fold": pf, "pos": int(sum(x > 0 for x in pf)),
                       "delta_without_worst_fold": float(sum(pf) - min(pf)), "delta_without_best_fold": float(sum(pf) - max(pf)),
                       "delta_first_day_only": float(first), "delta_without_first_day": float(d[(0, 1)] - first),
                       "control_total": tot(a0, (0, 1), c), "delta_pct_of_control": 100.0 * d[(0, 1)] / tot(a0, (0, 1), c)}
                key = f"{b}|{c}|{a1}-{a0}"
                (T["primary"] if c == FINAL2[b] and a0 == "C" else T["descriptive"])[key] = rec
                S[key] = shape(pf)
        T["totals"] = T.get("totals", {}); T["totals"].update({f"{b}|{c}|{arm}": tot(arm, (0, 1), c) for c in cells_b for arm in ("C", "Z", "E")})
    for m in SPO_MEMBERS:
        cd = _dir(m, "C"); ens = lambda dd, k: [json.load(open(dd / f"dev_fold_{i}_ens.json"))[k] for i in range(10)]
        T["member_mae"][f"{m}|C"] = float(np.mean(ens(cd, "mae")))
        for arm in ARMS:
            ad = _dir(m, arm); T["member_mae"][f"{m}|{arm}"] = float(np.mean(ens(ad, "mae")))
            for b in B:
                pf = [x - y for x, y in zip(ens(ad, b), ens(cd, b))]
                T["standalone"][f"{b}|{m}|{arm}-C"] = {"delta": float(sum(pf)), "per_fold": pf, "control_total": float(sum(ens(cd, b)))}
                S[f"standalone:{b}|{m}|{arm}-C"] = shape(pf)
    T["member_mae_change_pct"] = {k: 100.0 * (v / T["member_mae"][k.split("|")[0] + "|C"] - 1.0) for k, v in T["member_mae"].items() if not k.endswith("|C")}
    P = T["primary"]; De = T["descriptive"]
    T["arm_verdict"] = {}
    for arm in ARMS:
        v = {b: P[f"{b}|{FINAL2[b]}|{arm}-C"]["verdict"] for b in B}
        if any(v[b] == "高於對照" and v[o] != "低於對照" for b, o in (("lossless", "lossy"), ("lossy", "lossless"))):
            T["arm_verdict"][arm] = "採用"
        elif any(x == "低於對照" for x in v.values()):
            T["arm_verdict"][arm] = "不採用"
        elif all(x == "無差異" for x in v.values()):
            T["arm_verdict"][arm] = "無差異"
        else:
            T["arm_verdict"][arm] = "無法判定"
    T["predictions"] = {
        "P1": bool(all(v["verdict"] == "無差異" for v in P.values())),
        "P2": bool(all(v["verdict"] != "高於對照" for v in P.values())),
        "P3": bool(all(abs(De[f"{b}|{FINAL2[b]}|Z-E"]["delta"]) <= De[f"{b}|{FINAL2[b]}|Z-E"]["Y_A"] for b in B)),
        "P4": bool(all(P[f"{b}|{FINAL2[b]}|Z-C"]["delta_first_day_only"] <= 0 for b in B)),
        "P5": bool(abs(P["lossless|FT|Z-C"]["delta"]) < abs(De["lossless|W0|Z-C"]["delta"])),
        "P6": bool(all(v["share_zero_after_day1"] == 1.0 for v in A0.values()))}
    (FRAME / "table.json").write_text(json.dumps(T, indent=1, ensure_ascii=False)); (FRAME / "shape_check.json").write_text(json.dumps(S, indent=1, ensure_ascii=False))
    rnd = lambda v: {kk: (round(vv, 1) if isinstance(vv, float) and kk not in ("ratio_to_Y_A", "delta_pct_of_control") else vv) for kk, vv in v.items() if kk != "per_fold"}
    summ = {"gates": {k: (v if k != "GV" else {"pass": v["pass"], "cells": {kk: {x: y for x, y in vv.items() if x != "counts"} | {"counts": vv["counts"]} for kk, vv in v["cells"].items()}}) for k, v in T["gates"].items()},
            "primary": {k: rnd(v) for k, v in P.items()}, "descriptive": {k: rnd(v) for k, v in De.items()}, "arm_verdict": T["arm_verdict"],
            "standalone": {k: round(v["delta"], 1) for k, v in T["standalone"].items()}, "member_mae_change_pct": {k: round(v, 2) for k, v in T["member_mae_change_pct"].items()},
            "totals": {k: round(v, 1) for k, v in T["totals"].items()}, "dev_start_soc": T["dev_start_soc"], "a0": A0,
            "shape": {k: ({"sd": v["sd"], "max_gap": v["max_gap"], "main_group_sd": v["main_group_sd"], "ratio": v["ratio"], "critical": v["critical"], "multimodal": v["multimodal"]} if "sd" in v else v) for k, v in S.items()},
            "predictions": T["predictions"]}
    (FRAME / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    print("gates", json.dumps({k: (v["pass"] if isinstance(v, dict) and "pass" in v else v) for k, v in T["gates"].items()}, ensure_ascii=False))
    for grp in ("primary", "descriptive"):
        for k, v in T[grp].items():
            print(f"{grp[:4]} {k:24s} {v['delta']:+6.0f} (s0 {v['delta_seed0']:+5.0f} s1 {v['delta_seed1']:+5.0f} Y_A {v['Y_A']:.0f}) {v['verdict']} pos {v['pos']}/10 "
                  f"first {v['delta_first_day_only']:+5.0f} no-first {v['delta_without_first_day']:+5.0f} no-worst {v['delta_without_worst_fold']:+5.0f} folds {[round(x) for x in v['per_fold']]}")
    print("arm verdict", T["arm_verdict"]); print("standalone", summ["standalone"]); print("mae%", summ["member_mae_change_pct"])
    print("dev start soc", T["dev_start_soc"]); print("shape", {k: (v.get("multimodal"), v.get("ratio")) for k, v in S.items() if not k.startswith("standalone")}); print("predictions", T["predictions"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=("train", "gate", "a0", "eval", "score"))
    ap.add_argument("--member", choices=SPO_MEMBERS); ap.add_argument("--seeds", default="0,1"); ap.add_argument("--device", default="cuda"); ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); seeds = [int(s) for s in a.seeds.split(",")]
    if a.smoke:                                             # tiny end-to-end pass in a scratch experiment directory; never used for results
        global OUT, SMOKE
        OUT = ROOT / "results/270_s0dist_smoke"; SMOKE = True
    if a.stage == "train":
        stage_train(a.member, seeds, a.device, tuple(ARMS), folds_sel=("dev_fold_0",) if a.smoke else None)
    elif a.stage == "gate":
        for m in SPO_MEMBERS:
            stage_train(m, [0], a.device, ("inert",), folds_sel=("dev_fold_0",), tag="gate")
    elif a.stage == "a0":
        stage_a0()
    elif a.stage == "eval":
        stage_eval(a.procs)
    else:
        stage_score()


if __name__ == "__main__":
    main()
