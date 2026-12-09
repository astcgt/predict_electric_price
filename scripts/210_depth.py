"""210 (prereg results/210_DEPTH_SWAP_PREREGISTRATION.md): paired depth swap of the shipped member configs. Only `layers` changes.
  L2     the three 3-layer members (e5fourier_dfl, e1full_mse, tl_spo_a0.5) at 2 encoder layers          (primary)
  L1     the same three members at 1 layer                                                              (descriptive)
  D3     dfl_44 (2 layers as shipped) at 3 layers                                                       (descriptive)
  inert  nothing changed (gate GI: must reproduce results/190_adv/<member>__ctl_* exactly; that directory is the paired control)
Stages: train (GPU; one member, its variants, dev 10 folds), gate (GPU; inert on fold 0 seed 0 for the four members), eval (CPU), score (CPU).
Checkpoints land in results/210_depth/<member>__<variant>_<hash>/ckpt/<fold>_seed<s>.pt.final.
usage: python scripts/210_depth.py --stage train|gate|eval|score [--member e1full_mse] [--seeds 0,1] [--procs 12]
"""
from __future__ import annotations
import argparse, glob, json, os, re, site, subprocess, sys, time
_us = site.getusersitepackages()                      # python -I drops the user site-packages where torch lives
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
EXP = "210_depth"; OUT = ROOT / "results" / EXP; CTL_EXP = "190_adv"; FRAME = ROOT / "results/210_frame"
MEMBERS = ("dfl_44", "e5fourier_dfl", "e1full_mse", "tl_spo_a0.5"); DEEP = ("e5fourier_dfl", "e1full_mse", "tl_spo_a0.5")
VARIANTS = {"dfl_44": {"D3": 3}, "e5fourier_dfl": {"L2": 2, "L1": 1}, "e1full_mse": {"L2": 2, "L1": 1}, "tl_spo_a0.5": {"L2": 2, "L1": 1}}
Y_DEV = {"lossless": 110.8, "lossy": 100.0}; B = ("lossless", "lossy"); SEEDSETS = ((0, 1), (0,), (1,)); TOL = 0.01
ALIAS = {"cbest": {"lossless": "dfl_44", "lossy": "dfl_44"}, "ebest": {"lossless": "e5fourier_dfl", "lossy": "e1full_mse"}, "tlspo": {"lossy": "tl_spo_a0.5"}}
GC_REF = {"lossless": -10.139361350244144, "lossy": 12.422418554284377}        # 190A: paired control minus stored members, dev total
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


def n_layers(model):
    return len(model.encoder.layers)


def make_runner(member, vname, layers, seeds, device, folds):
    import torch
    from bess.cv import Runner
    from bess.dfl import make_dfl_loss
    from bess.features import fit_norm
    from bess.train import point_loss, predict_obs, train_forecaster

    class DepthRunner(Runner):
        def fit(self, train_days, seed, ckpt, fname):
            cfg = self.cfg; dev = torch.device(self.device)
            base = make_dfl_loss({**cfg, "seed": seed}, fit_norm(self.market, train_days), dev) if str(cfg.get("loss", "")).startswith("dfl:") else None

            def loss_fn(model, xb, yb, mb, idx, cfg_, X):          # same call path as the 190_adv control
                return point_loss(model(xb), yb, mb, cfg_) if base is None else base(model, xb, yb, mb, idx, cfg_, X)
            model, norm, info = train_forecaster(cfg, self.market, train_days, self.device, seed, None, loss_fn=loss_fn)
            assert n_layers(model) == int(cfg["layers"]), "GV: encoder depth does not match the config"
            Path(ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": model.state_dict(), "norm": norm, "cfg": cfg}, str(ckpt) + ".final")
            (self.dir / f"{fname}_seed{seed}_diag.json").write_text(json.dumps({"layers": n_layers(model), "n_params": int(sum(p.numel() for p in model.parameters())),
                                                                               "train_time_s": info["train_time_s"], "final_loss": info["train_loss"][-1]}))
            return (lambda obs: predict_obs(model, norm, cfg, obs)), info

    cfg = {**member_cfg(member), "name": f"{member}__{vname}"}
    if layers is not None:
        assert int(cfg["layers"]) != int(layers), "the variant must change the depth"
        cfg["layers"] = int(layers)
    if SMOKE:
        cfg["epochs"] = 3
    r = DepthRunner(OUT.name, cfg, seeds, device, mode="dev"); r.folds = folds
    return r


def stage_train(member, seeds, device, vs, folds_sel=None, tag="train"):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    folds = dev_folds()
    if folds_sel:
        folds = [f for f in folds if f[2] in folds_sel]
    if SMOKE:
        folds = [(tr, te[:3], f) for tr, te, f in folds]
    t0 = time.time()
    for vname, layers in vs.items():
        r = make_runner(member, vname, layers, seeds, device, folds); r.run()
        print(f"[{EXP}/{member}] {vname} done ({time.time() - t0:.0f}s)", flush=True)
    (OUT / f"DONE_{tag}_{member}").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


# ----------------------------------------------------------------------------- CPU evaluation
_G = {}


def _dir(member, v):
    from lib150 import rdir
    return rdir(f"{CTL_EXP}/{member}__ctl") if v == "ctl" else rdir(f"{EXP}/{member}__{v}")


def assignments(b, al):
    """label -> {alias: variant}: full swaps (L2, L1 on every 3-layer member of the blend; D3 on dfl_44) and single-member swaps."""
    deep = [a for a in al if ALIAS[a][b] in DEEP]; out = {"ctl": {a: "ctl" for a in al}}
    for v in ("L2", "L1"):
        out[v] = {a: (v if a in deep else "ctl") for a in al}
        for a in deep:
            out[f"{v}@{a}"] = {x: (v if x == a else "ctl") for x in al}
    out["D3"] = {a: ("D3" if ALIAS[a][b] == "dfl_44" else "ctl") for a in al}
    return out


def eval_cell(task):
    import torch
    torch.set_num_threads(1)
    import bess.combo as C
    from bess.data import load_market
    from lib150 import DEV_DIRS, day0, incumbent_specs, oracle_daily, rdir, rollout
    label, assign, fname, b, seeds = task
    if "mk" not in _G:
        _G["mk"] = load_market(); _G["folds"] = {f: te for _, te, f in dev_folds()}; _G["specs"] = {x: incumbent_specs()[x]["spec"] for x in B}
    mk = _G["mk"]; days = _G["folds"][fname]; spec = _G["specs"][b]; t0 = time.time(); fns = {}
    for a in [p["name"] for p in spec["parts"] if p["type"] == "member"]:
        d = rdir(DEV_DIRS[a][b]) if assign == "stored" else _dir(ALIAS[a][b], assign[a])
        mem = C.load_members(d, fname, seeds)
        if assign != "stored" and assign[a] != "ctl":
            assert all(n_layers(m) == VARIANTS[ALIAS[a][b]][assign[a]] for m, _, _ in mem), "GV: loaded member has the wrong depth"
        fns[a] = C.CachedForecast(C.ForecastEnsemble(mem))
    kind, fn = C.build(spec, C.Context(fns, hist_days=2), b); assert kind == "forecast"
    tot, daily = rollout(mk, days, b, lambda o: day0(fn, o))
    out = {"label": label, "fold": fname, "battery": b, "seeds": list(seeds), "total": float(tot), "daily": [float(x) for x in daily], "time_s": time.time() - t0}
    if label == "ctl" and len(seeds) == 2:
        out["oracle_daily"] = float(oracle_daily(mk, days, b))
    return out


def stage_eval(procs):
    from multiprocessing import Pool
    import torch
    from bess.models import build_model
    from lib150 import incumbent_specs
    fnames = [f"dev_fold_{i}" for i in range(10)]; specs = {b: incumbent_specs()[b]["spec"] for b in B}
    al = {b: [p["name"] for p in specs[b]["parts"] if p["type"] == "member"] for b in B}; tasks = []
    for b in B:
        for f in fnames:
            tasks.append(("stored", "stored", f, b, (0, 1)))
            for label, assign in assignments(b, al[b]).items():
                for s in (SEEDSETS if "@" not in label else ((0, 1),)):
                    tasks.append((label, assign, f, b, s))
    with Pool(procs) as pool:
        res = pool.map(eval_cell, tasks, chunksize=1)
    pick = lambda exp, m, name: [q for q in glob.glob(str(ROOT / "results" / exp / f"{m}__{name}_*" / "dev_fold_0_seed0_pred.npy")) if re.search(rf"/{re.escape(m)}__{re.escape(name)}_[0-9a-f]{{8}}/", q)]
    gi, gv, standalone, mae = {}, {}, {}, {}
    for m in MEMBERS:
        d, c = pick(EXP, m, "inert"), pick(CTL_EXP, m, "ctl"); assert len(d) == 1 and len(c) == 1, (m, d, c)
        gi[m] = float(np.abs(np.load(d[0]) - np.load(c[0])).max())
        cfg0 = member_cfg(m); m0 = build_model({**cfg0, "n_out": 1}); p0 = int(sum(p.numel() for p in m0.parameters())); cd = _dir(m, "ctl")
        ens = lambda dd, b: [json.load(open(dd / f"dev_fold_{i}_ens.json"))[b] for i in range(10)]
        mae[f"{m}|ctl"] = float(np.mean([json.load(open(cd / f"dev_fold_{i}_ens.json"))["mae"] for i in range(10)]))
        for v, L in VARIANTS[m].items():
            vd = _dir(m, v); dg = [json.load(open(q)) for q in sorted(glob.glob(str(vd / "*_diag.json")))]; pv = pick(EXP, m, v); assert len(pv) == 1 and len(dg) == 20, (m, v, len(dg))
            diff = float(np.abs(np.load(pv[0]) - np.load(c[0])).max())
            gv[f"{m}|{v}"] = {"layers_expected": L, "layers_built": sorted({x["layers"] for x in dg}), "layers_control": n_layers(m0), "n_params": sorted({x["n_params"] for x in dg}), "n_params_control": p0,
                              "fold0_seed0_pred_max_abs_diff_vs_control": diff,
                              "pass": bool({x["layers"] for x in dg} == {L} and all((x["n_params"] < p0) == (L < n_layers(m0)) and x["n_params"] != p0 for x in dg) and diff > 0)}
            mae[f"{m}|{v}"] = float(np.mean([json.load(open(vd / f"dev_fold_{i}_ens.json"))["mae"] for i in range(10)]))
            for b in B:
                pf = [x - y for x, y in zip(ens(vd, b), ens(cd, b))]
                standalone[f"{b}|{m}|{v}"] = {"delta": float(sum(pf)), "per_fold": pf, "control_total": float(sum(ens(cd, b)))}
    FRAME.mkdir(parents=True, exist_ok=True)
    (FRAME / "raw_depth.json").write_text(json.dumps({"cells": res, "gate_inert_max_abs": gi, "gate_variant": gv, "standalone": standalone, "member_mae": mae, "members_of_blend": al}))
    print("written raw_depth.json", len(res), "GI", gi, "GV", {k: v["pass"] for k, v in gv.items()}, flush=True)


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


def stage_score():
    R = json.load(open(FRAME / "raw_depth.json")); al = R["members_of_blend"]; T = {"gates": {}, "primary": {}, "descriptive": {}, "single": {}, "standalone": R["standalone"], "member_mae": R["member_mae"]}
    cell = {(c["label"], c["fold"], c["battery"], tuple(c["seeds"])): c for c in R["cells"]}; dev = [f"dev_fold_{i}" for i in range(10)]; S = {}
    T["gates"]["GI"] = {"inert_max_abs": R["gate_inert_max_abs"], "pass": bool(max(R["gate_inert_max_abs"].values()) == 0.0)}
    T["gates"]["GV"] = {"cells": R["gate_variant"], "pass": bool(all(v["pass"] for v in R["gate_variant"].values()))}
    for b in B:
        tot = lambda v, s: sum(cell[(v, f, b, s)]["total"] for f in dev)
        gc = tot("ctl", (0, 1)) - tot("stored", (0, 1))
        T["gates"][f"GC|{b}"] = {"ctl_minus_stored": gc, "reference_190A": GC_REF[b], "pass": bool(abs(gc - GC_REF[b]) <= TOL)}
        T["gates"][f"G2|{b}"] = bool(all(c["total"] <= cell[("ctl", c["fold"], b, (0, 1))]["oracle_daily"] + 1e-6 for c in R["cells"] if c["battery"] == b))
        for v in ("L2", "L1", "D3"):
            d = {s: tot(v, s) - tot("ctl", s) for s in SEEDSETS}; ya = max(Y_DEV[b], abs(d[(0,)] - d[(1,)]))
            pf = [cell[(v, f, b, (0, 1))]["total"] - cell[("ctl", f, b, (0, 1))]["total"] for f in dev]
            T["primary" if v == "L2" else "descriptive"][f"{b}|{v}"] = {
                "delta": d[(0, 1)], "delta_seed0": d[(0,)], "delta_seed1": d[(1,)], "Y_A": ya, "ratio_to_Y_A": abs(d[(0, 1)]) / ya, "verdict": verdict(d[(0, 1)], ya, d[(0,)] > 0 and d[(1,)] > 0),
                "per_fold": pf, "pos": int(sum(x > 0 for x in pf)), "delta_without_worst_fold": float(sum(pf) - min(pf)), "delta_without_best_fold": float(sum(pf) - max(pf)),
                "worst_fold": int(np.argmin(pf)), "control_total": tot("ctl", (0, 1)), "delta_pct_of_control": 100.0 * d[(0, 1)] / tot("ctl", (0, 1))}
            S[f"{b}|{v}"] = shape(pf)
        for label in assignments(b, al[b]):
            if "@" in label:
                pf = [cell[(label, f, b, (0, 1))]["total"] - cell[("ctl", f, b, (0, 1))]["total"] for f in dev]
                T["single"][f"{b}|{label}"] = {"delta": float(sum(pf)), "per_fold": pf, "pos": int(sum(x > 0 for x in pf)), "delta_without_worst_fold": float(sum(pf) - min(pf))}
                S[f"{b}|{label}"] = shape(pf)
    for k, v in R["standalone"].items():
        S[f"standalone:{k}"] = shape(v["per_fold"])
    mm = R["member_mae"]; T["member_mae_change_pct"] = {k: 100.0 * (v / mm[k.split("|")[0] + "|ctl"] - 1.0) for k, v in mm.items() if not k.endswith("|ctl")}
    T["params_ratio_to_control"] = {k: v["n_params"][0] / v["n_params_control"] for k, v in R["gate_variant"].items()}
    P = T["primary"]; De = T["descriptive"]; st = R["standalone"]
    T["predictions"] = {"Q1": bool(all(P[f"{b}|L2"]["verdict"] == "無差異" for b in B)), "Q2": bool(all(P[f"{b}|L2"]["verdict"] != "高於對照" for b in B)),
                        "Q3": bool(all(De[f"{b}|L1"]["delta"] <= De[f"{b}|L1"]["Y_A"] for b in B)),
                        "Q4": bool(all(abs(v["delta"]) <= 150 for k, v in st.items() if k.endswith("|L2"))), "Q5": bool(De["lossy|D3"]["delta"] <= 0)}
    (FRAME / "table.json").write_text(json.dumps(T, indent=1, ensure_ascii=False)); (FRAME / "shape_check.json").write_text(json.dumps(S, indent=1, ensure_ascii=False))
    summ = {"gates": {"GI": T["gates"]["GI"], "GV_pass": T["gates"]["GV"]["pass"], "GC": {b: T["gates"][f"GC|{b}"] for b in B}, "G2": {b: T["gates"][f"G2|{b}"] for b in B}},
            "primary": {k: {kk: (round(vv, 1) if isinstance(vv, float) and kk not in ("ratio_to_Y_A", "delta_pct_of_control") else vv) for kk, vv in v.items() if kk != "per_fold"} for k, v in P.items()},
            "descriptive": {k: {kk: (round(vv, 1) if isinstance(vv, float) and kk not in ("ratio_to_Y_A", "delta_pct_of_control") else vv) for kk, vv in v.items() if kk != "per_fold"} for k, v in De.items()},
            "single": {k: {"delta": round(v["delta"], 1), "pos": v["pos"], "without_worst_fold": round(v["delta_without_worst_fold"], 1)} for k, v in T["single"].items()},
            "standalone": {k: round(v["delta"], 1) for k, v in st.items()}, "member_mae_change_pct": {k: round(v, 1) for k, v in T["member_mae_change_pct"].items()},
            "params": {k: {"variant": v["n_params"][0], "control": v["n_params_control"], "ratio": round(v["n_params"][0] / v["n_params_control"], 3)} for k, v in R["gate_variant"].items()},
            "shape": {k: ({"sd": v["sd"], "max_gap": v["max_gap"], "main_group_sd": v["main_group_sd"], "ratio": v["ratio"], "critical": v["critical"], "multimodal": v["multimodal"]} if "sd" in v else v) for k, v in S.items()},
            "predictions": T["predictions"]}
    (FRAME / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    print("gates", json.dumps({k: (v if not isinstance(v, dict) or k != "GV" else v["pass"]) for k, v in T["gates"].items()}, ensure_ascii=False)[:700])
    for grp in ("primary", "descriptive"):
        for k, v in T[grp].items():
            print(f"{grp[:4]} {k:12s} {v['delta']:+6.0f} (s0 {v['delta_seed0']:+5.0f} s1 {v['delta_seed1']:+5.0f} Y_A {v['Y_A']:.0f}) {v['verdict']} pos {v['pos']}/10 no-worst {v['delta_without_worst_fold']:+5.0f} no-best {v['delta_without_best_fold']:+5.0f} folds {[round(x) for x in v['per_fold']]}")
    print("single", {k: round(v["delta"]) for k, v in T["single"].items()}); print("standalone", summ["standalone"]); print("mae%", summ["member_mae_change_pct"]); print("params", summ["params"])
    print("shape", {k: (v.get("multimodal"), v.get("ratio")) for k, v in S.items() if not k.startswith("standalone")}); print("predictions", T["predictions"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=("train", "gate", "eval", "score"))
    ap.add_argument("--member", choices=MEMBERS); ap.add_argument("--seeds", default="0,1"); ap.add_argument("--device", default="cuda"); ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); seeds = [int(s) for s in a.seeds.split(",")]
    if a.smoke:                                             # tiny end-to-end pass in a scratch experiment directory; never used for results
        global OUT, SMOKE
        OUT = ROOT / "results/210_depth_smoke"; SMOKE = True
    if a.stage == "train":
        stage_train(a.member, seeds, a.device, VARIANTS[a.member], folds_sel=("dev_fold_0",) if a.smoke else None)
    elif a.stage == "gate":
        for m in MEMBERS:
            stage_train(m, [0], a.device, {"inert": None}, folds_sel=("dev_fold_0",), tag="gate")
    elif a.stage == "eval":
        stage_eval(a.procs)
    else:
        stage_score()


if __name__ == "__main__":
    main()
