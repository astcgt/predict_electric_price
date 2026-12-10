"""220 G (prereg results/220_SPIKE_BLACK_SWAN_PREREGISTRATION.md): member variants aimed at price-spike days.
  scar        five relative-scarcity input channels (px7, fx7, er1, fpk, ppk; see bess.features.today_extra)
  over        spike-day oversampling: training days at or above the 90th percentile of the training days' daily maximum price get weight 3
  scar_over   both
  inert       nothing changed (gate GI: must reproduce results/190_adv/<member>__ctl_* exactly; that directory is the paired control)
Stages: train (GPU; one member, all variants, dev 10 folds), gate (GPU; inert on fold 0 seed 0 for the four members), eval (CPU), score (CPU).
Every blend cell is rolled out twice: plain (control W0) and under the hour-bias correction W1 (bess.online.HourBias(0.25, 5)).
Checkpoints land in results/220_train/<member>__<variant>_<hash>/ckpt/<fold>_seed<s>.pt.final.
usage: python scripts/220_train.py --stage train|gate|eval|score [--member dfl_44] [--seeds 0,1] [--procs 12]
"""
from __future__ import annotations
import argparse, glob, json, os, re, site, sys, time
_us = site.getusersitepackages()                      # python -I drops the user site-packages where torch lives
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from lib220 import FRAME, MEMBERS, SPIKE_W, events, spike_days, variants, w1
EXP = "220_train"; OUT = ROOT / "results" / EXP; CTL_EXP = "190_adv"
Y_DEV = {"lossless": 110.8, "lossy": 100.0}; B = ("lossless", "lossy"); SEEDSETS = ((0, 1), (0,), (1,))
ALIAS = {"cbest": {"lossless": "dfl_44", "lossy": "dfl_44"}, "ebest": {"lossless": "e5fourier_dfl", "lossy": "e1full_mse"}, "tlspo": {"lossy": "tl_spo_a0.5"}}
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


def make_runner(member, vname, spec, seeds, device, folds):
    import torch
    from bess.cv import Runner
    from bess.dfl import make_dfl_loss
    from bess.features import fit_norm
    from bess.train import point_loss, predict_obs, train_forecaster

    class SpikeRunner(Runner):
        def fit(self, train_days, seed, ckpt, fname):
            cfg = self.cfg; dev = torch.device(self.device)
            base = make_dfl_loss({**cfg, "seed": seed}, fit_norm(self.market, train_days), dev) if str(cfg.get("loss", "")).startswith("dfl:") else None

            def loss_fn(model, xb, yb, mb, idx, cfg_, X):          # same call path as the 190_adv control
                return point_loss(model(xb), yb, mb, cfg_) if base is None else base(model, xb, yb, mb, idx, cfg_, X)
            model, norm, info = train_forecaster(cfg, self.market, train_days, self.device, seed, None, loss_fn=loss_fn)
            Path(ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": model.state_dict(), "norm": norm, "cfg": cfg}, str(ckpt) + ".final")
            return (lambda obs: predict_obs(model, norm, cfg, obs)), info

    cfg = {**member_cfg(member), "name": f"{member}__{vname}"}
    if spec.get("channels"):
        cfg["today_channels"] = list(cfg.get("today_channels") or []) + list(spec["channels"])
    if spec.get("spike_w"):
        cfg["spike_w"] = dict(spec["spike_w"])
    if SMOKE:
        cfg["epochs"] = 3
    r = SpikeRunner(OUT.name, cfg, seeds, device, mode="dev"); r.folds = folds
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
    for vname, spec in vs.items():
        r = make_runner(member, vname, spec, seeds, device, folds); r.run()
        print(f"[{EXP}/{member}] {vname} done ({time.time() - t0:.0f}s)", flush=True)
    (OUT / f"DONE_{tag}_{member}").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


# ----------------------------------------------------------------------------- CPU evaluation
_G = {}


def _dir(member, v):
    from lib150 import rdir
    return rdir(f"{CTL_EXP}/{member}__ctl") if v == "ctl" else rdir(f"{EXP}/{member}__{v}")


def eval_cell(task):
    """task = (label, {alias: variant} or "stored", fold, battery, seeds, wrap). Each neural member of the shipped blend is loaded from the
    directory of its assigned variant; wrap = "W1" rolls the blend out under the hour-bias correction."""
    import torch
    torch.set_num_threads(1)
    import bess.combo as C
    from bess.data import load_market
    from lib150 import DEV_DIRS, day0, incumbent_specs, oracle_daily, rdir, rollout
    label, assign, fname, b, seeds, wrap = task
    if "mk" not in _G:
        _G["mk"] = load_market(); _G["folds"] = {f: te for _, te, f in dev_folds()}; _G["specs"] = {x: incumbent_specs()[x]["spec"] for x in B}; _G["V"] = variants()
    mk = _G["mk"]; days = _G["folds"][fname]; spec = _G["specs"][b]; V = _G["V"]; t0 = time.time(); fns = {}
    for a in [p["name"] for p in spec["parts"] if p["type"] == "member"]:
        v = None if assign == "stored" else assign[a]
        f = C.ForecastEnsemble(C.load_members(rdir(DEV_DIRS[a][b]) if v is None else _dir(ALIAS[a][b], v), fname, seeds))
        fns[a] = C.CachedForecast(f)
    kind, fn = C.build(spec, C.Context(fns, hist_days=2), b); assert kind == "forecast"
    tot, daily = rollout(mk, days, b, lambda o: day0(fn, o), w1() if wrap == "W1" else None)
    out = {"label": label, "wrap": wrap, "fold": fname, "battery": b, "seeds": list(seeds), "total": float(tot), "daily": [float(x) for x in daily], "time_s": time.time() - t0}
    if label == "ctl" and len(seeds) == 2 and wrap == "W0":
        out["oracle_daily"] = float(oracle_daily(mk, days, b))
    return out


def stage_eval(procs):
    from multiprocessing import Pool
    from lib150 import incumbent_specs
    V = variants(); fnames = [f"dev_fold_{i}" for i in range(10)]; specs = {b: incumbent_specs()[b]["spec"] for b in B}
    al = {b: [p["name"] for p in specs[b]["parts"] if p["type"] == "member"] for b in B}; tasks = []
    for b in B:
        for f in fnames:
            tasks.append(("stored", "stored", f, b, (0, 1), "W0"))
            for s in SEEDSETS:
                for wrap in ("W0", "W1") if len(s) == 2 else ("W0",):
                    tasks.append(("ctl", {a: "ctl" for a in al[b]}, f, b, s, wrap))
                    for v in V:
                        tasks.append((v, {a: v for a in al[b]}, f, b, s, wrap))
            for v in V:
                for a in al[b]:
                    tasks.append((f"{v}@{a}", {x: (v if x == a else "ctl") for x in al[b]}, f, b, (0, 1), "W0"))
    with Pool(procs) as pool:
        res = pool.map(eval_cell, tasks, chunksize=1)
    gate = {}
    for m in MEMBERS:
        pick = lambda exp, name: [q for q in glob.glob(str(ROOT / "results" / exp / f"{m}__{name}_*" / "dev_fold_0_seed0_pred.npy")) if re.search(rf"/{re.escape(m)}__{re.escape(name)}_[0-9a-f]{{8}}/", q)]
        d, c = pick(EXP, "inert"), pick(CTL_EXP, "ctl"); assert len(d) == 1 and len(c) == 1, (m, d, c)
        gate[m] = float(np.abs(np.load(d[0]) - np.load(c[0])).max())
    gv = {}                                                   # GV: the variant is real (fold 0 seed 0 predictions differ from the control; channels / weights as specified)
    for m in MEMBERS:
        c = np.load(pick(CTL_EXP, "ctl")[0]); nch = len(member_cfg(m).get("today_channels") or [])
        for v, spec in V.items():
            d = _dir(m, v); cfg = json.load(open(d / "config.json"))
            gv[f"{m}|{v}"] = {"pred_max_abs_diff": float(np.abs(np.load(d / "dev_fold_0_seed0_pred.npy") - c).max()),
                              "extra_channels": len(cfg.get("today_channels") or []) - nch, "spike_w": cfg.get("spike_w")}
    from bess.data import load_market
    mk = load_market(); tr0 = dev_folds()[0][0]; dm = mk.price[np.asarray(tr0, int) + 7].max(1)
    gv["over_weight_days_fold0"] = int((dm >= np.quantile(dm, SPIKE_W["q"])).sum()); gv["train_days_fold0"] = int(len(tr0))
    mae = {}
    for m in MEMBERS:
        for v in list(V) + ["ctl"]:
            d = _dir(m, v); mae[f"{m}|{v}"] = float(np.mean([json.load(open(d / f"dev_fold_{i}_ens.json"))["mae"] for i in range(10)]))
    FRAME.mkdir(parents=True, exist_ok=True)
    (FRAME / "raw_train.json").write_text(json.dumps({"cells": res, "gate_inert_max_abs": gate, "gate_variant": gv, "member_mae": mae, "members_of_blend": al, "variants": V}))
    print("written raw_train.json", len(res), "GI", gate, flush=True)


def verdict(d, y, ok):
    return ("採用候選" if ok else "無法判定") if d > 2 * y else "補第三顆種子" if d > y else "不採用" if d < -y else "無差異"


def stage_score():
    from bess.data import load_market
    R = json.load(open(FRAME / "raw_train.json")); V = R["variants"]; T = {"gates": {}, "dev": {}, "single": {}, "member_mae": R["member_mae"]}
    cell = {(c["label"], c["fold"], c["battery"], tuple(c["seeds"]), c["wrap"]): c for c in R["cells"]}; dev = [f"dev_fold_{i}" for i in range(10)]
    mk = load_market(); spk = {f: spike_days(mk, te) for _, te, f in dev_folds()}
    T["gates"]["GI"] = {"inert_max_abs": R["gate_inert_max_abs"], "pass": bool(max(R["gate_inert_max_abs"].values()) == 0.0)}
    gv = R["gate_variant"]; ok_v = True
    for m in MEMBERS:
        for v, spec in V.items():
            g = gv[f"{m}|{v}"]; ok_v &= g["pred_max_abs_diff"] > 0 and g["extra_channels"] == len(spec.get("channels") or []) and (g["spike_w"] == spec.get("spike_w"))
    ok_v &= 0 < gv["over_weight_days_fold0"] < gv["train_days_fold0"]
    T["gates"]["GV"] = {**gv, "pass": bool(ok_v)}
    for b in B:
        tot = lambda v, s, w="W0": sum(cell[(v, f, b, s, w)]["total"] for f in dev)
        T["gates"][f"ctl_minus_stored|{b}"] = tot("ctl", (0, 1)) - tot("stored", (0, 1))
        T["gates"][f"W1_minus_W0_ctl|{b}"] = tot("ctl", (0, 1), "W1") - tot("ctl", (0, 1))
        T["gates"][f"G2|{b}"] = bool(all(c["total"] <= cell[("ctl", c["fold"], b, (0, 1), "W0")]["oracle_daily"] + 1e-6 for c in R["cells"] if c["battery"] == b))
        for v in V:
            d = {s: tot(v, s) - tot("ctl", s) for s in SEEDSETS}; ya = max(Y_DEV[b], abs(d[(0,)] - d[(1,)]))
            pf = [cell[(v, f, b, (0, 1), "W0")]["total"] - cell[("ctl", f, b, (0, 1), "W0")]["total"] for f in dev]; pos = int(sum(x > 0 for x in pf))
            pf1 = [cell[(v, f, b, (0, 1), "W1")]["total"] - cell[("ctl", f, b, (0, 1), "W1")]["total"] for f in dev]
            dd = np.concatenate([np.asarray(cell[(v, f, b, (0, 1), "W0")]["daily"]) - np.asarray(cell[("ctl", f, b, (0, 1), "W0")]["daily"]) for f in dev]); sm = np.concatenate([spk[f] for f in dev])
            no_best = float(sum(pf) - max(pf))
            T["dev"][f"{b}|{v}"] = {"delta": d[(0, 1)], "delta_seed0": d[(0,)], "delta_seed1": d[(1,)], "Y_A": ya,
                                    "verdict": verdict(d[(0, 1)], ya, d[(0,)] > 0 and d[(1,)] > 0 and no_best > ya),
                                    "per_fold": pf, "pos": pos, "neg": int(sum(x < 0 for x in pf)), "delta_without_worst_fold": float(sum(pf) - min(pf)), "delta_without_best_fold": no_best,
                                    "delta_spike_days": float(dd[sm].sum()), "delta_other_days": float(dd[~sm].sum()), "n_spike_days": int(sm.sum()),
                                    "delta_under_W1": float(sum(pf1)), "per_fold_under_W1": pf1}
            for a in R["members_of_blend"][b]:
                p1 = [cell[(f"{v}@{a}", f, b, (0, 1), "W0")]["total"] - cell[("ctl", f, b, (0, 1), "W0")]["total"] for f in dev]
                T["single"][f"{b}|{v}@{a}"] = {"delta": float(sum(p1)), "per_fold": p1, "pos": int(sum(x > 0 for x in p1)), "delta_without_worst_fold": float(sum(p1) - min(p1))}
    (FRAME / "table_train.json").write_text(json.dumps(T, indent=1, ensure_ascii=False))
    print("gates", json.dumps({k: (v if not isinstance(v, dict) else v.get("pass")) for k, v in T["gates"].items()}))
    for k, v in T["dev"].items():
        b, vn = k.split("|"); sg = " ".join(f"{a}:{T['single'][f'{k}@{a}']['delta']:+.0f}" for a in R["members_of_blend"][b])
        print(f"{k:20s} {v['delta']:+6.0f} (s0 {v['delta_seed0']:+5.0f} s1 {v['delta_seed1']:+5.0f} Y_A {v['Y_A']:.0f}) {v['verdict']} pos {v['pos']}/10 no-best {v['delta_without_best_fold']:+5.0f} "
              f"spike {v['delta_spike_days']:+5.0f} other {v['delta_other_days']:+5.0f} underW1 {v['delta_under_W1']:+5.0f} | single {sg}")
    print("mae", {k: round(v, 2) for k, v in T["member_mae"].items()})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=("train", "gate", "eval", "score"))
    ap.add_argument("--member", choices=MEMBERS); ap.add_argument("--seeds", default="0,1"); ap.add_argument("--device", default="cuda"); ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); seeds = [int(s) for s in a.seeds.split(",")]
    if a.smoke:                                             # tiny end-to-end pass in a scratch experiment directory; never used for results
        global OUT, SMOKE
        OUT = ROOT / "results/220_train_smoke"; SMOKE = True
    if a.stage == "train":
        stage_train(a.member, seeds, a.device, variants(), folds_sel=("dev_fold_0",) if a.smoke else None)
    elif a.stage == "gate":
        for m in MEMBERS:
            stage_train(m, [0], a.device, {"inert": {}}, folds_sel=("dev_fold_0",), tag="gate")
    elif a.stage == "eval":
        stage_eval(a.procs)
    else:
        stage_score()


if __name__ == "__main__":
    main()
