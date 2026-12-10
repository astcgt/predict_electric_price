"""260 (prereg results/260_TURNING_POINT_SPECIALIST_PREREGISTRATION.md): turning-point specialists on the lossless track.
Stages
  train  (GPU)  cross-entropy specialists tp44 / tpe1 x labels or / tb x 2 seeds on the dev 10 folds (--mode fwd: the 7 forward folds)
  eval   (CPU)  per dev fold x {identity, x0.7}: controls W0 / W1 and the cells T0, TS, TC[lam], T0C[lam], TCtb[lam], PH[lam]
  score  (CPU)  gates, nested weight, stage-1 rule, descriptives -> results/260_tp/table.json
usage: python scripts/260_tp.py --stage train|eval|score [--mode dev|fwd] [--procs 20]
"""
from __future__ import annotations
import argparse, json, os, site, sys, time
_us = site.getusersitepackages()                      # python -I drops the user site-packages where torch lives
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from lib260 import BAT, CFGS, H4_DIR, LABELS, LAMS, OUT, SEEDS, Plus, DayCache, auc, label_day, labels, net_dir, probs_h4, probs_members, score
GAP = 84738.91 - 84568.74; TEST_DAYS, TEST_SPREAD = 367, 0.70; NB = TEST_DAYS / 28.2; BAR = GAP / NB; Y_DEV = 110.8
SMOKE = False
_G = {}


def fold_list(mode):
    from bess.data import cv_folds, split
    sp = split(); hold = set(np.concatenate(sp["holdout_blocks"]).tolist())
    if mode == "dev":
        out = [(np.asarray(tr), np.asarray(te), f"dev_fold_{i}") for i, (tr, te) in enumerate(cv_folds())]
    else:
        devb = sp["dev_blocks"]; out = [(np.concatenate(devb[:t]), np.asarray(devb[t]), f"fwd_{t}") for t in range(3, len(devb))]
    for tr, te, _ in out:
        assert not (set(tr.tolist()) | set(te.tolist())) & hold, "GH: hold-out days must not appear"
        assert not set(tr.tolist()) & set(te.tolist())
    return out


# ----------------------------------------------------------------------------- GPU training
def stage_train(mode, device):
    import torch
    import torch.nn.functional as F
    from bess.data import load_market
    from bess.train import train_forecaster
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    mk = load_market(); folds = fold_list(mode); t00 = time.time()
    if SMOKE:
        folds = folds[:1]
    for cname, base in CFGS.items():
        for lab in LABELS:
            d = net_dir(cname, lab); (d / "ckpt").mkdir(parents=True, exist_ok=True)
            cfg = {**base, "name": f"{cname}__{lab}", "label": lab}
            if SMOKE:
                cfg["epochs"] = 3
            for tr, te, fname in folds:
                L = labels(mk, tr, lab)
                for seed in SEEDS:
                    info_p = d / f"{fname}_seed{seed}.json"
                    if info_p.exists() and not SMOKE:
                        continue
                    labt = torch.as_tensor(L, device=torch.device(device))

                    def loss_fn(model, xb, yb, mb, idx, cfg_, X, labt=labt):
                        lg = model(xb)[:, 0]                                                # (B,24,3)
                        ce = F.cross_entropy(lg.reshape(-1, 3), labt[idx].reshape(-1), reduction="none").view(lg.shape[0], 24).mean(1)
                        w = mb[:, 0]
                        return (ce * w).sum() / w.sum().clamp(min=1e-6)
                    model, norm, info = train_forecaster(cfg, mk, tr, device, seed, None, loss_fn=loss_fn)
                    P = probs_members([(model, norm, cfg)], [mk.obs(int(x), 5.0, 0) for x in tr])
                    acc = float((P.argmax(-1) == L).mean()); idle = float((L == 1).mean())
                    if not SMOKE:
                        torch.save({"state": model.state_dict(), "norm": norm, "cfg": cfg}, str(d / "ckpt" / f"{fname}_seed{seed}.pt.final"))
                        info_p.write_text(json.dumps({"fold": fname, "seed": seed, "train_loss": info["train_loss"], "train_time_s": info["train_time_s"],
                                                      "train_acc": acc, "idle_share": idle, "class_share": [float((L == k).mean()) for k in range(3)]}))
                    h = info["train_loss"]
                    print(f"[260/{cname}__{lab}] {fname} seed{seed} ce {np.mean(h[:5]):.3f} -> {np.mean(h[-5:]):.3f} acc {acc:.3f} (idle {idle:.3f}) {info['train_time_s']:.0f}s", flush=True)
    if not SMOKE:
        (OUT / f"DONE_train_{mode}").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"train {mode} done ({time.time() - t00:.0f}s)", flush=True)


# ----------------------------------------------------------------------------- CPU evaluation
def init():
    import torch
    torch.set_num_threads(1); torch.manual_seed(0)


def load_nets(cname, lab, fname):
    import bess.combo as C
    return C.load_members(net_dir(cname, lab), fname, SEEDS)


def eval_fold(task):
    import bess.combo as C
    from bess.battery import eta_of, project
    from bess.online import HourBias
    from lib100 import rollout_custom
    from lib150 import FoldSet, blend_fns, day0, rdir, rollout, schedule, transformed
    kind, fi, tname = task; t0 = time.time()
    fs = _G.setdefault(f"fs_{kind}", FoldSet(kind)); fid, fname, days = fs.folds[fi]; mk = transformed(fs.market, tname)
    if SMOKE:
        days = days[:5]
    members = fs.load_members(BAT, fname); fn, _ = blend_fns(fs.specs[BAT], members, BAT); raw = lambda o: day0(fn, o)
    nets = {f"{c}_{l}": load_nets(c, l, fname) for c in CFGS for l in LABELS}
    pf = {k: DayCache(lambda obs, m=m: probs_members(m, obs)) for k, m in nets.items()}
    for l in LABELS:
        pf[f"ens_{l}"] = (lambda o, l=l: np.mean([pf[f"{c}_{l}"](o) for c in CFGS], 0))
    if kind == "dev":
        pf["h4"] = DayCache(lambda obs, m=C.load_members(rdir(H4_DIR), fname, SEEDS): probs_h4(m, obs))
    out = {"kind": kind, "fold": int(fid), "fname": fname, "transform": tname, "cells": {}, "daily": {}, "days": [int(d) for d in days]}

    def put(name, res):
        out["cells"][name] = float(res[0]); out["daily"][name] = [float(x) for x in res[1]]
    put("W0", rollout(mk, days, BAT, raw)); put("W1", rollout(mk, days, BAT, raw, HourBias(0.25, 5)))
    for m in ("ens_or", "tp44_or", "tpe1_or", "ens_tb"):
        put(f"T0:{m}", rollout(mk, days, BAT, lambda o, m=m: 100.0 * score(pf[m](o))))
    eta = eta_of(BAT)
    r = rollout_custom(mk, days, BAT, lambda o: project(2.5 * (pf["ens_or"](o)[:, 0] - pf["ens_or"](o)[:, 2]), float(o["initial_energy"]), eta))
    put("TS:ens_or", (r["total"], r["daily"]))
    for m in [k for k in ("ens_or", "tp44_or", "tpe1_or", "ens_tb", "h4") if k in pf]:
        for lam in LAMS:
            put(f"TC:{m}:{lam}", rollout(mk, days, BAT, raw, Plus(HourBias(0.25, 5), pf[m], lam)))
    for lam in LAMS:
        put(f"T0C:ens_or:{lam}", rollout(mk, days, BAT, raw, Plus(None, pf["ens_or"], lam)))

    def oracle_fn(o):
        k = int(np.where((mk.month == o["month"]) & (mk.dom == o["day"]))[0][-1])
        return schedule(mk.price[k], float(o["initial_energy"]), BAT)
    r = rollout_custom(mk, days, BAT, oracle_fn); out["oracle_daily"] = float(r["total"]); out["oracle_by_day"] = [float(x) for x in r["daily"]]
    # per-day arrays for the descriptive classification readings (day-start state does not enter any network)
    obs = [mk.obs(int(d), 0.0, 0) for d in days]
    out["truth"] = [mk.price[int(d) + 7].tolist() for d in days]; out["blend"] = [raw(o).tolist() for o in obs]
    out["probs"] = {m: [pf[m](o).tolist() for o in obs] for m in ("ens_or", "ens_tb")}
    out["time_s"] = time.time() - t0
    print(f"[{kind} {fid} {tname}] W1-W0 {out['cells']['W1'] - out['cells']['W0']:+.0f} | T0 {out['cells']['T0:ens_or'] - out['cells']['W0']:+.0f} TS {out['cells']['TS:ens_or'] - out['cells']['W0']:+.0f} | TC-W1 "
          + " ".join(f"{lam}:{out['cells'][f'TC:ens_or:{lam}'] - out['cells']['W1']:+.0f}" for lam in LAMS) + f" ({out['time_s']:.0f}s)", flush=True)
    return out


def stage_eval(mode, procs):
    from multiprocessing import Pool
    n = {"dev": 10, "fwd": 7}[mode]; tasks = [(mode, fi, tn) for fi in range(n) for tn in ("identity", "x0.7")]
    if SMOKE:
        tasks = tasks[:2]
    with Pool(min(procs, len(tasks)), initializer=init) as pool:
        res = pool.map(eval_fold, tasks, chunksize=1)
    if SMOKE:
        print("smoke ok", {k: round(v, 1) for k, v in res[0]["cells"].items()}); return
    (OUT / f"raw_{mode}.json").write_text(json.dumps(res)); print("written", f"raw_{mode}.json", len(res), flush=True)


# ----------------------------------------------------------------------------- scoring
def nested(d_by_lam):
    """d_by_lam[lam] = per-fold deltas (list). Fold i reads the lam with the highest total over the other folds. -> (values, picks)"""
    n = len(next(iter(d_by_lam.values()))); vals, picks = [], []
    for i in range(n):
        best = max(LAMS, key=lambda lam: sum(d_by_lam[lam][j] for j in range(n) if j != i))
        vals.append(float(d_by_lam[best][i])); picks.append(best)
    return vals, picks


def classify(cell):
    """Descriptive out-of-fold classification quality of one fold (ens_or probabilities against the blend's own ordering)."""
    from scipy.stats import spearmanr
    Y = np.asarray(cell["truth"]); Pb = np.asarray(cell["blend"]); P = np.asarray(cell["probs"]["ens_or"]); S = score(P); res = {k: [] for k in ("hit_bot_tp", "hit_top_tp", "hit_bot_bl", "hit_top_bl", "auc_sell_tp", "auc_sell_bl", "auc_buy_tp", "auc_buy_bl")}
    for y, pb, s in zip(Y, Pb, S):
        yo = np.argsort(y, kind="stable"); bot, top = set(yo[:2].tolist()), set(yo[-2:].tolist())
        for nm, v in (("tp", s), ("bl", pb)):
            o = np.argsort(v, kind="stable"); res[f"hit_bot_{nm}"].append(len(bot & set(o[:2].tolist())) / 2); res[f"hit_top_{nm}"].append(len(top & set(o[-2:].tolist())) / 2)
            lab = label_day(y, "or")
            res[f"auc_sell_{nm}"].append(auc(v[lab == 2], v[lab != 2])); res[f"auc_buy_{nm}"].append(auc(-v[lab == 0], -v[lab != 0]))
    out = {k: float(np.nanmean(v)) for k, v in res.items()}
    conf = P.max(-1).mean(1); regret = np.asarray(cell["oracle_by_day"]) - np.asarray(cell["daily"]["W1"])
    out["conf_vs_regret_rho"] = float(spearmanr(conf, regret).statistic); out["acc_or"] = float(np.mean([(p.argmax(-1) == label_day(y, "or")).mean() for p, y in zip(P, Y)]))
    return out


def stage_score():
    R = json.load(open(OUT / "raw_dev.json")); C = {(c["fold"], c["transform"]): c for c in R}; folds = list(range(10)); TN = ("identity", "x0.7")
    T = {"gap": GAP, "bar_per_block_x0.7": BAR, "gates": {}, "readings": {}, "descriptive": {}}
    # ---- gates
    r240 = {(c["fold"], c["transform"]): c for c in json.load(open(ROOT / "results/240_last/raw.json"))["cells"] if c["task"] == "I" and c["kind"] == "dev"}
    g0 = max(abs(C[k]["cells"][n] - r240[k]["cells"][n]) for k in C for n in ("W0", "W1"))
    info = [json.load(open(p)) for c in CFGS for l in LABELS for p in sorted(net_dir(c, l).glob("dev_fold_*_seed*.json"))]
    gt = all(np.mean(i["train_loss"][-5:]) < np.mean(i["train_loss"][:5]) and i["train_acc"] > i["idle_share"] for i in info)
    gs = min(C[(f, "identity")]["cells"]["T0:ens_or"] / C[(f, "identity")]["oracle_daily"] for f in folds)
    g2 = max(max(c["cells"].values()) - c["oracle_daily"] for c in R)
    T["gates"] = {"G0_max_abs": g0, "GT_all": bool(gt), "GT_n_nets": len(info), "GS_min_T0_share_of_oracle": gs, "G2_max_excess": g2,
                  "pass": bool(g0 <= 0.01 and gt and len(info) == 80 and gs >= 0.5 and g2 <= 1e-6)}
    d = lambda name, base, tn: [C[(f, tn)]["cells"][name] - C[(f, tn)]["cells"][base] for f in folds]
    # ---- main reading: nested weight on TC (ens_or) against W1
    for tn in TN:
        by = {lam: d(f"TC:ens_or:{lam}", "W1", tn) for lam in LAMS}; vals, picks = nested(by); v = np.asarray(vals)
        T["readings"][tn] = {"nested_blocks": vals, "nested_picks": picks, "mean": float(v.mean()), "pos": int((v > 0).sum()), "total": float(v.sum()),
                             "mean_without_max": float(np.delete(v, v.argmax()).mean()), "fixed": {str(lam): {"total": float(np.sum(x)), "mean": float(np.mean(x)), "pos": int((np.asarray(x) > 0).sum()), "blocks": x} for lam, x in by.items()},
                             "global_lam": max(LAMS, key=lambda lam: sum(by[lam]))}
    r1, r1i = T["readings"]["x0.7"], T["readings"]["identity"]
    T["readings"]["test_scale_from_x0.7"] = r1["mean"] * NB; T["readings"]["test_scale_from_identity"] = r1i["mean"] * TEST_SPREAD * NB
    T["stage1"] = {"R1_mean": r1["mean"], "R1_pos": r1["pos"], "R1i_mean": r1i["mean"], "R1i_total": r1i["total"],
                   "pass": bool(r1["mean"] >= BAR / 2 and r1["pos"] >= 6 and r1i["mean"] > 0), "difference_within_ruler": bool(abs(r1i["total"]) < Y_DEV)}
    # ---- descriptives
    D = T["descriptive"]
    for tn in TN:
        D[tn] = {"W1_vs_W0": float(np.sum(d("W1", "W0", tn))), "oracle_minus_W1": float(sum(C[(f, tn)]["oracle_daily"] - C[(f, tn)]["cells"]["W1"] for f in folds)),
                 "T0_vs_W0": {m: float(np.sum(d(f"T0:{m}", "W0", tn))) for m in ("ens_or", "tp44_or", "tpe1_or", "ens_tb")},
                 "T0_share_of_oracle": float(sum(C[(f, tn)]["cells"]["T0:ens_or"] for f in folds) / sum(C[(f, tn)]["oracle_daily"] for f in folds)),
                 "W0_share_of_oracle": float(sum(C[(f, tn)]["cells"]["W0"] for f in folds) / sum(C[(f, tn)]["oracle_daily"] for f in folds)),
                 "TS_vs_W0": float(np.sum(d("TS:ens_or", "W0", tn))), "TS_vs_T0": float(np.sum(d("TS:ens_or", "T0:ens_or", tn))),
                 "T0C_vs_W0": {str(lam): float(np.sum(d(f"T0C:ens_or:{lam}", "W0", tn))) for lam in LAMS},
                 "TC_vs_W1": {m: {str(lam): float(np.sum(d(f"TC:{m}:{lam}", "W1", tn))) for lam in LAMS} for m in ("ens_or", "tp44_or", "tpe1_or", "ens_tb", "h4")}}
        for m in ("ens_tb", "h4", "tp44_or", "tpe1_or"):
            vals, picks = nested({lam: d(f"TC:{m}:{lam}", "W1", tn) for lam in LAMS}); D[tn].setdefault("nested_other", {})[m] = {"mean": float(np.mean(vals)), "total": float(np.sum(vals)), "pos": int((np.asarray(vals) > 0).sum())}
    cl = [classify(C[(f, "identity")]) for f in folds]; D["classification_identity"] = {k: float(np.mean([c[k] for c in cl])) for k in cl[0]}
    cl7 = [classify(C[(f, "x0.7")]) for f in folds]; D["classification_x0.7"] = {k: float(np.mean([c[k] for c in cl7])) for k in cl7[0]}
    D["train"] = {f"{c}__{l}": {"acc": float(np.mean([i["train_acc"] for i in map(json.load, map(open, sorted(net_dir(c, l).glob("dev_fold_*_seed*.json"))))])),
                               "time_s": float(np.sum([i["train_time_s"] for i in map(json.load, map(open, sorted(net_dir(c, l).glob("dev_fold_*_seed*.json"))))]))} for c in CFGS for l in LABELS}
    D["class_share_or"] = info[0]["class_share"]
    if not T["gates"]["pass"]:
        T["stage1"] = {"void": True}
    (OUT / "table.json").write_text(json.dumps(T, indent=1, ensure_ascii=False))
    print("gates", json.dumps(T["gates"])); print("stage1", json.dumps(T["stage1"]), "| bar/block", round(BAR, 1), "half", round(BAR / 2, 1))
    for tn in TN:
        r = T["readings"][tn]; print(f"{tn:9s} nested TC-W1: mean {r['mean']:+.1f} pos {r['pos']}/10 total {r['total']:+.0f} picks {r['nested_picks']} blocks {[round(x) for x in r['nested_blocks']]}")
        print("          fixed lam totals", {k: round(v["total"]) for k, v in r["fixed"].items()}, "| T0-W0", {k: round(v) for k, v in D[tn]["T0_vs_W0"].items()}, "| TS-W0", round(D[tn]["TS_vs_W0"]), "| T0C-W0", {k: round(v) for k, v in D[tn]["T0C_vs_W0"].items()})
        print("          TC-W1 other", {m: {k: round(v) for k, v in x.items()} for m, x in D[tn]["TC_vs_W1"].items() if m != "ens_or"})
    print("classification", json.dumps({k: round(v, 3) for k, v in D["classification_identity"].items()})); print("test scale", round(T["readings"]["test_scale_from_x0.7"]), round(T["readings"]["test_scale_from_identity"]))


def main():
    global SMOKE
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=("train", "eval", "score")); ap.add_argument("--mode", default="dev", choices=("dev", "fwd"))
    ap.add_argument("--procs", type=int, default=20); ap.add_argument("--device", default="cuda"); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    SMOKE = a.smoke; OUT.mkdir(parents=True, exist_ok=True)
    {"train": lambda: stage_train(a.mode, a.device), "eval": lambda: stage_eval(a.mode, a.procs), "score": stage_score}[a.stage]()


if __name__ == "__main__":
    main()
