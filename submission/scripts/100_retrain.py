"""100-D daily / weekly full retraining on revealed data (prereg results/100_TERMINAL_ROBUST_RETRAIN_PREREGISTRATION.md + amendment 1).

D1 (CPU)  ridge_resid_h2_a10000 refit at every day (period 1) or every 7 days (period 7) of the test block on all revealed days
          (the other 9 dev folds + the test-block days before the retrain point) vs the static ridge trained on the 9 folds only.
          Control: the static ridge must reproduce results/10_s1/ridge_resid_h2_a10000 fold revenues (<= $0.01).
D2 (GPU)  dfl_44 / e5fourier_dfl / e1full_mse retrained from scratch at block days 7,14,21 (period 7) and 1..27 (period 1); the first
          segment uses the member's stored dev-fold predictions. One job per member x fold. G5: every added training day precedes every
          day its model predicts (asserted; the base training set is the other 9 dev folds, the CV design the stored members use).
table     recomputes the incumbent blends with the retrained members (period inf = stored predictions must reproduce the incumbent
          /ens table <= $0.01), each member alone (static control = stored summary), and merges D1. Scheduler = bess.cv.pto_scheduler's
          solve_exact call (LP lossless / MILP lossy, terminal 0), so controls are exact. D2 rows are not submittable (30 s/day CPU limit).
usage: python scripts/100_retrain.py d1 [--procs 10]
       python scripts/100_retrain.py d2 --member dfl_44 --fold 3 [--seeds 0,1] [--periods 7,1] [--device cuda] [--epochs N --out DIR  (smoke only)]
       python scripts/100_retrain.py table
"""
from __future__ import annotations
import argparse, glob, json, math, re, site, sys, time
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from lib100 import B, SV, Blend, incumbent_fold_totals, rollout_custom, write_table
from bess.battery import eta_of, project
from bess.cv import point_from_pred
from bess.data import load_market, cv_folds
from bess.solvers import solve_exact
OUT = ROOT / "results/100_retrain"
SRC = {"dfl_44": "90c_hpsearch", "e5fourier_dfl": "90e_embed", "e1full_mse": "90e_embed"}
RIDGE = {"model": "ridge", "hist_days": 2, "alpha": 10000.0, "target_mode": "resid_mean7"}
RIDGE_STORED = ("10_s1", "ridge_resid_h2_a10000")
PERIODS = (7, 1)
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]


def rdir(name, exp=None):
    exp = exp or SRC[name]
    hits = [p for p in glob.glob(str(ROOT / "results" / exp / f"{name}_*")) if re.search(rf"/{re.escape(name)}_[0-9a-f]{{8}}$", p)]
    assert len(hits) == 1, (name, hits)
    return Path(hits[0])


def segments(te, period):
    """[(k, start, seg_days, extra_days)] for the retrain points k >= 1 of a test block; G5 asserted."""
    out = []
    for k in range(1, math.ceil(len(te) / period)):
        start = k * period; seg = te[start:start + period]; extra = te[:start]
        assert extra.max() < seg.min() and not np.isin(seg, extra).any(), "G5: added training days must precede the predicted days"
        out.append((k, start, seg, extra))
    return out


def day_lookup(market, days):
    return {(o["month"], o["day"]): j for j, o in enumerate(market.obs(int(d), 5.0, 0) for d in days)}


def rollout_pred(market, te, b, P, rowfn):
    """Daily exact LP/MILP on P[rowfn(o)] (same solve_exact call as bess.cv.pto_scheduler), consecutive-day rollout over te."""
    eta = eta_of(b)
    def day_fn(o):
        r = solve_exact(P[rowfn(o)], o["initial_energy"], b, terminal_value=0.0, time_limit=20.0)
        a = r["actions"][:24] if r.get("actions") is not None else np.zeros(24)
        return project(a, o["initial_energy"], eta)
    return rollout_custom(market, te, b, day_fn)["total"]


def to_point(pred):
    return np.stack([point_from_pred(np.asarray(pr))[0] for pr in pred])


# --------------------------------------------------------------------------------------------------------------- D1 (CPU)
def d1_fold(i):
    from bess.classical import ClassicalForecaster
    market = load_market(); tr, te = cv_folds()[i]; te = np.asarray(te); tr = np.asarray(tr); lk = day_lookup(market, te); t0 = time.time()
    def fit_predict(train, days):
        m = ClassicalForecaster(dict(RIDGE)).fit(market, train, 0)
        return to_point(m.predict_obs([market.obs(int(d), 5.0, 0) for d in days]))
    P = {"static": fit_predict(tr, te)}
    for period in PERIODS:
        Pp = P["static"].copy()
        for k, start, seg, extra in segments(te, period):
            Pp[start:start + len(seg)] = fit_predict(np.concatenate([tr, extra]), seg)
        P[f"p{period}"] = Pp
    res = {f"D1:ridge_{n}|{b}|0": rollout_pred(market, te, b, Pm, lambda o: lk[(o["month"], o["day"])]) for n, Pm in P.items() for b in B}
    print(f"[d1 fold {i}] {time.time() - t0:.0f}s", flush=True)
    return i, res


def d1(a):
    parts = OUT / "d1"; parts.mkdir(parents=True, exist_ok=True)
    todo = [i for i in range(10) if not (parts / f"fold_{i}.json").exists()]
    with Pool(min(a.procs, max(1, len(todo)))) as pool:
        for i, res in pool.imap_unordered(d1_fold, todo):
            (parts / f"fold_{i}.json").write_text(json.dumps(res))
    (parts / "DONE").write_text("ok\n")


# --------------------------------------------------------------------------------------------------------------- D2 (GPU)
def d2(a):
    from bess.cv import Runner
    seeds = [int(s) for s in a.seeds.split(",")]; periods = [int(p) for p in a.periods.split(",")]
    market = load_market(); tr, te = cv_folds()[a.fold]; te = np.asarray(te); tr = np.asarray(tr)
    cfg = json.load(open(rdir(a.member) / "config.json")); cfg["name"] = a.member
    if a.epochs:
        cfg["epochs"] = a.epochs                                              # smoke tests only (results go to --out)
    out = Path(a.out) if a.out else OUT / "d2" / a.member; out.mkdir(parents=True, exist_ok=True)
    r = Runner("100_retrain/d2_runs", cfg, seeds=seeds, device=a.device, mode="dev")
    stored = {s: np.load(rdir(a.member) / f"dev_fold_{a.fold}_seed{s}_pred.npy") for s in seeds}
    for s in seeds:
        for period in periods:
            tag = f"fold_{a.fold}_seed{s}_p{period}"
            if (out / f"{tag}_pred.npy").exists():
                continue
            P = stored[s].copy(); assert P.shape == (len(te), 24); log = []
            for k, start, seg, extra in segments(te, period):
                train = np.concatenate([tr, extra]); assert not np.isin(seg, train).any()
                ckpt = out / "ckpt" / f"{tag}_k{k}.pt"; ckpt.parent.mkdir(exist_ok=True)
                t0 = time.time(); fn, info = r.fit(train, s, ckpt, f"{tag}_k{k}")
                P[start:start + len(seg)] = to_point(fn([market.obs(int(d), 5.0, 0) for d in seg]))
                for f in (ckpt, Path(str(ckpt) + ".final")):
                    f.unlink(missing_ok=True)
                log.append({"k": k, "n_train": int(len(train)), "n_extra": int(len(extra)), "max_extra_day": int(extra.max()),
                            "first_pred_day": int(seg.min()), "train_time_s": round(time.time() - t0, 1)})
            np.save(out / f"{tag}_pred.npy", P)
            (out / f"{tag}_log.json").write_text(json.dumps({"member": a.member, "fold": a.fold, "seed": s, "period": period, "segments": log,
                "g5": "every added training day < first predicted day of its segment (asserted); base training set = the other 9 dev folds (CV design, as the stored member); segment 0 = stored predictions"}))
            print(f"[{a.member} fold {a.fold} seed {s} p{period}] {len(log)} retrains, {sum(x['train_time_s'] for x in log):.0f}s", flush=True)
    (out / f"DONE_fold_{a.fold}_{'-'.join(map(str, seeds))}_p{'-'.join(map(str, periods))}").write_text("ok\n")


# --------------------------------------------------------------------------------------------------------------- table (CPU)
def table(a):
    market = load_market(); folds = cv_folds(); blend = Blend(market, folds)
    mem = json.load(open(ROOT / "results/90h_combo/table.json"))["members"]
    inc = incumbent_fold_totals(); rows = {}; checks = {}

    def put(name, i, sv, b, v):
        rows.setdefault(name, {"folds": {}})["folds"].setdefault(f"dev_fold_{i}/{sv}", {})[b] = float(v)

    def member_oof(member, sv, period):
        """282-row day-0 forecasts of a member (seed-mean over sv); period 7/1 substitutes the D2 retrained block predictions."""
        d = rdir(member)
        if period == "inf":
            return np.concatenate([np.mean([np.load(d / f"dev_fold_{i}_seed{s}_pred.npy") for s in SV[sv]], 0) for i in range(10)])
        return np.concatenate([np.mean([np.load(OUT / "d2" / member / f"fold_{i}_seed{s}_p{period}_pred.npy") for s in SV[sv]], 0) for i in range(10)])

    def rollout_rows(name, b, P):
        for i in range(10):
            put(name, i, sv, b, rollout_pred(market, folds[i][1], b, P, blend.row))

    d2_complete = all((OUT / "d2" / m / f"fold_{i}_seed{s}_p{p}_pred.npy").exists() for m in SRC for i in range(10) for s in (0, 1) for p in PERIODS)
    periods = ("inf",) + (PERIODS if d2_complete else ())
    for b in B:
        spec = blend.specs[b]["spec"]
        for period in periods:
            for sv in SV:
                P = np.zeros((len(blend.days), 24))
                for part, w in zip(spec["parts"], spec["weights"]):
                    if part["type"] == "anchor":
                        P += w * blend.oof.anch[part["kind"]]
                    else:
                        member = mem[part["name"]][b].split("/")[1]
                        P += w * (member_oof(member, sv, period) if member in SRC else member_oof_any(member, mem[part["name"]][b].split("/")[0], sv))
                rollout_rows("D2:ctrl_static_blend" if period == "inf" else f"D2:blend_p{period}", b, P)
        for member in SRC:
            for period in periods:
                for sv in SV:
                    rollout_rows(f"D2:{member}_static" if period == "inf" else f"D2:{member}_p{period}", b, member_oof(member, sv, period))
    # D1 parts
    d1_parts = sorted(glob.glob(str(OUT / "d1" / "fold_*.json")))
    for f in d1_parts:
        i = int(Path(f).stem.split("_")[1])
        for key, v in json.load(open(f)).items():
            name, b, sv = key.split("|"); put(name, i, sv, b, v)
    # controls
    ens = [abs(rows["D2:ctrl_static_blend"]["folds"][f"dev_fold_{i}/ens"][b] - inc[b][f"dev_fold_{i}/ens"]) for i in range(10) for b in B]
    allc = [abs(rows["D2:ctrl_static_blend"]["folds"][k][b] - inc[b][k]) for k in rows["D2:ctrl_static_blend"]["folds"] for b in B]
    checks["blend_ctrl_max_abs_diff_ens"] = max(ens); checks["blend_ctrl_max_abs_diff_all_cells"] = max(allc)
    mdiff = []
    for member in SRC:
        S = json.load(open(rdir(member) / "summary.json"))["folds"]
        for k, v in rows[f"D2:{member}_static"]["folds"].items():
            for b in B:
                mdiff.append(abs(v[b] - S[k][b]))
    checks["member_ctrl_max_abs_diff"] = max(mdiff)
    if d1_parts:
        S = json.load(open(rdir(RIDGE_STORED[1], RIDGE_STORED[0]) / "summary.json"))["folds"]
        checks["ridge_ctrl_max_abs_diff"] = max(abs(v[b] - S[k][b]) for k, v in rows["D1:ridge_static"]["folds"].items() for b in B)
    over = [(n, k, b) for n in rows for k, v in rows[n]["folds"].items() for b in B if v[b] > HEAD[f"{b}|{k.split('/')[0]}"]["oracle_full"] + 0.01]
    gates = {"ctrl_repro": checks["blend_ctrl_max_abs_diff_ens"] <= 0.01 and checks["member_ctrl_max_abs_diff"] <= 0.01 and checks.get("ridge_ctrl_max_abs_diff", 0.0) <= 0.01,
             "complete": d2_complete and len(d1_parts) == 10, "oracle_ge_all": not over}
    ctrl_names = ["D1:ridge_static", "D2:ctrl_static_blend"] + [f"D2:{m}_static" for m in SRC]
    rec = write_table(OUT, rows, gates, {"checks": checks, "over_oracle": over[:10], "control_names": ctrl_names, "not_submittable_prefix": "D2:",
                                         "note": "D2 rows cannot enter the submission (neural retraining exceeds the 30 s/day CPU limit); D1 ridge rows can"})
    tot = {n: {b: sum(v[b] for k, v in rows[n]["folds"].items() if k.endswith("/ens" if n.startswith("D2") else "/0")) for b in B} for n in rows}
    print("gates", gates, checks)
    for n in sorted(tot):
        base = tot["D2:ctrl_static_blend"] if n.startswith("D2:blend") else tot["D1:ridge_static"] if n.startswith("D1") else tot.get(f"D2:{n.split(':')[1].rsplit('_', 1)[0]}_static", tot[n])
        print(f"  {n:<28}", {b: f"{tot[n][b]:.0f} ({tot[n][b] - base[b]:+.0f})" for b in B})


def member_oof_any(member, exp, sv):
    d = rdir(member, exp)
    return np.concatenate([np.mean([np.load(d / f"dev_fold_{i}_seed{s}_pred.npy") for s in SV[sv]], 0) for i in range(10)])


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("d1"); p1.add_argument("--procs", type=int, default=10); p1.set_defaults(fn=d1)
    p2 = sub.add_parser("d2"); p2.add_argument("--member", required=True, choices=sorted(SRC)); p2.add_argument("--fold", type=int, required=True)
    p2.add_argument("--seeds", default="0,1"); p2.add_argument("--periods", default="7,1"); p2.add_argument("--device", default="cuda")
    p2.add_argument("--epochs", type=int, default=None); p2.add_argument("--out", default=None); p2.set_defaults(fn=d2)
    p3 = sub.add_parser("table"); p3.set_defaults(fn=table)
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
