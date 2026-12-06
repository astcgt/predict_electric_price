"""090-A generalisation / overfit checks (CPU, resumable). Writes results/90a_generalization/generalization.json.
A1 dev -> hold-out shrinkage + Spearman rank correlation over candidates that have both numbers
A2 in-sample vs out-of-sample: (i) full-data (90_full) members of the submitted combos replayed on the 84 hold-out days
   (in-sample) vs the 85 out-of-sample totals; (ii) dev-fold checkpoints of tf_03 / tl_spo_a0 / s1c_09 scored on their own
   training blocks vs their test block (daily mean revenue)
A3 nested selection over every stored dev config (per fold, choose on the other 9 folds) vs fixed tf_03 and raw dev-best
A4 the hold-out 'cliff' days: largest |daily diff vs mean7| of the submitted combo; what each candidate did that day
A5 affine price-level stress test (070 transforms) for tl_spo_a0 and the lossless combo 0.25 tf_03 + 0.75 tl_spo_a0
"""
from __future__ import annotations
import dataclasses, glob, json, sys, site, time
from pathlib import Path
import numpy as np
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from bess.data import load_market, cv_folds, split, blocks
from bess.cv import evaluate_forecaster, pto_scheduler
from bess.evaluator import run_rollout
from bess.models import build_model
from bess.train import ForecastEnsemble
from bess.combo import daytype_fn
OUT = ROOT / "results/90a_generalization"; OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "cache.json"
B = ("lossless", "lossy")
DEV_EXPS = ("10_s1", "11_s1b", "12_s1c", "20_s2", "21_s2b", "30_s3", "31_s3b", "40_s4", "50_s5")
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]
TRANSFORMS = {"identity": (1.0, 0.0), "x0.7": (0.7, 0.0), "x1.5": (1.5, 0.0), "+20": (1.0, 20.0), "+50": (1.0, 50.0)}
cache = json.load(open(CACHE)) if CACHE.exists() else {}


def save():
    CACHE.write_text(json.dumps(cache))


def rdir(pattern):
    """The hashed run directory <name>_<8 hex> (not the *_blend05 / *_bias025_online variants that share the prefix)."""
    import re
    d = [p for p in glob.glob(str(ROOT / pattern)) if Path(p).is_dir() and (Path(p) / "summary.json").exists()
         and re.fullmatch(r".*_[0-9a-f]{8}", Path(p).name)]
    assert len(d) == 1, (pattern, d); return Path(d[0])


def members(paths):
    out = []
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = build_model(ck["cfg"]); m.load_state_dict(ck["state"]); m.eval(); out.append((m, ck["norm"], ck["cfg"]))
    return out


def mean7_fn(obs_list):
    return np.stack([np.asarray(o["past_realized_da_prices"], float).mean(1) for o in obs_list])[:, None, :, None]


def consecutive_runs(days):
    days = np.asarray(sorted(days)); cuts = np.where(np.diff(days) != 1)[0] + 1
    return np.split(days, cuts)


def dev_block_runs(days):
    """The 28-day dev blocks contained in `days` (same protocol as a test fold: SoC restarts full at every block). Adjacent
    training blocks must NOT be merged into one long run: the free initial full battery would then be amortised over 84+ days
    instead of 28, which alone makes 'train' look ~1% poorer than 'test'."""
    ds = set(int(d) for d in days)
    return [blk for blk in split()["dev_blocks"] if all(int(d) in ds for d in blk)]


def eval_blocks(fn, market, days, batteries=B, runs=None):
    """evaluate_forecaster over each run of days (SoC restarts full at each run); returns per-battery totals and n."""
    per = eval_per_block(fn, market, days, batteries, runs)
    tot = {b: sum(v[b] for v in per.values()) for b in batteries}
    return tot, sum(v["n"] for v in per.values())


def eval_per_block(fn, market, days, batteries=B, runs=None):
    """{block_start: {battery: total, "n": days}} for each dev block inside `days` (SoC full at every block start)."""
    out = {}
    for run in (dev_block_runs(days) if runs is None else runs):
        ev = evaluate_forecaster(fn, market, run, batteries, 1, 0.0)
        out[str(int(run[0]))] = {**{b: ev[b]["total_revenue"] for b in batteries}, "n": int(len(run))}
    return out


def main():
    market = load_market(); folds = cv_folds(); sp = split()
    res = {}
    # ---------------- A1
    hs = json.load(open(ROOT / "results/holdout_summary.json"))
    from scipy.stats import spearmanr
    a1 = {}
    for b in B:
        rows = [r for r in hs[b]["rows"] if (r["strategy"].endswith("/ens") or r["strategy"] == "mean7") and r.get("dev_total")]
        dev_m7 = sum(HEAD[f"{b}|dev_fold_{i}"]["mean7"] for i in range(10)); ho_m7 = next(r["total"] for r in hs[b]["rows"] if r["strategy"] == "mean7")
        pairs = [(r["strategy"], 100 * (r["dev_total"] - dev_m7) / dev_m7, 100 * (r["total"] - ho_m7) / ho_m7) for r in rows if r["strategy"] != "mean7"]
        rho = spearmanr([p[1] for p in pairs], [p[2] for p in pairs])
        a1[b] = {"n": len(pairs), "spearman_dev_vs_holdout": round(float(rho.correlation), 3), "p": round(float(rho.pvalue), 3),
                 "pairs_pct_vs_mean7": {p[0]: {"dev": round(p[1], 2), "holdout": round(p[2], 2)} for p in pairs},
                 "mean_dev_gain_pct": round(float(np.mean([p[1] for p in pairs])), 2), "mean_holdout_gain_pct": round(float(np.mean([p[2] for p in pairs])), 2)}
    res["A1"] = a1; print("A1", {b: (a1[b]["spearman_dev_vs_holdout"], a1[b]["mean_dev_gain_pct"], a1[b]["mean_holdout_gain_pct"]) for b in B}, flush=True)
    # ---------------- A2 (i): 90_full members, in-sample on hold-out
    full = {"tf03": sorted(glob.glob(str(ROOT / "results/90_full/tf_03_*/ckpt/full_seed*.pt.final"))),
            "tlspo": sorted(glob.glob(str(ROOT / "results/90_full/tl_spo_a0_*/ckpt/full_seed*.pt.final")))}
    assert len(full["tf03"]) == 3 and len(full["tlspo"]) == 3, full
    ens = {k: ForecastEnsemble(members(v)) for k, v in full.items()}
    fn_lossless = lambda obs: 0.25 * ens["tf03"](obs) + 0.75 * ens["tlspo"](obs)
    fn_lossy = lambda obs: 0.5 * daytype_fn(obs) + 0.5 * ens["tf03"](obs)
    a2 = {"full_in_sample_holdout": {}, "oos_85": {}}
    for b, fn in (("lossless", fn_lossless), ("lossy", fn_lossy)):
        key = f"A2i|{b}"
        if key not in cache:
            tot = 0.0
            for blk in sp["holdout_blocks"]:
                tot += evaluate_forecaster(fn, market, blk, (b,), 1, 0.0)[b]["total_revenue"]
            cache[key] = tot; save()
        oos = sum(json.load(open(ROOT / f"results/80_holdout/combo_best_single_{b}/holdout_{i}_ens.json"))[b] for i in range(3))
        a2["full_in_sample_holdout"][b] = round(cache[key]); a2["oos_85"][b] = round(oos)
        a2[f"in_minus_oos_pct_{b}"] = round(100 * (cache[key] - oos) / oos, 2)
    print("A2i", a2, flush=True)
    # ---------------- A2 (ii): dev-fold checkpoints on own training blocks vs test block
    # Protocol (per-block pairing): for every dev block, 'as test' = daily mean revenue of the model trained WITHOUT it (its
    # own fold, stored ens json); 'as train' = mean over the 9 folds in which the block is a training block of that fold's
    # model's daily mean revenue on it (same block, same rollout, SoC full at the block start). gap = train - test, averaged
    # over the 10 blocks. mean7 (no training) is the measurement control: both numbers are the same computation, so its gap
    # must be exactly 0; an earlier version compared a 9-block pooled mean with a 1-block mean (block weights differ) and,
    # before that, merged adjacent training blocks into one long run (free initial battery amortised differently): both gave
    # spurious non-zero 'gaps' for every model (-1.2%, -0.3%). Those numbers are kept under *_pooled for the record.
    cfgs = {"tf_03": "results/10_s1/tf_03_*", "tl_spo_a0": "results/21_s2b/tl_spo_a0_*", "s1c_09": "results/12_s1c/s1c_09_*"}
    a2ii = {}
    for cname, pat in list(cfgs.items()) + [("mean7", None)]:
        d = rdir(pat) if pat else None
        as_train = {b: {} for b in B}; as_test = {b: {} for b in B}
        for i, (tr, te) in enumerate(folds):
            key = f"A2iic|{cname}|{i}"
            if key not in cache:
                fn = mean7_fn if d is None else ForecastEnsemble(members([str(d / "ckpt" / f"dev_fold_{i}_seed{s}.pt.final") for s in (0, 1)]))
                cache[key] = eval_per_block(fn, market, tr); save()
                print(f"A2iic {cname} fold {i}: " + " ".join(f"{k}:{v['lossless']:.0f}" for k, v in cache[key].items()), flush=True)
            for blk, v in cache[key].items():
                for b in B:
                    as_train[b].setdefault(blk, []).append(v[b] / v["n"])
            blk = str(int(te[0]))
            for b in B:
                as_test[b][blk] = (HEAD[f"{b}|dev_fold_{i}"]["mean7"] if d is None else json.load(open(d / f"dev_fold_{i}_ens.json"))[b]) / len(te)
        a2ii[cname] = {}
        for b in B:
            gaps = [np.mean(as_train[b][blk]) - as_test[b][blk] for blk in as_test[b]]
            a2ii[cname][b] = {"train_daily_mean": round(float(np.mean([np.mean(v) for v in as_train[b].values()])), 2),
                              "test_daily_mean": round(float(np.mean(list(as_test[b].values()))), 2),
                              "gap_daily": round(float(np.mean(gaps)), 2), "gap_pct": round(100 * float(np.mean(gaps)) / float(np.mean(list(as_test[b].values()))), 3),
                              "n_blocks": len(gaps), "gap_sd_over_blocks": round(float(np.std(gaps)), 2)}
    a2["fold_train_vs_test"] = a2ii
    a2["control_ok"] = all(abs(a2ii["mean7"][b]["gap_daily"]) < 1e-6 for b in B)
    pooled = {}
    for cname in list(cfgs) + ["mean7"]:
        for tag, kpre in (("pooled_blockwise", "A2iib"), ("pooled_consecutive_runs", "A2ii")):
            v = {b: [cache[f"{kpre}|{cname}|{i}"][b] for i in range(10) if f"{kpre}|{cname}|{i}" in cache] for b in B}
            if all(len(v[b]) == 10 for b in B):
                pooled.setdefault(cname, {})[tag] = {b: round(float(np.mean(v[b])), 1) for b in B}
    a2["fold_train_vs_test_pooled_variants"] = pooled
    res["A2"] = a2; print("A2ii", json.dumps(a2ii), "control_ok", a2["control_ok"], flush=True)
    # ---------------- A3 nested selection over stored dev configs
    table = {}      # (exp/name) -> {b: per-fold seed-mean list}
    for e in DEV_EXPS:
        for sp_ in glob.glob(str(ROOT / "results" / e / "*" / "summary.json")):
            s = json.load(open(sp_))
            if s.get("cfg", {}).get("kind") == "combo":
                continue
            ok = True; vals = {b: [] for b in B}
            for i in range(10):
                for b in B:
                    v = [rec[b] for k, rec in s["folds"].items() if k.startswith(f"dev_fold_{i}/") and not k.endswith("/ens") and b in rec]
                    if not v:
                        ok = False
                    else:
                        vals[b].append(float(np.mean(v)))
            if ok:
                table[f"{e}/{s['name']}"] = vals
    a3 = {"n_configs": len(table)}
    for b in B:
        M = {k: np.array(v[b]) for k, v in table.items()}
        names = list(M); A = np.stack([M[k] for k in names])            # (n_cfg, 10)
        nested, picks = 0.0, []
        for j in range(10):
            other = np.delete(A, j, axis=1).sum(1); k = int(np.argmax(other)); nested += A[k, j]; picks.append(names[k])
        raw_best = names[int(np.argmax(A.sum(1)))]
        a3[b] = {"nested_total": round(nested), "picks_per_fold": picks, "raw_dev_best": raw_best, "raw_dev_best_total": round(float(A.sum(1).max())),
                 "tf03_total": round(float(M["10_s1/tf_03"].sum())), "mean7_total": round(sum(HEAD[f"{b}|dev_fold_{i}"]["mean7"] for i in range(10))),
                 "oracle_total": round(sum(HEAD[f"{b}|dev_fold_{i}"]["oracle_full"] for i in range(10)))}
        a3[b]["winners_curse"] = a3[b]["raw_dev_best_total"] - a3[b]["nested_total"]
        a3[b]["nested_minus_tf03"] = a3[b]["nested_total"] - a3[b]["tf03_total"]
        a3[b]["nested_pct_oracle"] = round(100 * nested / a3[b]["oracle_total"], 2)
    res["A3"] = a3; print("A3", {b: {k: a3[b][k] for k in ("nested_total", "raw_dev_best", "raw_dev_best_total", "tf03_total", "winners_curse", "nested_pct_oracle")} for b in B}, flush=True)
    # ---------------- A4 cliff days on hold-out
    a4 = {}
    hold_days = np.concatenate(sp["holdout_blocks"])
    for b in B:
        key = f"A4|mean7|{b}"
        if key not in cache:
            cache[key] = np.concatenate([run_rollout(pto_scheduler(mean7_fn, b), market, blk, b)["daily_revenue"] for blk in sp["holdout_blocks"]]).tolist(); save()
        base = np.array(cache[key])
        cand = {}
        for d in sorted(glob.glob(str(ROOT / "results/80_holdout/*/summary.json"))):
            name = json.load(open(d))["name"]; daily = []
            for i in range(3):
                rec = json.load(open(Path(d).parent / f"holdout_{i}_ens.json"))
                if b + "_daily" not in rec:
                    break
                daily.append(rec[b + "_daily"])
            if len(daily) == 3:
                cand[name] = np.concatenate(daily)
        pick = f"combo_best_single_{b}"; diff = cand[pick] - base
        worst = np.argsort(diff)[:3]
        days = []
        for w in worst:
            d = int(hold_days[w]); p = market.price[d + 7]
            tf_pred = np.mean([np.load(str(rdir("results/80_holdout/s1_tf_03_*") / f"holdout_{w // 28}_seed{s}_pred.npy"))[w % 28] for s in (0, 1, 2)], 0)
            m7 = market.obs(d, 5.0, 1)["past_realized_da_prices"].mean(1)
            days.append({"holdout_day": int(w), "date": f"{market.month[d+7]}/{market.dom[d+7]}", "pick_minus_mean7": round(float(diff[w]), 1),
                         "all_candidates_minus_mean7": {k: round(float(v[w] - base[w]), 1) for k, v in sorted(cand.items(), key=lambda kv: -(kv[1][w] - base[w]))},
                         "price_max_hour": int(np.argmax(p)), "price_max": round(float(p.max()), 1), "price_min_hour": int(np.argmin(p)), "price_min": round(float(p.min()), 1),
                         "tf03_pred_max_hour": int(np.argmax(tf_pred)), "tf03_pred_max": round(float(tf_pred.max()), 1), "mean7_max_hour": int(np.argmax(m7)), "mean7_max": round(float(m7.max()), 1),
                         "true_prices": [round(float(x), 1) for x in p], "tf03_pred": [round(float(x), 1) for x in tf_pred], "mean7": [round(float(x), 1) for x in m7]})
        a4[b] = {"worst_days_of_pick": days, "share_of_total_deficit_from_worst3": round(float(diff[worst].sum() / diff.sum()), 3) if diff.sum() < 0 else None}
    res["A4"] = a4; print("A4", {b: [(d["date"], d["pick_minus_mean7"]) for d in a4[b]["worst_days_of_pick"]] for b in B}, flush=True)
    # ---------------- A5 affine stress for tl_spo_a0 and the lossless combo
    base_market = market
    tl_dir, tf_dir = rdir("results/21_s2b/tl_spo_a0_*"), rdir("results/10_s1/tf_03_*")
    a5 = {}
    for tname, (a, c) in TRANSFORMS.items():
        mk = dataclasses.replace(base_market, price=a * base_market.price + c)
        for i, (tr, te) in enumerate(folds):
            key = f"A5|{tname}|{i}"
            if key in cache:
                continue
            tl = ForecastEnsemble(members([str(tl_dir / "ckpt" / f"dev_fold_{i}_seed{s}.pt.final") for s in (0, 1)]))
            tf = ForecastEnsemble(members([str(tf_dir / "ckpt" / f"dev_fold_{i}_seed{s}.pt.final") for s in (0, 1)]))
            variants = {"mean7": mean7_fn, "tlspo": tl, "combo": (lambda obs, tl=tl, tf=tf: 0.25 * tf(obs) + 0.75 * tl(obs))}
            cache[key] = {}
            for vn, fn in variants.items():
                ev = evaluate_forecaster(fn, mk, te, B, 1, 0.0)
                cache[key][vn] = {b: ev[b]["total_revenue"] for b in B}
            save(); print(f"A5 {tname} fold {i}: " + " ".join(f"{vn} {cache[key][vn]['lossless']:.0f}/{cache[key][vn]['lossy']:.0f}" for vn in variants), flush=True)
        tot = {vn: {b: sum(cache[f"A5|{tname}|{i}"][vn][b] for i in range(10)) for b in B} for vn in ("mean7", "tlspo", "combo")}
        a5[tname] = {vn: {b: round(tot[vn][b]) for b in B} for vn in tot}
        a5[tname]["tlspo_minus_mean7"] = {b: round(tot["tlspo"][b] - tot["mean7"][b]) for b in B}
        a5[tname]["combo_minus_mean7"] = {b: round(tot["combo"][b] - tot["mean7"][b]) for b in B}
    # identity control must reproduce 21_s2b ens totals (90,265 / 80,639) and mean7 (89,171 / 79,460)
    ctrl = {"tlspo_lossless": a5["identity"]["tlspo"]["lossless"] - 90265, "tlspo_lossy": a5["identity"]["tlspo"]["lossy"] - 80639,
            "mean7_lossless": a5["identity"]["mean7"]["lossless"] - 89171, "mean7_lossy": a5["identity"]["mean7"]["lossy"] - 79460}
    a5["identity_control_diff"] = ctrl; a5["identity_control_pass"] = all(abs(v) < 2 for v in ctrl.values())
    a5["min_over_transforms_tlspo_minus_mean7"] = {b: min(a5[t]["tlspo_minus_mean7"][b] for t in TRANSFORMS) for b in B}
    a5["min_over_transforms_combo_minus_mean7"] = {b: min(a5[t]["combo_minus_mean7"][b] for t in TRANSFORMS) for b in B}
    res["A5"] = a5; print("A5", {t: a5[t]["tlspo_minus_mean7"] for t in TRANSFORMS}, "control", ctrl, flush=True)
    (OUT / "generalization.json").write_text(json.dumps(res, indent=1))
    (OUT / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print("DONE")


if __name__ == "__main__":
    main()
