"""Compute the numbers a conclusion audit needs for one experiment.

usage: python3 scripts/audit_stats.py --exp 40_s4 --best lossless=<name> lossy=<name> [--ref exp/name ...] [--vs exp/name] [--out path]

--vs adds a `derived` block: for the best configs and every --ref, per-fold seed-mean gains vs the --vs config (e.g. 10_s1/tf_03),
per-seed totals, |seed0-seed1|, paired t over folds, and the 2x-median seed scale of the experiment -- so no number is hand-typed.

For each battery: per-fold gain (seed-mean) of the chosen config vs mean7 (00_headroom), sum/sd/max-gap/folds>0,
totals, oracle, ratio to the mean7-oracle gap, plus `postflight shape` on the per-fold gains, and the
experiment-wide seed-noise scale (median |seed0 - seed1| of config totals). Optional --ref adds other configs'
per-fold gains (e.g. same-parametrisation MSE controls) for comparison.
"""
from __future__ import annotations
import argparse, glob, json, re, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]
FOLDS = [f"dev_fold_{i}" for i in range(10)]


def load_summary(exp, name):
    cands = sorted(glob.glob(str(ROOT / f"results/{exp}/{name}_*/summary.json")))
    cands = [c for c in cands if re.fullmatch(rf".*/{re.escape(name)}_[0-9a-f]{{8}}/summary.json", c)]
    if not cands:
        sys.exit(f"no summary for {exp}/{name}")
    return json.load(open(cands[0])), cands[0]


def per_fold(summary, battery):
    """seed-mean per fold (ens excluded), ens per fold, folds found."""
    seed_vals, ens_vals = [], []
    for f in FOLDS:
        s = [v[battery] for k, v in summary["folds"].items() if k.startswith(f + "/") and not k.endswith("/ens") and battery in v]
        e = [v[battery] for k, v in summary["folds"].items() if k == f + "/ens" and battery in v]
        if not s:
            return None, None
        seed_vals.append(float(np.mean(s)))
        ens_vals.append(float(e[0]) if e else float("nan"))
    return np.array(seed_vals), np.array(ens_vals)


def mean7(battery):
    return np.array([HEAD[f"{battery}|{f}"]["mean7"] for f in FOLDS])


def oracle(battery):
    return np.array([HEAD[f"{battery}|{f}"]["oracle_full"] for f in FOLDS])


def shape(vals):
    """postflight shape via a JSON file (the --values CLI mis-parses some negative lists)."""
    import tempfile, os
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"shape_{os.getpid()}.json"
    tmp.write_text(json.dumps({"vals": [round(float(v), 1) for v in vals]}))
    out = subprocess.run(["postflight", "shape", "--json", str(tmp), "--key", "vals"], capture_output=True, text=True).stdout
    tmp.unlink(missing_ok=True)
    m = re.search(r"最大間隔 ÷ 主群 sd = ([\d.]+)｜臨界值.*?次）= ([\d.]+)", out)
    m2 = re.search(r"主群 sd = ([\d.]+)", out)
    m3 = re.search(r"多峰判定：(\S)", out)
    return {"ratio": float(m.group(1)) if m else None, "crit": float(m.group(2)) if m else None,
            "main_sd": float(m2.group(1)) if m2 else None, "verdict": m3.group(1) if m3 else None, "raw": out.strip()}


def block(exp, name, battery):
    summ, path = load_summary(exp, name)
    sv, ev = per_fold(summ, battery)
    if sv is None:
        return None
    m7, orc = mean7(battery), oracle(battery)
    g = sv - m7
    srt = np.sort(g)
    return {"config": f"{exp}/{name}", "summary": str(Path(path).relative_to(ROOT)),
            "per_fold_gain_vs_mean7": [round(float(x), 1) for x in g],
            "per_fold_seed_mean": [round(float(x), 1) for x in sv],
            "sum": round(float(g.sum())), "sd": round(float(g.std(ddof=1)), 1),
            "max_gap": round(float(np.diff(srt).max()), 1), "folds_positive": int((g > 0).sum()),
            "total_seed_mean": round(float(sv.sum())), "total_ens": round(float(np.nansum(ev))) if np.isfinite(ev).all() else None,
            "mean7": round(float(m7.sum())), "oracle": round(float(orc.sum())),
            "gain_pct": round(100 * float(g.sum()) / float(m7.sum()), 2), "pct_oracle": round(100 * float(sv.sum()) / float(orc.sum()), 1),
            "mean7_oracle_gap": round(float((orc - m7).sum())), "ratio_gain_to_gap": round(float(g.sum()) / float((orc - m7).sum()), 2),
            "shape": shape(g)}


def seed_noise(exp):
    diffs = {"lossless": [], "lossy": []}
    for p in glob.glob(str(ROOT / f"results/{exp}/*/summary.json")):
        s = json.load(open(p))
        for b in diffs:
            tot = {}
            for k, v in s["folds"].items():
                f, seed = k.split("/")
                if seed == "ens" or b not in v:
                    continue
                tot.setdefault(seed, []).append(v[b])
            tot = {k: sum(v) for k, v in tot.items() if len(v) == len(FOLDS)}
            if len(tot) >= 2:
                vals = list(tot.values())
                diffs[b].append(abs(vals[0] - vals[1]))
    return {b: {"n_configs": len(v), "median_abs_seed_diff": round(float(np.median(v))) if v else None,
                "p90_abs_seed_diff": round(float(np.percentile(v, 90))) if v else None} for b, v in diffs.items()}


def vs_block(exp, name, vs_exp, vs_name, battery):
    summ, _ = load_summary(exp, name)
    ref, _ = load_summary(vs_exp, vs_name)
    sv, _ = per_fold(summ, battery)
    rv, _ = per_fold(ref, battery)
    if sv is None or rv is None:
        return None
    g = sv - rv
    seeds = {}
    for k, v in summ["folds"].items():
        f, seed = k.split("/")
        if seed != "ens" and battery in v:
            seeds.setdefault(seed, 0.0); seeds[seed] += v[battery]
    sd = float(g.std(ddof=1))
    t = float(g.mean() / (sd / np.sqrt(len(g)))) if sd > 0 else float("inf")
    return {"vs": f"{vs_exp}/{vs_name}", "per_fold": [round(float(x)) for x in g], "sum": round(float(g.sum())),
            "pct": round(100 * float(g.sum()) / float(rv.sum()), 2), "folds_positive": int((g > 0).sum()),
            "seeds": {k: round(v) for k, v in sorted(seeds.items())},
            "abs_seed_diff": round(abs(list(seeds.values())[0] - list(seeds.values())[1])) if len(seeds) >= 2 else None,
            "paired_t": round(t, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--best", nargs="+", required=True, help="lossless=<name> lossy=<name>")
    ap.add_argument("--ref", nargs="*", default=[], help="exp/name of comparison configs")
    ap.add_argument("--vs", help="exp/name reference config for the derived block (per-fold gains vs it)")
    ap.add_argument("--out")
    a = ap.parse_args()
    best = dict(kv.split("=", 1) for kv in a.best)
    out = {"exp": a.exp, "best": {}, "refs": {}, "seed_noise": seed_noise(a.exp)}
    for b, name in best.items():
        out["best"][b] = block(a.exp, name, b)
    for r in a.ref:
        e, n = r.split("/", 1)
        out["refs"][r] = {b: block(e, n, b) for b in ("lossless", "lossy")}
    if a.vs:
        ve, vn = a.vs.split("/", 1)
        d = {"note": f"per_fold = seed-mean(config) - seed-mean({a.vs}) per dev fold; seeds = per-seed dev totals; paired_t over the 10 folds",
             "seed_scale_2x_median": {b: 2 * out["seed_noise"][b]["median_abs_seed_diff"] for b in ("lossless", "lossy") if out["seed_noise"][b]["median_abs_seed_diff"] is not None}}
        for b, name in best.items():
            d[f"{name}_vs_ref"] = {bb: vs_block(a.exp, name, ve, vn, bb) for bb in ("lossless", "lossy")}
        for r in a.ref:
            e, n = r.split("/", 1)
            d[f"{n}_vs_ref"] = {bb: vs_block(e, n, ve, vn, bb) for bb in ("lossless", "lossy")}
        rs, _ = load_summary(ve, vn)
        d["ref_seeds"] = {}
        for bb in ("lossless", "lossy"):
            seeds = {}
            for k, v in rs["folds"].items():
                f, seed = k.split("/")
                if seed != "ens" and bb in v:
                    seeds.setdefault(seed, 0.0); seeds[seed] += v[bb]
            d["ref_seeds"][bb] = {"seeds": {k: round(v) for k, v in sorted(seeds.items())}, "abs_seed_diff": round(abs(list(seeds.values())[0] - list(seeds.values())[1])) if len(seeds) >= 2 else None}
        out["derived"] = d
    outp = Path(a.out) if a.out else ROOT / f"results/{a.exp}/audit_stats.json"
    outp.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for b, blk in out["best"].items():
        if blk:
            print(f"[{b}] {blk['config']}: total {blk['total_seed_mean']} (ens {blk['total_ens']}) vs mean7 {blk['mean7']} -> {blk['sum']:+} ({blk['gain_pct']:+.2f}%), "
                  f"folds>0 {blk['folds_positive']}/10, sd {blk['sd']}, gap {blk['max_gap']}, shape {blk['shape']['verdict']} ({blk['shape']['ratio']} vs {blk['shape']['crit']}), %oracle {blk['pct_oracle']}")
            print("   per-fold:", blk["per_fold_gain_vs_mean7"])
    for r, d in out["refs"].items():
        for b, blk in d.items():
            if blk:
                print(f"  ref [{b}] {r}: {blk['sum']:+} ({blk['gain_pct']:+.2f}%), folds>0 {blk['folds_positive']}/10; per-fold {blk['per_fold_gain_vs_mean7']}")
    print("seed noise:", json.dumps(out["seed_noise"]))
    if a.vs:
        for k, v in out["derived"].items():
            if k.endswith("_vs_ref"):
                for b, blk in v.items():
                    if blk:
                        print(f"  {k} [{b}]: {blk['sum']:+} ({blk['pct']:+.2f}%), folds>0 {blk['folds_positive']}/10, t={blk['paired_t']}, seeds {blk['seeds']} |diff| {blk['abs_seed_diff']}")
    print("->", outp)


if __name__ == "__main__":
    main()
