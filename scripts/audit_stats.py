"""Compute the numbers a conclusion audit needs for one experiment.

usage: python3 scripts/audit_stats.py --exp 40_s4 --best lossless=<name> lossy=<name> [--ref exp/name ...] [--out path]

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--best", nargs="+", required=True, help="lossless=<name> lossy=<name>")
    ap.add_argument("--ref", nargs="*", default=[], help="exp/name of comparison configs")
    ap.add_argument("--out")
    a = ap.parse_args()
    best = dict(kv.split("=", 1) for kv in a.best)
    out = {"exp": a.exp, "best": {}, "refs": {}, "seed_noise": seed_noise(a.exp)}
    for b, name in best.items():
        out["best"][b] = block(a.exp, name, b)
    for r in a.ref:
        e, n = r.split("/", 1)
        out["refs"][r] = {b: block(e, n, b) for b in ("lossless", "lossy")}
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
    print("->", outp)


if __name__ == "__main__":
    main()
