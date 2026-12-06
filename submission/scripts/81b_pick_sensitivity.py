"""Bootstrap-seed sensitivity of the 000-C step-3 decision (does any candidate beat D with a paired 95% CI entirely > 0?).
81 uses one rng stream (seed 0); the preregistered rule names the estimator (moving-block bootstrap, L=7, B=2000) but no seed,
so this script reruns the step-3 test for every ensemble-level candidate vs D under many seeds and reports how often the
decision would change. It changes nothing: the official pick is 81's output. Writes results/81b_pick_sensitivity.json.
usage: python scripts/81b_pick_sensitivity.py [--seeds 500]
"""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
L, B = 7, 2000


def ens_daily(b):
    rows = {}
    for f in sorted(glob.glob(str(ROOT / "results/80_holdout/*/summary.json"))):
        s = json.load(open(f)); daily = []
        for i in range(3):
            fp = Path(f).parent / f"holdout_{i}_ens.json"
            if not fp.exists():
                break
            rec = json.load(open(fp))
            if b + "_daily" not in rec:
                break
            daily.append(rec[b + "_daily"])
        if len(daily) == 3:
            rows[f"{s['name']}/ens"] = np.concatenate(daily)
    return rows


def ci(diff, rng):
    n = len(diff); nb = int(np.ceil(n / L))
    bs = np.convolve(diff, np.ones(L), "valid")                      # block sums for every start
    starts = rng.integers(0, n - L + 1, (B, nb))
    sums = bs[starts].sum(1)                                          # n = nb*L exactly for 84 days (81 truncates [:n]; identical)
    return float(np.percentile(sums, 2.5)), float(np.percentile(sums, 97.5))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=500); a = ap.parse_args()
    hs = json.load(open(ROOT / "results/holdout_summary.json"))
    out = {"seeds": a.seeds, "B": B, "L": L, "note": "official pick = 81 (seed 0); this is a sensitivity check only"}
    for b in ("lossless", "lossy"):
        rows = ens_daily(b); D = hs[b]["pick"]["D"]; d0 = rows[D]
        per_cand = {k: 0 for k in rows if k != D}; picks = {}
        lo_min = {k: [] for k in per_cand}
        for seed in range(a.seeds):
            rng = np.random.default_rng(seed)
            better = []
            for k in per_cand:
                lo, hi = ci(rows[k] - d0, rng); lo_min[k].append(lo)
                if lo > 0:
                    per_cand[k] += 1; better.append(k)
            if better:
                top = max(better, key=lambda k: rows[k].sum()); picks[top] = picks.get(top, 0) + 1
            else:
                picks[D] = picks.get(D, 0) + 1
        out[b] = {"D": D, "official_final": hs[b]["pick"]["final"],
                  "frac_seeds_any_candidate_beats_D": round(sum(v for k, v in picks.items() if k != D) / a.seeds, 3),
                  "pick_distribution": {k: round(v / a.seeds, 3) for k, v in sorted(picks.items(), key=lambda kv: -kv[1])},
                  "candidates_ever_significant": {k: {"frac_seeds_ci_lo_gt_0": round(v / a.seeds, 3), "point_diff_vs_D": round(float(rows[k].sum() - d0.sum()), 1),
                                                       "ci_lo_median": round(float(np.median(lo_min[k])), 1), "ci_lo_min": round(float(np.min(lo_min[k])), 1), "ci_lo_max": round(float(np.max(lo_min[k])), 1)}
                                                  for k, v in per_cand.items() if v > 0}}
        print(b, json.dumps(out[b], indent=1))
    (ROOT / "results/81b_pick_sensitivity.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
