"""postflight shape on the per-fold / per-block delta series of 190: no-shift reference cells (dev and forward folds, identity and x0.7),
cross-day ceiling and policies (dev folds), split-price nested deltas, staleness cells, and the block series behind the upload-list
odds. Writes results/190_frame/shape_check.json. usage: python scripts/190_shape.py
"""
from __future__ import annotations
import json, re, subprocess
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "results/190_frame"


def shape(vals):
    if max(abs(v) for v in vals) < 1e-6 or len(set(round(v, 6) for v in vals)) < 3:
        return {"degenerate": True, "values": [float(v) for v in vals]}
    txt = subprocess.run(["postflight", "shape", "--values=" + " ".join(f"{v:.4f}" for v in vals)], capture_output=True, text=True).stdout
    g = lambda pat: float(re.search(pat, txt).group(1))
    rec = {"values": [float(v) for v in vals], "n": len(vals), "sd": g(r"sd = ([\d.]+)"), "max_gap": g(r"最大相鄰間隔 = ([\d.]+)"),
           "main_group_sd": g(r"主群 sd = ([\d.]+)"), "ratio": g(r"最大間隔 ÷ 主群 sd = ([\d.]+|inf)｜"), "critical": g(r"臨界值.*?= ([\d.]+)\n")}
    rec["multimodal"] = rec["ratio"] > rec["critical"]; rec["line"] = [l for l in txt.splitlines() if l.startswith("- 多峰判定")][0]
    return rec


def main():
    t = json.load(open(D / "table.json")); e0 = json.load(open(D / "raw_e0.json"))["summary"]; e1 = json.load(open(D / "raw_e1.json"))["summary"]
    sp = json.load(open(D / "raw_split.json"))["summary"]; out = {}
    for k, r in t["I"].items():
        out["I:" + k] = shape(r["per_fold"])
    for b in ("lossless", "lossy"):
        out[f"E0:{b}|UB_E"] = shape(e0[b]["per_fold_ub"])
        for k, v in e1[b]["per_fold"].items():
            out[f"E1:{b}|{k}"] = shape(v)
        out[f"D:{b}|nested"] = shape(sp[b]["nested_per_fold_delta"])
        out[f"T:{b}|staleness_cells"] = shape(list(t["staleness"][b]["C"].values()))
        fams = {"REV": ("REV",), "LONG3": ("LONG3",), "B678": ("STL", "STALE4", "STALE5")}
        names = sorted({n for run in ("REV", "STL") for n in t["F_runs"][f"{run}|{b}"]["cells"]})
        for n in names:
            blocks = []
            for runs in fams.values():
                have = [t["F_runs"][f"{run}|{b}"]["cells"][n]["per_block"] for run in runs if n in t["F_runs"][f"{run}|{b}"]["cells"]]
                if have:
                    blocks += [float(x) for x in np.mean(have, 0)]
            out[f"runs:{b}|{n}"] = shape(blocks)
    for k, v in t["pooled_blocks"].items():                  # one value per 28-day dev block (the series behind the upload-list odds)
        out["pooled:" + k] = shape(v)
    (D / "shape_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    nm = [k for k, r in out.items() if r.get("multimodal")]; dg = [k for k, r in out.items() if r.get("degenerate")]
    print(f"{len(out)} series, {len(dg)} degenerate, {len(nm)} multimodal")
    for k in nm:
        r = out[k]; print(f"  多峰 {k:44s} n {r['n']} ratio {r['ratio']:.2f} crit {r['critical']:.2f} values {[round(v) for v in r['values']]}")


if __name__ == "__main__":
    main()
