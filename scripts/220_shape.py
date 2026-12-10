"""postflight shape on the per-fold delta series of 220 (B / C cells against W0 and W1; G full swaps and single-member swaps); gated cells are
zero on the folds where the gate never opens, so their shape lines are descriptive only. Writes results/220_spike/shape_check.json.
usage: python scripts/220_shape.py
"""
from __future__ import annotations
import json, re, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "results/220_spike"


def shape(vals):
    nz = int(sum(abs(v) > 1e-9 for v in vals))
    if max(abs(v) for v in vals) < 1e-6:
        return {"degenerate_all_zero": True, "values": [float(v) for v in vals], "nonzero_folds": 0}
    txt = subprocess.run(["postflight", "shape", "--values=" + " ".join(f"{v:.4f}" for v in vals)], capture_output=True, text=True).stdout
    try:
        g = lambda pat: float(re.search(pat, txt).group(1))
        rec = {"values": [float(v) for v in vals], "n": len(vals), "nonzero_folds": nz, "sd": g(r"sd = ([\d.]+)"), "max_gap": g(r"最大相鄰間隔 = ([\d.]+)"),
               "main_group_sd": g(r"主群 sd = ([\d.]+)"), "ratio": g(r"最大間隔 ÷ 主群 sd = ([\d.]+|inf)｜"), "critical": g(r"臨界值.*?= ([\d.]+)\n")}
        rec["multimodal"] = rec["ratio"] > rec["critical"]; rec["line"] = [l for l in txt.splitlines() if l.startswith("- 多峰判定")][0]
    except Exception:
        rec = {"values": [float(v) for v in vals], "n": len(vals), "nonzero_folds": nz, "unparsed": txt.strip()[:400]}
    return rec


def main():
    out = {}
    for k, v in json.load(open(D / "table.json"))["series"].items():
        out[f"BC:{k}"] = shape(v)
    if (D / "table_train.json").exists():
        t = json.load(open(D / "table_train.json"))
        for k, r in t["dev"].items():
            out[f"G:{k}"] = shape(r["per_fold"]); out[f"G:{k}|under_W1"] = shape(r["per_fold_under_W1"])
        for k, r in t["single"].items():
            out[f"G1:{k}"] = shape(r["per_fold"])
    (D / "shape_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for k, r in out.items():
        print(f"{k:40s}", "all-zero" if r.get("degenerate_all_zero") else r.get("unparsed", "")[:80] if "unparsed" in r else
              f"n {r['n']} nz {r['nonzero_folds']} sd {r['sd']:7.1f} gap {r['max_gap']:7.1f} main {r['main_group_sd']:7.1f} ratio {r['ratio']:5.2f} crit {r['critical']:.2f} {'多峰' if r['multimodal'] else ''}")


if __name__ == "__main__":
    main()
