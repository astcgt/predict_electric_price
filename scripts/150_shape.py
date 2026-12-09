"""postflight shape on every per-fold delta series of 150 (identity transform cells and the nested rows, both fold sets); writes
results/150_online/shape_check.json. usage: python scripts/150_shape.py
"""
from __future__ import annotations
import json, re, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "results/150_online"


def shape(vals):
    txt = subprocess.run(["postflight", "shape", "--values=" + " ".join(f"{v:.4f}" for v in vals)], capture_output=True, text=True).stdout
    g = lambda pat: float(re.search(pat, txt).group(1))
    rec = {"values": [float(v) for v in vals], "n": len(vals), "sd": g(r"sd = ([\d.]+)"), "max_gap": g(r"最大相鄰間隔 = ([\d.]+)"),
           "main_group_sd": g(r"主群 sd = ([\d.]+)"), "ratio": g(r"最大間隔 ÷ 主群 sd = ([\d.]+|inf)｜"), "critical": g(r"臨界值.*?= ([\d.]+)\n")}
    rec["multimodal"] = rec["ratio"] > rec["critical"]; rec["line"] = [l for l in txt.splitlines() if l.startswith("- 多峰判定")][0]
    return rec


def main():
    t = json.load(open(D / "table.json")); out = {}
    for kind in ("dev", "fwd"):
        if kind not in t:
            continue
        for cell, row in t[kind]["table"].items():
            tname, b = cell.split("|")
            if tname not in ("identity", "+50"):
                continue
            for w, r in row.items():
                if "per_fold_delta" not in r:
                    continue
                vals = r["per_fold_delta"]; k = f"{kind}:{tname}|{b}|{w}"
                out[k] = {"degenerate_all_zero": True, "values": vals} if max(abs(v) for v in vals) < 1e-6 else shape(vals)
    (D / "shape_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for k, r in out.items():
        print(f"{k:34s}", "all-zero" if r.get("degenerate_all_zero") else f"n {r['n']} sd {r['sd']:7.1f} gap {r['max_gap']:7.1f} main {r['main_group_sd']:7.1f} ratio {r['ratio']:5.2f} crit {r['critical']:.2f} {'多峰' if r['multimodal'] else ''}")


if __name__ == "__main__":
    main()
