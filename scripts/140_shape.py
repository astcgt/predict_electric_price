"""Run `postflight shape` on every 10-fold delta series of phase 140 (chain variants, cycle wrappers, seed C1, GPU cells) and store the
readings in results/140_pe/shape_check.json so the audit can cite them. Series with all-zero deltas (schedule unchanged) are listed as
'degenerate' instead of being tested. usage: python scripts/140_shape.py
"""
from __future__ import annotations
import json, re, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results/140_pe/shape_check.json"
B = ("lossless", "lossy")


def shape(vals):
    txt = subprocess.run(["postflight", "shape", "--values=" + " ".join(f"{v:.4f}" for v in vals)], capture_output=True, text=True).stdout
    g = lambda pat: float(re.search(pat, txt).group(1))
    rec = {"values": [float(v) for v in vals], "sd": g(r"sd = ([\d.]+)"), "max_gap": g(r"最大相鄰間隔 = ([\d.]+)"), "main_group_sd": g(r"主群 sd = ([\d.]+)"),
           "ratio": g(r"最大間隔 ÷ 主群 sd = ([\d.]+|inf)｜"), "critical": g(r"臨界值.*?= ([\d.]+)\n")}
    rec["multimodal"] = rec["ratio"] > rec["critical"]; rec["line"] = [l for l in txt.splitlines() if l.startswith("- 多峰判定")][0]
    return rec


def main():
    series = {}
    ch = json.load(open(ROOT / "results/140_chain/ceiling.json"))
    for n, v in ch["variants"].items():
        for b in B:
            series[f"chain:{n}|{b}"] = v[b]["per_fold_delta"]
    cy = json.load(open(ROOT / "results/140_cycles/table.json"))
    for b in B:
        for n, v in cy["table"][b].items():
            if "per_fold_delta" in v:
                series[f"cycles:{n}|{b}"] = v["per_fold_delta"]
    c1 = json.load(open(ROOT / "results/140_hit/c1.json"))
    for b in B:
        series[f"hit:C1 ens3-ens2|{b}"] = c1[b]["per_fold"]
    pe = ROOT / "results/140_pe/table.json"
    if pe.exists():
        t = json.load(open(pe))
        if not t.get("void"):
            for n, row in t["table"].items():
                for b in B:
                    if "per_fold_delta" in row[b]:
                        series[f"pe:{n}|{b}"] = row[b]["per_fold_delta"]
    out = {}
    for k, vals in series.items():
        out[k] = {"degenerate_all_zero": True, "values": vals} if max(abs(v) for v in vals) < 1e-6 else shape(vals)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for k, r in out.items():
        print(f"{k:40s}", "all-zero" if r.get("degenerate_all_zero") else f"sd {r['sd']:7.1f} gap {r['max_gap']:7.1f} main {r['main_group_sd']:7.1f} ratio {r['ratio']:5.2f} {'多峰' if r['multimodal'] else ''}")


if __name__ == "__main__":
    main()
