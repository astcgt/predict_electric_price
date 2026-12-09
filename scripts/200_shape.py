"""postflight shape on every per-fold delta series of 200 (B: full swaps and single-member swaps on dev; C: chain cells; D: inference-only
cells on dev and forward folds); writes results/200_frame/shape_check.json. usage: python scripts/200_shape.py
"""
from __future__ import annotations
import json, re, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "results/200_frame"


def shape(vals):
    if max(abs(v) for v in vals) < 1e-6:
        return {"degenerate_all_zero": True, "values": [float(v) for v in vals]}
    txt = subprocess.run(["postflight", "shape", "--values=" + " ".join(f"{v:.4f}" for v in vals)], capture_output=True, text=True).stdout
    g = lambda pat: float(re.search(pat, txt).group(1))
    rec = {"values": [float(v) for v in vals], "n": len(vals), "sd": g(r"sd = ([\d.]+)"), "max_gap": g(r"最大相鄰間隔 = ([\d.]+)"),
           "main_group_sd": g(r"主群 sd = ([\d.]+)"), "ratio": g(r"最大間隔 ÷ 主群 sd = ([\d.]+|inf)｜"), "critical": g(r"臨界值.*?= ([\d.]+)\n")}
    rec["multimodal"] = rec["ratio"] > rec["critical"]; rec["line"] = [l for l in txt.splitlines() if l.startswith("- 多峰判定")][0]
    return rec


def main():
    out = {}
    t = json.load(open(D / "table.json"))
    for k, r in t["dev"].items():
        out[f"B:{k}"] = shape(r["per_fold"])
    for k, r in t["single"].items():
        out[f"B1:{k}"] = shape(r["per_fold"])
    c = json.load(open(D / "raw_chain.json"))["summary"]
    for b, s in c.items():
        for k, v in s["per_fold"].items():
            out[f"C:{b}|{k}"] = shape(v)
    r = json.load(open(D / "raw_infer.json"))
    for kind in ("dev", "fwd"):
        for b in ("lossless", "lossy"):
            rs = sorted([x for x in r if x["kind"] == kind and x["battery"] == b], key=lambda x: x["fold"])
            for k in rs[0]["cells"]:
                if k != "W0":
                    out[f"D:{kind}|{b}|{k}"] = shape([x["cells"][k] - x["cells"]["W0"] for x in rs])
    (D / "shape_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for k, r in out.items():
        print(f"{k:34s}", "all-zero" if r.get("degenerate_all_zero") else f"n {r['n']} sd {r['sd']:7.1f} gap {r['max_gap']:7.1f} main {r['main_group_sd']:7.1f} ratio {r['ratio']:5.2f} crit {r['critical']:.2f} {'多峰' if r['multimodal'] else ''}")


if __name__ == "__main__":
    main()
