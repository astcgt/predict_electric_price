"""Markdown tables for report/REPORT.md: dev best-per-family (+ references) and the hold-out summary if present."""
import json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
FAMILY_OF = {"10_s1": "S1", "11_s1b": "S1", "12_s1c": "S1", "20_s2": "S2", "21_s2b": "S2", "30_s3": "S3", "31_s3b": "S3", "40_s4": "S4", "50_s5": "S5"}
FLOOR = {"lossless": 89171.0, "lossy": 79460.0}; ORACLE = {"lossless": 93717.0, "lossy": 84146.0}
LABEL = {"S1": "S1 預測後最適化（PTO）", "S2": "S2 決策導向學習（DFL）", "S3": "S3 直接策略", "S4": "S4 擴散情境", "S5": "S5 多日規劃", "control": "對照：ridge/LightGBM"}


def dev_table():
    df = pd.read_csv(ROOT / "results/aggregate_dev.csv")
    df["family"] = df["exp"].map(FAMILY_OF).fillna("other")
    df.loc[df.model.isin(["ridge", "lgbm"]), "family"] = "control"
    df = df[~((df.exp == "50_s5") & df.name.str.startswith("h1_"))]
    df = df[df.folds == 10]
    lines = ["| 家族 | 電池 | dev 最佳設定 | 總收益（seed-mean） | 相對 mean7 | oracle 比例 | 2 種子 ensemble | MAE |", "|---|---|---|---|---|---|---|---|"]
    for b in ("lossless", "lossy"):
        for fam in ["S1", "S2", "S3", "S4", "S5", "control"]:
            g = df[(df.family == fam)].dropna(subset=[b])
            if not len(g):
                continue
            r = g.sort_values(b, ascending=False).iloc[0]
            lines.append(f"| {LABEL[fam]} | {b} | {r['exp']}/{r['name']} | {r[b]:,.0f} | {r[b]-FLOOR[b]:+,.0f}（{100*(r[b]-FLOOR[b])/FLOOR[b]:+.1f}%） | {100*r[b]/ORACLE[b]:.1f}% | {r[b+'_ens']:,.0f} | {r['mae']:.1f} |" if pd.notna(r[b + "_ens"]) else
                         f"| {LABEL[fam]} | {b} | {r['exp']}/{r['name']} | {r[b]:,.0f} | {r[b]-FLOOR[b]:+,.0f}（{100*(r[b]-FLOOR[b])/FLOOR[b]:+.1f}%） | {100*r[b]/ORACLE[b]:.1f}% | – | {r['mae']:.1f} |")
        ref = df[(df.exp == "10_s1") & (df.name == "teammate_ref")]
        if len(ref):
            r = ref.iloc[0]
            lines.append(f"| 參考：組員預設（hist 7/1、d64、2 層、Huber、80 ep） | {b} | 10_s1/teammate_ref | {r[b]:,.0f} | {r[b]-FLOOR[b]:+,.0f}（{100*(r[b]-FLOOR[b])/FLOOR[b]:+.1f}%） | {100*r[b]/ORACLE[b]:.1f}% | {r[b+'_ens']:,.0f} | {r['mae']:.1f} |")
        lines.append(f"| 地板：mean7 | {b} | – | {FLOOR[b]:,.0f} | 0 | {100*FLOOR[b]/ORACLE[b]:.1f}% | – | 10.6 |")
        lines.append(f"| 天花板：完美預知 oracle | {b} | – | {ORACLE[b]:,.0f} | {ORACLE[b]-FLOOR[b]:+,.0f} | 100% | – | 0 |")
    return "\n".join(lines)


def holdout_table():
    p = ROOT / "results/holdout_summary.json"
    if not p.exists():
        return "（hold-out 尚未執行）"
    h = json.load(open(p))
    lines = ["| 電池 | 策略（3 種子 ensemble） | hold-out 84 天總收益 | 相對 mean7 | 95% CI（moving-block bootstrap） | oracle 比例 |", "|---|---|---|---|---|---|"]
    for b in ("lossless", "lossy"):
        rows = sorted([r for r in h[b]["rows"] if r["strategy"] == "mean7" or r["strategy"].endswith("/ens")], key=lambda r: -r["total"])
        for r in rows:
            lines.append(f"| {b} | {r['strategy'].replace('/ens','')} | {r['total']:,.0f} | {r['diff_vs_mean7']:+,.0f} | [{r['ci_lo']:+,.0f}, {r['ci_hi']:+,.0f}] | {r['pct_oracle']:.1f}% |")
        lines.append(f"| {b} | 完美預知 oracle | {h[b]['oracle']:,.0f} | – | – | 100% |")
    return "\n".join(lines)


if __name__ == "__main__":
    print("### dev 10 折（seed-mean）\n"); print(dev_table()); print("\n### hold-out\n"); print(holdout_table())
