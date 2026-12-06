"""Append the hold-out appendix to results/080_QUANT_COMBO_CONCLUSION_AUDIT.md from results/holdout_summary.json:
each combo candidate vs its strongest component, vs tf_03 and vs the dev-best D (paired moving-block bootstrap CIs),
and the final verdict per the preregistered rule (hold-out CI decides). Idempotent: replaces an existing appendix.
usage: python scripts/84_audit_appendix.py   (after scripts/81_holdout_analysis.py)
"""
from __future__ import annotations
import json, re, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
HS = json.load(open(ROOT / "results/holdout_summary.json"))
B = ("lossless", "lossy")
sign = lambda v: f"+{round(v):,}" if v >= 0 else f"−{abs(round(v)):,}"
out = {}
lines = []
for b in B:
    rows = {r["strategy"]: r for r in HS[b]["rows"]}
    combos = {k: v for k, v in rows.items() if k.startswith("combo_")}
    out[b] = {}
    for k, r in combos.items():
        d = {"total": round(r["total"]), "pct_oracle": round(r["pct_oracle"], 1), "dev_total": r.get("dev_total"),
             "vs_mean7": round(r["diff_vs_mean7"]), "ci_mean7": [round(r["ci_lo"]), round(r["ci_hi"])],
             "vs_tf03": round(r.get("diff_vs_tf03", float("nan"))), "ci_tf03": [round(r.get("ci_tf03_lo", 0)), round(r.get("ci_tf03_hi", 0))],
             "best_component": r.get("best_component"), "vs_component": round(r.get("diff_vs_component", float("nan"))),
             "ci_component": [round(r.get("ci_comp_lo", 0)), round(r.get("ci_comp_hi", 0))]}
        if "diff_vs_D" in r:
            d["vs_D"] = round(r["diff_vs_D"]); d["ci_D"] = [round(r["ci_D_lo"]), round(r["ci_D_hi"])]
        sig_pos = d["ci_component"][0] > 0; sig_neg = d["ci_component"][1] < 0
        d["verdict_vs_component"] = "採用" if sig_pos else ("不採用" if sig_neg else "無差異")
        out[b][k] = d
        lines.append(f"  - {b}／{k}：hold-out {d['total']:,}（oracle 的 {d['pct_oracle']}%；dev {round(d['dev_total']) if d['dev_total'] else '–'}）；相對最強成分 {d['best_component']} {sign(d['vs_component'])}（95% CI {d['ci_component']}）→ {d['verdict_vs_component']}；相對 tf_03 {sign(d['vs_tf03'])}（CI {d['ci_tf03']}）；相對 mean7 {sign(d['vs_mean7'])}（CI {d['ci_mean7']}）" + (f"；相對 D {sign(d['vs_D'])}（CI {d['ci_D']}）" if "vs_D" in d else "（本身即 D）"))
    out[b]["pick"] = HS[b]["pick"]
(ROOT / "results/84_quant_combo/holdout_combos.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
verdicts = {d["verdict_vs_component"] for b in B for k, d in out[b].items() if k != "pick"}
overall = "採用" if verdicts == {"採用"} else ("不採用" if verdicts == {"不採用"} else "無差異")
app = f'''
## 附錄 A（{time.strftime("%Y-%m-%d %H:%M")} 追加）：hold-out 結果與最終判定

預先註冊寫「判準以 hold-out 的 CI 為準；dev 只決定入選」。hold-out 84 天（3 個 28 天區塊）、成員為在全部 dev 282 天重訓的 3 種子 ensemble、組合以 dev 選定的固定包裝重建（scripts/85_holdout_combo.py，身分對照全過）：
{chr(10).join(lines)}
- 000 附錄 C 的最終挑選：lossless D = {HS["lossless"]["pick"]["D"]} → 提交 {HS["lossless"]["pick"]["final"]}（{HS["lossless"]["pick"]["reason"]}）；lossy D = {HS["lossy"]["pick"]["D"]} → 提交 {HS["lossy"]["pick"]["final"]}（{HS["lossy"]["pick"]["reason"]}）。
- **hold-out 判定（組合 vs 自己最強的單一成分）：{overall}**。數字來源：results/holdout_summary.json、results/84_quant_combo/holdout_combos.json。
- 偏離紀錄：81 的「組合成分」判定在 hold-out 數字出現後修正過一次（權重為 0 的成員不再算成分）；只影響 lossless 組合的「最強成分」欄位（由 mean7 改為 s2b_tl_spo_a0），挑選規則、D、其他區間都不變（bootstrap 流消耗相同，重跑前後 pick 相同，scripts/81_holdout_analysis.py）。
- 補充：lossless 的最強單一成分 s2b_tl_spo_a0 單獨在 hold-out 比提交的組合多 373（CI [−2, 1,120]），差 2 美元就會觸發附錄 C 第 3 步換成它；500 個 bootstrap 種子重算 0% 會換（results/81b_pick_sensitivity.json）。規則照跑，但這條要在報告裡講。
'''
p = ROOT / "results/080_QUANT_COMBO_CONCLUSION_AUDIT.md"
s = p.read_text()
s = re.sub(r"\n## 附錄 A（.*", "", s, flags=re.S)
s = re.sub(r"\*\*判定\*\*：\S+", f"**判定**：{overall}", s, count=1)
p.write_text(s.rstrip() + "\n" + app)
print("080 appendix written; overall", overall)
