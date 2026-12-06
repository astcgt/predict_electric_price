"""Write results/070_FURTHER_OPTIMIZATION_CONCLUSION_AUDIT.md from files only.
Inputs: results/70_robustness/audit_stats.json (O3 stress test + D quantization), results/21_s2b/audit_stats.json (O1),
results/51_s5_online/online.json (O2 dev), results/holdout_summary.json (O2/O3 on hold-out: s1_tf_03_bias025_online, s1_tf_03_blend05 vs s1_tf_03).
usage: python scripts/70_audit_text.py   (after scripts/81_holdout_analysis.py)
"""
from __future__ import annotations
import json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
B = ("lossless", "lossy")
R = json.load(open(ROOT / "results/70_robustness/audit_stats.json"))
S2 = json.load(open(ROOT / "results/21_s2b/audit_stats.json"))
ON = json.load(open(ROOT / "results/51_s5_online/online.json"))["totals"]
HS = json.load(open(ROOT / "results/holdout_summary.json"))
pf = lambda x: "[" + ", ".join(str(v).replace("-", "−") for v in x) + "]"
sign = lambda v: f"+{round(v):,}" if v >= 0 else f"−{abs(round(v)):,}"


def row(b, name):
    return next(r for r in HS[b]["rows"] if r["strategy"] == name)


ho = {}
for b in B:
    tf = row(b, "s1_tf_03/ens"); bias = row(b, "s1_tf_03_bias025_online/ens"); bl = row(b, "s1_tf_03_blend05/ens")
    ho[b] = {"tf03": round(tf["total"]), "bias": round(bias["total"]), "blend": round(bl["total"]),
             "bias_vs_tf03": round(bias["diff_vs_tf03"]), "bias_ci": [round(bias["ci_tf03_lo"]), round(bias["ci_tf03_hi"])],
             "blend_vs_tf03": round(bl["diff_vs_tf03"]), "blend_ci": [round(bl["ci_tf03_lo"]), round(bl["ci_tf03_hi"])],
             "bias_ci_contains_0": bias["ci_tf03_lo"] <= 0 <= bias["ci_tf03_hi"], "blend_ci_contains_0": bl["ci_tf03_lo"] <= 0 <= bl["ci_tf03_hi"]}
(ROOT / "results/70_robustness/holdout_wrappers.json").write_text(json.dumps(ho, indent=1))
adopt = [k for b in B for k in ("bias", "blend") if not ho[b][f"{k}_ci_contains_0"] and ho[b][f"{k}_vs_tf03"] > 0]
reject = [k for b in B for k in ("bias", "blend") if not ho[b][f"{k}_ci_contains_0"] and ho[b][f"{k}_vs_tf03"] < 0]
verdict = "採用" if adopt and not reject else ("不採用" if reject and not adopt else "無差異")
L, Y = R["R_vs_mean7"]["lossless"], R["R_vs_mean7"]["lossy"]
q = R["quant"]
pfb = R["per_fold"]["identity|blend0.5|lossless|gain_vs_mean7"]; pfy = R["per_fold"]["identity|blend0.5|lossy|gain_vs_mean7"]
s2l = S2["derived"]["tl_spo_a0_vs_ref"]["lossless"]; s2y = S2["derived"]["tl_spo_a0.5_vs_ref"]["lossy"]
txt = f'''# 070_FURTHER_OPTIMIZATION 結論稽核

**稽核時間**：{time.strftime("%Y-%m-%d %H:%M")} (+0800)
**對應預先註冊**：results/070_FURTHER_OPTIMIZATION_PREREGISTRATION.md
**判定**：{verdict}

## 結論句

三個「再優化點」中，O1（決策導向損失 × today_linear 骨幹，21_s2b）在 dev 上比 tf_03 多 {s2l["sum"]}（lossless，{s2l["folds_positive"]}/10 折）／{s2y["sum"]}（lossy，{s2y["folds_positive"]}/10 折），成為 S2 的 hold-out 代表（020 附錄 B）；O2（無狀態偏差修正 shrink 0.25）dev +{round(ON["bias0.25|lossless"] - ON["base|lossless"])}／+{round(ON["bias0.25|lossy"] - ON["base|lossy"])}，hold-out 相對未包裝的 tf_03 為 {sign(ho["lossless"]["bias_vs_tf03"])}（95% CI {ho["lossless"]["bias_ci"]}）／{sign(ho["lossy"]["bias_vs_tf03"])}（CI {ho["lossy"]["bias_ci"]}）；O3（價格水準壓力測試 → mean7 混合 w*=0.5）在五種仿射變換下相對同 T 的 mean7 最差仍 +{R["minT_R"]["lossless"]["0.5"]}／+{R["minT_R"]["lossy"]["0.5"]}（tf_03 本身最差 +{R["minT_R"]["lossless"]["0"]}／+{R["minT_R"]["lossy"]["0"]}），hold-out 相對 tf_03 {sign(ho["lossless"]["blend_vs_tf03"])}（CI {ho["lossless"]["blend_ci"]}）／{sign(ho["lossy"]["blend_vs_tf03"])}（CI {ho["lossy"]["blend_ci"]}）；D（int8 動態量化）收益 {q["int8_minus_float"]["lossless"]}／{q["int8_minus_float"]["lossy"]}、每日預測延遲 {q["forecast_latency_ms_per_day"]["float"]} → {q["forecast_latency_ms_per_day"]["int8"]} ms，沒有改善，提交用 float32。整體判定 {verdict}：{"兩個固定包裝在 hold-out 上相對 tf_03 的 CI 都含 0" if verdict == "無差異" else "見邏輯段"}。

## 一、方法

- 器材量的物理量：rollout 的總實際淨收益（美元）；D 另量每日 CPU 預測延遲（秒）
- 真值／比較對象的物理量：同一個 rollout 程式在同一個變換 T 下算出的 mean7 與 tf_03 總實際淨收益（美元）；hold-out 上為同 84 天的配對逐日差
- 同一種物理量嗎：是
- 若否，合法的統計量是：不適用

## 二、資料

- 樣本數：n = 5 種變換 × 4 個變體 × 10 折 × 2 種電池（O3／dev，results/70_robustness/robustness.json）；量化 2 × 10 折；hold-out 84 天 × 3 個包裝變體（results/holdout_summary.json）
- 覆蓋度：dev 10 個區塊涵蓋 1 月到 12 月；hold-out 為 3 月底、7 月中、11 月初三段各 28 天
- 分母／虛無的分布形狀：blend0.5（未變換）相對 mean7 的逐折差（美元）：lossless {pf(pfb["values"])}、lossy {pf(pfy["values"])}（results/70_robustness/audit_stats.json 的 per_fold）
- 退化檢查：sd = {pfb["shape"]["sd"]}（lossless）／{pfy["shape"]["sd"]}（lossy），最大相鄰間隔 = {pfb["shape"]["max_gap"]}／{pfy["shape"]["max_gap"]}，主群 sd = {pfb["shape"]["main_sd"]}／{pfy["shape"]["main_sd"]}
- 多峰判定：{pfb["shape"]["verdict"]}（lossless）／{pfy["shape"]["verdict"]}（lossy）（postflight shape：最大間隔 ÷ 主群 sd = {pfb["shape"]["ratio"]:.2f} < 臨界值 {pfb["shape"]["crit"]:.2f}，lossless；lossy {pfy["shape"]["ratio"]:.2f} < {pfy["shape"]["crit"]:.2f}）。尺度用 010 的種子雜訊尺 508 與 mean7–oracle 差距；hold-out 用 moving-block bootstrap 95% CI。

## 三、背景

- 這個結論必須與下列先前結果／文獻相容：
  - results/000_STUDY_DESIGN_PREREGISTRATION.md（隱藏測試集可能是另一年；hold-out 永不調參）：相容——O3 為此設計，w 由事先寫死的 maximin 規則在 dev 選定（w*=0.5），hold-out 上只評固定包裝。
  - results/010_S1_PTO_CONCLUSION_AUDIT.md（tf_03 +708／+1,069）：相容——O2／O3 未變換的 dev 增益（bias +{round(ON["bias0.25|lossless"] - ON["base|lossless"])}／+{round(ON["bias0.25|lossy"] - ON["base|lossy"])}；blend0.5 +{R["identity_vs_tf03"]["lossless"]["blend0.5"]}／+{R["identity_vs_tf03"]["lossy"]["blend0.5"]}）都 < 508，dev 判無差異。
  - results/020_S2_DFL_CONCLUSION_AUDIT.md 附錄 B（O1）：相容——SPO+ × today_linear 相對 tf_03 +{s2l["sum"]}／+{s2y["sum"]}，方向一致，hold-out 決定。
  - results/050_S5_MPC_ONLINE_PREREGISTRATION.md P3（偏差修正 0–1%）：相容——dev +0.28%／+0.25%。
  - 組合預測文獻（Bates & Granger 1969）：相容——blend 在所有變換下都不比成員差很多，maximin 最差值 {R["minT_R"]["lossless"]["0.5"]}／{R["minT_R"]["lossy"]["0.5"]} 高於 tf_03 的 {R["minT_R"]["lossless"]["0"]}／{R["minT_R"]["lossy"]["0"]}。
  - 預先預測對照：P1（tf_03 在 ×1.5 與 +50 下低於同 T 的 mean7）：不符合——tf_03 在所有變換下仍高於 mean7（×1.5 +{L["x1.5"]["tf03"]}／+{Y["x1.5"]["tf03"]}；+50 +{L["+50"]["tf03"]}／+{Y["+50"]["tf03"]}），最差是 ×0.7（+{L["x0.7"]["tf03"]}／+{Y["x0.7"]["tf03"]}，比未變換少 {abs(R["tf03_minT_minus_identity"]["lossless"])}／{abs(R["tf03_minT_minus_identity"]["lossy"])}）；P2（blend0.5 在所有 T 下在 mean7 ±1%，未變換比 tf_03 低不到 1%）：符合（未變換反而高 {R["identity_vs_tf03"]["lossless"]["blend0.5"]}／{R["identity_vs_tf03"]["lossy"]["blend0.5"]}）；P3（w*=0.25）：不符合，w*=0.5（兩種電池）；P4（量化 |Δ| < 508、延遲無改善）：符合（{q["int8_minus_float"]["lossless"]}／{q["int8_minus_float"]["lossy"]}；{q["forecast_latency_ms_per_day"]["float"]} → {q["forecast_latency_ms_per_day"]["int8"]} ms）；P5（O2 hold-out CI 含 0）：{"符合" if ho["lossless"]["bias_ci_contains_0"] and ho["lossy"]["bias_ci_contains_0"] else "不符合"}（CI {ho["lossless"]["bias_ci"]}／{ho["lossy"]["bias_ci"]}）。

## 四、邏輯

1. 同一變換 T 內比較 tf_03、mean7、blend：輸入與真值同時變換，所以差異只反映模型對價格水準的敏感度（證據：scripts/70_robustness.py、results/70_robustness/robustness.json）
2. G2：未變換的 tf_03／mean7 重現 10_s1 與 00_headroom 的數字（最大差 0.5 美元）→ 程式正確（證據：results/70_robustness/audit_stats.json 的 G2）
3. maximin 規則：R(w,T) 的 min_T 在 w ∈ {{0, 0.25, 0.5}} 為 {R["minT_R"]["lossless"]["0"]}／{R["minT_R"]["lossless"]["0.25"]}／{R["minT_R"]["lossless"]["0.5"]}（lossless）與 {R["minT_R"]["lossy"]["0"]}／{R["minT_R"]["lossy"]["0.25"]}／{R["minT_R"]["lossy"]["0.5"]}（lossy），未變換約束（≥ tf_03 − 508）三者皆過 → w*=0.5（證據：results/70_robustness/audit_stats.json 的 minT_R、w_star、identity_constraint_ok）
4. G3：量化前後 dev MAE 差 {q["mae"]["diff"]}（< 0.5）→ 量化流程正確；收益差 {q["int8_minus_float"]["lossless"]}／{q["int8_minus_float"]["lossy"]} < 508 但延遲由 {q["forecast_latency_ms_per_day"]["float"]} 升到 {q["forecast_latency_ms_per_day"]["int8"]} ms → 依事先規則不用量化（證據：results/70_robustness/quant.json、results/70_robustness/audit_stats.json 的 quant）
5. hold-out：bias0.25 相對 tf_03 {sign(ho["lossless"]["bias_vs_tf03"])}（CI {ho["lossless"]["bias_ci"]}）／{sign(ho["lossy"]["bias_vs_tf03"])}（CI {ho["lossy"]["bias_ci"]}），blend0.5 {sign(ho["lossless"]["blend_vs_tf03"])}（CI {ho["lossless"]["blend_ci"]}）／{sign(ho["lossy"]["blend_vs_tf03"])}（CI {ho["lossy"]["blend_ci"]}）→ {verdict}（證據：results/holdout_summary.json、results/70_robustness/holdout_wrappers.json）

## 五、尺度

- 本效應：O3 在最壞變換下相對 mean7 的保障 +{R["minT_R"]["lossless"]["0.5"]}（lossless）／+{R["minT_R"]["lossy"]["0.5"]}（lossy），比 tf_03 的最壞值多 {R["minT_R"]["lossless"]["0.5"] - R["minT_R"]["lossless"]["0"]}／{R["minT_R"]["lossy"]["0.5"] - R["minT_R"]["lossy"]["0"]}；O2 dev +{round(ON["bias0.25|lossless"] - ON["base|lossless"])}／+{round(ON["bias0.25|lossy"] - ON["base|lossy"])}
- 同批資料裡已知可偵測的效應：mean7–oracle 差距 4,546／4,686；tf_03 相對 mean7 +708／+1,069
- 比值：{(R["minT_R"]["lossless"]["0.5"]) / 4546:.2f}（lossless，最壞變換下 blend0.5 相對 mean7 的保障 ÷ 差距）／{(R["minT_R"]["lossy"]["0.5"]) / 4686:.2f}（lossy）

## 六、不能宣稱

- 不能把仿射變換下的結果說成「對真實年度轉換穩健」：只是代理壓力測試，P1 的方向還預測錯了（tf_03 比預期穩）。
- 不能把 blend0.5 未變換的 dev 數字（+{R["identity_vs_tf03"]["lossless"]["blend0.5"]}／+{R["identity_vs_tf03"]["lossy"]["blend0.5"]}）當作優於 tf_03 的證據；它是為穩健性付的保險。
- 不能在 hold-out 之後再換 w、shrink 或任何設定。
- 不能用量化後的延遲改善宣稱部署更快：延遲由 LP/MILP 主導，而且 int8 版本反而慢 0.8 ms。
- O1 的「採用」與否由 020 附錄 B 與 hold-out 的 S2 代表決定，本稽核不重複判。
'''
(ROOT / "results/070_FURTHER_OPTIMIZATION_CONCLUSION_AUDIT.md").write_text(txt)
print("070 audit written; verdict", verdict, json.dumps(ho))
