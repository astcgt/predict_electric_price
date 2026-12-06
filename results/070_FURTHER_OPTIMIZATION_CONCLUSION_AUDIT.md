# 070_FURTHER_OPTIMIZATION 結論稽核

**稽核時間**：2026-12-07 04:46 (+0800)
**對應預先註冊**：results/070_FURTHER_OPTIMIZATION_PREREGISTRATION.md
**判定**：無差異

## 結論句

三個「再優化點」中，O1（決策導向損失 × today_linear 骨幹，21_s2b）在 dev 上比 tf_03 多 372（lossless，8/10 折）／323（lossy，9/10 折），成為 S2 的 hold-out 代表（020 附錄 B）；O2（無狀態偏差修正 shrink 0.25）dev +254／+204，hold-out 相對未包裝的 tf_03 為 −41（95% CI [-193, 60]）／+49（CI [-80, 162]）；O3（價格水準壓力測試 → mean7 混合 w*=0.5）在五種仿射變換下相對同 T 的 mean7 最差仍 +600／+789（tf_03 本身最差 +434／+629），hold-out 相對 tf_03 +19（CI [-151, 200]）／+62（CI [-96, 238]）；D（int8 動態量化）收益 -111／-79、每日預測延遲 5.1 → 5.9 ms，沒有改善，提交用 float32。整體判定 無差異：兩個固定包裝在 hold-out 上相對 tf_03 的 CI 都含 0。

## 一、方法

- 器材量的物理量：rollout 的總實際淨收益（美元）；D 另量每日 CPU 預測延遲（秒）
- 真值／比較對象的物理量：同一個 rollout 程式在同一個變換 T 下算出的 mean7 與 tf_03 總實際淨收益（美元）；hold-out 上為同 84 天的配對逐日差
- 同一種物理量嗎：是
- 若否，合法的統計量是：不適用

## 二、資料

- 樣本數：n = 5 種變換 × 4 個變體 × 10 折 × 2 種電池（O3／dev，results/70_robustness/robustness.json）；量化 2 × 10 折；hold-out 84 天 × 3 個包裝變體（results/holdout_summary.json）
- 覆蓋度：dev 10 個區塊涵蓋 1 月到 12 月；hold-out 為 3 月底、7 月中、11 月初三段各 28 天
- 分母／虛無的分布形狀：blend0.5（未變換）相對 mean7 的逐折差（美元）：lossless [76.4, 25.1, 157.5, 99.4, 149.1, 148.7, 18.2, 64.1, 91.6, 23.1]、lossy [195.4, 59.0, 190.6, 118.7, 121.2, 113.9, 100.4, 94.3, 106.3, 34.2]（results/70_robustness/audit_stats.json 的 per_fold）
- 退化檢查：sd = 53.8（lossless）／50.1（lossy），最大相鄰間隔 = 49.3／69.4，主群 sd = 34.3845／31.0238
- 多峰判定：否（lossless）／否（lossy）（postflight shape：最大間隔 ÷ 主群 sd = 1.43 < 臨界值 3.22，lossless；lossy 2.24 < 3.22）。尺度用 010 的種子雜訊尺 508 與 mean7–oracle 差距；hold-out 用 moving-block bootstrap 95% CI。

## 三、背景

- 這個結論必須與下列先前結果／文獻相容：
  - results/000_STUDY_DESIGN_PREREGISTRATION.md（隱藏測試集可能是另一年；hold-out 永不調參）：相容——O3 為此設計，w 由事先寫死的 maximin 規則在 dev 選定（w*=0.5），hold-out 上只評固定包裝。
  - results/010_S1_PTO_CONCLUSION_AUDIT.md（tf_03 +708／+1,069）：相容——O2／O3 未變換的 dev 增益（bias +254／+204；blend0.5 +125／+30）都 < 508，dev 判無差異。
  - results/020_S2_DFL_CONCLUSION_AUDIT.md 附錄 B（O1）：相容——SPO+ × today_linear 相對 tf_03 +372／+323，方向一致，hold-out 決定。
  - results/050_S5_MPC_ONLINE_PREREGISTRATION.md P3（偏差修正 0–1%）：相容——dev +0.28%／+0.25%。
  - 組合預測文獻（Bates & Granger 1969）：相容——blend 在所有變換下都不比成員差很多，maximin 最差值 600／789 高於 tf_03 的 434／629。
  - 預先預測對照：P1（tf_03 在 ×1.5 與 +50 下低於同 T 的 mean7）：不符合——tf_03 在所有變換下仍高於 mean7（×1.5 +1357／+1631；+50 +614／+629），最差是 ×0.7（+434／+683，比未變換少 294／475）；P2（blend0.5 在所有 T 下在 mean7 ±1%，未變換比 tf_03 低不到 1%）：符合（未變換反而高 125／30）；P3（w*=0.25）：不符合，w*=0.5（兩種電池）；P4（量化 |Δ| < 508、延遲無改善）：符合（-111／-79；5.1 → 5.9 ms）；P5（O2 hold-out CI 含 0）：符合（CI [-193, 60]／[-80, 162]）。

## 四、邏輯

1. 同一變換 T 內比較 tf_03、mean7、blend：輸入與真值同時變換，所以差異只反映模型對價格水準的敏感度（證據：scripts/70_robustness.py、results/70_robustness/robustness.json）
2. G2：未變換的 tf_03／mean7 重現 10_s1 與 00_headroom 的數字（最大差 0.5 美元）→ 程式正確（證據：results/70_robustness/audit_stats.json 的 G2）
3. maximin 規則：R(w,T) 的 min_T 在 w ∈ {0, 0.25, 0.5} 為 434／569／600（lossless）與 629／787／789（lossy），未變換約束（≥ tf_03 − 508）三者皆過 → w*=0.5（證據：results/70_robustness/audit_stats.json 的 minT_R、w_star、identity_constraint_ok）
4. G3：量化前後 dev MAE 差 -0.011（< 0.5）→ 量化流程正確；收益差 -111／-79 < 508 但延遲由 5.1 升到 5.9 ms → 依事先規則不用量化（證據：results/70_robustness/quant.json、results/70_robustness/audit_stats.json 的 quant）
5. hold-out：bias0.25 相對 tf_03 −41（CI [-193, 60]）／+49（CI [-80, 162]），blend0.5 +19（CI [-151, 200]）／+62（CI [-96, 238]）→ 無差異（證據：results/holdout_summary.json、results/70_robustness/holdout_wrappers.json）

## 五、尺度

- 本效應：O3 在最壞變換下相對 mean7 的保障 +600（lossless）／+789（lossy），比 tf_03 的最壞值多 166／160；O2 dev +254／+204
- 同批資料裡已知可偵測的效應：mean7–oracle 差距 4,546／4,686；tf_03 相對 mean7 +708／+1,069
- 比值：0.13（lossless，最壞變換下 blend0.5 相對 mean7 的保障 ÷ 差距）／0.17（lossy）

## 六、不能宣稱

- 不能把仿射變換下的結果說成「對真實年度轉換穩健」：只是代理壓力測試，P1 的方向還預測錯了（tf_03 比預期穩）。
- 不能把 blend0.5 未變換的 dev 數字（+125／+30）當作優於 tf_03 的證據；它是為穩健性付的保險。
- 不能在 hold-out 之後再換 w、shrink 或任何設定。
- 不能用量化後的延遲改善宣稱部署更快：延遲由 LP/MILP 主導，而且 int8 版本反而慢 0.8 ms。
- O1 的「採用」與否由 020 附錄 B 與 hold-out 的 S2 代表決定，本稽核不重複判。
