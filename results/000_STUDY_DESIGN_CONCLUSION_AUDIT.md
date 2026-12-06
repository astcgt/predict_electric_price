# 000_STUDY_DESIGN 結論稽核（全研究最終稽核）

**稽核時間**：2026-12-07 05:02 (+0800)
**對應預先註冊**：results/000_STUDY_DESIGN_PREREGISTRATION.md
**判定**：無差異

## 結論句

五個策略家族（S1 PTO、S2 DFL、S3 直接策略、S4 擴散情境、S5 多日 MPC＋線上調整）加上 070 的三個再優化點與 080 的量化式組合，在同一套尺上比完：dev 10 折選出每個家族的代表，一次性放到 84 天 hold-out（3 個 28 天區塊、在全部 dev 天重訓的 3 種子 ensemble）。依 000 附錄 C 事先寫死的規則，lossless 提交 combo_best_single_lossless/ens（hold-out 31,274，oracle 的 95.8%，相對 mean7 地板 −401，-1.27%，95% CI [-1450, 132]；相對 tf_03 +37，CI [-3, 57]），lossy 提交 combo_best_single_lossy/ens（28,735，95.9%，相對 mean7 −272，-0.94%，CI [-1187, 211]；相對 tf_03 +123，CI [-18, 258]）。依 000 的判準（CI 不含 0 且 ≥ 2% 才「採用」），相對 mean7 的判定為 無差異（lossless）／無差異（lossy）：顯著低於 mean7（CI 整個 < 0）的只有 s4_diff_resid_mean7_h2_cvar/ens -3.41%、s4_diff_resid_mean7_h2_median/ens -3.41%（lossless）與 s1_ridge_resid_h2_a10000/ens -0.34%、s3_pol_lossy_mlp256_h1_w7/ens -2.35%、s4_diff_resid_mean7_h2_cvar/ens -1.91%、s4_diff_resid_mean7_h2_median/ens -1.91%（lossy），其餘候選與 mean7 的差距都在 ±2.0% 以內且 CI 含 0；mean7 本身已是 oracle 的 97.0%／96.8%。四個閘門在它們該檢查的地方都過（G1 全部可行、G2 DP 對 LP 差 1e-13 美元、G3 oracle ≥ 每個策略、G4 在 dev 282 天上組員參考模型高於「昨天電價餵 LP」+2,044（2.34%）／+2,065（2.64%））；但在 hold-out 84 天上，組員參考模型相對「昨天電價餵 LP」只有 −201／+65（lossless 方向相反），「昨天電價餵 LP」本身 31,411／28,571：hold-out 這三段的持續性基準特別強，84 天分不出學習型模型與單純持續性之間 1% 以內的差距。

## 一、方法

- 器材量的物理量：hold-out 84 天連續 rollout 的總實際淨收益（美元），SoC 跨日承接、起始滿電、區塊最後一天 days_remaining=0
- 真值／比較對象的物理量：同一個 rollout 程式在同 84 天算出的 mean7 地板、tf_03 參考、完美預知 oracle 的總實際淨收益（美元）；跨策略比較用每日收益的配對差（moving-block bootstrap，區塊 7 天、2000 次）
- 同一種物理量嗎：是
- 若否，合法的統計量是：不適用

## 二、資料

- 樣本數：n = 25 個 hold-out 候選（ensemble 層級，含 mean7）× 84 天 × 2 種電池；dev 階段共 219 組完整 10 折設定（results/aggregate_dev.csv）
- 覆蓋度：hold-out 區塊 3、7、11（3 月 25 日–4 月 21 日、7 月 15 日–8 月 11 日、11 月 4 日–12 月 1 日）；dev 涵蓋其餘 10 個區塊
- 分母／虛無的分布形狀：**非統計結論**的部分（閘門）沒有分母；主結論的分母是 84 天每日收益的配對差，右偏，用 moving-block bootstrap 而非常態近似（results/holdout_summary.json 的 ci_lo／ci_hi）
- 退化檢查：sd = 317.3（lossless，25 個 ensemble 層級候選相對 mean7 的 hold-out 差）／230.7（lossy），最大相鄰間隔 = 448.8／129.2，主群 sd = 234.181／216.548；這些 sd 只用來看候選分布有沒有退化，不當成任何效應的尺度（效應尺度是 bootstrap 95% 區間與 000 的 2% 規則）
- 多峰判定：是（lossless：最大間隔 ÷ 主群 sd = 1.916，臨界值 1.793）／否（lossy：0.5966，臨界值 1.793），用 postflight shape 算；若為「是」，分開的那一群是 S4 擴散情境（兩種電池都顯著低於 mean7），結論句不受影響，因為主結論是配對差而不是候選分布

## 三、背景

- 這個結論必須與下列先前結果／文獻相容：
  - Final_Project_2026.pdf §4（三種架構）：相容——PTO 準確度導向（S1）、PTO 收益導向（S2）、直接策略（S3）都做了。排序：dev 上 S2 ≥ S1 > S3；hold-out 上 S1 最佳 31,719／29,052 與 S2 31,646／28,701 分不出（差距在 CI 內），S3 31,422／28,324 相對 tf_03 的 CI 為 [-21, 492]（lossless，含 0）／[-547, -82]（lossy，顯著較低）。
  - Donti et al. 2017／Elmachtoub & Grigas 2022（決策導向訓練幫助有限但為正）：相容——S2b 相對 tf_03 hold-out +409（1.31%，CI [10, 1152]）／+89（0.31%，CI [35, 160]）。
  - 組員 Exp05（1 天歷史優於 7 天）：相容——dev 上 hist 2 的 tf_03 系列最好，7 天歷史只以 mean7 統計量進入（010 稽核）。
  - 組員 Exp09（Transformer ensemble 收益最高、3–4 種子飽和）：部分相容——dev 上 ensemble 最高（010 稽核）；hold-out 上只有 3/10（lossless）／4/10（lossy）個模型的 3 種子 ensemble 高於自己最好的單一種子，ensemble 的增益在 hold-out 上在雜訊內。
  - 組員 README（48h rolling 沒有穩定優於 24h PTO）：相容——S5 horizon-2 相對 tf_03 hold-out +4／−12，而短視損失上界（全區段 oracle − 24h oracle）只有 226／126（0.7%／0.42%）。
  - 收益對排程線性（風險中立單日只需條件期望）：相容——S4 相對 mean7 −1,081（CI [-1958, -536]）／−554（CI [-1216, -139]），沒有測到分布資訊的價值。
  - 預先預測對照：P1（調過的 S1 明顯高於「昨天電價餵 LP」；ridge 與 Transformer 相差 ±5% 內）：S1 相對昨天 LP 0.98%／1.68%，ridge 相對 S1 -0.36%／-0.5% → 部分符合（方向對，但幅度 < 2%，不算「明顯」；ridge ±5% 內符合）；P2（S2 相對同架構 S1 改善 0–5%，lossy ≥ lossless）：1.31%／0.31% → 部分符合（幅度 0–5% 符合；「lossy ≥ lossless」不符合）；P3（S5 增益 ≤ 短視損失上界、< 3%）：0.01%／-0.04% → 符合（增益不存在）；P4（S4 lossless 無差異、lossy 最多小幅增益）：S4 相對 mean7 CI [-1958, -536]／[-1216, -139] → 不符合（兩種電池都顯著低於 mean7，不是無差異）；P5（S3 相當或略低、種子變異大）：S3 相對 tf_03 0.59%（CI [-21, 492]）／-1.01%（CI [-547, -82]），種子全距 354／123 對 tf_03 的 27／29 → 符合（lossless 相當、lossy 顯著較低；種子變異較大）；P6（線上重校正 hold-out 小幅正向 < 5%）：bias0.25 相對 tf_03 −41（-0.13%，CI [-193, 60]）／+49（0.17%，CI [-80, 162]） → 不符合（lossless 方向相反；lossy 正向但 CI 含 0）；P7（ensemble 高於任一單一模型）：種子 ensemble 高於最佳單一種子 3/10／4/10，跨策略組合見 080 附錄 A（無差異） → 不符合（多數模型的 ensemble 不高於自己最好的種子）。

## 四、邏輯

1. 所有候選同一套折、同一個 rollout、同一個 LP/MILP、同一套 hold-out 區塊；只有「怎麼得到排程」不同 → 收益差只來自方法（證據：bess/evaluator.py、bess/cv.py、results/80_holdout/configs/winners.json）
2. 閘門：G1 全部可行、G2 DP 對 LP 最大差 1.1e-13 美元（results/00_headroom/headroom.json 的 gates）、G3 oracle ≥ 每個候選（lossless True／lossy True）、G4 在 dev 上組員參考相對昨天 LP +2,044（2.34%）／+2,065（2.64%）→ 尺在 dev 上有效；同一個尺在 hold-out 上組員參考相對昨天 LP 只有 −201（-0.64%）／+65（0.23%），所以 hold-out 只能分辨 ≥ 2% 的差距，這正是 000 第 40 行 2% 規則的用意（證據：results/00_headroom/headroom.json、results/aggregate_dev.csv、results/final_summary_stats.json）
3. hold-out 一次性：dev 選代表、000 附錄 C 的規則在任何 hold-out 數字出現前 commit、81 只執行規則 → 沒有在 hold-out 上調參；規則的第 3 步對 bootstrap 種子的敏感度：500 個種子裡 0%（lossless）／0%（lossy）會換掉 D → 挑選結果不依賴種子（證據：results/000_STUDY_DESIGN_PREREGISTRATION.md 附錄 C、scripts/81_holdout_analysis.py、results/holdout_summary.json 的 pick、results/81b_pick_sensitivity.json）
3b. 提交的套件與 hold-out 數字是同一個程式：用 hold-out 訓練的成員打包後，經官方進入點重放三個 hold-out 區塊，兩種電池六個區塊總收益與 85 的紀錄相差 0.0000 美元；全資料重訓成員的套件通過 verify（可行、每天 ≤ 0.13 s）（證據：results/88_e2e_check.json、scripts/verify_submission.py）
4. 最終提交相對 mean7 −401（CI [-1450, 132]）／−272（CI [-1187, 211]），相對 tf_03 +37（CI [-3, 57]）／+123（CI [-18, 258]）→ 依 2% 規則判 無差異／無差異（證據：results/holdout_summary.json、results/final_summary_stats.json）
5. 家族排序（hold-out ensemble 層級）：lossless s2b_tl_spo_a0_bias025_online/ens 31,774, s2b_tl_spo_a0_blend05/ens 31,754, s1c_s1c_09_blend05/ens 31,722, s1c_s1c_09/ens 31,719, s1c_s1c_09_bias025_online/ens 31,701；lossy s2b_tl_spo_a0_bias025_online/ens 29,133, s2b_tl_spo_a0_blend05/ens 29,116, s1c_s1c_09_bias025_online/ens 29,113, s1c_s1c_09_blend05/ens 29,089, s1c_s1c_09/ens 29,052 → 排除顯著更差的 S4／S3 之後，其餘候選的全距 732／594 美元與 mean7–oracle 差距 970／964 同量級，而每個配對差的 CI 都含 0 → hold-out 上無法在學習型方法之間排序（證據：results/final_summary_stats.json 的 ranking_ens、rest_range、gap_mean7_oracle）

## 五、尺度

- 本效應：最終提交相對 mean7 −401 美元（lossless，-1.27%）／−272 美元（lossy，-0.94%）
- 同批資料裡已知可偵測的效應：hold-out 上 mean7 與 oracle 的差距 970（lossless）／964（lossy）；mean7 相對「昨天電價餵 LP」+264／+436
- 比值：-0.41（lossless，相對 mean7 的增益 ÷ mean7–oracle 差距）／-0.28（lossy）

## 六、不能宣稱

- 不能說「hold-out 結果等於老師隱藏測試集的表現」：隱藏集可能是不同年度；070 的仿射壓力測試只是代理。
- 不能用 MAE 的高低宣稱策略收益的高低（060 稽核：MAE 與收益脫鉤；tl_spo 的 MAE 是 tf_03 的 2 倍卻收益更高）。
- 不能把 dev CV 的數字當成最終比較；最終比較只用 hold-out，而 hold-out 只有 84 天，CI 寬度約 ±1–2%。
- 不能宣稱「某策略在所有市況下較好」；只能說在 2024 這三段 hold-out 期間。
- 不能說「S4 的分布資訊沒有價值」——只能說在風險中立、單日決策、本資料上沒測到。
- 不能說「學習型模型在 hold-out 上優於持續性基準」：「昨天電價餵 LP」在 hold-out 為 31,411／28,571，lossless 高於 tf_03 與組員參考模型，lossy 低 65；只有 dev 282 天（+2,044／+2,065）支持這句話。
- 不能說最終提交「顯著優於 mean7」：相對 mean7 的 CI [-1450, 132]／[-1187, 211]，幅度 -1.27%／-0.94%，低於 000 的 2% 門檻。
