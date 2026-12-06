# 080_QUANT_COMBO 結論稽核

**稽核時間**：2026-12-07 04:05 (+0800)
**對應預先註冊**：results/080_QUANT_COMBO_PREREGISTRATION.md
**判定**：無差異

## 結論句

把五個家族「各取長處」組合起來（預測層加權、決策層平均、價差門檻、依近期表現配置、波動度制度、EWMA／日型錨點），在 dev 10 折上沒有一個組合可測地超過最強的單一成員 tl_spo（SPO+ × today_linear，lossless 90,265／lossy 80,877）：dev 最佳組合 lossless q1b:w0.00_0.25_0.75_0.00（90,299）比 tl_spo 多 34 美元（0.04%，7/10 折為正，配對 t = 1.08），lossy q6:blend_daytype_tf03（80,937）多 60 美元（0.07%，5/10 折，t = 0.49），都低於兩種種子雜訊尺（S1 全實驗尺 508；21_s2b 尺 68／112）→ 無差異。相反地，逐小時學習權重的堆疊（-3,050／-3,260）、任何大小的價差門檻（m=1 已 −168／−369，m=10 為 -9,276／-5,000）、把 S3／S4 排程納入決策層平均（-991／-1,103；-1,036／-941）、波動度制度切換（相對 tf_03 -134／-218）與 EWMA 錨點（半衰期 1 天相對 mean7 -314／-404）都明顯更差。依事先寫死的規則，每個電池各兩個組合以固定包裝進 hold-out（lossless：q1b:w0.00_0.25_0.75_0.00、q1a:eq4；lossy：q6:blend_daytype_tf03、q1a:eq4）；Q7 最終疊加退化為最佳單一變體（M* = None，門檻全負），不另算候選。是否「採用」由 hold-out 的成對比較決定。

## 一、方法

- 器材量的物理量：rollout 的總實際淨收益（美元，realized DA price × 排程，SoC 跨日承接），每個組合變體在 10 個 dev 折、兩種電池上各一次連續 rollout
- 真值／比較對象的物理量：同一個 rollout 程式算出的單一成員收益（ctrl:tlspo、ctrl:tf03、ctrl:mean7、ctrl:bias025、ctrl:blend05_m7_tf03）與 mean7–oracle 差距（美元）
- 同一種物理量嗎：是
- 若否，合法的統計量是：不適用

## 二、資料

- 樣本數：n = 76 個變體（含 7 個對照）× 10 折 × 2 種電池，成員為已存的折檢查點（每折 2 種子的 ensemble），沒有新訓練；共 282 個 dev 天（results/84_quant_combo/combo.json）
- 覆蓋度：dev 10 個區塊涵蓋 1 月到 12 月（扣除 3 個 hold-out 區塊），每個變體在每個區塊都被評過
- 分母／虛無的分布形狀：最佳組合相對 tl_spo 的逐折差（美元）：lossless [4, 0, 14, −6, −8, 0, 21, 9, −10, 9]、lossy [−1, −25, −74, 46, −12, 13, −4, 24, 59, 34]（results/84_quant_combo/audit_stats.json 的 per_battery.*.best_single_vs_tlspo）
- 退化檢查：sd = 10.0（lossless）／38.6（lossy），最大相鄰間隔 = 7.2／48.8，主群 sd = 8.36707／28.1049
- 多峰判定：否（postflight shape：最大間隔 ÷ 主群 sd = 0.87 < 臨界值 3.22，lossless；lossy 1.73 < 3.22）。組合是固定 ensemble 的確定性包裝，沒有自己的種子雜訊，尺度沿用成員實驗的尺：010 的 S1 全實驗尺 508 與 21_s2b 的 2 倍中位數 68／112（results/21_s2b/audit_stats.json）。

## 三、背景

- 這個結論必須與下列先前結果／文獻相容：
  - Bates & Granger 1969／Timmermann 2006（forecast combination puzzle：等權難被學習權重打敗）：相容——逐小時 ridge 堆疊（λ 由內層 MSE 選到 100，平均權重 [−0.07, −0.97, −0.12, 2.17]）比等權少 -2,958／-3,191；但本題連等權也沒有贏過最強成員（eq4 相對 tl_spo -93／-69），因為成員之間高度相關且強弱差距大。
  - 組員 Exp08／Exp09（跨架構 ensemble 降 MAE、Transformer ensemble 收益最高）：相容——這裡是其「跨目標」延伸，結果同樣是 Transformer 類成員主導。
  - results/060_DIAGNOSTICS_CONCLUSION_AUDIT.md（收益取決於峰值小時排序，MAE 與收益脫鉤）：相容——MSE 最佳的堆疊權重把收益拉低 3,000 以上，是同一個機制的再一次證據；決策層平均（dec_s1s2）與預測層等權（eq2）差 -99／-142（雜訊內）。
  - results/020_S2_DFL_CONCLUSION_AUDIT.md（lossy 的 η 門檻效應，代理電池一致 +1,245）：矛盾——預先預測 P3 認為顯式價差門檻會幫 lossy，實際 m=1 就 −369（tl_spo）／−513（tf_03），且 throughput 隨 m 單調下降（8.96 → 7.58 → 6.74 → 5.34 → 4.92 MWh/日）。處理：LP/MILP 已把 η 算進目標，門檻只會砍掉小價差但仍有利的循環；預測誤差不是對稱的交易成本。寫成「門檻效應要在訓練目標裡處理（DFL），不能事後加帶」。
  - results/050_S5_MPC_ONLINE_CONCLUSION_AUDIT.md（bias0.25 +254／+204 無差異）：相容——bias 成員在 lossless 最佳格點權重為 0、在 lossy 次佳格點 0.75，依近期表現配置（Q4）也沒有超過固定 blend 超過雜訊尺（123／159）。
  - results/070_FURTHER_OPTIMIZATION_PREREGISTRATION.md（blend w*=0.5 以固定包裝進 hold-out）：相容——blend05 相對 tf_03 +126／+31，仍低於 tl_spo；日型錨點替代 mean7 的 blend 在 lossy 多 343（lossless 144）。
  - 量化交易文獻（Grinold & Kahn 的 alpha 組合；Moskowitz et al. 2012 的波動度調倉）：待定／本題不適用——單一資產、無跨資產分散；波動度制度切換相對 tl_spo -400／-456，方向為負。
  - 預先預測對照：P1 ✓（等權 ≈ 最佳單一成分，差 < 508；學習權重不優於等權）、P2 ✓（決策層 ≈ 預測層；納入 S3／S4 更差）、P3 ✗（門檻沒有幫 lossy，兩種電池最佳 m 都是 0）、P4 ✓（不確定度調倉更差）、P5 ✓（依近期表現配置與固定 blend 差 < 508）、P6 ✓（波動度切換無差異，方向為負）、P7 ✗／✓（EWMA 錨點沒有比 mean7 好；當 blend 成員的增益 < 508）、P8 ✓（Q7 相對最佳單一成分 +0.04%／+0.07%，在 0–1% 內但實質為零）。

## 四、邏輯

1. 所有變體用同一套折、同一個 rollout、同一個 LP/MILP，成員檢查點固定不重訓 → 收益差只來自組合層本身（證據：bess/combo.py、scripts/84_quant_combo.py、results/84_quant_combo/combo.json）
2. 閘門全過：G2 對照重現 mean7／tf_03／tl_spo 的已稽核數字（最大差 0.21 美元）、G3 門檻 m=0 與 LP/MILP 完全相同（差 0.0）、G3b 門檻越大 throughput 越低；另與 51_s5_online 的 bias0.25 與 70_robustness 的 identity|blend0.5 完全相同（差 0.00），所以重建過去日的路徑與求解器都對（證據：results/84_quant_combo/gates.json、results/51_s5_online/online.json、results/70_robustness/robustness.json、results/84_quant_combo/combo.json）
3. 最佳組合相對最強成員 +34／+60，7/10 與 5/10 折為正，配對 t 1.08／0.49，低於 508 也低於 68／112 → 無差異（證據：results/84_quant_combo/audit_stats.json）
4. 堆疊的權重由內層 MSE 選出（λ=100），平均權重把 2 倍以上放在 bias 成員、tf_03 為負 → 預測層 MSE 最佳解與收益脫鉤，與 060 一致（證據：results/84_quant_combo/audit_stats.json、results/060_DIAGNOSTICS_CONCLUSION_AUDIT.md）
5. 價差門檻在兩個基底、兩種電池、所有 m 與 k 下都降低收益，throughput 單調下降 → 門檻移除的是有利交易，不是誤差（證據：results/84_quant_combo/audit_stats.json 的 predictions.P3／P4 與 diagnostics.throughput_mwh_per_day）
6. 決策層平均：S1+S2b ≈ 預測層等權（差 -99／-142），加入 S3／S4／S5 分別 -991／-1,036／-210（lossless）→ 弱策略稀釋強策略（證據：results/84_quant_combo/audit_stats.json）
7. hold-out 候選依預先寫死的規則（每電池：Q1–Q6 dev 最高者、Q7、q1a:eq4；重複者只留一個）：lossless q1b:w0.00_0.25_0.75_0.00（90,299）與 q1a:eq4（90,173）；lossy q6:blend_daytype_tf03（80,937）與 q1a:eq4（80,808）；Q7 與最佳單一變體相同故不另列（證據：results/84_quant_combo/selection.json、results/080_QUANT_COMBO_PREREGISTRATION.md）

## 五、尺度

- 本效應：(a) 宣稱的主結果是「無差異」：最佳組合相對 tl_spo +34 美元（lossless，0.04%）／+60 美元（lossy，0.07%），為 mean7–oracle 差距的 0.7%／1.3%；(b) 可偵測到的效應都是負向：堆疊 -3,050／-3,260，m=10 門檻 -9,276／-5,000
- 同批資料裡已知可偵測的效應：mean7–oracle 差距 4,546（lossless）／4,686（lossy）；tl_spo 相對 tf_03 +366／+314（results/84_quant_combo/audit_stats.json）
- 比值：0.67（lossless，堆疊的負向效應 ÷ 差距）／0.70（lossy，方向為負）；主結果的正向差距只佔差距的 0.007／0.013，低於雜訊尺

## 六、不能宣稱

- 不能把 dev 上挑出的最佳組合（q1b:w0.00_0.25_0.75_0.00、q6:blend_daytype_tf03）當作表現估計：77 個變體中挑最佳，+34／+60 在雜訊內；只有 hold-out 的成對差可以說話。
- 不能說「量化交易式組合對電池套利無用」的一般結論：本題單一節點、日前市場、固定容量，成員高度相關且強弱分明；多資產分散的前提不成立。
- 不能解讀 Q1 的權重或 Q3 的美元門檻為「校準過的」量：tl_spo 的 MAE 為 13.8（lossless 版）對 tf_03 的 6.8，它的輸出不是校準的價格，權重與門檻的數值在成員之間不可比。
- 不能把 Q4 的反事實收益（s0=0、短視、重建日只有 7−j 天歷史）當實際收益；重建日的「mean7」是 7−j 欄的平均。
- 與預先註冊的偏差要照實記：(i) 門檻用充放分離的 LP/MILP 實作（精確），不是註冊的格點 DP；(ii) G0（預測器與狀態無關）與 G3b（門檻降 throughput）兩個實作檢查在註冊 commit 之後加入，兩者都不涉及挑選；(iii) 變體的 counts 診斷因批次 MAE 計算會重複一次，audit_stats 已除以 2；(iv) 85 的 hold-out 身分對照在註冊後加入。
- 不能在 hold-out 之後再改任何權重、門檻、成員。

## 附錄 A（2026-12-07 05:02 追加）：hold-out 結果與最終判定

預先註冊寫「判準以 hold-out 的 CI 為準；dev 只決定入選」。hold-out 84 天（3 個 28 天區塊）、成員為在全部 dev 282 天重訓的 3 種子 ensemble、組合以 dev 選定的固定包裝重建（scripts/85_holdout_combo.py，身分對照全過）：
  - lossless／combo_best_single_lossless/ens：hold-out 31,274（oracle 的 95.8%；dev 90299）；相對最強成分 s2b_tl_spo_a0/ens −373（95% CI [-1114, 2]）→ 無差異；相對 tf_03 +37（CI [-3, 57]）；相對 mean7 −401（CI [-1450, 132]）（本身即 D）
  - lossless／combo_eq4_lossless/ens：hold-out 31,272（oracle 的 95.8%；dev 90173）；相對最強成分 mean7 −403（95% CI [-1415, 105]）→ 無差異；相對 tf_03 +35（CI [-109, 174]）；相對 mean7 −403（CI [-1433, 104]）；相對 D −2（CI [-127, 148]）
  - lossy／combo_best_single_lossy/ens：hold-out 28,735（oracle 的 95.9%；dev 80937）；相對最強成分 s1_tf_03/ens +123（95% CI [-7, 261]）→ 無差異；相對 tf_03 +123（CI [-18, 258]）；相對 mean7 −272（CI [-1187, 211]）（本身即 D）
  - lossy／combo_eq4_lossy/ens：hold-out 28,703（oracle 的 95.8%；dev 80808）；相對最強成分 mean7 −303（95% CI [-1209, 177]）→ 無差異；相對 tf_03 +92（CI [-28, 234]）；相對 mean7 −303（CI [-1204, 179]）；相對 D −32（CI [-131, 119]）
- 000 附錄 C 的最終挑選：lossless D = combo_best_single_lossless/ens → 提交 combo_best_single_lossless/ens（step 5: D stands (no candidate significantly better; direction vs tf_03 ok)）；lossy D = combo_best_single_lossy/ens → 提交 combo_best_single_lossy/ens（step 5: D stands (no candidate significantly better; direction vs tf_03 ok)）。
- **hold-out 判定（組合 vs 自己最強的單一成分）：無差異**。數字來源：results/holdout_summary.json、results/84_quant_combo/holdout_combos.json。
- 偏離紀錄：81 的「組合成分」判定在 hold-out 數字出現後修正過一次（權重為 0 的成員不再算成分）；只影響 lossless 組合的「最強成分」欄位（由 mean7 改為 s2b_tl_spo_a0），挑選規則、D、其他區間都不變（bootstrap 流消耗相同，重跑前後 pick 相同，scripts/81_holdout_analysis.py）。
- 補充：lossless 的最強單一成分 s2b_tl_spo_a0 單獨在 hold-out 比提交的組合多 373（CI [−2, 1,120]），差 2 美元就會觸發附錄 C 第 3 步換成它；500 個 bootstrap 種子重算 0% 會換（results/81b_pick_sensitivity.json）。規則照跑，但這條要在報告裡講。
