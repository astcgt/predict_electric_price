# 090_TOWARD_99 結論稽核

**稽核時間**：2026-12-07 06:21 (+0800)（範本產生）；填寫 2026-12-07 09:50–10:00，hold-out 第二次看與提交重建完成後定稿
**對應預先註冊**：results/090_TOWARD_99_PREREGISTRATION.md
**判定**：不採用（99% 目標：兩種電池都沒達到）；多路預測混合相對 tf_03 在 hold-out 第二次看：lossy 採用（+2.09%，CI 不含 0）、lossless 無差異（+1.88%，CI 不含 0 但未達 2%）；相對 mean7 兩者無差異（+0.47％／+0.70%）

## 結論句

1. 第二階段三輪（R1 127 組、R2 413 組、R3 3,226 組候選）之後，巢狀 dev 總收益 lossless 90,292（oracle 的 96.35%）、lossy 81,174（96.47%），比現任 tl_spo 的原始 dev 90,251／80,851 多 +41／+323；「99% of oracle」（92,780／83,305）兩種電池都**沒有達到**，還差 2,488／2,130 美元（2.65／2.53% oracle）；依停止規則（三輪用完，約 4 小時，有效輪次 [否, 是, 是]）停止。
2. 99% 對 lossless 在「每日排程＋完美日前預測」下**數學上達不到**（上限 98.77%，剩下 1.2% 是跨日耦合）；對 lossy 需要把預測誤差砍到現在的 4%（k* = 0.04）；要再多拿 2 個百分點（到 98%），誤差要砍一半（k*98 = 0.41–0.53）。
3. 唯一達到雜訊尺 Y_round 的改動是 3–5 路預測加權混合（DFL 模型 × 另一目標的模型 × 同日型 7 天平均錨點）：原始 dev 相對 tl_spo +172（lossless）／+390（lossy），巢狀後 +41／+323；超參數隨機搜尋（96 組）、輸入通道／日曆 embedding／RevIN／patch、MoE、排序／對比損失、PPO 強化學習、2D CNN／GASF 影像 CNN／TCN、閘門式 MoE、收益堆疊、仿射重校正、SAA、CMA-ES 調整層都沒有超過 tl_spo 的 Y_round。沒有「程式層面的 overfit」（巢狀選擇無贏者詛咒、樣本內外日均差 ≤ 0.21%），但有年份內的分布依賴（前向鏈折下相對 mean7 的增益縮水 47–141%）。
4. hold-out 第二次看（84 天、3 種子、每電池 4 個新進入者＋現任提交＋tf_03 參考；results/91_holdout2/holdout2.json）：四個新進入者都高於 tf_03 約 +580～+620（1.9–2.1%），成對 block-bootstrap CI 不含 0；挑中者高於第一階段的提交 +551（lossless，CI [+38, +1,571]）／+475（lossy，CI [−7, +1,415]，含 0；results/91_holdout2/pick_vs_incumbent.json）；相對 mean7 +149 [−11, +303]（lossless）／+203 [+54, +352]（lossy）。按 000 規則（CI 不含 0 且 ≥ 2%）：lossy 採用（+598，+2.09%）、lossless 無差異（+587，+1.88%）。挑選（000 附錄 C）：lossless 留 D = cbest+ebest+daytype 0.375/0.5/0.125（31,825，97.49% oracle）；lossy 換成 tlspo+cbest+ebest+daytype 0.125/0.25/0.375/0.25（29,210，97.46%；對 D 的 CI [+2, +51]）。提交已按規則重建（results/final_build2.json）：乾淨環境驗證通過（每日 CPU 最大 0.12／0.03 s），打包路徑重放三個 hold-out 區塊與 holdout2.json 相差 0.0000 美元（results/94_e2e_check2.json）。

## 一、方法

- 器材量的物理量：美元——每個 dev 折（28 天）用候選的日前預測做每日 LP（lossless）／MILP（lossy）排程、以實際日前價格結算的總收益；10 折相加。巢狀分數 = 每折用其他 9 折的 seed-mean 在候選池裡選設定、取該設定在這一折的收益，10 折相加。
- 真值／比較對象的物理量：美元——同一套 282 天、同一個電池模型、同一個 rollout 下，現任 tl_spo（lossless tl_spo_a0、lossy tl_spo_a0.5）的 10 折 seed-mean 總收益；oracle = 同一些天的完美預知全程 LP／MILP 總收益（results/00_headroom/headroom.json）。
- 同一種物理量嗎：是（同一批天、同一個排程器、同一個結算價格、同一個電池；差值直接以美元比較，% 以 dev oracle 為分母）。
- 若否，合法的統計量是：（不適用）

## 二、資料

- 樣本數：n = 10 個 dev 折（282 天，13 個 28 天區塊中的 10 塊）；每候選 2 個種子（top-8 超參數設定 3 個）；候選池 R1 127、R2 413、R3 3,226 組；hold-out 第二次看 84 天（3 塊）、3 種子 ensemble。
- 覆蓋度：2024 年全年 366 天切成 13 塊；dev 10 塊涵蓋各季（results/00_headroom/split.json）；hold-out 3 塊 {3, 7, 11}。所有候選只在 dev 上訓練與選擇；hold-out 只在最後看一次。
- 分母／虛無的分布形狀：逐折「最佳組合 − 現任」差值（seed-mean，美元）：results/90r3_refine/best_vs_incumbent_per_fold.json——lossless [15.8, −11.3, −10.4, −5.4, 22.4, 4.4, 31.5, 53.1, 68.7, 3.5]（和 +172；10 折中 7 折為正），lossy [49.2, 17.8, −12.3, 94.5, 73.1, 19.8, 26.2, 40.4, 47.8, 33.2]（和 +390；9 折為正）。雜訊尺 Y_round = max(100, 2×|seed0−seed1| 中位數) = 176.8／170.8（R1）、100／100（R2、R3；組合把種子雜訊平均掉，中位數 19–45）。
- 退化檢查：lossless sd = 27.1，最大相鄰間隔 = 21.6，主群 sd = 15.68；lossy sd = 29.95，最大相鄰間隔 = 30.1，主群 sd = 25.38
- 多峰判定：否（postflight shape，數字存 results/90r3_refine/shape_check.json：lossless 最大間隔 ÷ 主群 sd = 1.38 < 臨界值 3.22；lossy 1.19 < 3.22；n = 10 的檢定力界限：兩群相距 < 約 4 個主群 sd 時判否不等於確定單峰）

## 三、背景

- 這個結論必須與下列先前結果／文獻相容：
  - results/000_STUDY_DESIGN_CONCLUSION_AUDIT.md：相容，hold-out 84 天分不出 1% 的差距，所以本輪 99% 的主計分改用巢狀 dev，hold-out 只再看一次。
  - results/020_S2_DFL_CONCLUSION_AUDIT.md：相容，DFL（tl_spo）仍是最強單一模型；本輪 96 組超參數、新損失、新輸入都沒有超過它的雜訊尺。
  - results/070_FURTHER_OPTIMIZATION_CONCLUSION_AUDIT.md：相容，O2 線上偏差修正無差異；本輪的 G3 仿射重校正與 F3 CMA-ES 調整層同樣無差異或更差。
  - results/080_QUANT_COMBO_CONCLUSION_AUDIT.md：相容，第一階段的 2 路組合在 dev 上只比 tl_spo 多 34～175；本輪 3–5 路混合多 172／390（R3 原始），同一量級、同方向，差別在於加入了不同目標（MSE／Fourier）的模型與同日型錨點。
  - results/90b_ceiling/ceiling.json：相容，完美日前預測的上限 98.77／99.02%，所以「99% 達不到」與本輪 96.35／96.47% 不矛盾。
  - results/90a_generalization/generalization.json：相容，前向鏈折的縮水與 hold-out 第一次看（Exp20：提交方法相對 mean7 −401／−272）方向一致。
  - PyEPO（Tang & Khalil 2022）與 epftoolbox（Lago et al. 2021）：待定，文獻的 NCE／LTR 損失在本資料上發散或更差（G2），與文獻在較大資料集上的正面結果不同；本輪只能說「282 天訓練集下沒有重現」。

## 四、邏輯

1. 巢狀 dev 總收益（每折在其他 9 折選、本折計分）≥ 0.99 × dev oracle 才算達到 99% → lossless 90,292 < 92,780、lossy 81,174 < 83,305 → 沒有達到（證據：results/90_rounds.json 的 rounds.R3.batteries.*.reached_99、distance_to_99）
2. 殘差縮放曲線 price_hat(k) = 真值 + k·(OOF 預測 − 真值) 在 k = 0 就是完美日前預測 → lossless 98.77% < 99% → lossless 99% 在每日排程下達不到；lossy k* = 0.04（證據：results/90b_ceiling/ceiling.json 的 B1.*.curve 與 kstar）
3. 候選「有效」= 巢狀({現任, 候選}) − 現任原始 ≥ Y_round；R1 0 組有效、R2 10／160 組、R3 72／2,029 組（高度相關的格點）；輪池增益 −95／−34、+120／+350、+17／+6 → 只有多路混合是真訊號，R3 的細化在雜訊內（證據：results/90_rounds.json 的 rounds.*.batteries.*.round_pool_gain、n_effective、picks_after_round）
4. 重現閘門：新程式對舊設定的預測逐值差 0、收益差 0（10 折）→ 新舊數字可比（證據：results/90_repro_gate.json）；組合框架控制列 12 格有 11 格逐折完全一致、1 格 +3.02 美元為 GPU／CPU 捨入翻轉一個 MILP 決策（證據：results/90h_combo/table.json 的 gates.ctrl_repro、results/90h_combo/ctrl_repro_note.json）
5. overfit 檢查：巢狀選擇 195 組設定 = 原始 dev 最佳（贏者詛咒 0）、樣本內 vs 樣本外日均 +0.11～0.21%（mean7 對照恰為 0）、前向鏈折縮水 47–141% → 沒有程式層面 overfit、有年份內分布依賴（證據：results/90a_generalization/generalization.json 的 A2ii、A3；results/90a_forward/*/summary.json）
6. hold-out 第二次看：000 附錄 C 規則（D = 進入者中 dev 總收益最高者；只有成對 block-bootstrap CI 整個 > 0 才換；方向檢查對 tf_03）→ lossless D 留下（步驟 5）、lossy 換成對 D 的 CI 整個 > 0 的進入者（步驟 3）；對 tf_03 的判定 lossy 採用、lossless 無差異（證據：results/91_holdout2/holdout2.json 的 batteries.*.pick、rule、rows[].vs_tf03；進入者 results/91_holdout2/entrants.json）
7. 提交重建：全資料重訓的成員＋凍結的組合規格 → 套件；乾淨環境驗證與 e2e 重放都通過 → 提交的就是實驗量到的方法（證據：results/final_build2.json、results/94_e2e_check2.json）；全資料檢查點逐種子的樣本內收益差 ≤ 78 美元，沒有發散的種子（證據：results/90_full/per_seed_check.json）
8. 提交組合的仿射壓力測試（A5 重做）：×0.7／×1.5／+20／+50 下相對 mean7 的增益都為正，最壞 +850（lossless，×0.7）／+383（lossy，+50）；identity 對照與 90r3 表相差 < 0.01 → 新組合對價格水準的穩健性不比第一階段差（證據：results/90a_generalization/a5_shipped.json）；前向鏈折沒有對新成員重跑

## 五、尺度

- 本效應（壓力測試）：新組合相對 mean7 的增益在四種仿射變換下最低 +850／+383（identity +1,293／+1,784）。
- 本效應：三輪總共把巢狀 dev 分數推進 +41（lossless，0.04% oracle）／+323（lossy，0.38% oracle）；最佳單一候選相對 tl_spo 原始 +172／+390（0.18／0.46% oracle）；hold-out 第二次看相對 tf_03 +587／+598（1.88／2.09%）、相對 mean7 +149／+203（0.47／0.70%）。
- 同批資料裡已知可偵測的效應：dev 10 折上 tl_spo 相對 mean7 +1,080／+1,391（1.2／1.7% oracle，Exp15）；DFL 相對 MSE 同架構 +372／+322（Exp15）；雜訊尺 Y_round 100–177。
- 比值：0.16／0.28（本效應 ÷ 已知效應：最佳候選相對 tl_spo 的 +172／+390 除以 tl_spo 相對 mean7 的 +1,080／+1,391）；本效應是 Y_round 的 1.7／3.9 倍；離 99% 的差距（2,488／2,130）是本效應的 14／5.5 倍。

## 六、不能宣稱

- 不能說「達到 99%」或「接近 99%」：巢狀分數 96.35／96.47%，差 2.5–2.7 個百分點，而且 lossless 的每日排程上限只有 98.77%。
- 不能把巢狀 dev 分數當 hold-out 或隱藏測試集的表現估計；hold-out 第二次看的 CI 帶有第二次看的選擇偏差。
- 不能說「RL 不適用」「CNN 不適用」「MoE 不適用」：只能說本輪的設定與預算（282 天訓練、2–3 種子、固定超參數空間）下沒有超過 tl_spo 的雜訊尺。
- 不能用 MAE 說收益（B4：tl_spo 的 MAE 是 tf_03 的兩倍但收益更高）。
- 不能說新提交「顯著優於第一階段的提交」在兩種電池都成立：lossy 的成對 CI [−7, +1,415] 含 0。
- 不能把 hold-out 第二次看的 +2% 當無偏估計（進入者由巢狀 dev 挑出、四個進入者高度相關、優勢集中在少數尖峰日）；不能說多路混合「在未知測試集上會多賺 0.4%」：前向鏈折顯示學習型模型相對 mean7 的增益按時間順序會縮水一半以上；對另一年的資料，期望增益應視為 0～+1%。
- 不能說 R3 的 72／2,029 組「有效」代表 72／2,029 個獨立發現：它們是同幾個成員集合上高度相關的權重格點，輪池增益只有 +17／+6。
