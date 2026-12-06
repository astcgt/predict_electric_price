# 020_S2_DFL 結論稽核

**稽核時間**：2026-12-07 02:06 (+0800)
**對應預先註冊**：results/020_S2_DFL_PREREGISTRATION.md
**判定**：採用

## 結論句

在 dev 10 折 CV（282 天連續 rollout）上，把預測器參數化為「mean7 + 修正」（target_mode=resid_mean7、輸出層零初始化，訓練起點與 mean7 的預測相差 < 1.9e-6 美元/MWh）再用決策導向損失訓練，同一個 MLP(256×2) 的收益從 MSE 訓練的 86,574／76,754 美元升到 PFYL 訓練的 89,318 美元（lossless，+2,744，+3.2%）與 80,260 美元（lossy，+3,506，+4.6%）：決策導向損失對同參數化模型的增益遠大於 2 倍種子雜訊尺（158／154）。
相對 mean7 地板（89,171／79,460）：lossless 最佳 pfyl_mlp_h1_e300 +147 美元（+0.16%，10 折中 6 折為正）小於 2 倍種子雜訊尺 158，判「無差異」；lossy 最佳 pfyl_mlp_h1_eta95（代理電池 η=0.95）+801 美元（+1.01%，10 折全部為正，為種子雜訊尺 77 的 10.4 倍），判「採用」。
PFYL 與 SPO+ 優於 entropic soft-DP（soft-DP 最佳 88,505／77,872，低於 mean7）；混合 MSE（alpha=0.5）沒有帶來預期的穩定性反而降低收益 688／647 美元；代理電池與真實電池一致時 lossy 多賺 1,245 美元（PFYL）／595 美元（SPO+）。DFL 的 MAE 為 MSE 模型的 1.9–5.1 倍，確認「決策更好 ≠ 預測更準」。S2 的 lossy 代表設定 pfyl_mlp_h1_eta95 進入 hold-out 比較，但在 dev 上仍低於 010 的 tf_03（lossless 低 561、lossy 低 269 美元）。

## 一、方法

- 器材量的物理量：rollout 的總實際淨收益（美元，realized DA price × 排程，SoC 跨日承接）
- 真值／比較對象的物理量：同一個 rollout 程式算出的 mean7 地板、完美預知 oracle、同參數化 MSE 模型的總實際淨收益（美元）
- 同一種物理量嗎：是
- 若否，合法的統計量是：不適用

## 二、資料

- 樣本數：n = 26 組設定 × 10 折 × 2 種子（520 次訓練；其中 22 組決策導向損失、4 組 MSE／Huber 對照）；每折測試 28–30 天連續 rollout，共 282 個 dev 天
- 覆蓋度：dev 10 個區塊涵蓋 1 月到 12 月（扣除 3 個 hold-out 區塊），每個區塊都被評過
- 分母／虛無的分布形狀：最佳設定種子平均相對 mean7 的逐折差（美元）：lossless（pfyl_mlp_h1_e300_56cf1955）[−152, −16, 73, 72, 127, 160, −167, 70, 8, −28]、lossy（pfyl_mlp_h1_eta95_49c0339a）[89, 87, 93, 81, 28, 79, 123, 125, 59, 38]（results/20_s2/audit_stats.json 對 results/00_headroom/headroom.json 的 mean7）
- 退化檢查：sd = 109.0（lossless）／31.7（lossy），最大相鄰間隔 = 124.5／29.5，主群 sd = 66.56／24.68
- 多峰判定：否（postflight shape：最大間隔 ÷ 主群 sd = 1.87 < 臨界值 3.22，lossless；lossy 1.20 < 3.22）。依預先註冊，尺度用「種子雜訊尺」（同設定兩種子總收益差的中位數：79 美元 lossless／77 美元 lossy，results/20_s2/audit_stats.json）與「mean7–oracle 差距」。

## 三、背景

- 這個結論必須與下列先前結果／文獻相容：
  - Elmachtoub & Grigas 2022（SPO+ 在小資料上決策品質優於 MSE）：相容，SPO+ 同參數化 MLP 最佳 79,738（lossy，spo_mlp_h1_eta95_ecc48f90）比 MSE 對照 76,754 高 2,984；lossless 的 SPO+ 最佳為 decoder-head Transformer 89,045（spo_tf_h1_4d3688ca）。
  - Berthet et al. 2020（PFYL）：相容，PFYL 是兩種電池上最好的損失。
  - Mensch & Blondel 2018（可微分 DP）：相容但有保留——soft-DP 在 tau=2 時 88,505／77,872（softdp_mlp_h1_tau2_a33ede93），tau=5 與 η=0.95 版本的 MAE 飆到 81.8／346.7 且收益更低，溫度難調，與事先預測 P2 一致。
  - Mandi et al. 2020／Tang & Khalil 2022（DFL 易過擬合、常需與 MSE 混合）：矛盾——alpha=0.5 的 PFYL（pfyl_mlp_h1_a0.5_dfe5d1c0）比純 PFYL 同 lr（pfyl_mlp_h1_lr0.0003_38e1ea5f）少賺 688／647 美元，種子 sd 在 PFYL 下變小（18.0 vs 121.9，lossless）但在 SPO+ 下變大（151.6 vs 44.4）。處理：本實驗以零初始化從 mean7 起步、網路小、訓練樣本 254 天，純 DFL 沒有出現可見的過擬合（lossy 10 折全正）；MSE 項把模型拉向 MAE 最佳解，而 results/06_diagnostics/diagnostics.json 已顯示 MAE 最佳解與收益脫鉤。報告中寫為「本資料上混合無益」，不外推。
  - 10_s1 前段結果與 010 稽核（MSE 模型低於 mean7；只有 today_linear head 的 Transformer 超過 mean7）：相容且互補——DFL 把 MLP 從 −2.9% 拉到 +0.2%（lossless），顯示損失函數可以部分替代 head 的歸納偏置；但 S2 最佳仍低於 tf_03（89,879／80,529，results/10_s1/tf_03_6a838dfd/summary.json）561／269 美元，兩者疊加（today_linear 骨幹 + DFL）留給 21_s2b。
  - 預先註冊閘門 G2（同參數化 MSE 對照須落在 mean7 ±3%）：lossless −2.91% 通過；lossy −3.41% 邊緣未達。處理：(a) 零初始化檢查確認訓練起點 = mean7（results/20_s2/zero_init_check.json，最大差 1.9e-6）；(b) 同架構、mean 參數化的 10_s1/mlp_20（mlp_20_48884d3f）為 86,184／77,069（−3.35%／−3.01%），與 resid 參數化的 MSE 對照同水準——偏離來自 MLP 架構本身（010 已確立），不是參數化的 bug；Transformer 的 MSE 對照（mse_tf_h1_8c3a7214）−1.90%／−1.99% 在閘門內。故 S2 不作廢，但此點照實記錄。

## 四、邏輯

1. 26 組設定都在同一套折、同一個 rollout、同一個 LP/MILP 下評估，只有損失函數與超參數不同 → 收益差只能來自訓練目標與超參數（證據：bess/cv.py、bess/dfl.py、results/20_s2/pfyl_mlp_h1_e300_56cf1955/config.json、results/20_s2/mse_mlp_h1_9733bc34/config.json、results/ledger.jsonl）
2. 零初始化 + resid_mean7 的模型在訓練前輸出與 mean7 相差 < 1.9e-6 美元/MWh → 訓練後相對 mean7 的任何差異都來自訓練本身，「不低於 mean7」是可達的（證據：scripts/check_zero_init.py、results/20_s2/zero_init_check.json、bess/models.py）
3. 同參數化 MLP：PFYL 比 MSE 多賺 2,744（lossless）／3,506（lossy）美元，為 2 倍種子雜訊尺（158／154）的 17–23 倍 → 決策導向損失的效果成立（證據：results/20_s2/pfyl_mlp_h1_e300_56cf1955/summary.json、results/20_s2/pfyl_mlp_h1_eta95_49c0339a/summary.json、results/20_s2/mse_mlp_h1_9733bc34/summary.json、results/20_s2/audit_stats.json）
4. 相對 mean7：lossless +147 < 158 → 無差異；lossy +801、10 折全正、10.4 倍雜訊尺 → 採用；26 組中只有 4 組（lossless）／3 組（lossy）名目上超過 mean7（證據：results/20_s2/audit_stats.json、results/00_headroom/headroom.json、results/aggregate_dev.csv）
5. 代理電池：PFYL 的 η=0.95 版本（pfyl_mlp_h1_eta95_49c0339a）比 η=1 同 lr 版本（pfyl_mlp_h1_lr0.0001_76e4a762）在 lossy 多賺 1,245、在 lossless 少賺 100；SPO+ 對應為 +595／−56（spo_mlp_h1_eta95_ecc48f90 vs spo_mlp_h1_lr0.0001_ea48f82e）→ 訓練用的代理電池要與部署電池一致（證據：results/20_s2/audit_stats.json、results/20_s2/pfyl_mlp_h1_eta95_49c0339a/summary.json、results/20_s2/pfyl_mlp_h1_lr0.0001_76e4a762/summary.json）
6. DFL 模型 MAE 16.5（lossless 最佳）／43.7（lossy 最佳）vs MSE 對照 8.5，為 1.9／5.1 倍，但收益反而高 → 收益增益不是靠預測更準（證據：results/20_s2/audit_stats.json、results/06_diagnostics/diagnostics.json）

## 五、尺度

- 本效應：(a) 宣稱的主效應＝同參數化 MLP 的決策導向損失相對 MSE：+2,744 美元（lossless，+3.2%）／+3,506 美元（lossy，+4.6%），為種子雜訊尺 79／77 美元的 35×／46×；(b) lossy 相對 mean7：+801 美元（+1.01%，10.4×）；(c) lossless 相對 mean7 的 +147 美元（1.9×）判「無差異」，不列為效應
- 同批資料裡已知可偵測的效應：mean7 與完美預知 oracle 的差距 4,546 美元（lossless）／4,686 美元（lossy）；010 稽核的 tf_03 相對 mean7 +708／+1,069
- 比值：0.60（lossless，DFL vs MSE）／0.75（lossy，DFL vs MSE）；lossy 相對 mean7 為 0.17——S2 拿回 forecasting 可爭取空間的 17%（lossy），低於 tf_03 的 23%

## 六、不能宣稱

- 不能說 DFL「預測更準」：MAE 是 MSE 模型的 1.9–5.1 倍；只能說決策更好。
- 不能把 dev 最佳設定的數字當 hold-out 表現：26 組中挑最佳有選擇偏差，lossless 的 +147 在雜訊內。
- 不能說「混合 MSE 無益」是通則：只在零初始化、小網路、254 天訓練樣本下觀察到。
- 不能說 S2 優於 S1：dev 上 tf_03 仍高 561／269 美元；DFL 與 today_linear 骨幹的疊加要等 21_s2b。
- 不能用 lossy 的 MSE 對照（−3.41%，G2 邊緣未達）做任何「參數化本身有益」的宣稱；該對照只用來隔離損失函數的效果。

## 附錄 B（2026-12-07 03:40 追加）：21_s2b —— DFL × today_linear Transformer（預先註冊附錄 A 的 P6／P7）

- **結論句**：以 tf_03 架構（today_linear head）從零用 SPO+ 訓練的 Transformer，dev 收益 lossless 90,251（tl_spo_a0，oracle 的 96.3%）／lossy 80,851（tl_spo_a0.5，96.1%），相對 mean7 +1,080（+1.21%，9/10 折為正）／+1,392（+1.75%，10/10 折）→ 採用；相對 tf_03 +372（+0.41%，8/10 折）／+323（+0.40%，9/10 折）→ 方向一致但幅度小、且是 16 組中挑最佳：dev 只決定它是 S2 的 hold-out 代表，是否優於 tf_03 由 hold-out 的配對比較決定（dev 不下「採用」）。微調版（init_from tf_03）最佳 ft_pfyl_lr1e-4_e100_eta95 相對 tf_03 +166（7/10 折）／+281（8/10 折），不如從零訓練。
- **方法**：同 020（美元收益，同折同 rollout 同求解器）。16 組設定 × 10 折 × 2 種子（results/21_s2b/*/summary.json）。種子雜訊尺（21_s2b 全實驗、同設定兩種子總收益差的中位數）34 美元 lossless／56 美元 lossy，2 倍 = 68／112（results/21_s2b/audit_stats.json）；010 用的 S1 全實驗尺為 508。兩種尺都報。
- **資料**：樣本數：n = 16 組設定 × 10 折 × 2 種子（320 次訓練）；最佳設定相對 mean7 的逐折差：lossless tl_spo_a0 [57.1, 73.0, 291.7, 122.8, 195.7, 194.8, 10.9, 67.7, 87.8, −21.5]，lossy tl_spo_a0.5 [227.3, 117.2, 298.3, 81.8, 160.5, 109.1, 117.2, 104.0, 140.4, 35.8]；退化檢查：sd = 95.0／75.0，最大相鄰間隔 = 96.0／71.0；多峰判定：否（postflight shape：最大間隔 ÷ 主群 sd = 1.30 < 臨界值 3.22，lossless；lossy 1.34 < 3.22）。相對 tf_03 的逐折差（seed-mean 對 seed-mean）：tl_spo_a0 lossless [52, 141, 15, 47, 19, 47, 16, −14, 53, −3]；tl_spo_a0.5 lossy [56, 108, 15, 35, 31, 36, 3, −30, 25, 44]（results/21_s2b/audit_stats.json 的 derived）。
- **背景**：(a) 010 稽核（today_linear 是唯一有效的 head）與 020 本文（DFL 把 MLP 從 −2.9% 拉到 +0.2%）：相容——兩者疊加後 lossless 到 96.3%，是所有 dev 設定中最高；(b) 020 P2（PFYL／SPO+ 優於 softdp）：在這個骨幹上 lossless 三種損失相近（90,251／90,129／90,048），lossy 則 SPO+ ≫ PFYL（tl_pfyl_a0 相對 tf_03 −564，3/10 折）→ 損失函數與電池交互作用，部分相容；(c) 020 P3／本文「混合 MSE 無益」：矛盾——在 lossy 上 alpha=0.5 的 SPO+（80,851）比 alpha=0（80,634）多 217，lossless 則反過來（90,140 vs 90,251）。處理：寫成「混合係數應依電池選」，不外推；(d) 預先註冊附錄 A 的 P6（微調優於 tf_03 0–1%）：符合，+0.18%／+0.35%，且 MSE 繼續訓練的對照 ft_mse_lr1e-4_e100_ctrl 相對 tf_03 −44／+54（雜訊內），所以微調的增益來自 DFL 損失而非多訓練 100 epoch；P7（從零 DFL Transformer ≥ tf_03）：符合。
- **邏輯**：1. 16 組只差損失／混合係數／學習率／初始化，同折同 rollout → 差異來自訓練目標（證據：results/21_s2b/tl_spo_a0_74d9aad5/config.json、results/10_s1/tf_03_6a838dfd/config.json）；2. 相對 tf_03 的 +372／+323 超過 21_s2b 的 2 倍種子尺 68／112，逐折配對 t ≈ 2.7／2.8，但低於 010 用的 S1 全實驗尺 508；兩種尺結論不同，所以 dev 上只寫「方向一致」，不換尺來下「採用」（證據：results/21_s2b/audit_stats.json）；3. ft 對照 ft_mse_lr1e-4_e100_ctrl 相對 tf_03 −44／+54，確認「多訓練」本身無效（證據：results/21_s2b/ft_mse_lr1e-4_e100_ctrl_c7d8419f/summary.json）。
- **尺度**：本效應：相對 tf_03 +372 美元（lossless，+0.41%）／+323 美元（lossy，+0.40%）；相對 mean7 +1,080／+1,392。同批資料已知可偵測效應：mean7–oracle 差距 4,546／4,686；tf_03 相對 mean7 +708／+1,069。比值：0.24（lossless，相對 mean7 的增益 ÷ 差距）／0.30（lossy）；相對 tf_03 的增益佔差距 0.08／0.07。
- **不能宣稱**：不能把 +0.4% 當 hold-out 表現（16 組挑最佳）；不能說 DFL 預測更準（tl_spo_a0 MAE 13.8 vs tf_03 6.96）；不能說微調路線無用（+166／+281 方向為正，只是不如從零）；不能用 21_s2b 的種子尺去回頭改 010／050 的判定。
