# 070_FURTHER_OPTIMIZATION 的預先註冊

寫成時間：2026-12-07 02:18 (+0800)。**本檔在跑任何會產生結論的運算之前寫完並 commit。**

## 問題與為什麼要問
S1–S5 的 dev 比較已做完（010／020／040／060 稽核通過；030／050 待補）。使用者的指示是「優化到最好後，再找三個可以優化的點嘗試」。
為了讓 hold-out 保持**一次性**（000：hold-out 區塊永不調參），三個點必須現在就從 dev 證據選定、先在 dev 上決定變體，
再與各家族 dev 贏家一起放進**同一批** hold-out 運算；hold-out 之後不再改任何東西。三個點與它們的 dev 依據：
- **O1 決策導向損失 × today_linear 骨幹**：020 稽核顯示 DFL 讓同參數化 MLP 多賺 3.2%／4.6%、代理電池 η 要與部署電池一致（lossy +1,245）；
  010 稽核顯示 today_linear head 是唯一超過 mean7 的架構。兩者疊加＝21_s2b（020 附錄 A 已預先註冊，含 ft_pfyl_lr1e-4_e100_eta95）。
  本檔不加新運算；21_s2b 的 dev 最佳依 000 規則自動成為 S2 家族的 hold-out 代表。
- **O2 無狀態線上偏差重校正**：051（results/51_s5_online/online.json）在 tf_03 兩種子 ensemble 上，BiasCorrected(shrink=0.25) 的 dev 總收益
  +254（lossless，10 折中 7 折為正）／+204（lossy，8 折為正），小於 2 倍種子雜訊尺 508 → dev 判「無差異」；shrink 0.5 為 +99／+194，1.0 為 −810／−702，
  OnlineFineTune 為 +15／−795（lossy 的 −795 來自單一天：fold 6 第 24 天、2024-09-05 的 614 美元尖峰日，−833）。
  O2 在 hold-out 上測的是**固定** shrink=0.25 的包裝（不在 hold-out 上挑 shrink），套在每個 forecast 類 hold-out 候選上。
- **O3 價格水準移動的穩健性 → mean7 混合**：tf_03 用全域（訓練集）價格標準化，隱藏測試集可能是另一年（000）。
  先做 dev 壓力測試：對輸入與真值的電價同時做仿射變換 T ∈ {×0.7, ×1.5, +20, +50 美元/MWh}，比較 tf_03 ensemble、mean7、
  以及 blend_w = w·mean7 + (1−w)·tf_03（w ∈ {0.25, 0.5}）在同一個 T 下的 rollout 收益（同一 T 內比較才合法，因為 +c 會改變收益的絕對值）。
  **w 的選擇規則（事先寫死）**：R(w,T) = blend_w 在 T 下的 dev 總收益 − mean7 在 T 下的 dev 總收益；在 w ∈ {0, 0.25, 0.5} 中取 w* = argmax_w min_T R(w,T)，
  但要求未變換時 blend_w 的收益 ≥ tf_03 − 508（2 倍種子雜訊尺）；若 w* = 0 則 O3 不進 hold-out。lossless 與 lossy 各自選。
- **D 部署檢查（量化）**：使用者要求嘗試量化。對 tf_03 各折 ensemble 做 int8 動態量化（torch quantize_dynamic，nn.Linear），
  量 dev 收益變化與每日 CPU 延遲。只有 |Δ收益| < 508（兩種電池）且延遲不變差時，最終提交才用量化模型；這是部署選擇，不是收益最佳化。

## 資料與構築（事先寫死）
同 000。tf_03 的折檢查點：results/10_s1/tf_03_6a838dfd/ckpt/dev_fold_{i}_seed{0,1}.pt.final（已存在、不再訓練）。
O3／D 的程式：scripts/70_robustness.py（CPU，4 執行緒）；對 Market 的 price 陣列（含 7 天初始歷史）做 T，再跑同一套 10 折連續 rollout。
O2 的 hold-out 包裝程式：scripts/82_holdout_online.py，在 80_holdout 的檢查點上套 BiasCorrected(0.25)，輸出與 81_holdout_analysis.py 相同格式的 holdout_{i}_ens.json。
hold-out 批次：scripts/80_holdout_configs.py 產生（各家族 dev 贏家 + 參考設定 teammate_ref、tf_03 + 熱啟動基底），seeds 0,1,2；O2／O3 的候選以包裝形式加入同一批。

## 讀數（事先寫死）
主讀數：dev 10 折總收益（美元，lossless／lossy 分開）；O3 為每個 T 下相對 mean7（同 T）的差；D 為量化前後的收益差與每日延遲（秒）。
hold-out 讀數同 000：84 天總收益、相對 mean7 的配對逐日差與 moving-block bootstrap 95% CI。

## 尺規驗證（七關）

**V1 量綱**：美元收益；延遲為秒。同一種量。
**V2 虛無非退化**：mean7 逐折收益有變異（00_headroom）；在每個 T 下重算。
**V3 虛無形狀**：逐折差用 postflight shape 檢查；多峰時以種子雜訊尺與 mean7–oracle 差距為尺度（同 010）。
**V4 可達性**：下界 mean7（同 T 重算）；上界 oracle（×a 變換下 oracle 決策不變、收益 ×a；+c 變換下近似）。未變換的控制組必須重現 10_s1 的數字。
**V5 可比性**：同折、同 rollout、同求解器；只在同一 T 內比較。
**V6 複合分數**：不適用。
**V7 尺度對比**：已知效應 = mean7–oracle 差距 4,546／4,686、tf_03 相對 mean7 +708／+1,069；差距 < 508（2 倍種子雜訊尺）或 < 1% 判「無差異」。

## 閘門與判準（對照不過就作廢，提前結束、不看主結果）
- G1：所有 rollout 可行。
- G2：未變換（identity）的 tf_03 ensemble 必須重現 89,899／80,563、mean7 必須重現 89,171／79,460（差 < 1 美元），否則程式有錯、作廢。
- G3：量化模型與浮點模型的 dev MAE 差 < 0.5 美元/MWh（否則量化流程壞了，D 作廢）。
- 判準：採用／不採用／無差異／無法判定。

## 背景一致性（這個預測要對得上誰）
- results/000_STUDY_DESIGN_PREREGISTRATION.md（隱藏測試集可能是另一年、hold-out 永不調參）：相容，O3 是為此設計；所有候選一次進 hold-out。
- results/010_S1_PTO_CONCLUSION_AUDIT.md（tf_03 +708／+1,069，lossless 在雜訊內）：相容，O2／O3 的增益若 < 508 一律「無差異」。
- results/020_S2_DFL_CONCLUSION_AUDIT.md（η 要一致、alpha 混合無益）：相容，O1 的 hold-out 代表由 21_s2b 的 dev 排名決定。
- results/050_S5_MPC_ONLINE_PREREGISTRATION.md P3（偏差修正對學習模型 0–1%）：相容，dev 量到 +0.28%／+0.25%。
- 組合預測文獻（Bates & Granger 1969；Hyndman & Athanasopoulos）：相容，簡單平均很少比最好的成員差很多、對分布移動較穩。
- 測試時適應／概念漂移文獻：相容，預期同年度 dev 上效果小。
- results/51_s5_online/online.json（OnlineFineTune lossy −795 集中在單一尖峰日）：相容，有狀態微調不進 hold-out。

## 事先預測（對錯都記）
- P1：tf_03 在 ×1.5 與 +50 下低於同 T 的 mean7（全域標準化讓輸入落在訓練分布外）；在 ×0.7 下仍在 mean7 ± 1%。
- P2：blend_0.5 在所有 T 下都在 mean7 ± 1% 內，未變換時比 tf_03 低不到 1%。
- P3：w* = 0.25（兩種電池）。
- P4：int8 量化的收益變化 < 508，延遲沒有可測改善（模型很小、LP/MILP 主導每日時間）。
- P5：O2（bias 0.25）在 hold-out 上相對未包裝版本的 CI 包含 0（無差異）。

## 不可以用來說的話
- 不能把仿射變換下的結果說成「對真實年度轉換穩健」：只是代理壓力測試。
- 不能把 blend 未變換的 dev 數字當作優於 tf_03 的證據；它是為穩健性付的保險。
- 不能在 hold-out 之後再換 w、shrink 或任何設定。
- 不能用量化後的延遲改善宣稱部署更快：延遲由 LP/MILP 主導。

## 輸出
results/70_robustness/robustness.json、results/70_robustness/quant.json；results/80_holdout/<name>_bias025_online/（82）；
稽核：results/070_FURTHER_OPTIMIZATION_CONCLUSION_AUDIT.md。
