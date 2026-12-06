# 080_QUANT_COMBO 的預先註冊

寫成時間：2026-12-07 03:02 (+0800)。**本檔在跑任何會產生結論的運算之前寫完並 commit。**

## 問題與為什麼要問
使用者（2026-12-07）追加：「參考專業量化交易策略；不同策略之間各取長處、組合優化；全部都試一遍」。
到目前為止五個家族各自的 dev 結果（010／020／040／050 稽核，21_s2b、30_s3 彙整）：S2b（SPO+ × today_linear Transformer）最高
（lossless 90,251／lossy 80,852，oracle 的 96.3%／96.1%），S1 tf_03 次之，S5 的 horizon-2 與 S3 直接策略、S4 擴散情境都低於 S1。
量化交易裡「多個 alpha 的組合、交易成本感知、依近期表現配置、波動度調倉」對應到本題的合法版本如下，全部在 dev 上試，
只用九個合法輸入與已存的折檢查點（不重新訓練），再把 dev 選出的組合以**固定包裝**放進同一批 hold-out：
- **Q1 預測層組合（forecast combination／stacking，Bates & Granger 1969；Timmermann 2006）**：成員 = {mean7, tf_03, tl_spo_a0（lossless）／tl_spo_a0.5（lossy）, tf_03+bias0.25}。
  (a) 等權；(b) 單純形格點（步長 0.25）上的固定權重；(c) 逐小時學習權重（nested：以其他 9 折的 OOF 預測擬合 ridge 權重，於第 10 折評估）。
- **Q2 決策層組合（portfolio of strategies）**：把各策略**排程動作**平均後投影：{PTO(tf_03), PTO(tl_spo)}、{+S3 policy}、{+S4 情境中位數}、{+S5 horizon-2}、五家族全上（等權）。
- **Q3 交易成本感知（threshold／no-trade band）**：在 DP 目標中加價差門檻 m：充電以 p+m、放電以 p−m 計價，只做預測價差 > 2m 的交易；
  m ∈ {1, 2, 5, 10} 美元/MWh；以及不確定度調倉版 m_t = k·σ_t（σ_t = 該預測器在可重建的前 5 天的平均絕對誤差，k ∈ {0.25, 0.5, 1}）。
- **Q4 依近期表現配置（trailing-performance allocation）**：每天用揭露的實際電價重建前 5 天，計算各候選（mean7、tf_03、tl_spo、blend）的 s0=0 短視反事實收益，
  (a) 取最高者（winner-take-all）；(b) 以 softmax(收益／τ) 加權預測（τ = 100 美元）。
- **Q5 波動度制度切換（volatility regime）**：近 7 天價格的小時標準差高於訓練折中位數 → mean7 權重 0.75，否則 0.25（門檻固定自各折的訓練集）。
- **Q6 錨點改良（EWMA／日型）**：以 EWMA（半衰期 1／2／3／5 天）或「同日型平均」取代 mean7 當錨點與 blend 成員。
- **Q7 各取長處的最終組合**：Q1–Q6 中每個電池各自 dev 最佳的「層」疊起來（例如 blend + margin + bias0.25），與各成分比較，確認疊加是否仍有增益。

## 資料與構築（事先寫死）
同 000。折檢查點：results/10_s1/tf_03_6a838dfd、results/21_s2b/tl_spo_a0_74d9aad5、results/21_s2b/tl_spo_a0.5_c7c842a6、
results/30_s3/pol_lossless_mlp256_h2_w7_1649cb30、results/30_s3/pol_lossy_mlp256_h2_w7_849fa421、results/40_s4/diff_resid_mean7_h2_median_67952570、
results/50_s5/h2_mse_tf_tl_1a8d6b58（各 2 種子，ensemble 層級評估）。程式：bess/combo.py（組合邏輯，dev 與 hold-out 共用）、scripts/84_quant_combo.py（dev，CPU）、
scripts/85_holdout_combo.py（hold-out 包裝，格式同 81）。價差門檻用格點 DP（步長 0.025，與 LP 一致）實作非對稱價格。

## 讀數（事先寫死）
主讀數：dev 10 折總收益（美元，lossless／lossy 分開，ensemble 層級，連續 rollout）；對照 = 各成分的單獨收益與 mean7。
次讀數：每個變體的逐折差；Q3 的交易日數／循環數變化（解釋用）。

## 尺規驗證（七關）

**V1 量綱**：美元收益。同一種量。
**V2 虛無非退化**：mean7 逐折收益有變異（00_headroom）。
**V3 虛無形狀**：逐折差用 postflight shape；多峰時以種子雜訊尺與 mean7–oracle 差距為尺度。
**V4 可達性**：下界 mean7、上界 oracle，已事先量到；控制組（各成分單獨跑）必須重現已稽核的數字。
**V5 可比性**：同折、同 rollout、同求解器；Q3 的 m=0 必須與 LP 一致。
**V6 複合分數**：不適用。
**V7 尺度對比**：已知效應 = mean7–oracle 差距 4,546／4,686、S2b 相對 tf_03 +372／+323；組合相對最佳單一成分的差距 < 508（2 倍種子雜訊尺）判「無差異」。

## 閘門與判準（對照不過就作廢，提前結束、不看主結果）
- G1：所有 rollout 可行。
- G2：控制組重現：tf_03 ensemble 89,899／80,563、tl_spo_a0 ensemble 90,265（lossless）、tl_spo_a0.5 ensemble 80,877（lossy）、mean7 89,171／79,460，差 < 1 美元。
- G3：Q3 的 m=0 格點 DP 與 LP/MILP 的總收益差 < 1 美元（否則 DP 實作有誤，Q3 作廢）。
- hold-out 入選規則（事先寫死）：每個電池各自——(i) Q1–Q6 中 dev 總收益最高的單一變體；(ii) Q7 的最終組合；(iii) 等權預測層組合（Q1a，不挑參數的穩健候選）。
  三者都以固定包裝進 hold-out；若 (i) 與 (ii) 相同則只進一個。不在 hold-out 上挑任何參數。
- 判準：採用／不採用／無差異／無法判定（以 hold-out 的 CI 為準；dev 只決定入選）。

## 背景一致性（這個預測要對得上誰）
- Bates & Granger 1969／Timmermann 2006（forecast combination puzzle：等權很難被學習權重打敗）：相容，預期 Q1c 不優於 Q1a 超過雜訊尺。
- 組員 Exp08／Exp09（跨架構 ensemble 降 MAE；Transformer ensemble 收益最高、3–4 種子飽和）：相容，Q1／Q2 是其「跨目標」延伸。
- results/060_DIAGNOSTICS_CONCLUSION_AUDIT.md（收益取決於峰值小時排序）：相容，預測層平均會平滑峰值，所以 Q2 決策層組合可能不同於 Q1。
- results/020_S2_DFL_CONCLUSION_AUDIT.md（lossy 的 η 門檻效應、代理電池一致 +1,245）：相容，Q3 的價差門檻是同一個機制的顯式版本，預期 lossy 受益較大。
- results/050_S5_MPC_ONLINE_CONCLUSION_AUDIT.md（bias0.25 +254／+204 無差異；OnlineFineTune 不穩）：相容，Q4 用的是無狀態反事實，不更新模型。
- results/070_FURTHER_OPTIMIZATION_PREREGISTRATION.md（blend w*=0.5 以固定包裝進 hold-out）：相容，Q1 是它的多成員推廣；070 的 O2／O3 候選照舊進 hold-out。
- 量化交易文獻（Grinold & Kahn 的 alpha 組合、交易成本模型；Moskowitz et al. 2012 的波動度調倉）：待定，本題是單一資產的日內套利，沒有多資產分散效果。

## 事先預測（對錯都記）
- P1：Q1a 等權組合 ≥ 最佳單一成分，但差距 < 508（無差異）；Q1c 學習權重不優於 Q1a 超過 508。
- P2：Q2 決策層組合與 Q1 預測層組合的差距 < 508；納入 S3／S4 的版本比只有 S1+S2b 的版本差（弱成分拉低）。
- P3：Q3 固定門檻 m=1–2 在 lossy 上 ≥ m=0（+0–0.5%），m=10 在兩種電池都變差 > 1%；lossless 的最佳 m 小於 lossy 的最佳 m。
- P4：不確定度調倉的門檻（Q3b）不優於固定門檻超過 508。
- P5：Q4 依近期表現配置與固定 blend 的差距 < 508（5 天的反事實太吵）。
- P6：Q5 波動度切換無差異。
- P7：EWMA 半衰期 2–3 天的錨點比 mean7 好 0–0.5%；用它當 blend 成員的增益 < 508。
- P8：Q7 最終組合比最佳單一成分多 0–1%（dev），且在 hold-out 上與最佳單一成分的 CI 重疊。

## 不可以用來說的話
- 不能把 dev 上挑出的最佳組合當作表現估計（多重比較）；只有 hold-out 的數字可以。
- 不能說「量化交易策略適用於電池套利」的一般結論：本題是單一節點、日前市場、固定容量。
- 不能在 hold-out 之後再改任何權重、門檻或成員。
- 不能把 Q4 的反事實收益（s0=0 短視）當作實際收益。

## 輸出
results/84_quant_combo/combo.json、results/84_quant_combo/audit_stats.json；results/80_holdout/<name>_combo_*/（85）；
稽核：results/080_QUANT_COMBO_CONCLUSION_AUDIT.md。
