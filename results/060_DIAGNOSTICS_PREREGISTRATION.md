# 060_DIAGNOSTICS 的預先註冊

寫成時間：2026-12-07 00:36 (+0800)。**本檔在跑任何會產生結論的運算之前寫完並 commit。**

## 問題與為什麼要問
為什麼 MSE 訓練的預測器（ridge、MLP、Transformer）MAE 比 mean7 低，LP 收益卻比 mean7 低？
lossless LP 的決策只取決於 24 小時預測價的**排序**（與 SoC 限制），與水準、尺度無關。
假設 H1：MSE 預測的小時排序品質（Spearman ρ、最高／最低 2 小時命中率）低於 mean7。
假設 H2：MSE 預測的日內價差被壓縮（預測 spread／實際 spread < mean7 的比值），導致微小假價差觸發無利可圖的第二循環。
假設 H3：逐日 regret（oracle 單日收益 − LP(pred) 單日收益）與排序指標的相關強於與 MAE 的相關。

## 資料與構築（事先寫死）
用 10_s1 已存的 dev 折 OOF 預測（ridge_h1_a100、ridge_resid_h1_a1000、以及已完成的最佳 MLP／Transformer）與 mean7；
逐日以 s0=0 解 24h LP（短視，去除 SoC 承接的干擾），算單日收益與 oracle 單日收益。

## 讀數（事先寫死）
每日：Spearman ρ、top-2／bottom-2 命中數、spread 比值、MAE、regret。彙總：各預測器的平均值；regret 與各指標的 Spearman 相關。

## 尺規驗證（七關）
**V1**：regret 為美元，與目標同量；排序指標為無量綱，只用來解釋。**V2**：mean7 的逐日 regret 有變異。
**V3**：regret 右偏（少數日子很大），用 Spearman 相關而非 Pearson。**V4**：命中率在 [0,1]、ρ 在 [−1,1]，可達。
**V5**：同一批日子、同一個 LP。**V6**：不適用。**V7**：相關係數差距 < 0.1 不解讀。

## 閘門與判準
- G1：mean7 的 LP(pred) 逐日收益總和需等於 00_headroom 的 oracle_lookahead_1 風格重算值（同程式驗證）。
- 判準：H1/H2/H3 各自「支持」「不支持」「無法判定」。

## 背景一致性
- Elmachtoub & Grigas 2022：相容（預測誤差與決策品質脫鉤）。
- 10_s1 觀察：相容。

## 事先預測
- P1：H1 成立（mean7 的 top-2 命中率高於 ridge ≥ 0.1）。
- P2：H2 成立（ridge spread 比值 < 0.8，mean7 ≈ 0.9–1.0）。
- P3：H3 成立。

## 不可以用來說的話
- 不能把這個解釋外推到所有市場。

## 輸出
results/06_diagnostics/diagnostics.json
