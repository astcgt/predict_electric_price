# 050_S5_MPC_ONLINE 的預先註冊

寫成時間：2026-12-07 00:34 (+0800)。**本檔在跑任何會產生結論的運算之前寫完並 commit。**

## 問題與為什麼要問
S5 = 多日滾動規劃（MPC）＋線上調整。00_headroom 顯示完美預知下 48h 前瞻 = 全區段最適，而 24h 短視只損失
1.2%（lossless dev）／1.0%（lossy dev）；hold-out 更小（0.7%／0.4%）。所以多日預測的**天花板只有約 1%**。問：
(a) 用「午夜儲能終端價值 v（$/MWh）」這個一參數近似，能拿回多少短視損失？
(b) 直接預測明天 24 小時（horizon=2）再解 48h LP、只執行第一天，是否優於 24h？
(c) 線上調整：用評測期間每天揭露的實際電價，對預測做每小時偏差修正（無狀態，從九個輸入重建前 6 天的樣本），
    或對模型做少量 SGD 微調（有狀態），是否提升 hold-out 收益？使用者所稱「active learning」在本題沒有標註預算，
    對應的合法版本就是這種線上重校正。

## 資料與構築（事先寫死）
同 000。(a) 在 mean7 預測上掃 v ∈ {0, 5, 10, 15, 20, 30, 40}（CPU）；(b) scripts/50_s5_configs.py：
mlp／transformer、resid_mean7、horizon=2、horizon_used=2、損失 mse 與 dfl:pfyl，各 2 種子；(c) 對 mean7 與
S1/S2 最佳模型套用 BiasCorrected(shrink ∈ {0.25, 0.5, 1.0}) 與 OnlineFineTune(lr 1e-4, steps 5)，先在 dev 折評估。

## 讀數（事先寫死）
主讀數：dev 10 折總收益；對照 mean7 與各自的無調整版本。

## 尺規驗證（七關）
**V1**：美元收益。**V2**：mean7 逐折有變異。**V3**：同 010。
**V4 可達性**：(a)(b) 的上界 = oracle_full − oracle_lookahead_1 = $1,151（lossless dev）／$825（lossy dev），已事先量到。
**V5**：同折同 rollout。**V6**：不適用。
**V7**：差距 < 2 倍種子雜訊尺或 < 1% 判「無差異」；(a)(b) 的任何增益若超過上界即為程式錯誤。

## 閘門與判準
- G1：全部可行。G2：(a)(b) 增益不得超過短視損失上界；超過即作廢查洩漏。
- 判準：採用／不採用／無差異／無法判定。

## 背景一致性
- 組員 README（48h rolling 沒有穩定優於 24h）：相容，上界本來就只有 1%。
- 00_headroom：相容。
- Online learning 文獻（concept drift、test-time adaptation）：相容，預期在同年度的 dev 上效果小，在跨年度測試上才有用。

## 事先預測（對錯都記）
- P1：最佳 v 的增益為短視損失上界的 30%–70%（約 $350–$800，lossless dev）。
- P2：horizon=2 預測模型的增益 ≤ 最佳 v 的增益（明天的預測誤差大）。
- P3：BiasCorrected 對 mean7「無差異」（mean7 本身已追蹤近期水準）；對學習模型有 0–1% 增益。
- P4：OnlineFineTune 在 dev 上「無差異」。

## 不可以用來說的話
- 不能把 dev 上的線上調整結果外推成「跨年度一定有用」。

## 輸出
results/05_s5_cheap/、results/50_s5/、ledger exp=05_s5／50_s5。

## 附錄 A（2026-12-07 00:51 追加）：today_linear 骨幹的 horizon-2 模型
追加 h2_mse_tf_tl（tf_03 架構、horizon 2、horizon_used 2，today_linear head 每 token 輸出 2 個水平）與對照 h1_mse_tf_tl（同架構、horizon 1），2 種子，放在 50_s5/configs/chunk_01.json。
