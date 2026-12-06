# 060_DIAGNOSTICS 結論稽核

**稽核時間**：2026-12-07 02:12 (+0800)
**對應預先註冊**：results/060_DIAGNOSTICS_PREREGISTRATION.md
**判定**：採用

## 結論句

在 dev 282 天的 OOF 預測上（每天以 s0=0 解 24h 短視 LP），MSE 訓練的預測器 MAE 都比 mean7 低（7.55–9.09 vs 10.60），但單日 regret 總和都比 mean7 高（mean7 3,388 美元；ridge_resid 4,060、ridge 5,148、tf_08 5,493、mlp_10 5,778、nbeats_02 6,296）。
H1（排序品質）部分支持：mean7 的「最高 2 小時命中數」1.404 高於所有 MSE 模型 0.113–0.259（ridge 1.145、tf_08 1.174、ridge_resid 1.202、mlp 1.259、nbeats 1.291），但「最低 2 小時命中數」與整日 Spearman ρ 沒有差異（ρ 0.921–0.932，差 < 0.1）。
H2（價差壓縮）不支持：MSE 模型的預測價差／實際價差中位數為 0.969–1.095，沒有壓縮（事先預測 ridge < 0.8 錯）。
H3 支持：六個預測器的逐日 regret 與整日 Spearman ρ 的相關（|ρ| 0.40–0.60）都強於與 MAE 的相關（0.09–0.35），差距 ≥ 0.19；最低 2 小時命中與 regret 的相關（−0.22 到 −0.47）也強於最高 2 小時（−0.06 到 −0.26）。
結論：低 MAE 不等於高收益的機制是「小時排序（尤其峰值小時）判錯」，不是「價差被壓縮」；這解釋了 010 中 today_linear head（每小時 token 直接讀該小時價格、保留小時間相對結構）為何是唯一超過 mean7 的架構，也是 020 以決策導向損失直接最佳化排序品質的依據。

## 一、方法

- 器材量的物理量：單日 regret（美元）＝完美預知單日 LP 收益 − 用預測價排程的單日實際收益；輔助指標為無量綱的排序統計量（Spearman ρ、命中數、價差比值），只用來解釋
- 真值／比較對象的物理量：同一批日子、同一個 LP 下 mean7 預測的單日 regret（美元）
- 同一種物理量嗎：是
- 若否，合法的統計量是：不適用

## 二、資料

- 樣本數：n = 282 個 dev 天 × 6 個預測器（mean7、ridge_a100、ridge_resid_a1000、tf_08、mlp_10、nbeats_02；神經模型用 seed 0 的 OOF 預測），每天 7 次 LP（6 個預測器 + oracle）
- 覆蓋度：dev 10 個區塊涵蓋 1 月到 12 月（扣除 3 個 hold-out 區塊）
- 分母／虛無的分布形狀：mean7 的逐日 regret（美元）：n = 282、平均 12.0、中位數 7.8、最大 77.0、偏態 2.28（右偏，少數日子很大；results/06_diagnostics/daily.json 的 mean7.regret）
- 退化檢查：sd = 13.89，最大相鄰間隔 = 11.45，主群 sd = 11.76
- 多峰判定：否（postflight shape：最大間隔 ÷ 主群 sd = 0.97 < 臨界值 1.13）。因為右偏，依預先註冊 V3 所有「regret 對指標」的相關都用 Spearman，不用 Pearson。

## 三、背景

- 這個結論必須與下列先前結果／文獻相容：
  - Elmachtoub & Grigas 2022（預測誤差與決策品質脫鉤）：相容，MAE 與 regret 的相關只有 0.09–0.35。
  - 10_s1 的觀察與 010 稽核（MSE 模型 MAE 低但收益低於 mean7；只有 today_linear head 超過 mean7）：相容——本診斷把機制定位在峰值小時排序；tf_08（decoder head）的最高 2 小時命中 1.174 低於 mean7 1.404。限制：today_linear 的 tf_03 沒有納入本診斷（當時尚未跑完），所以「today_linear 命中率更高」是推論不是量到的。
  - 020 稽核（決策導向損失讓同參數化 MLP 多賺 3.2%–4.6%、MAE 反而變差）：相容，若收益取決於排序而非水準，犧牲 MAE 換排序是合理的。
  - 事先預測 P2（價差壓縮）：矛盾——沒有壓縮，MSE 模型的價差比值 0.969–1.095 甚至略大於 mean7 的 0.974。處理：H2 判「不支持」，報告中刪除「微小假價差觸發第二循環」的解釋，改為「峰值小時位置判錯」。
  - 預先註冊閘門 G1（mean7 的 LP(pred) 逐日收益總和需與 00_headroom 同程式重算值一致）：原文寫的比較對象（oracle_lookahead_1，有 SoC 承接、s0=5 起始）與本診斷的協定（每天 s0=0、短視）不同，無法逐字驗證。可驗證的一致性：短視 oracle 90,669 < 全程 oracle 93,717、短視 mean7 87,281 < 承接 mean7 89,171（方向正確、差距與 00_headroom 量到的短視損失同量級），且 regret 總和 ≡ oracle − 收益（3,388 = 90,669 − 87,281，差 0）。閘門以此替代形式通過，照實記錄。

## 四、邏輯

1. 六個預測器在同一批 282 天、同一個 LP、同一個 s0=0 下評估，只有預測不同 → regret 差只來自預測（證據：scripts/06_diagnostics.py、results/06_diagnostics/diagnostics.json）
2. mean7 的 MAE 最高（10.60）但 regret 最低（3,388）；其他五個 MAE 7.55–9.09、regret 4,060–6,296 → MAE 排名與 regret 排名反向，脫鉤成立（證據：results/06_diagnostics/diagnostics.json、results/06_diagnostics/audit_stats.json）
3. mean7 的最高 2 小時命中數高於全部五個模型 0.113–0.259（皆 ≥ 事先門檻 0.1），而最低 2 小時命中與 Spearman ρ 沒有系統差異 → H1 在「峰值小時」上支持、在整體排序上不支持（證據：results/06_diagnostics/audit_stats.json、results/06_diagnostics/diagnostics.json）
4. 價差比值中位數 0.969–1.095，無一 < 0.8 → H2 不支持（證據：results/06_diagnostics/diagnostics.json）
5. 六個預測器中每一個，|Spearman(regret, ρ)| 都比 Spearman(regret, MAE) 大 ≥ 0.19（超過 V7 的 0.1 不解讀門檻）→ H3 支持（證據：results/06_diagnostics/audit_stats.json、results/06_diagnostics/daily.json）

## 五、尺度

- 本效應：ridge 相對 mean7 的 regret 多 1,760 美元（282 天、短視）；mean7 最高 2 小時命中數高 0.113–0.259（滿分 2）
- 同批資料裡已知可偵測的效應：mean7 自己的短視 regret 3,388 美元（＝到短視 oracle 的距離）；00_headroom 的 mean7–oracle 差距 4,546 美元（承接協定）
- 比值：0.52——ridge 多出的 regret 是 mean7 既有 regret 的 52%

## 六、不能宣稱

- 不能把這個機制外推到所有市場：只在本資料（2024 年、單一節點）、24h LP、s0=0 短視協定下量到。
- 不能說「排序對了就一定賺」：Spearman ρ 與 regret 的相關只有 0.40–0.60，仍有大量 regret 來自價差幅度與 SoC 承接。
- 不能說 today_linear head 的命中率更高：tf_03 沒有納入本診斷，只是與 010 的結果相容的推論。
- 不能用這裡的 regret 數字（短視、s0=0）直接對應 rollout 收益（承接、s0=5）；兩者協定不同。
- 不能說價差壓縮在任何情況下都不存在：只在這六個預測器的中位數上沒看到。
