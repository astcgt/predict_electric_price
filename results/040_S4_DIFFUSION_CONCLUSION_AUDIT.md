# 040_S4_DIFFUSION 結論稽核

**稽核時間**：2026-12-07 01:57 (+0800)
**對應預先註冊**：results/040_S4_DIFFUSION_PREREGISTRATION.md
**判定**：不採用

## 結論句

在 dev 10 折 CV（282 天連續 rollout）上，條件式 DDPM（24 維電價向量、K=64 情境、DDIM 50 步）的九組設定全部低於 mean7 地板：lossless 最佳為 resid_mean7、hist 2、CVaR 規則的 87,100 美元（mean7 89,171，−2,072，−2.3%，oracle 的 92.9%，10 折全部為負）；lossy 最佳為 resid_mean7、hist 2、中位數規則的 77,921 美元（mean7 79,460，−1,539，−1.9%，oracle 的 92.6%，10 折中 8 折為負）。
情境平均的 MAE 8.0–8.6 與同參數化的 MSE 模型（8.2–8.5）相同，收益也落在同一水準（rule=mean 與 20_s2/mse_mlp_h2 相差 −14 美元，lossless），符合 000 的線性論證：風險中立單日決策只用到條件期望，生成式分布資訊沒有帶來可測的收益。
CVaR 規則在 lossless 上比 mean 規則高 460 美元（+0.5%，為種子雜訊尺 223 的 2.1 倍，邊緣），與事先預測 P2 相反但仍遠低於 mean7；lossy 的 CVaR 因實作只有無損 LP（再投影到 η=0.95）而退化到 −12%，判「無法判定」。S4 不進入 hold-out 比較。

## 一、方法

- 器材量的物理量：rollout 的總實際淨收益（美元，realized DA price × 排程，SoC 跨日承接）
- 真值／比較對象的物理量：同一個 rollout 程式算出的 mean7 地板、完美預知 oracle、同參數化 MSE 模型的總實際淨收益（美元）
- 同一種物理量嗎：是
- 若否，合法的統計量是：不適用

## 二、資料

- 樣本數：n = 9 組擴散設定 × 10 折 × 2 種子（180 次訓練，每次 1,500 epochs）；每折測試 28–30 天連續 rollout，共 282 個 dev 天；每天抽 K=64 條情境
- 覆蓋度：dev 10 個區塊涵蓋 1 月到 12 月（扣除 3 個 hold-out 區塊），每個區塊都被評過
- 分母／虛無的分布形狀：最佳設定種子平均相對 mean7 的逐折差（美元）：lossless（diff_resid_mean7_h2_cvar_16a8ead2）[−751, −239, −49, −104, −63, −232, −245, −219, −24, −146]、lossy（diff_resid_mean7_h2_median_67952570）[−832, −156, 6, −91, −97, −217, −95, −90, 92, −60]（results/40_s4/audit_stats.json 對 results/00_headroom/headroom.json 的 mean7）
- 退化檢查：sd = 208.8（lossless）／252.3（lossy），最大相鄰間隔 = 505.9／615.0，主群 sd = 89.36／88.34
- 多峰判定：是（postflight shape：最大間隔 ÷ 主群 sd = 5.66 > 臨界值 3.22，lossless；lossy 6.96 > 3.22）。孤立的那個值都是 fold 0（2024 年 1 月，資料開頭的價格水準轉換；該折情境平均 MAE 25 vs 其他折 5–7），其餘 9 折為主群。多峰時 sd 不是尺度：依預先註冊，尺度改用「種子雜訊尺」（同設定兩種子總收益差的中位數：223 美元 lossless／348 美元 lossy，results/40_s4/audit_stats.json）與「mean7–oracle 差距」；而且 lossless 10 折全負、lossy 8 折負，判定不依賴 sd。

## 三、背景

- 這個結論必須與下列先前結果／文獻相容：
  - 000 預先註冊的線性論證（收益對排程線性，風險中立單日決策只需條件期望）：相容，rule=mean 的擴散模型（diff_resid_mean7_h2_mean_df02bac6：86,639／77,829）與同參數化 MSE 模型（mse_mlp_h2_c34be914：86,654／76,938）lossless 相差 −14 美元；lossy 高 891 美元（+1.2%，2.6 倍種子雜訊尺），略超過 P1 的 1% 門檻，但兩者都低於 mean7 1.9%–3.2%。
  - Rasul et al. 2021（TimeGrad）／Tashiro et al. 2021（CSDI）：相容，簡化為 24 維向量 DDPM 後情境平均的 MAE（8.1）與點預測模型相同，表示生成模型有收斂到可比的條件期望（G2：8.0–8.6 < 2 × mean7 MAE 10.6 = 21.2，results/06_diagnostics/diagnostics.json）。
  - Chenreddy & Delage 2024／Yeh et al. 2025（穩健／保形 DFL）：待定——CVaR 規則在 lossless 上比 mean 規則高 460 美元（+0.5%，2.1 倍雜訊尺），方向與文獻一致但幅度在邊緣，且仍低於 mean7；lossy 版本沒有正確實作（見六）。
  - 010 稽核的發現（只有 today_linear head 的 Transformer 超過 mean7）：相容，EpsNet 去噪器是 MLP 式架構、沒有每小時 token 結構，收益落在 MLP 家族（86.0k–87.1k）。
  - results/06_diagnostics/diagnostics.json（低 MAE 不等於高收益）：相容，擴散模型 MAE 8.1 < mean7 10.6 但收益低 2.3%。
  - 預先預測 P3（resid_mean7 優於 mean 參數化 > 1%）：方向對、幅度錯——h2 的 rule=mean 比較：+178 美元（lossless，+0.2%）／+311（lossy，+0.4%）（diff_resid_mean7_h2_mean_df02bac6 vs diff_mean_h2_mean_c7204c7d），判「無差異」。

## 四、邏輯

1. 九組擴散設定都在同一套折、同一個 rollout、同一個 LP/MILP 下評估，只有預測器與情境規則不同 → 收益差只能來自預測器／規則（證據：bess/cv.py、bess/diffusion.py、results/40_s4/diff_resid_mean7_h2_cvar_16a8ead2/config.json、results/ledger.jsonl）
2. 九組設定的 dev 總收益全部低於 mean7（lossless 86,009–87,100 vs 89,171；lossy 69,196–77,921 vs 79,460），最佳設定 lossless 10 折全負、lossy 8 折負，差距 −2,072／−1,539 遠大於 2 倍種子雜訊尺（446／696）→ 判「不採用」（證據：results/aggregate_dev.csv、results/40_s4/audit_stats.json、results/40_s4/diff_resid_mean7_h2_cvar_16a8ead2/summary.json、results/40_s4/diff_resid_mean7_h2_median_67952570/summary.json、results/00_headroom/headroom.json）
3. rule=mean 擴散模型與同參數化 MSE 模型 lossless 相差 −14 美元（< 雜訊尺）、情境平均 MAE 相同 → 生成式分布資訊在風險中立單日決策上沒有帶來可測增益，P1（lossless）成立；lossy 的 +891 略超 1% 但仍低於 mean7，不改變判定（證據：results/40_s4/diff_resid_mean7_h2_mean_df02bac6/summary.json、results/20_s2/mse_mlp_h2_c34be914/summary.json、results/40_s4/audit_stats.json）
4. lossy 的 CVaR 規則收益 69,813（−12%）：bess/diffusion.py 的 cvar_lp 只有無損 LP（無 η），lossy 時把無損解投影到 η=0.95 的可行域，等於用錯誤的電池模型排程 → 此格「無法判定」，不是 CVaR 的性質（證據：bess/diffusion.py、results/40_s4/diff_resid_mean7_h2_cvar_16a8ead2/summary.json）

## 五、尺度

- 本效應：最佳擴散設定相對 mean7：−2,072 美元（lossless，−2.3%）／−1,539 美元（lossy，−1.9%）；相對種子雜訊尺 223／348 美元為 9.3×／4.4×
- 同批資料裡已知可偵測的效應：mean7 與完美預知 oracle 的差距 4,546 美元（lossless）／4,686 美元（lossy）；010 稽核的 tf_03 相對 mean7 +708／+1,069
- 比值：0.46（lossless，方向為負）／0.33（lossy，方向為負）——S4 相對 mean7 倒退了 forecasting 可爭取空間的 33%–46%

## 六、不能宣稱

- 不能說分布資訊無用：只能說在風險中立、單日、本資料（254 天訓練樣本）上沒測到收益差異。
- 不能說 CVaR 在 lossy 上較差：lossy 的 cvar_lp 沒有實作 η（無損解投影），該格無法判定；lossless 的 +0.5% 也只在雜訊尺邊緣。
- 不能說「擴散模型預測較準」：情境平均 MAE 與 MSE 模型相同；而且 fold 0（1 月）的 MAE 25 顯示 resid_mean7 參數化在價格水準轉換時不穩。
- 不能把 dev 數字當 hold-out 表現；S4 沒有進入 hold-out。
- 不能說 TimeGrad／CSDI 類完整架構也會失敗：本實驗是 24 維向量 DDPM 的簡化版，沒有跨日自回歸。
