# 030_S3_POLICY 結論稽核

**稽核時間**：2026-12-07 04:17 (+0800)
**對應預先註冊**：results/030_S3_POLICY_PREREGISTRATION.md
**判定**：不採用

## 結論句

端到端直接學排程的策略網路（S3，16 組 mlp／transformer-decoder 設定 + 8 組 today_linear 設定，各電池自己訓練、2 種子）在 dev 10 折上全部低於 mean7 地板：lossless 最佳 31_s3b/pol_lossless_tf_tl_h1_lr0.001 87,499（oracle 的 93.4%，比 mean7 少 1,673，-1.88%），lossy 最佳 30_s3/pol_lossy_mlp256_h1_w7 78,053（92.8%，少 1,407，-1.77%）；12 組 lossless、12 組 lossy 設定中各有 0／0 組超過 mean7。差距大於 2 倍種子雜訊尺（508）→ 不採用。閘門 G2（訓練收益隨 epoch 上升）在重跑後 320/320（30_s3）與 160/160（31_s3b）個折×種子全部通過；第一次執行因損失少一個負號而被 G2 抓到並作廢重跑（預先註冊附錄 B）。today_linear 骨幹（31_s3b）比原清單最佳多 +440（lossless）／−2,120（lossy），仍低於 mean7。

## 一、方法

- 器材量的物理量：rollout 的總實際淨收益（美元，realized DA price × 排程，SoC 跨日承接），策略原始輸出經逐小時投影後直接執行，不經電價預測
- 真值／比較對象的物理量：同一個 rollout 程式算出的 mean7-PTO 地板、S1 最佳（tf_03）、S2 最佳（21_s2b）與完美預知 oracle 的總實際淨收益（美元）
- 同一種物理量嗎：是
- 若否，合法的統計量是：不適用

## 二、資料

- 樣本數：n = 24 組設定 × 10 折 × 2 種子（每組只訓練並評估自己的電池；480 次訓練）；每折測試 28–30 天連續 rollout，共 282 個 dev 天
- 覆蓋度：dev 10 個區塊涵蓋 1 月到 12 月（扣除 3 個 hold-out 區塊），每組設定每個區塊都被評過
- 分母／虛無的分布形狀：最佳設定種子平均相對 mean7 的逐折差（美元）：lossless（31_s3b/pol_lossless_tf_tl_h1_lr0.001）[−310.8, −71.1, 47.5, 28.3, −206.9, −852.4, −116.8, −97.2, −34.6, −58.5]、lossy（30_s3/pol_lossy_mlp256_h1_w7）[47.8, −39.6, −337.5, −140.5, 48.1, −585.6, −292.4, −66.0, 82.8, −123.9]（results/30_s3/audit_stats.json、results/31_s3b/audit_stats.json 對 results/00_headroom/headroom.json 的 mean7）
- 退化檢查：sd = 262.9（lossless）／210.0（lossy），最大相鄰間隔 = 541.6／248.1，主群 sd = 112.081／148.721
- 多峰判定：是（lossless）／否（lossy）（postflight shape：最大間隔 ÷ 主群 sd = 4.83 ≥ 臨界值 3.22，lossless；lossy 1.67 < 3.22）；判定為多峰的那一側（單一折的離群值）不以 sd 當尺度，sd 沒有被當成任何尺度使用。尺度一律用 010 的種子雜訊尺 508 與 mean7–oracle 差距，不用 sd。

## 三、背景

- 這個結論必須與下列先前結果／文獻相容：
  - PDF §4 第 3 種架構（端到端策略）：相容——實作可行、可訓練（G2 全過），只是收益不及預測後最適化。
  - Donti et al. 2017（任務損失端到端訓練）：相容但有保留——任務損失是對的，但本題的最佳化層（LP/MILP）是精確可解的，端到端用神經網路去「學」一個已經能精確解出的排程，反而放棄了求解器的精確性；S2 的 DFL（保留求解器、只改訓練目標）才是這個文獻在本題的正確用法（results/020_S2_DFL_CONCLUSION_AUDIT.md）。
  - 00_headroom／060 診斷（決策幾乎只取決於小時排序）：相容——策略確實學到「低價充、高價放」的主模式（收益為 oracle 的 93.4%／92.8%，遠高於不動作的 0），但峰值小時的排序精度不及 mean7-PTO。
  - 010 稽核（today_linear head 是唯一有效的 head）：相容——31_s3b 的 today_linear 策略比 mlp／decoder 策略多 +440／−2,120（P4 部分符合／不符合），head 的歸納偏置在策略網路上同樣成立，但不足以補回求解器。
  - 預先註冊附錄 B（第一次執行損失符號錯、收益 ≈ −mean7）：相容——這是閘門 G2 的設計目的；重跑後所有折×種子訓練收益上升且為正（results/30_s3/g2_train_rev.json、results/31_s3b/g2_train_rev.json）。
  - 預先預測對照：P1（最佳落在 mean7 的 −3% 到 +1%）：lossless -1.88% 符合、lossy -1.77% 符合；P2（跨種子 sd > 1% 總收益、大於 S1／S2）：最佳設定種子 sd 167.8（0.192%）／65.2（0.084%）對 tf_03 的 32.2／0.8 與 S2b 的 6.9／41.2，S3 全部設定的種子 sd 中位數 276.7／411.0 → 符合「大於 S1／S2」但未達 1%；P3（window 7 ≥ window 5，差 < 1%）：{"pol_lossless_mlp256_h1_w7 - pol_lossless_mlp256_h1_w5": 163, "pol_lossless_mlp256_h2_w7 - pol_lossless_mlp256_h2_w5": 17}（lossless）、{"pol_lossy_mlp256_h1_w7 - pol_lossy_mlp256_h1_w5": 351, "pol_lossy_mlp256_h2_w7 - pol_lossy_mlp256_h2_w5": 97}（lossy）。

## 四、邏輯

1. 所有 S3 設定都在同一套折、同一個 rollout 下評估，可行性由投影保證，G1 全過 → 收益差只來自策略本身（證據：bess/policy.py、bess/cv.py、results/30_s3/s3_summary_stats.json）
2. G2：每個折×種子的訓練視窗收益從前 10% epoch 到後 10% epoch 都上升且為正（30_s3 320/320，31_s3b 160/160）→ 最佳化沒有失敗，低收益不是訓練 bug（證據：results/30_s3/g2_train_rev.json、results/31_s3b/g2_train_rev.json、scripts/audit_s3_gate.py）
3. 最佳設定相對 mean7 −1,673／−1,407，為種子雜訊尺 508 的 3.3／2.8 倍，12 + 12 組中沒有一組超過 mean7 → 不採用（證據：results/30_s3/s3_summary_stats.json、results/30_s3/audit_stats.json、results/31_s3b/audit_stats.json）
4. 相對 S1 最佳 tf_03（89,879／80,529）差 −2,381／−2,476，相對 S2b 最佳（90,251／80,851）差 −2,753／−2,798 → 端到端策略是五個家族中最低的一組（證據：results/30_s3/s3_summary_stats.json、results/10_s1/tf_03_6a838dfd/summary.json）
5. today_linear 骨幹（31_s3b）相對原清單最佳 +440／−2,120 → head 有幫助但不夠（證據：results/30_s3/s3_summary_stats.json）

## 五、尺度

- 本效應：最佳 S3 相對 mean7 −1,673 美元（lossless，-1.88%）／−1,407 美元（lossy，-1.77%），方向為負
- 同批資料裡已知可偵測的效應：mean7–oracle 差距 4,546（lossless）／4,686（lossy）；tf_03 相對 mean7 +708／+1,069（010 稽核）
- 比值：0.37（lossless，方向為負）／0.30（lossy，方向為負）

## 六、不能宣稱

- 不能說「RL／端到端策略不可行」：只能說在 366 天、解析式策略梯度、150 epoch、本設定清單下低於 mean7。
- 不能把 S3 的低收益歸因於可行性處理：投影層保證可行，G1 全過；差距來自排序精度。
- 不能用第一次（符號錯）的輸出做任何陳述：已全部刪除重跑，只有附錄 B 記錄這件事。
- 不能把 dev 最佳設定的數字當 hold-out 表現；S3 代表仍依 000 規則進 hold-out 作為家族參考。
- 不能說 today_linear 策略「接近」mean7：差距仍是 508 尺的 3.3／2.8 倍。
