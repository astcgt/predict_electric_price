# 010_S1_PTO 結論稽核

**稽核時間**：2026-12-07 01:06 (+0800)
**對應預先註冊**：results/010_S1_PTO_PREREGISTRATION.md
**判定**：採用

## 結論句

在 dev 10 折 CV（282 天連續 rollout）上，只有「today_linear head」的 Transformer（每小時 token 直接讀出該小時價格）超過 mean7 地板：最佳 tf_03（hist 2、d128、3 層、MSE、100 epochs）lossless 89,879 美元（mean7 89,171，+708，+0.8%，oracle 的 95.9%）、lossy 80,529 美元（mean7 79,460，+1,069，+1.3%，oracle 的 95.7%）；2 種子 ensemble 89,899／80,564。
decoder head、flat_mlp head、MLP、N-BEATSx-lite、ridge、LightGBM 全部低於 mean7（最佳 ridge 88,799／79,209），而它們的 MAE（7.0–8.6）都比 mean7（10.6）低：MAE 排名與收益排名脫鉤。
lossless 的 +708 小於 2 倍種子雜訊尺（2×508=1,016），依預先註冊判「無差異」；lossy 的 +1,069 略高於 2 倍雜訊尺且 10 折中 9 折為正，判「採用」；S1 代表設定選 tf_03 進入 hold-out 比較。

## 一、方法

- 器材量的物理量：rollout 的總實際淨收益（美元，realized DA price × 排程，SoC 跨日承接）
- 真值／比較對象的物理量：同一個 rollout 程式算出的 mean7 地板與完美預知 oracle 的總實際淨收益（美元）
- 同一種物理量嗎：是
- 若否，合法的統計量是：不適用

## 二、資料

- 樣本數：n = 68 組神經設定 × 10 折 × 2 種子（1,360 次訓練）+ 20 組 ridge/LightGBM 對照 × 10 折 + 8 組 ridge 殘差對照；每折測試 28–30 天連續 rollout，共 282 個 dev 天
- 覆蓋度：dev 10 個區塊涵蓋 1 月到 12 月（扣除 3 個 hold-out 區塊），每個區塊都被評過
- 分母／虛無的分布形狀：tf_03 種子平均相對 mean7 的逐折差（美元）：lossless [5, −68, 277, 75, 177, 148, −5, 82, 34, −18]、lossy [171, 9, 283, 47, 129, 73, 115, 135, 115, −8]（results/10_s1/tf_03_6a838dfd/summary.json 對 results/00_headroom/headroom.json 的 mean7）
- 退化檢查：sd = 104.3（lossless）／84.4（lossy），最大相鄰間隔 = 99.5／112.5，主群 sd = 75.4／1.37
- 多峰判定：否（lossless，postflight shape：最大間隔 ÷ 主群 sd = 1.32 < 臨界值 3.55；lossy 另算為「是」：82.1 > 3.55，但那是四個值 114.5–134.5 緊貼造成主群 sd 退化到 1.37 的假象，見 results/10_s1/audit_stats.json）。依預先註冊，尺度不用這個 sd，而用「種子雜訊尺」（同設定兩種子總收益差的中位數 508 美元；results/10_s1/audit_stats.json）與「mean7–oracle 差距」。

## 三、背景

- 這個結論必須與下列先前結果／文獻相容：
  - 組員 Exp05（1 天歷史優於 7 天）：相容，today_linear 組內 hist 1／2 的平均 89,605／89,732 高於 hist 7 的 89,348，但差距在雜訊內（無差異）。
  - 組員 Exp04/06（淺 Transformer 較好、深度無益）：相容，最佳為 3 層、100 epochs；1 層與 4 層皆未更好（11_s1b／12_s1c 再測）。
  - 組員 Exp07（Transformer 較長訓練＋cosine 較好）：矛盾—本實驗最佳是 100 epochs（cosine），400 epochs 的設定沒有更好。處理：在 12_s1c 以 50／100／150 epochs 重測，報告中改寫為「epoch 數與架構交互，不能單獨說越長越好」。
  - 組員 Exp09（Transformer ensemble 收益最高、種子 3–4 個飽和）：相容，2 種子 ensemble 對種子平均的中位數增益 +0.84%（lossless）／+0.88%（lossy）。
  - 00_headroom（mean7 已達 oracle 95%）：相容，所有設定落在 86%–96%。
  - results/06_diagnostics/diagnostics.json（MSE 模型 top-2 小時命中率低於 mean7）：相容，解釋為何低 MAE 不等於高收益。

## 四、邏輯

1. 每一個設定都在同一套折、同一個 rollout、同一個 LP/MILP 下評估，只有預測器不同 → 收益差只能來自預測器（證據：bess/cv.py、results/10_s1/*/config.json、results/ledger.jsonl）
2. 七個超過 mean7 的設定全部是 today_linear head，25 個 decoder/flat_mlp 設定全部低於 mean7，且 MLP/N-BEATS/ridge/LightGBM 也低於 mean7 → head 的歸納偏置（每小時 token 對應每小時價格）是超過 mean7 的必要條件（證據：results/aggregate_dev.csv、results/10_s1/tf_03_6a838dfd/summary.json、results/00_headroom/headroom.json、results/10_s1/audit_stats.json）
3. tf_03 的逐折差 lossless 7/10 折為正、lossy 9/10 折為正，但 lossless 總增益 708 < 2×508 → lossless 判無差異、lossy 判採用（證據：results/10_s1/tf_03_6a838dfd/summary.json、results/aggregate_dev.csv）

## 五、尺度

- 本效應：tf_03 相對 mean7：+708 美元（lossless，+0.8%）／+1,069 美元（lossy，+1.3%）；相對種子雜訊尺 508 美元為 1.4×／2.1×
- 同批資料裡已知可偵測的效應：mean7 與完美預知 oracle 的差距 4,546 美元（lossless）／4,686 美元（lossy）；ridge 與 mean7 的差距 −372／−251
- 比值：0.16（lossless）／0.23（lossy）——S1 只拿回 forecasting 可爭取空間的 16%–23%

## 六、不能宣稱

- 不能說 S1 在隱藏測試集上一定優於 mean7：dev 的 lossless 增益在雜訊內，且隱藏集可能是另一年。
- 不能說「Transformer 比 MLP 準所以收益高」：收益差來自 head 的歸納偏置與小時排序，不是 MAE。
- 不能把 dev 最佳設定的 95.9% 當成最終表現（選擇偏差）；最終比較只用 hold-out。
- 不能說 decoder head 永遠較差：只在 254 天訓練樣本、本架構下較差。

## 附錄 A（2026-12-07 02:24 (+0800)）：第二、三階段精修（11_s1b、12_s1c）的結論與事先預測核對

**結論句（附錄）**：在 tf_20 附近的 24 組局部搜尋（11_s1b）與 today_linear 固定的 16 組搜尋（12_s1c）都沒有把 S1 家族推出雜訊範圍：11_s1b 最佳 s1b_06（hist 3）89,691／80,521 美元，比 tf_20 高 306／307（+0.34%／+0.38%，小於 11_s1b 的 2 倍種子雜訊尺 672／492）；12_s1c 最佳 s1c_09（4 層、dropout 0.2、150 epochs）89,934／80,608 美元，比 tf_03 高 55／79（+0.06%／+0.10%）。
12 組 today_linear＋mean 參數化的 11_s1b 設定全部落在 89,360–89,691／80,177–80,521（oracle 的 95.4%–95.7%），12_s1c 除 s1c_10 外 15 組落在 89,608–89,934／80,149–80,608：**這個家族的 dev 上限約在 oracle 的 96%，超參數在此範圍內的選擇在雜訊內**；S1 的 hold-out 代表維持 tf_03（dev 排名由 000 規則決定時，s1c_09 名目最高，兩者差 55 美元 < 種子雜訊尺 75）。
事先預測核對：P6（11_s1b 最佳優於 tf_20 < 1%）對；P7（resid_mean7 在此架構「無差異」）**錯**——s1b_02（resid）比 s1b_00（mean）低 4,263／4,790 美元（−4.8%／−6.0%），且 resid 設定的種子 sd 76–1,150，是不穩定的參數化（fold 0 的 1 月水準轉換再次是主因：−2,495）；P8（12_s1c 最佳優於 tf_03 < 0.5%）對。
Exp07 的再測：epochs 50／100／150（s1c_01／s1c_00／s1c_02）為 89,913／89,879／89,852（lossless）與 80,252／80,529／80,574（lossy），差距 < 2 倍種子雜訊尺（150／100）→「無差異」，報告寫為「50–150 epochs 皆可，沒有越長越好」。decoder head 再次全部低於 mean7（11_s1b 的 7 組 decoder：84,296–86,192），與主文第二步一致。

- 證據：results/11_s1b/audit_stats.json、results/12_s1c/audit_stats.json、results/aggregate_dev.csv、results/10_s1/tf_03_6a838dfd/summary.json
- 附錄的尺度：11_s1b 種子雜訊尺 336／246 美元（24 組）、12_s1c 75／50 美元（16 組）；s1b_06 相對 mean7 +520／+1,061（10 折中 6／10 折為正，postflight shape 否：1.79／2.10 < 3.22）；s1c_09 相對 mean7 +763／+1,148（7／9 折為正，shape 否：1.86／1.58 < 3.22）
- 附錄不能宣稱：不能說 s1c_09 優於 tf_03（差 55 美元）；不能說 hist 3 優於 hist 2 或 7（差距在雜訊內）；不能把 resid_mean7 的失敗外推到 MLP（020 的 MLP 用 resid 配 DFL 是有效的）。
