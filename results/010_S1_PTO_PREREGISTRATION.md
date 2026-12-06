# 010_S1_PTO 的預先註冊

寫成時間：2026-12-07 00:15 (+0800)。**本檔在跑任何會產生結論的運算之前寫完並 commit。**

## 問題與為什麼要問
S1 = 預測後最佳化（PTO，以預測準確度訓練）。問：在 dev 10 折 CV 上，
(a) 哪一個預測器家族（ridge／LightGBM 對照、MLP、N-BEATSx-lite、Transformer 編碼器＋三種 head）給最高的 rollout 收益；
(b) 組員提出的 decoder head（24 個小時 query 做 cross-attention）與 prediction head 變體是否優於組員原本的 today_linear head；
(c) 歷史天數 1／2／7 哪個最好（重測組員 Exp05）。
為什麼：00_headroom 顯示 mean7 餵 LP 已達 oracle 的 95%，forecasting 全部可爭取的空間只有約 3–5%，所以要先知道預測器之間的差距是否大於種子雜訊。

## 資料與構築（事先寫死）
同 000：dev 10 折 leave-one-block-out，每折訓練 254 天、測 28–30 天連續 rollout；hold-out 三區塊不碰。
搜尋空間（隨機抽樣、事先寫在 scripts/10_s1_configs.py）：ridge 12 組、LightGBM 8 組、MLP 24 組、Transformer 32 組、N-BEATSx-lite 12 組；每組 2 個種子（0,1）。
訓練固定 epoch 數（cosine 排程，無 early stopping），epoch 數本身是超參數。排程器一律 LP（lossless）／MILP（lossy），終端價值 0。

## 讀數（事先寫死）
主讀數：dev 10 折總收益（美元）之種子平均，lossless／lossy 分開；次讀數：種子 ensemble 的總收益、24h MAE。
雜訊尺：同一設定兩個種子的總收益差（跨所有設定取中位數）。

## 尺規驗證（七關）
**V1 量綱**：美元收益，與目標同量。
**V2 虛無非退化**：對照 mean7 的逐折收益有變異（00_headroom 已確認：5828–11119）。
**V3 虛無形狀**：設定之間的收益分布預期單峰、略左偏（少數訓練失敗的設定很差）；用種子差當雜訊尺，不用常態假設。
**V4 可達性**：上界為 oracle_full（dev lossless 93,717／lossy 84,146），下界為 mean7（89,171／79,460）；可達範圍明確，由 00_headroom 事先界定。
**V5 可比性**：同折、同 rollout、同求解器；只有預測器不同。
**V6 複合分數**：不適用。
**V7 尺度對比**：mean7 與 oracle 的差距（lossless $4,546、lossy $4,686）為已知可偵測效應。兩個設定差距若小於種子雜訊尺的 2 倍，判「無差異」。

## 閘門與判準
- G1：每一折每一個種子的 rollout 全部可行（Runner 用 validate 複查）。
- G2：至少一個神經預測器的 dev 總收益 > mean7 對照；否則 S1 宣告「神經預測器沒有超過 naive 對照」，不挑最佳設定。
- 判準詞彙：採用／不採用／無差異／無法判定（見 000）。

## 背景一致性
- 組員 Exp05（1 天歷史最好）：待定，本實驗以 hist_days ∈ {1,2,7} 重測。
- 組員 Exp04/06（淺 Transformer 較好、深度無益）：待定，layers ∈ {1,2,3}。
- 組員 Exp07（Transformer 較長訓練＋cosine 較好）：相容，本實驗用 cosine 並把 epochs 當超參數。
- 00_headroom（mean7 已達 95%）：相容，預期所有可用的預測器落在 95%–99% 之間。

## 事先預測（對錯都記）
- P1：最佳神經預測器 dev lossless 總收益落在 oracle 的 96%–98.5%（$90.0k–$92.3k）。
- P2：ridge／LightGBM 對照與最佳神經預測器差距 < 2%。
- P3：decoder head ≥ today_linear head（差距 < 1%，屬「無差異」的機率高）。
- P4：hist_days=1 或 2 優於 7（與 Exp05 相容）。
- P5：種子 ensemble 比單一種子平均高 0.3%–1%。

## 不可以用來說的話
- 不能把 dev CV 最佳設定的收益當成 hold-out 或隱藏測試的表現（選擇偏差）。
- 不能用 MAE 排名宣稱收益排名。

## 輸出
results/10_s1/<name>_<hash>/{config.json, dev_fold_*_seed*.json, summary.json}；ledger 行 exp=10_s1。

## 附錄 A（2026-12-07 00:38 追加，於第二階段運算前 commit）：S1 第二階段精修
第一階段跑到 268/1360 時，唯一超過 mean7 的設定是 tf_20（Transformer、hist 7、d128、2 層、today_linear head、dropout 0、MSE、wd 1e-2、lr 3e-4、200 epochs）：
lossless 89,385（ens 89,601）vs mean7 89,171；lossy 80,214（ens 80,390）vs 79,460。
第二階段（11_s1b，scripts/11_s1b_configs.py）在 tf_20 附近做局部搜尋：hist {3,5,7}、d_model {64,128,256}、layers {1,2}、
head {today_linear, decoder}、dropout {0, 0.1}、epochs {200, 400}、target_mode {mean, resid_mean7(+zero_init)}、wd {1e-2, 1e-1}，
共 24 組、2 種子。事先預測：P6 精修的最佳設定優於 tf_20 的幅度 < 1%（已接近此家族的上限）；P7 resid_mean7 參數化在這個架構上「無差異」（attention 已能自行做 7 天平均）。

## 附錄 B（2026-12-07 00:51 追加，於第三階段運算前 commit）：head 的發現與 S1 第三階段
10_s1 跑到 57/68 時，所有超過 mean7 的設定（tf_03、tf_28、tf_11、tf_02、tf_20、tf_16、tf_23）**全部使用 today_linear head**；
所有 decoder 與 flat_mlp head 的 Transformer 都在 82k–87k（低於 mean7）。P3（decoder ≥ today_linear）**錯誤**：
per-hour token head（第 t 小時的價格只由第 t 小時的 token 讀出）才是對的歸納偏置。
最佳三組（tf_03：hist 2、d128、3 層、dropout 0.1、MSE、100 epochs；tf_28：hist 1、huber；tf_11：hist 1、d32）都是 3 層、100 epochs。
第三階段（12_s1c，scripts/12_s1c_configs.py）：today_linear 固定，hist {1,2,3}、layers {3,4}、d_model {64,128}、dropout {0.1,0.2}、
epochs {50,100,150}、loss {mse,huber1}、lr 3e-4、wd 1e-2，共 16 組、2 種子。預測 P8：最佳設定優於 tf_03 的幅度 < 0.5%（家族上限已近）。
