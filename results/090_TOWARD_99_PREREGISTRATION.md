# 090_TOWARD_99 的預先註冊

寫成時間：2026-12-07 05:35 (+0800)。**本檔在跑任何會產生結論的運算之前寫完並 commit。**
（更正：原稿此行的分鐘數誤植為晚於加入本檔之 commit 540a7ba 的時間；preflight C3 抓到後於第二次 commit 更正數字，協定內容一字未改。24 小時停止時鐘以 540a7ba 的 commit 時間起算。）

## 問題與為什麼要問
組員 2026-12-07 的指示：評分用老師的未知測試集，要檢查是否 overfit；問超參數是否都搜尋過、RL／MoE／embedding 是否試過、LP／DP 是否試過；
「根據文獻／GitHub 還可以再優化的方向」全部試、並與其他方法做多路組合；**目標是 oracle 的 99%**，沒達到前持續嘗試。
000–080 的結果：dev 上最佳（tl_spo）是 oracle 的 96.3%／96.1%，mean7 95.1%／94.4%；hold-out 上整個場面在 mean7 ±1.5% 內、84 天分不出 1% 的差距。
本註冊把「持續嘗試」變成一個有停止規則、有巢狀選擇、不會把 hold-out 當調參集的程序，並先量「99% 在這份資料的資訊集合下到底可不可達」。

## 資料與構築（事先寫死）
- 資料、區塊、dev 10 折、hold-out 區塊 {3,7,11} 與 000 相同；成員與候選一律在 dev 上訓練、選擇。
- **99% 的計分用巢狀 dev 分數，不用 hold-out**：對每個 dev 折 j，用其他 9 折的 seed-mean 總收益在候選池裡選最好的設定，再用該設定在折 j 的分數；10 折相加 = 「巢狀總收益」。目標：巢狀總收益 ≥ 0.99 × dev oracle（lossless 92,780；lossy 83,305；現況 tl_spo 原始 dev 90,251／80,851，距離 ≥ 2,529／2,453）。
- 每一輪的雜訊尺 Y_round = max(100, 2 × 該輪所有設定 |seed0 − seed1| 的中位數)。候選「有效」的條件：巢狀增益（相對現任 tl_spo，同一套巢狀程序）≥ Y_round。
- **hold-out 只再看一次**（第二次看，會如實記錄）：每個電池最多 6 個進入者 = 各輪「有效」或巢狀分數最高的新候選（最多 4 個）+ 現任提交 + tf_03 參考；挑選規則照 000 附錄 C（D = 進入者中 dev 總收益最高者；只有成對 CI 整個 > 0 才換；方向檢查）。
- **停止規則**：最多 3 輪（R1 超參數＋輸入／embedding＋MoE 模型＋新損失；R2 RL／ES＋gate-MoE＋多路組合＋前向鏈檢查；R3 只對 R1／R2 有效者做細化），或自本檔 commit 起 24 小時，先到者為準；**兩輪連續沒有候選達到 Y_round 即提前停止**。停止時明確報告離 99% 的距離（美元與可達性曲線上的「預測誤差需再砍幾成」）。
- **重現閘門 G0**：任何特徵／模型程式修改後，舊設定（tf_03、tl_spo_a0）用「存好的檢查點 + 新程式」重算 dev 折總收益，必須與存檔相差 ≤ 0.01 美元（deploy 與 90_full 共用同一條 obs_to_inputs），否則不排任何新工作。
- 子實驗：
  - **A 一般化／overfit 檢查**（CPU／少量 GPU）：A1 dev→hold-out 的增益縮水與 Spearman 等級相關（有 dev 總收益的候選）；A2 樣本內 vs 樣本外：90_full 模型在 hold-out 84 天的樣本內收益（verify 印的 31,819／29,147）對 85 的樣本外 31,274／28,735，以及 tf_03／tl_spo／s1c_09 的 dev 折檢查點在自己訓練折 vs 測試折的日均收益；A3 對已存的 219 組 dev 設定做巢狀選擇（每折用其他 9 折選），對固定 tf_03 與對原始 dev 最佳；A4 hold-out 第 48–49 天附近的懸崖日：各候選當天的預測與排程；A5 tl_spo_a0 與提交組合的仿射壓力測試（070 的 ×0.7、×1.5、+20、+50）；A6 前向鏈折（只用測試區塊之前的 dev 區塊訓練，測試區塊 = dev 區塊中序號 ≥ 第 4 個者）對 tf_03、tl_spo_a0、s1c_09、mean7。
  - **B 可達性上界**（CPU）：B1 殘差縮放曲線：price_hat(k) = 真值 + k·(OOF 預測 − 真值)，k ∈ {0,0.1,…,1}，tf_03 與 tl_spo 的 dev ens OOF；找到 99% 的 k*；B2 iid 高斯雜訊 σ ∈ {1,2,3,5,8,12} $/MWh 的收益曲線；B3 逐日分解：oracle − tl_spo 的差距有多少集中在最差 5%／10%／20% 的天；B4 最高 2／最低 2 小時的命中率（預測 vs 真值）。
  - **C 超參數搜尋**（GPU）：隨機搜尋，DFL today_linear 家族 64 組、MSE 家族 32 組，2 種子 10 折；空間：d_model {64,128,256}、layers {1,2,3,4}、nhead {4,8}、ff_mult {2,4}、dropout {0,0.1,0.2,0.3}、wd {1e-4,1e-2,1e-1}、lr {1e-4,3e-4,1e-3}、epochs {50,100,200}、batch {16,32,64}、hist_days {1,2,3}、input_noise {0,0.05}、target_mode {mean, resid_mean7}、zero_init {0,1}；DFL 另加 loss {spo, pfyl}、dfl_alpha {0,0.25,0.5}、dfl_eta {1.0,0.95}、dfl_sigma {2,5}、dfl_tau 5。前 8 名以 3 種子重跑。計分用巢狀程序。
  - **D MoE**：D1 模型層：TokenTransformer 的 FFN 換成 MoE（n_experts {4,8}、top-k {1,2}、負載平衡輔助損失 0.01），MSE 與 DFL 各試；D2 成員層：以日曆＋extra＋波動度特徵的 softmax 閘門對成員 OOF 預測加權，閘門用 SPO+（lossless／lossy 各自的 DP）訓練、ridge 正則，折內巢狀（閘門用 9 折 OOF 訓練、第 10 折評估）。
  - **E 輸入／embedding**：E1 今日小時 token 加入逐小時基線通道（mean7_h、std7_h、median7_h、昨日價 _h、淨負載異常 fc_h − mean7 fc_h）；E2 月／星期／假日的學習型 embedding 加到所有 token；E3 歷史價 token 的逐日 RevIN 正規化；E4 4 小時 patch token；E5 Fourier 小時特徵；E1+E2+E3 合併。MSE 與 DFL 各試。
  - **F RL／ES**：F1 PPO（高斯策略輸出 24 維動作 → torch_project 投影；報酬 = 實際收益；7 天 episode；3 種子；閘門：訓練回報上升）；F2 PPO 的動作改為「價格信念」c_hat，決策 = DP(c_hat)，報酬 = 實際收益；F3 CMA-ES 在 tl_spo 預測上調 24 個逐小時偏移 + 7 個星期尺度 + 1 個全域尺度，以訓練折收益為目標、折內巢狀。S3 是收益反向傳播的直接策略，不是策略梯度 RL——本輪 F1／F2 才是。
  - **G 文獻方向**：G1 排序損失（小時配對 hinge，權重 |Δprice|，與 MSE 混合 λ ∈ {0.3,1}）；G2 PyEPO 式 NCE 與 pairwise LTR 決策損失（解池 = 同批真值價格的 DP 解）；G3 7 天逐小時仿射重校正包裝（ridge、shrink）；G4 lossy 的樣本平均 MILP（K=16 殘差自助情境，期望收益）；G5 搜尋 C 內含 dfl_eta=0.95 的 lossy 專用 DFL。**不跑**：ADP 終端價值（S5 的短視上界只有 0.4–0.7%）、robust／conformal 門檻（080 Q3 的門檻全為負）。
  - **H 多路組合**（CPU）：成員 = {tf_03, tl_spo, C 最佳, D1 最佳, E 最佳, G1/G2 最佳, F3 調整版, mean7, 同日型} 的 3–5 路單形格點（步長 0.25）＋ D2 閘門 ＋ 收益訓練的堆疊；巢狀計分。
  - LP／MILP／DP：已是精確解（000 G2：DP 對 LP 差 1.1e-13 美元）；本輪不再做求解器實驗，只做 G4 的情境 MILP。

## 讀數（事先寫死）
- 主讀數：dev 10 折總實際淨收益（美元），seed-mean 與 ens；**巢狀總收益**為各輪的主比較量；lossless／lossy 分開。
- 次讀數：oracle 比例；MAE 只做參考。B 的讀數是「收益／oracle」對 k 或 σ 的曲線與 k*、σ*。
- hold-out（第二次看）：84 天每日收益成對差的 moving-block bootstrap 95% CI（L=7、2000 次），同 000。

## 尺規驗證（七關）
**V1 量綱**：讀的是美元的實際淨收益；可達性曲線的 k 是「保留多少比例的預測誤差」，對應的讀數仍是美元收益。
**V2 虛無非退化**：候選之間逐折差有變異；巢狀選擇在每折可能選到不同設定，不是常數。
**V3 虛無形狀**：逐折差用 postflight shape 判多峰；逐日差右偏，用 block bootstrap。
**V4 可達性**：99% 門檻由 oracle 界定，不由候選界定；巢狀分數可能低於現任（最壞情況可測到，不循環）；B 的 k* 由真值與 OOF 殘差構成，與候選無關。
**V5 可比性**：同折、同 rollout、同 LP/MILP；巢狀程序對所有候選一樣；搜尋 C 的每組設定同種子數。
**V6 複合分數**：不適用。
**V7 尺度對比**：已知可偵測效應 = mean7–oracle 差距（dev 4,546／4,686）與 21_s2b 的 DFL 增益 +372／+323；候選巢狀增益 < Y_round 判「無差異」。

## 閘門與判準（對照不過就作廢，提前結束、不看主結果）
- G0 重現閘門（上文）。G1 所有排程可行。G2 RL：訓練回報前 5 個 epoch 均值 < 後 5 個，否則該 RL 設定作廢。G3 oracle ≥ 每個候選。
- G4 巢狀程序健全性：對 219 組已存設定，巢狀總收益 ≤ 原始 dev 最佳（否則程式錯）。
- 判準：輪內「有效」= 巢狀增益 ≥ Y_round；最終「採用／無差異／不採用」仍以 hold-out 第二次看的 000 規則（CI 不含 0 且 ≥ 2%）。「達到 99%」= 巢狀總收益 ≥ 0.99 × dev oracle，兩個電池分開判。

## 背景一致性（這個預測要對得上誰）
- results/000_STUDY_DESIGN_CONCLUSION_AUDIT.md：相容，hold-out 分不出 1% 的差距，所以本輪的主計分改用巢狀 dev。
- results/080_QUANT_COMBO_CONCLUSION_AUDIT.md：相容，兩路組合在雜訊內；本輪的多路組合預期也在雜訊內，除非新成員本身有效。
- results/010 稽核（S1 家族飽和於 oracle 96%）：相容，超參數搜尋預期不超過 Y_round。
- results/030 稽核（直接策略全低於 mean7）：相容，策略梯度 RL 預期更差（取樣效率低於收益反向傳播）。
- Lago et al. 2021（epftoolbox；每日重校正）：待定，G3 是其 7 天窗版本。
- Tang & Khalil 2022（PyEPO：NCE／LTR 與 SPO+ 表現接近）：相容，G2 預期與 SPO+ 在 Y_round 內。
- Shazeer et al. 2017／Fedus et al. 2022（MoE 在大資料上有效）：待定，本資料只有 254 個訓練日，預期 MoE 無增益。

## 事先預測（對錯都記）
- P1 可達性：達到 99% 需要 k* ≤ 0.35（預測誤差至少砍 65%）；iid 雜訊 σ* ≤ 3 $/MWh（現在 tf_03 MAE 6.8、mean7 10.6）。
- P2 巢狀選擇 219 組設定的總收益在固定 tf_03 的 ±300 內；原始 dev 最佳 − 巢狀 ≥ 200（贏者詛咒）。
- P3 超參數搜尋沒有候選達到 Y_round。
- P4 E1 逐小時基線通道是最可能的正向項：DFL 版巢狀增益 0 到 +500，未必達 Y_round。
- P5 D1 MoE 模型與稠密版差距 < Y_round；D2 閘門相對最強成員 ≤ +150。
- P6 F1 PPO 比 mean7 低 > 1,000；F2 ≤ tl_spo；F3 在 ±Y_round 內。
- P7 G1／G2 在 tl_spo 的 ±Y_round 內；G3 與 O2 一樣無差異；G4 對 lossy ±100。
- P8 前向鏈折：學習型模型相對 mean7 的增益比 LOBO 縮水 ≥ 50%。
- P9 樣本內 vs 樣本外：tl_spo 的訓練折日均收益高於測試折 > 1%；90_full 樣本內高 1.7%／1.4%。
- P10 99% 達不到；停止時巢狀總收益離 99% ≥ 2% oracle。

## 不可以用來說的話
- 巢狀 dev 分數不是 hold-out，更不是隱藏測試集；hold-out 第二次看的 CI 帶有「第二次看」的選擇偏差。
- 可達性曲線只說明「在這份資料、這組合法輸入下，誤差要砍多少」，不證明任何方法做得到或做不到。
- 不能說「RL 不適用」：只能說本輪的 PPO 設定與預算下沒有超過。
- 不能用 MAE 說收益。

## 輸出
- results/90a_generalization/、results/90b_ceiling/、results/90c_hpsearch/、results/90d_moe/、results/90e_embed/、results/90f_rl/、results/90g_lit/、results/90h_combo/、results/91_holdout2/（第二次 hold-out）；
- 各輪紀錄 results/90_rounds.json（候選、巢狀分數、Y_round、有效與否、停止判定）；
- results/090_TOWARD_99_CONCLUSION_AUDIT.md；report/REPORT.md 加 Exp23+。


## 修訂 1（2026-12-07 07:45 (+0800)；此時 R1 的 90e／90d／90g 與 96 組超參數中的 75 組已看過，90h 基礎組合已看過，PPO 未跑）
使用者問「有嘗試變成圖然後用 CNN 嗎」——兩階段都沒有卷積模型。加入子實驗 **I 卷積／影像編碼**（算在 R2，計分與其他候選完全相同：巢狀 dev、Y_round、相對現任 tl_spo）：
- I1 歷史網格當圖：(k+1 列 × 24 行 × 4 通道 [淨負載預測、實際淨負載、電價、今日遮罩]) 的 2D CNN（3×3 ×2 → (k+1)×1 收合天軸 → 逐小時 1D 頭），k ∈ {7, 3}；
- I2 Gramian Angular Summation Field（Wang & Oates 2015）：168 小時電價、168 小時淨負載預測、「前 144 小時預測＋今日 24 小時預測」各轉一張 168×168 GASF 圖 → 3 通道 strided CNN → 4×4 池化 ＋ 昨日電價與今日預測原值 → 24 小時；
- I3 1D 擴張卷積（TCN，5 層、擴張 1–16）在 [168 小時歷史 ; 24 小時未來] 序列上，當「有卷積但不是圖」的對照；
- 每種 MSE 與 SPO+ 各一版；I1／I2 另加 resid_mean7 目標版（影像編碼會丟掉絕對價位）。共 10 組，2 種子 10 折，epochs 100、lr 3e-4、wd 1e-2、batch 32、dropout 0.1（與 S1 家族相同，不另搜超參數）。
- 閘門：G0 重現閘門重跑（models.py 只新增類別，舊路徑不變）；其餘閘門同本文。
- 事先預測 P11：I1／I3 落在 tf_03 ±Y_round 內、低於 tl_spo；I2（GASF）比 tf_03 低 > Y_round（影像丟掉尺度，282 天訓練不足）；沒有一組達到 Y_round。
- 輸出：results/90i_cnn/；R2 計分把 90i_cnn 併入候選池（scripts/90_nested_score.py 的 ROUNDS["R2"]）。
