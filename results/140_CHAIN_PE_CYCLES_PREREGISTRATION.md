# 140_CHAIN_PE_CYCLES 的預先註冊

寫成時間：2026-12-09 12:03 (+0800)。**本檔在跑任何會產生結論的運算之前寫完並 commit。**

## 問題與為什麼要問
使用者 2026-12-09（第二批）四個要求：
(1) **串接**：先預測明天的淨負荷，再用它預測明天的電價（兩個模型各自最適化），甚至延伸到一週；
(2) **positional encoding**：試相對位置／rotary、拿掉 day_emb、Time2Vec；
(3) **命中率／避免損失**：還有什麼辦法；
(4) **中間波動**（oracle 多做的循環，130 量到佔 regret 約 44%／38%）：前面都試過之後，想辦法有效榨出來。

**寫本檔之前已看過的數字（誠實列出）**：
- 多日耦合天花板（results/00_headroom/headroom.json）：lookahead-1 92,566／83,321；lookahead-2 = lookahead-7 = 全程 oracle 93,717／84,146 → **跨日價值全部在「明天」一天，第 3–7 天為 0**。
- 100-T（results/100_terminal/table.json，/ens）：T0 90,464／81,244；T2 用明天**真實**價格的 DP 價值當終端，λ=0.5 → 90,834／81,524（+370／+280），λ=1 → 88,870／81,065；T3 同日型錨點 λ=0.5 90,312／81,201。Exp18：直接預測明天再解 48h（h2_mse_tf_tl）89,433／80,057，對 24h 版 89,879／80,529。
- 130（results/130_info/table.json，281 天、seed-mean）：lag1（歷史舊一天、負荷預測只有決策日的 = 用「持續性」猜明天負荷的串接）相對 ctrl −869／−881、−834／−819、−999／−1,441；lag1_fc（給明天真實負荷預測 = 完美負荷模型的串接）−23／+29、−165／−147、−240／−138；Y 233／314。
- 明天負荷預測 fc[k+1] 的樸素基準（dev 281 天，MAE MW）：持續性 fc[k] 1,995；7 天平均 2,284；上週同日 2,971；fc 的日內去均值 sd 7,652；官方 fc 對實際負荷的 MAE 947；corr(Δfc, Δprice) 0.49。
- 130 的 regret 拆解（results/130_info/diag.json）：有損充電側 1,741／放電側 336；單桶後剩 1,185／1,280；oracle 多做循環 917／797；現任每天 2.00／1.75 循環、oracle 2.39／1.89；Exp22 Q3 價差門檻 m=+1 −168／−369（只試過正的 m）；06_diagnostics 的預測／真值日內價差比中位數 0.97～1.10。
- 現任 dev 10 折：seed0 90,396／81,248、seed1 90,451／81,235、/ens 90,464／81,244 → Y_cpu = max(100, 2×|seed0−seed1|) = 110.8／100。
- 已存 dfl_44 有 3 個種子（90c_hpsearch）：seed-mean 90,100／80,942、/ens(0,1,2) 90,252／81,071；2 種子 /ens 未算。
- 沒有看過任何 B／C2／C3／D1／D2／A1 的數字。hold-out 不碰。

## 資料與構築（事先寫死）
資料、折、現任、hold-out 不用：同 130。所有 CPU 包裝層都套在現任混合的 dev /ens 折外預測上（lib100.Blend），10 折連續 rollout、初始滿電。

**A 串接（先算天花板，再決定要不要建負荷模型）**
- 一週：不建。天花板 lookahead-2 = 全程 oracle，第 3–7 天價值為 0（上面數字）。只寫進結論。
- A1（CPU）「明天價格預測」來源三種：(i) 130 的 lag1_fc 格 /ens 預測（= 完美負荷模型的串接，**上限**）；(ii) 130 的 lag1 格 /ens 預測（= 持續性負荷模型的串接，可行版）；明天的混合 = 現任權重套在對應格（lossless 0.375 dfl_44 + 0.5 e5fourier_dfl + 0.125 明天同日型錨點；lossy 0.125 tl_spo_a0.5 → **沒有 lag 版，改由 dfl_44 的 lag 格補位**（權重 0.375 dfl_44 + 0.375 e1full_mse + 0.25 錨點），寫明是近似）；(iii) 參考：T2（真實價格）已存。
  用法兩種：(a) 終端價值 = λ × 明天預測的 DP 價值函數（100_terminal 的 PWL 機制，λ ∈ {0.25, 0.5, 1}）；(b) 48 小時 LP／MILP（今天現任預測 + 明天預測），只執行第一天。區塊最後一天終端 0／只排 24h。
  **停止規則**：若 (i) 上限版的最佳變體相對現任 /ens 的增益 < Y_cpu，A 到此為止（不建負荷模型、不排 GPU 的 A2）。否則：
- A2（CPU + GPU）：負荷模型 = ridge（輸入 fc[k]、過去 7 天 fc／load、明天日曆；leave-block-out，訓練列用內層 OOF），讀數 MAE 對持續性 1,995；GPU 格 `<骨幹>__tmr_pred`（lag1 + fc 換成預測的 fc；3 骨幹 × 2 種子 × 10 折）；再套 A1 的 (a)(b)。

**B positional encoding（GPU；骨幹 dfl_44、e5fourier_dfl、e1full_mse；2 種子 × 10 折；去掉第 0 天不需要，全 282 天）**
- `__noday`：day_emb 全零（type_emb 仍分今天／歷史，所以只模糊「昨天 vs 前天」，預期效應小）。
- `__t2v`：hour_emb 與 day_emb 換成 Time2Vec（Kazemi 2019：一個線性項 + d−1 個 sin 項，頻率／相位可學），輸入 = 小時索引與天索引各一組，相加後投影；e5fourier_dfl 本來就有固定 sin/cos 小時特徵，這格與它重疊，仍跑但事先寫明。
- `__rope`：自寫注意力區塊；**小時仍用學習型 hour_emb（絕對）**，只把「天」的相對位置用 rotary（RoFormer）套在 q/k 上（位置 = 天索引 0..k）；ctx token 位置 0。
- `__relday`：自寫注意力區塊；hour_emb 保留，加學習型相對偏置 b[head, Δday, same_hour?]（T5 式），Δday ∈ {−k..k}。
- 對照：`__ctrl` 重跑 dfl_44 與 e5fourier_dfl（同批 GPU；130 的 e1full_mse 重跑已逐元素相同，不重跑）。G0：ctrl 重跑對 130 ctrl 的 seed-mean 差 ≤ Y_B。
- **預設路徑不變**：新 models.py 載入已存 .final 檢查點（strict）並對 366 天的 predict_obs 逐元素等於舊版（G3）。

**C 命中率／損失**
- C0（CPU，描述）：有損充電側多付 1,741 的結構：前 10%／20% 天佔的比例；負電價小時佔的比例；跟 regret 的相關。
- C1（CPU）：dfl_44 已存 3 種子：/ens(0,1) 對 /ens(0,1,2) 的 10 折總收益差（兩電池）。**條件**：若 3 種子 − 2 種子 ≥ 50（任一電池），排 C3。
- C2（GPU，一個新損失）：`__xw2` 極端小時加權 MSE：真值當日最高 2 與最低 2 小時的誤差權重 ×(1+β)，β=2；DFL 骨幹加在 α 的 MSE 項、e1full_mse 直接加。3 骨幹 × 2 種子 × 10 折。
- C3（GPU，條件）：e5fourier_dfl、e1full_mse 補種子 2、3、4（dfl_44 已有 3 個；補 3、4）；讀數 = 5 種子 /ens 對 2 種子 /ens。

**D 中間波動（CPU）**
- D0（描述）：各成員（dfl_44、e5fourier_dfl、e1full_mse、tl_spo_a0.5、mean7、daytype）單獨 /ens 排程的每日循環數、單桶上限損失，對現任混合；看混合或錨點是否把循環平掉。
- D1（有損專用）：預測日內銳化 p̂′ = m̄ + k(p̂ − m̄)，k ∈ {1.1, 1.25, 1.5}（無損 LP 對正尺度與常數平移不變，所以只對有損 MILP 有意義；無損不跑）。
- D2（兩電池）：負價差門檻（交易獎勵）：充電以 p̂ − m、放電以 p̂ + m 計價，m ∈ {0.5, 1, 2} $/MWh（Exp22 Q3 的反向；lossless 用 c/d 分拆 LP、lossy 用 solve_milp 的 prices_charge）。閘門 G5：m=0 重現現任 /ens 每折 ≤ $0.01；m 越大 throughput 越高（單調）。
- 巢狀選擇：每折用其他 9 折選 k 或 m，巢狀總和對現任；同時報每個固定 k／m 的總和與每日循環數。

## 讀數（事先寫死）
- GPU 格：282 天 10 折總收益 seed-mean 與 /ens、MAE、top-2／bottom-2 命中率；Δ 對同骨幹 ctrl（dfl_44、e5fourier_dfl 用本批重跑；e1full_mse 用 130 的 ctrl）。
- 雜訊尺 **Y_B = max(100, 2 × 中位數 |seed0 − seed1|)，中位數只取 B 的 12 格與 2 個 ctrl 重跑**（C2 不進中位數，避免被退化格推高）；C2、C3 也用 Y_B。
- CPU 包裝層：10 折 /ens 總收益對現任 /ens 90,464／81,244；雜訊尺 Y_cpu = 110.8／100（現任 2×種子差）。
- 多重性：本輪約 20 個候選 × 2 電池。任何 Δ ≥ Y 的候選只記「值得補種子／進下一輪巢狀計分」，不是「有效」；判定詞只在 Δ ≥ 2×Y 且十折 ≥ 7 折同向時才給「高於對照」。
- 事後都跑 postflight shape；多峰格不用折間 sd。

## 尺規驗證（七關）
**V1 量綱**：全部是同一批 dev 天、同一排程器、同一結算價的美元收益（282 天；A 的 48h 版只執行第一天，結算仍是當天）；MAE、命中率、循環數另報。
**V2 虛無非退化**：ctrl 兩種子不同（130：7／1、93／202、85／72 美元；現任 55／13），Y 有下限 100。
**V3 虛無形狀**：逐折差用 postflight shape（n=10 臨界 3.22）；分母 oracle 固定。
**V4 可達性**：A 的上限 T2 λ=0.5 已達 +370／+280 > Y_cpu；130 的 lag 效應 −800 以上 > Y_B，門檻可達；門檻由種子差事先定義。
**V5 可比性**：GPU 格同骨幹、同超參數、同種子、同折、同排程器；CPU 包裝層同一組 OOF 預測、同 rollout；對照都重現。
**V6 複合分數**：不適用。
**V7 尺度對比**：已知可偵測效應 tl_spo 對 mean7 +1,080／+1,391、多路混合 +172／+390、T2 λ=0.5 +370／+280、130 的 lag1 −800～−1,400。|Δ| < Y 判幅度不足。

## 閘門與判準（對照不過就作廢，提前結束、不看主結果）
- G0 ctrl 重跑對 130 ctrl ≤ Y_B（兩骨幹、兩電池）；不過 → B／C2 該骨幹作廢。
- G1 完整（每格 2 種子 × 10 折 pred.npy、ens、DONE）。G2 ≤ 折 oracle。
- G3 預設路徑不變：新 models.py 載入 results/90_full 與 130 ctrl 的 .final 檢查點（strict=True）且 366 天 predict_obs 逐元素相同；features 不改。不過 → 不排 GPU。
- G4（A）：λ=0 與 48h 退化成 24h 的控制重現現任 /ens 每折 ≤ $0.01；T2 λ=0.5 重現 100_terminal 表 ≤ $0.01。
- G5（D2）：m=0 重現現任 /ens 每折 ≤ $0.01；throughput 隨 m 單調不減。D1：k=1 重現。
- 判定詞（每格 Δ）：|Δ| < Y → 無差異；Δ ≤ −Y → 低於對照；Δ ≥ Y → 「值得補種子」；Δ ≥ 2Y 且 ≥ 7 折同向 → 高於對照。總判定用專案詞彙，提交不換（任何候選要進提交都要走 110 的巢狀＋前向程序，另寫註冊）。

## 背景一致性（這個預測要對得上誰）
- results/00_headroom/headroom.json（lookahead-2 = lookahead-7 = 全程）：相容——一週版不建，第 2 天以後價值為 0。
- results/100_terminal/table.json（T2 λ=0.5 +370／+280、λ=1 負；T3 錨點負）：相容——用預測價格當終端的增益不會超過 T2，λ=1 會更差。
- results/50_s5（Exp18 h2 直接預測明天再解 48h −446／−472）：相容——48h 版用持續性負荷的串接預期為負；完美負荷版待看。
- results/130_info/table.json（lag1_fc 幾乎回到 ctrl；lag1 −800 以上）：相容——明天價格預測的品質由負荷預測決定，而持續性負荷 MAE 1,995 ≈ 官方 fc 誤差 947 的 2 倍。
- results/90e_embed（Exp25 E2 日曆 embedding 負、E4 patch −1,100～−2,000、E5 Fourier 小時 ±）：相容——位置編碼改動預期在雜訊內或負；保留絕對小時以免重蹈 patch。
- results/84_quant_combo（Exp22 Q3 正門檻 m=+1 −168／−369、throughput 單調下降）：相容——負門檻會讓 throughput 上升，收益方向待看。
- results/130_info/diag.json（oracle 多做循環 917／797；06 的日內價差比 0.97～1.10）：相容——銳化對有損 MILP 可能加循環，對無損 LP 無作用。

## 事先預測（對錯都記）
- P1：A 上限（完美負荷串接）最佳變體相對現任在 +0～+300 之間，低於 T2 λ=0.5 的 +370／+280；持續性串接版 ≤ 0。
- P2：若 A 上限 < Y_cpu → 停止（我預期有損會 < 100，無損介於 100～300：不確定）。
- P3：B 四種編碼對三骨幹全部 |Δ| < 2×Y_B，沒有「高於對照」；noday 最接近 0。
- P4：C1 dfl_44 3 種子 − 2 種子 /ens 在 +0～+100 之間；C2 極端加權 |Δ| < Y_B。
- P5：D0 單一成員的循環數都 ≥ 現任混合（混合把循環平掉）。
- P6：D1 銳化 k>1 在有損提高循環數但收益 ≤ 0；D2 負門檻 throughput 上升、收益兩電池都 ≤ 0（跟 Exp22 對稱：門檻兩個方向都只有代價）。

## 不可以用來說的話
- 不能把 A 的上限（真實明天負荷）說成可行方法；不能說「串接到一週」有價值（天花板為 0）。
- 不能拿 hold-out、另一年、隱藏資料說任何話；提交不變（zip SHA 93085f47…）。
- 任何單一候選 Δ ≥ Y 不等於有效：約 20 候選 × 2 電池的多重比較。
- lossy 的「明天混合」用 dfl_44 補位 tl_spo_a0.5，是近似。
- D1 對無損不跑是因為數學上無作用（LP 對正尺度與常數不變），不是「試過沒用」。
- B 的 rope／relday 只改天的相對位置，不能說「rotary 整體不行」。

## 輸出
- results/140_chain/{ceiling.json, load_model.json(條件)}、results/140_pe/（GPU 格 + table.json）、results/140_hit/{c0.json, c1.json, 格}、results/140_cycles/{d0.json, table.json}；
- scripts/140_*.py、scripts/lib140.py；bess/models.py 新增 pos 選項（預設不變）、bess/train.py 新增 extreme-weighted MSE（預設不變）；
- 稽核 results/140_CHAIN_PE_CYCLES_CONCLUSION_AUDIT.md。report/REPORT.md 與提交套件不改。
