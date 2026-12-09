# 140_CHAIN_PE_CYCLES 結論稽核

**稽核時間**：2026-12-09 12:20 (+0800)（範本產生）；同日 12:30 於 GPU 17 組與 CPU 三組分析完成後填寫定稿
**對應預先註冊**：results/140_CHAIN_PE_CYCLES_PREREGISTRATION.md（commit d7f161e 12:05，在排 GPU 與跑任何 A／C／D 之前）
**判定**：不採用（提交不換；本註冊是解釋性實驗。串接：天花板為 0，不建負荷模型；位置編碼四種、極端加權、第三種子、銳化、負價差門檻都沒有「值得補種子」以上的格）

## 結論句

1. **串接（A）**：一週版不建——多日耦合天花板 lookahead-2 = lookahead-7 = 全程 oracle（93,717／84,146），跨日價值全部在「明天」一天。「先預測明天負荷再預測明天電價」的**上限**（給明天真實負荷預測的 lag1_fc 格，明天價格 MAE 9.28／8.25 $/MWh）當終端價值 λ=0.25、0.5 時 10 折排程完全不變（Δ = +0.0，兩電池），λ=1 −544／−115；當 48 小時規劃 −544／−110；持續性負荷的可行版（lag 格，MAE 10.89／9.61）−845／−243（終端 λ=1）、−845／−253（48h）；連明天**真實**價格放進 48 小時規劃都 −1,594／−180。參考列 T:true_l0.5 重現 100-T 的 +370／+280，但 10 折裡只有第 0 折非零（其餘 9 折 +0.0）。停止規則觸發（上限 0 < Y_cpu 110.8／100）→ 不建負荷模型、不排 A2。「天花板 0」只在預先註冊的格點上成立（λ ∈ {0.25, 0.5, 1} 與 48 小時規劃），0.5 與 1 之間沒有跑。
2. **位置編碼（B，282 天、2 種子 × 10 折、Y_B = 138／158）**：dfl_44 的 noday +13／−7、t2v −179／−193、rope −165／−91、relday −24／−37；e1full_mse 的 noday −99／−99、t2v +13／−119、rope −60／−128、relday −14／−82——沒有一格 ≥ Y_B。依事先寫死的規則，dfl_44 的 t2v（兩電池）與 rope（無損）判「低於對照」，其餘 dfl_44／e1full_mse 格「無差異」。e5fourier_dfl 四格 seed-mean −225／−238、−302／−237、−389／−339、−338／−332 都判「低於對照」，但 postflight shape 判多峰（8 條裡 7 條，比值 3.51～40.09）：四格第 6 折的 seed 0 都掉約 490（ctrl 10,739 → 10,234～10,249），seed 1 與 /ens 在該折和 ctrl 一樣（10,704～10,737）。去掉第 6 折之後 noday +24／+6、t2v −49／−1 回到 0 附近，rope −123／−97、relday −80／−81 仍為負（rope 第 5 折兩個種子各 −115／−119），/ens Δ noday +19／+7、rope −159／−154、relday −177／−180、t2v −588／−500——所以 noday ≈ 對照，rope／relday 在 Y_B 附近偏負，t2v 負。Time2Vec 在三骨幹都降 MAE（−0.57、−1.75、−0.26 $/MWh）但收益不升。top-2／bottom-2 命中率在所有格落在 0.732～0.764／0.610～0.649，對各自 ctrl 的變動 −0.009～+0.020／−0.023～+0.014（最大的是 e1full_mse t2v 的 bottom-2 0.645 → 0.622）。
3. **命中率／損失（C）**：有損充電側多付 1,741 的結構（C0）：前 10%／20% 天佔正多付的 66%／90%；196 天為正、62 天為負；與每日 regret 的 Spearman 0.34。282 天有 872 個負電價小時，oracle 在其中充 946 MWh、現任充 812 MWh（用到 52% vs 46% 的負價小時）；現任預測把 786 個小時預測為負價，其中 741 個真的是負價（召回 85%、精確 94%），負價小時上平均偏高 2.7 $/MWh。無損電池沒有每 MWh 的多付（平均充電價 21.56 vs oracle 21.60）。C1：dfl_44 第三種子 /ens(0,1,2) − /ens(0,1) = −36／−19 → C3 補種子不觸發。C2 極端小時加權 β=2：dfl_44 +57／+72（6／10、5／10 折，top-2 命中 0.750 → 0.759）、e1full_mse −72／−53，都在 Y_B 內；**e5fourier_dfl 這格設計失效**：dfl_alpha = 0，權重掛在 MSE 項上從未生效，預測逐元素等於 ctrl（Δ 恆為 0），不算測過。
4. **中間波動（D）**：每日循環數——現任混合 2.00／1.75；單一成員 dfl_44 2.02／1.76、e5fourier_dfl 1.99／1.74、tl_spo 1.97／1.77、e1full_mse 1.97／1.65、mean7 2.13／1.88、daytype 2.16／1.84（P5「單一成員都 ≥ 混合」錯：有的高有的低）；現任的單桶上限損失 8,906／4,603 是所有候選中最大的（= 現任已拿到最多的多循環價值）。D1 日內銳化（有損）k = 1.1／1.25／1.5：−74／−144／−229，循環 1.75 → 1.79／1.85／1.92；巢狀 −74。D2 負價差門檻 m = 0.5／1／2：無損 −235／−1,310／−4,370（循環 2.00 → 2.32／3.00／3.98）、有損 −286／−637／−2,575（1.75 → 1.95／2.13／2.62）；巢狀 −235／−286。循環數可以隨門檻單調拉高，但每多一個循環都是賠的。

## 一、方法

- 器材量的物理量：美元——10 折 dev 連續日 rollout（初始滿電、lossless LP／lossy 精確 MILP、結算用真實日前價格）的總收益。GPU 格：282 天、兩個種子各算取平均（seed-mean），另報 /ens；MAE（$/MWh）與 top-2／bottom-2 命中率另報、分開判。CPU 包裝層（A、D）：套在現任混合 dev /ens 折外預測上的 10 折 /ens 總收益；A 的 48h 版只執行第一天，結算仍是當天。C0 的多付是美元（充電 MWh × 價差），循環數是 MWh/5。
- 真值／比較對象的物理量：美元——GPU 格對同骨幹 `__ctrl`（dfl_44、e5fourier_dfl 用同批重跑；e1full_mse 用 130 的 ctrl）在同 282 天、同種子、同排程器、同結算價下的總收益；CPU 包裝層對現任混合 /ens 90,464／81,244；C0 對同一起始 SoC 的當日完美預知 LP／MILP。
- 同一種物理量嗎：是（每格與對照都是同一批天、同一電池、同一排程器、同一結算價的實際收益美元；份額是美元÷美元或 MWh÷MWh；MAE 只跟 MAE 比、命中率只跟命中率比）。
- 若否，合法的統計量是：（不適用）

## 二、資料

- 樣本數：n = 10 個 dev 折（282 天）；GPU 17 組 × 2 種子 × 10 折 = 340 次訓練（gpusched 工作 info140_*，17 件 status ok）；CPU：A 13 個變體（含 ctrl24）、D 7 個變體（含 m=0／k=1）、C0／C1 各 282 天 × 2 電池。hold-out 沒有使用。
- 覆蓋度：dev 10 塊涵蓋 2024 年各季（results/00_headroom/split.json）；A 的明天預測取自 130 的 lag1_fc／lag1 格（第 0 天退回 lag 0，該天的「明天預測」仍存在，不影響本輪）；區塊最後一天終端 0。
- 分母／虛無的分布形狀：逐折差（美元）存於 results/140_pe/table.json（per_fold_delta）、results/140_chain/ceiling.json（variants.*.per_fold_delta）、results/140_cycles/table.json（per_fold_delta）、results/140_hit/c1.json（per_fold）；全部 70 條（A 26、B／C2 30、D 12、C1 2）的 postflight shape 讀數存於 results/140_pe/shape_check.json（排程完全不變的 17 條記為 degenerate_all_zero）。雜訊尺 Y_B = max(100, 2 × 14 格 |seed0 − seed1| 中位數) = 138.0／157.9（table.json 的 Y_B、seed_abs_diffs；C2 不進中位數）；Y_cpu = 110.8／100（現任 2×種子差）。
- 退化檢查：pe:e5fourier_dfl__noday lossless：sd = 79.7，最大相鄰間隔 = 247.6，主群 sd = 6.2；pe:dfl_44__t2v lossless：sd = 39.7，最大相鄰間隔 = 41.7，主群 sd = 17.6；chain:H48:lag lossless：sd = 40.2，最大相鄰間隔 = 31.2，主群 sd = 24.5；cycles:D2:m0.5 lossy：sd = 22.3，最大相鄰間隔 = 18.3，主群 sd = 19.7
- 多峰判定：否（非零 53 條裡 42 條：dfl_44 與 e1full_mse 的 20 格、A 非零 14 條裡 10 條、D 非零 9 條、C1 2 條、e5fourier_dfl rope lossy：postflight shape 最大間隔 ÷ 主群 sd = 0.93～3.08 < 臨界值 3.22）；是的有三類（11 條）：(a) e5fourier_dfl 的 B 格 8 條裡 7 條（3.51～40.09；rope lossy 2.97 否）——第 6 折 seed 0 單獨掉約 490，這些格的判定不用折間 sd，只用事先寫死的 Y_B 與 /ens 對照；(b) chain:T:true_l0.5 兩電池（主群 sd = 0、比值 inf：只有第 0 折非零）；(c) chain:T:true_l1 與 H48:true 的 lossless（3.54：第 0 折 −671、其餘 −263～+59）。(a)(b)(c) 都只描述、不判「高於對照」。

## 三、背景

- 這個結論必須與下列先前結果／文獻相容：
  - results/00_headroom/headroom.json（lookahead-2 = lookahead-7 = 全程 93,717／84,146）：相容——一週版不建，第 2 天以後價值為 0。
  - results/100_terminal/table.json（T2 真實明天價格 λ=0.5 +370／+280、λ=1 負）：相容——T:true_l0.5 逐折重現 ≤ $0.01；用預測價格當終端的增益 0 < +370，λ=1 更差；本輪新看到 +370／+280 全來自第 0 折。
  - results/50_s5（REPORT Exp18 直接預測明天再解 48h −446／−472）：相容——H48:lag −845／−253、H48:fc −544／−110，方向相同。
  - results/130_info/table.json（lag1_fc 幾乎回到 ctrl、lag1 −800 以上）：相容——明天預測 MAE fc 9.28／8.25 < lag 10.89／9.61，而前者仍無法改排程：價值函數太平（第一段邊際價值 36 vs 真實 41 $/MWh，probe）。
  - results/90e_embed（REPORT Exp25 E2 日曆 embedding 負、E4 patch −1,100～−2,000、E5 Fourier 小時 ±）：相容——四種位置編碼在雜訊內或負，沒有高於對照；保留絕對小時的 rope／relday 也沒有重蹈 patch 的大幅下跌。
  - results/06_diagnostics（REPORT Exp12 MAE 與收益脫鉤）：相容——t2v 在三骨幹降 MAE 0.26～1.75 $/MWh 但收益不升（dfl_44 −179／−193、e5fourier /ens −588／−500）。
  - results/84_quant_combo（REPORT Exp22 Q3 正門檻 m=+1 −168／−369）：相容——負門檻 m=0.5 −235／−286，門檻兩個方向都只有代價。
  - results/130_info/diag.json（oracle 多做循環 917／797；現任每天 2.00／1.75 循環）：相容——D0 重算現任 2.00／1.75，拉高循環的兩種包裝都賠。
  - results/90c_hpsearch（dfl_44 3 種子 seed-mean 90,100／80,942、/ens(0,1,2) 90,252／81,071）：相容——C1 ens3 總和 90,217／81,052 與 /ens(0,1) 90,252／81,071 的差 −36／−19 來自同一批檢查點；已存 summary 的 /ens 等於 ens2（第三種子加入時沒重算）。

## 四、邏輯

1. 閘門：G3 新 models.py 載入 4 個已存檢查點（strict）且 366 天預測逐元素相同、四種 pos 都有梯度（證據：results/140_pe/g3_model_tests.json）；G0 ctrl 重跑對 130 ctrl 兩骨幹兩電池 Δ = 0.0、預測最大絕對差 0.0；G1 17 組齊全；G2 沒有折超過 oracle（證據：results/140_pe/table.json 的 gates）。G4 ctrl24 與 λ=0 對現任 /ens 每折 ≤ 1.8e-12、T:true_l0.5 對 100_terminal 0.0（證據：results/140_chain/ceiling.json 的 gates）。G5 m=0 每折 ≤ 1.8e-12、k=1 0.0、throughput 隨 m 單調（證據：results/140_cycles/table.json 的 gates）。C1 的閘門改為 /ens(0,1) 重現已存 summary /ens（0.0），因為已存 /ens 是兩種子的（證據：results/140_hit/c1.json 的 note）。
2. A 停止規則：上限版最佳變體 T:fc_l0.5 Δ = 0.0 < Y_cpu → build_load_model_and_A2 = false（證據：results/140_chain/ceiling.json 的 stop_rule）。為什麼是 0：沿現任 rollout 的實際起始 SoC 重解，fc／lag 終端在 λ=0.25、0.5 下 272 個有「明天」的決策日裡 0 天改變排程；真實價格 λ=0.5 只改 4 天、全在第 0 折；λ=1 時 fc 改 90／16 天、lag 141／27 天、true 167／65 天。終端的第一段邊際價值（λ=1、每 1.25 MWh）平均 fc 36.0／39.2、lag 37.1／38.7、true 41.1／40.5 $/MWh——預測的價值函數比真實的更平（證據：results/140_chain/probe.json 的 summary）。
3. B 判定：|Δ| < Y_B → 無差異；Δ ≤ −Y_B → 低於對照；沒有一格 Δ ≥ Y_B（證據：results/140_pe/table.json 的 table.*.verdict）。e5fourier_dfl 四格的「低於對照」由第 6 折 seed 0 的單一事件造成（四格 seed 0 都落在 10,234～10,249，ctrl 10,739；seed 1 10,704～10,727 ≈ ctrl 10,734），去掉第 6 折 noday／t2v 回到 0 附近而 rope −123／−97、relday −80／−81 仍為負，/ens Δ noday +19／+7 在 Y_B 內、rope −159／−154 與 relday −177／−180 在 Y_B 附近、t2v −588／−500（證據：results/140_pe/table.json 的 delta_excluding_largest_abs_fold、per_fold_delta_seed0／seed1、delta_vs_ctrl_ens；results/140_pe/configs/dirs.json 列出的四個 e5fourier_dfl 目錄各自的 dev_fold_6_seed0.json／dev_fold_6_seed1.json／dev_fold_6_ens.json，例如 results/140_pe/e5fourier_dfl__noday_f335f0b6/dev_fold_6_seed0.json 與 results/140_pe/e5fourier_dfl__ctrl_12b17f22/dev_fold_6_seed0.json）。
4. C2 e5fourier_dfl 格：dfl_alpha = 0、權重只在 alpha > 0 分支生效、預測對 ctrl 最大絕對差 0.0 → 這格無效，不是「無差異」。設計缺陷在預先註冊時沒看到，記為方法錯誤（證據：results/140_pe/configs/e5fourier_dfl__xw2.json、bess/dfl.py、results/140_pe/table.json 的 table.e5fourier_dfl__xw2）。
5. 事先預測：P1 對（上限最佳 +0 在 +0～+300 內、低於 +370／+280；持續性版 ≤ 0）；P2 對（兩電池上限都 < Y_cpu，停止；我原預期無損介於 100～300，實際 0）；P3 部分對（沒有「高於對照」；dfl_44、e1full_mse 全部 |Δ| < 2Y_B；e5fourier_dfl 的 rope／relday／t2v seed-mean 超過 2Y_B 但是單一種子單一折；noday 在 dfl_44 最接近 0，在 e1full_mse 不是）；P4 部分錯（C1 −36／−19 不在 +0～+100；C2 |Δ| < Y_B 對，但 e5fourier 格失效）；P5 錯（成員循環數有高有低）；P6 對（銳化循環升、收益 ≤ 0；負門檻 throughput 升、兩電池收益都 ≤ 0）（證據：results/140_CHAIN_PE_CYCLES_PREREGISTRATION.md、results/140_chain/ceiling.json、results/140_pe/table.json、results/140_hit/c1.json、results/140_cycles/table.json）。

6. 與預先註冊的偏離（都在這裡揭露）：(a) D2 無損原註冊「c/d 分拆 LP」，第一次執行 G5 的 throughput 單調閘門不過（分拆 LP 讓同一小時同時充放以賺門檻），改成兩電池都用 solve_milp(p+m, prices_charge=p−m) 重跑；註冊寫的是「閘門不過就作廢」，這裡是修正實作後重跑，判定方向（全部 ≤ 0）與第一次執行相同。(b) C0 的負電價小時診斷（召回／精確／偏差／充電 MWh）是在看過 C0 第一版之後加的，屬事後描述。(c) 註冊「已看過的數字」把 90,252／81,071 寫成 /ens(0,1,2)，實際是兩種子的 /ens（已存 summary 從未重算第三種子）；C1 的閘門因此改為 ens2 重現已存 /ens。(d) scripts/140_probe.py 是事後補的描述性探針，不產生判定（證據：results/140_cycles/table.json 的 gates、results/140_hit/c0.json、results/140_hit/c1.json、results/140_chain/probe.json）。

## 五、尺度

- 本效應：A 上限 0；A 可行版 −243～−845；B 的 dfl_44／e1full_mse −193～+13、e5fourier_dfl seed-mean −225～−389（/ens −588～+19）；C1 −36／−19；C2 −72～+72；D1 −74～−229；D2 −235～−4,370（282 天美元）。
- 同批資料裡已知可偵測的效應：tl_spo 相對 mean7 +1,080／+1,391（Exp15）；多路混合 +172／+390（Exp29）；T2 真實明天價格 λ=0.5 +370／+280（100-T；本輪確認只在第 0 折）；130 的 lag1 −819～−1,441；雜訊尺 Y_B 138／158、Y_cpu 110.8／100。
- 比值：2.8 = e5fourier_dfl__rope lossless |−389| ÷ Y_B 138（seed-mean；/ens |−159| ÷ 138 = 1.2）；dfl_44__t2v |−179| ÷ 138 = 1.3、|−193| ÷ 158 = 1.2；dfl_44__xw2 +57 ÷ 138 = 0.41、+72 ÷ 158 = 0.46（幅度不足）；C1 |−36| ÷ 110.8 = 0.32；A 可行版 H48:lag |−845| ÷ 110.8 = 7.6、|−253| ÷ 100 = 2.5；D2 m=0.5 |−235| ÷ 110.8 = 2.1、|−286| ÷ 100 = 2.9；D1 k=1.1 |−74| ÷ 100 = 0.74（幅度不足）；oracle 多做循環的 regret 917／797 對 D2 m=1 的代價 1,310／637 = 0.70／1.25（拉循環的代價已超過它要抓的目標）。

## 六、不能宣稱

- 不能把 A 的上限（真實明天負荷預測）說成可行方法；上限在 λ ∈ {0.25, 0.5, 1} 與 48h 的格點上為 0 或負（0.5～1 之間沒跑），所以也不能說「負荷模型做得更好就有用」——明天價格預測的價值函數在 λ ≤ 0.5 太平、λ=1 轉負，瓶頸不在負荷預測的 MAE。不能說「串接到一週」有價值（天花板為 0）。
- 不能拿 hold-out、另一年、隱藏資料說任何話；提交不變（submission_ready.zip SHA 93085f47… 未動）。
- 任何單一候選 Δ ≥ Y 不等於有效（本輪 0 格達到）；dfl_44__xw2 +57／+72 在 Y_B 內，不能說「極端加權有效」，只能說方向為正、幅度不足。
- e5fourier_dfl 的位置編碼格「低於對照」只反映一個種子在一折的不穩定（該骨幹 130 的種子差本來就 93／202），不能說「rope／relday 對 e5fourier 有害」；Time2Vec 依規則在 dfl_44 判「低於對照」（−179／−193，在 Y_B 與 2Y_B 之間、非多峰）、在 e1full_mse 無差異、在 e5fourier_dfl /ens −588／−500——可以說它沒有提高收益、在 dfl_44 低於對照，但不能說「Time2Vec 整體有害」（單一 β／頻率設定、2 種子）。
- e5fourier_dfl 的 C2 格沒有測到（dfl_alpha = 0），不能列進「極端加權無效」的證據。
- B 的 rope／relday 只改天的相對位置（小時仍是絕對 embedding），不能說「rotary 整體不行」。
- lossy 的「明天混合」用 dfl_44 補位 tl_spo_a0.5，是近似；A 的 T:true 參考列 +370／+280 來自第 0 折一折，不是穩定可達的上限。
- D1 對無損不跑是因為數學上無作用（LP 對正尺度與常數不變），不是「試過沒用」。
- C0 的「多付」是充電側以 oracle 充電價為基準的美元差，跟每日 regret 只有 0.34 的等級相關（無損 0.04），不能把多付大的天說成 regret 大的天。
