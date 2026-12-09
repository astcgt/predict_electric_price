# 130_INFO_ABLATION 的預先註冊

寫成時間：2026-12-09 11:22 (+0800)。**本檔在跑任何會產生結論的運算之前寫完並 commit。**

## 問題與為什麼要問
使用者 2026-12-09 的四個問題，接在前一輪（ridge 探針，未註冊、只在 CPU、只用 dev）之後：
(1) **「為何預測今天比明天準？是因為今天有預測負荷當參考嗎？」→ 要用實際提交的神經網路在 GPU 上重跑消融實驗下定論。**
(2) 「有把天和月的邊界或週期看得重要嗎？除了三角函數編碼還有其他 positional encoding 嗎？」→ 大部分由既有紀錄回答（Exp25 E2／E5、hp search 的 hist_days）；
    本註冊只補一個便宜且沒試過的「週期」輸入：today 通道 y7（7 天前同一小時的價格 = 上週同一天）。
(3) 「量化最便宜 2 小時挑錯的實際損失」→ CPU 描述性讀數，用提交混合的 dev 折外預測，不用 ridge。
(4) 「只找最高／最低兩小時，中間細微波動的利潤榨不出來？」→ CPU 描述性讀數：每日 LP／MILP 本來就是 24 小時全排程，用「循環次數」與「只准充一桶（5 MWh）的上限」量化中間波動的價值。

**寫本檔之前已看過的數字（誠實列出）**：
- ridge 探針（dev、leave-one-block-out、每日 LP 自 s0=0）：MAE 猜今天有 fc 8.27、無 fc 9.25；猜明天有 fc 9.95、無 fc 11.0；mean7 猜今天／明天 10.6／11.75；
  收益 % 日 oracle 92.1–94.1（ridge）、96.26／95.95（mean7）；配對 7 天區塊 bootstrap：mean7 今天−明天 +284 [86, 500]，ridge 各對比的 CI 都含 0。
  由此算出的「負荷預測佔 MAE 差距的 38%」是 ridge 的數字，不是神經網路的。
- Exp18：horizon-2 的 today_linear 相對 24h 版 −446／−472。Exp12：top-2 命中 72–74%、bottom-2 63–64%（tf_03／tl_spo）。Exp22：價差門檻 m=1 −168／−369。
  Exp41 C3：現任 lossless 每天平均充 9.98 MWh（約 2 個循環）、交易小時全在功率上限。
- 三個骨幹的已存 dev 讀數（seed-mean／ens；lossless／lossy）：dfl_44（3 種子）90,100／80,942、90,252／81,071，MAE 7.68；e5fourier_dfl 90,265／80,605、90,319／80,679，MAE 13.61；
  e1full_mse 90,130／80,906、90,124／80,859，MAE 7.02。dev oracle 93,717／84,146。
- 沒有看過任何消融格、y7、循環上限、regret 拆解的數字（都還不存在）。hold-out 不碰。

## 資料與構築（事先寫死）
- 資料、13 個 28 天區塊、dev 10 折（282 天）、hold-out {3,7,11} 與 000 相同；**hold-out 不使用**。提交不換（本註冊是解釋性實驗，沒有換提交的路徑）。
- **A 資訊消融（GPU）**：骨幹 = 提交混合的三個神經成員 dfl_44、e5fourier_dfl、e1full_mse（設定原檔不改，scripts/100_configs.backbone）；2 種子（0、1）× 10 折；`scripts/130_run_cv.py`（= run_cv.py 加上資訊時間包裝 `scripts/lib130.InfoMarket`：只改 obs() 呈現的九個輸入，結算價格不變）。每個骨幹五格：
  - `__ctrl`：lag 0、目標日 fc（恆等包裝；G0 對照，同一段程式路徑重跑）；
  - `__nofc`：lag 0、目標日 fc 換成視窗內 7 天 fc 的平均輪廓（fca 通道同時歸零；完全沒有目標日的資訊，只保留小時形狀的氣候值）；
  - `__lag1`：歷史視窗往前一天（實際價格到 k−2）、fc = 決策日 k−1 的 fc（= 「猜明天」在這份資料裡的合法資訊集）；
  - `__lag1_fc`：歷史視窗往前一天、但給目標日的 fc（**假想格**：評分器不會給明天的 fc；只用來拆「新鮮度」與「負荷預測」兩個來源）；
  - `__y7`：today 通道加 "y7"（7 天前同小時價格；e1full_mse 是在原六個通道之後加、另外兩個骨幹原本沒有 today 通道）。
  目標日的月／日／星期保留（明天的日期是知道的）；dt 通道依 hist_offset 修正日型標籤。**第 0 個交易日沒有第 8 天前的資料**，lag 格在那一天退回 lag 0（寫進 info_fallback_days.json）；計分時**所有格都去掉第 0 天**（281 天）。
- **B 描述性讀數（CPU，不訓練）**：現任混合（results/final_build2.json 的權重；lib100.Blend 的 /ens 折外預測）在 10 折連續 rollout（初始滿電）下逐日：
  (i) regret = 同一起始 SoC 的當日完美預知 LP／MILP 收益 − 實際收益，**精確拆成** 充電側多付（Σ price·charge_model − Σ price·charge_oracle）+ 放電側少賺（Σ price·discharge_oracle − Σ price·discharge_model）；
  (ii) 預測最便宜 2 小時／最貴 2 小時的命中數，與**挑錯的代價**：挑到的小時的實際價格 − 真正最便宜（最貴）兩小時的實際價格，乘 2.5 MWh；「差一點」= 挑到的小時實際價與真值極端小時的差 ≤ 1 $/MWh 的比例；
  (iii) 每日循環數 = 當日總充電 MWh ÷ 5（現任與 oracle）；(iv) **單桶上限**：每日 LP／MILP 加約束 Σ charge ≤ 5 MWh（lossless 用 scipy linprog；lossy 用 scipy milp 的充放互斥模式），對 oracle（真實價格、同一起始 SoC）與現任預測各算一次；多循環的價值 = 不加上限 − 加上限。
- 時程：GPU 15 組 × 2 種子 × 10 折 = 300 次訓練，約 1 小時；一輪，不做第二輪。

## 讀數（事先寫死）
- A 主讀數：每格 10 折 dev 總收益（281 天；seed-mean 與 /ens）、MAE、top-2／bottom-2 命中率（/ens 預測），以及相對**同骨幹 `__ctrl` 重跑**的差 Δ；對已存 dev run 的差只當 G0。
- 拆解（每個骨幹、再對三個骨幹取平均；MAE 與收益分開報，不混）：總差距 G = ctrl − lag1；新鮮度份額 = (ctrl − lag1_fc) ÷ G；負荷預測份額 = (lag1_fc − lag1) ÷ G；滿新鮮度下的負荷預測價值 = ctrl − nofc。
- 雜訊尺 Y = max(100, 2 × 本實驗 15 組 |seed0 − seed1| 的中位數)，各電池一個（與 090／100／110 的 Y_round 同型）。逐折配對差（10 折）報 sd、正的折數、postflight shape。
- B：regret 的充／放兩側份額（美元與 %）；挑錯代價的中位數／平均（每個挑錯小時、每天）；差一點比例；現任與 oracle 的日循環數分布；單桶上限損失（美元、% 日 oracle）。
- % oracle 用 dev oracle 93,717／84,146（去掉第 0 天時用對應 281 天的 oracle 加總）。

## 尺規驗證（七關）
**V1 量綱**：收益讀數是同一批 281 個 dev 天、同一個排程器、同一個結算價格下的美元；MAE 是 $/MWh；命中率是比例。問題 (1) 問「準不準」，MAE 與收益兩個尺度都報、分開判，不互換。B 的 regret 拆解兩側都是美元且精確加總等於 regret。
**V2 虛無非退化**：對照 `__ctrl` 兩種子不同（已存 run 的 |seed0−seed1| = 30／52、107／224、86／72），Y 不是 0。
**V3 虛無形狀**：10 折配對差用 postflight shape 看多峰（n=10 臨界值 3.22）；分母（oracle）固定、不受候選影響。
**V4 可達性**：Exp18 的 −446／−472 和 mean7 今天−明天 +284 都超過 Y 的下限 100，所以「lag1 低於 ctrl 超過 Y」在最壞情況下也達得到；門檻由本實驗 15 組的種子差事先定義，不由結果界定。
**V5 可比性**：五格同骨幹、同超參數、同種子、同折、同排程器、同結算價；只有 obs() 的資訊內容不同；全部去掉第 0 天。`__ctrl` 與已存 run 的差只來自 GPU 重訓的非決定性（90_repro_gate：預測差 ≤ 0.01 $/MWh、收益差 0）。
**V6 複合分數**：不適用（單一美元總收益；MAE 另報）。
**V7 尺度對比**：已知可偵測效應：tl_spo 相對 mean7 +1,080／+1,391；多路混合 +172／+390；Exp18 horizon-2 −446／−472。|Δ| < Y 判幅度不足（無差異）；拆解份額只在 G ≥ Y 時才報（G 在雜訊內時份額沒有意義）。

## 閘門與判準（對照不過就作廢，提前結束、不看主結果）
- G0 對照：每個骨幹 `__ctrl` 的 seed-mean 總收益（282 天、兩電池）與已存 dev run 的 seed-mean（dfl_44 取種子 0、1）相差 ≤ Y，MAE 相差 ≤ 0.3；不過 → 該骨幹的所有格作廢（程式路徑漂移）。預測最大絕對差只描述。
- G1 完整：15 組 × 10 折 × 2 種子的 pred.npy、seed json、ens json 與 DONE_dev_0-1 齊全。
- G2 上限：每折每格每電池 ≤ 該折 oracle。
- G3 包裝單元測試（跑 GPU 前，CPU）：(a) 預設路徑不變：新 features.py 對 366 天 × 四個成員設定的 obs_to_inputs 輸出與 HEAD 版逐元素相同；(b) InfoMarket(lag 0, target) 的 obs 與 Market.obs 相同（只多 hist_offset=0）；(c) lag1 的 past_realized_da_prices[:,0] = price[k−2]、net_load_forecast = fc[k−1]（decision）或 fc[k]（target）；nofc 的 net_load_forecast = 視窗 7 天 fc 平均；(d) 把目標日的真實價格改掉，每一格的輸入都不變（沒有洩漏）。任何一項不過 → 不排 GPU。
- G4（B）：拆解兩側和 = regret（≤ $0.01）；自寫的無上限 LP／MILP 與 solve_exact 的收益相差 ≤ $0.01；現任 /ens 的 10 折 rollout 總收益重現 90r3 表 90,464／81,244（≤ $0.01）。不過 → B 作廢。
- 判定詞（每格 Δ = 格 − ctrl，seed-mean；兩電池分別）：|Δ| ≤ Y → 無差異；Δ < −Y → 該資訊有價值（拿掉就虧）；Δ > +Y → 該改動有效。y7 若在任一電池 Δ ≥ Y，只記為「值得進下一輪巢狀計分」，**本註冊不換提交**（換提交要走 110 的巢狀＋前向鏈折程序，另寫註冊）。總判定用專案詞彙：提交 → 不採用（不換）。

## 背景一致性（這個預測要對得上誰）
- results/50_s5（REPORT Exp18）horizon-2 −446／−472：相容——lag1 相對 ctrl 應該明顯為負（同一個「用 k−1 的資訊預測 k」的資訊集，這裡不再混 48h 規劃）。
- results/90e_embed（REPORT Exp25 E1：fca 等通道對 MSE 骨幹 +251／+377）：相容——nofc 把 fca 歸零，e1full_mse 的 nofc 損失應該不小於另兩個骨幹。
- results/90c_hpsearch（REPORT Exp25a：hist_days 1 ≥ 2 ≥ 3；Exp25 E2 日曆 embedding −160～−560）：相容——更多／更久的歷史沒有幫助，y7 預期在雜訊內。
- results/110_supply/elasticity.json（REPORT Exp38：價格～淨負載預測相關 0.752）：相容——拿掉目標日 fc 應該讓 MAE 上升。
- results/06_diagnostics（REPORT Exp12：MAE 與收益脫鉤，regret 與排序相關 |ρ| 0.40–0.60）：相容——MAE 的拆解與收益的拆解可以不同，所以分開報。
- results/110_conf/c3_leverage.json（REPORT Exp41 C3：lossless 每天充 9.98 MWh）：相容——現任每天約 2 個循環，單桶上限應該有可量的損失。
- results/00_headroom/headroom.json 的 same_weekday_lastweek 基準：待定——寫本檔時沒有去看它的數字；跑完時對照 y7 的方向（若上週同日基準遠低於 mean7，y7 的訊號弱是一致的）。

## 事先預測（對錯都記）
- P1：三個骨幹、兩電池，lag1 − ctrl ≤ −Y（今天比明天好猜，在神經網路上成立）。
- P2：三個骨幹 nofc 的 MAE 都高於 ctrl（負荷預測降 MAE）；但收益 nofc − ctrl 在至少 2 個骨幹落在 ±Y 內（ridge 探針的「MAE 變好、收益不變」會重現）。
- P3：收益的新鮮度份額（三骨幹平均）> 50%（主因是最新一天的實際價格，不是負荷預測）。
- P4：lag1_fc 的 MAE 低於 lag1（給了明天的 fc 會幫助，在三個骨幹都成立）。
- P5：y7 相對 ctrl 在 ±Y 內（兩電池、三骨幹都是）。
- P6（B）：bottom-2 挑錯的每小時代價中位數 < top-2 挑錯的中位數（中午太陽能時段價格平，命中率低不等於損失大）——這是上一輪未量化的假說，對錯都記。
- P7（B）：單桶上限讓 oracle 損失 ≥ 15% 的日 oracle 收益（兩電池）；現任加上限的損失同量級（中間波動的利潤已經在排程裡被抓到）。

## 不可以用來說的話
- 不可以說 lag1_fc 是可行的方法：評分器不給明天的 fc，這格只用來拆解。
- 不可以把「收益 nofc ≈ ctrl」說成「負荷預測沒有用」：MAE 的讀數另有結論；只能說「在這個電池尺寸與排程器下，對收益的邊際價值在雜訊內」。
- 不可以拿 hold-out、另一年、隱藏測試資料說任何話；不可以說提交有變（沒有）。
- 第 0 天被去掉、lag 格在第 0 天退回 lag 0：報數時要講。
- ridge 探針的 38%／62% 不是神經網路的數字；本實驗的份額才是，而且只在 G ≥ Y 時有意義。
- y7 即使有效也不能說「應該進提交」：要走 110 的巢狀＋前向程序。

## 輸出
- results/130_info/configs/*.json、results/130_info/<name>_<hash>/（預測、摘要、DONE）、results/130_info/table.json（A 的格表、拆解、Y、閘門）、results/130_info/diag.json（B）；
- scripts/130_configs.py、scripts/130_run_cv.py、scripts/lib130.py、scripts/130_score.py、scripts/130_diag.py；bess/features.py 新增 y7 通道與 hist_offset（預設不變）、bess/models.py／train.py 的 revin 類別表加 y7；
- 稽核 results/130_INFO_ABLATION_CONCLUSION_AUDIT.md。報告（report/REPORT.md）與提交套件本輪不改（使用者 2026-12-09 的限制），要加 Exp44 另問。

## 修訂 1（2026-12-09 11:34 (+0800)，修訂文字裡原誤寫 11:55、依系統時鐘更正；此時 A 的 GPU 工作已排入、第一組 dfl_44__ctrl 剛跑完但沒有看任何 A 的數字；B 的第一次執行因 G4 作廢）
- **G4 的容差**：第一次執行 B，四個 G4 子項裡三個過（拆解和 = regret 3e-13；自寫無上限 LP／MILP 對 solve_exact 逐日 ≤ 0.0012；現任 /ens rollout 對 90r3 表 0.00），
  只有「無上限真實價格 rollout 對 headroom 的 lookahead-1 oracle」差 0.036／0.031 美元（282 天總和；92,566／83,321 的 4e-7），超過 $0.01。
  原因是兩套 LP 寫法（solve_lp 的 p 變數 vs 這裡的 c/d 分拆）在退化最適解上挑到不同解，投影後每日差不到一分錢。這條容差原本是為「同一段程式重現」而設，
  用在兩種等價寫法之間太緊。**修訂：這一子項容差改為 $0.10**（仍遠低於任何讀數的尺度：regret 約 2,100、單桶上限損失預期數千）；其他三子項維持 $0.01。
- **誠實列出已看到的數字**：腳本在判定作廢之前就把 lossless 的讀數印出來了（寫法錯誤，已改成先過閘門再印）。看到的：lossless regret 2,102；
  拆解 charge 側 −12,063、discharge 側 +14,165；bottom-2 命中 0.651、top-2 0.757；bottom-2 挑錯日 158 天、中位代價 $3.0；top-2 挑錯日 110 天、中位 $3.3；
  bottom-2 每個挑錯小時的價差平均 1.42 $/MWh。lossy 的讀數沒有印出來。P6 的判定因此有「已看到 lossless 一半數字」的瑕疵，稽核時標明。
- **拆解的可解讀性（因上面的數字而加）**：預先寫死的「充電側多付／放電側少賺」是精確的，但 oracle 的吞吐量比現任高（充更多電），所以充電側是負的、放電側被放大，
  兩側的份額沒有「挑錯小時」的意義。加一個**等量基準的拆解**（事先寫死公式，和原拆解一起報）：令現任當日充電量 X、平均充電價 a、平均放電價 b；oracle 為 X′、a′、b′
  （lossless 下放電量 = 充電量 + 起始 SoC 差，取充電量代表吞吐）。regret ≈ 吞吐效應 (X′ − X)(b′ − a′) + 價差效應 X[(b′ − a′) − (b − a)]；
  價差效應再拆成充電價部分 X(a − a′) 與放電價部分 X(b′ − b)。報三項的總和與各佔 regret 的比例（近似，殘差另報）。
  P6 的讀數（挑錯代價中位數）不受此影響。
