# 180_RL_ONLINE 的預先註冊

寫成時間：2026-12-09 14:27 (+0800)。**本檔在跑任何會產生結論的運算之前寫完並 commit。**

## 問題與為什麼要問
使用者 2026-12-09（第八批）：「RL 線上適應就是一個新的預先註冊階段，試試看」。問題：**在評測 run 裡用強化學習／決策導向的方式線上更新**，能不能比無狀態的現任混合、或比 150／170 已測的線上包裝（MSE 微調 W6、水準尺度校正 W3、策略 hedge G2）更好？

**什麼算 RL 線上適應（事先界定）**：每天的回饋只有「昨天的實際價格」（由評測器給）；當天價格隱藏。可行的 RL 形式有三種，本輪都做：
- **R1 決策導向線上微調**：W6 的 MSE 換成 SPO+（bess/dfl.py 的 spo_plus，與 dfl_44／tl_spo 訓練時同一個 surrogate），梯度是「用預測排程 vs 用真價排程」的行動差，目標直接是收益而不是價格誤差。成員網路複本每天 3 步 AdamW、lr ∈ {1e-5, 1e-4}、緩衝 = 區塊內已揭露天、s0 用該天實際起始 SoC、surrogate 電池 η 與 DP 步長沿成員自己的 dfl 設定（無損 1.0／0.5，有損 0.95／0.0625）；護欄同 W6。無部署路徑（評測器裡做 torch 訓練、且 150 沒有為 W6 做），**只在 harness 讀**。
- **R2 SPO+ 偏差學習器**（可部署、24 個參數）：p′ = p̂ + β，每天用昨天的 (p̂, y, s0) 對 β 做一步 SPO+ 次梯度 β ← clip(β − lr·2(w*(y) − w*(2(p̂+β) − y)), ±20 $/MWh)，lr ∈ {0.2, 1.0}（梯度單位 MWh，β 單位 $/MWh）。它是「用收益梯度學的 W1」。
- **R3 Exp3 bandit**（部分回饋控制組）：在 {W0, W1 s0.25, W2 h7, W3 h14} 四個臂中每天抽一個，只用「被選臂的實際收益」更新（標準 Exp3，γ = 0.1，η = √(ln K /(K·T))，T = run 長度，seed 0）。G2 策略 hedge（170）用的是**全資訊**反事實收益；Exp3 只拿到部分回饋，預期一定更差——放進來是為了回答「RL 的 bandit 形式有沒有比全資訊 hedge 好」。
- **不做**：PPO 線上微調——090 的 PPO 策略（results/90f_rl，direct／belief × 兩電池 × 兩個 lr）離線訓練後就遠低於 tl_spo，從弱策略出發線上微調沒有意義；Q-learning 跨日終端值——140 的鏈條／終端值上限為 0。

**已看過的數字（誠實列出）**：150（results/150_online/table.json）：W6 MSE 微調 lr1e-4 identity dev −294／−47、前向 −1／+35，+50 有損 +779／+462；W1 s0.25 identity dev +10／−80、前向 +175／+17；W3 +50 有損 +636／+350。160（results/160_fourier/table.json）：組合對最佳成分 identity |Δ| < Y。170（results/170_online/table.json）：G2 全資訊 hedge 30 格全 ≥ −39，長程 identity +146／+149，×1.5 前向 +115；G1 門控沒有比 W3 更接近 0。測試評測器：無損 84,434 對 84,739、有損 73,448 對 73,619（兩顆都落後，無損落後更多）；D ≈ 367 天、價差約 0.70×。**×0.7 幾乎是 identity 的縮放，前向折為主讀**。hold-out 不碰。

## 資料與構築（事先寫死）
**harness**：scripts/lib150／lib160／lib170 同一條路（bess.combo 重建、CPU 重推論、每日 exact LP／MILP、滿電起）。變換 T = {identity, ×0.7, ×1.5, +20, +50}。
**組**：dev 10 折、前向 7 折（單區塊）；長程四條 run（170 的 long_3／long_6／long_4／long_7，狀態不重置）。
**候選**：
- R1:spo_lr1e-5、R1:spo_lr1e-4——dev 與前向，T ∈ {identity, +50}（與 150 的 W6 同格，成本考量）；長程只在 identity。
- R2:lr0.2、R2:lr1.0——全部 T、三組。
- R3:exp3——全部 T、三組（seed 0；另跑 seed 1 只在 identity 看抽樣變異）。
- 成分重算：W0、W1 s0.25、W3 h14、G2 hedge（170 類別）。W6 MSE 不重跑，引用 150 同格數字作 R1 的對照（同 harness、同檢查點、同折）。
**巢狀**：R1、R2 的 lr 每折用其他折選，巢狀總和另報。
**封裝（post-hoc 無害分支，170 同一條，只決定送驗證評測器的名單）**：R2 若在五變換 × 兩折組對 W0 都 ≥ −Y、長程 ≥ −Y_long、且 +50 的 dev 與前向都 ≥ 2Y → 建 candidates/spobias.zip（manifest 型 spo_bias；G3；96）。R1 不封裝（無部署路徑）。R3 不封裝（它是控制組）。

## 讀數（事先寫死）
- 每格對 W0 的差、逐折（run）差、同向數；R1 另對 150 的 W6 lr 同設定（同格）；R2 另對 W1 s0.25（它的 MSE 版）；R3 另對 G2 hedge（全資訊版）。
- 雜訊尺同前：dev 110.8／100、前向 260／211、Y_long 310／251。判定詞同 150（|Δ| < Y 無差異；≤ −Y 低於對照；≥ Y 值得補種子；≥ 2Y 且同向 7/10、5/7、3/4 高於對照）。總判定用專案詞彙（採用／不採用／無差異／無法判定）。
- 多重性：約 6 候選 × 5 變換 × 2 電池 × 3 組 ≈ 180 格；單格 ≥ Y 不等於有效。

## 尺規驗證（七關）
**V1 量綱**：全是同一批天、同一排程器、同一結算價（變換後）的美元；比較只在同（組, T, 電池）內。
**V2 虛無非退化**：ctrl 兩種子不同（dev 55／13、前向 130／106）；Y 下限 100。
**V3 虛無形狀**：單區塊逐折差用 postflight shape（空白分隔；n=10 臨界 3.22、n=7 臨界 4.79）；長程 4 條 run 不做形狀判定。
**V4 可達性**：+50 下 W6 MSE 已達 +779、W3 +636；門檻由種子差事先定義。
**V5 可比性**：同折、同成員檢查點、同變換、同排程器；W0 重現（G0、G0L）。R1 對 W6 的比較：同折同 harness，但 W6 數字來自 150 的執行，不是本輪重跑——寫明。
**V6 複合分數**：不適用。
**V7 尺度對比**：tl_spo 對 mean7 +1,080／+1,391；W6 +50 +779；Y 110.8／100、260／211、310／251。

## 閘門與判準（對照不過就作廢，提前結束、不看主結果）
- G0：單區塊 identity 的 W0 逐折重現已存現任 /ens ≤ $0.01；G0L：長程第一區塊逐日 = 單區塊 W0。
- GS（SPO+ 配管）：R2 在 β 固定為 0 時逐日收益 = W0（≤ $0.01）；spo_plus 對一個完美預測（p̂ = y）的梯度為 0（隨機抽 20 天檢查）。不過 → R1／R2 作廢。
- G1：每條 run 開始狀態為空（assert）；R1 的成員複本每折重建。
- G2：沒有格超過該 run 的每日 oracle。
- G3（封裝，若有）：套件 366 天重放與 harness 逐日差 ≤ $0.01；96 獨立檢查全過。

## 背景一致性（這個預測要對得上誰）
- results/150_online/table.json（W6 MSE 微調 identity ≤ 0、+50 +779／+462）：相容——R1 的 SPO+ 版預期 identity 在 Y 內或更差，+50 與 W6 在 Y 內。
- results/170_online/table.json（G2 全資訊 hedge 格格 ≥ −39）：相容——R3 部分回饋版預期每格 ≤ G2，且 identity 可能低於對照（探索成本）。
- results/90f_rl（090 PPO 離線遠低於 tl_spo）、results/090_TOWARD_99_CONCLUSION_AUDIT.md：相容——不從 PPO 出發。
- results/21_s2b（tl_spo 的 SPO+ 訓練贏 mean7 +1,080／+1,391）：相容——SPO+ 在離線訓練有效，但線上一天一筆的樣本量級不同；R2 預期與 W1 同級。
- 課程說明 p.6：相容——所有候選只用九個合法輸入與自身狀態。

## 事先預測（對錯都記）
- P1 R1 identity：dev 與前向都在 Y 內或低於對照（lr1e-4 dev 無損低於對照，同 W6）；+50 有損對 W6 同 lr 的差 |Δ| < Y。
- P2 R2 identity：與 W1 s0.25 的差 |Δ| < Y（兩折組兩電池）；+50 有損 dev 在 W1（+257）與 W3（+636）之間；長程 identity 在 ±Y_long 內。
- P3 R3 Exp3：每格 ≤ G2 hedge + Y；identity 有損 dev 低於對照（探索 25% 的天在次佳臂上）。
- P4 沒有候選對 W0 在 identity 達「值得補種子」以上；R2 若過無害分支就建 spobias.zip，否則不建（預測：不過，因前向 +50 < 2Y 這一關 170 連 W3 都沒過）。

## 不可以用來說的話
- 不能說「RL 線上適應無效」：只能說本輪三種形式（SPO+ 微調、SPO+ 偏差學習、Exp3）在本地折上沒有超過雜訊尺；PPO 線上微調沒做。
- 不能說 R1 比 W6 好或差超過 Y 以外的話；兩者不是同一次執行。
- 不能說任何套件會在測試上贏；驗證評測器才是允許的選擇器。
- 不碰 hold-out、不改提交。

## 輸出
- bess/online.py 新增 SpoBias（R2，可部署）；scripts/lib180.py（R1 OnlineSPOFineTune、R3 Exp3Bandit）、scripts/180_rl.py、180_score.py、180_shape.py；results/180_rl/{raw_dev.json, raw_fwd.json, raw_long.json, table.json, shape_check.json}。
- results/180_RL_ONLINE_CONCLUSION_AUDIT.md（postflight --check 通過才報）。
- 若 R2 過無害分支：candidates/spobias.zip 與 .json。
- 提交套件與 submission_ready.zip 的 SHA-256 不變（93085f4736ad913d…）。
