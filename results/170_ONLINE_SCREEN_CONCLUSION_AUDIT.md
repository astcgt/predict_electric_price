# 170_ONLINE_SCREEN 結論稽核

**稽核時間**：2026-12-09 14:30 (+0800)（範本產生）；同日於 CPU harness（dev 10 折、前向 7 折、四條長程 run × 5 變換 × 7 候選）與候選套件檢查完成後填寫定稿
**對應預先註冊**：results/170_ONLINE_SCREEN_PREREGISTRATION.md（commit d3cc41e 14:10，在跑任何 G／長程之前）
**判定**：無差異（兩個新機制與既有包裝在無漂移下對 W0 與對最佳成分都在雜訊內；長程 run 不惡化；沒有候選通過事後寫的無害分支；依註冊建成無損 W1 候選套件與兩電池合成套件，另依使用者要求建成策略 hedge 套件；三者都只是送驗證評測器的名單，不是「有效」的結論；提交不換）

## 結論句

1. **長程 run 不惡化。** 把前向成員不重置狀態地滾過 2～3 個連續區塊（四條 run、280 天；Y_long = 310／251），identity 下 W1 s0.25 無損 +264（3/4 run）、有損 +218（3/4）；W3 h14 有損 −26；G1 門控 −13／−5；G2 策略 hedge +146／+149（有損／無損）、FTL +200／+224——全部在 Y_long 內（無差異），沒有一個候選隨 run 變長而變差（W1 無損四條 run 的「第一區塊之後」部分 +128／−13／+6／−3；W3 有損 −14／−1／−7／+6）。+50 有損長程：W4h +675、G2 FTL +531、G2 hedge +471、G1 z2 +400、W3 +397、W1 +363（W4h 達 2Y_long 且 4/4 → 高於對照；其餘值得補種子）；×1.5 有損長程：W4h −1,077（跟 150 一樣崩）、G2 hedge +399、FTL +323、W1 +346（值得補種子）、W3／G1 −14～−50。
2. **G1 門控 W3**（只在日均殘差 |b| > z·se 時校正）：單區塊 identity 有損 dev −61／−24（z2／z3）、前向 −19／−9，比 W3 的 −64／−20 沒有更接近 0；門在 identity 的 dev 單區塊打開 59%（z2）、前向 50%，長程 identity 只有 21%～36%，+50 下 73%～98%；+50 有損 dev 拿到 +416／+323（W3 +636 的 65%／51%）、前向 +281／+275（W3 +350 的 80%）；對最佳成分：identity 無差異、+50 dev −220／−313（低於對照）。預測 P2「z2 拿到 ≥ 60%」在 dev 對、前向對，「identity 門打開 < 20%」**錯**（單區塊 50%～59%，長程 21%～36%）。
3. **G2 策略層 hedge**（W4 機制在 W0／W1／W2／W3 的輸出之間加權）：在 30 個格（dev 10 格、前向 10 格、長程 10 格）裡它格格都 ≥ −Y（單區塊最低 −39，dev ×1.5 有損），但**不是唯一**：由 table.json 重算，W3 h14（最低 −78）、G1 z2／z3（−78／−74）、G2 FTL（−32）也都 30 格 ≥ −Y；只有 W1 s0.25（−143）與 W4h（−1,097）不是。它的長程 10 格全為正（G2 FTL 與 W1 s0.25 也是；W3 與 G1 不是），4/4 run 同向的有 identity 有損、×0.7 無損、+20 有損、+50 兩電池、×1.5 兩電池。（本稽核初版寫「唯一」，2026-12-09 更正。）但對最佳成分它沒有贏：identity dev +3／−7、前向 −18／−98；+50 dev 有損對 W3 −229、前向對 W4h −104；只有前向 ×1.5 有損對 W1 +60、+20 對 W1 +22 為正（都 < Y）。×1.5 前向有損 +115、長程 +399——W4h 在同格 −1,097／−1,077，所以把專家換成「W0 的四種修正」確實避開了跟著崩掉的成員（預測 P3 的「不出現 ≤ −500」對）。平均權重：identity 下約 blend 0.3、W1 0.22～0.32、W2 0.22、W3 0.24；+50 有損 W3 升到 0.38～0.41；長程 run 裡 W1 升到 0.6。FTL 版 identity dev 有損 −21、前向 +41，+50 dev +566。
4. **封裝**（post-hoc 分支，只決定送驗證評測器的名單）：無害分支（五變換 × 兩折組 ≥ −Y、長程 ≥ −Y_long、且 +50 的 dev 與前向都 ≥ 2Y）**沒有候選通過**——G2 hedge 與 FTL 在前向 +50 有損 +312／+371 < 2Y_fwd 422，W3 h14 在 dev identity 有損 −64 過但前向 +50 +350 < 422，無損的 +50 全部 < 2Y。無損 W1 s0.25 的檢查成立（150 的十格全非負、長程 identity +264 ≥ −310）→ 依註冊建成 candidates/w1lossless.zip（G3 無損逐日差 0.0，366 天樣本內重放 120,575 對提交 120,596；96 獨立檢查 rc 0；對提交套件只改 bess/deploy.py、bess/online.py、manifest；有損排程逐位元相同）與 candidates/w1w3.zip（無損 W1 s0.25 + 有損 W3 h14；G3 兩電池 0.0；96 通過）。另依使用者「所有好的策略都可以組合」的要求，在規則之外建了 candidates/g2hedge.zip（兩電池都用 G2 hedge；bess/online.py 新增 StrategyHedge、deploy 新增 strategy_hedge 型；G3 兩電池 0.0，樣本內重放 120,615／108,551；96 獨立檢查結果記在 candidates/g2hedge.json）。三個套件的本地證據都是「不傷害、有漂移時才有用」，沒有一個在無漂移下對 W0 達 +Y；g2hedge 相對 W3 h14 的本地理由只有「長程 10 格全為正、×1.5 不跟 W4h 一起崩」，不是「唯一 30 格無害」。
5. **測試評測器的新數字（使用者第七批，抄錄於 results/170_online/test_scores.json）**：無損 84,434.28 對第一名 84,738.91（差 305，0.36%），有損 73,447.50 對 73,618.79（差 171，0.23%）。兩顆電池都落後、無損落後更多 → 150 寫的判別法指向「預測器差異或雜訊」，不是有損專屬的水準漂移。無損 LP 對仿射變換不變，所以無損的買入電量不受價格水準影響：3,752.5 MWh ÷ 樣本內每日 10.21 MWh = **367 天**，測試期是一整年（推論）；每 MWh 收益 22.5 對樣本內 32.3、有損 22.0 對 31.3，比值都是 0.70，價差約是 2024 年的七成。無損差距 0.36% 在前向雜訊尺（0.44%）內、約 dev 雜訊尺（0.12%）的三倍。

## 一、方法

- 器材量的物理量：美元——每個（組, 變換, 電池, 候選）的連續日 rollout 總收益（滿電起、每日 exact LP／MILP、結算用同一變換後的真實價格）；組 = dev 10 折（282 天）、前向 7 折（198 天）、長程四條 run（84＋84＋56＋56 = 280 天，區塊重複使用）。
- 真值／比較對象的物理量：美元——同（組, 變換, 電池）的 W0；G1／G2 另對同格「最佳成分」（W0、W1、W3、W4h 中最高者）。套件的 366 天重放是樣本內美元，只描述。測試評測器的數字是使用者貼的（抄錄於 results/170_online/test_scores.json），只做 D 與尺度的推論。
- 同一種物理量嗎：是（每格與對照同一批天、同一電池、同一排程器、同一結算價）。D 的推論用的是 MWh ÷ MWh/天，同量綱。
- 若否，合法的統計量是：（不適用）

## 二、資料

- 樣本數：n = 10 個 dev 折、7 個前向折、4 條長程 run；5 個變換 × 2 電池 × 7 個候選（W1、W3、W4h 重算，G1 z2／z3，G2 hedge／ftl）；hold-out 沒有使用（長程 run 的區塊 {3,4,5}、{6,7,8} 不含 hold-out 區塊）。
- 覆蓋度：dev 10 塊涵蓋 2024 年各季；前向與長程的成員只用更早區塊訓練（results/100_forward）；長程 run 狀態不重置（run 開始 assert 為空）；變換同時套在輸入歷史價與結算價。
- 分母／虛無的分布形狀：逐折差存於 results/170_online/table.json（per_fold_delta、per_fold_delta_best；長程 per_run_delta）；dev／前向 identity、×0.7、+50 的 132 條 postflight shape 讀數存於 results/170_online/shape_check.json；長程只有 4 條 run，依註冊不做形狀判定。雜訊尺 dev 110.8／100、前向 260／211、Y_long 310／251（事先寫死）。
- 退化檢查：dev:identity|lossy|W3:h14：sd = 17.2，最大相鄰間隔 = 29.3，主群 sd = 10.8；fwd:+50|lossy|G2:hedge：sd = 27.7，最大相鄰間隔 = 33.9，主群 sd = 13.2；fwd:identity|lossy|G2:ftl：sd = 11.2，最大相鄰間隔 = 13.1，主群 sd = 6.3；dev:identity|lossy|G2:hedge：sd = 9.6，最大相鄰間隔 = 20.9，主群 sd = 4.2
- 多峰判定：否（結論 2、3 引用的主要格裡非多峰的：所有非多峰格的最大間隔 ÷ 主群 sd = 0.83～4.54，都低於各自的臨界值 3.22（n=10）／4.79（n=7））；是的格另列、只用 Y 與同向折數判：dev identity 有損 G2 hedge（4.94）、G2 hedge 對 best（4.94）、G2 ftl 與對 best；dev identity 無損 G2 hedge 對 best；dev ×0.7 無損 G2 hedge 對 best；dev +50 有損 G1 z2／z3（4.85 等）、G2 ftl 對 best；dev +50 無損 G2 hedge；前向 identity 無損 W1 s0.25（5.16）、G2 ftl；前向 ×0.7 無損 G2 hedge 與對 best、有損 G1 z2／z3 對 best；前向 +50 無損 W1 s0.25（4.95）、有損 G1 z2／z3 對 best。共 19 格，全列在 results/170_online/shape_check.json。

## 三、背景

- 這個結論必須與下列先前結果／文獻相容：
  - results/150_online/table.json：相容——單區塊 W1 s0.25、W3 h14、W4h h14 在每格重現同數字（同 harness、同檢查點）。
  - results/160_fourier/table.json（組合對最佳成分 identity |Δ| < Y）：相容——G1／G2 對最佳成分 identity 都在 Y 內。
  - results/150_online/w4_diag.json（FTL 跟著在 ×1.5 崩掉的成員 e1full_mse）：相容——專家改成 W0 的修正版後，G2 在 ×1.5 前向 +115、長程 +399，沒有再出現 −1,000 級的格。
  - results/100_forward/forward.json：相容——長程 run 第一區塊的 W0 逐日收益與單區塊 W0 完全相同（G0L 0.0），之後區塊由 run 自己帶 SoC。
  - results/160_FOURIER_COMBOS_CONCLUSION_AUDIT.md 結論 5（每 MWh 收益比 0.70、D 由有損電量推約 350）：相容——無損電量給 367 天，且無損 LP 對價格水準不變，所以這個估計比有損的更乾淨。
  - 課程說明 p.6：相容——有狀態候選只用九個合法輸入與自身狀態；驗證評測器是允許的選擇器。

## 四、邏輯

1. 閘門：G0 單區塊 identity W0 對已存 /ens 逐折差 0.0（dev、前向、兩電池）；G0L 長程第一區塊逐日差 0.0（四條 run、五變換、兩電池）；G1 狀態 assert；G2 沒有格超過每日 oracle → 讀數可用（證據：results/170_online/table.json 的 dev.gates、fwd.gates、long.gates）。
2. 判定：單區塊與長程都用 |Δ| < Y 無差異、≥ 2Y 且同向（7/10、5/7、3/4）高於對照；identity 下三組沒有任何候選對 W0 或對最佳成分達「值得補種子」以上；+50 有損 dev G2 ftl +566、G1 z2 +416、G2 hedge +407 達「高於對照」但對最佳成分 W3 都為負（證據：results/170_online/table.json 的 verdict、verdict_best；long 的 verdict）。
3. 無害分支：table.json 的 no_harm_branch_posthoc 兩電池皆空；w1_lossless_check 三項皆 true → 依註冊建 w1lossless 與 w1w3（證據：results/170_online/table.json、candidates/w1lossless.json、candidates/w1w3.json）。
4. 套件：三個 zip 對提交 zip 逐檔 CRC 比對只有 bess/deploy.py、bess/online.py、saved_models/manifest.json 不同；w1lossless 的有損排程與提交逐位元相同；G3 逐日差 0.0（w1lossless 無損；w1w3 與 g2hedge 兩電池）；96 獨立檢查 w1lossless、w1w3 rc 0，g2hedge 見 candidates/g2hedge.json（證據：candidates/*.json、candidates/*_schedules.npz、results/96_check_schedules.npz）。
5. 事先預測：P1 對（W1 無損 +264、W3 有損 −26 都在 ±Y_long 內）；P2 部分對（W3 長程 +50 有損 +397 ≥ 2Y_long？**否**，+397 < 502，所以「W3 合計 ≥ 2Y_long」錯；z2 拿到 60% 以上對；identity 門 < 20% 錯）；P3 對（identity 對最佳成分 < Y；+50 有損對 W3 −229（dev，超出 −Y）**部分錯**；×1.5 無 ≤ −500 對）；P4 對（w1lossless 建成；有損無新候選過無害分支；W3 h14 本身也沒過，因前向 +50 < 2Y）；P5 對（證據：results/170_ONLINE_SCREEN_PREREGISTRATION.md、results/170_online/table.json）。
6. 與預先註冊的偏離：(a) G2 的 StrategyHedge 類別跑完後從 scripts/lib170.py 搬到 bess/online.py（程式碼相同）並在 bess/deploy.py 加 strategy_hedge 型，為了能封裝；harness 讀數不受影響（G3 以套件重放對 harness 同類別逐日差 0.0 驗證）；(b) candidates/g2hedge.zip 是規則外、使用者要求的套件，結論 4 標明；(b2) 2026-12-09 晚間使用者說測試評測器只剩三次上傳、可選最好的一次當最後成績，因此又在規則外建了 candidates/w1g2.zip（無損 hour_bias s0.25 m5 ＋ 有損 strategy_hedge；對提交 zip 只有 bess/deploy.py、bess/online.py、manifest 不同；G3 兩電池逐日差 0.0，樣本內重放 120,575／108,551；96 獨立檢查 rc 0，記在 candidates/w1g2.json）——它的兩個半邊分別就是 w1lossless 與 g2hedge 的無損／有損，本地讀數沒有新增；(b3) 使用者說無損與有損分開提交、各要兩個，因此再建 candidates/g2ftl.zip（無損 hour_bias s0.25 m5，排程與 w1lossless 逐位元相同；有損 strategy_hedge mode ftl；對提交 zip 只有 bess/deploy.py、bess/online.py、manifest 不同；G3 兩電池逐日差 0.0，有損樣本內重放 108,515；96 獨立檢查 rc 0，記在 candidates/g2ftl.json），同樣是規則外、使用者要求；(c) 無害分支的「+50 ≥ 2Y」用的是單區塊 dev 與前向，長程未納入條件（註冊如此）；(d) 長程四條 run 區塊重複使用，合計不是 4 個獨立樣本（證據：bess/online.py、bess/deploy.py、candidates/g2hedge.json）。

## 五、尺度

- 本效應：identity 單區塊 −80～+175（W1 無損前向）；長程 identity −26～+264；+50 有損單區塊 +275～+636、長程 +363～+675；×1.5 有損長程 −1,077（W4h）～+399（G2）。
- 同批資料裡已知可偵測的效應：tl_spo 對 mean7 +1,080／+1,391；150 的 W3 +50 +636（10/10）；W4h ×1.5 前向 −1,097；雜訊尺 110.8／100、260／211、310／251。
- 比值：0.85 = 長程 identity 最大 |Δ| 264（W1 無損）÷ Y_long 310（幅度不足）；0.58 = G2 hedge 長程 identity 有損 146 ÷ 251；2.3 = +50 有損 dev G1 z2 對 W3 |−220| ÷ 100（低於對照）；1.6 = 長程 ×1.5 有損 G2 +399 ÷ 251（值得補種子）；測試差距 0.36%（無損）÷ 前向雜訊尺 0.44% = 0.83、÷ dev 雜訊尺 0.12% = 3.0。
- **參照已驗證**：雜訊尺是現任兩種子差，同一批折上 tl_spo 對 mean7 +1,080／+1,391 與 W3 在 +50 的 +636（10/10）都遠超 Y 並被判出來。

## 六、不能宣稱

- 不能說三個候選套件「有效」或「會贏」：它們在無漂移下對 W0 都在雜訊內；它們只是送驗證評測器（允許的選擇器）的名單。
- 不能說 G2 策略 hedge「比單一策略好」：對最佳成分它沒有任何格達 +Y；它的價值是「格格不為負」，這是無害，不是增益。
- 不能把 post-hoc 無害分支說成預先的有效性規則；它是看過 150／160 的格之後寫的，只決定什麼送驗證。
- 不能把 D = 367、價差 0.70 當事實：是用我們的樣本內吞吐量反推的推論，D 要向課程確認。
- 不能說兩顆電池都落後就證明「對手預測器更好」：0.36%／0.23% 也落在前向雜訊尺內；只能說有損專屬漂移的解釋被削弱。
- 長程 run 區塊重複使用，不能當 4 個獨立樣本；不碰 hold-out、不改提交、不說 RL 已測。
