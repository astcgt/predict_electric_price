# 電池日前市場排程 — 實驗紀錄 Exp10～Exp21（接續組員的 Exp01～Exp09）

> **性質聲明**：本檔是 AI（Claude）協助撰寫的**內部實驗紀錄**，供組員整理與討論；依課程規定，提交的正式報告段落須由組員自行撰寫，並揭露 AI 協助範圍。
> 每一段的數字都來自 `results/` 下對應的 `summary.json`／`audit_stats.json`，且每個實驗都有事先註冊（`results/0x0_*_PREREGISTRATION.md`）與結論稽核（`results/0x0_*_CONCLUSION_AUDIT.md`，`postflight --check` 全過）。

## 0. 評測協定（所有實驗共用）

- **資料**：老師提供的 2024 年 366 個交易日 + 7 天初始歷史；只用這些資料（沒有外部資料、沒有預訓練模型）。
- **切分**：13 個連續 28 天區塊（最後一塊 30 天）；**hold-out = 區塊 {3, 7, 11}**（3/25–4/21、7/15–8/11、11/4–12/1，共 84 天，從頭到尾沒有拿來調參）；**dev = 其他 10 個區塊（282 天）**，做 leave-one-block-out 10 折 CV。
- **評分方式**：與評測器相同的**連續日 rollout**——每天只拿九個合法輸入，SoC 跨日承接，起始 5 MWh，`days_remaining` 遞減到 0；lossless 用 LP、lossy（η=0.95，有負電價）用 MILP；排程先投影到可行域再驗證。每組設定 2 個隨機種子，並記錄 2 種子 ensemble。
- **選模只看總收益（美元），不看 MAE。**
- **兩個固定參考點**：`mean7`（過去 7 天同時段平均價 → LP，最簡單可行法）與 `oracle`（完美預知、全區段最適）。dev 上：lossless mean7 89,171 / oracle 93,717；lossy mean7 79,460 / oracle 84,146。
- **判定尺度**：兩種子總收益差的中位數（S1：508 美元）當作「種子雜訊尺」；差距小於 2 倍雜訊尺或小於 1% 判「無差異」。

## Exp10 – 收益的天花板與地板（00_headroom）
- **測試內容**：在 dev 282 天上計算完美預知 oracle（全程、48h 前瞻、24h 短視）、以及六種不用模型的簡單法（mean7、昨天價格、上週同日、固定日型⋯）的 rollout 收益。
- **主要發現**：mean7 已拿到 oracle 的 **95.1%（lossless）／94.4%（lossy）**；48h 前瞻完美預知 = 全程最適，24h 短視只少 1.2%／1.0% → **預測可爭取的空間只有 4,546／4,686 美元，多日規劃的天花板只有約 1%**。所有後續方法都必須先打敗 mean7 這個地板。（圖 fig1_headroom）

## Exp11 – 策略 S1：預測後最適化（PTO）的架構大搜尋（10_s1）
- **測試內容**：88 組設定 × 10 折 × 2 種子（1,360 次訓練）：Transformer（3 種 head：today_linear／decoder／flat_mlp、1–4 層、d 32–256、hist 1–7 天、MSE／Huber／pinball、dropout／weight decay／epochs）、MLP、N-BEATSx-lite，加上 ridge／LightGBM 對照。評 dev 收益與 MAE。
- **主要發現**：
  - **只有 today_linear head 的 Transformer 超過 mean7**（每小時 token 直接讀出該小時價格）；最佳 tf_03（hist 2、d128、3 層、MSE、100 epochs）lossless 89,879（+0.8%）、lossy 80,529（+1.3%），= oracle 的 95.9%／95.7%。
  - **加 decoder（使用者的點子之一）反而更差**：decoder／flat_mlp head 全部低於 mean7（82k–87k）；MLP、N-BEATSx、ridge、LightGBM 也都低於 mean7。
  - **MAE 排名與收益排名脫鉤**：這些模型的 MAE（7.0–8.6）都比 mean7（10.6）低，收益卻比 mean7 低。（圖 fig2_mae_vs_revenue）
  - hist 1–2 天 ≥ 7 天（與組員 Exp05 一致，但差距在雜訊內）；lossless 的 +0.8% 在 2 倍雜訊尺內判「無差異」，lossy 的 +1.3%（10 折中 9 折為正）判「採用」。

## Exp12 – 為什麼 MAE 低、收益卻低？（06_diagnostics）
- **測試內容**：拿 dev 的 OOF 預測（mean7、ridge、ridge-resid、Transformer-decoder、MLP、N-BEATSx），每天以 s0=0 解 24h LP，算逐日 regret，並比較小時排序品質（Spearman ρ、最高／最低 2 小時命中數）、價差比值與 MAE 對 regret 的解釋力。
- **主要發現**：
  - mean7 的「**最高 2 小時命中數**」1.40 高於所有 MSE 模型（1.15–1.29），整日 Spearman ρ 與最低 2 小時則沒有差異 → 問題在**峰值小時位置判錯**。
  - 「價差被壓縮」的假設**不成立**（MSE 模型的預測價差／實際價差 0.97–1.10）。
  - 逐日 regret 與排序指標的相關（|ρ| 0.40–0.60）明顯強於與 MAE 的相關（0.09–0.35）→ **收益取決於小時排序，不是平均誤差**；這解釋了 today_linear head 為何有效，也是 S2 用決策導向損失的依據。

## Exp13 – S1 精修：局部搜尋與 Exp07 再測（11_s1b、12_s1c）
- **測試內容**：在兩個贏家附近做 24 + 16 組局部搜尋（hist 1–7、層數 1–4、d 64–256、dropout 0–0.2、epochs 50–400、wd 1e-2／1e-1、MSE／Huber、mean／resid_mean7 參數化）。
- **主要發現**：
  - today_linear 家族在 dev 已**飽和**：所有 today_linear＋mean 參數化設定落在 89,360–89,934（lossless）／80,149–80,608（lossy），即 oracle 的 95.4%–96.0%；最佳 s1c_09 只比 tf_03 多 55／79 美元（雜訊內），**S1 代表維持 tf_03**。
  - **Exp07 再測**：epochs 50／100／150 的收益差 < 2 倍雜訊尺 → 「訓練越長越好」不成立，50–150 皆可。
  - resid_mean7 參數化（預測「mean7 + 修正量」）在這個 Transformer 上**大幅變差**（−4.8%／−6.0%，且種子間極不穩定，1 月水準轉換的折最慘）；decoder head 再次全部低於 mean7。

## Exp14 – 策略 S2：決策導向學習（DFL，20_s2）
- **測試內容**：把預測器參數化為「mean7 + 修正」且輸出層零初始化（訓練起點 = mean7 的決策，已驗證誤差 < 1.9e-6），用三種決策導向損失訓練同一個 MLP／Transformer：SPO+、perturbed Fenchel-Young（PFYL）、entropic soft-DP regret；對照同參數化的 MSE／Huber。26 組 × 10 折 × 2 種子。另比較代理電池 η（1.0 vs 0.95）、與 MSE 混合（α=0.5）。
- **主要發現**：
  - **同一個 MLP，從 MSE 改成 PFYL 訓練，收益從 86,574／76,754 升到 89,318／80,260（+3.2%／+4.6%）**，而 MAE 從 8.5 變成 16.5–43.7（變差 2–5 倍）→ 決策更好 ≠ 預測更準。
  - 相對 mean7：lossless +147（無差異）、lossy +801（+1.0%，10 折全正，採用）。
  - PFYL ≈ SPO+ > soft-DP（溫度難調）；**與 MSE 混合（α=0.5）沒有變穩反而少賺 0.8%**（與文獻「DFL 需混合」矛盾，本資料上不成立）；**訓練用的代理電池 η 要與部署電池一致**（lossy 多賺 1,245 美元）。
  - 但 S2 的 MLP 仍低於 S1 的 tf_03（lossless 低 561、lossy 低 269）→ 把 DFL 搬到 today_linear 骨幹上（Exp15）。

## Exp15 – S2b：DFL × today_linear Transformer（21_s2b）
- **測試內容**：tf_03 架構（today_linear）直接用 SPO+／PFYL／soft-DP 從零訓練（α ∈ {0, 0.5}），以及從 tf_03 檢查點微調（lr 3e-5／1e-4、30／100 epochs，含 η=0.95 版）。16 組 × 10 折 × 2 種子。
- **主要發現**：
  - 從零用 SPO+ 訓練的 today_linear Transformer 是 dev 上最好的單一方法：tl_spo_a0 lossless 90,251（oracle 的 96.3%，比 tf_03 多 372、8/10 折為正）、tl_spo_a0.5 lossy 80,851（96.1%，比 tf_03 多 323、9/10 折）。相對 mean7 為 +1,080／+1,392（9/10、10/10 折）。
  - 幅度只有 +0.4%：超過 21_s2b 自己的種子雜訊尺（2×34＝68／2×56＝112 美元），但低於 Exp11 用的 S1 全實驗尺 508；而且是 16 組中挑最佳，所以 dev 上只說「方向一致、幅度小」，不下「優於 tf_03」的判定，hold-out（Exp20）的配對比較才算數。
  - 損失函數與電池交互作用：lossless 三種損失相近（SPO+ 90,251／PFYL 90,129／soft-DP 90,048），lossy 則 SPO+ ≫ PFYL（PFYL 比 tf_03 少 564，3/10 折），soft-DP 的 MAE 飆到 121 但 lossless 收益仍正常。
  - 混合係數要依電池選：lossy 上 α=0.5 比 α=0 多 217；lossless 相反（90,140 vs 90,251）。這和 Exp14「混合無益」矛盾，寫成「依電池選」，不外推。
  - 微調（從 tf_03 檢查點續訓）最佳 ft_pfyl_lr1e-4_e100_eta95 比 tf_03 多 166／281，但全部不如從零訓練；「只多訓練 100 epoch MSE」的對照 ft_mse 相對 tf_03 −44／+54（雜訊內），所以微調的增益確實來自 DFL 損失。
  - 稽核：results/020_S2_DFL_CONCLUSION_AUDIT.md 附錄 B（通過）。S2 的 hold-out 代表：tl_spo_a0（lossless）、tl_spo_a0.5（lossy）。

## Exp16 – 策略 S3：端到端直接學排程（30_s3、31_s3b）
- **測試內容**：網路把九個輸入（含 SoC、days_remaining）直接映成 24 小時動作，經可微分投影層保證可行，損失 = 多日 rollout 的負實際收益（解析式策略梯度，window 5／7 天）；MLP 與 today_linear Transformer 骨幹，lossless／lossy 各自訓練。
- **主要發現**：
  - **端到端策略全部低於 mean7 地板**：12 組 lossless、12 組 lossy 設定中沒有一組超過 mean7。lossless 最佳 pol_lossless_tf_tl_h1_lr0.001（31_s3b，today_linear 骨幹）87,499（oracle 的 93.4%，比 mean7 少 1,673，-1.88%）；lossy 最佳 pol_lossy_mlp256_h1_w7（30_s3，MLP）78,053（92.8%，少 1,407，-1.77%）。比 S1 的 tf_03 少 2,381／2,476，是五個家族中最低的。判定：不採用。
  - **閘門 G2 救了一次**：第一次執行時 bess/policy.py 的損失少一個負號，策略在做「反向套利」（收益 ≈ −mean7，例如 fold 0 −10,329 vs mean7 10,872）。G2「訓練收益必須隨 epoch 上升」抓到並作廢；修正後重跑，320 + 160 個折×種子的訓練收益全部上升且為正。
  - **為什麼學不過 PTO**：策略確實學到「低價充、高價放」（收益達 oracle 的 93%，遠高於不動作的 0），但峰值小時的排序精度不及「mean7 餵 LP」。本題的最適化層（LP/MILP）精確可解，用神經網路去學一個已能精確解出的排程，等於放棄求解器的精確性；S2 的 DFL（保留求解器、只改訓練目標）才是任務損失在本題的正確用法（Exp14／15）。
  - today_linear 骨幹（31_s3b）在 lossless 比原清單最佳多 440，在 lossy 反而少 2,120（lossy 的 tf_tl 策略種子間差 2,629，很不穩）。window 7 ≥ window 5（lossless +163／+17，lossy +351／+97），符合預先預測 P3；跨種子 sd（167.8／65.2）大於 S1／S2 但沒到 1%（P2 部分符合）。
  - 稽核：results/030_S3_POLICY_CONCLUSION_AUDIT.md（通過，判定不採用）。S3 的 hold-out 代表（家族參考）：pol_lossless_tf_tl_h1_lr0.001（lossless）、pol_lossy_mlp256_h1_w7（lossy）。

## Exp17 – 策略 S4：擴散模型情境預測（40_s4）
- **測試內容**：條件式 DDPM 直接對 24 維電價向量建模（條件 = 九個輸入的編碼），每天 DDIM 抽 K=64 條情境，以情境平均／中位數／CVaR（α=0.2, β=0.5）排程；9 組 × 10 折 × 2 種子、每組 1,500 epochs。
- **主要發現**：
  - 九組**全部低於 mean7**（最佳 −2.3%／−1.9%，lossless 10 折全負）；情境平均的 MAE（8.1）與同參數化 MSE 模型相同，收益也相同 → **風險中立的單日決策只用到條件期望，生成式分布資訊沒有帶來可測收益**（與事先的線性論證一致）。
  - CVaR 規則在 lossless 比平均規則多 0.5%（雜訊邊緣）；lossy 的 CVaR 因實作只有無損 LP（再投影）而退化 −12%，判無法判定。

## Exp18 – 策略 S5：多日規劃（MPC）與線上調整（05_s5_cheap、50_s5、51_s5_online）
- **測試內容**：(a) 午夜儲能終端價值 v ∈ {0,…,40}；(b) 直接預測明天 24 小時再解 48h LP（只執行第一天），MLP／decoder／today_linear 三種架構；(c) 用評測期間每天揭露的實際電價做無狀態偏差修正（shrink 0.25／0.5／1.0，從九個輸入重建前 5 天樣本）或有狀態 SGD 微調（使用者所稱「動態調整／active learning」在本題的合法版本）。
- **主要發現**：
  - 終端價值 0–20 對排程**完全沒影響**（LP 仍在午夜前放光），30／40 變差 → 常數終端價值拿不回短視損失。
  - **horizon 2 在三種架構上都比同架構 24h 版本差**（today_linear −446／−472）：明天的預測誤差抵銷了跨日規劃的好處；天花板本來只有 1%。
  - 偏差修正 shrink 0.25 對 tf_03 ensemble +254／+204（+0.28%／+0.25%，7–8/10 折為正）但 < 2 倍雜訊尺 → dev 判無差異，帶進 hold-out 一次性驗證；對 mean7 做偏差修正一律變差。有狀態微調 lossy −795 全部來自 2024-09-05 的 614 美元尖峰日單日，不採用。

## Exp19 – 再優化三個點（070）：O1 DFL × today_linear、O2 線上偏差修正、O3 價格水準穩健性；附量化
- **測試內容**：O1 = Exp15；O2 = shrink 0.25 固定包裝進 hold-out；O3 = 對電價做仿射壓力測試（×0.7、×1.5、+20、+50 美元/MWh，輸入與真值同時變）比較 tf_03、mean7、blend_w = w·mean7 + (1−w)·tf_03，w 由事先寫死的 maximin 規則選；D = int8 動態量化（nn.Linear）的收益變化與 CPU 延遲。
- **主要發現**：
  - **tf_03 對仿射水準移動是穩健的**（所有變換下仍高於同變換的 mean7 434–1,631 美元；事先預測「×1.5／+50 會跌破 mean7」錯）。
  - **blend 在每個變換下都比 tf_03 更穩**：最差情況的優勢從 434／629 升到 600／789（w=0.5）；未變換時 blend 也比 tf_03 多 125／30。依規則 **w* = 0.5**（兩種電池），以固定包裝進 hold-out。
  - **量化**：int8 收益 −111／−79（雜訊內、MAE 差 0.011），但延遲 5.1 → 5.9 ms/天**沒有變快**（模型極小，每日時間由 LP/MILP 主導）→ 提交用 float32。
- **主要發現（hold-out，Exp20 之後補）**：
  - **O2 偏差修正在 hold-out 沒有重現 dev 的增益**：tf_03 + bias0.25 相對未包裝的 tf_03 為 −41（95% CI [−193, +60]，lossless）／+49（CI [−80, +162]，lossy）→ 無差異；事先預測 P6（小幅正向）在 lossless 方向相反。
  - **O3 mean7 混合（w=0.5）在 hold-out 相對 tf_03 +19（CI [−151, +200]）／+62（CI [−96, +238]）**→ 無差異；但同一個包裝套在別的基底上一致地往上推（tl_spo_a0+blend 31,754／29,116，s1c_09+blend 31,722／29,089，都是各電池前五名），與 O3 的「更穩」結論方向一致。這些不是事先指定的設定，只當佐證，不用來挑提交。
  - 稽核：results/070_FURTHER_OPTIMIZATION_CONCLUSION_AUDIT.md（通過，判定無差異）。

## Exp22 – 參考量化交易：策略之間各取長處的組合優化（84_quant_combo）
- **測試內容**：成員固定為各折已存的檢查點（tf_03、tl_spo、S5 的 h2、S4 的 median 擴散、S3 的 MLP 策略，各 2 種子 ensemble），不重訓，試七類「量化式」組合：Q1 預測層組合（等權／單純形格點步長 0.25／逐小時 ridge 堆疊，成員 {mean7, tf_03, tl_spo, tf_03+bias0.25}）、Q2 決策層組合（把各策略的 24 小時排程平均再投影；S1+S2b、再加 S3／S4／S5、五家族全上）、Q3 價差門檻（充電以 p+m、放電以 p−m 計價，m ∈ {1,2,5,10} 與 m = k·近 5 天 MAE）、Q4 依近期表現配置（用揭露的實際電價重建前 5 天、算各候選的 s0=0 反事實收益，取最高或 softmax 加權）、Q5 波動度制度切換（近 7 天價格波動高 → mean7 權重 0.75，否則 0.25）、Q6 錨點改良（EWMA 半衰期 1／2／3／5 天、同日型平均）、Q7 各層最佳疊加。77 個變體 × 10 折 × 2 種電池，CPU 9 分鐘。閘門：對照重現已稽核數字（差 < 0.21 美元）、門檻 m=0 與 LP/MILP 完全相同、門檻越大 throughput 越低，三個都過。
- **主要發現**：
  - **沒有一個組合可測地超過最強的單一成員 tl_spo**：dev 最佳組合 lossless 為 0.25·tf_03 + 0.75·tl_spo（90,299，比 tl_spo 多 34、7/10 折、配對 t 1.1），lossy 為 0.5·同日型平均 + 0.5·tf_03（80,937，多 60、5/10 折、t 0.5）；兩者都遠低於種子雜訊尺（508；或 21_s2b 的 68／112）→ 無差異。等權四成員（eq4）比 tl_spo 少 93／69。
  - **逐小時學習權重的堆疊是災難**（−3,050／−3,260）：λ 由內層 MSE 選，平均權重把 2 倍以上放在 bias 成員、tf_03 為負——MSE 最佳的權重與收益脫鉤，再一次印證 Exp12。
  - **價差門檻（交易成本感知）在兩種電池都有害**：m=1 就 −168／−369，m=10 −9,276／−5,000；throughput 從 8.96 單調降到 4.92 MWh/日。LP/MILP 已把 η 算進去，門檻砍掉的是小價差但仍有利的循環；lossy 的門檻效應要在訓練目標裡處理（Exp14／15 的 DFL），事後加帶沒有用。預先預測 P3 錯。
  - **決策層平均**：S1+S2b 兩個 PTO 排程平均 ≈ 預測層等權（差 −99／−142）；加入 S3 或 S4 的排程各掉約 1,000；加 S5 掉 200。弱策略稀釋強策略，「策略組合分散風險」在單一資產、成員強弱分明時不成立。
  - **依近期表現配置／波動度切換／EWMA 錨點**都沒有超過固定 blend 或 mean7（Q4 相對 blend0.5 +123／+159；Q5 相對 tf_03 −134／−218；EWMA 半衰期 1 天相對 mean7 −314／−404，半衰期 3–5 天 ±74 內）。唯一有點意思的是**同日型平均**當錨點：lossy 上 0.5·日型 + 0.5·tf_03 比 0.5·mean7 + 0.5·tf_03 多 343、相對 mean7 本身多 648（lossless 只 +1）。
  - 依事先寫死的規則，每個電池各兩個組合以固定包裝進 hold-out（lossless：0.25·tf_03+0.75·tl_spo、eq4；lossy：日型 blend、eq4）；Q7 疊加退化成最佳單一變體（門檻全負）。稽核：results/080_QUANT_COMBO_CONCLUSION_AUDIT.md（通過，判定無差異）。
  - 注意：tl_spo 的 MAE 是 13.8（tf_03 為 6.8），它的輸出不是校準過的價格，所以上面的權重與美元門檻的數值在成員之間不可比，只看收益。

## Exp20 – Hold-out 一次性比較（80_holdout、81、82）
- **測試內容**：各家族 dev 贏家 + 參考設定（組員預設、tf_03、mean7）+ O2／O3 包裝，在 dev 全部 282 天上重新訓練（3 種子），於 84 天 hold-out 做連續 rollout；報告相對 mean7 的配對逐日差與 moving-block bootstrap（L=7、2,000 次）95% CI。**hold-out 之後不再改任何設定。**
- **主要發現**：
  - **除了 S4（兩種電池）與 S3 lossy 之外，整個場面都在 mean7 的 ±1.5% 內**：hold-out 上 mean7 本身是 oracle 的 97.0%／96.8%（dev 只有 95.1%／94.4%），「昨天電價餵 LP」31,411／28,571 也只比 mean7 少 0.8%／1.5%，而 dev 上組員參考模型比「昨天電價」多 2.3%／2.6%，hold-out 上卻是 −201／+65。這三段（3 月底、7 月中、11 月）持續性基準特別強，84 天的 bootstrap 區間寬到 ±1,000 美元以上，所以 **000 事先寫的「< 2% 或 CI 含 0 → 無差異」規則把幾乎所有比較都判成無差異**。
  - **顯著的只有負面結果**：S4 擴散情境在兩種電池都顯著低於 mean7（−1,081，CI [−1,958, −536]／−554，CI [−1,216, −139]）→ 不採用；S3 直接策略 lossy −683（CI [−1,530, −186]）→ 不採用（lossless −253，CI 含 0）；ridge 對照 lossy −100（CI [−174, −6]）CI 也不含 0，但幅度只有 0.3%。
  - **S2b（DFL × today_linear）相對 tf_03 方向在 hold-out 成立**：+409（CI [+10, +1,152]，+1.3%）lossless／+89（CI [+35, +160]，+0.3%）lossy，CI 不含 0 但幅度 < 2% → 依規則仍判無差異（dev 上 +372／+323，8/10、9/10 折）。在事先指定、dev 上評估過的設定裡，這是唯一「dev 與 hold-out 方向一致、且 CI 不含 0」的正向效應（幾個 blend／bias 包裝套在非指定基底上的列也 CI 不含 0，但那些不是事先指定的設定，只當佐證）。
  - **S5 多日 MPC（horizon 2）相對 tf_03 +4／−12**，而「全區段 oracle − 24h 短視 oracle」在 hold-out 只有 226／126（0.7%／0.4%）→ 多日規劃在這個電池尺寸上根本沒有空間可拿（P3 符合）。
  - **種子 ensemble 高於自己最佳單一種子的只有 3/10（lossless）／4/10（lossy）個模型**→ 3 種子 ensemble 的增益在 hold-out 上也在雜訊內（P7 不成立；組員 Exp09 的「飽和」在這裡表現為「看不出差別」）。
  - **分區塊看，輸給 mean7 的是 7 月 15 日–8 月 11 日那一段**：最終提交相對 mean7 在三個區塊為 +47／−385／−64（lossless）、+45／−369／+53（lossy）；夏季尖峰日的預測失誤一天就能抵掉幾週的小增益，這也是 CI 右偏、下界拉到 −1,450 的來源（fig5 累積差）。
  - **最終挑選（000 附錄 C，規則在 hold-out 數字出現前 commit；lossless 的保留意見見下一點）**：lossless D = dev 最佳 0.25·tf_03 + 0.75·tl_spo_a0（dev 90,299）→ hold-out 31,274（95.8%），相對 mean7 −401（CI [−1,450, +132]）、相對 tf_03 +37（CI [−3, +57]）；沒有候選的「vs D」區間整個 > 0（最接近的是 tl_spo_a0 單獨 +373，CI [−2, +1,120]；換 500 個 bootstrap 種子重算，0% 會翻），方向檢查過 → D 照提交。lossy D = 0.5·同日型平均 + 0.5·tf_03（dev 80,937）→ 28,735（95.9%），相對 mean7 −272（CI [−1,187, +211]）、相對 tf_03 +123（CI [−18, +258]）、相對最強成分 tf_03 +123（CI [−7, +261]）→ D 照提交。兩個組合在 hold-out 上都沒有可測地勝過自己最強的單一成分（080 附錄 A：無差異）。
  - **lossless 的保留意見**：tl_spo_a0 單獨在 hold-out 比提交的組合多 373 美元，「vs D」的 CI 下界是 −2，差 2 美元就會依規則換成它。規則是事先寫死的，所以照跑；但如果組員想改提交 tl_spo_a0 單獨（更簡單、dev 只差 34），這是合理的選擇，兩者在 hold-out 上分不出。
  - 事先預測記分（與 000 稽核一致）：P1 部分符合（S1 相對昨天 LP +1.0%／+1.7%，方向對但不到「明顯」的 2%；ridge 相對 S1 −0.4%／−0.5% 在 ±5% 內）；P2 部分符合（+1.3%／+0.3% 在 0–5% 內，但「lossy ≥ lossless」錯）；P3 符合；P4 不符合（S4 兩種電池都顯著更差，不是無差異）；P5 符合（S3 lossless 相當、lossy 顯著較低，種子變異較大）；P6 不符合（lossless 方向相反，lossy CI 含 0）；P7 不符合（3/10、4/10）。
  - 稽核：results/000_STUDY_DESIGN_CONCLUSION_AUDIT.md（通過，判定無差異）；全專案 `postflight --pairing` 9 份預先註冊都有通過的稽核。圖：fig4_holdout_{lossless,lossy}.png（各候選相對 mean7 的 CI）、fig5_cumulative_{lossless,lossy}.png。

## Exp21 – 最終提交與驗證
- **測試內容**：贏家在全部 366 天重新訓練（3 種子 ensemble）→ `build_submission.py` 打包 → `verify_submission.py` 乾淨環境匯入、hold-out 重播、任意起始 SoC 可行性、每日 CPU 時間。
- **主要發現**：
  - 提交的方法照 Exp20 的規則：**lossless = 0.25·tf_03 + 0.75·tl_spo_a0 的預測 → LP**；**lossy = 0.5·同日型 7 天平均 + 0.5·tf_03 → MILP**。tf_03、tl_spo_a0 各為全部 366 天重訓的 3 種子 ensemble（results/90_full），float32（Exp19 的量化沒有變快）。`scripts/87_final_build.py` 從 hold-out 的挑選結果直接產生 manifest（`"combo"` 區段存凍結的組合規格與成員檔），不手改任何權重。
  - **乾淨環境驗證通過**：zip 9.2 MB、64 個檔案；兩個進入點匯入成功、hold-out 84 天與任意起始 SoC（0／1.3／2.5／4.9 MWh）全部可行；每日 CPU 時間最大 0.13 s（lossless，LP）／0.02 s（lossy，MILP），上限 30 s。注意 `verify_submission.py` 印出的「hold-out 收益」用的是全資料模型，是**樣本內**數字，不是表現估計。
  - **套件與實驗數字是同一個程式**：把 hold-out 訓練的成員打包、經官方進入點重放三個 hold-out 區塊，兩種電池六個區塊總收益與 Exp20 的紀錄相差 0.0000 美元（`scripts/88_e2e_check.py`，results/88_e2e_check.json）。
  - 推論只讀 `saved_models/`，不碰網路與其他檔案；任何例外退回全零排程（永遠可行）。

## 總結比較（% 為 oracle 的比例）
### dev 10 折（seed-mean）

| 家族 | 電池 | dev 最佳設定 | 總收益（seed-mean） | 相對 mean7 | oracle 比例 | 2 種子 ensemble | MAE |
|---|---|---|---|---|---|---|---|
| S1 預測後最適化（PTO） | lossless | 12_s1c/s1c_09 | 89,934 | +763（+0.9%） | 96.0% | 89,906 | 7.3 |
| S2 決策導向學習（DFL） | lossless | 21_s2b/tl_spo_a0 | 90,251 | +1,080（+1.2%） | 96.3% | 90,265 | 13.8 |
| S3 直接策略 | lossless | 31_s3b/pol_lossless_tf_tl_h1_lr0.001 | 87,499 | -1,672（-1.9%） | 93.4% | 87,617 | nan |
| S4 擴散情境 | lossless | 40_s4/diff_resid_mean7_h2_cvar | 87,100 | -2,071（-2.3%） | 92.9% | 86,720 | 8.1 |
| S5 多日規劃 | lossless | 50_s5/h2_mse_tf_tl | 89,433 | +262（+0.3%） | 95.4% | 89,915 | 7.0 |
| 對照：ridge/LightGBM | lossless | 10_s1/ridge_resid_h2_a10000 | 88,799 | -372（-0.4%） | 94.8% | – | 10.3 |
| 參考：組員預設（hist 7/1、d64、2 層、Huber、80 ep） | lossless | 10_s1/teammate_ref | 89,475 | +304（+0.3%） | 95.5% | 89,423 | 7.7 |
| 地板：mean7 | lossless | – | 89,171 | 0 | 95.1% | – | 10.6 |
| 天花板：完美預知 oracle | lossless | – | 93,717 | +4,546 | 100% | – | 0 |
| S1 預測後最適化（PTO） | lossy | 12_s1c/s1c_09 | 80,608 | +1,148（+1.4%） | 95.8% | 80,594 | 7.3 |
| S2 決策導向學習（DFL） | lossy | 21_s2b/tl_spo_a0.5 | 80,851 | +1,391（+1.8%） | 96.1% | 80,877 | 7.2 |
| S3 直接策略 | lossy | 30_s3/pol_lossy_mlp256_h1_w7 | 78,053 | -1,407（-1.8%） | 92.8% | 78,075 | nan |
| S4 擴散情境 | lossy | 40_s4/diff_resid_mean7_h2_median | 77,921 | -1,539（-1.9%） | 92.6% | 77,764 | 8.1 |
| S5 多日規劃 | lossy | 50_s5/h2_mse_tf_tl | 80,057 | +597（+0.8%） | 95.1% | 80,473 | 7.0 |
| 對照：ridge/LightGBM | lossy | 10_s1/ridge_resid_h2_a10000 | 79,209 | -251（-0.3%） | 94.1% | – | 10.3 |
| 參考：組員預設（hist 7/1、d64、2 層、Huber、80 ep） | lossy | 10_s1/teammate_ref | 80,232 | +772（+1.0%） | 95.3% | 80,222 | 7.7 |
| 地板：mean7 | lossy | – | 79,460 | 0 | 94.4% | – | 10.6 |
| 天花板：完美預知 oracle | lossy | – | 84,146 | +4,686 | 100% | – | 0 |

圖：fig3_strategy_dev.png（各家族 dev 最佳相對 mean7）、fig6_seasonal_{lossless,lossy}.png（逐折）、fig2_mae_vs_revenue.png（MAE 與收益脫鉤）、fig8_dfl_vs_mse.png（DFL 對 MSE）、fig7_robustness.png（價格水準壓力測試）、fig9_online.png（線上調整）。

### hold-out（84 天，一次性；3 種子 ensemble）

| 電池 | 策略（3 種子 ensemble） | hold-out 84 天總收益 | 相對 mean7 | 95% CI（moving-block bootstrap） | oracle 比例 |
|---|---|---|---|---|---|
| lossless | s2b_tl_spo_a0_bias025_online | 31,774 | +99 | [-11, +199] | 97.3% |
| lossless | s2b_tl_spo_a0_blend05 | 31,754 | +79 | [+9, +153] | 97.3% |
| lossless | s1c_s1c_09_blend05 | 31,722 | +46 | [-22, +103] | 97.2% |
| lossless | s1c_s1c_09 | 31,719 | +43 | [-171, +203] | 97.2% |
| lossless | s1c_s1c_09_bias025_online | 31,701 | +26 | [-127, +137] | 97.1% |
| lossless | mean7 | 31,675 | +0 | [+0, +0] | 97.0% |
| lossless | s2b_tl_spo_a0 | 31,646 | -29 | [-265, +144] | 96.9% |
| lossless | s1_ridge_resid_h2_a10000 | 31,603 | -72 | [-154, +14] | 96.8% |
| lossless | s3b_pol_lossless_tf_tl_h1_lr0.001 | 31,422 | -253 | [-963, +156] | 96.3% |
| lossless | s2b_tl_spo_a0.5_blend05 | 31,392 | -284 | [-1,048, +122] | 96.2% |
| lossless | s1_teammate_ref_blend05 | 31,285 | -390 | [-1,412, +113] | 95.8% |
| lossless | s2b_tl_spo_a0.5 | 31,278 | -397 | [-1,360, +127] | 95.8% |
| lossless | s2b_tl_spo_a0.5_bias025_online | 31,277 | -398 | [-1,393, +134] | 95.8% |
| lossless | combo_best_single_lossless | 31,274 | -401 | [-1,450, +132] | 95.8% |
| lossless | combo_eq4_lossless | 31,272 | -403 | [-1,433, +104] | 95.8% |
| lossless | s1_tf_03_blend05 | 31,256 | -419 | [-1,404, +81] | 95.7% |
| lossless | s5_h2_mse_tf_tl | 31,241 | -434 | [-1,387, +103] | 95.7% |
| lossless | s1_tf_03 | 31,237 | -438 | [-1,424, +103] | 95.7% |
| lossless | s1_teammate_ref_bias025_online | 31,214 | -462 | [-1,445, +64] | 95.6% |
| lossless | s1_teammate_ref | 31,210 | -465 | [-1,437, +87] | 95.6% |
| lossless | s1_tf_03_bias025_online | 31,196 | -479 | [-1,467, +59] | 95.6% |
| lossless | s5_h2_mse_tf_tl_blend05 | 31,118 | -557 | [-1,578, +169] | 95.3% |
| lossless | s5_h2_mse_tf_tl_bias025_online | 31,043 | -633 | [-1,731, +112] | 95.1% |
| lossless | s4_diff_resid_mean7_h2_cvar | 30,594 | -1,081 | [-1,958, -536] | 93.7% |
| lossless | s4_diff_resid_mean7_h2_median | 30,594 | -1,081 | [-1,934, -538] | 93.7% |
| lossless | 完美預知 oracle | 32,645 | – | – | 100% |
| lossy | s2b_tl_spo_a0_bias025_online | 29,133 | +126 | [-30, +294] | 97.2% |
| lossy | s2b_tl_spo_a0_blend05 | 29,116 | +110 | [+9, +236] | 97.1% |
| lossy | s1c_s1c_09_bias025_online | 29,113 | +106 | [-58, +219] | 97.1% |
| lossy | s1c_s1c_09_blend05 | 29,089 | +83 | [+18, +143] | 97.1% |
| lossy | s1c_s1c_09 | 29,052 | +46 | [-172, +223] | 96.9% |
| lossy | mean7 | 29,007 | +0 | [+0, +0] | 96.8% |
| lossy | s2b_tl_spo_a0 | 28,951 | -55 | [-297, +175] | 96.6% |
| lossy | s1_ridge_resid_h2_a10000 | 28,907 | -100 | [-174, -6] | 96.4% |
| lossy | s2b_tl_spo_a0.5_blend05 | 28,830 | -176 | [-887, +219] | 96.2% |
| lossy | s2b_tl_spo_a0.5_bias025_online | 28,746 | -261 | [-1,209, +246] | 95.9% |
| lossy | combo_best_single_lossy | 28,735 | -272 | [-1,187, +211] | 95.9% |
| lossy | s1_teammate_ref_blend05 | 28,726 | -281 | [-1,167, +178] | 95.8% |
| lossy | s1_teammate_ref_bias025_online | 28,703 | -303 | [-1,216, +168] | 95.8% |
| lossy | combo_eq4_lossy | 28,703 | -303 | [-1,204, +179] | 95.8% |
| lossy | s2b_tl_spo_a0.5 | 28,701 | -305 | [-1,233, +201] | 95.8% |
| lossy | s1_tf_03_blend05 | 28,674 | -333 | [-1,204, +121] | 95.7% |
| lossy | s1_tf_03_bias025_online | 28,660 | -346 | [-1,255, +107] | 95.6% |
| lossy | s1_teammate_ref | 28,636 | -370 | [-1,263, +128] | 95.5% |
| lossy | s1_tf_03 | 28,612 | -395 | [-1,279, +97] | 95.5% |
| lossy | s5_h2_mse_tf_tl | 28,600 | -407 | [-1,317, +66] | 95.4% |
| lossy | s5_h2_mse_tf_tl_blend05 | 28,540 | -467 | [-1,392, +142] | 95.2% |
| lossy | s5_h2_mse_tf_tl_bias025_online | 28,538 | -468 | [-1,406, +133] | 95.2% |
| lossy | s4_diff_resid_mean7_h2_cvar | 28,453 | -554 | [-1,275, -138] | 94.9% |
| lossy | s4_diff_resid_mean7_h2_median | 28,453 | -554 | [-1,216, -139] | 94.9% |
| lossy | s3_pol_lossy_mlp256_h1_w7 | 28,324 | -683 | [-1,530, -186] | 94.5% |
| lossy | 完美預知 oracle | 29,971 | – | – | 100% |

圖：fig4_holdout_{lossless,lossy}.png、fig5_cumulative_{lossless,lossy}.png。

### 一句話總結
- 在這份資料上，**從 mean7（95% oracle）到 oracle 的 4.5k／4.7k 美元空間，dev 上最好的學習型方法只拿到約 1/4（lossless 1,080）到 3/10（lossy 1,391），hold-out 上提交的方法沒有拿到（−401／−272），而且 hold-out 84 天分不出 1% 以內的差距**。預測後最適化（S1）在 dev 上已飽和在 oracle 的 96%；決策導向訓練（S2b）是唯一 dev 與 hold-out 方向一致、CI 不含 0 的正向效應（+1.3%／+0.3%）；直接策略（S3）與擴散情境（S4）在 hold-out 顯著更差；多日規劃（S5）沒有空間；線上調整（O2）、mean7 混合（O3）與量化式組合（Exp22）都在雜訊內。
- 最終提交依事先寫死的規則選 dev 最佳的組合（tl_spo 為主的預測混合／日型錨點混合），hold-out 相對 tf_03 +37／+123、相對 mean7 −401／−272，三個比較的 CI 都含 0 → **對課程評分最實際的解讀：提交的方法與一個好的 PTO 基準等價，優勢（若有）在 1% 量級，年度間飄移可能大於這個量級**。

## 根據文獻／GitHub 還可以再優化的方向

依本專案量到的瓶頸排序（先寫「還剩多少空間」，再寫「文獻怎麼做」）：

1. **峰值小時的排序才是收益來源（Exp12），但我們的損失函數沒有直接對它最佳化。** 決策導向損失（SPO+／PFYL）已經是間接做法；更直接的是 learning-to-rank／top-k 命中損失（例如 LambdaRank 式的 pairwise loss 只對「最高／最低 2–4 小時」計分），或 Lago et al. 2021（*Applied Energy*，epftoolbox）強調的「peak timing」評估。預期空間：mean7 到 oracle 的 4.5k 美元中，S2b 目前拿到約 1.1k。
2. **午夜 SoC 的價值是狀態相依的，不是常數（Exp18）。** 常數終端價值完全無效；文獻做法是近似動態規劃／價值函數學習（Jiang & Powell 2015 的儲能套利 ADP；Kotary et al. 2021 的 end-to-end CO 綜述）：用 rollout 估 V(SoC_24, 明日特徵)，再把 V 當終端項餵給 LP。天花板只有 1%（Exp10），所以這是「最後 1%」的工程。
3. **穩健／保形決策導向學習。** 隱藏測試集可能是另一年；Chenreddy & Delage 2024、Yeh et al. 2025 的 robust／conformal DFL 直接在損失裡放不確定集。本專案的 mean7 混合（Exp19）是它的零成本近似；完整版可以讓 w 隨「今天的預測可信度」變動（例如用重建的前 5 天 OOF 誤差當權重）。Exp22 的 Q4／Q5 已試過「依近期表現／依波動度調權重」，都沒有超過固定權重；完整的 robust／conformal DFL 還沒試。
4. **每日完整重訓（daily recalibration）而不是 5 步 SGD。** epftoolbox（Lago et al.）的 LEAR／DNN 基準每天用全部已揭露資料重訓；我們的 OnlineFineTune 只做 5 步、且在尖峰日出事（Exp18）。合法版本：評測期間每天把已揭露的 (特徵, 價格) 加進緩衝、每天重訓一個小 ridge／today_linear 校正層（CPU 30 秒內做得到），只在跨年度時才可能有可測收益。
5. **lossy 專用的雙門檻決策。** η=0.95 讓「小價差」不值得交易、負電價讓「同時充放」有利可圖；Exp14 顯示代理電池 η 一致就多賺 1.6%。再進一步可以用 Mensch & Blondel 的可微分 DP 直接把 MILP 的二元充放模式納入訓練（本專案的 soft-DP 溫度沒調好），或 PyEPO（Tang & Khalil 2022）裡的 DBB／NCE 損失。
6. **Ensemble 的組成。** 組員 Exp09 顯示 3–4 個種子飽和；本專案 dev 上所有 today_linear 設定的差距都在種子雜訊內（Exp13），所以與其再調超參數，不如把「MSE 版 + SPO+ 版 + 不同 hist」混成跨目標 ensemble（Exp08 的跨架構 ensemble 思路）；成本只在訓練，推論仍 < 0.1 秒/天。不過 Exp22 的 Q1 已試過 MSE 版 + SPO+ 版的預測混合：dev 上只比 tl_spo 單獨多 34，hold-out 上反而少 373，跨目標混合的空間看來也很小。
7. **不該做的**：更大的 Transformer／更長訓練（Exp13 飽和）、擴散模型情境（Exp17：風險中立單日決策用不到分布）、純 MLP 直接策略（Exp16）。

參考實作：PyEPO（github.com/khalil-research/PyEPO，SPO+／PFYL／DBB／NCE）、epftoolbox（github.com/jeslago/epftoolbox，EPF 基準與每日重校正）、pytorch-forecasting（N-BEATS／TFT 類時間序列骨幹）、cvxpylayers／OptNet（可微分 LP 層，若要把 LP 本身放進網路）。

## 附錄 A：流程與工具
- 所有 GPU 工作經 `gpusched` 排程（佇列、顯存帳、自動分卡），`preflight` 檢查後才排；每個會產生結論的步驤先寫預先註冊並 commit，跑完寫結論稽核（`postflight --check` 全過才寫進本檔）。
- 訓練每 `ckpt_every` 個 epoch 存檢查點，`run_cv.py` 可重啟續跑；每折每種子結果獨立落檔。
- 帳號層級 keepalive 已覆蓋 Claude 對話、GPU 工作與 gpusched 佇列（24 小時閒置清除器不會觸發）。
- 修正紀錄：S3 第一版損失函數少一個負號（閘門 G2 抓到，作廢重跑，見 030 附錄 B）；S4 的 CVaR 只實作無損版；`gpu_workers` 曾由 8 調到 12 但因使用率門檻實際並行仍為 8。

## 附錄 B：對結果的保留
- 隱藏測試集可能是另一年：dev／hold-out 都在 2024 年，所有「+x%」都是同年度內的估計；lossy 的提交用同日型 7 天平均當一半的錨點；lossless 的提交以 DFL 模型為主（mean7 權重 0），對年度飄移的穩健性只在 Exp19 的仿射壓力測試裡驗過（tf_03 與 blend 都穩，tl_spo 沒有單獨壓力測試）。
- dev 最佳設定的數字有選擇偏差；只有 hold-out 的數字可以當作表現估計。
