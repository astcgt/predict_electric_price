# 050_S5_MPC_ONLINE 結論稽核

**稽核時間**：2026-12-07 02:29 (+0800)
**對應預先註冊**：results/050_S5_MPC_ONLINE_PREREGISTRATION.md
**判定**：不採用

## 結論句

多日規劃與線上調整在 dev 10 折（282 天連續 rollout）上都沒有拿回短視損失：短視損失的上界只有 1,151 美元（lossless）／824 美元（lossy），而 (a) 午夜儲能終端價值 v 在 0–20 美元/MWh 之間對 mean7 的排程**完全沒有影響**（差 0 美元；v=30 為 −90／−177，v=40 為 −1,375／−2,110），因為夜間價格高於 v、LP 仍在午夜前放光；(b) 直接預測明天 24 小時再解 48h LP（horizon 2，只執行第一天）在三種架構上都比同架構的 24h 版本差：today_linear Transformer −446／−472（h2_mse_tf_tl_1a8d6b58 vs h1_mse_tf_tl_2deed423：89,433／80,057 vs 89,879／80,529）、MLP −176／−66、decoder Transformer −819／−541；(c) 對 tf_03 兩種子 ensemble 做無狀態偏差修正（BiasCorrected）shrink 0.25 為 +254 美元（lossless，+0.28%，10 折中 7 折為正）／+204 美元（lossy，+0.25%，8 折為正），小於 2 倍種子雜訊尺 508，判「無差異」；shrink 1.0 為 −810／−702；對 mean7 做偏差修正一律為負（−112 到 −2,434）。有狀態微調（OnlineFineTune）lossless +15、lossy −795，後者全部來自單一天（fold 6 第 24 天，2024-09-05 的 614 美元尖峰日：−833），不進 hold-out。
S5 作為策略家族不採用；bias 0.25 依 070 預先註冊以固定包裝的形式帶進 hold-out 一次性比較。

## 一、方法

- 器材量的物理量：rollout 的總實際淨收益（美元，realized DA price × 排程，SoC 跨日承接）
- 真值／比較對象的物理量：同一個 rollout 程式算出的 mean7 地板、同架構 24h（horizon 1）版本、未包裝的 tf_03 ensemble 的總實際淨收益（美元）；短視損失上界 = oracle_full − oracle_lookahead_1（美元，00_headroom）
- 同一種物理量嗎：是
- 若否，合法的統計量是：不適用

## 二、資料

- 樣本數：n = 6 組 50_s5 設定 × 10 折 × 2 種子（120 次訓練）；另 (a) mean7 × 7 個 v 值 × 10 折（CPU）；(b) 同上 6 組 × 10 折 × 2 種子（120 次訓練）；(c) tf_03 兩種子 ensemble × 5 種包裝（base、bias 0.25／0.5／1.0、finetune）× 10 折 × 2 種電池（100 次 rollout）；每折測試 28–30 天連續 rollout，共 282 個 dev 天
- 覆蓋度：dev 10 個區塊涵蓋 1 月到 12 月（扣除 3 個 hold-out 區塊）
- 分母／虛無的分布形狀：S5 最佳設定（h2_mse_tf_tl_1a8d6b58）種子平均相對 mean7 的逐折差（美元）：lossless [−94, −38, 139, 47, 105, 97, −76, 40, 55, −13]、lossy [107, 27, 177, 2, 47, 52, 23, 84, 87, −10]（results/50_s5/audit_stats.json 對 results/00_headroom/headroom.json 的 mean7）
- 退化檢查：sd = 122.3（lossless）／93.9（lossy），最大相鄰間隔 = 97.0／94.5，主群 sd = 80.6829／71.9061
- 多峰判定：否（postflight shape：最大間隔 ÷ 主群 sd = 1.20 < 臨界值 3.22，lossless；lossy 1.31 < 3.22）。依預先註冊，尺度用 010 的種子雜訊尺（2 倍 = 508 美元）與短視損失上界 1,151／824。

## 三、背景

- 這個結論必須與下列先前結果／文獻相容：
  - 組員 README（48h rolling 沒有穩定優於 24h）：相容，horizon 2 在三種架構上都為負。
  - results/00_headroom/headroom.json（短視只損失 1.2%／1.0%，48h 完美預知 = 全程最適）：相容，上界本來就只有 1,151／824 美元。
  - results/010_S1_PTO_CONCLUSION_AUDIT.md（tf_03 89,879／80,529）：相容，50_s5 的 h1 對照（h1_mse_tf_tl_2deed423）與 51 的 base 都精確重現 tf_03 的數字（差 0 美元），證明程式路徑一致。
  - Online learning／test-time adaptation 文獻（同年度 dev 上效果小、跨年度才有用）：相容，bias 0.25 只有 +0.28%／+0.25%。
  - results/070_FURTHER_OPTIMIZATION_PREREGISTRATION.md（O2：bias 0.25 以固定包裝進 hold-out）：相容，dev 判「無差異」不因為 7／8 折為正而升級。
  - 事先預測 P1（最佳 v 拿回上界的 30%–70%）：矛盾——拿回 0%。處理：常數終端價值要發揮作用必須高於夜間電價（本資料夜間 ≥ 30 美元/MWh），但那時它也會讓 LP 在夜間買電囤到午夜，淨效果為負；午夜儲能的真實價值取決於明早的價格形狀，不是常數，報告中改寫為「常數終端價值無效，狀態相依的終端價值未測」。
  - 事先預測 P2（horizon 2 的增益 ≤ 最佳 v 的增益）：對（負 ≤ 0）。P3（偏差修正對 mean7 無差異、對學習模型 0–1%）：對（mean7 −112／−251，tf_03 +0.28%／+0.25%）。P4（微調在 dev 無差異）：lossless 對（+15）；lossy −795 但由單一天決定，判「無法判定」。

## 四、邏輯

1. 每一格都在同一套折、同一個 rollout、同一個 LP/MILP 下評估，只有排程器的 horizon／終端價值／預測包裝不同 → 收益差只能來自這些改動（證據：bess/cv.py、scripts/05_s5_cheap.py、scripts/51_s5_online.py、results/50_s5/h2_mse_tf_tl_1a8d6b58/config.json、results/ledger.jsonl）
2. v ∈ {0,5,10,15,20} 對 mean7 的總收益差為 0 美元、v=30／40 為負 → 常數終端價值拿不回短視損失（證據：results/05_s5_cheap/cheap.json、results/50_s5/audit_stats.json）
3. horizon 2 在三對同架構比較中全部為負：−446／−472、−176／−66、−819／−541；today_linear 版的 ensemble 差為 +16／−90（雜訊內）→ 明天的預測誤差抵銷了跨日規劃的好處（證據：results/50_s5/h2_mse_tf_tl_1a8d6b58/summary.json、results/50_s5/h1_mse_tf_tl_2deed423/summary.json、results/50_s5/h2_mse_mlp_54983e76/summary.json、results/50_s5/h1_mse_mlp_ctrl_52172a95/summary.json、results/50_s5/h2_mse_tf_e5d4ac47/summary.json、results/50_s5/audit_stats.json）
4. 51 的 base 精確重現 tf_03 ensemble（差 0／0）→ 包裝的差值可直接解讀：bias 0.25 +254／+204 < 508 判無差異；bias 1.0 −810／−702；finetune lossy −795 中 −833 來自單一天（證據：results/51_s5_online/online.json、results/50_s5/audit_stats.json）
5. 所有增益都沒有超過短視損失上界 1,151／824 → 閘門 G2 通過、沒有洩漏跡象；tv10 對 h2 MLP 的影響為 0（h2_mse_mlp_tv10_367aa2ff vs h2_mse_mlp_54983e76）（證據：results/00_headroom/headroom.json、results/50_s5/audit_stats.json）

## 五、尺度

- 本效應：S5 中唯一為正的效應 bias 0.25：+254 美元（lossless，+0.28%）／+204 美元（lossy，+0.25%）；horizon 2：−446／−472；終端價值：0
- 同批資料裡已知可偵測的效應：短視損失上界 1,151 美元（lossless）／824 美元（lossy）；mean7–oracle 差距 4,546／4,686；tf_03 相對 mean7 +708／+1,069
- 比值：0.22（lossless）／0.25（lossy）——bias 0.25 拿回短視損失上界的 22%–25%，但絕對值小於 2 倍種子雜訊尺 508

## 六、不能宣稱

- 不能說多日規劃無用：天花板只有 1%，且只測了 horizon 2 與常數終端價值；狀態相依的終端價值、更準的明日預測都沒測。
- 不能說線上偏差修正有效：dev 判無差異；hold-out 是另一年之前唯一的檢驗，且 dev 與 hold-out 同屬 2024 年。
- 不能把 OnlineFineTune 的 lossy −795 說成「微調不穩定」的通則：它是單一尖峰日（2024-09-05）的排程差異。
- 不能把 dev 的包裝增益加到 hold-out 預期上；hold-out 之後不再調 shrink。
- 不能說「48h LP 比 24h 差」是一般結論：差距在 ensemble 層級為 +16／−90，在雜訊內；只能說沒有可測的好處。
