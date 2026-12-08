# ECE 4800/5280 期末專題 — 電池日前排程提交套件

[English](README.md) | **中文**

依評分器的要求，根目錄有兩個進入點：

* `schedule_lossless.py` → `schedule_lossless(month, day, weekday, initial_energy, days_remaining, net_load_forecast, past_net_load_forecasts, past_realized_net_load, past_realized_da_prices)`
* `schedule_lossy.py` → `schedule_lossy(...)`（同樣的九個參數）

兩者都交給 `bess/deploy.py` 處理，它會：(1) 檢查輸入；(2) 只用這九個參數建出合法的特徵；
(3) 在 CPU 上執行存好的預測模型集成（`saved_models/member_*.pt`，列在 `saved_models/manifest.json`）；(4) 依 manifest 裡凍結的 `"combo"` 規格
合併各個預測（見「方法摘要」）；(5) 用合併後的預測解每天的 LP（無損電池）或 MILP（有損電池，
透過 SciPy 呼叫 HiGHS）；(6) 把排程投影到精確的電池限制上，再重新檢查一次；
(7) 回傳一個有限值的 24x1 NumPy 陣列。任何一步失敗，都退回一定可行的全零排程。推論時除了
`saved_models/` 之外不讀任何檔案；不連網路；模型只載入一次並快取在記憶體中。兩次呼叫之間不保存任何東西。
實測每天的 CPU 時間：在本機重播中最多 0.13 s（無損電池）／ 0.02 s（有損電池）；上限是 30 s。

## 相依套件
Python 3.10；`numpy`、`scipy>=1.11`（為了 `scipy.optimize.milp`）、`torch>=2.4`（CPU）。見 `requirements.txt`。
`pandas`、`scikit-learn`、`lightgbm`、`matplotlib` 只有訓練／實驗腳本會用到。

## 重現訓練（程式碼全部附上）
```
# 資料：把 training_data.csv 和 initial_history.csv 放進 data/
python scripts/00_headroom.py                                   # 完美預知收益與簡單基準下限，關卡 G1/G2
python scripts/10_s1_configs.py && python scripts/run_cv.py --exp 10_s1 --configs results/10_s1/configs/neural_00.json --seeds 0,1
...                                                             # S2-S5：scripts/20_s2_configs.py ... 50_s5_configs.py；21_s2b（DFL x today_linear）
python scripts/84_quant_combo.py                                # 080：在開發資料的折上做策略組合（selection.json）
python scripts/80_holdout_configs.py && python scripts/83_holdout_launch.py --chunks 4 --go   # 只看一次的預留檢驗資料（3 個種子）
python scripts/82_holdout_online.py --mode bias; python scripts/82_holdout_online.py --mode blend; python scripts/85_holdout_combo.py
python scripts/81_holdout_analysis.py                           # 成對 bootstrap 信賴區間 + 預先註冊的最終選擇
python scripts/run_cv.py --exp 90_full --mode full --seeds 0,1,2 --configs results/90_full/configs/final_members.json       # 用 366 天重新訓練（tf_03、tl_spo）
python scripts/run_cv.py --exp 90_full --mode full --seeds 0,1,2 --configs 'results/90_full/configs/final_members2_*.json'  # 第二階段成員（dfl_44、e5fourier_dfl、e1full_mse）
python scripts/93_final_build2.py                               # 第二次檢視的選擇 -> results/final_combo2.json -> submission/ + submission_ready.zip
python scripts/verify_submission.py --zip submission_ready.zip  # 乾淨環境匯入、可行性、每天執行時間
python scripts/94_e2e_check2.py                                 # 打包後的流程能完全重現預留檢驗資料上的數字
```
隨機種子：每次訓練都有設定種子（`--seeds`）；成員檔案記錄了自己的設定和種子。資料切分：
13 個連續、各 28 天的區塊，預留檢驗區塊為 {3,7,11}，其餘 10 個區塊做留一區塊交叉驗證（見 `bess/data.py`）。
每個實驗都先做了預先註冊（`results/*_PREREGISTRATION.md`），而且每個都有一份通過的結論稽核（`results/*_CONCLUSION_AUDIT.md`）。

## 方法摘要
預測後最適化（predict-then-optimize），搭配一個小型的預測組合；組合是用一條在預留檢驗資料的數字出現之前就固定好的規則選出來的
（`results/000_STUDY_DESIGN_PREREGISTRATION.md`，附錄 C；第二次檢視的預先註冊在 `results/090_TOWARD_99_PREREGISTRATION.md`）：

* **無損電池（lossless）**：24 小時電價預測 = 0.375 x `dfl_44` + 0.5 x `e5fourier_dfl` + 0.125 x（最近 7 個已公布的日子中，
  平日／週末類型和今天相同者的平均），然後解精確的每日 LP。`dfl_44` = 小型 2 層 `today_linear` Transformer（d=64，dropout 0），
  用決策導向的 SPO+ 損失混合 0.5 MSE 訓練；`e5fourier_dfl` = 同樣的架構加上 Fourier 小時特徵，用 SPO+ 損失訓練。
* **有損電池（lossy）**：預測 = 0.125 x `tl_spo_a0.5` + 0.25 x `dfl_44` + 0.375 x `e1full_mse` + 0.25 x（同類日 7 天平均），然後
  解 eta = 0.95 的每日 MILP（充電／放電用二元變數）。`tl_spo_a0.5` = 透過有損代理電池用 SPO+ 訓練的 `today_linear` Transformer；
  `e1full_mse` = 用 MSE 訓練的 Transformer，它的 today-token 帶有每小時的基準通道（7 天平均／標準差／中位數、
  昨天的電價、淨負載偏差、同類日平均）。
* 每個神經網路成員都是 3 個種子的集成，用全部 366 天重新訓練（`results/90_full`）；混合權重是在開發資料的折上凍結的
  （巢狀選擇），從來沒有用預留檢驗資料擬合。

本機證據（2024 年資料；84 天預留檢驗資料從未用來調參；這是第二次也是最後一次檢視）：無損電池 31,825 USD（完美預知收益的
97.5 %），有損電池 29,210 USD（97.5 %）；相對於單純的 `tf_03` 預測模型 +587 / +598 USD（成對 7 天區塊 bootstrap 95 % 信賴區間
[+54, +1,629] / [+112, +1,532]），相對於 7 天平均基準 +149 / +203 USD（信賴區間 [-11, +303] / [+54, +352]），相對於第一階段的
提交（0.25 tf_03 + 0.75 tl_spo；0.5 同類日平均 + 0.5 tf_03）+551 / +475 USD（信賴區間 [+38, +1,571] / [-7, +1,415]）。
這次第二次檢視的參賽者是在開發資料的折上選出來的，所以這些區間帶有選擇偏差；在前向鏈的開發折上
（只用較早的區塊訓練），學習型模型相對於 7 天平均的領先會縮小一半以上，所以在另一個年份上預期的優勢是 0 到 +1 %。
五類策略的完整比較、超參數／強化學習／MoE／CNN 搜尋，以及多方組合，都在 `report/REPORT.md`；
`results/91_holdout2/holdout2.json` 存有每個參賽者在預留檢驗資料上的數字。

## AI 協助（AI assistance）
研究程式碼（`bess/` 套件、資料處理、訓練與評估腳本，以及兩個排程進入點）是用 AI 助理 Claude（Anthropic）撰寫的；
實驗的執行與記錄、統計分析與模型選擇（成對區塊 bootstrap 信賴區間、預留檢驗資料上的比較、最終選擇規則），
以及內部實驗紀錄和這份 README 的初稿，也都使用了它。所有組員都審閱過方法和程式碼。
書面的課程報告由組員撰寫。
