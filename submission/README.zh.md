# ECE 4800/5280 期末專題 — 電池日前排程提交套件

[English](README.md) | **中文**

**隊伍／排行榜名稱：The Grateful Grid**

## 1. 進入點

評分器會匯入根目錄的兩個檔案。兩者各自獨立執行，共用 `bess/` 套件和 `saved_models/`。

| 檔案 | 函式 |
|---|---|
| `schedule_lossless.py` | `schedule_lossless(month, day, weekday, initial_energy, days_remaining, net_load_forecast, past_net_load_forecasts, past_realized_net_load, past_realized_da_prices)` |
| `schedule_lossy.py` | `schedule_lossy(...)`，同樣的九個參數 |

| 參數 | 型別／形狀 | 意義 |
|---|---|---|
| `month`、`day`、`weekday` | 整數 | 今天的日期；weekday 1 = 星期日 … 7 = 星期六 |
| `initial_energy` | 純量，MWh | 今天開始時的儲存電量，在 [0, 5] |
| `days_remaining` | 整數 ≥ 0 | 今天之後還有幾個交易日（最後一天為 0） |
| `net_load_forecast` | 24 × 1 | 今天的日前淨負載預測 |
| `past_net_load_forecasts`、`past_realized_net_load`、`past_realized_da_prices` | 各 24 × 7 | 第 1 列 = 00–01 時 … 第 24 列 = 23–24 時；第 1 欄 = 昨天 … 第 7 欄 = 七天前 |

純量可以是 Python 數字、NumPy 純量或只有一個元素的陣列。24 小時預測的形狀可以是 (24,) 或 (24, 1)。

每個函式回傳形狀 (24, 1) 的 NumPy 陣列，每小時一個有限的 MWh 值：正值充電，負值放電。

## 2. 一次呼叫的流程

`bess/deploy.py` 依序做這些事：

1. 檢查輸入：日期範圍、`initial_energy` 在 [0, 5]、形狀、數值有限。
2. 只用這九個參數建出模型特徵。
3. 在 CPU 上執行存好的預測模型集成，依 `saved_models/manifest.json` 裡凍結的權重合併（見 §7）。
4. 用合併後的 24 小時電價預測解當天的問題，透過 SciPy 呼叫 HiGHS。無損電池用 LP（`scipy.optimize.linprog`）；有損電池用 MILP（`scipy.optimize.milp`），η = 0.95，充電／放電用二元變數。
5. 逐小時把排程截進電池限制內，並在限制內側留 1e-6 MWh 的餘裕（`bess/battery.py: project`）。
6. 用官方容許誤差 1e-7 再檢查一次：SoC 在 [−1e-7, 5 + 1e-7]，|p| ≤ 2.5 + 1e-7。
7. 回傳 (24, 1) 陣列。

每次呼叫只讀 `saved_models/`。模型只載入一次並快取；除此之外兩次呼叫之間不保存任何東西。不連網路，今天實際的電價和負載從來不是輸入。

**錯誤會丟出來，不會被藏起來。** 下列情況會丟出例外：

- 模型檔遺失或讀不了；
- 輸入格式不對；
- 電價預測出現非有限值；
- 排程沒通過最後的檢查。

例外會讓評分器停止這次執行，Validator 的私人回饋會顯示它，所以請先用 Validator 測（§4）。

只有一個針對性的退路：某天 HiGHS 完全沒有回傳解時，改用格點動態規劃解同一個預測。它的排程一定可行。

舊版會攔下所有例外、回傳全零排程。這個退路已經拿掉：它曾經藏住一個讓有損套件回傳全零排程的錯誤。

## 3. 電池模型

- 容量 5 MWh；每小時限制 −2.5 到 +2.5 MWh。
- 無損：s′ = s + p。
- 有損：s′ = s + 0.95·max(p, 0) + min(p, 0)/0.95。
- 評分器從滿電開始，SoC 跨日延續。沒有期末要求，最後剩下的電量也不加分。
- 所以每天的問題只最大化當天的預測收益，不替當天結束時的電量估值。

## 4. 執行時間與資源（Gradescope）

最新的課程公告規定每次 Gradescope 執行的上限：

| 項目 | 上限 |
|---|---|
| 總執行時間 | 40 分鐘 |
| CPU | 最多 4 顆 |
| 記憶體 | 最多 6 GB |

這取代講義原本的 30 × D 秒規則。程式不需要 GPU，PyTorch 用 2 個執行緒。

本機實測：用公布的資料（366 天），兩種電池各從滿電重播，在隔離的直譯器中、限定 4 顆 CPU（`scripts/96_independent_check.py`）。

| | 無損 | 有損 |
|---|---|---|
| 整段執行 | 5.2 s | 9.3 s |
| 最慢的一天 | 0.33 s | 0.06 s |
| 每天平均 | 0.014 s | 0.025 s |

- 匯入套件：1.5 s。模型在第一天的呼叫裡載入，已含在上面的每日時間中。
- 記憶體峰值：0.5 GB。
- 從頭到尾沒有初始化 CUDA。

manifest 裡的求解器時間上限（`time_limit_s` = 每次每日 LP/MILP 10 s）是單次求解的內部上限，和評分器的總時間上限是兩回事。本機沒有任何一次求解接近它。不過，假如 366 天每天都用滿這個上限（366 × 10 s ≈ 61 分鐘），就會超過 40 分鐘，所以總時間要靠求解維持本機這樣的速度。

**花掉五次 Tester 之前，先跑兩個 Validator 入口。** 評分環境的 Python 和套件版本沒有公布，只有 Validator 能確認相容。

## 5. 相依套件

測試環境：Python 3.10.10、numpy 2.2.6、scipy 1.15.3、torch 2.4.1（CPU）。

- `requirements.txt` 只列推論需要的：`numpy`、`scipy>=1.11`（為了 `scipy.optimize.milp`）、`torch>=2.4`。三個都在課程核可清單上。
- `requirements-experiments.txt` 再加上訓練與評估用的 `pandas`、`scikit-learn`、`matplotlib`，也都在清單上。

**LightGBM 不在核可清單上。** 只有 LightGBM 對照基準用到它：

- `bess/classical.py` 的 `"lgbm"` 分支；
- `scripts/10_s1_configs.py` 產生、由 `scripts/run_cv.py` 執行的設定。

提交的模型都沒有用它。要重跑這一個對照需要老師核可；它在 `requirements-experiments.txt` 裡是註解掉的。

`scripts/team_brief_pdf.py`（`fpdf`、`markdown_it`）是產生內部組員文件用的，沒有放進套件。

## 6. 套件結構

```
schedule_lossless.py, schedule_lossy.py   進入點
bess/                                     共用套件：battery.py（限制、投影、檢查）、solvers.py（LP/MILP/DP）、
                                          deploy.py（推論）、features.py、models.py、combo.py、data.py、train.py、dfl.py、cv.py…
saved_models/manifest.json + member_00.pt … member_11.pt   訓練好的權重（CPU、float32）
scripts/                                  資料處理、訓練、交叉驗證、選擇、打包與檢查腳本
results/                                  選擇紀錄和最終成員設定（小型 JSON，見 §8）
data/README.txt                           課程 CSV 放這裡（推論不需要）
requirements.txt, requirements-experiments.txt, README.md, README.zh.md
```

## 7. 模型與 manifest

`saved_models/manifest.json` 每種電池有一個 `"combo"` 項目，欄位如下：

- `spec`：凍結的加權組合，由邏輯成員和一個日類型錨點組成。
- `members`：每個邏輯名稱對應到它 3 個種子的檔案。
- `sources`：每個檔案複製自哪個訓練檢查點。
- `dev_name`：選中的組合名稱。

最上層的 `members` 清單是空的：所有模型都經由 `combo` 使用。每個 `member_XX.pt` 存 `{"state", "norm", "cfg"}`：

- `state`：PyTorch 權重；
- `norm`：只用 366 個訓練日算出的正規化統計量；
- `cfg`：架構和訓練設定。

| 檔案 | 模型 | 種子 | 用在 |
|---|---|---|---|
| member_00–02 | `dfl_44` | 0, 1, 2 | 無損（0.375）、有損（0.25） |
| member_03–05 | `e5fourier_dfl` | 0, 1, 2 | 無損（0.5） |
| member_06–08 | `e1full_mse` | 0, 1, 2 | 有損（0.375） |
| member_09–11 | `tl_spo_a0.5` | 0, 1, 2 | 有損（0.125） |
| —（沒有檔案） | 過去 7 天中同類日的電價平均 | — | 無損（0.125）、有損（0.25） |

## 8. 資料處理、訓練與選擇：重現訓練（程式碼全部附上）

**資料。** `bess/data.py` 讀 `data/training_data.csv` 和 `data/initial_history.csv`，並檢查：

- 欄位：`month, day_of_month, day_of_week, hour, da_net_load_forecast_mw, realized_net_load_mw, da_price_usd_per_mwh`；
- 列數是 24 的倍數，第一天的小時 1–24 依序（每一天都檢查的是 `scripts/96_independent_check.py`）；
- 7 天歷史在最前面。

它照評分器的方式建出每天的九個輸入：第 1 欄 = 昨天，今天的實際值從不使用。

特徵由 `bess/features.py` 建立。正規化統計量只用各折的訓練日擬合。

**資料切分。** 13 個連續、各 28 天的區塊。區塊 3、7、11（84 天）是本機預留檢驗資料；其餘 10 個區塊做留一區塊交叉驗證。

**種子。** 每個訓練出的成員都是 3 個種子（0、1、2，用 `--seeds` 傳入）的集成。種子寫在每個來源檔名裡（`full_seed{s}.pt.final`）。

`bess/train.py: set_seed` 設定 `random`、NumPy 和 torch 的種子。批次順序用 `torch.Generator(seed*1000+17)`；決策導向損失用 `seed+99`。

最終成員是在 GPU 上訓練的（`--device cuda`，預設值）。用 `--device cpu` 重新訓練會得到統計上等價的模型，但權重不會逐位元相同。

實驗紀錄是 `results/` 裡的預先註冊和結論稽核。完整紀錄和所有中間檢查點在專案的 GitHub repository；那 54 GB 的結果沒有放進這個套件。

```bash
pip install -r requirements-experiments.txt
# 資料：把 training_data.csv 和 initial_history.csv 放進 data/
python scripts/00_headroom.py                                    # 完美預知收益與簡單基準下限
python scripts/10_s1_configs.py && python scripts/run_cv.py --exp 10_s1 --configs results/10_s1/configs/neural_00.json --seeds 0,1
...                                                              # S2-S5：scripts/20_s2_configs.py ... 50_s5_configs.py；21_s2b（DFL x today_linear）
python scripts/84_quant_combo.py                                 # 080：在開發資料的折上做策略組合
python scripts/80_holdout_configs.py && python scripts/83_holdout_launch.py --chunks 4 --go   # 預留檢驗資料（3 個種子）
python scripts/81_holdout_analysis.py                            # 成對 bootstrap 信賴區間 + 預先註冊的選擇規則
# 第二階段（預先註冊 090）：scripts/90c_hpsearch_configs.py、90r1_configs.py、90f_rl_configs.py 產生的設定
#   用 scripts/run_cv.py --mode dev --seeds 0,1 執行（scripts/90_launch.py 只是把這些 run_cv 工作排進我們的 GPU 排程器）
python scripts/90h_members.py && python scripts/90h_combo.py     # 第一輪各類最佳 -> 成員；開發折上的多方組合
python scripts/90h_combo.py --groups r3 --out results/90r3_refine # 第三輪：細化混合權重（單純形步長 0.125）
python scripts/90_nested_score.py                                # 巢狀開發評分
python scripts/91_holdout2.py --prepare && python scripts/91_holdout2.py --evaluate   # 第二次（最後一次）看預留檢驗資料，規則 000 附錄 C
# 用全部 366 天、種子 0,1,2 重新訓練選中的成員：
python scripts/run_cv.py --exp 90_full --mode full --seeds 0,1,2 --configs results/90_full/configs/final_members.json   # tf_03、tl_spo_a0、tl_spo_a0.5
for f in results/90_full/configs/final_members2_*.json; do
  python scripts/run_cv.py --exp 90_full --mode full --seeds 0,1,2 --configs "$f"                                     # dfl_44、e5fourier_dfl、e1full_mse
done
# 打包（選擇紀錄 results/final_combo2.json 等已附上）：
python scripts/build_submission.py --out submission --zip submission_ready.zip --combo-json results/final_combo2.json
```

`scripts/93_final_build2.py` 會從預留檢驗紀錄重新產生 `results/final_combo2.json`，再呼叫 `build_submission.py`。它和預留檢驗相關腳本要在 repository 裡執行，那裡有完整的 `results/` 紀錄；套件只附 §6 列出的小型 JSON 紀錄。`results/final_build2.json` 記錄的是當初的打包指令，含伺服器上的直譯器路徑。

## 9. 本機檢查

| 腳本 | 檢查內容 |
|---|---|
| `scripts/89_cleanenv_check.py --zip submission_ready.zip` | 在 `python -I` 中從解壓後的 zip 匯入，擋掉 pandas、scikit-learn、lightgbm、matplotlib；兩個排程都不能是全零。 |
| `scripts/verify_submission.py --zip submission_ready.zip` | 從解壓後的 zip 重播預留檢驗區塊，起始 SoC 為 0、1.3、2.5、4.9。 |
| `scripts/96_independent_check.py --zip submission_ready.zip` | 用自己的 CSV 讀取器和自己的電池方程式（1e-7）。每種電池重播全部 366 天；測起始 SoC 0、1.3、2.5、4.9、5.0、不同輸入格式、重複呼叫、加壓的電價歷史；記錄時間和記憶體。 |
| `scripts/94_e2e_check2.py` | 打包後的程式重現紀錄中的預留檢驗總額，誤差在 $0.01 內。要在 repository 裡執行（需要預留檢驗的檢查點）。 |

## 10. 方法摘要

方法是預測後最適化（predict-then-optimize），搭配一個小型預測組合。組合由一條在預留檢驗數字出現之前就固定的規則選出：`results/000_STUDY_DESIGN_PREREGISTRATION.md` 附錄 C。第二次檢視的預先註冊在 `results/090_TOWARD_99_PREREGISTRATION.md`。

**無損電池。** 24 小時電價預測混合三部分，再解精確的每日 LP：

- 0.375 × `dfl_44`；
- 0.5 × `e5fourier_dfl`；
- 0.125 × 最近 7 個已公布日子中與今天同類（平日／週末）者的平均。

`dfl_44` 是小型 2 層 `today_linear` Transformer（d = 64，dropout 0），用決策導向的 SPO+ 損失混合 0.5 MSE 訓練。`e5fourier_dfl` 是同樣的架構加上 Fourier 小時特徵，用 SPO+ 損失訓練。

**有損電池。** 預測混合四部分，再解 η = 0.95 的每日 MILP：

- 0.125 × `tl_spo_a0.5`；
- 0.25 × `dfl_44`；
- 0.375 × `e1full_mse`；
- 0.25 × 同類日 7 天平均。

`tl_spo_a0.5` 是透過有損代理電池用 SPO+ 訓練的 `today_linear` Transformer。`e1full_mse` 是用 MSE 訓練的 Transformer，它的 today-token 帶有每小時的基準通道：7 天平均、標準差、中位數、昨天的電價、淨負載偏差、同類日平均。

每個神經網路成員都是 3 個種子的集成，用全部 366 天重新訓練。混合權重在開發資料的折上凍結，從來沒有用預留檢驗資料擬合。

**本機證據。** 2024 年資料；84 天預留檢驗資料從未用來調參；這是第二次也是最後一次檢視。

| 比較 | 無損 | 有損 |
|---|---|---|
| 預留檢驗收益 | 31,825 USD（完美預知的 97.5 %） | 29,210 USD（97.5 %） |
| 相對單純的 `tf_03` 預測模型 | +587 USD，95 % 信賴區間 [+54, +1,629] | +598 USD，區間 [+112, +1,532] |
| 相對 7 天平均基準 | +149 USD，區間 [−11, +303] | +203 USD，區間 [+54, +352] |

區間是成對 7 天區塊 bootstrap 的 95 % 信賴區間。

這次檢視的參賽者是在開發資料的折上選出來的，所以這些區間帶有選擇偏差。在前向鏈的折上，相對 7 天平均的領先會縮小一半以上；在另一個年份上預期的優勢是 0 到 +1 %。

## AI 協助（AI assistance）

AI 助理 Claude（Anthropic）用在：

- 撰寫研究程式碼：`bess/` 套件、資料處理、訓練與評估腳本，以及兩個排程進入點；
- 執行與記錄實驗；
- 統計分析與模型選擇：成對區塊 bootstrap 信賴區間、預留檢驗資料上的比較、最終選擇規則；
- 準備與檢查這份提交套件；
- 內部實驗紀錄和這份 README 的初稿。

所有組員都審閱過方法和程式碼。書面的課程報告由組員撰寫。
