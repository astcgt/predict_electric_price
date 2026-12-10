# 最終上傳 zip 與檔案說明

[English](FINAL_ZIPS_FILES.en.md) | **中文**

適用：The Grateful Grid 組員。說明最後要上傳哪兩個 zip、裡面每個檔案在做什麼、刪掉了哪些檔案。

## 〇、最終狀態（2026-12-10 更新）

兩軌都已上傳完，分數取五次裡最好的一次，兩軌目前都是排行榜第一。

| 軌道 | 最好的一次 | 分數 | 別組最好 | 檔案數 | SHA-256（前 16 碼） |
|---|---|---|---|---|---|
| 無損 | `candidates/submit/lossless_final2.zip` | **84,967.97**（+229.06） | 84,738.91 | 114 | `da460afd9cd56634` |
| 有損 | `candidates/submit/lossy_final2.zip` | **73,646.93**（+28.14） | 73,618.79 | 109 | `2e883ab1aa72ce88` |

- 兩個 `_final2` 都是下面第一節的 zip 再往前一步。有損加「誤差截斷」；無損加截斷和「評測中微調」（評測途中每天用已公布的日子再訓練模型幾步）。說明在 `docs/FINAL_MODELS.zh.md` 第十一、十二節。
- `lossless_final2.zip` 的執行時間和其他 zip 不同：本機全年 573 秒（40 分鐘的 24%），記憶體峰值 1.7 GB；其他 zip 不到 10 秒、0.5 GB。
- 兩個 `_final2` 的執行用檔案（進入點、`bess/`、`saved_models/`）都和各自的來源包逐位元相同（33／33），獨立檢查都通過。
- 和下面的檔案結構相比，`_final2` 只多了幾支產生它們的程式（有損多 `scripts/230_last.py`；無損多 `scripts/lib180.py`、`lib190.py`、`240_last.py`、`250_explore.py`、`250_gates.py`、`250_package.py`），`bess/online.py`、`bess/deploy.py` 是較新的版本，`README.md` 第 2a 節改寫成各自的線上步驟。
- 以下第一到第八節是第一版 `lossless_final.zip`／`lossy_final.zip` 上傳前寫的，保留作紀錄。

## 一、要上傳的兩個 zip（第一版）

| 軌道 | 檔案 | 大小 | 檔案數 | SHA-256（前 16 碼） |
|---|---|---|---|---|
| 無損（lossless） | `candidates/submit/lossless_final.zip` | 14.9 MB | 108 | `7031e837aaf4d367` |
| 有損（lossy） | `candidates/submit/lossy_final.zip` | 14.9 MB | 108 | `c345fe3f15afd669` |

- 兩個 zip 都是「已交出的方法 + 一個評測中線上修正」，只差在修正加在哪一軌。
- 無損 zip 只修正無損軌；裡面的有損排程器和原本交出的一樣。有損 zip 反過來。
- 兩個 zip 都有兩個進入點，而且都能各自執行，符合規定「每個排程函式要能獨立執行」。

### 為什麼選這兩個
第 190 輪的上傳名單規則，以 28 天區塊為單位（n = 10）彙整，換算到測試集的長度與價差：

| 軌道 | 預期增益 | 標準差 | 增益 > 0 的機率 | 超過第一名差距的機率 | 為正的區塊 |
|---|---|---|---|---|---|
| 無損 | +151 | 76 | 0.98 | 0.02 | 9／10 |
| 有損 | +64 | 73 | 0.81 | 0.07 | 7／10 |

- 只有第一名有加分，所以看「超過差距的機率」。兩軌都是這個候選最高。第二高是「滾動 ridge」（無損 0.014、有損 0.021），但它的預期增益是負的（−222／−188）；其餘候選都低於 0.01。
- 這是挑上傳的規則，不是已證實的效果。對未修正的混合，dev 合計差 +10（無損）／−80（有損），前向折 +175／+17，都在雜訊尺（dev 110.8／100，前向 260／211）之內。
- 風險：這兩個 zip 還沒有測試分數。已交出的版本是 84,434.28／73,447.50。如果最後計分看的是「最後一次上傳」，有損軌大約有 19% 的機率比原版差。

## 二、資料夾結構

```
lossless_final.zip / lossy_final.zip   （兩者檔案清單相同，見第七節的差異）
├── schedule_lossless.py      ★ Tester 進入點（無損）
├── schedule_lossy.py         ★ Tester 進入點（有損）
├── bess/                     ★ 共用程式套件（推論、訓練、選擇都用它）
├── saved_models/             ★ 訓練好的模型與設定
│   ├── manifest.json             混合權重、成員檔案、線上修正設定
│   └── member_00.pt … member_11.pt   12 個模型檔（4 種模型 × 3 個種子）
├── README.md                 ● 老師規定：依賴、種子、如何重現
├── requirements.txt          ● 推論依賴（numpy、scipy、torch）
├── requirements-experiments.txt  ● 訓練與實驗依賴
├── data/README.txt           ● 說明訓練 CSV 放哪裡（CSV 本身不放）
├── results/                  ● 選擇紀錄與最終成員設定（小 JSON）
└── scripts/                  ● 資料處理、訓練、選擇、打包、檢查程式（62 支）
```

★ = Tester 執行時會讀到。● = 老師規定要交（訓練、選擇、重現用），Tester 不會讀。

## 三、Tester 執行時真正會載入的檔案（最重要）

實測：在乾淨的 `python -I` 環境呼叫兩個排程函式，實際載入的只有下面這些。

| 檔案 | 作用 |
|---|---|
| `schedule_lossless.py`、`schedule_lossy.py` | 老師指定的檔名與函式名。只做一件事：把 9 個輸入轉交給 `bess/deploy.py`。 |
| `bess/deploy.py` | **推論主程式**。檢查輸入、建特徵、跑模型、混合、套線上修正、解 LP／MILP、投影到電池限制、最後再驗一次可行性。 |
| `bess/online.py` | **線上修正**。`HourBias`：用本次評測已揭露的最近 5 天，算每個小時的預測偏差，扣掉 0.25 倍。 |
| `bess/combo.py` | 依 manifest 的權重把各成員的預測加權平均；也提供「同類型日均價」這個非神經網路成員。 |
| `bess/features.py` | 把 9 個輸入轉成模型特徵。訓練與推論共用同一段程式，避免兩邊不一致。 |
| `bess/models.py` | 模型架構（Transformer）。讀進 `.pt` 權重前要先建出同樣的網路。 |
| `bess/solvers.py` | 每日最佳化：無損用 LP，有損用 MILP（效率 0.95）；求解器沒解時改用動態規劃。 |
| `bess/battery.py` | 電池物理：容量 5 MWh、功率 ±2.5、投影、可行性檢查（容差 1e-7）。 |
| `bess/train.py`、`bess/cv.py`、`bess/data.py`、`bess/evaluator.py` | 推論只用到其中的小工具（轉 tensor、資料格式），因為 import 鏈會帶進來。 |
| `bess/__init__.py` | 套件宣告。 |
| `saved_models/manifest.json` | 每一軌的混合規格、權重、成員檔案、線上修正設定。 |
| `saved_models/member_*.pt` | 權重、正規化統計量、模型設定。 |

### 模型檔對照

| 檔案 | 模型 | 架構重點 | 用在 |
|---|---|---|---|
| member_00–02 | `dfl_44` | 2 層 Transformer，寬 64，SPO+ 與 MSE 各半 | 無損 0.375、有損 0.25 |
| member_03–05 | `e5fourier_dfl` | 3 層，寬 128，加小時傅立葉特徵，SPO+ | 無損 0.5 |
| member_06–08 | `e1full_mse` | 3 層，寬 128，多 6 個價格基準通道，MSE | 有損 0.375 |
| member_09–11 | `tl_spo_a0.5` | 3 層，寬 128，SPO+ 與 MSE 各半 | 有損 0.125 |
| （無檔案） | 同類型日均價 | 過去 7 天中同為平日／假日的逐時均價 | 無損 0.125、有損 0.25 |

### 一次呼叫的流程
1. 檢查輸入格式與範圍。
2. 用 9 個輸入建特徵。
3. 各成員預測今天 24 小時電價，依權重加權平均。
4. 這一軌有開線上修正時，扣掉最近 5 天的逐時偏差 × 0.25。
5. 解當天的 LP（無損）或 MILP（有損）。
6. 投影到電池限制，再用 1e-7 容差驗一次；不合格就報錯，不會偷偷回傳全零。

## 四、老師規定要交、Tester 不會用的檔案

老師規定：資料處理程式、訓練程式、選擇設定的程式、模型與參數、README（依賴、種子、重現方式）。

### `bess/` 裡只用於訓練與實驗的模組
| 檔案 | 作用 |
|---|---|
| `bess/dfl.py` | 決策導向損失 SPO+。出貨的三個成員用它訓練。 |
| `bess/classical.py` | ridge／LightGBM 對照組（選擇時的比較基準）。 |
| `bess/policy.py`、`bess/rl.py`、`bess/diffusion.py` | 直接策略、強化學習、擴散模型。選擇過程比較過、沒被採用；`cv.py` 會依設定載入它們。 |
| `bess/supply.py` | 供給曲線預測（第 110 輪的候選，沒被採用）。 |

### `scripts/`（62 支）
| 類別 | 檔案 | 說明 |
|---|---|---|
| **訓練入口** | `run_cv.py` | 所有模型的訓練與交叉驗證都走這支。 |
| 資料與基準 | `00_headroom.py`、`01_naive_family.py` | 全知上限與簡單基準。 |
| 第一輪搜尋設定 | `10_s1_configs.py`、`11_s1b_configs.py`、`12_s1c_configs.py`、`20_s2_configs.py`、`21_s2b_configs.py`、`30_s3_configs.py`、`31_s3b_configs.py`、`40_s4_configs.py`、`50_s5_configs.py` | 產生各策略家族的設定檔。 |
| 第一輪其他 | `05_s5_cheap.py`、`51_s5_online.py`、`70_robustness.py`、`aggregate.py` | 線上校正與壓力測試；`aggregate.py` 匯總 dev 排名，`80_holdout_configs.py` 讀它。 |
| 組合與保留集 | `84_quant_combo.py`、`85_holdout_combo.py`、`80_holdout_configs.py`、`81_holdout_analysis.py`、`81b_pick_sensitivity.py`、`82_holdout_online.py`、`83_holdout_launch.py` | 選組合、在保留集上比較、依事先寫死的規則選定。 |
| 第二輪（090） | `90c_hpsearch_configs.py`、`90c_top8.py`、`90r1_configs.py`、`90f_rl_configs.py`、`90_launch.py`、`90h_members.py`、`90h_combo.py`、`90_nested_score.py`、`90a_generalization.py`、`91_holdout2.py`、`95_a5_shipped.py` | 超參數搜尋、多路混合、巢狀評分、第二次保留集比較、壓力測試。**目前混合權重是這一輪選出來的。** |
| 第三到五輪 | `100_*.py`（8 支）、`110_combo.py`、`110_configs.py`、`110_cpu.py`、`110_nested_score.py`、`120_r2_forward.py`、`lib100.py` | 之後各輪的候選與評分，都沒有更動出貨選擇；屬於「選擇過程」所以保留。 |
| **線上修正的選擇**（本次新增） | `lib150.py`、`150_online.py`、`150_score.py`、`lib170.py`、`170_online.py`、`170_score.py`、`190_score.py` | 篩選線上修正、在前向折與多區塊上評分、套上傳名單規則。**這兩個 zip 的修正設定是這一串選出來的。** |
| 打包 | `build_submission.py`、`93_final_build2.py`、`150_package.py` | 建出貨包；`150_package.py` 在出貨包上加線上修正，建出這兩個 zip 的來源。 |
| 檢查（README 有引用） | `96_independent_check.py`、`89_cleanenv_check.py`、`verify_submission.py`、`94_e2e_check2.py` | 獨立重播全年、乾淨環境匯入、保留集重播、端到端一致性。 |

### 其他
| 檔案 | 說明 |
|---|---|
| `README.md` | 老師規定。依賴版本、種子、重現步驟、方法摘要、AI 協助聲明。本次加上：開頭一行說明這個包是哪一軌的上傳、第 2a 節說明線上修正、第 7 節的新 manifest 欄位、第 8 節的線上修正選擇與打包指令、第 10 節一段方法摘要。 |
| `requirements.txt` | 推論只需要 numpy、scipy、torch。 |
| `requirements-experiments.txt` | 訓練與實驗另外需要 pandas、scikit-learn、matplotlib。 |
| `data/README.txt` | 訓練 CSV 要放的位置；CSV 不放進 zip。 |
| `results/90_full/configs/*.json` | 最終成員的訓練設定（用全部 366 天重訓）。 |
| `results/final_combo2.json`、`results/final_build2.json` | 最終選擇與建置紀錄，`build_submission.py` 讀它。 |
| `results/91_holdout2/*.json` | 第二次保留集比較的參賽者與結果。 |
| `results/90h_combo/table.json` | 多路混合在 dev 折的結果表（約 1 MB），`lib100.py` 讀它。 |

## 五、刪掉的 27 個檔案

都不是 Tester 需要的，也不屬於資料處理、訓練或選擇；沒有任何保留的程式讀它們的輸出。

| 類別 | 檔案 | 為什麼刪 |
|---|---|---|
| 中文 README | `README.zh.md` | 與英文版重複，規定只要一份 README；英文版開頭的連結一起拿掉。 |
| 稽核文字產生器 | `00_audit_text.py`、`30_audit_text.py`、`70_audit_text.py`、`84_audit_appendix.py`、`84_audit_stats.py`、`audit_stats.py`、`audit_s3_gate.py` | 只負責寫內部稽核文件的數字。 |
| 圖表與報告 | `92_phase2_figures.py`、`101_phase3_figures.py`、`102_team_figures.py`、`make_report.py`、`report_tables.py` | 畫報告圖表、產生表格。 |
| 描述性診斷 | `06_diagnostics.py`、`110_c3_leverage.py`、`110_caruana_insample.py`、`110_elasticity.py`、`110_m_diag.py`、`120_r2_diag.py`、`90b_ceiling.py` | 只回答「為什麼」，不產生候選，也不參與選擇。 |
| 實作檢查 | `check_zero_init.py`、`90_repro_gate.py`、`110_supply_tests.py`、`100_terminal_check.py` | 程式正確性的單次檢查。 |
| 過期或無法執行 | `87_final_build.py`、`88_e2e_check.py`、`89b_starter_env_check.py` | 第一版打包與檢查已被 93／94 取代；最後一支需要不在包裡的課程 starter kit。 |

## 六、邊界判斷（保留，但可以討論）

- `bess/policy.py`、`rl.py`、`diffusion.py`、`supply.py`、`classical.py`：出貨模型沒用到，但選擇時比較過，而且 `cv.py` 會依設定載入，所以算「選擇設定的程式」。
- 第三到五輪的 `100_*`、`110_*`、`120_*`：結論都是不採用，但屬於選擇過程。
- `results/90h_combo/table.json`（約 1 MB）：選擇紀錄，`lib100.py` 會讀。
- 線上修正的選擇腳本和保留集腳本一樣，要在 GitHub repo 的完整目錄下才能重跑：它們要讀完整的 `results/` 紀錄。另外，無損 zip 裡的 `lib170.py` 會 import 一個只在 repo 新版 `bess/online.py` 才有的類別（`StrategyHedge`）；有損 zip 沒有這個問題。無損 README 已寫明；包內執行用的 `bess/online.py` 刻意不改，維持與已驗證的版本逐位元相同。

## 七、兩個 zip 的差異

| 檔案 | 無損 zip | 有損 zip |
|---|---|---|
| `saved_models/manifest.json` | 有 `online_lossless` 設定 | 有 `online_lossy` 設定 |
| `bess/online.py`、`bess/deploy.py` | 第 150 輪版本 | 第 190 輪版本（多幾個沒用到的修正類別，不影響行為） |
| `README.md` | 第 2a 節寫無損 | 第 2a 節寫有損 |

其餘 104 個檔案逐位元相同。

## 八、驗證結果

| 檢查 | 無損 zip | 有損 zip |
|---|---|---|
| 執行用檔案（進入點、`bess/`、`saved_models/`）與來源 zip 逐位元相同 | 33／33 | 33／33 |
| 全年 366 天兩軌排程與來源 zip 完全相同 | 是 | 是 |
| 獨立檢查 `96_independent_check.py` | 通過 | 通過 |
| 乾淨環境 `89_cleanenv_check.py` | 通過 | 通過 |
| 2024 全年重播收益（無損／有損） | 120,575.44／108,550.16 | 120,595.75／108,455.04 |
| 全年執行時間（修正那一軌） | 5.5 秒 | 9.4 秒 |
| 記憶體峰值 | 0.5 GB | 0.5 GB |

- 2024 重播是模型訓練過的資料，不代表測試分數。
- 上傳到 Tester 前，兩個 zip 都要先過兩個 Validator。
