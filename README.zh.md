# 電池日前市場排程（ECE 4800/5280 期末專案）

[English](README.md) | **中文**

每天在還不知道今天電價的時候，就要先排好電池 24 小時的充放電計畫。
分數是這份計畫在整段期間實際賺到的錢。

**我們的做法：把幾個神經網路的電價預測，和一個簡單的「同類日平均」取加權平均，再用精確的最佳化程式排出充放電。**

- 在 84 天預留檢驗資料上，兩種電池都拿到**完美預知收益的 97.5%**。
  完美預知收益是：事先知道今天真實電價時，最多能賺的錢。
- 最簡單的做法是：拿過去 7 天同一小時的平均電價當預測，再做最佳化。我們比它**多 0.5–0.7 個百分點**。
- **99% 做不到。** 就算今天的電價完全猜對，每天只排當天，無損電池最多也只有 98.8%。
- 我們分五個階段試了幾百種設定。真正有用的只有三件事（見下面），其他都沒有超過隨機雜訊。
- 這 84 天整個專案只看過兩次。第二次用來決定換成現在的組合，所以 97.5% 可能略為樂觀。

![三種檢驗方式下比 7 天平均多賺多少](report/figures/team1_overview.png)

*比「7 天平均價 → 最佳化」多出的部分，單位是完美預知收益的百分點。
藍：開發資料（282 天，10 折交叉驗證）。橘：只用較早月份訓練、預測之後月份（198 天）。紫：預留檢驗資料（84 天）。*

## 題目

| | 無損電池 | 有損電池 |
|---|---|---|
| 容量 | 5 兆瓦時 | 5 兆瓦時 |
| 每小時最多充或放 | 2.5 兆瓦時 | 2.5 兆瓦時 |
| 效率 | 100% | 充電 95%、放電 95% |
| 最佳化程式 | 每日線性規劃 | 每日混合整數規劃 |

- 每天能用的輸入：日期、今天的淨負載預測、過去已公布的電價和淨負載。不能用任何未來的資料。
- 資料是課程發的訓練資料：366 天的每小時日前市場電價和淨負載（用電量減掉風力和太陽能發電），外加 7 天初始歷史。

## 資料使用聲明

- 提交的所有模型，只用課程發的訓練資料（`data/training_data.csv`、`data/initial_history.csv`）和課程評測器回傳的回饋來擬合、調參和挑選。
- 訓練、調參、選模和評估都沒有使用任何外部資料集；也沒有使用預訓練模型，或用外部資料訓練的模型。
- 提交的程式不需要網路，只讀評測器提供的資料和套件自己的模型檔。
- 沒有查詢或寫死任何隱藏的電價或其他隱藏觀測值。

## 提交的方法怎麼運作

1. 幾個 Transformer 神經網路各自預測今天 24 個小時的電價。
2. 這些預測和「同類日平均」（過去 7 天裡和今天同類型的日子，平日對平日、週末對週末）用固定權重取加權平均。
3. 精確的最佳化程式把平均後的預測變成充放電計畫，再投影到電池的限制內。
4. 每天在 CPU 上不到 0.2 秒。

| 成員 | 訓練目標 | 無損電池權重 | 有損電池權重 |
|---|---|---|---|
| 加了「幾點鐘」週期特徵的 Transformer（`e5fourier_dfl`） | 賺的錢 | 50% | 0% |
| 小型 Transformer（`dfl_44`） | 賺的錢＋價格誤差 | 37.5% | 25% |
| 加了每小時參考價的 Transformer（`e1full_mse`） | 價格誤差 | 0% | 37.5% |
| 標準 Transformer（`tl_spo_a0.5`） | 賺的錢，加一半價格誤差 | 0% | 12.5% |
| 同類日平均（`daytype`） | 不用訓練 | 12.5% | 25% |

## 成績

每格是完美預知收益的百分比，斜線前是無損電池、後是有損電池。只比同一欄，不要跨欄比：每一欄的天數和難度不一樣。

| 方法 | 開發資料（282 天） | 預留檢驗資料（84 天） | 較早月份 → 之後月份（198 天） |
|---|---|---|---|
| 7 天平均 | 95.1% / 94.4% | 97.0% / 96.8% | 95.1% / 95.0% |
| 單一 Transformer，最小化價格誤差 | 95.9% / 95.7% | 95.7% / 95.5% | 95.3% / 95.5% |
| 單一 Transformer，最大化賺的錢 | 96.3% / 96.1% | 96.9% / 95.8% | 95.7% / 95.1% |
| **現在的提交** | **96.5% / 96.5%** | **97.5% / 97.5%** | **96.1% / 96.5%** |
| 價格擴增版本（待決定） | 96.4% / 96.5% | 沒有算 | 和提交只差 2 美元 |

![預留檢驗資料上比 7 天平均多賺的美元，含 95% 區間](report/figures/team5_holdout.png)

**測試排行榜**（課程 Tester，另一段沒公開的期間；每軌取五次上傳裡最好的一次）：兩軌都是第一。

| 軌道 | 我們最好的一次 | 分數 | 別組最好 |
|---|---|---|---|
| 無損 | `lossless_final2.zip`：線上偏差修正（誤差截斷）+ 評測中微調 | **84,967.97** | 84,738.91 |
| 有損 | `lossy_final2.zip`：線上偏差修正（誤差截斷） | **73,646.93** | 73,618.79 |

最後幾次上傳是看過之前的測試分數才挑的，所以這些分數不是無偏的估計。細節見 [docs/FINAL_MODELS.zh.md](docs/FINAL_MODELS.zh.md) 第十到十四節（第十三節：兩個 final2 為什麼能逆襲）。

![開發資料的收益階梯，以及每次測試上傳和別組最好分數的差距](docs/img/results_overview.png)

## 有用的三件事

只有這三件事穩定地贏過 7 天平均。

1. **每個小時各自讀出自己的價格。** 網路的輸出層讓今天第 *h* 點直接對應第 *h* 點的價格。一次輸出 24 個價格的寫法，全部輸給 7 天平均。
2. **訓練時直接最大化賺的錢，而不只是讓價格誤差最小。** 決策導向學習讓預測模型透過最佳化程式來訓練，所以它學的是抓對最便宜和最貴的那幾個小時。
3. **把不同訓練方式的模型混在一起**，再加上不用模型的同類日平均。

![同一個網路、不同訓練目標](report/figures/team3_loss.png)

## 試過但沒用的

![開發資料上每種做法的最佳設定](report/figures/team2_families.png)

- 更大的網路、把電價當成「圖」的卷積網路、多個子網路分工、隨機試 96 組模型設定。
- 強化學習（比 7 天平均少賺約 4,000 美元）、讓網路直接輸出充放電量、用擴散模型產生電價情境。
- 同時規劃兩天、給午夜剩下的電一個價值、故意保守的排程、每天重新訓練。
- 用過去 7 天擬合的供給曲線、用預測信心決定少交易、從所有模型重新挑組合。
- 把 SPO+ 訓練時人為設定的起始電量比例（0／2.5／5 兆瓦時 = 60／20／20%）改成全部 0，或部署時的實際比例（第 270 號實驗）：差都在雜訊內（+24／+14、+53／+8 美元），維持原設定。

為什麼進步空間這麼小：7 天平均已經有約 95%；電池太小推不動電價
（淨負載每多 1,000 兆瓦，電價平均只多約 2.6 美元/兆瓦時），所以唯一能改進的是預測，
而就算預測完美，能補的差距也不大。

![拿掉部分預測誤差時的收益](report/figures/team4_ceiling.png)

## 需要組裡決定的事

價格擴增版本（訓練時把歷史電價隨機放大或加價）在訓練資料上和提交賺得一樣
（用較早月份訓練的檢驗上差 −2 / +2 美元，在雜訊內）。只有在「電價整體加 50 美元/兆瓦時」的人造測試裡才比較好。
要不要換由組裡決定；理由和數字見[一頁說明](report/TEAM_BRIEF.md#需要組裡決定的事)。

## 資料夾

| 路徑 | 內容 |
|---|---|
| `submission/` | 課程評分器執行的套件：`schedule_lossless.py`、`schedule_lossy.py`、`bess/`、`saved_models/`（[README](submission/README.md)、[中文](submission/README.zh.md)） |
| `bess/` | 研究程式：資料切分、特徵、模型、決策導向訓練、最佳化程式、評分 |
| `scripts/` | 每個實驗步驟一支程式（依階段編號） |
| `results/` | 每個實驗的輸出、預先註冊與結論稽核（[英文翻譯](results/en/)） |
| `report/` | 報告和圖 |
| `data/` | 老師給的 `training_data.csv`、`initial_history.csv` |

## 圖

最終模型說明裡的圖，中英兩版（`scripts/build_findings_figures.py`、`scripts/build_model_figures.py` 加 `FIG_LANG=en` 產生英文版）。

| 圖 | English | 中文 |
|---|---|---|
| 開發資料的收益階梯與測試排行榜 | [results_overview.png](docs/img/en/results_overview.png) | [results_overview.png](docs/img/results_overview.png) |
| 366 天怎麼切 | [data_split.png](docs/img/en/data_split.png) | [data_split.png](docs/img/data_split.png) |
| 兩種電池的混合流程 | [blend.png](docs/img/en/blend.png) | [blend.png](docs/img/blend.png) |
| 混合權重搜尋與保留集第二次看 | [blend_weights.png](docs/img/en/blend_weights.png) | [blend_weights.png](docs/img/blend_weights.png) |
| 架構：dfl_44 | [arch_dfl_44.png](docs/img/en/arch_dfl_44.png) | [arch_dfl_44.png](docs/img/arch_dfl_44.png) |
| 架構：e5fourier_dfl | [arch_e5fourier_dfl.png](docs/img/en/arch_e5fourier_dfl.png) | [arch_e5fourier_dfl.png](docs/img/arch_e5fourier_dfl.png) |
| 架構：e1full_mse | [arch_e1full_mse.png](docs/img/en/arch_e1full_mse.png) | [arch_e1full_mse.png](docs/img/arch_e1full_mse.png) |
| 架構：tl_spo_a0.5（基本款） | [arch_tl_spo_a0.5.png](docs/img/en/arch_tl_spo_a0.5.png) | [arch_tl_spo_a0.5.png](docs/img/arch_tl_spo_a0.5.png) |
| 同類型日均價 | [daytype.png](docs/img/en/daytype.png) | [daytype.png](docs/img/daytype.png) |
| SPO+ 訓練的一步 | [spo_training.png](docs/img/en/spo_training.png) | [spo_training.png](docs/img/spo_training.png) |
| 猜得準不等於賺得多 | [finding_mae_vs_revenue.png](docs/img/en/finding_mae_vs_revenue.png) | [finding_mae_vs_revenue.png](docs/img/finding_mae_vs_revenue.png) |
| 哪個輸入最值錢 | [finding_information.png](docs/img/en/finding_information.png) | [finding_information.png](docs/img/finding_information.png) |
| 無損只看形狀，有損也看水準 | [finding_level.png](docs/img/en/finding_level.png) | [finding_level.png](docs/img/finding_level.png) |
| 重要廢案 | [dead_ends.png](docs/img/en/dead_ends.png) | [dead_ends.png](docs/img/dead_ends.png) |

## 文件

| 文件 | English | 中文 |
|---|---|---|
| 一頁說明（給組員） | [TEAM_BRIEF.en.md](report/TEAM_BRIEF.en.md)（[PDF](report/TEAM_BRIEF.en.pdf)） | [TEAM_BRIEF.md](report/TEAM_BRIEF.md)（[PDF](report/TEAM_BRIEF.pdf)） |
| 每個實驗的白話說明 | [TEAM_SUMMARY.en.md](report/TEAM_SUMMARY.en.md) | [TEAM_SUMMARY.md](report/TEAM_SUMMARY.md) |
| 完整實驗紀錄（Exp10–Exp43） | [REPORT.en.md](report/REPORT.en.md) | [REPORT.md](report/REPORT.md) |
| 最終模型、最後幾次上傳、為什麼拿到第一 | [FINAL_MODELS.en.md](docs/FINAL_MODELS.en.md) | [FINAL_MODELS.zh.md](docs/FINAL_MODELS.zh.md) |
| 最終上傳 zip 與檔案說明 | [FINAL_ZIPS_FILES.en.md](docs/FINAL_ZIPS_FILES.en.md) | [FINAL_ZIPS_FILES.zh.md](docs/FINAL_ZIPS_FILES.zh.md) |
| 提交套件說明 | [README.md](submission/README.md) | [README.zh.md](submission/README.zh.md) |
| 預先註冊與結論稽核 | [results/en/](results/en/) | `results/*_PREREGISTRATION.md`、`results/*_CONCLUSION_AUDIT.md` |

預先註冊與結論稽核以中文版為正式紀錄，英文版是翻譯。

## 怎麼執行

```bash
pip install -r requirements.txt          # Python 3.10；numpy、scipy>=1.11、torch>=2.4（CPU 就夠）
python scripts/build_submission.py --out submission --zip submission_ready.zip --combo-json results/final_combo2.json   # 重建 submission/ 和根目錄平鋪的 zip（不含 __pycache__）
python scripts/verify_submission.py --zip submission_ready.zip   # 在乾淨環境載入、檢查可行性、量每天的執行時間（用預留檢驗資料）
```

訓練好的模型已經在 `submission/saved_models/`，排程不需要重新訓練。
`submission/schedule_lossless.py` 和 `submission/schedule_lossy.py` 是課程評分器呼叫的兩個入口。

完整的訓練與評估流程，逐步列在 [submission/README.md](submission/README.md#reproducing-training-all-code-included)（[中文](submission/README.zh.md)）。
資料切分：13 段連續 28 天；第 3、7、11 段是預留檢驗資料；其他 10 段做「每次留一段」的交叉驗證。
