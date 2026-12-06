# 020_S2_DFL 的預先註冊

寫成時間：2026-12-07 00:33 (+0800)。**本檔在跑任何會產生結論的運算之前寫完並 commit。**

## 問題與為什麼要問
S2 = 決策導向學習（decision-focused learning）。10_s1 的前幾組結果與 ridge/LightGBM 對照都顯示：以 MSE 訓練的預測器
MAE 比 mean7 低很多，但 LP/MILP 的收益反而**低於** mean7 地板（ridge 最佳 87.4k vs mean7 89.2k，lossless dev）。
這正是 PDF §4 第 2 種架構的動機。問：把預測器參數化為「mean7 + 修正」（target_mode=resid_mean7、輸出層零初始化，
訓練起點恰好等於 mean7 的決策），再用 SPO+／perturbed Fenchel-Young（PFYL）／entropic soft-DP regret 三種決策導向損失訓練，
rollout 收益能否超過 mean7 地板與 MSE 同架構模型？

## 資料與構築（事先寫死）
同 000。設定清單在 scripts/20_s2_configs.py（固定）：模型 mlp(256×2) 與 transformer(d64,L2,decoder)、hist 1／2、
損失 dfl:spo／dfl:pfyl／dfl:softdp、混合係數 dfl_alpha ∈ {0, 0.5}、代理電池 dfl_eta ∈ {1.0, 0.95}、
lr ∈ {1e-4, 3e-4}、epochs ∈ {100, 300}、每組 2 個種子；另含同參數化的 MSE／Huber 對照（隔離「損失」與「參數化」的效果）。
訓練時的起始 SoC 以 0（60%）／2.5／5 隨機抽樣。

## 讀數（事先寫死）
主讀數：dev 10 折總收益（lossless／lossy 分開）；對照：mean7（89,171／79,460）、同參數化 MSE 模型。
次讀數：MAE（預期變差——決策導向損失不保證 MAE）。

## 尺規驗證（七關）
**V1 量綱**：美元收益。
**V2 虛無非退化**：mean7 逐折收益有變異（00_headroom）。
**V3 虛無形狀**：同 010。
**V4 可達性**：上界 oracle_full、下界 mean7，均已事先量到；零初始化保證訓練起點 = mean7，所以「不低於 mean7」是可達的。
**V5 可比性**：同折、同 rollout、同求解器。
**V6 複合分數**：不適用。
**V7 尺度對比**：mean7 與 oracle 差距 ,546（lossless）／,686（lossy）；S2 相對 mean7 的增益若 < 2 倍種子雜訊尺，判「無差異」。

## 閘門與判準
- G1：每折每種子 rollout 全部可行。
- G2：同參數化 MSE 對照必須落在 mean7 附近（±3%）；若大幅偏離表示參數化有 bug，S2 作廢重查。
- 判準：採用／不採用／無差異／無法判定。

## 背景一致性
- Elmachtoub & Grigas 2022（SPO+）：相容，預期 SPO+ 在小資料上優於 MSE 的決策品質。
- Berthet et al. 2020（PFYL）：相容。
- Mensch & Blondel 2018（可微分 DP）：相容，softdp 為其應用。
- Mandi et al. 2020／Tang & Khalil 2022（DFL 容易過擬合、常需與 MSE 混合）：相容，故含 dfl_alpha=0.5。
- 10_s1 前段結果（MSE 模型 < mean7）：相容，是本實驗的動機。

## 事先預測（對錯都記）
- P1：至少一種 DFL 損失的 dev 收益 > mean7（lossless 與 lossy 皆然），增益 0.5%–2%。
- P2：PFYL 或 SPO+ 優於 softdp（softdp 的溫度較難調）。
- P3：混合（alpha=0.5）比純 DFL 穩定（種子 sd 較小），但平均收益相近。
- P4：DFL 模型的 MAE 明顯高於 MSE 模型（> 1.5 倍）。
- P5：lossy 的增益 ≥ lossless（有往返損耗門檻，決策更依賴價差幅度判斷）。

## 不可以用來說的話
- 不能說 DFL「預測更準」；只能說決策更好。
- 不能把 dev 最佳設定的數字當 hold-out 表現。

## 輸出
results/20_s2/<name>_<hash>/、ledger exp=20_s2。

## 附錄 A（2026-12-07 00:51 追加，於這批運算前 commit）：以 today_linear Transformer 為骨幹的 DFL
010 附錄 B 發現 today_linear head 是唯一有效的 head。原 S2 清單中的 transformer 用 decoder head（事後看是差的骨幹）。
追加 21_s2b（scripts/21_s2b_configs.py）：(a) 從零訓練：tf_03 架構（hist 2、d128、3 層、today_linear、dropout 0.1）+ 損失 dfl:spo／dfl:pfyl／dfl:softdp，
lr 3e-4、epochs 100，dfl_alpha {0, 0.5}；(b) 微調：init_from = 10_s1/tf_03 同折同種子的檢查點，損失 dfl:pfyl／dfl:spo，lr {3e-5, 1e-4}，epochs {30, 100}。
每組 2 種子。預測 P6：微調版優於 tf_03 的幅度 0–1%；P7：從零 DFL 訓練的 Transformer ≥ 同架構 MSE（tf_03）。
