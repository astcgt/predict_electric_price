# Preregistration for 020_S2_DFL

> English translation. The Chinese original [`../020_S2_DFL_PREREGISTRATION.md`](../020_S2_DFL_PREREGISTRATION.md) is the record; if the two differ, the Chinese original governs.

Written: 2026-12-07 00:33 (+0800). **This file was completed and committed before running any computation that produces a conclusion.**

## Question and why ask it
S2 = decision-focused learning (DFL). The first few results of 10_s1 and the ridge/LightGBM baselines all show: forecasters trained with MSE
have much lower MAE than mean7, yet their LP/MILP revenue is actually **below** the mean7 floor (best ridge 87.4k vs mean7 89.2k, lossless dev).
This is exactly the motivation for the 2nd architecture in PDF §4. Question: if the forecaster is parameterized as "mean7 + correction" (target_mode=resid_mean7, output layer zero-initialized,
so the training starting point is exactly mean7's decision) and then trained with three decision-focused losses, SPO+ / perturbed Fenchel-Young (PFYL) / entropic soft-DP regret,
can rollout revenue exceed the mean7 floor and an MSE model of the same architecture?

## Data and construction (fixed in advance)
Same as 000. The setting list is in scripts/20_s2_configs.py (fixed): models mlp(256×2) and transformer(d64,L2,decoder), hist 1 / 2,
losses dfl:spo / dfl:pfyl / dfl:softdp, mixing coefficient dfl_alpha ∈ {0, 0.5}, surrogate battery dfl_eta ∈ {1.0, 0.95},
lr ∈ {1e-4, 3e-4}, epochs ∈ {100, 300}, 2 seeds per setting; also includes MSE / Huber baselines with the same parameterization (to isolate the effect of the "loss" from the "parameterization").
The starting SoC during training is randomly sampled from 0 (60%) / 2.5 / 5.

## Readouts (fixed in advance)
Primary readout: dev 10-fold total revenue (lossless / lossy separately); baselines: mean7 (89,171 / 79,460), the MSE model with the same parameterization.
Secondary readout: MAE (expected to get worse: decision-focused losses do not guarantee MAE).

## Ruler validation (seven checks)
**V1 Units**: USD revenue.
**V2 Null non-degeneracy**: mean7's per-fold revenue varies (00_headroom).
**V3 Null shape**: same as 010.
**V4 Reachability**: upper bound oracle_full, lower bound mean7, both measured in advance; zero initialization guarantees the training starting point = mean7, so "not below mean7" is reachable.
**V5 Comparability**: same folds, same rollout, same solver.
**V6 Composite score**: not applicable.
**V7 Scale contrast**: the gap between mean7 and oracle is ,546 (lossless) / ,686 (lossy); if S2's gain relative to mean7 is < 2 times the seed noise ruler, it is judged "no difference".

## Gates and verdict criteria
- G1: every rollout of every fold and every seed is feasible.
- G2: the MSE baseline with the same parameterization must fall near mean7 (±3%); a large deviation indicates a bug in the parameterization, and S2 is void and re-examined.
- Verdict criteria: 採用 (adopt) / 不採用 (do not adopt) / 無差異 (no difference) / 無法判定 (undecidable).

## Background consistency
- Elmachtoub & Grigas 2022 (SPO+): compatible; SPO+ is expected to give better decision quality than MSE on small data.
- Berthet et al. 2020 (PFYL): compatible.
- Mensch & Blondel 2018 (differentiable DP): compatible; softdp is an application of it.
- Mandi et al. 2020 / Tang & Khalil 2022 (DFL overfits easily and often needs mixing with MSE): compatible, hence dfl_alpha=0.5 is included.
- Early results of 10_s1 (MSE models < mean7): compatible; they are the motivation for this experiment.

## Advance predictions (recorded whether right or wrong)
- P1: at least one DFL loss has dev revenue > mean7 (on both lossless and lossy), with a gain of 0.5%–2%.
- P2: PFYL or SPO+ beats softdp (softdp's temperature is harder to tune).
- P3: the blend (alpha=0.5) is more stable than pure DFL (smaller seed sd), with similar average revenue.
- P4: DFL models have clearly higher MAE than MSE models (> 1.5 times).
- P5: the lossy gain ≥ the lossless gain (there is a round-trip loss threshold, so decisions depend more on judging the size of the spread).

## What may not be claimed
- May not say DFL "forecasts more accurately"; only that it decides better.
- May not treat the best dev setting's number as hold-out performance.

## Outputs
results/20_s2/<name>_<hash>/, ledger exp=20_s2.

## Appendix A (added 2026-12-07 00:51, committed before this batch of computation): DFL with the today_linear Transformer as the backbone
010 Appendix B found that the today_linear head is the only effective head. The transformer in the original S2 list uses the decoder head (in hindsight, a poor backbone).
Added 21_s2b (scripts/21_s2b_configs.py): (a) trained from scratch: tf_03 architecture (hist 2, d128, 3 layers, today_linear, dropout 0.1) + losses dfl:spo / dfl:pfyl / dfl:softdp,
lr 3e-4, epochs 100, dfl_alpha {0, 0.5}; (b) fine-tuning: init_from = the 10_s1/tf_03 checkpoint of the same fold and same seed, losses dfl:pfyl / dfl:spo, lr {3e-5, 1e-4}, epochs {30, 100}.
2 seeds per setting. Prediction P6: the fine-tuned version beats tf_03 by 0–1%; P7: a Transformer trained with DFL from scratch ≥ the same architecture with MSE (tf_03).
