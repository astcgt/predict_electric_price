# Preregistration for 010_S1_PTO

> English translation. The Chinese original [`../010_S1_PTO_PREREGISTRATION.md`](../010_S1_PTO_PREREGISTRATION.md) is the record; if the two differ, the Chinese original governs.

Written: 2026-12-07 00:15 (+0800). **This file was completed and committed before running any computation that produces a conclusion.**

## Question and why ask it
S1 = predict-then-optimize (PTO, trained for forecast accuracy). Question: on dev 10-fold CV,
(a) which forecaster family (ridge / LightGBM baselines, MLP, N-BEATSx-lite, Transformer encoder + three heads) gives the highest rollout revenue;
(b) whether the decoder head proposed by team members (24 hourly queries doing cross-attention) and the prediction head variants beat the team members' original today_linear head;
(c) which of 1 / 2 / 7 days of history is best (retesting team member Exp05).
Why: 00_headroom shows that mean7 fed to the LP already reaches 95% of oracle, and the total room forecasting can win back is only about 3–5%, so we first need to know whether the gaps between forecasters are larger than seed noise.

## Data and construction (fixed in advance)
Same as 000: dev 10-fold leave-one-block-out, each fold trains on 254 days and tests a continuous rollout of 28–30 days; the three hold-out blocks are not touched.
Search space (random sampling, written in advance in scripts/10_s1_configs.py): ridge 12 settings, LightGBM 8 settings, MLP 24 settings, Transformer 32 settings, N-BEATSx-lite 12 settings; 2 seeds per setting (0,1).
Training uses a fixed number of epochs (cosine schedule, no early stopping); the number of epochs is itself a hyperparameter. The scheduler is always LP (lossless) / MILP (lossy), with terminal value 0.

## Readouts (fixed in advance)
Primary readout: the seed average of dev 10-fold total revenue (USD), separately for lossless / lossy; secondary readouts: total revenue of the seed ensemble, 24h MAE.
Noise ruler: the difference in total revenue between the two seeds of the same setting (median across all settings).

## Ruler validation (seven checks)
**V1 Units**: USD revenue, the same quantity as the objective.
**V2 Null non-degeneracy**: the per-fold revenue of the mean7 baseline varies (already confirmed by 00_headroom: 5828–11119).
**V3 Null shape**: the revenue distribution across settings is expected to be unimodal and slightly left-skewed (a few settings whose training fails are very poor); use seed differences as the noise ruler, not a normal assumption.
**V4 Reachability**: the upper bound is oracle_full (dev lossless 93,717 / lossy 84,146), the lower bound is mean7 (89,171 / 79,460); the reachable range is explicit and set in advance by 00_headroom.
**V5 Comparability**: same folds, same rollout, same solver; only the forecaster differs.
**V6 Composite score**: not applicable.
**V7 Scale contrast**: the gap between mean7 and oracle (lossless $4,546, lossy $4,686) is the known detectable effect. If the gap between two settings is smaller than 2 times the seed noise ruler, it is judged "no difference".

## Gates and verdict criteria
- G1: every rollout of every fold and every seed is feasible (re-checked by the Runner with validate).
- G2: at least one neural forecaster has dev total revenue > the mean7 baseline; otherwise S1 declares "neural forecasters did not beat the naive baseline" and does not pick a best setting.
- Verdict vocabulary: 採用 (adopt) / 不採用 (do not adopt) / 無差異 (no difference) / 無法判定 (undecidable) (see 000).

## Background consistency
- Team member Exp05 (1 day of history is best): to be determined; this experiment retests with hist_days ∈ {1,2,7}.
- Team member Exp04/06 (shallow Transformers are better, depth does not help): to be determined; layers ∈ {1,2,3}.
- Team member Exp07 (longer Transformer training + cosine is better): compatible; this experiment uses cosine and treats epochs as a hyperparameter.
- 00_headroom (mean7 already reaches 95%): compatible; all usable forecasters are expected to fall between 95%–99%.

## Advance predictions (recorded whether right or wrong)
- P1: the best neural forecaster's dev lossless total revenue falls at 96%–98.5% of oracle ($90.0k–$92.3k).
- P2: the gap between the ridge / LightGBM baselines and the best neural forecaster is < 2%.
- P3: decoder head ≥ today_linear head (gap < 1%, high probability of being "no difference").
- P4: hist_days=1 or 2 beats 7 (compatible with Exp05).
- P5: the seed ensemble is 0.3%–1% higher than the single-seed average.

## What may not be claimed
- May not treat the revenue of the best dev CV setting as hold-out or hidden-test performance (selection bias).
- May not use the MAE ranking to claim the revenue ranking.

## Outputs
results/10_s1/<name>_<hash>/{config.json, dev_fold_*_seed*.json, summary.json}; ledger rows exp=10_s1.

## Appendix A (added 2026-12-07 00:38, committed before the second-stage computation): S1 second-stage refinement
When the first stage had run 268/1360, the only setting above mean7 was tf_20 (Transformer, hist 7, d128, 2 layers, today_linear head, dropout 0, MSE, wd 1e-2, lr 3e-4, 200 epochs):
lossless 89,385 (ens 89,601) vs mean7 89,171; lossy 80,214 (ens 80,390) vs 79,460.
The second stage (11_s1b, scripts/11_s1b_configs.py) does a local search around tf_20: hist {3,5,7}, d_model {64,128,256}, layers {1,2},
head {today_linear, decoder}, dropout {0, 0.1}, epochs {200, 400}, target_mode {mean, resid_mean7(+zero_init)}, wd {1e-2, 1e-1},
24 settings in total, 2 seeds. Advance predictions: P6 the refined best setting beats tf_20 by < 1% (already close to this family's ceiling); P7 the resid_mean7 parameterization is "no difference" on this architecture (attention can already compute the 7-day average by itself).

## Appendix B (added 2026-12-07 00:51, committed before the third-stage computation): the head finding and S1 third stage
When 10_s1 had run 57/68, all settings above mean7 (tf_03, tf_28, tf_11, tf_02, tf_20, tf_16, tf_23) **all used the today_linear head**;
all Transformers with decoder and flat_mlp heads were at 82k–87k (below mean7). P3 (decoder ≥ today_linear) was **wrong**:
the per-hour token head (the price of hour t is read only from the token of hour t) is the right inductive bias.
The best three (tf_03: hist 2, d128, 3 layers, dropout 0.1, MSE, 100 epochs; tf_28: hist 1, huber; tf_11: hist 1, d32) are all 3 layers, 100 epochs.
Third stage (12_s1c, scripts/12_s1c_configs.py): today_linear fixed, hist {1,2,3}, layers {3,4}, d_model {64,128}, dropout {0.1,0.2},
epochs {50,100,150}, loss {mse,huber1}, lr 3e-4, wd 1e-2, 16 settings in total, 2 seeds. Prediction P8: the best setting beats tf_03 by < 0.5% (the family ceiling is near).
