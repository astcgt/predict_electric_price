# Preregistration for 030_S3_POLICY

> English translation. The Chinese original [`../030_S3_POLICY_PREREGISTRATION.md`](../030_S3_POLICY_PREREGISTRATION.md) is the record; if the two differ, the Chinese original governs.

Written: 2026-12-07 00:33 (+0800). **This file was completed and committed before running any computation that produces a conclusion.**

## Question and why ask it
S3 = learning the scheduling function directly (the 3rd architecture in PDF §4): the network maps the nine inputs (including SoC, days_remaining) directly to a 24-hour schedule,
feasibility is guaranteed by a differentiable hour-by-hour projection layer, and the loss is the negative realized revenue of a multi-day rollout (SoC carried across days, analytic policy gradient).
Question: can an end-to-end policy that does not go through price forecasting reach the revenue level of mean7-PTO?

## Data and construction (fixed in advance)
Same as 000. The setting list is in scripts/30_s3_configs.py: mlp(256×2 / 512×3), transformer(d64,L2,decoder), hist 1 / 2,
window 5 / 7 days, input_noise 0 / 0.05, lr 1e-3 / 3e-4, epochs 150, batch 64; lossless and lossy are trained separately (the projection layer uses the corresponding η).
2 seeds per setting; seed ensemble = average of the raw outputs, then projected.

## Readouts (fixed in advance)
Primary readout: dev 10-fold total revenue (each battery evaluates only its own set); baselines mean7, best S1, best S2.

## Ruler validation (seven checks)
**V1 Units**: USD revenue. **V2**: mean7 varies across folds. **V3**: same as 010.
**V4 Reachability**: the policy output is always feasible after projection, and revenue lies between the oracle and "do nothing = 0"; the mean7 floor has been measured.
**V5 Comparability**: same folds, same rollout. **V6**: not applicable.
**V7 Scale contrast**: same as 010; a gap < 2 times the seed noise ruler is judged "無差異 (no difference)".

## Gates and verdict criteria
- G1: every fold's rollout is feasible (projection + validate).
- G2: revenue on the training set must rise with epochs (otherwise the optimization failed; void and re-examine).
- Verdict criteria: 採用 (adopt) / 不採用 (do not adopt) / no difference / 無法判定 (undecidable).

## Background consistency
- The 3rd architecture in PDF §4: compatible.
- Donti et al. 2017: compatible (end-to-end training with the task loss).
- 00_headroom (decisions depend almost entirely on the ranking of hours): compatible; the direct policy is expected to learn the main pattern "charge at midday, discharge in the evening".

## Advance predictions (recorded whether right or wrong)
- P1: the best S3 dev revenue falls between −3% and +1% of mean7 (below or comparable to S2).
- P2: variation across seeds is larger than S1 / S2 (sd > 1% of total revenue).
- P3: window 7 ≥ window 5 (carrying SoC across days is learned better), with a gap < 1%.

## What may not be claimed
- May not say "RL is infeasible"; only the results with 366 days, analytic policy gradient, and this setup.

## Outputs
results/30_s3/<name>_<hash>/, ledger exp=30_s3.

## Appendix A (added 2026-12-07 00:51): policy networks with the today_linear backbone
For the same reason as 010 Appendix B, added 31_s3b (scripts/31_s3b_configs.py): transformer d128, 3 layers, today_linear head (each hourly token directly outputs that hour's action),
hist {1,2}, window 5, lr {1e-3, 3e-4}, epochs 150, lossless / lossy trained separately, 2 seeds. Prediction P4: better than the mlp / decoder policies in the original S3 list.

## Appendix B (2026-12-07 01:21): gate G2 triggered; void and rerun
In the first run, revenue in every fold was negative with magnitude ≈ −mean7 (e.g. fold 0: −10,329 vs mean7 10,872), i.e. the policy was doing "reverse arbitrage":
the loss in bess/policy.py was missing a minus sign (it minimized revenue). G2 (training revenue must rise with epochs) was set up precisely for this.
After the fix (committed after this appendix), per-epoch training revenue logging and an automatic G2 warning were added; all first-run outputs of 30_s3 / 31_s3b were deleted and rescheduled. The advance predictions are unchanged.
