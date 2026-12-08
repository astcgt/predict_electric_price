# 030_S3_POLICY conclusion audit

> English translation. The Chinese original [`../030_S3_POLICY_CONCLUSION_AUDIT.md`](../030_S3_POLICY_CONCLUSION_AUDIT.md) is the record; if the two differ, the Chinese original governs.

**Audit time**: 2026-12-07 04:17 (+0800)
**Corresponding preregistration**: results/030_S3_POLICY_PREREGISTRATION.md
**Verdict (判定)**: 不採用 (do not adopt)

## Conclusion statement

The policy networks that learn the schedule end to end directly (S3; 16 mlp / transformer-decoder settings + 8 today_linear settings, each battery trained on its own, 2 seeds) are all below the mean7 floor on dev 10-fold: the lossless best, 31_s3b/pol_lossless_tf_tl_h1_lr0.001, earns 87,499 (93.4% of oracle, 1,673 less than mean7, -1.88%), and the lossy best, 30_s3/pol_lossy_mlp256_h1_w7, earns 78,053 (92.8%, 1,407 less, -1.77%); of the 12 lossless and 12 lossy settings, 0 / 0 respectively exceed mean7. The gap is larger than 2 times the seed noise ruler (508) → do not adopt. Gate G2 (training revenue rises with epochs) passes for all 320/320 (30_s3) and 160/160 (31_s3b) fold×seed runs after the rerun; the first run was caught by G2 because the loss was missing a minus sign, and was voided and rerun (preregistration Appendix B). The today_linear backbone (31_s3b) earns +440 (lossless) / −2,120 (lossy) relative to the best of the original list, and is still below mean7.

## I. Method

- Physical quantity the instrument measures: total realized net revenue of the rollout (USD, realized DA price × schedule, SoC carried across days); the policy's raw output is executed directly after hour-by-hour projection, without price forecasting
- Physical quantity of the ground truth / comparison: total realized net revenue (USD) of the mean7-PTO floor, the best S1 (tf_03), the best S2 (21_s2b), and the perfect-foresight oracle computed by the same rollout code
- Same physical quantity?: yes
- If not, the valid statistic is: not applicable

## II. Data

- Sample size: n = 24 settings × 10 folds × 2 seeds (each setting trains and evaluates only its own battery; 480 training runs); each fold tests a continuous rollout of 28–30 days, 282 dev days in total
- Coverage: the 10 dev blocks cover months 1 to 12 (minus the 3 hold-out blocks); every block was evaluated for every setting
- Shape of the denominator / null distribution: per-fold difference (USD) of the best setting's seed average relative to mean7: lossless (31_s3b/pol_lossless_tf_tl_h1_lr0.001) [−310.8, −71.1, 47.5, 28.3, −206.9, −852.4, −116.8, −97.2, −34.6, −58.5], lossy (30_s3/pol_lossy_mlp256_h1_w7) [47.8, −39.6, −337.5, −140.5, 48.1, −585.6, −292.4, −66.0, 82.8, −123.9] (results/30_s3/audit_stats.json, results/31_s3b/audit_stats.json against the mean7 in results/00_headroom/headroom.json)
- Degeneracy check: sd = 262.9 (lossless) / 210.0 (lossy), largest adjacent gap = 541.6 / 248.1, main-cluster sd = 112.081 / 148.721
- Multimodality check (多峰判定): yes (lossless) / no (lossy) (postflight shape: largest gap ÷ main-cluster sd = 4.83 ≥ critical value 3.22, lossless; lossy 1.67 < 3.22); for the side judged multimodal (an outlier from a single fold), sd is not used as the scale, and sd was not used as any scale. The scale is always 010's seed noise ruler of 508 and the mean7–oracle gap, not sd.

## III. Background

- This conclusion must be compatible with the following prior results / literature:
  - The 3rd architecture in PDF §4 (end-to-end policy): compatible: the implementation is feasible and trainable (G2 all pass); its revenue just falls short of predict-then-optimize.
  - Donti et al. 2017 (end-to-end training with the task loss): compatible with reservations: the task loss is right, but this problem's optimization layer (LP/MILP) is exactly solvable; using a neural network end to end to "learn" a schedule that can already be solved exactly gives up the solver's exactness; S2's DFL (keep the solver, change only the training objective) is the correct use of this literature for this problem (results/020_S2_DFL_CONCLUSION_AUDIT.md).
  - 00_headroom / 060 diagnostics (decisions depend almost entirely on the ranking of hours): compatible: the policy does learn the main pattern "charge when cheap, discharge when expensive" (revenue 93.4% / 92.8% of oracle, far above the 0 of doing nothing), but its ranking accuracy for peak hours falls short of mean7-PTO.
  - 010 audit (the today_linear head is the only effective head): compatible: 31_s3b's today_linear policy earns +440 / −2,120 relative to the mlp / decoder policies (P4 partly confirmed / not confirmed); the head's inductive bias holds for policy networks as well, but is not enough to make up for the solver.
  - Preregistration Appendix B (first run had a wrong loss sign, revenue ≈ −mean7): compatible: this is what gate G2 was designed for; after the rerun, the training revenue of every fold×seed rises and is positive (results/30_s3/g2_train_rev.json, results/31_s3b/g2_train_rev.json).
  - Check against advance predictions: P1 (best falls between −3% and +1% of mean7): lossless -1.88% confirmed, lossy -1.77% confirmed; P2 (seed sd > 1% of total revenue, larger than S1 / S2): the best setting's seed sd 167.8 (0.192%) / 65.2 (0.084%) vs tf_03's 32.2 / 0.8 and S2b's 6.9 / 41.2; the median seed sd across all S3 settings 276.7 / 411.0 → confirms "larger than S1 / S2" but does not reach 1%; P3 (window 7 ≥ window 5, gap < 1%): {"pol_lossless_mlp256_h1_w7 - pol_lossless_mlp256_h1_w5": 163, "pol_lossless_mlp256_h2_w7 - pol_lossless_mlp256_h2_w5": 17} (lossless), {"pol_lossy_mlp256_h1_w7 - pol_lossy_mlp256_h1_w5": 351, "pol_lossy_mlp256_h2_w7 - pol_lossy_mlp256_h2_w5": 97} (lossy).

## IV. Logic

1. All S3 settings are evaluated on the same folds and the same rollout; feasibility is guaranteed by projection, and G1 all pass → revenue differences come only from the policy itself (evidence: bess/policy.py, bess/cv.py, results/30_s3/s3_summary_stats.json)
2. G2: for every fold×seed, training-window revenue rises from the first 10% of epochs to the last 10% of epochs and is positive (30_s3 320/320, 31_s3b 160/160) → the optimization did not fail; the low revenue is not a training bug (evidence: results/30_s3/g2_train_rev.json, results/31_s3b/g2_train_rev.json, scripts/audit_s3_gate.py)
3. The best settings relative to mean7 are −1,673 / −1,407, 3.3 / 2.8 times the seed noise ruler of 508, and none of the 12 + 12 settings exceeds mean7 → do not adopt (evidence: results/30_s3/s3_summary_stats.json, results/30_s3/audit_stats.json, results/31_s3b/audit_stats.json)
4. Relative to the best S1, tf_03 (89,879 / 80,529), the gap is −2,381 / −2,476; relative to the best S2b (90,251 / 80,851), −2,753 / −2,798 → the end-to-end policy is the lowest of the five families (evidence: results/30_s3/s3_summary_stats.json, results/10_s1/tf_03_6a838dfd/summary.json)
5. The today_linear backbone (31_s3b) relative to the best of the original list: +440 / −2,120 → the head helps but is not enough (evidence: results/30_s3/s3_summary_stats.json)

## V. Scale

- This effect: best S3 relative to mean7 −1,673 USD (lossless, -1.88%) / −1,407 USD (lossy, -1.77%), negative in direction
- Known detectable effect in the same data: mean7–oracle gap 4,546 (lossless) / 4,686 (lossy); tf_03 relative to mean7 +708 / +1,069 (010 audit)
- Ratio: 0.37 (lossless, negative in direction) / 0.30 (lossy, negative in direction)

## VI. Cannot claim

- Cannot say "RL / end-to-end policies are infeasible": only that, with 366 days, analytic policy gradient, 150 epochs, and this setting list, they are below mean7.
- Cannot attribute S3's low revenue to the handling of feasibility: the projection layer guarantees feasibility and G1 all pass; the gap comes from ranking accuracy.
- Cannot make any statement using the outputs of the first run (wrong sign): they were all deleted and rerun; only Appendix B records this.
- Cannot treat the best dev setting's number as hold-out performance; S3's representative still enters the hold-out under the 000 rule as the family reference.
- Cannot say the today_linear policy is "close to" mean7: the gap is still 3.3 / 2.8 times the 508 ruler.
