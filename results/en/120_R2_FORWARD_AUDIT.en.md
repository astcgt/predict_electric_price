# 120_R2_FORWARD conclusion audit

> English translation. The Chinese original [`../120_R2_FORWARD_CONCLUSION_AUDIT.md`](../120_R2_FORWARD_CONCLUSION_AUDIT.md) is the record; if the two differ, the Chinese original governs.

**Audit time**: 2026-12-08 09:57 (+0800) (template generated); filled in and finalized the same day after the forward-chaining readouts and diagnostics were complete
**Corresponding preregistration**: results/120_R2_FORWARD_PREREGISTRATION.md (commit de3370d, before any computation that produces a conclusion)
**Verdict**: 無差異 (no difference) (the price-augmentation version (R2) and the submission version differ by −2 / +2 dollars over the 198 days of the forward-chaining folds, noise ruler 260 / 211; this registration does not switch the submission)

## Conclusion sentence

1. Replacing the three neural members of the submission blend with their price-augmentation-trained versions (weights unchanged), the /ens total revenue on the 7 forward-chaining folds (198 dev days, trained only on earlier months) is 59,500 / 53,848 dollars versus 59,502 / 53,846 for the submission version, a difference of −2 / +2 dollars, within the noise ruler of 260 / 211 → no difference; both are 96.10% / 96.55% of the forward-fold oracle, and +600 / +872 relative to the 7-day average price (submission +602 / +869).
2. Why the difference is so small: for the lossless battery the two blend forecasts differ mainly by an overall level (per-fold mean difference +8.7 to +15.8 $/MWh), while the shape after removing each day's mean differs by only 0.6 to 1.4 $/MWh, and the daily LP is almost unaffected by the overall level; for the lossy battery the two blend forecasts differ by 1.2 to 2.0 $/MWh per hour on average. Daily actions of the two versions in their own rollouts: of the 198 days, the schedule is completely identical on 78.3% (lossless) and 60.1% (lossy) of days, and hours whose action differs by more than 0.01 MWh are only 2.0% / 3.8% (action_diff in results/120_r2_forward/diag.json).
3. Readouts that already existed (not computed by this registration): dev /ens 90,362 / 81,181 (submission 90,464 / 81,244, −102 / −63, within Y_round 152); in the artificial stress test that adds 50 $/MWh to all training-data prices, +1,218 / +977 relative to the 7-day average (submission +984 / +383). The hold-out was not looked at.

## I. Method

- Physical quantity of the instrument: dollars — on the 7 forward folds (test = dev blocks 4–10, training = the earlier dev blocks), the total revenue of a consecutive-day rollout that schedules each day by LP (lossless) / exact MILP (lossy) on the blend's day-ahead forecast and settles at the actual day-ahead prices, summed over the 7 folds; the average of the two seeds' forecasts (/ens), with seed0 and seed1 also reported.
- Physical quantity of the ground truth / comparison: dollars — the total revenue of the submission blend (original members) on the same 7 folds, the same 198 days, the same scheduler and the same settlement prices; the denominator of the percentages = the perfect-foresight LP / MILP total revenue on the same days, 61,916.66 / 55,769.85 (sum of oracle_full over dev_fold_3..9 in results/00_headroom/headroom.json).
- Same physical quantity?: 是 (yes) (both sides are actual revenue in dollars on the same days, the same battery and the same scheduler; the difference is compared directly).
- If not, the valid statistic is: (not applicable)

## II. Data

- Sample size: n = 7 forward folds (198 days); two seeds per version; R2 members 3 × 7 folds × 2 seeds = 42 trainings (gpusched job fwd120_r2, status ok). The hold-out was not used.
- Coverage: dev blocks 4–10, covering the dev blocks of every season (results/00_headroom/split.json); the first 3 blocks serve only as training.
- Shape of the denominator / null distribution: per-fold "R2 − submission" differences (/ens, dollars), summary.*.per_fold_delta in results/120_r2_forward/forward.json: lossless [−29.72, 24.43, 18.76, −20.95, −4.51, 13.90, −4.31] (sum −2); lossy [27.38, −10.33, 15.33, −9.90, −10.59, −5.93, −3.76] (sum +2).
- Degeneracy check: lossless sd = 20.42, largest adjacent gap = 18.21, main-group sd = 12.6; lossy sd = 15, largest adjacent gap = 19.09, main-group sd = 3.08
- Multimodality check (多峰判定): 是 (yes) (lossy: postflight shape largest gap ÷ main-group sd = 6.2 > critical value 4.79; the first forward fold is +27.4 and the other six folds −10.6 to +15.3; this fold has only 84 days of training; lossless 否 (no), 1.45 < 4.79; values stored in shape_check of results/120_r2_forward/diag.json). When multimodal, the between-fold sd is not a meaningful scale, so the verdict does not use the between-fold sd: the noise ruler is the Y_fwd fixed in advance = max(100, 2 × submission forward |seed0 − seed1|) = 260 / 211; for lossy, dropping that fold, the other six folds sum to −25, still within 211; the verdict does not change.

## III. Background

- This conclusion must be compatible with the following prior results / literature:
  - results/100_robust/a5.json: 相容 (compatible); on dev the R2 version is −102 / −63, within Y_round; forward is also within the noise ruler.
  - results/100_robust/table.json (REPORT Exp32): compatible; R2 single members relative to the originals differ on dev by −130 to +49; forward dfl_44 +126 / −15, e1full_mse +27 / +18, same order of magnitude.
  - results/100_forward/forward.json (REPORT Exp35): compatible; the recomputed submission forward /ens differs by 0.00 (G1), the recomputed members differ by 0.00; the blend still covers for weak members.
  - results/110_combo/caruana.json (REPORT Exp42): compatible; Caruana on all 10 folds picked dfl_44__r2_aug 0.25 for lossy, showing that R2 members and the originals are interchangeable.
  - Course PDF (Final_Project_2026.pdf pp. 5–6): compatible; R2 is trained only on the given data; the PDF has no "gray area" wording and allows using validation evaluator feedback to choose model settings.

## IV. Logic

1. Controls: recomputed submission forward /ens = the 59,502.44 / 53,845.53 saved by 100 (difference ≤ 0.01), the four original members and the three R2 members recomputed alone = the summaries saved by their own run_cv (≤ 0.01), all 42 forecast files present, no readout above oracle → the readouts are usable (evidence: gates in results/120_r2_forward/forward.json).
2. Verdict: |Δ| = 2 / 2 ≤ Y_fwd 260 / 211 → no difference (evidence: summary.lossless.verdict, summary.lossy.verdict in results/120_r2_forward/forward.json).
3. Member level: e5fourier_dfl__r2_aug alone earns 1,311 / 1,231 less than the original (it is trained on a pure revenue loss, so its level is unconstrained; MAE 41 vs 27; fwd_5 seed1 single seed 8,277 vs 10,835), but it is only in the lossless blend (0.5), and after blending only the overall level differs, with a shape difference ≤ 1.4 $/MWh → the blend-level and member-level readouts do not conflict (evidence: summary.*.member_r2_minus_orig_ens in results/120_r2_forward/forward.json, blend_forecast_diff in results/120_r2_forward/diag.json, results/120_r2_forward/e5fourier_dfl__r2_aug_ebf76b9e/summary.json and fwd_5_seed1.json).
4. Predictions made in advance: P1 right (lossless −2 within ±260), P2 right (lossy +2 within ±211), P3 right (relative to the 7-day average +600 / +872 > 0), P4 right (e5fourier_dfl lossy dev +49 → forward −1,231, dfl_44 lossy dev +39 → forward −15, opposite direction) (evidence: results/120_R2_FORWARD_PREREGISTRATION.md, results/120_r2_forward/forward.json).

## V. Scale

- This effect: R2 − submission = −2 / +2 dollars (198 days).
- Known detectable effects in the same data: the submission's forward gain relative to the 7-day average +602 / +869; the second-phase multi-way blend effect +172 / +390 (dev).
- **Null conclusion**: the main conclusion is "the two versions do not differ", so the question is how large an effect this comparison can see. Detectable floor: 260 (lossless Y_fwd; lossy 211). Effect of concern: 602 (the submission's forward gain relative to the 7-day average; lossy 869) — above the floor, so a difference of the size "the R2 version eats up most of the submission's advantage" would be seen; but differences of the order of +100 to +200 (e.g. the blend effect of +172) cannot be seen on lossless, and "no difference" does not mean "exactly the same".
- Ratio: |−2| ÷ 260 = 0.008; |+2| ÷ 211 = 0.009 (幅度不足 (insufficient magnitude), no difference).

## VI. What cannot be claimed

- Cannot say the R2 version is better on another year or on the instructor's hidden test data: the forward folds are dev days, and +50 $/MWh is a stress test that artificially shifts the training-data prices.
- Cannot say anything using the hold-out: this registration did not look at the hold-out.
- Cannot say "R2 has been proven equally good": the 198 forward days are dev days, the submission's weights were selected on the dev OOF that includes these days, and R2 reuses the same weights, so the comparison slightly favors the submission; moreover, differences within ±260 cannot be seen on lossless.
- Cannot say "the instructor said this is a gray area": the course PDF has no such wording; the term comes from our own team brief.
- Cannot say the R2 version's members are all better: the R2 version of e5fourier_dfl alone earns 1,311 / 1,231 less than the original on the forward folds.
