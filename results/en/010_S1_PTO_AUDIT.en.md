# 010_S1_PTO conclusion audit

> English translation. The Chinese original [`../010_S1_PTO_CONCLUSION_AUDIT.md`](../010_S1_PTO_CONCLUSION_AUDIT.md) is the record; if the two differ, the Chinese original governs.

**Audit time**: 2026-12-07 01:06 (+0800)
**Corresponding preregistration**: results/010_S1_PTO_PREREGISTRATION.md
**Verdict (判定)**: 採用 (adopt)

## Conclusion statement

On dev 10-fold CV (continuous rollouts over 282 days), only the Transformer with the "today_linear head" (each hourly token directly reads out that hour's price) beats the mean7 floor: the best, tf_03 (hist 2, d128, 3 layers, MSE, 100 epochs), earns lossless 89,879 USD (mean7 89,171, +708, +0.8%, 95.9% of oracle) and lossy 80,529 USD (mean7 79,460, +1,069, +1.3%, 95.7% of oracle); the 2-seed ensemble earns 89,899 / 80,564.
The decoder head, flat_mlp head, MLP, N-BEATSx-lite, ridge and LightGBM are all below mean7 (best ridge 88,799 / 79,209), while their MAE (7.0–8.6) is lower than mean7's (10.6): the MAE ranking is decoupled from the revenue ranking.
The lossless +708 is smaller than 2 times the seed noise ruler (2×508=1,016), so per the preregistration it is judged "無差異 (no difference)"; the lossy +1,069 is slightly above 2 times the noise ruler and positive in 9 of 10 folds, judged "adopt"; tf_03 is chosen as S1's representative setting for the hold-out comparison.

## I. Method

- Physical quantity the instrument measures: total realized net revenue of the rollout (USD, realized DA price × schedule, SoC carried across days)
- Physical quantity of the ground truth / comparison: total realized net revenue (USD) of the mean7 floor and the perfect-foresight oracle computed by the same rollout code
- Same physical quantity?: yes
- If not, the valid statistic is: not applicable

## II. Data

- Sample size: n = 68 neural settings × 10 folds × 2 seeds (1,360 training runs) + 20 ridge/LightGBM baseline settings × 10 folds + 8 ridge residual baselines; each fold tests a continuous rollout of 28–30 days, 282 dev days in total
- Coverage: the 10 dev blocks cover months 1 to 12 (minus the 3 hold-out blocks); every block was evaluated
- Shape of the denominator / null distribution: per-fold difference (USD) of tf_03's seed average relative to mean7: lossless [5, −68, 277, 75, 177, 148, −5, 82, 34, −18], lossy [171, 9, 283, 47, 129, 73, 115, 135, 115, −8] (results/10_s1/tf_03_6a838dfd/summary.json against the mean7 in results/00_headroom/headroom.json)
- Degeneracy check: sd = 104.3 (lossless) / 84.4 (lossy), largest adjacent gap = 99.5 / 112.5, main-cluster sd = 75.4 / 1.37
- Multimodality check (多峰判定): no (lossless, postflight shape: largest gap ÷ main-cluster sd = 1.32 < critical value 3.55; lossy computed separately as "yes": 82.1 > 3.55, but that is an artifact of four values at 114.5–134.5 sitting tightly together, which degenerates the main-cluster sd to 1.37; see results/10_s1/audit_stats.json). Per the preregistration, the scale does not use this sd but the "seed noise ruler" (median of the total-revenue difference between the two seeds of the same setting, 508 USD; results/10_s1/audit_stats.json) and the "mean7–oracle gap".

## III. Background

- This conclusion must be compatible with the following prior results / literature:
  - Team member Exp05 (1 day of history beats 7 days): compatible; within today_linear, the averages for hist 1 / 2, 89,605 / 89,732, are above hist 7's 89,348, but the gap is within noise (no difference).
  - Team member Exp04/06 (shallow Transformers are better, depth does not help): compatible; the best is 3 layers, 100 epochs; 1 layer and 4 layers were not better (retested in 11_s1b / 12_s1c).
  - Team member Exp07 (longer Transformer training + cosine is better): contradicts: the best in this experiment is 100 epochs (cosine), and the 400-epoch settings were not better. Handling: retested in 12_s1c with 50 / 100 / 150 epochs; rewritten in the report as "the number of epochs interacts with the architecture; one cannot say on its own that longer is better".
  - Team member Exp09 (Transformer ensemble has the highest revenue, saturating at 3–4 seeds): compatible; the median gain of the 2-seed ensemble over the seed average is +0.84% (lossless) / +0.88% (lossy).
  - 00_headroom (mean7 already reaches 95% of oracle): compatible; all settings fall within 86%–96%.
  - results/06_diagnostics/diagnostics.json (MSE models have a lower top-2 hour hit rate than mean7): compatible; explains why low MAE does not mean high revenue.

## IV. Logic

1. Every setting is evaluated on the same folds, the same rollout, the same LP/MILP; only the forecaster differs → revenue differences can only come from the forecaster (evidence: bess/cv.py, results/10_s1/*/config.json, results/ledger.jsonl)
2. All seven settings above mean7 use the today_linear head, all 25 decoder/flat_mlp settings are below mean7, and MLP/N-BEATS/ridge/LightGBM are also below mean7 → the head's inductive bias (each hourly token maps to each hourly price) is a necessary condition for beating mean7 (evidence: results/aggregate_dev.csv, results/10_s1/tf_03_6a838dfd/summary.json, results/00_headroom/headroom.json, results/10_s1/audit_stats.json)
3. tf_03's per-fold differences are positive in 7/10 folds for lossless and 9/10 folds for lossy, but the lossless total gain 708 < 2×508 → lossless judged no difference, lossy judged adopt (evidence: results/10_s1/tf_03_6a838dfd/summary.json, results/aggregate_dev.csv)

## V. Scale

- This effect: tf_03 relative to mean7: +708 USD (lossless, +0.8%) / +1,069 USD (lossy, +1.3%); 1.4× / 2.1× the seed noise ruler of 508 USD
- Known detectable effect in the same data: the gap between mean7 and the perfect-foresight oracle, 4,546 USD (lossless) / 4,686 USD (lossy); the gap between ridge and mean7, −372 / −251
- Ratio: 0.16 (lossless) / 0.23 (lossy); S1 wins back only 16%–23% of the room available to forecasting

## VI. Cannot claim

- Cannot say S1 will certainly beat mean7 on the hidden test set: the dev lossless gain is within noise, and the hidden set may be another year.
- Cannot say "the Transformer is more accurate than the MLP, so it earns more": the revenue difference comes from the head's inductive bias and hour ranking, not MAE.
- Cannot treat the best dev setting's 95.9% as final performance (selection bias); the final comparison uses only the hold-out.
- Cannot say the decoder head is always worse: it is worse only with 254 training days and this architecture.

## Appendix A (2026-12-07 02:24 (+0800)): conclusions of the second- and third-stage refinement (11_s1b, 12_s1c) and check against advance predictions

**Conclusion statement (appendix)**: neither the 24-setting local search around tf_20 (11_s1b) nor the 16-setting search with today_linear fixed (12_s1c) pushed the S1 family out of the noise range: 11_s1b's best, s1b_06 (hist 3), earns 89,691 / 80,521 USD, 306 / 307 above tf_20 (+0.34% / +0.38%, smaller than 11_s1b's 2 times seed noise ruler of 672 / 492); 12_s1c's best, s1c_09 (4 layers, dropout 0.2, 150 epochs), earns 89,934 / 80,608 USD, 55 / 79 above tf_03 (+0.06% / +0.10%).
The 12 today_linear + mean-parameterization settings of 11_s1b all fall within 89,360–89,691 / 80,177–80,521 (95.4%–95.7% of oracle), and in 12_s1c all 15 settings except s1c_10 fall within 89,608–89,934 / 80,149–80,608: **this family's dev ceiling is about 96% of oracle, and hyperparameter choices within this range are within noise**; S1's hold-out representative remains tf_03 (when the dev ranking is decided by the 000 rule, s1c_09 is nominally highest; the two differ by 55 USD < the seed noise ruler of 75).
Check against advance predictions: P6 (11_s1b's best beats tf_20 by < 1%) right; P7 (resid_mean7 is "no difference" on this architecture) **wrong**: s1b_02 (resid) is 4,263 / 4,790 USD below s1b_00 (mean) (−4.8% / −6.0%), and the seed sd of the resid settings is 76–1,150, an unstable parameterization (the month 1 (January) level shift in fold 0 is again the main cause: −2,495); P8 (12_s1c's best beats tf_03 by < 0.5%) right.
Retest of Exp07: epochs 50 / 100 / 150 (s1c_01 / s1c_00 / s1c_02) give 89,913 / 89,879 / 89,852 (lossless) and 80,252 / 80,529 / 80,574 (lossy); the gaps are < 2 times the seed noise ruler (150 / 100) → "no difference"; the report states "50–150 epochs are all fine; longer is not better". The decoder heads are again all below mean7 (11_s1b's 7 decoder settings: 84,296–86,192), consistent with the second step of the main text.

- Evidence: results/11_s1b/audit_stats.json, results/12_s1c/audit_stats.json, results/aggregate_dev.csv, results/10_s1/tf_03_6a838dfd/summary.json
- Scale of the appendix: 11_s1b seed noise ruler 336 / 246 USD (24 settings), 12_s1c 75 / 50 USD (16 settings); s1b_06 relative to mean7 +520 / +1,061 (positive in 6 / 10 of 10 folds, postflight shape no: 1.79 / 2.10 < 3.22); s1c_09 relative to mean7 +763 / +1,148 (7 / 9 folds positive, shape no: 1.86 / 1.58 < 3.22)
- Cannot claim in the appendix: cannot say s1c_09 beats tf_03 (difference of 55 USD); cannot say hist 3 beats hist 2 or 7 (gap within noise); cannot extrapolate the failure of resid_mean7 to the MLP (in 020 the MLP using resid with DFL is effective).
