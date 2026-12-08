# 070_FURTHER_OPTIMIZATION conclusion audit

> English translation. The Chinese original [`../070_FURTHER_OPTIMIZATION_CONCLUSION_AUDIT.md`](../070_FURTHER_OPTIMIZATION_CONCLUSION_AUDIT.md) is the record; if the two differ, the Chinese original governs.

**Audit time**: 2026-12-07 04:46 (+0800)
**Corresponding preregistration**: results/070_FURTHER_OPTIMIZATION_PREREGISTRATION.md
**Verdict**: 無差異 (no difference)

## Conclusion sentence

Of the three "further optimization points", O1 (decision-focused loss × today_linear backbone, 21_s2b) earns 372 (lossless, 8/10 folds) / 323 (lossy, 9/10 folds) more than tf_03 on dev and becomes the S2 hold-out representative (020 Appendix B); O2 (stateless bias correction, shrink 0.25) gives dev +254 / +204, and on the hold-out relative to the unwrapped tf_03 −41 (95% CI [-193, 60]) / +49 (CI [-80, 162]); O3 (price-level stress test → mean7 blend w*=0.5) is still at worst +600 / +789 relative to mean7 under the same T across the five affine transforms (tf_03 itself at worst +434 / +629), and on the hold-out relative to tf_03 +19 (CI [-151, 200]) / +62 (CI [-96, 238]); D (int8 dynamic quantization) changes revenue by -111 / -79 and the daily forecast latency goes 5.1 → 5.9 ms, no improvement, so the submission uses float32. Overall verdict no difference: the CIs of both fixed wrappers relative to tf_03 on the hold-out contain 0.

## I. Method

- Physical quantity the instrument measures: total realized net revenue of the rollout (dollars); D additionally measures the daily CPU forecast latency (seconds)
- Physical quantity of the ground truth / comparison: total realized net revenue (dollars) of mean7 and tf_03 computed by the same rollout code under the same transform T; on the hold-out, the paired per-day difference over the same 84 days
- Same physical quantity?: yes
- If not, the legitimate statistic is: not applicable

## II. Data

- Sample size: n = 5 transforms × 4 variants × 10 folds × 2 batteries (O3 / dev, results/70_robustness/robustness.json); quantization 2 × 10 folds; hold-out 84 days × 3 wrapper variants (results/holdout_summary.json)
- Coverage: the 10 dev blocks span months 1 through 12; the hold-out is three 28-day stretches at the end of month 3, the middle of month 7 and the start of month 11
- Shape of the denominator / null distribution: per-fold difference of blend0.5 (untransformed) relative to mean7 (dollars): lossless [76.4, 25.1, 157.5, 99.4, 149.1, 148.7, 18.2, 64.1, 91.6, 23.1], lossy [195.4, 59.0, 190.6, 118.7, 121.2, 113.9, 100.4, 94.3, 106.3, 34.2] (per_fold in results/70_robustness/audit_stats.json)
- Degeneracy check: sd = 53.8 (lossless) / 50.1 (lossy), largest adjacent gap = 49.3 / 69.4, main-group sd = 34.3845 / 31.0238
- Multimodality check (多峰判定): no (lossless) / no (lossy) (postflight shape: largest gap ÷ main-group sd = 1.43 < critical value 3.22, lossless; lossy 2.24 < 3.22). The scale uses the 010 seed noise ruler of 508 and the mean7–oracle gap; the hold-out uses the moving-block bootstrap 95% CI.

## III. Background

- This conclusion must be compatible with the following prior results / literature:
  - results/000_STUDY_DESIGN_PREREGISTRATION.md (the hidden test set may be a different year; the hold-out is never used for tuning): compatible — O3 is designed for this, w was chosen on dev by the maximin rule fixed in advance (w*=0.5), and only the fixed wrapper is evaluated on the hold-out.
  - results/010_S1_PTO_CONCLUSION_AUDIT.md (tf_03 +708 / +1,069): compatible — the untransformed dev gains of O2 / O3 (bias +254 / +204; blend0.5 +125 / +30) are all < 508, dev verdict no difference.
  - results/020_S2_DFL_CONCLUSION_AUDIT.md Appendix B (O1): compatible — SPO+ × today_linear relative to tf_03 +372 / +323, same direction, the hold-out decides.
  - results/050_S5_MPC_ONLINE_PREREGISTRATION.md P3 (bias correction 0–1%): compatible — dev +0.28% / +0.25%.
  - Forecast-combination literature (Bates & Granger 1969): compatible — under every transform the blend is never much worse than its members; the maximin worst values 600 / 789 are higher than tf_03's 434 / 629.
  - Check against advance predictions: P1 (tf_03 below mean7 under the same T for ×1.5 and +50): not met — tf_03 stays above mean7 under every transform (×1.5 +1357 / +1631; +50 +614 / +629), the worst is ×0.7 (+434 / +683, 294 / 475 less than untransformed); P2 (blend0.5 within mean7 ±1% under all T, untransformed less than 1% below tf_03): met (untransformed it is actually higher by 125 / 30); P3 (w*=0.25): not met, w*=0.5 (both batteries); P4 (quantization |Δ| < 508, no latency improvement): met (-111 / -79; 5.1 → 5.9 ms); P5 (O2 hold-out CI contains 0): met (CI [-193, 60] / [-80, 162]).

## IV. Logic

1. tf_03, mean7 and the blend are compared within the same transform T: inputs and ground truth are transformed together, so the differences reflect only each model's sensitivity to the price level (evidence: scripts/70_robustness.py, results/70_robustness/robustness.json)
2. G2: untransformed tf_03 / mean7 reproduce the 10_s1 and 00_headroom numbers (max difference 0.5 dollars) → the code is correct (evidence: G2 in results/70_robustness/audit_stats.json)
3. maximin rule: min_T of R(w,T) for w ∈ {0, 0.25, 0.5} is 434 / 569 / 600 (lossless) and 629 / 787 / 789 (lossy); all three pass the untransformed constraint (≥ tf_03 − 508) → w*=0.5 (evidence: minT_R, w_star, identity_constraint_ok in results/70_robustness/audit_stats.json)
4. G3: dev MAE difference before vs after quantization -0.011 (< 0.5) → the quantization pipeline is correct; revenue differences -111 / -79 < 508 but latency rises from 5.1 to 5.9 ms → per the advance rule, quantization is not used (evidence: results/70_robustness/quant.json, quant in results/70_robustness/audit_stats.json)
5. hold-out: bias0.25 relative to tf_03 −41 (CI [-193, 60]) / +49 (CI [-80, 162]), blend0.5 +19 (CI [-151, 200]) / +62 (CI [-96, 238]) → no difference (evidence: results/holdout_summary.json, results/70_robustness/holdout_wrappers.json)

## V. Scale

- This effect: O3's guarantee relative to mean7 under the worst transform is +600 (lossless) / +789 (lossy), 166 / 160 more than tf_03's worst value; O2 dev +254 / +204
- Known detectable effect in the same data: mean7–oracle gap 4,546 / 4,686; tf_03 relative to mean7 +708 / +1,069
- Ratio: 0.13 (lossless, blend0.5's guarantee relative to mean7 under the worst transform ÷ the gap) / 0.17 (lossy)

## VI. What cannot be claimed

- Results under affine transforms cannot be described as "robust to a real change of year": it is only a proxy stress test, and the direction of P1 was even predicted wrong (tf_03 is more stable than expected).
- The untransformed dev numbers of blend0.5 (+125 / +30) cannot be taken as evidence that it beats tf_03; it is insurance paid for robustness.
- w, shrink or any setting cannot be changed after the hold-out.
- A latency improvement after quantization cannot be used to claim faster deployment: latency is dominated by LP/MILP, and the int8 version is actually 0.8 ms slower.
- Whether O1 is "adopted" is decided by 020 Appendix B and the S2 hold-out representative; this audit does not judge it again.
