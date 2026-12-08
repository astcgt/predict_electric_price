# 080_QUANT_COMBO conclusion audit

> English translation. The Chinese original [`../080_QUANT_COMBO_CONCLUSION_AUDIT.md`](../080_QUANT_COMBO_CONCLUSION_AUDIT.md) is the record; if the two differ, the Chinese original governs.

**Audit time**: 2026-12-07 04:05 (+0800)
**Corresponding preregistration**: results/080_QUANT_COMBO_PREREGISTRATION.md
**Verdict**: 無差異 (no difference)

## Conclusion sentence

Combining the five families by "taking the strengths of each" (forecast-level weighting, decision-level averaging, spread thresholds, allocation by recent performance, volatility regimes, EWMA / day-type anchors), no blend measurably beats the strongest single member tl_spo (SPO+ × today_linear, lossless 90,265 / lossy 80,877) on the 10 dev folds: the best dev blend for lossless, q1b:w0.00_0.25_0.75_0.00 (90,299), is 34 dollars above tl_spo (0.04%, positive in 7/10 folds, paired t = 1.08), and for lossy q6:blend_daytype_tf03 (80,937) is 60 dollars above (0.07%, 5/10 folds, t = 0.49), both below both seed noise rulers (S1 whole-experiment ruler 508; 21_s2b ruler 68 / 112) → no difference. Conversely, per-hour learned-weight stacking (-3,050 / -3,260), a spread threshold of any size (m=1 already −168 / −369, m=10 gives -9,276 / -5,000), adding the S3 / S4 schedules to the decision-level average (-991 / -1,103; -1,036 / -941), volatility regime switching (relative to tf_03 -134 / -218) and EWMA anchors (half-life 1 day, relative to mean7 -314 / -404) are all clearly worse. Per the rule fixed in advance, two blends per battery enter the hold-out as fixed wrappers (lossless: q1b:w0.00_0.25_0.75_0.00, q1a:eq4; lossy: q6:blend_daytype_tf03, q1a:eq4); the Q7 final stack degenerates to the best single variant (M* = None, all thresholds negative) and is not counted as a separate candidate. Whether to "adopt" is decided by the paired comparison on the hold-out.

## I. Method

- Physical quantity the instrument measures: total realized net revenue of the rollout (dollars, realized DA price × schedule, SoC carried across days), one continuous rollout per blend variant on the 10 dev folds for each of the two batteries
- Physical quantity of the ground truth / comparison: revenue of the single members computed by the same rollout code (ctrl:tlspo, ctrl:tf03, ctrl:mean7, ctrl:bias025, ctrl:blend05_m7_tf03) and the mean7–oracle gap (dollars)
- Same physical quantity?: yes
- If not, the legitimate statistic is: not applicable

## II. Data

- Sample size: n = 76 variants (including 7 controls) × 10 folds × 2 batteries; members are the saved fold checkpoints (a 2-seed ensemble per fold), no new training; 282 dev days in total (results/84_quant_combo/combo.json)
- Coverage: the 10 dev blocks span months 1 through 12 (excluding the 3 hold-out blocks); every variant is evaluated on every block
- Shape of the denominator / null distribution: per-fold difference of the best blend relative to tl_spo (dollars): lossless [4, 0, 14, −6, −8, 0, 21, 9, −10, 9], lossy [−1, −25, −74, 46, −12, 13, −4, 24, 59, 34] (per_battery.*.best_single_vs_tlspo in results/84_quant_combo/audit_stats.json)
- Degeneracy check: sd = 10.0 (lossless) / 38.6 (lossy), largest adjacent gap = 7.2 / 48.8, main-group sd = 8.36707 / 28.1049
- Multimodality check (多峰判定): no (postflight shape: largest gap ÷ main-group sd = 0.87 < critical value 3.22, lossless; lossy 1.73 < 3.22). A blend is a deterministic wrapper around fixed ensembles and has no seed noise of its own, so the scale reuses the rulers of the member experiments: the 010 S1 whole-experiment ruler of 508 and the 21_s2b 2× median of 68 / 112 (results/21_s2b/audit_stats.json).

## III. Background

- This conclusion must be compatible with the following prior results / literature:
  - Bates & Granger 1969 / Timmermann 2006 (forecast combination puzzle: equal weights are hard to beat with learned weights): compatible — per-hour ridge stacking (λ selected as 100 by inner MSE, mean weights [−0.07, −0.97, −0.12, 2.17]) earns -2,958 / -3,191 less than equal weights; but in this problem even equal weights do not beat the strongest member (eq4 relative to tl_spo -93 / -69), because the members are highly correlated and differ widely in strength.
  - Teammate Exp08 / Exp09 (cross-architecture ensembles lower MAE; the Transformer ensemble has the highest revenue): compatible — this is their "cross-objective" extension, and again Transformer-type members dominate.
  - results/060_DIAGNOSTICS_CONCLUSION_AUDIT.md (revenue depends on the ranking of the peak hours; MAE and revenue are decoupled): compatible — the MSE-optimal stacking weights pull revenue down by more than 3,000, one more piece of evidence for the same mechanism; the decision-level average (dec_s1s2) and the forecast-level equal weights (eq2) differ by -99 / -142 (within noise).
  - results/020_S2_DFL_CONCLUSION_AUDIT.md (the η threshold effect for lossy; matching surrogate battery +1,245): contradictory — advance prediction P3 expected an explicit spread threshold to help lossy, but m=1 already gives −369 (tl_spo) / −513 (tf_03), and throughput falls monotonically with m (8.96 → 7.58 → 6.74 → 5.34 → 4.92 MWh/day). Handling: the LP/MILP already includes η in the objective, so a threshold only cuts cycles with small but still profitable spreads; forecast error is not a symmetric transaction cost. Written as "the threshold effect must be handled in the training objective (DFL); it cannot be added as a band afterwards".
  - results/050_S5_MPC_ONLINE_CONCLUSION_AUDIT.md (bias0.25 +254 / +204, no difference): compatible — the bias member gets weight 0 in the best lossless grid weights and 0.75 in the second-best lossy grid weights, and allocation by recent performance (Q4) also does not beat the fixed blend by more than the noise ruler (123 / 159).
  - results/070_FURTHER_OPTIMIZATION_PREREGISTRATION.md (blend w*=0.5 enters the hold-out as a fixed wrapper): compatible — blend05 relative to tf_03 +126 / +31, still below tl_spo; the blend with the day-type anchor replacing mean7 earns 343 more on lossy (lossless 144).
  - Quant-trading literature (Grinold & Kahn on alpha combination; Moskowitz et al. 2012 on volatility scaling): undetermined / not applicable to this problem — single asset, no cross-asset diversification; volatility regime switching relative to tl_spo -400 / -456, negative direction.
  - Check against advance predictions: P1 ✓ (equal weights ≈ best single component, gap < 508; learned weights do not beat equal weights), P2 ✓ (decision level ≈ forecast level; including S3 / S4 is worse), P3 ✗ (the threshold does not help lossy; the best m is 0 for both batteries), P4 ✓ (uncertainty-scaled thresholds are worse), P5 ✓ (allocation by recent performance differs from the fixed blend by < 508), P6 ✓ (volatility switching no difference, negative direction), P7 ✗ / ✓ (EWMA anchors are not better than mean7; gain as a blend member < 508), P8 ✓ (Q7 relative to best single component +0.04% / +0.07%, within 0–1% but effectively zero).

## IV. Logic

1. All variants use the same folds, the same rollout and the same LP/MILP, with member checkpoints fixed and not retrained → revenue differences come only from the blend layer itself (evidence: bess/combo.py, scripts/84_quant_combo.py, results/84_quant_combo/combo.json)
2. All gates pass: G2 controls reproduce the audited numbers for mean7 / tf_03 / tl_spo (max difference 0.21 dollars), G3 threshold m=0 is identical to the LP/MILP (difference 0.0), G3b the larger the threshold the lower the throughput; also identical to the bias0.25 of 51_s5_online and the identity|blend0.5 of 70_robustness (difference 0.00), so the path reconstructing past days and the solver are both correct (evidence: results/84_quant_combo/gates.json, results/51_s5_online/online.json, results/70_robustness/robustness.json, results/84_quant_combo/combo.json)
3. Best blend relative to the strongest member +34 / +60, positive in 7/10 and 5/10 folds, paired t 1.08 / 0.49, below 508 and also below 68 / 112 → no difference (evidence: results/84_quant_combo/audit_stats.json)
4. The stacking weights are chosen by inner MSE (λ=100); the mean weights put more than 2× on the bias member and a negative weight on tf_03 → the forecast-level MSE optimum is decoupled from revenue, consistent with 060 (evidence: results/84_quant_combo/audit_stats.json, results/060_DIAGNOSTICS_CONCLUSION_AUDIT.md)
5. The spread threshold lowers revenue on both bases, both batteries and every m and k, and throughput falls monotonically → the threshold removes profitable trades, not errors (evidence: predictions.P3 / P4 and diagnostics.throughput_mwh_per_day in results/84_quant_combo/audit_stats.json)
6. Decision-level averaging: S1+S2b ≈ forecast-level equal weights (difference -99 / -142); adding S3 / S4 / S5 gives -991 / -1,036 / -210 respectively (lossless) → weak strategies dilute strong ones (evidence: results/84_quant_combo/audit_stats.json)
7. Hold-out candidates per the rule written in advance (per battery: the dev highest among Q1–Q6, Q7, q1a:eq4; duplicates kept once): lossless q1b:w0.00_0.25_0.75_0.00 (90,299) and q1a:eq4 (90,173); lossy q6:blend_daytype_tf03 (80,937) and q1a:eq4 (80,808); Q7 is the same as the best single variant so it is not listed separately (evidence: results/84_quant_combo/selection.json, results/080_QUANT_COMBO_PREREGISTRATION.md)

## V. Scale

- This effect: (a) the claimed main result is "no difference": best blend relative to tl_spo +34 dollars (lossless, 0.04%) / +60 dollars (lossy, 0.07%), i.e. 0.7% / 1.3% of the mean7–oracle gap; (b) the detectable effects are all negative: stacking -3,050 / -3,260, the m=10 threshold -9,276 / -5,000
- Known detectable effect in the same data: mean7–oracle gap 4,546 (lossless) / 4,686 (lossy); tl_spo relative to tf_03 +366 / +314 (results/84_quant_combo/audit_stats.json)
- Ratio: 0.67 (lossless, stacking's negative effect ÷ the gap) / 0.70 (lossy, negative direction); the positive gap of the main result is only 0.007 / 0.013 of the gap, below the noise ruler

## VI. What cannot be claimed

- The best blends picked on dev (q1b:w0.00_0.25_0.75_0.00, q6:blend_daytype_tf03) cannot be used as performance estimates: the best was picked from 77 variants, and +34 / +60 is within noise; only the paired differences on the hold-out can speak.
- No general conclusion that "quant-trading-style blending is useless for battery arbitrage": this problem is a single node, day-ahead market, fixed capacity, with highly correlated members of clearly unequal strength; the premise of multi-asset diversification does not hold.
- The Q1 weights or the Q3 dollar thresholds cannot be read as "calibrated" quantities: tl_spo's MAE is 13.8 (lossless version) vs 6.8 for tf_03, its output is not a calibrated price, and the numerical values of weights and thresholds are not comparable across members.
- Q4's counterfactual revenue (s0=0, myopic, reconstructed days with only 7−j days of history) cannot be treated as realized revenue; the "mean7" of a reconstructed day is the average of 7−j columns.
- Deviations from the preregistration, recorded as they are: (i) the threshold is implemented with an LP/MILP with separate charge and discharge (exact), not the registered grid DP; (ii) the two implementation checks G0 (predictor independent of state) and G3b (threshold lowers throughput) were added after the registration commit, and neither involves selection; (iii) the variants' counts diagnostics were counted twice because of the batch MAE computation, and audit_stats has already divided them by 2; (iv) the hold-out identity checks of 85 were added after registration.
- No weight, threshold or member can be changed after the hold-out.

## Appendix A (added 2026-12-07 05:02): hold-out results and final verdict

The preregistration says "criteria are based on the hold-out CI; dev only decides entry". Hold-out 84 days (3 blocks of 28 days); members are 3-seed ensembles retrained on all 282 dev days; blends rebuilt as the fixed wrappers selected on dev (scripts/85_holdout_combo.py, all identity checks pass):
  - lossless / combo_best_single_lossless/ens: hold-out 31,274 (95.8% of oracle; dev 90299); relative to its strongest component s2b_tl_spo_a0/ens −373 (95% CI [-1114, 2]) → no difference; relative to tf_03 +37 (CI [-3, 57]); relative to mean7 −401 (CI [-1450, 132]) (itself is D)
  - lossless / combo_eq4_lossless/ens: hold-out 31,272 (95.8% of oracle; dev 90173); relative to its strongest component mean7 −403 (95% CI [-1415, 105]) → no difference; relative to tf_03 +35 (CI [-109, 174]); relative to mean7 −403 (CI [-1433, 104]); relative to D −2 (CI [-127, 148])
  - lossy / combo_best_single_lossy/ens: hold-out 28,735 (95.9% of oracle; dev 80937); relative to its strongest component s1_tf_03/ens +123 (95% CI [-7, 261]) → no difference; relative to tf_03 +123 (CI [-18, 258]); relative to mean7 −272 (CI [-1187, 211]) (itself is D)
  - lossy / combo_eq4_lossy/ens: hold-out 28,703 (95.8% of oracle; dev 80808); relative to its strongest component mean7 −303 (95% CI [-1209, 177]) → no difference; relative to tf_03 +92 (CI [-28, 234]); relative to mean7 −303 (CI [-1204, 179]); relative to D −32 (CI [-131, 119])
- Final pick under 000 Appendix C: lossless D = combo_best_single_lossless/ens → submit combo_best_single_lossless/ens (step 5: D stands (no candidate significantly better; direction vs tf_03 ok)); lossy D = combo_best_single_lossy/ens → submit combo_best_single_lossy/ens (step 5: D stands (no candidate significantly better; direction vs tf_03 ok)).
- **Hold-out verdict (blend vs its own strongest single component): no difference**. Sources of the numbers: results/holdout_summary.json, results/84_quant_combo/holdout_combos.json.
- Deviation record: the "blend component" determination in 81 was corrected once after the hold-out numbers appeared (members with weight 0 no longer count as components); this only affects the "strongest component" field of the lossless blend (changed from mean7 to s2b_tl_spo_a0); the pick rule, D and all other intervals are unchanged (bootstrap stream consumption is the same and the pick is the same before and after the rerun, scripts/81_holdout_analysis.py).
- Note: the lossless strongest single component s2b_tl_spo_a0 on its own earns 373 more on the hold-out than the submitted blend (CI [−2, 1,120]); a difference of 2 dollars would have triggered step 3 of Appendix C to switch to it; recomputing with 500 bootstrap seeds switches 0% of the time (results/81b_pick_sensitivity.json). The rule was run as written, but this point must be stated in the report.
