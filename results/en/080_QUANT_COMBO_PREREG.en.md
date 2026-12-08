# Preregistration for 080_QUANT_COMBO

> English translation. The Chinese original [`../080_QUANT_COMBO_PREREGISTRATION.md`](../080_QUANT_COMBO_PREREGISTRATION.md) is the record; if the two differ, the Chinese original governs.

Written: 2026-12-07 03:02 (+0800). **This file was completed and committed before running any computation that produces a conclusion.**

## Question and why ask it
The user (2026-12-07) added: "look at professional quantitative trading strategies; take the strengths of different strategies, combine and optimize them; try them all".
So far, the dev results of the five families (010 / 020 / 040 / 050 audits, 21_s2b and 30_s3 summaries): S2b (SPO+ × today_linear Transformer) is the highest
(lossless 90,251 / lossy 80,852, 96.3% / 96.1% of oracle), S1 tf_03 is next, and S5's horizon-2, the S3 direct policy and the S4 diffusion scenarios are all below S1.
The legitimate counterparts in this problem of the quant-trading ideas "combining multiple alphas, transaction-cost awareness, allocation by recent performance, volatility-scaled positions" are listed below. All are tried on dev,
using only the nine legal inputs and the saved fold checkpoints (no retraining), and the blends selected on dev then enter the same hold-out batch as **fixed wrappers**:
- **Q1 forecast-level blend (forecast combination / stacking, Bates & Granger 1969; Timmermann 2006)**: members = {mean7, tf_03, tl_spo_a0 (lossless) / tl_spo_a0.5 (lossy), tf_03+bias0.25}.
  (a) equal weights; (b) fixed weights on a simplex grid (step 0.25); (c) learned per-hour weights (nested: fit ridge weights on the OOF forecasts of the other 9 folds, evaluate on the 10th fold).
- **Q2 decision-level blend (portfolio of strategies)**: average the **schedule actions** of the strategies and then project: {PTO(tf_03), PTO(tl_spo)}, {+S3 policy}, {+S4 scenario median}, {+S5 horizon-2}, all five families (equal weights).
- **Q3 transaction-cost awareness (threshold / no-trade band)**: add a spread threshold m to the DP objective: charging is priced at p+m and discharging at p−m, so only trades with a forecast spread > 2m are made;
  m ∈ {1, 2, 5, 10} $/MWh; plus an uncertainty-scaled version m_t = k·σ_t (σ_t = that predictor's mean absolute error over the previous 5 reconstructable days, k ∈ {0.25, 0.5, 1}).
- **Q4 allocation by recent performance (trailing-performance allocation)**: each day, use the revealed actual prices to reconstruct the previous 5 days and compute each candidate's (mean7, tf_03, tl_spo, blend) s0=0 myopic counterfactual revenue;
  (a) take the highest (winner-take-all); (b) weight the forecasts by softmax(revenue / τ) (τ = 100 dollars).
- **Q5 volatility regime switching (volatility regime)**: if the hourly standard deviation of prices over the last 7 days is above the training-fold median → mean7 weight 0.75, otherwise 0.25 (the threshold is fixed from each fold's training set).
- **Q6 anchor improvements (EWMA / day type)**: replace mean7 as the anchor and blend member with an EWMA (half-life 1 / 2 / 3 / 5 days) or a "same-day-type average".
- **Q7 final blend taking the strengths of each**: stack, for each battery, the dev-best "layer" from each of Q1–Q6 (e.g. blend + margin + bias0.25), compare with each component, and confirm whether stacking still gains.

## Data and construction (fixed in advance)
Same as 000. Fold checkpoints: results/10_s1/tf_03_6a838dfd, results/21_s2b/tl_spo_a0_74d9aad5, results/21_s2b/tl_spo_a0.5_c7c842a6,
results/30_s3/pol_lossless_mlp256_h2_w7_1649cb30, results/30_s3/pol_lossy_mlp256_h2_w7_849fa421, results/40_s4/diff_resid_mean7_h2_median_67952570,
results/50_s5/h2_mse_tf_tl_1a8d6b58 (2 seeds each, evaluated at the ensemble level). Code: bess/combo.py (blend logic, shared by dev and hold-out), scripts/84_quant_combo.py (dev, CPU),
scripts/85_holdout_combo.py (hold-out wrappers, same format as 81). The spread threshold is implemented with a grid DP (step 0.025, consistent with the LP) to handle asymmetric prices.

## Readouts (fixed in advance)
Main readout: dev 10-fold total revenue (dollars, lossless / lossy separately, ensemble level, continuous rollout); controls = each component's stand-alone revenue and mean7.
Secondary readouts: per-fold differences for each variant; for Q3, the change in number of trading days / cycles (for explanation).

## Ruler validation (seven checks)

**V1 Dimensions**: revenue in dollars. Same quantity.
**V2 Null not degenerate**: mean7's per-fold revenue has variance (00_headroom).
**V3 Null shape**: per-fold differences checked with postflight shape; if multimodal, use the seed noise ruler and the mean7–oracle gap as the scale.
**V4 Reachability**: lower bound mean7, upper bound oracle, both measured in advance; the controls (each component run alone) must reproduce the audited numbers.
**V5 Comparability**: same folds, same rollout, same solver; Q3 with m=0 must agree with the LP.
**V6 Composite score**: not applicable.
**V7 Scale contrast**: known effects = mean7–oracle gap 4,546 / 4,686, S2b relative to tf_03 +372 / +323; a blend whose gap to the best single component is < 508 (2× seed noise ruler) is judged 無差異 (no difference).

## Gates and criteria (if a control fails, the run is void, stop early and do not look at the main result)
- G1: all rollouts feasible.
- G2: controls reproduce: tf_03 ensemble 89,899 / 80,563, tl_spo_a0 ensemble 90,265 (lossless), tl_spo_a0.5 ensemble 80,877 (lossy), mean7 89,171 / 79,460, difference < 1 dollar.
- G3: total revenue difference between the Q3 m=0 grid DP and the LP/MILP < 1 dollar (otherwise the DP implementation is wrong and Q3 is void).
- Hold-out entry rule (fixed in advance): for each battery separately — (i) the single variant with the highest dev total revenue among Q1–Q6; (ii) the Q7 final blend; (iii) the equal-weight forecast-level blend (Q1a, a robust candidate with no parameters picked).
  All three enter the hold-out as fixed wrappers; if (i) and (ii) are the same, only one enters. No parameter is chosen on the hold-out.
- Criteria: 採用 (adopt) / 不採用 (do not adopt) / 無差異 (no difference) / 無法判定 (undecidable) (based on the hold-out CI; dev only decides entry).

## Background consistency (whom this prediction must agree with)
- Bates & Granger 1969 / Timmermann 2006 (forecast combination puzzle: equal weights are hard to beat with learned weights): compatible, Q1c is expected not to beat Q1a by more than the noise ruler.
- Teammate Exp08 / Exp09 (cross-architecture ensembles lower MAE; the Transformer ensemble has the highest revenue, saturating at 3–4 seeds): compatible, Q1 / Q2 are their "cross-objective" extension.
- results/060_DIAGNOSTICS_CONCLUSION_AUDIT.md (revenue depends on the ranking of the peak hours): compatible, averaging at the forecast level smooths the peaks, so the Q2 decision-level blend may differ from Q1.
- results/020_S2_DFL_CONCLUSION_AUDIT.md (the η threshold effect for lossy; matching surrogate battery +1,245): compatible, the Q3 spread threshold is an explicit version of the same mechanism, and lossy is expected to benefit more.
- results/050_S5_MPC_ONLINE_CONCLUSION_AUDIT.md (bias0.25 +254 / +204, no difference; OnlineFineTune unstable): compatible, Q4 uses stateless counterfactuals and does not update the model.
- results/070_FURTHER_OPTIMIZATION_PREREGISTRATION.md (blend w*=0.5 enters the hold-out as a fixed wrapper): compatible, Q1 is its multi-member generalization; the 070 O2 / O3 candidates still enter the hold-out as before.
- Quant-trading literature (Grinold & Kahn on alpha combination and transaction-cost models; Moskowitz et al. 2012 on volatility scaling): undetermined, this problem is single-asset intraday arbitrage with no multi-asset diversification effect.

## Predictions made in advance (recorded whether right or wrong)
- P1: the Q1a equal-weight blend ≥ the best single component, but the gap < 508 (no difference); Q1c learned weights do not beat Q1a by more than 508.
- P2: the gap between the Q2 decision-level blend and the Q1 forecast-level blend < 508; the versions including S3 / S4 are worse than the S1+S2b-only version (weak components drag it down).
- P3: the Q3 fixed threshold m=1–2 on lossy is ≥ m=0 (+0–0.5%), m=10 is worse by > 1% on both batteries; the best m for lossless is smaller than the best m for lossy.
- P4: the uncertainty-scaled threshold (Q3b) does not beat the fixed threshold by more than 508.
- P5: the gap between Q4 allocation by recent performance and the fixed blend < 508 (5 days of counterfactuals are too noisy).
- P6: Q5 volatility switching gives no difference.
- P7: an EWMA anchor with half-life 2–3 days is 0–0.5% better than mean7; its gain as a blend member < 508.
- P8: the Q7 final blend earns 0–1% more than the best single component (dev), and on the hold-out its CI overlaps with the best single component.

## What may not be said
- The best blend picked on dev may not be used as a performance estimate (multiple comparisons); only the hold-out numbers can.
- No general conclusion that "quant-trading strategies apply to battery arbitrage": this problem is a single node, day-ahead market, fixed capacity.
- No weight, threshold or member may be changed after the hold-out.
- Q4's counterfactual revenue (s0=0, myopic) may not be treated as realized revenue.

## Output
results/84_quant_combo/combo.json, results/84_quant_combo/audit_stats.json; results/80_holdout/<name>_combo_*/ (85);
audit: results/080_QUANT_COMBO_CONCLUSION_AUDIT.md.
