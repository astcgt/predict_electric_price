# Preregistration for 090_TOWARD_99

> English translation. The Chinese original [`../090_TOWARD_99_PREREGISTRATION.md`](../090_TOWARD_99_PREREGISTRATION.md) is the record; if the two differ, the Chinese original governs.

Written: 2026-12-07 05:35 (+0800). **This file was completed and committed before running any computation that produces a conclusion.**
(Correction: in the original draft the minutes on this line were mistyped as a time later than commit 540a7ba, which added this file; preflight C3 caught it and the number was corrected in a second commit, with not a single word of the protocol changed. The 24-hour stopping clock starts from the commit time of 540a7ba.)

## Question and why ask it
A teammate's instruction on 2026-12-07: grading uses the instructor's unknown test set, so check for overfitting; asked whether all hyperparameters had been searched, whether RL / MoE / embeddings had been tried, and whether LP / DP had been tried;
try every "direction that could still be optimized according to the literature / GitHub" and do multi-way blends with the other methods; **the target is 99% of oracle**, and keep trying until it is reached.
Results of 000–080: the best on dev (tl_spo) is 96.3% / 96.1% of oracle, mean7 95.1% / 94.4%; on the hold-out the whole field lies within mean7 ±1.5%, and 84 days cannot resolve a 1% gap.
This registration turns "keep trying" into a procedure with a stopping rule and nested selection that does not use the hold-out as a tuning set, and first measures "whether 99% is reachable at all with the information set of this data".

## Data and construction (fixed in advance)
- Data, blocks, the 10 dev folds and hold-out blocks {3,7,11} are the same as 000; members and candidates are always trained and selected on dev.
- **The 99% score uses a nested dev score, not the hold-out**: for each dev fold j, select the best configuration in the candidate pool by seed-mean total revenue on the other 9 folds, then take that configuration's score on fold j; the sum over the 10 folds = the "nested total revenue". Target: nested total revenue ≥ 0.99 × dev oracle (lossless 92,780; lossy 83,305; currently tl_spo's raw dev is 90,251 / 80,851, a distance of ≥ 2,529 / 2,453).
- Noise ruler of each round Y_round = max(100, 2 × the median of |seed0 − seed1| over all configurations in that round). Condition for a candidate to be "effective": nested gain (relative to the incumbent tl_spo, under the same nested procedure) ≥ Y_round.
- **The hold-out is looked at only once more** (the second look, recorded as such): at most 6 entrants per battery = the "effective" or highest-nested-score new candidates of each round (at most 4) + the current submission + the tf_03 reference; the pick rule follows 000 Appendix C (D = the entrant with the highest dev total revenue; switch only if the paired CI is entirely > 0; direction check).
- **Stopping rule**: at most 3 rounds (R1 hyperparameters + inputs / embeddings + MoE models + new losses; R2 RL / ES + gate-MoE + multi-way blends + forward-chaining check; R3 refinement only of what was effective in R1 / R2), or 24 hours from the commit of this file, whichever comes first; **stop early if two consecutive rounds have no candidate reaching Y_round**. At stopping, report explicitly the distance to 99% (in dollars and, on the reachability curve, "by what fraction the forecast error would still need to be cut").
- **Reproduction gate G0**: after any change to feature / model code, the old configurations (tf_03, tl_spo_a0) are recomputed on the dev folds with "the saved checkpoints + the new code", and the total revenue must differ from the stored value by ≤ 0.01 dollars (deploy and 90_full share the same obs_to_inputs); otherwise no new job is scheduled.
- Sub-experiments:
  - **A generalization / overfit check** (CPU / a little GPU): A1 dev → hold-out gain shrinkage and Spearman rank correlation (for candidates with a dev total revenue); A2 in-sample vs out-of-sample: the in-sample revenue of the 90_full models on the 84 hold-out days (31,819 / 29,147 printed by verify) vs the out-of-sample 31,274 / 28,735 from 85, plus the mean daily revenue of the tf_03 / tl_spo / s1c_09 dev fold checkpoints on their own training folds vs test folds; A3 nested selection over the 219 saved dev configurations (each fold selected using the other 9 folds), against fixed tf_03 and against the raw dev best; A4 the cliff days around hold-out days 48–49: each candidate's forecast and schedule on those days; A5 affine stress test of tl_spo_a0 and the submitted blend (070's ×0.7, ×1.5, +20, +50); A6 forward-chaining folds (train only on dev blocks before the test block, test blocks = dev blocks with index ≥ the 4th) for tf_03, tl_spo_a0, s1c_09, mean7.
  - **B reachability upper bound** (CPU): B1 residual scaling curve: price_hat(k) = truth + k·(OOF forecast − truth), k ∈ {0,0.1,…,1}, with the dev ens OOF of tf_03 and tl_spo; find the k* that reaches 99%; B2 revenue curve under iid Gaussian noise σ ∈ {1,2,3,5,8,12} $/MWh; B3 per-day decomposition: how much of the oracle − tl_spo gap is concentrated in the worst 5% / 10% / 20% of days; B4 hit rate of the top 2 / bottom 2 hours (forecast vs truth).
  - **C hyperparameter search** (GPU): random search, 64 configurations for the DFL today_linear family and 32 for the MSE family, 2 seeds, 10 folds; space: d_model {64,128,256}, layers {1,2,3,4}, nhead {4,8}, ff_mult {2,4}, dropout {0,0.1,0.2,0.3}, wd {1e-4,1e-2,1e-1}, lr {1e-4,3e-4,1e-3}, epochs {50,100,200}, batch {16,32,64}, hist_days {1,2,3}, input_noise {0,0.05}, target_mode {mean, resid_mean7}, zero_init {0,1}; DFL additionally loss {spo, pfyl}, dfl_alpha {0,0.25,0.5}, dfl_eta {1.0,0.95}, dfl_sigma {2,5}, dfl_tau 5. The top 8 are rerun with 3 seeds. Scored with the nested procedure.
  - **D MoE**: D1 model level: replace the FFN of TokenTransformer with an MoE (n_experts {4,8}, top-k {1,2}, load-balancing auxiliary loss 0.01), tried for both MSE and DFL; D2 member level: a softmax gate on calendar + extra + volatility features weights the members' OOF forecasts; the gate is trained with SPO+ (the respective DP for lossless / lossy) with ridge regularization, nested within folds (gate trained on 9 folds of OOF, evaluated on the 10th fold).
  - **E inputs / embeddings**: E1 add per-hour baseline channels to today's hourly tokens (mean7_h, std7_h, median7_h, yesterday's price _h, net load anomaly fc_h − mean7 fc_h); E2 learned month / weekday / holiday embeddings added to all tokens; E3 per-day RevIN normalization of the historical price tokens; E4 4-hour patch tokens; E5 Fourier hour features; E1+E2+E3 combined. Tried for both MSE and DFL.
  - **F RL / ES**: F1 PPO (Gaussian policy outputs a 24-dim action → torch_project projection; reward = realized revenue; 7-day episodes; 3 seeds; gate: training return rises); F2 PPO whose action is instead a "price belief" c_hat, decision = DP(c_hat), reward = realized revenue; F3 CMA-ES tuning 24 per-hour offsets + 7 weekday scales + 1 global scale on top of the tl_spo forecast, with training-fold revenue as the objective, nested within folds. S3 is a direct policy trained by backpropagating revenue, not policy-gradient RL — F1 / F2 in this round are.
  - **G literature directions**: G1 ranking loss (pairwise hourly hinge, weighted by |Δprice|, mixed with MSE at λ ∈ {0.3,1}); G2 PyEPO-style NCE and pairwise LTR decision losses (solution pool = DP solutions of the ground-truth prices in the same batch); G3 7-day per-hour affine recalibration wrapper (ridge, shrink); G4 sample-average MILP for lossy (K=16 bootstrapped residual scenarios, expected revenue); G5 lossy-specific DFL with dfl_eta=0.95, contained in search C. **Not run**: ADP terminal value (S5's myopic upper bound is only 0.4–0.7%), robust / conformal thresholds (all 080 Q3 thresholds were negative).
  - **H multi-way blends** (CPU): members = {tf_03, tl_spo, best of C, best of D1, best of E, best of G1/G2, F3 adjusted version, mean7, same-day type} on 3–5-way simplex grids (step 0.25) + the D2 gate + revenue-trained stacking; nested scoring.
  - LP / MILP / DP: already exact (000 G2: DP vs LP difference 1.1e-13 dollars); no solver experiments this round, only the G4 scenario MILP.

## Readouts (fixed in advance)
- Main readout: dev 10-fold total realized net revenue (dollars), seed-mean and ens; the **nested total revenue** is the main comparison quantity of each round; lossless / lossy separately.
- Secondary readouts: fraction of oracle; MAE for reference only. B's readouts are the "revenue / oracle" curves against k or σ, and k*, σ*.
- Hold-out (second look): moving-block bootstrap 95% CI (L=7, 2000 resamples) of the paired differences in daily revenue over the 84 days, as in 000.

## Ruler validation (seven checks)
**V1 Dimensions**: the readout is realized net revenue in dollars; k on the reachability curve is "the fraction of forecast error kept", and its readout is still revenue in dollars.
**V2 Null not degenerate**: per-fold differences between candidates vary; nested selection may pick different configurations in each fold, not a constant.
**V3 Null shape**: per-fold differences checked for multimodality with postflight shape; per-day differences are right-skewed, so use the block bootstrap.
**V4 Reachability**: the 99% threshold is defined by the oracle, not by the candidates; the nested score may be lower than the incumbent (the worst case is measurable, not circular); B's k* is built from the ground truth and the OOF residuals, independent of the candidates.
**V5 Comparability**: same folds, same rollout, same LP/MILP; the nested procedure is identical for all candidates; every configuration in search C has the same number of seeds.
**V6 Composite score**: not applicable.
**V7 Scale contrast**: known detectable effects = the mean7–oracle gap (dev 4,546 / 4,686) and the 21_s2b DFL gain of +372 / +323; a candidate nested gain < Y_round is judged 無差異 (no difference).

## Gates and criteria (if a control fails, the run is void, stop early and do not look at the main result)
- G0 reproduction gate (above). G1 all schedules feasible. G2 RL: mean training return of the first 5 epochs < that of the last 5, otherwise that RL configuration is void. G3 oracle ≥ every candidate.
- G4 sanity of the nested procedure: over the 219 saved configurations, nested total revenue ≤ the raw dev best (otherwise the code is wrong).
- Criteria: "effective" within a round = nested gain ≥ Y_round; the final 採用 (adopt) / 無差異 (no difference) / 不採用 (do not adopt) still follows the 000 rule on the second hold-out look (CI excludes 0 and ≥ 2%). "Reaching 99%" = nested total revenue ≥ 0.99 × dev oracle, judged separately for the two batteries.

## Background consistency (whom this prediction must agree with)
- results/000_STUDY_DESIGN_CONCLUSION_AUDIT.md: compatible, the hold-out cannot resolve a 1% gap, so this round's main score switches to nested dev.
- results/080_QUANT_COMBO_CONCLUSION_AUDIT.md: compatible, the two-way blends are within noise; this round's multi-way blends are also expected to be within noise unless a new member is itself effective.
- results/010 audit (the S1 family saturates at 96% of oracle): compatible, the hyperparameter search is expected not to exceed Y_round.
- results/030 audit (all direct policies below mean7): compatible, policy-gradient RL is expected to be worse (lower sample efficiency than backpropagating revenue).
- Lago et al. 2021 (epftoolbox; daily recalibration): undetermined, G3 is its 7-day-window version.
- Tang & Khalil 2022 (PyEPO: NCE / LTR perform close to SPO+): compatible, G2 is expected to be within Y_round of SPO+.
- Shazeer et al. 2017 / Fedus et al. 2022 (MoE is effective on large data): undetermined, this data has only 254 training days, so MoE is expected to give no gain.

## Predictions made in advance (recorded whether right or wrong)
- P1 reachability: reaching 99% needs k* ≤ 0.35 (forecast error cut by at least 65%); iid noise σ* ≤ 3 $/MWh (currently tf_03 MAE 6.8, mean7 10.6).
- P2 nested selection over the 219 configurations gives a total revenue within ±300 of fixed tf_03; raw dev best − nested ≥ 200 (winner's curse).
- P3 no candidate from the hyperparameter search reaches Y_round.
- P4 the E1 per-hour baseline channels are the most likely positive item: nested gain of the DFL version 0 to +500, not necessarily reaching Y_round.
- P5 the D1 MoE model differs from the dense version by < Y_round; the D2 gate relative to the strongest member ≤ +150.
- P6 F1 PPO is more than 1,000 below mean7; F2 ≤ tl_spo; F3 within ±Y_round.
- P7 G1 / G2 within ±Y_round of tl_spo; G3 no difference, like O2; G4 ±100 for lossy.
- P8 forward-chaining folds: the gain of the learned models relative to mean7 shrinks by ≥ 50% compared with LOBO.
- P9 in-sample vs out-of-sample: tl_spo's mean daily revenue on training folds is > 1% higher than on test folds; 90_full in-sample is higher by 1.7% / 1.4%.
- P10 99% is not reached; at stopping the nested total revenue is ≥ 2% of oracle away from 99%.

## What may not be said
- The nested dev score is not the hold-out, still less the hidden test set; the CI of the second hold-out look carries the selection bias of a "second look".
- The reachability curve only says "with this data and this set of legal inputs, how much the error must be cut"; it does not prove that any method can or cannot do it.
- May not say "RL is not suitable": only that the PPO settings and budget of this round did not exceed it.
- May not use MAE to talk about revenue.

## Output
- results/90a_generalization/, results/90b_ceiling/, results/90c_hpsearch/, results/90d_moe/, results/90e_embed/, results/90f_rl/, results/90g_lit/, results/90h_combo/, results/91_holdout2/ (second hold-out);
- per-round records results/90_rounds.json (candidates, nested scores, Y_round, effective or not, stopping decision);
- results/090_TOWARD_99_CONCLUSION_AUDIT.md; add Exp23+ to report/REPORT.md.


## Amendment 1 (2026-12-07 07:45 (+0800); at this point the R1 results for 90e / 90d / 90g and 75 of the 96 hyperparameter configurations had been seen, the 90h basic blends had been seen, PPO not yet run)
The user asked "have you tried turning it into an image and using a CNN?" — neither phase had a convolutional model. Add sub-experiment **I convolutional / image encoding** (counted in R2, scored exactly like the other candidates: nested dev, Y_round, relative to the incumbent tl_spo):
- I1 history grid as an image: a 2D CNN on (k+1 rows × 24 columns × 4 channels [net load forecast, actual net load, price, today mask]) (3×3 ×2 → (k+1)×1 collapsing the day axis → per-hour 1D head), k ∈ {7, 3};
- I2 Gramian Angular Summation Field (Wang & Oates 2015): 168 hours of price, 168 hours of net load forecast, and "the first 144 hours of forecasts + today's 24-hour forecast" are each turned into a 168×168 GASF image → 3-channel strided CNN → 4×4 pooling + yesterday's price and today's raw forecast → 24 hours;
- I3 1D dilated convolution (TCN, 5 layers, dilation 1–16) on the sequence [168 hours of history ; 24 hours of future], as a "convolutional but not image" control;
- one MSE and one SPO+ version of each; I1 / I2 also get a resid_mean7 target version (image encoding throws away the absolute price level). 10 configurations in total, 2 seeds, 10 folds, epochs 100, lr 3e-4, wd 1e-2, batch 32, dropout 0.1 (same as the S1 family, no separate hyperparameter search).
- Gates: rerun the G0 reproduction gate (models.py only adds classes, old paths unchanged); other gates as in the main text.
- Advance prediction P11: I1 / I3 fall within ±Y_round of tf_03 and below tl_spo; I2 (GASF) is more than Y_round below tf_03 (the image throws away scale, and 282 training days are not enough); no configuration reaches Y_round.
- Output: results/90i_cnn/; R2 scoring merges 90i_cnn into the candidate pool (ROUNDS["R2"] in scripts/90_nested_score.py).
