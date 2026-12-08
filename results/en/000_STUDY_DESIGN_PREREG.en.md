# Preregistration for 000_STUDY_DESIGN

> English translation. The Chinese original [`../000_STUDY_DESIGN_PREREGISTRATION.md`](../000_STUDY_DESIGN_PREREGISTRATION.md) is the record; if the two differ, the Chinese original governs.

Written: 2026-12-07 00:06 (+0800). **This file was completed and committed before running any computation that produces a conclusion.**

## Question and why ask it
ECE 4800/5280 Final Project: each day, before the day-ahead prices are published, decide the 24-hour charge/discharge schedule of a 5 MWh / 2.5 MW battery,
with the objective being the total net revenue R (USD) over the whole evaluation period. Team members have completed Exp01–Exp09 (PTO: a Transformer forecasts prices + LP/MILP).
This study asks: on the same honest evaluation ruler, among strategies from five different paradigms (S1 predict-then-optimize, S2 decision-focused learning,
S3 direct policy / RL, S4 generative scenario forecasting, S5 multi-day rolling MPC + online adjustment), which gives the highest total revenue, by how much,
and how much room is left relative to the perfect-foresight upper bound.

## Data and construction (fixed in advance)
- Use only the instructor-provided `data/training_data.csv` (366 days, 2024 1/1–12/31, 24 hours per day) and `data/initial_history.csv` (the preceding 7 days). No external data and no pretrained models.
- Split day index 0..365 into 13 consecutive blocks: b=0..11 is [28b, 28b+28), b=12 is [336, 366) (30 days).
- **Reserved blocks (hold-out; no tuning may touch them)**: b ∈ {3, 7, 11} (Mar 25–Apr 21, Jul 15–Aug 11, Nov 4–Dec 1; 84 days in total).
- **Development blocks (dev)**: the other 10 blocks (282 days). Tuning uses leave-one-block-out 10-fold CV: train on 9 blocks, do a continuous multi-day rollout on the held-out block.
- After each strategy's setting is chosen by dev 10-fold CV, retrain on all 282 dev days (≥3 seeds) and do one continuous rollout on each of the 3 hold-out blocks (SoC carried across days, start fully charged, days_remaining=0 on the last day of a block).
- The deployed model is finally retrained on all 366 days.
- Inputs are only the nine permitted arguments of PDF §3; the same day's actual price and actual net load are never used as inputs.

## Readouts (fixed in advance)
- Primary readout: the rollout's **total realized net revenue R (USD)**, computed separately for lossless and lossy (η=0.95), and selected separately.
- Secondary readout: the ratio R/R_oracle to the perfect-foresight (full-horizon) upper bound; 24h price MAE is reference only, not a selection criterion.
- Cross-strategy comparison: the "paired daily revenue difference" (strategy − reference) over the 84 hold-out days, with a moving-block bootstrap (block length 7 days, 2000 resamples) 95% interval.

## Ruler validation (seven checks)
**V1 Units**: the readout is realized net revenue in USD, the same quantity as the task's objective R. MAE is not, and is listed for reference only.
**V2 Null non-degeneracy**: the daily revenue of the baselines (yesterday's price fed to the LP, a fixed-hour rule) varies across folds (is not a constant); the perfect-foresight upper bound also differs day by day.
**V3 Null shape**: the daily revenue distribution is right-skewed (days with large spreads earn more); use a moving-block bootstrap rather than a normal approximation; if a multimodality check is needed, use `postflight shape`.
**V4 Reachability**: the threshold (see below) is a fraction of the reference revenue, and the upper bound is set by the perfect-foresight oracle, not by any strategy itself; the worst case (a strategy losing to the baseline) is also measurable, so it is not circular.
**V5 Comparability**: all strategies use the same folds, the same rollout code, the same starting-SoC and days_remaining semantics, the same LP/MILP solver and tolerances; only "how the schedule is obtained" differs.
**V6 Composite score**: not applicable (the primary readout is a single total revenue).
**V7 Scale contrast**: the known detectable effect = the gap between "yesterday's price fed to the LP" and the perfect-foresight oracle (expected ≥ 30% of oracle revenue). If a gap between strategies is smaller than 2% of the hold-out reference revenue, or the bootstrap 95% interval contains 0, it is judged "insufficient magnitude / no difference", and neither side is claimed to be better.

## Gates and verdict criteria (if a control fails, the run is void; stop early without looking at the main result)
- G1: the self-written rollout's day-by-day LP (lossless) and MILP (lossy) results over 366 days are all re-checked as feasible with an independent `validate_schedule`; if any day is infeasible, fix the code without looking at revenue.
- G2: the revenue difference between the lossless fine-grid DP solver and the HiGHS LP, day by day over 366 days, is ≤ 0.5 USD/day; if not, the DP is not used as a substitute for the LP.
- G3: perfect-foresight oracle revenue ≥ the revenue of every strategy on the same period; a violation means leakage or a code error, and the run is void.
- G4: the team members' reference model (2-layer Transformer, 1 day of history) must be clearly better on this ruler than the "yesterday's price fed to the LP" baseline; otherwise the ruler is at fault.
- Verdict vocabulary: "採用 (adopt)" (CI excludes 0 and ≥2%), "無差異 (no difference)" (CI contains 0 or <2%), "不採用 (do not adopt)" (significantly worse), "無法判定 (undecidable)" (a gate failed or n is insufficient).

## Background consistency (whom this prediction must agree with)
- Final_Project_2026.pdf §4: compatible; all three architectures (PTO for accuracy, PTO for revenue, direct policy) are included in the comparison.
- Donti et al. 2017 / Elmachtoub & Grigas 2022 (SPO+): compatible; decision-focused training is expected to help on the hours where "ranking errors are costly", but not by much.
- Team member Exp05 (1 day of history beats 7 days): to be determined; this study retests the number of history days as a hyperparameter.
- Team member Exp09 (Transformer ensemble has the highest revenue, saturating at 3–4 seeds): to be determined; retested on the new ruler.
- Team member README (48h rolling is not consistently better than 24h PTO): to be determined; S5 retests with a better forecaster and a terminal value.
- Revenue is linear in the schedule: compatible; under risk neutrality a single-day decision needs only the conditional expectation, so a generative forecast distribution (S4) carries no extra information in theory for lossless single-day decisions; S4's value can only come from valuing terminal SoC, risk adjustment, or the threshold effect of the lossy battery.

## Advance predictions (recorded whether right or wrong)
- P1: a tuned S1 (PTO) has clearly higher total revenue than the "yesterday's price fed to the LP" baseline; LightGBM / ridge baselines are within ±5% of the Transformer.
- P2: S2 (decision-focused fine-tuning) improves revenue by 0–5% over an S1 of the same architecture trained with MSE, with the lossy improvement ≥ the lossless one.
- P3: S5 multi-day MPC's revenue gain ≤ the gap "full-horizon oracle − 24h myopic oracle"; expected < 3%.
- P4: S4 generative scenarios are "no difference" on lossless; at most a small gain on lossy.
- P5: S3 direct policy is on par with or slightly below PTO, with larger variation across seeds.
- P6: online recalibration (using the 7 days of actual prices revealed during the evaluation period) has a small positive effect on the hold-out (<5%).
- P7: a cross-strategy / cross-seed ensemble earns more than any single model.

## What may not be claimed
- May not say "the hold-out result equals performance on the instructor's hidden test set": the hidden set may be a different year, with year-to-year distribution drift.
- May not use higher or lower MAE to claim higher or lower strategy revenue.
- May not treat dev CV numbers as the final comparison; the final comparison uses only the hold-out.
- May not claim "a strategy is better under all market conditions"; only during these three 2024 hold-out periods.
- May not say "S4's distributional information has no value"; only that it was not detected under risk neutrality, single-day decisions, and this data.

## Outputs
- `results/ledger.jsonl`: every rollout (strategy, setting, fold, seed, battery type, total revenue, oracle, MAE, runtime).
- `results/<exp>/`: each experiment's settings, fold results, checkpoints.
- `report/`: comparison figures and experiment records in the Exp10+ format.
- `submission/`: a zip ready to upload (schedule_lossless.py / schedule_lossy.py at the zip root).

## Appendix C (added 2026-12-07 03:55, committed before the hold-out batch started): selection rule for the final submitted method
The main text of 000 only wrote the hold-out verdict vocabulary (adopt / no difference / do not adopt / undecidable); it did not say which one to submit when the intervals of about 20 candidates (each family's dev winner, the reference tf_03 / team members' default, 070's fixed wrappers bias0.25 / blend0.5, 080's three blends) overlap. Fixed as follows before any hold-out number appears, choosing separately for lossless and lossy:
1. **Default D = best dev candidate**: rank by dev total revenue with "exactly the setting used at deployment (including wrappers)"; the highest is D (282 dev days are more evidence than 84 hold-out days).
2. For every other candidate C, compute the moving-block bootstrap (blocks of 7 days, 2000 resamples) 95% interval of the "paired daily revenue difference C − D" over the 84 hold-out days.
3. If some C has an interval entirely > 0: among those C, take the one with the highest hold-out total revenue (when the difference is < 1 USD, take the one with fewer components: single model < model + fixed wrapper < blend).
4. Otherwise, **direction check**: if D's point estimate of the paired difference relative to the reference tf_03 is < 0 (dev says D is better than tf_03, but on the hold-out even the direction is wrong), submit tf_03 instead (the simpler, pre-existing reference).
5. Otherwise submit D as is.
- 81 must compute three sets of paired differences for each candidate: vs mean7, vs tf_03, vs D; blends additionally get "vs their own strongest single component". "Two vs-mean7 intervals overlapping" does not count as a paired test.
- This rule only decides which one is submitted; in the report, each candidate's "adopt / no difference / do not adopt" still follows the 2% rule on line 40 of the main text.
- No weights, thresholds, members or seed counts are changed again on the hold-out.
