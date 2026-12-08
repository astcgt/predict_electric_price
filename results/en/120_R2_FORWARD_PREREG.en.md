# Preregistration for 120_R2_FORWARD

> English translation. The Chinese original [`../120_R2_FORWARD_PREREGISTRATION.md`](../120_R2_FORWARD_PREREGISTRATION.md) is the record; if the two differ, the Chinese original governs.

Written: 2026-12-08 09:48 (+0800). **This file was completed and committed before running any computation that produces a conclusion.**

## Question and why ask it
On 2026-12-08 the user asked to "also compute the gray-area (灰色地帶) version". That version = the price-augmentation version (R2) from the third phase: the three neural members of the submission blend (dfl_44, e5fourier_dfl, e1full_mse)
are replaced by __r2_aug versions with the same settings but with a random price affine (a∈[0.7,1.5], c∈[0,50]) applied to each batch during training, weights unchanged (incumbent_r2 in results/100_robust/a5.json).
The score table of the one-page team brief (report/TEAM_BRIEF.md) has three columns: dev data, hold-out, forward-chaining folds. Readouts that already exist for the R2 version:
dev /ens 90,362 / 81,181 (incumbent 90,464 / 81,244, −102 / −63, within Y_round 151.9 / 152.2); relative to mean7 at A5 +50 $/MWh +1,218 / +977 (incumbent +984 / +383).
**What is missing is the forward-chaining folds** (train only on earlier months, forecast later months): the three R2 members have never been trained on the forward folds. This registration fills in only this column.

**Where "gray area" comes from (checked before writing this file)**: the course PDF (Final_Project_2026.pdf) contains no "gray area" wording anywhere; the term comes from our own TEAM_BRIEF.
The PDF's rules are "fit only on the given training data", "do not query or hard-code hidden prices", and "feedback from the validation evaluator may be used to debug and to choose model settings". The R2 version is trained only on the given data,
so it does not break the rules in itself; what we were worried about earlier was the motive of "choosing a model based on a guess about the test year". The PDF also provides a validation evaluator with unlimited submissions and privately reported scores (its data does not overlap with training or test),
which is the model-selection tool the course explicitly allows.

**The hold-out is not used**: the 84-day hold-out has already been looked at twice (000, 090), and 090 allows only one more look. If we looked a third time here and then used it to decide whether to switch versions, that would be model selection on the hold-out.
This registration does not run the hold-out; if the user explicitly asks, a separate amendment will be written and the report will mark it as "the third look".

**Numbers already seen before writing this file (listed honestly)**: the dev and A5 readouts above; incumbent forward-chaining /ens 59,502.44 / 53,845.53 (seed0 59,555.63 / 53,790.77, seed1 59,425.44 / 53,896.46);
forward /ens of each incumbent member: dfl_44 59,205.71 / 53,577.30, e5fourier_dfl 59,310.35 / 52,754.77, e1full_mse 59,347.06 / 53,594.30; mean7 58,900.32 / 52,976.21;
forward-fold oracle 61,917 / 55,770 (REPORT Exp35). No forward number of any R2 member has been seen (they do not exist yet).

## Data and construction (fixed in advance)
- Forward-chaining folds the same as in 100: 7 folds, test = dev blocks 4–10 (198 days), training = the dev blocks before the test block (84–252 days); `scripts/run_cv.py --mode forward`, seeds 0, 1.
- R2 member settings = the original files results/100_robust/configs/{dfl_44,e5fourier_dfl,e1full_mse}__r2_aug.json, not a character changed; output to results/120_r2_forward/.
- R2 version blend (weights = incumbent):
  - lossless: 0.375 dfl_44__r2_aug + 0.5 e5fourier_dfl__r2_aug + 0.125 daytype;
  - lossy: 0.125 tl_spo_a0.5 (original, 100_forward) + 0.25 dfl_44__r2_aug + 0.375 e1full_mse__r2_aug + 0.25 daytype.
- Scheduler, anchor and rollout identical to scripts/100_forward.py (lossless LP, lossy exact MILP, terminal_value 0); the new script scripts/120_r2_forward.py imports the Fwd class from 100_forward,
  only additionally reads the R2 members, and writes results/120_r2_forward/forward.json (does not overwrite 100's files).
- A separate "swap only for the lossy battery" readout needs no extra computation: the two batteries are scored independently, and the lossy column of the R2 version is exactly that.

## Readouts (fixed in advance)
- Main readout: R2 version forward /ens total revenue − incumbent forward /ens total revenue (198 days, per battery).
- Secondary: percentage of oracle (÷ 61,917 / 55,770), gain relative to mean7, per-fold sd of the 7 paired fold differences and the number of positive folds, the three columns seed0 / seed1 / ens;
  each R2 member alone relative to its original member (forward /ens).
- The dev and A5 readouts are copied from results/100_robust/a5.json, not recomputed.

## Ruler validation (seven checks)
**V1 Dimensions**: the readout is a difference of 198-day total revenue (dollars); the question asks "does the R2 version earn more or less than the incumbent under time-ordered training", same quantity. The percentage is the same number divided by a fixed oracle.
**V2 Null not degenerate**: null = the two versions do not differ; the noise source is the seed; the incumbent's forward |seed0 − seed1| = 130 / 106 dollars, not 0.
**V3 Null shape**: with only two seeds the shape cannot be estimated; use Y_fwd = max(100, 2 × incumbent forward |seed0 − seed1|) = 260 / 212 as the noise ruler (same form as dev's Y_round definition: 2× seed difference). The denominator does not take part.
**V4 Reachability**: the difference on dev is −102 / −63; if the R2 forward difference for a single member is of the same order as on dev, the ±260 ruler can be crossed or not, and the threshold is not defined by the result (it was computed in advance from the incumbent's seed difference).
**V5 Comparability**: both versions use the same 7 folds, the same days, the same seeds, the same scheduler, the same anchor; the only difference is the training augmentation of the three members. tl_spo_a0.5 in lossy is the original on both sides.
**V6 Composite score**: not applicable (a single revenue total).
**V7 Scale contrast**: the blend effect detected in the second phase +172 / +390 (dev); the incumbent's forward gain relative to mean7 +602 / +869. If the difference between the R2 version and the incumbent is within ±Y_fwd → judged "無差異 (no difference)";
if R2 is below the incumbent by more than Y_fwd and by more than 1/3 of the incumbent's gain relative to mean7 (−201 / −290) → judged "前向較差 (forward worse)".

## Gates and criteria (if a control fails, the run is void, stop early and do not look at the main result)
- G1 control: recomputed incumbent forward /ens = 59,502.44 / 53,845.53 (≤ 0.01 dollars); each recomputed original member = its own saved forward summary (≤ 0.01).
- G2 R2 member control: each R2 member recomputed alone = the fwd_*_ens.json / seed*.json saved by its run_cv (≤ 0.01).
- G3 completeness: 3 R2 members × 7 folds × 2 seeds all have pred.npy and DONE_forward_0-1.
- G4 upper bound: every readout in every fold ≤ that fold's oracle.
- Verdict words (forward difference Δ = R2 − incumbent, /ens): |Δ| ≤ Y_fwd → no difference; Δ > Y_fwd → 前向較好 (forward better); Δ < −Y_fwd → forward worse.
- **This registration does not switch the submission**: the result is only for the team to make a decision; switching would additionally require (a) the team's agreement and (b) rebuilding the submission package and an end-to-end check.

## Background consistency (whom this prediction must agree with)
- results/100_robust/a5.json: 相容 (compatible): dev R2 version −102 / −63, within Y_round; the forward result is also expected to be within the noise ruler.
- results/100_robust/table.json (REPORT Exp32): compatible: R2 single members relative to their backbones on dev dfl_44 +25 / +39, e5fourier_dfl −22 / +49, e1full_mse −83 / −130.
- results/100_forward/forward.json (REPORT Exp35): compatible: forward-fold training has only 84–252 days, and single members' forward gains are smaller than on dev; augmentation amounts to more training diversity, which on a small training set may help or hurt; direction undetermined.
- results/110_combo/caruana.json (REPORT Exp42): compatible: Caruana on all 10 folds picked dfl_44__r2_aug 0.25 for lossy, showing that R2 members are interchangeable with the originals on dev.

## Predictions made in advance (recorded whether right or wrong)
- P1: lossless forward Δ within ±260 (no difference).
- P2: lossy forward Δ within ±212 (no difference).
- P3: the R2 version's forward gain relative to mean7 is > 0 for both batteries.
- P4: of the three R2 members' forward differences relative to their originals, at least one has the opposite direction from dev (the effect of augmentation on a small training set is unstable).

## What may not be said
- May not say the R2 version is better or worse on "another year" or on "the hidden test data": the forward folds are 2024 dev days, and A5 is an artificial price shift.
- May not say anything using the hold-out (this registration did not look at it).
- The 198 days of the forward folds are dev days: the incumbent's weights were selected on the dev OOF that includes these days, and the R2 version reuses the same weights, so the comparison slightly favors the incumbent; "no difference" may not be stated as "R2 has been proven equally good".
- May not say "the instructor said this is a gray area": the PDF has no such wording.

## Output
- results/120_r2_forward/{dfl_44__r2_aug_*, e5fourier_dfl__r2_aug_*, e1full_mse__r2_aug_*}/ (forward forecasts and summaries), results/120_r2_forward/forward.json;
- scripts/120_r2_forward.py; audit results/120_R2_FORWARD_CONCLUSION_AUDIT.md;
- report/REPORT.md adds Exp43; the score tables of report/TEAM_BRIEF.md and the team documents get one row for the R2 version (the hold-out column left blank with the reason explained).
