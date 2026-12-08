# 050_S5_MPC_ONLINE conclusion audit

> English translation. The Chinese original [`../050_S5_MPC_ONLINE_CONCLUSION_AUDIT.md`](../050_S5_MPC_ONLINE_CONCLUSION_AUDIT.md) is the record; if the two differ, the Chinese original governs.

**Audit time**: 2026-12-07 02:29 (+0800)
**Corresponding preregistration**: results/050_S5_MPC_ONLINE_PREREGISTRATION.md
**Verdict (判定)**: 不採用 (do not adopt)

## Conclusion statement

Neither multi-day planning nor online adjustment won back the myopia loss on dev 10-fold (continuous rollouts over 282 days): the upper bound of the myopia loss is only 1,151 USD (lossless) / 824 USD (lossy), and (a) a terminal value of midnight state of charge v between 0–20 $/MWh has **no effect at all** on mean7's schedule (difference 0 USD; v=30 gives −90 / −177, v=40 gives −1,375 / −2,110), because night prices are above v and the LP still empties the battery before midnight; (b) forecasting tomorrow's 24 hours directly and then solving a 48h LP (horizon 2, executing only the first day) is worse than the 24h version of the same architecture on all three architectures: today_linear Transformer −446 / −472 (h2_mse_tf_tl_1a8d6b58 vs h1_mse_tf_tl_2deed423: 89,433 / 80,057 vs 89,879 / 80,529), MLP −176 / −66, decoder Transformer −819 / −541; (c) stateless bias correction (BiasCorrected) on the two-seed tf_03 ensemble with shrink 0.25 gives +254 USD (lossless, +0.28%, positive in 7 of 10 folds) / +204 USD (lossy, +0.25%, positive in 8 folds), smaller than 2 times the seed noise ruler of 508, judged "無差異 (no difference)"; shrink 1.0 gives −810 / −702; bias correction on mean7 is always negative (−112 to −2,434). Stateful fine-tuning (OnlineFineTune) gives lossless +15, lossy −795, the latter coming entirely from a single day (day 24 of fold 6, the 614 USD spike day of 2024-09-05: −833); it does not enter the hold-out.
S5 as a strategy family: do not adopt; per the 070 preregistration, bias 0.25 is carried into the one-time hold-out comparison as a fixed wrapper.

## I. Method

- Physical quantity the instrument measures: total realized net revenue of the rollout (USD, realized DA price × schedule, SoC carried across days)
- Physical quantity of the ground truth / comparison: total realized net revenue (USD) of the mean7 floor, the 24h (horizon 1) version of the same architecture, and the unwrapped tf_03 ensemble, computed by the same rollout code; myopia-loss upper bound = oracle_full − oracle_lookahead_1 (USD, 00_headroom)
- Same physical quantity?: yes
- If not, the valid statistic is: not applicable

## II. Data

- Sample size: n = 6 50_s5 settings × 10 folds × 2 seeds (120 training runs); in addition (a) mean7 × 7 values of v × 10 folds (CPU); (b) the same 6 settings × 10 folds × 2 seeds (120 training runs); (c) two-seed tf_03 ensemble × 5 wrappers (base, bias 0.25 / 0.5 / 1.0, finetune) × 10 folds × 2 batteries (100 rollouts); each fold tests a continuous rollout of 28–30 days, 282 dev days in total
- Coverage: the 10 dev blocks cover months 1 to 12 (minus the 3 hold-out blocks)
- Shape of the denominator / null distribution: per-fold difference (USD) of the best S5 setting's (h2_mse_tf_tl_1a8d6b58) seed average relative to mean7: lossless [−94, −38, 139, 47, 105, 97, −76, 40, 55, −13], lossy [107, 27, 177, 2, 47, 52, 23, 84, 87, −10] (results/50_s5/audit_stats.json against the mean7 in results/00_headroom/headroom.json)
- Degeneracy check: sd = 122.3 (lossless) / 93.9 (lossy), largest adjacent gap = 97.0 / 94.5, main-cluster sd = 80.6829 / 71.9061
- Multimodality check (多峰判定): no (postflight shape: largest gap ÷ main-cluster sd = 1.20 < critical value 3.22, lossless; lossy 1.31 < 3.22). Per the preregistration, the scale uses 010's seed noise ruler (2 times = 508 USD) and the myopia-loss upper bound of 1,151 / 824.

## III. Background

- This conclusion must be compatible with the following prior results / literature:
  - Team member README (48h rolling is not consistently better than 24h): compatible; horizon 2 is negative on all three architectures.
  - results/00_headroom/headroom.json (myopia loses only 1.2% / 1.0%; 48h perfect foresight = full-horizon optimum): compatible; the upper bound is only 1,151 / 824 USD to begin with.
  - results/010_S1_PTO_CONCLUSION_AUDIT.md (tf_03 89,879 / 80,529): compatible; 50_s5's h1 baseline (h1_mse_tf_tl_2deed423) and 51's base both reproduce tf_03's numbers exactly (difference 0 USD), showing that the code paths are consistent.
  - Online learning / test-time adaptation literature (small effect on same-year dev data, useful only across years): compatible; bias 0.25 gives only +0.28% / +0.25%.
  - results/070_FURTHER_OPTIMIZATION_PREREGISTRATION.md (O2: bias 0.25 enters the hold-out as a fixed wrapper): compatible; the dev verdict of "no difference" is not upgraded because 7 / 8 folds are positive.
  - Advance prediction P1 (best v wins back 30%–70% of the upper bound): contradicts: it wins back 0%. Handling: for a constant terminal value to have an effect it must be above night prices (on this data night prices are ≥ 30 $/MWh), but then it also makes the LP buy power at night and hoard it until midnight, with a negative net effect; the true value of the midnight state of charge depends on the shape of the next morning's prices and is not a constant; the report is rewritten as "a constant terminal value is ineffective; a state-dependent terminal value was not tested".
  - Advance prediction P2 (horizon 2's gain ≤ the best v's gain): right (negative ≤ 0). P3 (bias correction is no difference for mean7, 0–1% for learned models): right (mean7 −112 / −251, tf_03 +0.28% / +0.25%). P4 (fine-tuning is no difference on dev): lossless right (+15); lossy −795, but decided by a single day, judged "無法判定 (undecidable)".

## IV. Logic

1. Every cell is evaluated on the same folds, the same rollout, the same LP/MILP; only the scheduler's horizon / terminal value / forecast wrapper differs → revenue differences can only come from these changes (evidence: bess/cv.py, scripts/05_s5_cheap.py, scripts/51_s5_online.py, results/50_s5/h2_mse_tf_tl_1a8d6b58/config.json, results/ledger.jsonl)
2. For v ∈ {0,5,10,15,20} the total-revenue difference on mean7 is 0 USD, and v=30 / 40 are negative → a constant terminal value cannot win back the myopia loss (evidence: results/05_s5_cheap/cheap.json, results/50_s5/audit_stats.json)
3. Horizon 2 is negative in all three same-architecture comparisons: −446 / −472, −176 / −66, −819 / −541; the ensemble difference of the today_linear version is +16 / −90 (within noise) → tomorrow's forecast error cancels the benefit of cross-day planning (evidence: results/50_s5/h2_mse_tf_tl_1a8d6b58/summary.json, results/50_s5/h1_mse_tf_tl_2deed423/summary.json, results/50_s5/h2_mse_mlp_54983e76/summary.json, results/50_s5/h1_mse_mlp_ctrl_52172a95/summary.json, results/50_s5/h2_mse_tf_e5d4ac47/summary.json, results/50_s5/audit_stats.json)
4. 51's base reproduces the tf_03 ensemble exactly (difference 0 / 0) → the wrapper differences can be read directly: bias 0.25 +254 / +204 < 508, judged no difference; bias 1.0 −810 / −702; of finetune's lossy −795, −833 comes from a single day (evidence: results/51_s5_online/online.json, results/50_s5/audit_stats.json)
5. No gain exceeds the myopia-loss upper bound of 1,151 / 824 → gate G2 passes, with no sign of leakage; tv10 has 0 effect on the h2 MLP (h2_mse_mlp_tv10_367aa2ff vs h2_mse_mlp_54983e76) (evidence: results/00_headroom/headroom.json, results/50_s5/audit_stats.json)

## V. Scale

- This effect: the only positive effect in S5, bias 0.25: +254 USD (lossless, +0.28%) / +204 USD (lossy, +0.25%); horizon 2: −446 / −472; terminal value: 0
- Known detectable effect in the same data: myopia-loss upper bound 1,151 USD (lossless) / 824 USD (lossy); mean7–oracle gap 4,546 / 4,686; tf_03 relative to mean7 +708 / +1,069
- Ratio: 0.22 (lossless) / 0.25 (lossy); bias 0.25 wins back 22%–25% of the myopia-loss upper bound, but in absolute terms it is smaller than 2 times the seed noise ruler of 508

## VI. Cannot claim

- Cannot say multi-day planning is useless: the ceiling is only 1%, and only horizon 2 and a constant terminal value were tested; a state-dependent terminal value and a more accurate next-day forecast were not tested.
- Cannot say online bias correction is effective: the dev verdict is no difference; the hold-out is the only test before another year, and dev and hold-out both belong to 2024.
- Cannot turn OnlineFineTune's lossy −795 into a general rule that "fine-tuning is unstable": it is a scheduling difference on a single spike day (2024-09-05).
- Cannot add the dev wrapper gains to the hold-out expectation; shrink is not tuned again after the hold-out.
- Cannot state "the 48h LP is worse than 24h" as a general conclusion: at the ensemble level the gap is +16 / −90, within noise; one can only say there is no measurable benefit.
