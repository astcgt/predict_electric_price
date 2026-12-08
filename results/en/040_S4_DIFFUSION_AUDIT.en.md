# 040_S4_DIFFUSION conclusion audit

> English translation. The Chinese original [`../040_S4_DIFFUSION_CONCLUSION_AUDIT.md`](../040_S4_DIFFUSION_CONCLUSION_AUDIT.md) is the record; if the two differ, the Chinese original governs.

**Audit time**: 2026-12-07 01:57 (+0800)
**Corresponding preregistration**: results/040_S4_DIFFUSION_PREREGISTRATION.md
**Verdict (判定)**: 不採用 (do not adopt)

## Conclusion statement

On dev 10-fold CV (continuous rollouts over 282 days), all nine settings of the conditional DDPM (24-dimensional price vector, K=64 scenarios, DDIM 50 steps) are below the mean7 floor: the lossless best is resid_mean7, hist 2, CVaR rule at 87,100 USD (mean7 89,171, −2,072, −2.3%, 92.9% of oracle, negative in all 10 folds); the lossy best is resid_mean7, hist 2, median rule at 77,921 USD (mean7 79,460, −1,539, −1.9%, 92.6% of oracle, negative in 8 of 10 folds).
The MAE of the scenario mean, 8.0–8.6, is the same as that of the same-parameterization MSE models (8.2–8.5), and revenue is at the same level too (rule=mean differs from 20_s2/mse_mlp_h2 by −14 USD, lossless), consistent with 000's linearity argument: risk-neutral single-day decisions use only the conditional expectation, and generative distributional information brought no measurable revenue.
On lossless the CVaR rule is 460 USD above the mean rule (+0.5%, 2.1 times the seed noise ruler of 223, borderline), the opposite of advance prediction P2 but still far below mean7; the lossy CVaR degrades to −12% because the implementation has only a lossless LP (then re-projected to η=0.95), judged "無法判定 (undecidable)". S4 does not enter the hold-out comparison.

## I. Method

- Physical quantity the instrument measures: total realized net revenue of the rollout (USD, realized DA price × schedule, SoC carried across days)
- Physical quantity of the ground truth / comparison: total realized net revenue (USD) of the mean7 floor, the perfect-foresight oracle, and the same-parameterization MSE model computed by the same rollout code
- Same physical quantity?: yes
- If not, the valid statistic is: not applicable

## II. Data

- Sample size: n = 9 diffusion settings × 10 folds × 2 seeds (180 training runs, 1,500 epochs each); each fold tests a continuous rollout of 28–30 days, 282 dev days in total; K=64 scenarios drawn per day
- Coverage: the 10 dev blocks cover months 1 to 12 (minus the 3 hold-out blocks); every block was evaluated
- Shape of the denominator / null distribution: per-fold difference (USD) of the best setting's seed average relative to mean7: lossless (diff_resid_mean7_h2_cvar_16a8ead2) [−751, −239, −49, −104, −63, −232, −245, −219, −24, −146], lossy (diff_resid_mean7_h2_median_67952570) [−832, −156, 6, −91, −97, −217, −95, −90, 92, −60] (results/40_s4/audit_stats.json against the mean7 in results/00_headroom/headroom.json)
- Degeneracy check: sd = 208.8 (lossless) / 252.3 (lossy), largest adjacent gap = 505.9 / 615.0, main-cluster sd = 89.36 / 88.34
- Multimodality check (多峰判定): yes (postflight shape: largest gap ÷ main-cluster sd = 5.66 > critical value 3.22, lossless; lossy 6.96 > 3.22). The isolated value is fold 0 in both cases (2024/1, i.e. January, the price-level shift at the start of the data; that fold's scenario-mean MAE is 25 vs 5–7 in the other folds); the other 9 folds form the main cluster. Under multimodality sd is not the scale: per the preregistration, the scale is instead the "seed noise ruler" (median of the total-revenue difference between the two seeds of the same setting: 223 USD lossless / 348 USD lossy, results/40_s4/audit_stats.json) and the "mean7–oracle gap"; moreover, lossless is negative in all 10 folds and lossy in 8 folds, so the verdict does not depend on sd.

## III. Background

- This conclusion must be compatible with the following prior results / literature:
  - The linearity argument in the 000 preregistration (revenue is linear in the schedule; risk-neutral single-day decisions need only the conditional expectation): compatible; the diffusion model with rule=mean (diff_resid_mean7_h2_mean_df02bac6: 86,639 / 77,829) differs from the same-parameterization MSE model (mse_mlp_h2_c34be914: 86,654 / 76,938) by −14 USD on lossless; on lossy it is 891 USD higher (+1.2%, 2.6 times the seed noise ruler), slightly over P1's 1% threshold, but both are 1.9%–3.2% below mean7.
  - Rasul et al. 2021 (TimeGrad) / Tashiro et al. 2021 (CSDI): compatible; simplified to a 24-dimensional vector DDPM, the MAE of the scenario mean (8.1) is the same as that of the point-forecast models, indicating that the generative model has converged to a comparable conditional expectation (G2: 8.0–8.6 < 2 × mean7 MAE 10.6 = 21.2, results/06_diagnostics/diagnostics.json).
  - Chenreddy & Delage 2024 / Yeh et al. 2025 (robust / conformal DFL): to be determined: the CVaR rule is 460 USD above the mean rule on lossless (+0.5%, 2.1 times the noise ruler); the direction agrees with the literature but the magnitude is borderline, and it is still below mean7; the lossy version was not implemented correctly (see VI).
  - The finding of the 010 audit (only the Transformer with the today_linear head beats mean7): compatible; the EpsNet denoiser is an MLP-style architecture without per-hour token structure, and its revenue falls within the MLP family (86.0k–87.1k).
  - results/06_diagnostics/diagnostics.json (low MAE does not mean high revenue): compatible; the diffusion model's MAE 8.1 < mean7's 10.6, but its revenue is 2.3% lower.
  - Advance prediction P3 (resid_mean7 beats the mean parameterization by > 1%): direction right, magnitude wrong: the h2 rule=mean comparison: +178 USD (lossless, +0.2%) / +311 (lossy, +0.4%) (diff_resid_mean7_h2_mean_df02bac6 vs diff_mean_h2_mean_c7204c7d), judged "no difference".

## IV. Logic

1. All nine diffusion settings are evaluated on the same folds, the same rollout, the same LP/MILP; only the forecaster and the scenario rule differ → revenue differences can only come from the forecaster / rule (evidence: bess/cv.py, bess/diffusion.py, results/40_s4/diff_resid_mean7_h2_cvar_16a8ead2/config.json, results/ledger.jsonl)
2. The dev total revenue of all nine settings is below mean7 (lossless 86,009–87,100 vs 89,171; lossy 69,196–77,921 vs 79,460); the best setting is negative in all 10 folds on lossless and in 8 folds on lossy, and the gaps of −2,072 / −1,539 are far larger than 2 times the seed noise ruler (446 / 696) → judged "do not adopt" (evidence: results/aggregate_dev.csv, results/40_s4/audit_stats.json, results/40_s4/diff_resid_mean7_h2_cvar_16a8ead2/summary.json, results/40_s4/diff_resid_mean7_h2_median_67952570/summary.json, results/00_headroom/headroom.json)
3. The rule=mean diffusion model differs from the same-parameterization MSE model by −14 USD on lossless (< noise ruler), with the same scenario-mean MAE → generative distributional information brings no measurable gain for risk-neutral single-day decisions; P1 (lossless) holds; the lossy +891 slightly exceeds 1% but is still below mean7, which does not change the verdict (evidence: results/40_s4/diff_resid_mean7_h2_mean_df02bac6/summary.json, results/20_s2/mse_mlp_h2_c34be914/summary.json, results/40_s4/audit_stats.json)
4. Lossy CVaR rule revenue 69,813 (−12%): cvar_lp in bess/diffusion.py has only a lossless LP (no η); for lossy it projects the lossless solution onto the η=0.95 feasible region, which amounts to scheduling with the wrong battery model → this cell is "undecidable"; it is not a property of CVaR (evidence: bess/diffusion.py, results/40_s4/diff_resid_mean7_h2_cvar_16a8ead2/summary.json)

## V. Scale

- This effect: best diffusion setting relative to mean7: −2,072 USD (lossless, −2.3%) / −1,539 USD (lossy, −1.9%); 9.3× / 4.4× the seed noise ruler of 223 / 348 USD
- Known detectable effect in the same data: the gap between mean7 and the perfect-foresight oracle, 4,546 USD (lossless) / 4,686 USD (lossy); tf_03 relative to mean7 in the 010 audit, +708 / +1,069
- Ratio: 0.46 (lossless, negative in direction) / 0.33 (lossy, negative in direction); relative to mean7, S4 falls back by 33%–46% of the room available to forecasting

## VI. Cannot claim

- Cannot say distributional information is useless: only that no revenue difference was detected under risk neutrality, single-day decisions, and this data (254 training days).
- Cannot say CVaR is worse on lossy: the lossy cvar_lp does not implement η (a lossless solution projected), so that cell is undecidable; the lossless +0.5% is also only at the edge of the noise ruler.
- Cannot say "the diffusion model forecasts more accurately": its scenario-mean MAE is the same as the MSE models'; moreover, the MAE of 25 in fold 0 (month 1, January) shows that the resid_mean7 parameterization is unstable during price-level shifts.
- Cannot treat dev numbers as hold-out performance; S4 did not enter the hold-out.
- Cannot say that full TimeGrad / CSDI-type architectures would also fail: this experiment is a simplified 24-dimensional vector DDPM, with no cross-day autoregression.
