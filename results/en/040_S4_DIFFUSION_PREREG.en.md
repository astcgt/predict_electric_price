# Preregistration for 040_S4_DIFFUSION

> English translation. The Chinese original [`../040_S4_DIFFUSION_PREREGISTRATION.md`](../040_S4_DIFFUSION_PREREGISTRATION.md) is the record; if the two differ, the Chinese original governs.

Written: 2026-12-07 00:33 (+0800). **This file was completed and committed before running any computation that produces a conclusion.**

## Question and why ask it
S4 = generative scenario forecasting: a conditional DDPM models the 24-dimensional price vector directly (condition = an encoding of the nine permitted inputs), draws K=64 scenarios per day,
and then schedules with an LP using (i) the scenario mean, (ii) the scenario median, (iii) a CVaR risk-adjusted scenario LP.
000 already states: revenue is linear in the schedule, and a risk-neutral single-day decision theoretically needs only the conditional expectation, so S4's value can only come from the lossy threshold effect,
risk adjustment, or information about the shape of the distribution. Question: on this data, does generative distributional information produce a measurable revenue difference?

## Data and construction (fixed in advance)
Same as 000. The setting list is in scripts/40_s4_configs.py: hist 1 / 2, hidden 256 / 512, T=200, DDIM 50 steps, K=64,
target_mode mean / resid_mean7, rule mean / median / cvar(α=0.2, β=0.5), epochs 1500, 2 seeds per setting.

## Readouts (fixed in advance)
Primary readout: dev 10-fold total revenue; baselines mean7, the same-parameterization MSE (the mse baselines of 10_s1 / 20_s2). Secondary readouts: MAE, MAE of the scenario mean.

## Ruler validation (seven checks)
**V1**: USD revenue. **V2**: mean7 varies across folds. **V3**: same as 010.
**V4 Reachability**: upper bound oracle, lower bound mean7. **V5**: same folds, same rollout. **V6**: not applicable.
**V7**: same as 010.

## Gates and verdict criteria
- G1: all feasible.
- G2: the mean MAE of sampled scenarios must be < 2 times mean7's MAE (otherwise the generative model has not converged; void).
- Verdict criteria: 採用 (adopt) / 不採用 (do not adopt) / 無差異 (no difference) / 無法判定 (undecidable).

## Background consistency
- 000's linearity argument: compatible: rule=mean is expected to be "no difference" from the MSE model.
- Chenreddy & Delage 2024 / Yeh et al. 2025 (robust / conformal DFL): to be determined; the CVaR rule is a simplified version of it.
- Rasul et al. 2021 (TimeGrad) / Tashiro et al. 2021 (CSDI): compatible; the architecture is simplified to a 24-dimensional vector DDPM.

## Advance predictions (recorded whether right or wrong)
- P1: rule=mean is "no difference" from the same-parameterization MSE model (gap < 1%).
- P2: the CVaR rule is not higher than the mean rule on lossless; on lossy it is "no difference" or at most +1%.
- P3: the resid_mean7 parameterization beats the mean parameterization (> 1%).

## What may not be claimed
- May not say distributional information is useless; only that it was not detected under risk neutrality, single-day decisions, and this data.

## Outputs
results/40_s4/<name>_<hash>/, ledger exp=40_s4.
