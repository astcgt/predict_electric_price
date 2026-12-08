# Preregistration for 060_DIAGNOSTICS

> English translation. The Chinese original [`../060_DIAGNOSTICS_PREREGISTRATION.md`](../060_DIAGNOSTICS_PREREGISTRATION.md) is the record; if the two differ, the Chinese original governs.

Written: 2026-12-07 00:36 (+0800). **This file was completed and committed before running any computation that produces a conclusion.**

## Question and why ask it
Why do the MSE-trained predictors (ridge, MLP, Transformer) have lower MAE than mean7, yet lower LP revenue than mean7?
The decisions of the lossless LP depend only on the **ranking** of the 24 hourly forecast prices (and the SoC limits), not on their level or scale.
Hypothesis H1: the hourly ranking quality of the MSE forecasts (Spearman ρ, hit rate of the highest / lowest 2 hours) is lower than mean7's.
Hypothesis H2: the intraday spread of the MSE forecasts is compressed (forecast spread / actual spread ratio < that of mean7), so tiny spurious spreads trigger an unprofitable second cycle.
Hypothesis H3: the per-day regret (oracle single-day revenue − LP(pred) single-day revenue) correlates more strongly with the ranking metrics than with MAE.

## Data and construction (fixed in advance)
Use the dev-fold OOF forecasts already saved by 10_s1 (ridge_h1_a100, ridge_resid_h1_a1000, and the best completed MLP / Transformer) and mean7;
for each day solve the 24h LP with s0=0 (myopic, removing the confounding of SoC carry-over), and compute the single-day revenue and the oracle single-day revenue.

## Readouts (fixed in advance)
Per day: Spearman ρ, top-2 / bottom-2 hit counts, spread ratio, MAE, regret. Aggregates: the mean for each predictor; the Spearman correlation of regret with each metric.

## Ruler validation (seven checks)
**V1**: regret is in dollars, the same quantity as the objective; the ranking metrics are dimensionless and used only for explanation. **V2**: mean7's per-day regret has variance.
**V3**: regret is right-skewed (a few days are very large), so use Spearman correlation, not Pearson. **V4**: hit rate lies in [0,1] and ρ in [−1,1], both reachable.
**V5**: same set of days, same LP. **V6**: not applicable. **V7**: correlation-coefficient gaps < 0.1 are not interpreted.

## Gates and criteria
- G1: the sum of mean7's per-day LP(pred) revenue must equal the oracle_lookahead_1-style recomputation from 00_headroom (verified with the same code).
- Criteria: H1/H2/H3 each judged 支持 (supported), 不支持 (not supported) or 無法判定 (undecidable).

## Background consistency
- Elmachtoub & Grigas 2022: compatible (forecast error and decision quality are decoupled).
- 10_s1 observation: compatible.

## Predictions made in advance
- P1: H1 holds (mean7's top-2 hit rate exceeds ridge's by ≥ 0.1).
- P2: H2 holds (ridge spread ratio < 0.8, mean7 ≈ 0.9–1.0).
- P3: H3 holds.

## What may not be said
- This explanation may not be extrapolated to all markets.

## Output
results/06_diagnostics/diagnostics.json
