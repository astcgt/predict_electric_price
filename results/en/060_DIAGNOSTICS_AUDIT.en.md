# 060_DIAGNOSTICS conclusion audit

> English translation. The Chinese original [`../060_DIAGNOSTICS_CONCLUSION_AUDIT.md`](../060_DIAGNOSTICS_CONCLUSION_AUDIT.md) is the record; if the two differ, the Chinese original governs.

**Audit time**: 2026-12-07 02:12 (+0800)
**Corresponding preregistration**: results/060_DIAGNOSTICS_PREREGISTRATION.md
**Verdict**: 採用 (adopt)

## Conclusion sentence

On the OOF forecasts for the 282 dev days (each day solved as a 24h myopic LP with s0=0), every MSE-trained predictor has lower MAE than mean7 (7.55–9.09 vs 10.60), but every one has a higher sum of single-day regret than mean7 (mean7 3,388 dollars; ridge_resid 4,060, ridge 5,148, tf_08 5,493, mlp_10 5,778, nbeats_02 6,296).
H1 (ranking quality) is partly supported: mean7's "top 2 hours hit count" of 1.404 is higher than every MSE model by 0.113–0.259 (ridge 1.145, tf_08 1.174, ridge_resid 1.202, mlp 1.259, nbeats 1.291), but the "bottom 2 hours hit count" and the whole-day Spearman ρ show no difference (ρ 0.921–0.932, gap < 0.1).
H2 (spread compression) is not supported: the median forecast spread / actual spread of the MSE models is 0.969–1.095, with no compression (the advance prediction ridge < 0.8 was wrong).
H3 is supported: for all six predictors the correlation of per-day regret with whole-day Spearman ρ (|ρ| 0.40–0.60) is stronger than with MAE (0.09–0.35), by a gap ≥ 0.19; the correlation of the bottom 2 hours hit count with regret (−0.22 to −0.47) is also stronger than that of the top 2 hours (−0.06 to −0.26).
Conclusion: the mechanism behind "low MAE does not mean high revenue" is "getting the hourly ranking wrong (especially the peak hours)", not "compressed spreads"; this explains why in 010 the today_linear head (each hourly token reads that hour's price directly, preserving the relative structure between hours) is the only architecture that beat mean7, and it is the basis for 020 optimizing ranking quality directly with a decision-focused loss.

## I. Method

- Physical quantity the instrument measures: single-day regret (dollars) = perfect-foresight single-day LP revenue − realized single-day revenue of the schedule built from the forecast prices; the auxiliary metrics are dimensionless ranking statistics (Spearman ρ, hit counts, spread ratio), used only for explanation
- Physical quantity of the ground truth / comparison: single-day regret (dollars) of the mean7 forecast on the same days under the same LP
- Same physical quantity?: yes
- If not, the legitimate statistic is: not applicable

## II. Data

- Sample size: n = 282 dev days × 6 predictors (mean7, ridge_a100, ridge_resid_a1000, tf_08, mlp_10, nbeats_02; the neural models use the seed 0 OOF forecasts), 7 LPs per day (6 predictors + oracle)
- Coverage: the 10 dev blocks span months 1 through 12 (excluding the 3 hold-out blocks)
- Shape of the denominator / null distribution: mean7's per-day regret (dollars): n = 282, mean 12.0, median 7.8, max 77.0, skewness 2.28 (right-skewed, a few days very large; mean7.regret in results/06_diagnostics/daily.json)
- Degeneracy check: sd = 13.89, largest adjacent gap = 11.45, main-group sd = 11.76
- Multimodality check (多峰判定): no (postflight shape: largest gap ÷ main-group sd = 0.97 < critical value 1.13). Because of the right skew, per preregistration V3 all "regret vs metric" correlations use Spearman, not Pearson.

## III. Background

- This conclusion must be compatible with the following prior results / literature:
  - Elmachtoub & Grigas 2022 (forecast error and decision quality are decoupled): compatible, the correlation of MAE with regret is only 0.09–0.35.
  - The 10_s1 observation and the 010 audit (MSE models have low MAE but lower revenue than mean7; only the today_linear head beats mean7): compatible — this diagnosis pins the mechanism to the ranking of peak hours; tf_08 (decoder head) has a top 2 hours hit count of 1.174, below mean7's 1.404. Limitation: tf_03 with the today_linear head was not included in this diagnosis (it had not finished at the time), so "today_linear has a higher hit rate" is an inference, not a measurement.
  - The 020 audit (the decision-focused loss makes the same-parameterization MLP earn 3.2%–4.6% more while its MAE gets worse): compatible; if revenue depends on ranking rather than level, trading MAE for ranking is reasonable.
  - Advance prediction P2 (spread compression): contradictory — there is no compression; the spread ratio of the MSE models, 0.969–1.095, is even slightly larger than mean7's 0.974. Handling: H2 judged 不支持 (not supported); the report drops the explanation "tiny spurious spreads trigger a second cycle" and replaces it with "the position of the peak hours is misjudged".
  - Preregistration gate G1 (the sum of mean7's per-day LP(pred) revenue must agree with the same-code recomputation in 00_headroom): the comparison named in the original text (oracle_lookahead_1, with SoC carry-over, starting at s0=5) differs from this diagnosis's protocol (s0=0 every day, myopic), so it cannot be verified literally. The consistency that can be verified: myopic oracle 90,669 < full-horizon oracle 93,717, myopic mean7 87,281 < carry-over mean7 89,171 (correct direction, and the gaps are of the same order as the myopic loss measured in 00_headroom), and the regret sum ≡ oracle − revenue (3,388 = 90,669 − 87,281, difference 0). The gate passes in this substitute form, recorded as such.

## IV. Logic

1. The six predictors are evaluated on the same 282 days, with the same LP and the same s0=0; only the forecast differs → regret differences come only from the forecast (evidence: scripts/06_diagnostics.py, results/06_diagnostics/diagnostics.json)
2. mean7 has the highest MAE (10.60) but the lowest regret (3,388); the other five have MAE 7.55–9.09 and regret 4,060–6,296 → the MAE ranking and the regret ranking are reversed, so the decoupling holds (evidence: results/06_diagnostics/diagnostics.json, results/06_diagnostics/audit_stats.json)
3. mean7's top 2 hours hit count is higher than all five models by 0.113–0.259 (all ≥ the advance threshold 0.1), while the bottom 2 hours hit count and Spearman ρ show no systematic difference → H1 is supported on "peak hours" and not supported on overall ranking (evidence: results/06_diagnostics/audit_stats.json, results/06_diagnostics/diagnostics.json)
4. Median spread ratio 0.969–1.095, none < 0.8 → H2 not supported (evidence: results/06_diagnostics/diagnostics.json)
5. For every one of the six predictors, |Spearman(regret, ρ)| exceeds Spearman(regret, MAE) by ≥ 0.19 (more than the V7 do-not-interpret threshold of 0.1) → H3 supported (evidence: results/06_diagnostics/audit_stats.json, results/06_diagnostics/daily.json)

## V. Scale

- This effect: ridge has 1,760 dollars more regret than mean7 (282 days, myopic); mean7's top 2 hours hit count is higher by 0.113–0.259 (out of 2)
- Known detectable effect in the same data: mean7's own myopic regret of 3,388 dollars (= distance to the myopic oracle); the mean7–oracle gap of 4,546 dollars in 00_headroom (carry-over protocol)
- Ratio: 0.52 — ridge's extra regret is 52% of mean7's existing regret

## VI. What cannot be claimed

- This mechanism cannot be extrapolated to all markets: it was measured only on this data (a single year, a single node), with a 24h LP, under the s0=0 myopic protocol.
- Cannot say "getting the ranking right always earns money": the correlation of Spearman ρ with regret is only 0.40–0.60; a large amount of regret still comes from spread magnitude and SoC carry-over.
- Cannot say the today_linear head has a higher hit rate: tf_03 was not included in this diagnosis; it is only an inference compatible with the 010 results.
- The regret numbers here (myopic, s0=0) cannot be mapped directly onto rollout revenue (carry-over, s0=5); the two protocols differ.
- Cannot say spread compression never exists under any circumstances: it was only not seen in the medians of these six predictors.
