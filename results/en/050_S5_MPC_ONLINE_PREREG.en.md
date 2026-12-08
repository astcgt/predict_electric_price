# Preregistration for 050_S5_MPC_ONLINE

> English translation. The Chinese original [`../050_S5_MPC_ONLINE_PREREGISTRATION.md`](../050_S5_MPC_ONLINE_PREREGISTRATION.md) is the record; if the two differ, the Chinese original governs.

Written: 2026-12-07 00:34 (+0800). **This file was completed and committed before running any computation that produces a conclusion.**

## Question and why ask it
S5 = multi-day rolling planning (MPC) + online adjustment. 00_headroom shows that under perfect foresight a 48h lookahead = the full-horizon optimum, while 24h myopia loses only
1.2% (lossless dev) / 1.0% (lossy dev); on the hold-out it is even smaller (0.7% / 0.4%). So the **ceiling of multi-day forecasting is only about 1%**. Questions:
(a) with the one-parameter approximation "terminal value of midnight state of charge v ($/MWh)", how much of the myopia loss can be won back?
(b) is forecasting tomorrow's 24 hours directly (horizon=2), solving a 48h LP and executing only the first day, better than 24h?
(c) online adjustment: using the actual prices revealed each day during the evaluation period, apply an hourly bias correction to the forecast (stateless, rebuilding the previous 6 days of samples from the nine inputs),
    or a small amount of SGD fine-tuning to the model (stateful); does either improve hold-out revenue? The "active learning" the user mentioned has no labeling budget in this problem;
    its legitimate counterpart is this kind of online recalibration.

## Data and construction (fixed in advance)
Same as 000. (a) Sweep v ∈ {0, 5, 10, 15, 20, 30, 40} on the mean7 forecast (CPU); (b) scripts/50_s5_configs.py:
mlp / transformer, resid_mean7, horizon=2, horizon_used=2, losses mse and dfl:pfyl, 2 seeds each; (c) apply BiasCorrected(shrink ∈ {0.25, 0.5, 1.0}) and OnlineFineTune(lr 1e-4, steps 5) to mean7 and
the best S1/S2 models, evaluated first on the dev folds.

## Readouts (fixed in advance)
Primary readout: dev 10-fold total revenue; baselines mean7 and each model's own unadjusted version.

## Ruler validation (seven checks)
**V1**: USD revenue. **V2**: mean7 varies across folds. **V3**: same as 010.
**V4 Reachability**: the upper bound for (a)(b) = oracle_full − oracle_lookahead_1 = $1,151 (lossless dev) / $825 (lossy dev), measured in advance.
**V5**: same folds, same rollout. **V6**: not applicable.
**V7**: a gap < 2 times the seed noise ruler or < 1% is judged "無差異 (no difference)"; any gain in (a)(b) that exceeds the upper bound is a code error.

## Gates and verdict criteria
- G1: all feasible. G2: gains in (a)(b) must not exceed the myopia-loss upper bound; if they do, void and check for leakage.
- Verdict criteria: 採用 (adopt) / 不採用 (do not adopt) / no difference / 無法判定 (undecidable).

## Background consistency
- Team member README (48h rolling is not consistently better than 24h): compatible; the upper bound is only 1% to begin with.
- 00_headroom: compatible.
- Online learning literature (concept drift, test-time adaptation): compatible; the effect is expected to be small on same-year dev data and useful only on cross-year tests.

## Advance predictions (recorded whether right or wrong)
- P1: the best v's gain is 30%–70% of the myopia-loss upper bound (about $350–$800, lossless dev).
- P2: the gain of the horizon=2 forecasting model ≤ the gain of the best v (tomorrow's forecast error is large).
- P3: BiasCorrected is "no difference" for mean7 (mean7 already tracks the recent level); for learned models it gains 0–1%.
- P4: OnlineFineTune is "no difference" on dev.

## What may not be claimed
- May not extrapolate the dev online-adjustment results into "certainly useful across years".

## Outputs
results/05_s5_cheap/, results/50_s5/, ledger exp=05_s5 / 50_s5.

## Appendix A (added 2026-12-07 00:51): horizon-2 model with the today_linear backbone
Added h2_mse_tf_tl (tf_03 architecture, horizon 2, horizon_used 2, the today_linear head outputs 2 horizons per token) and the baseline h1_mse_tf_tl (same architecture, horizon 1), 2 seeds, placed in 50_s5/configs/chunk_01.json.
