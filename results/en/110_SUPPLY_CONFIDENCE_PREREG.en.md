# Preregistration for 110_SUPPLY_CONFIDENCE

> English translation. The Chinese original [`../110_SUPPLY_CONFIDENCE_PREREGISTRATION.md`](../110_SUPPLY_CONFIDENCE_PREREGISTRATION.md) is the record; if the two differ, the Chinese original governs.

Written: 2026-12-08 02:03 (+0800). **This file was completed and committed before running any computation that produces a conclusion.**

## Question and why ask it
100 stopped at nested dev 96.41% / 96.43%, and the submission was not switched. The user's four questions of 2026-12-08:
(1) is the instructor's data copied from real public data; (2) how is the actual electricity price determined by load, and can that be used for improvement; (3) how much does a given amount of consumption move the price — use the supply-and-demand (merit order) view to help forecasting;
(4) is forecast confidence used (scale up when confidence is high, be conservative when it is low). The user also asked to "look all of it up, try it, and try combining it with everything we had".
This registration answers: E the sensitivity of price to net load (descriptive); M a "supply curve (merit order)" price forecast fitted each day on the revealed 7 days, its value alone and blended into the incumbent;
N the supply-curve forecast as a today channel of the neural backbones; C whether confidence signals available at decision time can predict "days that lose money / have large regret", and wrapper layers that adjust the blend or the position according to confidence;
the R2 round "combine with all members" uses greedy ensemble selection inside the nesting (Caruana).

**Data provenance check (descriptive, not a method)**: before writing this file we compared against CAISO public data (used only to identify the source): the 24 hourly prices of 2024-01-01 are identical to the LMP of TH_SP15_GEN-APND in the OASIS day-ahead market; the net load forecast = the Net demand forecast on CAISO Today's Outlook, and the actual net load = the average of that page's 5-minute Net demand over the HE interval (:05–:00), identical on 2024-01-01. The full-year comparison is downloading in the background; the result goes into the audit.
**External data rule** (course PDF: fit only on the training data the instructor provides): the downloaded CAISO files stay only in a local scratch area, do not go into git, and do not enter any training / tuning / model selection / evaluation; no data outside 2024 is downloaded. Only domain knowledge of "how the market clears" (the price is set by the marginal unit, monotone and convex in net load) is used to design the model structure.

**Numbers already seen before writing this file (listed honestly)**: full-year correlation of price ~ net load forecast in the training data 0.752; median price curve in 4 GW bins (−10 GW −45.5 → 38 GW 124 $/MWh); within-day demeaned slope by month 1.84–4.08 $/MWh/GW (full year 2.60, months 7–9 R² 0.30–0.36, other months 0.71–0.96);
"isotonic fit on the past 7 days' 168 points of (net load forecast, price), applied to today's net load forecast" full-year MAE 7.75, mean7 10.42, the two at 50/50 8.40 (full year 359 days, not CV, not revenue). No revenue number has been seen.

## Data and construction (fixed in advance)
- Data, the 13 blocks of 28 days, dev 10 folds, hold-out {3,7,11} are the same as in 000; **the hold-out is no longer used** (already looked at twice). Incumbent = the 090 submission blend (lossless r3h3 cbest+ebest+daytype 0.375/0.5/0.125; lossy r3h4 tlspo+cbest+ebest+daytype 0.125/0.25/0.375/0.25; /ens 90,464 / 81,244).
- Scoring carries over from 100 (the definitions in scripts/100_nested_score.py, copied to scripts/110_nested_score.py): old pool = 090 OLD_EXPS + the six experiments of 100; Y_round = max(100, 2× median of |seed0−seed1|, counting only those with two seeds); 有效 (effective) = nested({incumbent, candidate}) − incumbent raw ≥ Y_round. Single-model classes (M members, N variants) are additionally read "relative to their own baseline": M relative to mean7, N relative to its own backbone.
- Switch the submission = (i) effective and (ii) /ens relative to the incumbent on the forward-chaining folds (the 7 folds of 100) ≥ 0 and (iii) daily CPU ≤ 30 s.
- **E descriptive** (no candidates): binned price curve, within-day slope by month and by net-load segment, the battery's own price impact (2.5 MW × slope).
- **M supply-curve members** (CPU, no training, each day using only that day's nine legal inputs): x = past_net_load_forecasts (24×7=168 points; forecasts rather than actual net load, because the model is applied to today's forecast), y = past_realized_da_prices.
  fit ∈ {iso: weighted PAVA, monotone increasing, endpoint values outside the range; pwl: monotone piecewise-linear with knots at the 0/25/50/75/100 percentiles of x (every segment slope ≥ 0, NNLS), extrapolated linearly along the end-segment slope outside the range};
  hres ∈ {0, 1} (1 = add the 7-day per-hour mean residual); w ∈ {uniform, recency-weighted with half-life 2 days}. 8 members in total, named sc_{iso|pwl}[_h][_r2]. Scheduling as for the incumbent (lossless LP, lossy exact MILP).
- **MB blended into the incumbent** (CPU, R1): MB1 two-way (1−a)·incumbent + a·M, a ∈ {0.125, 0.25, 0.375, 0.5}, 8 M × 4 = 32; MB2 replaces the daytype anchor in the incumbent with M (same weight), 8 of them.
- **N neural backbones with a supply-curve channel** (GPU, R1): add a today channel "sc" (= sc_iso, uniform weights, no hres; fixed in advance, not chosen by looking at M's results), normalized with the price's (x−price_mean)/price_std, RevIN class same as the other price channels (1).
  Backbones dfl_44, e5fourier_dfl, e1full_mse, tl_spo_a0.5 (the incumbent's four neural members), all other settings unchanged; 2 seeds 10 folds; named <backbone>__sc. Then N-swap: swap the members in the incumbent blend for the corresponding __sc versions (same weight; only in the R2 round — if effective relative to the backbone, or regardless? → always done, since all 4 are incumbent members).
- **C confidence** (CPU, R1): C0 diagnostic (not a candidate): on the dev rollout of the incumbent /ens, compute per-day signals
  s1 = mean per-hour standard deviation of the forecasts of the incumbent blend's members; s2 = mean absolute difference between the seed0 and seed1 forecasts of the incumbent blend; s4 = mean distance (GW) by which today's net load forecast falls outside the range of the past 168 points; s5 = mean absolute difference between the incumbent and sc_iso forecasts.
  Targets: regret = that day's perfect-foresight LP/MILP revenue from the same starting SoC − actual revenue; losing day = actual revenue < 0. Statistics: Spearman ρ(signal, regret), AUC(signal → losing day). A signal is "有資訊 (informative)" = ρ ≥ 0.2 and AUC ≥ 0.6 for both batteries.
  C1 confidence-gated anchor blend: on days where the signal ≥ the 67th percentile of the training folds (the other 9 folds), use (1−a)·incumbent + a·daytype, a ∈ {0.25, 0.5}, signals s1/s2/s4/s5 → 8;
  C1b supply-curve confidence: on days with s4 = 0 (no extrapolation today), use (1−a)·incumbent + a·sc_iso, a ∈ {0.25, 0.5} → 2;
  C2 position scaling (the direct version of "be conservative when confidence is low"): on days where the signal ≥ the 67th percentile, multiply the LP/MILP schedule by c ∈ {0.5, 0.75} and then project, signals s1/s5 → 4.
  C3 (descriptive) "leverage up when confidence is high": report the fraction of hours where the incumbent schedule sits at the |p| = 2.5 limit and the fraction of days with a full charge-discharge cycle (linear revenue + a limit → the expected optimum already hugs the limit).
  **Regardless of the C0 result, C1 / C1b / C2 are all run and scored** (the user asked to try them; C0 only decides how to interpret them).
- **R2 round "combine with all members"**: Caruana greedy ensemble selection (with replacement, 8 steps, weights in multiples of 1/8, starting from the empty set), member pool S = {tlspo, cbest, ebest, tf03, mean7, daytype, 8 M, 4 N(__sc), the 3 R2 augmented members of 100};
  **nested execution**: each outer fold selects weights using the dev rollout revenue of the other 9 folds and is scored on that fold, so the 10-fold total is itself a nested score (named 110_combo/caruana). Also run a restricted version caruana_noR2 (pool without the R2 augmented members). The C wrapper layers that are effective in R1 are then applied on top of caruana (if any). Deployed weights = one Caruana run on all 10 folds.
- Stopping: at most 2 rounds (R1: M, MB, N, C; R2: N-swap, Caruana, C on best), 24 hours from the commit.

## Readouts (fixed in advance)
- Main readouts: 10-fold dev total revenue (seed-mean and /ens), nested paired gain (relative to the incumbent), % of dev oracle (93,717 / 84,146); nested paired gain of M relative to mean7 and of N relative to the backbone; forward-chaining /ens relative to the incumbent.
- C0: for each signal × battery, Spearman ρ, AUC, and the mean regret / losing-day fraction on the top 1/3 of days by signal.
- Minimum gain relative to mean7 under the A5 price-level stress (×0.7 / ×1.5 / +20 / +50): reported for candidates that would switch the submission (descriptive, not a gate).
- Noise ruler: Y_round; sd and main-group sd of the per-fold differences (postflight shape).

## Ruler validation (seven checks)
**V1 Dimensions**: all readouts are dollar revenue on the same 282 dev days, with the same scheduler and the same settlement prices; C0's regret is also in dollars (that day's perfect-foresight revenue − actual revenue); ρ / AUC are rank statistics and are not compared in size with dollars. E's slope is in $/MWh per GW, descriptive only.
**V2 Null not degenerate**: the incumbent's per-fold revenue sd is about 1,900; the per-fold candidate−incumbent differences have an sd of 20–60 (090 R3, 100); the median of |seed0−seed1| is 19–45 → Y_round lands at the floor of 100, not constant. M members are deterministic (both seeds identical) and do not enter the median for Y (only those with two different seeds count).
**V3 Null shape**: in 100 the largest adjacent gap / main-group sd of the per-fold differences is below the critical value for n=10, unimodal; the denominator (dev oracle) is fixed. Recompute with postflight shape after the run.
**V4 Reachability**: Y_round=100 was already reached in 090 by multi-way blends (+172 / +390); the +1,080 / +1,391 from mean7 → tl_spo shows that the threshold for M relative to mean7 is reachable. C0's ρ ≥ 0.2 at n=282 has a two-sided p ≈ 0.0007, reachable.
**V5 Comparability**: all candidates and the incumbent use the same OOF forecasts, the same fold split, the same rollout (28 consecutive days, starting fully charged) and the same settlement prices; the wrapper layers' a=0 / c=1 controls must reproduce the incumbent /ens table to $0.01; the mean7 control reproduces the mean7 of the headroom table.
**V6 Composite score**: not applicable (a single dollar total revenue).
**V7 Scale contrast**: known detectable effects: tl_spo relative to mean7 +1,080 / +1,391; multi-way blend relative to tl_spo +172 / +390; Exp22's spread threshold m=1 −168 / −369. A candidate gain < Y_round is judged 幅度不足 (insufficient magnitude).

## Gates and criteria (if a control fails, the run is void, stop early and do not look at the main result)
- G0 controls: the 10-fold revenue of MB a=0 and C a=0 / c=1 differs from the incumbent /ens table by ≤ $0.01; the mean7 control in the M table differs from the mean7 of the headroom table by ≤ $0.01; N's backbone control is not retrained (the saved table is used). Fail → that sub-experiment is void.
- G1 all schedules feasible; G2 oracle ≥ every candidate; G3 M members use only the nine legal inputs (the code takes the obs dictionary as its only input; unit test: change that day's true prices and M's forecast does not change).
- G4 nesting of Caruana: the days used when selecting weights for each outer fold do not include that fold (assert).
- G5 external data: no script reads the CAISO files in the scratch area (grep check).
- Criteria: effective = nested paired gain ≥ Y_round; switch the submission = effective and forward-chaining /ens gain ≥ 0 and daily CPU ≤ 30 s.

## Background consistency (whom this prediction must agree with)
results/100_TERMINAL_ROBUST_RETRAIN_CONCLUSION_AUDIT.md: 相容 (compatible); the incumbent, Y_round and the definition of the old pool carry over directly; starting point 96.41% / 96.43%.
results/080_QUANT_COMBO_CONCLUSION_AUDIT.md: compatible; the Q3 spread threshold (m = k·recent MAE, trade less when confidence is low) was harmful for both batteries, and Q5 volatility switching did not help; C1 / C2 are expected to reproduce "confidence wrapper layers do not help"; if C is effective, the difference from Q3 / Q5 must be explained (different signals: member disagreement, supply-curve extrapolation).
R1 in results/100_TERMINAL_ROBUST_RETRAIN_CONCLUSION_AUDIT.md: compatible; conformal box-robust DP was all −307 or below; C2 position scaling is a milder member of the same family and is expected to be ≤ 0 as well.
The saa_scheduler comment in bess/combo.py (090-G4): compatible; under linear revenue, optimizing the scenario average = optimizing the point forecast (certainty equivalence), so confidence can act only through "how the point forecast is formed", not through position size to add value in expectation — C2 is an empirical check of this statement.
results/90h_combo/table.json: compatible; multi-way blending is the only change that has ever been effective; MB / Caruana follow the same route with new members added.
CAISO DMM 2024 annual report (electricity prices follow natural gas prices; batteries lower evening prices): 待定 (pending); used to explain the seasonal change in slope, not as data.

## Predictions made in advance (recorded whether right or wrong)
- P1 M alone: all 8 M members are ≥ +300 relative to mean7 (both batteries), but all are ≥ 800 below the incumbent; iso and pwl differ by < Y; hres=1 is better than hres=0 (the evening premium is not something net load can explain); recency weighting within ±Y.
- P2 MB: the best 2-way blend has a ∈ {0.125, 0.25}, nested paired gain 0 to +250, effective for at most one battery; MB2 (replacing daytype) within ± Y.
- P3 N: __sc is within ±Y of its own backbone (the network already sees past net load and prices, so the local curve can be learned); of the four, at most one is effective relative to its backbone.
- P4 C0: no signal reaches "informative" (ρ ≥ 0.2 and AUC ≥ 0.6 for both batteries); the ρ of s1 / s2 with regret is in 0.1–0.35 (mostly via price volatility), AUC < 0.6.
- P5 C1 / C1b: within ± Y; C2 position scaling −200 to −2,000 (negative for both batteries).
- P6 R2 Caruana: nested total revenue relative to the incumbent in −150 to +250; at the end of this phase the nested total revenue is < 97% of oracle; the submission is switched at most once.

## What may not be said
- Cannot say "external data was used" or "the model was validated with CAISO data": external data was used only to identify the source and did not enter any computation.
- Nested dev is not the hold-out; hold-out numbers cannot be used (not looked at in this phase).
- C0's correlation is not causation; "low-confidence days have large regret" does not mean "trading less on low-confidence days earns more"; the latter is judged only from the revenue of C1 / C2.
- Cannot use MAE to talk about revenue (M's MAE of 7.75 does not mean good revenue).
- Cannot say "the supply curve is ineffective"; can only say "under a 7-day local fit and these 8 forms".
- The battery's own price impact is set to zero by the evaluator (prices are exogenous); it is not an empirical conclusion.

## Output
- results/110_supply/ (M table, E description elasticity.json), results/110_mb/ (MB table), results/110_sc/ (N's GPU run directories and configs), results/110_conf/ (C0 diagnostic.json, C1 / C1b / C2 tables), results/110_combo/ (Caruana, N-swap);
- scoring results/110_rounds.json (scripts/110_nested_score.py); forward-chaining folds results/110_forward/;
- audit results/110_SUPPLY_CONFIDENCE_CONCLUSION_AUDIT.md; report report/REPORT.md fourth phase (Exp37–).
