# What our final models do

**English** | [中文](FINAL_MODELS.zh.md)

A plain-language explanation for teammates. The main points come first, details after. Sections 4 to 8 cover the models themselves: which models are blended, how the weights were found, what each model looks like, how they were trained, how the data was split. Sections 10 to 13 cover the online adjustments during evaluation, and why the two final2 packages took first place on both tracks. Sections 14 to 16 cover the scores, the key findings and the key dead ends, all with figures.

## 1. The whole thing in three sentences

1. Each day we first **forecast** the 24 hourly prices for that day.
2. Then we use **optimization** to work out "which hours to charge and which hours to discharge" for the most profit.
3. The forecast is a weighted blend of **4 small Transformers plus 1 simple average**. The scheduling is done by a mathematical programming solver, not learned by the model itself.

## 2. The zips to submit

| Track | File | Contents | Status |
|---|---|---|---|
| Lossless | `candidates/submit/lossless_final.zip` | Shipped package + the lossless track's "online hour-bias correction" | Uploaded, 84,568.74 |
| Lossy | `candidates/submit/lossy_final.zip` | Shipped package + the lossy track's "online hour-bias correction" | Uploaded, 73,604.78 |
| Lossy | `candidates/submit/lossy_final2.zip` | Same as above, plus "residual clipping" | Uploaded, 73,646.93, first on lossy (Section 11) |
| Lossless | `candidates/submit/lossless_final2.zip` | Lossless correction (with clipping) + in-run fine-tuning of the models | Uploaded, 84,967.97, first on lossless (Section 12) |

- The model files the four zips ship with are exactly the same.
- The first three differ only in which track the online correction is turned on for, and whether clipping is on (see Sections 10 and 11).
- `lossless_final2.zip` also fine-tunes the lossless models during the evaluation run (Section 12), so later in the run its weights differ from the shipped ones.
- Both tracks are now first on the leaderboard: lossless 84,967.97, lossy 73,646.93. For how we came from behind, see Section 13.
- Every zip can run both lossless and lossy.

## 3. The daily flow

The evaluation program calls our function once per day with 9 inputs, and we return 24 hours of charge/discharge amounts.

1. Check the input format.
2. Turn the inputs into numbers the models can read.
3. Each model forecasts today's 24 hourly prices on its own.
4. Take a weighted average of the forecasts with fixed weights.
5. Adjust the forecast using the errors of the last few days (online correction).
6. Hand the forecast prices to the solver and get the most profitable charge/discharge plan.
7. Check that the plan meets the battery limits, then return it.

- About 0.01 to 0.03 seconds per day.
- About 5 to 10 seconds for the full 366 days; the limit is 40 minutes.
- CPU only, about 0.5 GB of memory.

## 4. The blend: five members, two sets of weights

### 4.1 Weights

| Member | Type | Lossless weight | Lossy weight |
|---|---|---|---|
| `dfl_44` | Small Transformer, scheduling loss | 0.375 | 0.25 |
| `e5fourier_dfl` | Transformer, with hourly periodic features, pure scheduling loss | 0.5 | not used |
| `e1full_mse` | Transformer, sees 6 extra price reference lines, plain error loss | not used | 0.375 |
| `tl_spo_a0.5` | Basic Transformer, half scheduling loss and half plain error loss | not used | 0.125 |
| Day-type average | Not a neural network, a simple average | 0.125 | 0.25 |

![The blend flow on both tracks](img/en/blend.png)

- Lossless uses 3 members, lossy uses 4.
- `dfl_44` is shared by both tracks; it is the same set of model files.
- Each neural network member is trained 3 times (seeds 0, 1, 2). The 3 forecasts are averaged first, then go into the blend.
- So the zip holds 12 model files: 4 members × 3 seeds.
- How the blend works: multiply each member's 24-hour price forecast by its weight and add them up.

### 4.2 How the weights were chosen (in detail)

**In one sentence**: first try every combination of the "8 candidate members" on a 1/4 grid, then fine-tune in steps of 1/8 around the combinations that were effective; at every step, use the nested score to keep "the selection itself" from inflating the result; at the end, use the hold-out once, with a fixed rule, to choose between a few candidates.

![Weight search: the lossless ternary plot and the second look at the hold-out](img/en/blend_weights.png)

**Step 1: the candidate pool (8)**

| Code | Model used for lossless | Model used for lossy | Source |
|---|---|---|---|
| tf03 | `tf_03` | `tf_03` | Stage 1, the best Transformer with plain error loss |
| tlspo | `tl_spo_a0` | `tl_spo_a0.5` | Stage 2, the first submission |
| cbest | `dfl_44` | `dfl_44` | Best from the hyperparameter search (90c) |
| d1best | `moe4k2_dfl` | `moe4k2_dfl` | Best from mixture of experts (90d) |
| ebest | `e5fourier_dfl` | `e1full_mse` | Best from input and encoding variants (90e) |
| gbest | `rank_l3.0` | `rank_l0.3` | Best from ranking loss (90g) |
| 7-day average | Hourly average of the past 7 days | Same | Simple anchor |
| Day-type average | Section 6.5 | Same | Simple anchor |

- Each family puts only "its best one on that track's dev data" into the pool, so the two tracks' pools are not exactly the same.
- Details: `members` in `results/90r3_refine/table.json`.

**Step 2: round one, 1/4 grid (`results/90h_combo`)**

| Combination | How counted | Count |
|---|---|---|
| Two members | 28 pairs × 3 weightings (1/4, 1/2, 3/4) | 84 |
| Three members | 56 sets × 3 weightings (e.g. 1/2, 1/4, 1/4) | 168 |
| Four members | 70 sets × 1 weighting (1/4 each) | 70 |
| Five members | 56 sets × 1 weighting (1/5 each) | 56 |
| Other controls | Gating, stacking, profit-trained weights, etc. | 25 |
| Total | | 403 |

- All weights are > 0. To "not use a member", you switch to a different combination; you do not give it 0.
- For each candidate and each fold: take the weighted average of the members' forecasts, then schedule, and compute that fold's profit.

**Step 3: nested score and noise yardstick**

- Taking "the highest profit of the 403" directly as the score is biased upward: the more candidates, the more likely one of them just got lucky.
- Nested score: for fold j, look only at the other 9 folds, pick the candidate with the highest total profit, then record its profit on fold j. Sum over the 10 folds.
- That way each fold's score comes from data that "did not take part in the selection".
- Noise yardstick Y = max(100, 2 × the median profit difference between seed 0 and seed 1). In the single-model round it was 176.8 / 170.8; in both blend rounds it was 100.
- "Effective" = after adding this candidate, the nested score beats the current submission by ≥ Y.

**Step 4: round two, 1/8 fine-tuning (`results/90r3_refine`)**

- Fine-tuning only within the 118 member combinations that were "effective" in round one.
- 3,226 new points on the 1/8 grid in total (points already tried on the 1/4 grid were not recomputed).

Nested scores of the three rounds (dev data, 282 days):

| Round | What was added to the pool | Lossless nested | Lossy nested | Effective candidates (lossless / lossy) |
|---|---|---|---|---|
| Start | First submission (`tl_spo`, raw score) | 90,251 | 80,851 | |
| Single models | + 127 new single-model settings | 90,156 (−95) | 80,817 (−34) | 0 / 0 |
| Blend round one | + blends on the 1/4 grid | 90,276 (+120) | 81,168 (+350) | 10 / 160 |
| Blend round two | + 1/8 fine-tuning | 90,292 (+17) | 81,174 (+6) | 72 / 2,029 |

- "Effective" is a pairwise comparison of each candidate against the current submission, one at a time; "nested" picks from the whole pool together. The two numbers answer different questions.
- Adding 127 single models actually lowered the nested score: the more candidates, the easier it is to pick a lucky one, which then falls back on the unseen fold.
- Over the three rounds, the nested score gained +41 / +323 over the first submission. Lossy is far above the noise yardstick; lossless is within it.
- The reason lossless switched to a blend: individual blends were effective in pairwise comparison (10 and 72 of them), and on the second look at the hold-out it beat the first submission by 551 (step 6). It was not because the nested score of the whole pool clearly went up.
- The 1/8 fine-tuning added almost nothing (+17 / +6), which means profit is not sensitive to the fine details of the weights.

**Step 5: the profit surface is flat (see the ternary plot)**

The three shipped lossless members, all 21 weightings on the 1/8 grid (dev data, forecasts averaged over two seeds):

| `dfl_44` | `e5fourier_dfl` | Day-type average | Profit |
|---|---|---|---|
| **0.375** | **0.5** | **0.125** | **90,464** (shipped) |
| 0.625 | 0.25 | 0.125 | 90,461 |
| 0.25 | 0.625 | 0.125 | 90,452 |
| 0.5 | 0.375 | 0.125 | 90,452 |
| 0.125 | 0.125 | 0.75 | 89,914 (lowest) |

- The top four differ by only 12 dollars, far less than the noise yardstick of 100. The shipped weights "happening to be the highest" does not mean they are really the best.
- What really makes a difference: the day-type average gets only 1/8, and both neural network members need to be in. Giving the day-type average 3/4 loses 550.
- The 35 lossy weightings are just as flat: shipped 81,244, second 81,240, lowest 80,897.

**Step 6: the second look at the hold-out (`results/91_holdout2/holdout2.json`)**

- At most 6 entrants per track: new candidates that were effective or had the highest nested score on dev data (at most 4), the current submission, and `tf_03`.
- The rule was fixed before looking at the hold-out (`results/000_STUDY_DESIGN_PREREGISTRATION.md`, Appendix C):
  1. D = the entrant with the highest profit on dev data.
  2. For every other candidate C, take the daily paired differences "C minus D" over the 84 days, resample with 7-day blocks 2,000 times, and get a 95% interval.
  3. If any C has its whole interval > 0, switch to the one of those C with the highest hold-out profit.
  4. Otherwise, if D does worse than even `tf_03` on the hold-out, fall back to `tf_03`.
  5. Otherwise, submit D as is.

| Track | D (first on dev) | Any C with its whole interval > 0? | Result |
|---|---|---|---|
| Lossless | 3 members 0.375 / 0.5 / 0.125 | No. The closest was 0.25 / 0.625 / 0.125: +33, interval [−8, 93] | Submit D as is (step 5) |
| Lossy | 3 members `dfl_44` / `e1full_mse` / day-type average 0.375 / 0.375 / 0.25 | Yes. 4 members 0.125 / 0.25 / 0.375 / 0.25: +22, interval [2, 51] | Switch to 4 members (step 3) |

- So the last step for lossy was a decision by the hold-out between "3 members" and "4 members with `tl_spo_a0.5` added". The gap was only 22 dollars (84 days), which is small.
- The gap for replacing the current submission (the first submission) was bigger: lossless D beat the first submission by 551 (interval [33, 1,521]); the shipped lossy blend beat the first submission by 475 (point estimate).
- The report's threshold for "adopted" is an interval that excludes 0 and is ≥ 2%. None of these gaps reach 2%; even +551 is only 1.7%. Whether to switch was decided by the selection rule above, not because anything reached "adopted".
- This look took part in the decision, so the hold-out scores should be discounted (8.1).

**Intuition: why choose this way**

- Profit "jumps" with the forecast: a tiny change in the forecast can make the schedule charge in a different hour. This kind of objective is hard to optimize directly over the weights with gradients. A grid is coarse, but every point on it is a real scheduling profit.
- The more candidates, the easier it is to pick a lucky one. The nested score is the yardstick for "how much the selection inflated things". Round two tried 3,226 more points and gained only +17 / +6; adding 127 single models actually gave −95 / −34. Going finer or trying more is just picking noise.
- The surface is very flat, which means "which set of weights to pick" is not the point; "putting together members whose errors go in different directions" is the point (4.4).

### 4.3 Each member's score on its own

dev data, 282 days, cross-validation. In the dev phase each member was trained only twice, with seeds 0 and 1, and the average forecast of the two models was used for scheduling (the shipped package uses 3 seeds).

| Forecast method | Lossless profit | Share of perfect forecast | Lossy profit | Share of perfect forecast | Mean absolute error ($/MWh) |
|---|---|---|---|---|---|
| Hourly average of the past 7 days (reference line) | 89,171 | 96.33% | 79,460 | 95.37% | not computed |
| Day-type average | 89,172 | 96.33% | 80,108 | 96.14% | not computed |
| `dfl_44` | 90,252 | 97.50% | **81,071** | **97.30%** | 7.54 |
| `e5fourier_dfl` | **90,319** | **97.57%** | 80,679 | 96.83% | 13.51 |
| `e1full_mse` | 90,124 | 97.36% | 80,859 | 97.05% | **6.93** |
| `tl_spo_a0.5` | 90,156 | 97.40% | 80,877 | 97.07% | 7.16 |
| **Shipped blend** | **90,464** | **97.73%** | **81,244** | **97.51%** | |

- "Share of perfect forecast" = profit ÷ the profit with a perfect daily price forecast.
- Units are dollars, summed over 282 days.
- The blend row's weights were picked on the same data, so it is slightly optimistic.
- Every row in the table is "the average forecast of two seeds, used for scheduling". The nested score (4.2) uses a different basis: "each of the two seeds schedules on its own, and the profits are averaged", which comes out slightly lower.
- On that same basis, the shipped blend is 90,424 / 81,241 and the nested score is 90,292 / 81,174. The part added by "selection" is about 132 / 67.
- So do not compare the nested numbers directly with the members in this table. For a comparison on the same basis, see 4.2, step 4.

Three things can be seen from the table:

1. **The blend clearly helps on lossy, and only slightly on lossless.** With the same nested procedure, the three rounds together gained +41 / +323 over the first submission (4.2, step 4). Lossy is far above the noise yardstick; lossless is within it.
2. **Forecasting accurately is not the same as earning more.** `e5fourier_dfl` has the largest price error (13.51) but earns the most on lossless. `e1full_mse` has the smallest error (6.93) but is the lowest of the four on lossless.
3. **The ranking of individual members mostly cannot be told apart.** The top lossless member in the table (`e5fourier_dfl`) beats the second by only 66, less than the dev data noise yardstick (at least 100). The top lossy member (`dfl_44`) beats the second by 194, but that is computed from only two seeds. Each track has its own set of weights because the search picked separately on each track.

### 4.4 Why the blend works

- In a weighted average, the parts where members "are wrong in different directions" cancel each other out. The more differently they are wrong, the more cancels.
- The errors of the four Transformers are very similar to each other (correlation 0.82 to 0.95), so not much cancels between the neural networks.
- The day-type average's errors are the least like the neural networks' (0.54 to 0.68), and `e5fourier_dfl` is the least alike among the neural networks (0.82 to 0.87).
- The lossless blend uses exactly these two "least alike" members.
- The lossy weights give the most to `e1full_mse`, the member with the smallest price error and shape error. Lossy scheduling is more sensitive to the price level (6.0, point 3).
- These weights came out of the search; they were not set by hand from the reasoning above. The reasoning above is a look after the fact, and it agrees with the search results.
- For how the error correlations were computed, see 6.0.

## 5. Shared backbone: how the four Transformers see the data

The four neural network members use the same architecture. They differ only in size, inputs and loss (Section 6).

### 5.0 How to read the shapes

- `(B, 73, d)`: B days × 73 tokens × d numbers describing each token.
- `B`: how many days are processed at once. B = 32 in training, B = 1 in daily inference.
- `W (d, 63)`: a table that turns 63 numbers into d numbers, d × 63 cells in total, each cell a learnable parameter.
- `+ b (d)`: d constants (bias) added after the conversion.
- `(B, 4, 73, 73)`: one 73 × 73 table per day and per head. Row i, column j = the share of attention token i gives to token j; each row sums to 1.
- The architecture figure for each member is in `docs/img/`; each box is labelled with its matrix shape and parameter count.
- Figures and tables are generated by `scripts/build_model_figures.py`, which reads the shipped model files directly, so shapes and parameter counts are not copied by hand.

### 5.1 Input: each day's data is cut into 73 tokens

A token is a small piece of data, described by a list of numbers. Here, a token is mostly one hour.

| token | Count | What each token holds | Raw numbers |
|---|---|---|---|
| Context | 1 | 13 calendar + 50 price statistics | 63 |
| Today | 24 | Net load forecast for this hour today | 1 (7 for `e1full_mse`) |
| History | 48 | For each hour of the previous 2 days: "net load forecast, actual net load, actual price" | 3 |

The 63 numbers of the context token:

| Part | Numbers | Content |
|---|---|---|
| Season | 4 | Day of the year, as sin and cos, two frequencies each |
| Weekday | 7 | Day of the week, one position each |
| Holiday | 1 | Whether it is a US federal holiday |
| Weekend | 1 | Whether it is a weekend |
| 7-day hourly mean price | 24 | Mean price for each hour over the past 7 days |
| 7-day hourly volatility | 24 | Standard deviation of the price for each hour over the past 7 days |
| Yesterday's forecast error | 2 | Mean and standard deviation of yesterday's "actual net load minus forecast" |

- All numbers are standardized first: subtract the mean, divide by the standard deviation.
- The mean and standard deviation used for standardizing are computed on training data only.
- In the final version the price mean is about 32.7 $/MWh and the standard deviation about 33.1.

### 5.2 Turning raw numbers into vectors

Each token becomes a vector of length d (d is the "width", 64 or 128).

1. A linear layer projects the raw numbers to d dimensions. Each of the three token types has its own linear layer.
2. Add an "hour marker": each of the 24 hours has a learnable vector. The same hour in today and history shares the same marker.
3. Add a "day marker": one learnable vector each for today, yesterday and the day before.
4. Add a "type marker": one for today tokens, one for history tokens.
5. Only `e5fourier_dfl` has an extra step: it also adds "hour sin, cos" (see 6.2).

### 5.3 Middle: the Transformer encoder

- All 73 tokens enter the encoder together.
- Each layer has two steps:
  1. **Attention**: each token looks at all other tokens and decides whom to consult. For example, 18:00 today can look at yesterday's 18:00 price and the 7-day mean price in the context token.
  2. **Feed-forward network**: each token does one more non-linear transform on its own. The width is first expanded 2× and then shrunk back; activation function GELU.
- Attention has 4 heads, i.e. it looks for things to consult in 4 ways at once.
- LayerNorm is applied before each step (called pre-norm), which makes training more stable.
- Each step has a residual connection: output = input + the correction this step computes.
- One more LayerNorm after the last layer.
- No mask: any token can see any token.

### 5.4 Output: prices for 24 hours

- Only the final vectors of the 24 "today" tokens are used.
- Each vector goes through the same linear layer and becomes 1 number.
- This number is the standardized price. Multiply back by the standard deviation and add back the mean to get $/MWh.
- All 24 hours of the day are output at once, not guessed one hour after another.

## 6. The four Transformer members one by one

### 6.0 The core differences: how the four members differ

**In one sentence**: the four members are the same kind of Transformer (Section 5). They are not four architectures, but one backbone asked four different questions and given different tools.

The core differences fall on four axes:

| Axis | Plain words | `dfl_44` | `e5fourier_dfl` | `e1full_mse` | `tl_spo_a0.5` |
|---|---|---|---|---|---|
| What it is tested on | What standard scores it in training | Half price error, half "how much less the lossy battery earns" | Only "how much less the lossless battery earns" | Only price error | Half price error, half "how much less the lossless battery earns" |
| What it is given | What information it has | Raw data | Raw data | Raw data + 6 ready-made reference lines | Raw data |
| Sense of time | How it knows what hour it is | 24 independent hour markers | Hour markers + a smooth daily cycle (sin, cos) | 24 independent markers | 24 independent markers |
| Capacity | How big the model is, how it avoids memorizing | 70k parameters, strong weight decay | 410k parameters, dropout | 410k parameters, dropout | 410k parameters, dropout |

- The day-type average is not in the table: it has no parameters and needs no training; it is a fifth member of a completely different kind.

**Family tree: which question each member was built to answer**

```text
 stage 1: which forecaster earns the most?  (trained on price error, MSE)
   ridge, LightGBM, MLP, N-BEATS-lite, Transformer with 3 output heads
   only the Transformer that reads hour t's price from hour t's own token beat mean7
   best: tf_03  (3 layers, d 128, MSE)
      |
      +-- stage 2: lower price error did not mean more revenue
      |   so train the same architecture on the schedule's regret (SPO+)
      |     tl_spo_a0     pure SPO+
      |     tl_spo_a0.5   half MSE, half SPO+  ......................  shipped: lossy
      |
      +-- phase 090-E: hand the model what it would otherwise have to rediscover
            base tf_03     + 6 per-hour baseline channels  = e1full_mse  ...  shipped: lossy
            base tl_spo_a0 + smooth hour sin / cos         = e5fourier_dfl .. shipped: lossless

 phase 090-C: the SPO+ members still used tf_03's hyper-parameters; 96 random settings,
   including "SPO+ on the lossy battery" and "start the output layer at 0"
     winner: dfl_44  (2 layers, d 64, weight decay 0.1, lossy SPO+)  ...  shipped: both
```

**Differences you can see in the numbers**

Dev data, 282 days, the same forecasts as in 4.3. Computed by `scripts/member_diversity.py`, results stored in `docs/img/member_diversity.json`.

| Member | Price error | Mean daily level bias | SD of daily level error | Shape error | Most expensive hour hit | Cheapest hour hit |
|---|---|---|---|---|---|---|
| `dfl_44` | 7.53 | −1.51 | 13.27 | 5.11 | 68.1% | 39.4% |
| `e5fourier_dfl` | 13.50 | **−7.43** | 19.05 | 5.94 | 66.7% | 40.4% |
| `e1full_mse` | **6.91** | −1.79 | 13.49 | **4.40** | 69.5% | 40.8% |
| `tl_spo_a0.5` | 7.14 | −2.29 | 13.23 | 5.14 | 65.6% | 38.7% |
| Day-type average | 10.64 | 0.10 | 16.84 | 6.97 | 57.1% | 38.7% |

- All units are $/MWh, except hit rates.
- The price error here is computed over all 282 days pooled; 4.3 computes it per fold over ten folds and then averages, so the decimals differ slightly.
- Daily level: the mean price over the 24 hours of a day. "Mean daily level bias" = forecast daily mean minus true daily mean, averaged over 282 days. Negative = too low.
- Shape error: each day, subtract each series' own daily mean from the forecast and from the truth, compare only "which hours are how much above or below the mean", then take the mean absolute error.
- Hit: the hour forecast as most expensive (cheapest) is exactly the truly most expensive (cheapest) hour. The four neural networks differ by only 1 to 2 percentage points, about 4 to 6 days; no winner can be told apart.

Correlation of errors between members (each hour's "forecast minus truth"):

| | `dfl_44` | `e5fourier_dfl` | `e1full_mse` | `tl_spo_a0.5` | Day-type average |
|---|---|---|---|---|---|
| `dfl_44` | 1 | 0.83 | 0.92 | 0.95 | 0.66 |
| `e5fourier_dfl` | 0.83 | 1 | 0.82 | 0.87 | 0.54 |
| `e1full_mse` | 0.92 | 0.82 | 1 | 0.94 | 0.67 |
| `tl_spo_a0.5` | 0.95 | 0.87 | 0.94 | 1 | 0.68 |
| Day-type average | 0.66 | 0.54 | 0.67 | 0.68 | 1 |

Core differences read from these two tables and one extra test:

1. **`e5fourier_dfl`'s errors are mainly the whole day being too low**: on average 7.4 low per hour, while the other neural networks are only 1.5 to 2.3 low. Its shape error (5.94) is also the largest among the neural networks, but the gap to the other members (5.11 to 5.14, 4.40) is much smaller than the level bias.
2. **Getting the daily level wrong has no effect at all on the lossless battery.** Extra test: adding 7.43 to `e5fourier_dfl`'s forecast for the whole day, or replacing its daily mean with the true daily mean each day, leaves lossless revenue unchanged to the cent (90,318.55).
   - Reason: energy left at the end of the day has no value, so the best plan uses it all up. Shifting the whole day's prices up or down by one number shifts the revenue of every plan that uses up the energy by the same number, so which plan is best does not change.
   - So its large error does no harm on lossless. But this only shows "no harm"; it does not explain why it scores higher than the others; it is only 66 ahead of second place, within noise.
3. **The lossy battery is sensitive to each day's level.** The same extra test on lossy: adding 7.43 to the whole day actually loses 30 (80,649); replacing with the true daily mean each day gains 269 (80,948). The latter uses the true level known only after the fact; it is only a diagnostic and cannot be deployed.
   - Lossy deducts a 5% round-trip loss, so whether the price spread is big enough depends on the size of the prices themselves.
   - `e5fourier_dfl` is the weakest of the four on lossy, which is consistent with this.
4. **`e1full_mse` has the most accurate shape**: shape error 4.40, other neural networks 5.11 to 5.94. Given ready-made reference lines, it is best at catching "which hours are special today".
5. **The four neural networks are actually very similar** (error correlation 0.82 to 0.95). The one most different from the other members is the day-type average, a different kind (0.54 to 0.68), followed by `e5fourier_dfl`.
6. **`dfl_44` does not stand out on these metrics** (price error, shape and hit rates are all in the middle), yet on dev data it is the single member with the highest lossy revenue (two seeds). This is consistent with it being trained on the lossy battery, but it is not proof.

The extra test is computed by `scripts/member_diversity.py` as well, and the results are also stored in `docs/img/member_diversity.json`.

**Settings compared in one table**


| | `dfl_44` | `e5fourier_dfl` | `e1full_mse` | `tl_spo_a0.5` |
|---|---|---|---|---|
| Layers | 2 | 3 | 3 | 3 |
| Width d | 64 | 128 | 128 | 128 |
| Attention heads | 4 | 4 | 4 | 4 |
| Parameters | 73,473 | 411,137 | 411,265 | 410,497 |
| dropout | 0 | 0.1 | 0.1 | 0.1 |
| Learning rate | 0.001 | 0.0003 | 0.0003 | 0.0003 |
| Weight decay | 0.1 | 0.01 | 0.01 | 0.01 |
| Loss | plain error loss 50% + scheduling loss 50% | scheduling loss 100% | plain error loss 100% | plain error loss 50% + scheduling loss 50% |
| Battery assumed by the scheduling loss | lossy (efficiency 0.95) | lossless | not used | lossless |
| Special design | Output layer starts from zero | Hour sin, cos | Today tokens get 6 extra price reference lines | None |
| Lossless weight | 0.375 | 0.5 | not used | not used |
| Lossy weight | 0.25 | not used | 0.375 | 0.125 |

### 6.1 `dfl_44`: small and shallow, used on both tracks

**Why it was built (design intuition)**

- At the time, the best decision-loss members (the `tl_spo` series) reused tf_03's hyper-parameters.
- 090-C randomly sampled more than ten items together, such as model size, learning rate, regularization, loss ratio, which battery the scheduler uses, and the output layer's initial values: 96 settings in total (64 decision-loss, 32 plain error).
- Two of the options it drew are worth mentioning (both options existed already in stage 2, but the `tl_spo` series did not use them):
  - SPO+ uses the scheduler of the **lossy battery**. The lossy track is scored on the lossy battery, so training through the same battery is the most direct.
  - The output layer **starts from 0**: the training starting point equals "guess the mean price for every hour", so it starts from a reasonable forecast and then learns how far to deviate.
- The search ended with a small model: 70k parameters, 2 layers, strong weight decay.
- The common explanation is: there are only about 280 days of training data, so a small model is less likely to memorize. We did not verify this separately; switching the other three members from 3 layers to 2 layers did not make them better (Section 15).

**Core differences**

- The only member trained through the **lossy battery**'s scheduler.
- Smallest capacity; uses weight decay rather than dropout to avoid memorizing.
- Price error, shape and hit rates do not stand out (6.0), but on dev data its lossy revenue is the highest of any single member (two seeds). Its strength lies only in the one thing it is tested on.

**Architecture figure**

![dfl_44 architecture figure](img/en/arch_dfl_44.png)

**Matrix shapes and parameters**

| Step | Weight shape | Parameters | Output shape |
|---|---|---|---|
| Context projection `ctx_proj` | W (64, 63) + b (64) | 4,096 | (B, 1, 64) |
| Today projection `today_proj` | W (64, 1) + b (64) | 128 | (B, 24, 64) |
| History projection `hist_proj` | W (64, 3) + b (64) | 256 | (B, 2, 24, 64) |
| Hour marker `hour_emb` | (24, 64) | 1,536 | Added to today and history, shape unchanged |
| Day marker `day_emb` | (3, 64) | 192 | Same as above |
| Type marker `type_emb` | (2, 64) | 128 | Same as above |
| Concatenate into one sequence | None | 0 | (B, 73, 64) |
| Per layer: LayerNorm 1 | γ (64,), β (64,) | 128 | (B, 73, 64) |
| Per layer: attention Q, K, V | in_proj W (192, 64) + b (192) | 12,480 | Each (B, 73, 64), split into 4 heads (B, 4, 73, 16) |
| Per layer: attention scores | None | 0 | (B, 4, 73, 73) |
| Per layer: attention output | out_proj W (64, 64) + b (64) | 4,160 | (B, 73, 64), added back to the input |
| Per layer: LayerNorm 2 | γ (64,), β (64,) | 128 | (B, 73, 64) |
| Per layer: feed-forward linear1 + GELU | W (128, 64) + b (128) | 8,320 | (B, 73, 128) |
| Per layer: feed-forward linear2 | W (64, 128) + b (64) | 8,256 | (B, 73, 64), added back to the input |
| **Per-layer subtotal × 2 layers** | | 33,472 × 2 = 66,944 | |
| Final LayerNorm | γ (64,), β (64,) | 128 | (B, 73, 64) |
| Keep only today's 24 tokens | None | 0 | (B, 24, 64) |
| Output layer `out` | W (1, 64) + b (1,) | 65 | (B, 24), then converted back to $/MWh |
| **Total** | | **73,473** | |

**Role**

- The only member used on both tracks.
- On dev data, it is the highest single member on lossy (97.30%, two seeds); second on lossless (97.50%), only 66 behind first, within noise.

**Origin details**

- Comes from one random hyper-parameter search of 96 settings: 64 with scheduling loss, 32 with plain error loss.
- Randomly sampled items: layers, width, attention heads, feed-forward expansion factor, dropout, learning rate, weight decay, training epochs, batch size, how many days of history to read, input noise, whether the output layer starts from zero, loss ratio, which battery the scheduling loss assumes.
- It is the best setting picked by this search.
- What the name means: setting no. 44 (counting from 0) of the scheduling-loss group (dfl); the number itself has no meaning.

**Architecture**

- 2 layers, width 64, only about 70k parameters, 1/6 of the other members.
- No dropout; a larger weight decay (0.1) is used instead to avoid memorizing.
- Learning rate 0.001, more than 3 times that of the other members.
- All these numbers were drawn by the search, not hand-tuned.

**Special design: the output layer starts from zero**

- The output layer's weights and bias are all set to 0 at the start.
- So at the start of training, it forecasts "the mean price of the training data" for every hour.
- Only later does it slowly learn how much above or below the mean each hour should be.
- Design intent: let training start from a reasonable forecast rather than a random one. We did not measure this effect separately.

**Loss**

- Half plain error loss (MSE), half scheduling loss (SPO+).
- The scheduling loss assumes the **lossy battery** (efficiency 0.95).
- That is, what it learns is "how much less the lossy battery earns if scheduled by this forecast".
- This is consistent with it being the highest single member on the lossy track.

### 6.2 `e5fourier_dfl`: the workhorse of the lossless track

**Why we built it (design intuition)**

- The original hour markers are 24 unrelated vectors. "Hour 22 is a lot like hour 23" and "hour 0 comes after hour 23" are things the model has to learn from the data on its own.
- We only have about 280 days of training data. This kind of common sense is better handed to the model directly than left for it to learn.
- So we add a smooth daily cycle (sin, cos) to every hour.
- The base is the pure SPO+ `tl_spo_a0`: the whole model is trained only on "how much less the lossless battery earns".

**What makes it different**

- The only member with a built-in prior shape for "time".
- The only member that ignores the price level completely (α = 0).
- As a result, its errors are mostly the whole day being too low together (7.4 $/MWh low on average). In our tests this does no harm at all to lossless revenue, but it hurts on lossy (6.0, points 2 and 3).
- Its errors are the least like the other members' among the neural networks. That fits with it getting the largest weight in the lossless blend.

**Architecture diagram**

![e5fourier_dfl architecture diagram](img/en/arch_e5fourier_dfl.png)

**Matrix shapes and parameters**

| Step | Weight shape | Parameters | Output shape |
|---|---|---|---|
| Context projection `ctx_proj` | W (128, 63) + b (128) | 8,192 | (B, 1, 128) |
| Today projection `today_proj` | W (128, 1) + b (128) | 256 | (B, 24, 128) |
| History projection `hist_proj` | W (128, 3) + b (128) | 512 | (B, 2, 24, 128) |
| Hour marker `hour_emb` | (24, 128) | 3,072 | Added to today and history, shape unchanged |
| Day-index marker `day_emb` | (3, 128) | 384 | Same as above |
| Type marker `type_emb` | (2, 128) | 256 | Same as above |
| Hour sin, cos `fourier_proj` | Fixed table (24, 4); W (128, 4) + b (128) | 640 | (24, 128), added to today and history |
| Concatenate into one sequence | None | 0 | (B, 73, 128) |
| Per layer: LayerNorm 1 | γ (128,), β (128,) | 256 | (B, 73, 128) |
| Per layer: attention Q, K, V | in_proj W (384, 128) + b (384) | 49,536 | Each (B, 73, 128), split into 4 heads (B, 4, 73, 32) |
| Per layer: attention scores | None | 0 | (B, 4, 73, 73) |
| Per layer: attention output | out_proj W (128, 128) + b (128) | 16,512 | (B, 73, 128), added back to the input |
| Per layer: LayerNorm 2 | γ (128,), β (128,) | 256 | (B, 73, 128) |
| Per layer: feed-forward linear1 + GELU | W (256, 128) + b (256) | 33,024 | (B, 73, 256) |
| Per layer: feed-forward linear2 | W (128, 256) + b (128) | 32,896 | (B, 73, 128), added back to the input |
| **Per-layer subtotal × 3 layers** | | 132,480 × 3 = 397,440 | |
| Final LayerNorm | γ (128,), β (128,) | 256 | (B, 73, 128) |
| Keep only today's 24 tokens | None | 0 | (B, 24, 128) |
| Output layer `out` | W (1, 128) + b (1,) | 129 | (B, 24), then converted back to $/MWh |
| **Total** | | **411,137** | |

**Role**

- Largest lossless weight (0.5).
- Highest on the lossless single-member table (97.57%), but only 66 ahead of `dfl_44`, within noise.
- The lossy-track search did not pick it; on the lossy track it is the weakest of the four (96.83%).

**Origin details**

- From the "e series" experiments: take two existing models as bases, change one thing at a time, and see whether revenue improves.
- The two bases: `tl_spo_a0`, trained with the scheduling loss (the sibling of `tl_spo_a0.5`, see 6.4), and `tf_03`, trained with plain error.
- There were 8 kinds of change: e1full adds 6 price reference lines, e1lite adds only 3, e2 calendar embedding, e3 per-day normalization (RevIN), e4 merges four hours into one token, e5 hour sin, cos, and e6 and e7 are combinations.
- Each was done once on each of the two bases, 16 models in total.
- `e5fourier_dfl` = the scheduling-loss base + hour sin, cos.
- It has the highest lossless revenue of the 16 e-series models, but only 52 ahead of second place, within noise.

**Architecture**

- 3 layers, width 128, about 410k parameters.
- dropout 0.1, weight decay 0.01, learning rate 0.0003.

**Special design: hour sin, cos**

- For each hour h, compute 4 numbers: sin and cos at one and two times the base frequency (one cycle per day, one cycle per half day).
- These 4 numbers go through a linear layer, become a d-dimensional vector, and are added to every hour token of today and history.
- The original "hour marker" is 24 independent vectors; the model does not know that hour 23 and hour 0 are neighbours.
- sin, cos make neighbouring hours naturally close, and also tell the model "the daily cycle" directly.
- The original hour marker is still kept; the two are added together.

**Loss**

- 100% scheduling loss, assuming a lossless battery, with no regard at all for how accurate the price forecast is.
- Result: its price error is the largest of the four (13.51), yet its lossless revenue is as high as the best member's.
- Its errors are mostly the whole day being too low together. In our tests this has no effect at all on lossless revenue, but it does affect lossy (6.0, points 2 and 3).

### 6.3 `e1full_mse`: the workhorse of the lossy track

**Why we built it (design intuition)**

- The strongest simple forecasts are statistics like "the average of this hour over the past 7 days" and "the day-type average".
- The original model can also see this raw data, but it has to work these out itself from 48 history tokens and the context token.
- Putting 6 reference lines directly onto each hour's token means the model only has to learn "how much higher or lower than the reference line today will be".
- Before running it, we already expected this to be the input change most likely to work.
- The base is tf_03, which is trained on price error only.

**What makes it different**

- The only member that gets an "answer draft" handed to it directly.
- Trained only on price accuracy; it does not look at the schedule.
- Result: smallest price error and most accurate shape (6.0). Its hit rate is also the highest, but only 1 to 2 percentage points above the other members, so we cannot tell them apart.
- It has the largest weight in the lossy blend. The weights came from a search; this fits with "lossy scheduling is more sensitive to prices" (6.0, point 3).

**Architecture diagram**

![e1full_mse architecture diagram](img/en/arch_e1full_mse.png)

**Matrix shapes and parameters**

| Step | Weight shape | Parameters | Output shape |
|---|---|---|---|
| Context projection `ctx_proj` | W (128, 63) + b (128) | 8,192 | (B, 1, 128) |
| Today projection `today_proj` | W (128, 7) + b (128) | 1,024 | (B, 24, 128) |
| History projection `hist_proj` | W (128, 3) + b (128) | 512 | (B, 2, 24, 128) |
| Hour marker `hour_emb` | (24, 128) | 3,072 | Added to today and history, shape unchanged |
| Day-index marker `day_emb` | (3, 128) | 384 | Same as above |
| Type marker `type_emb` | (2, 128) | 256 | Same as above |
| Concatenate into one sequence | None | 0 | (B, 73, 128) |
| Per layer: LayerNorm 1 | γ (128,), β (128,) | 256 | (B, 73, 128) |
| Per layer: attention Q, K, V | in_proj W (384, 128) + b (384) | 49,536 | Each (B, 73, 128), split into 4 heads (B, 4, 73, 32) |
| Per layer: attention scores | None | 0 | (B, 4, 73, 73) |
| Per layer: attention output | out_proj W (128, 128) + b (128) | 16,512 | (B, 73, 128), added back to the input |
| Per layer: LayerNorm 2 | γ (128,), β (128,) | 256 | (B, 73, 128) |
| Per layer: feed-forward linear1 + GELU | W (256, 128) + b (256) | 33,024 | (B, 73, 256) |
| Per layer: feed-forward linear2 | W (128, 256) + b (128) | 32,896 | (B, 73, 128), added back to the input |
| **Per-layer subtotal × 3 layers** | | 132,480 × 3 = 397,440 | |
| Final LayerNorm | γ (128,), β (128,) | 256 | (B, 73, 128) |
| Keep only today's 24 tokens | None | 0 | (B, 24, 128) |
| Output layer `out` | W (1, 128) + b (1,) | 129 | (B, 24), then converted back to $/MWh |
| **Total** | | **411,265** | |

**Role**

- Largest lossy weight (0.375).
- Smallest price error (6.93).
- Not used on the lossless track.

**Origin details**

- Also from the e series (see 6.2).
- `e1full_mse` = the plain-error base `tf_03` + all 6 price reference lines (full).
- It has the highest lossy revenue of the 16 e-series models, but only 63 ahead of second place, within noise.

**Architecture**

- 3 layers, width 128, about 410k parameters.
- dropout 0.1, weight decay 0.01, learning rate 0.0003.

**Special design: 6 extra price reference lines on the today tokens**

The other members' today tokens carry only 1 number (the net load forecast). This one carries 7:

| Code | Meaning |
|---|---|
| Net load forecast | Today's net load forecast for this hour (all members have it) |
| m7 | Average price at the same hour over the past 7 days |
| s7 | Standard deviation of the price at the same hour over the past 7 days |
| med7 | Median at the same hour over the past 7 days |
| y1 | Yesterday's price at the same hour |
| fca | How much today's net load forecast is above the average forecast at the same hour over the past 7 days |
| dt | Average price at the same hour over those days of the past 7 that are the same type (weekday or weekend) |

- The other members can also see part of this information (context token, history tokens), but they have to compute it and find it themselves.
- Putting it directly on the today tokens is like handing it "a good starting point"; it only has to learn "how much higher or lower than the reference line today will be".
- It has only 768 more parameters than `tl_spo_a0.5`: the today-token linear layer goes from 1 input to 7.

**Loss**

- 100% plain error (MSE): the squared difference between the forecast and true price for each hour, averaged.
- Does not look at the schedule.
- Result: both its price error and shape error are the smallest of the four (6.0).

### 6.4 `tl_spo_a0.5`: the basic model, a small supporting part on lossy

**Why we built it (design intuition)**

- Early results in phase one showed: models trained on plain error (ridge, LightGBM, etc.) had much smaller price error than "the past-7-day average", yet lower revenue. Forecasting accurately and earning more did not line up.
- So train directly on "how much less you earn by scheduling on the forecast" (SPO+), keeping the architecture of tf_03, the best model from phase one.
- Both the literature and our own prior expectation said: a pure decision loss tends to be unstable and to memorize. So we mix in half plain error as a stabilizer; that is a0.5.
- Its pure-SPO+ sibling from the same batch, `tl_spo_a0`, later became the base of `e5fourier_dfl`.

**What makes it different**

- The basic "trained on decisions" model, trained through the lossless battery's scheduler.
- No special inputs or time design at all; the other three members can each be seen as changing one or two axes on top of it.
- Its errors are most like `dfl_44`'s (correlation 0.95), and also very like those of `e1full_mse`, which uses plain error only (0.94). The four neural networks are very alike to begin with.

**Architecture diagram**

![tl_spo_a0.5 architecture diagram](img/en/arch_tl_spo_a0.5.png)

**Matrix shapes and parameters**

| Step | Weight shape | Parameters | Output shape |
|---|---|---|---|
| Context projection `ctx_proj` | W (128, 63) + b (128) | 8,192 | (B, 1, 128) |
| Today projection `today_proj` | W (128, 1) + b (128) | 256 | (B, 24, 128) |
| History projection `hist_proj` | W (128, 3) + b (128) | 512 | (B, 2, 24, 128) |
| Hour marker `hour_emb` | (24, 128) | 3,072 | Added to today and history, shape unchanged |
| Day-index marker `day_emb` | (3, 128) | 384 | Same as above |
| Type marker `type_emb` | (2, 128) | 256 | Same as above |
| Concatenate into one sequence | None | 0 | (B, 73, 128) |
| Per layer: LayerNorm 1 | γ (128,), β (128,) | 256 | (B, 73, 128) |
| Per layer: attention Q, K, V | in_proj W (384, 128) + b (384) | 49,536 | Each (B, 73, 128), split into 4 heads (B, 4, 73, 32) |
| Per layer: attention scores | None | 0 | (B, 4, 73, 73) |
| Per layer: attention output | out_proj W (128, 128) + b (128) | 16,512 | (B, 73, 128), added back to the input |
| Per layer: LayerNorm 2 | γ (128,), β (128,) | 256 | (B, 73, 128) |
| Per layer: feed-forward linear1 + GELU | W (256, 128) + b (256) | 33,024 | (B, 73, 256) |
| Per layer: feed-forward linear2 | W (128, 256) + b (128) | 32,896 | (B, 73, 128), added back to the input |
| **Per-layer subtotal × 3 layers** | | 132,480 × 3 = 397,440 | |
| Final LayerNorm | γ (128,), β (128,) | 256 | (B, 73, 128) |
| Keep only today's 24 tokens | None | 0 | (B, 24, 128) |
| Output layer `out` | W (1, 128) + b (1,) | 129 | (B, 24), then converted back to $/MWh |
| **Total** | | **410,497** | |

**Role**

- Lossy track only, smallest weight (0.125).

**Origin details**

- From the project's early scheduling-loss experiments: same architecture, only the mixing ratio α between the two losses changed.
- Name: tl is today_linear (the name of the output head, see 5.4), spo is the scheduling loss, a0.5 is α = 0.5, half of each loss.
- Its α = 0 sibling from the same batch, `tl_spo_a0`, later became the base of `e5fourier_dfl`.

**Architecture**

- 3 layers, width 128, about 410k parameters.
- dropout 0.1, weight decay 0.01, learning rate 0.0003.
- No special design at all; it is just the backbone from Section 5.

**Loss**

- Half plain error, half scheduling loss.
- The scheduling loss assumes a **lossless battery**.
- Note: although it is used on the lossy track, it was trained assuming a lossless battery.

**Note**

- It has the same size and the same hyperparameters as `e1full_mse`, but differs in two places: input and loss. So the score gap between the two cannot be pinned on either one.

### 6.5 Day-type average: the anchor that is not a neural network

**Why we built it (design intuition)**

- Electricity prices have a strong weekly pattern: weekdays and weekends differ a lot.
- The simplest forecast, one that cannot overfit, is to average days of the same type.
- Put it in the blend as an anchor: when a neural network's guess is way off on some day, it pulls the forecast back into a common-sense range.

**What makes it different**

- No parameters, no training, does not change with the training data.
- Its errors are the least like the neural networks' (correlation 0.54 to 0.68). That fits with it being in the blends on both tracks.

**Architecture diagram**

![Day-type average](img/en/daytype.png)


- If today is a weekday, take the "weekday" days among the past 7 days and average the price at each hour.
- If today is a weekend day, take the average of the "weekend" days among the past 7 days.
- The past 7 days always contain exactly 5 weekdays and 2 weekend days.
- No parameters, no training, nothing to go wrong.
- On its own, lossless is the same as "average of all past 7 days" (96.33%), and lossy is 648 dollars higher.
- Its role in the blend: stability. When a neural network's guess is way off on some day, it pulls the forecast back in a reasonable direction.
- Lossless gives it 0.125, lossy gives it 0.25.

## 7. Two losses: plain error and scheduling loss (SPO+)

### 7.1 Plain error loss (MSE)

- Each hour: the square of (forecast price − true price).
- Averaged over 24 hours.
- Computed in normalized units.

### 7.2 Scheduling loss (SPO+)

**Training flow diagram**

![SPO+ training flow](img/en/spo_training.png)

Text version (one batch B = 32 days; `w` is the energy bought from the grid each hour, positive = charge, negative = discharge):

```text
 batch: inputs X, true prices c (B, 24)
   |
 Transformer member (weights theta)
   |
 normalized forecast (B, 24)
   |   x sigma + mu
 forecast c_hat (B, 24) $/MWh
   |
   +--------------------------+
   |                          |
   |        start SoC s0 (B,)  sampled: 0 MWh 60%, 2.5 MWh 20%, 5 MWh 20%
   |                          |
 mixed price  2 c_hat - c     |
   |                          |
 DP(2 c_hat - c, s0)       DP(c, s0)          grid DP, no gradient:
   = w_tilde (B, 24)         = w_star (B, 24)   lossless 11 states (0.5 MWh)
   |                          |                 lossy    81 states (0.0625 MWh)
   +------------+-------------+
                |
 SPO+ per day:  l = sum over 24 h of (2 c_hat - c) * (w_star - w_tilde)
                l = 0 when c_hat = c,  l >= 0
                |
 total loss = alpha * MSE(normalized) + (1 - alpha) * mean(l) / (sigma * 5 MWh)
                |
 backward:  d l / d c_hat = 2 (w_star - w_tilde),  times sigma into the network
 AdamW step (warmup + cosine, gradient clip 1.0)
```

| Member | α | Battery used by the scheduler |
|---|---|---|
| `dfl_44` | 0.5 | Lossy, 81 states |
| `e5fourier_dfl` | 0 | Lossless, 11 states |
| `tl_spo_a0.5` | 0.5 | Lossless, 11 states |
| `e1full_mse` | 1 (MSE only) | Not used |


**The problem it tries to solve**

- What we really care about is revenue, not price error.
- For example: guess every hour 10 dollars too high, and the error is large, but the lossless schedule is exactly the same, and so is the revenue.
- The other way round: the error is small, but the two most expensive hours are swapped, and revenue drops a lot.

**What it computes**

- For each day of training data:
  1. Use the true prices to build the truly optimal plan.
  2. Schedule again using a "price mixed from the forecast and the true price" (2 × forecast price − true price).
  3. Compare the revenue of the two plans under the various prices to get the loss.
- What the loss means: (an upper bound on) how much less you could earn at most by scheduling on the forecast, compared with the optimal plan.
- This upper bound is convex and has a computable gradient, so it can be used to train a neural network.

**What the gradient does (intuition)**

- Gradient = 2 × (truly optimal plan − the plan from step 2).
- If at some hour the truly optimal action is to **charge** but the model's plan does not charge: **pull down** that hour's forecast price, so it looks cheaper.
- If at some hour the truly optimal action is to **discharge** but the model's plan does not discharge: **push up** that hour's forecast price.
- Hours where the two plans agree are left alone.
- So it only pushes where it "affects the schedule".

**The scheduler during training**

- During training we cannot call an LP or MILP solver every time (too slow, and it has to run in batches on the GPU).
- Instead we use dynamic programming: cut the stored energy into a grid of states and work out the best decision backwards from the last hour.
- Lossless: grid step 0.5 MWh (0 to 5 MWh, 11 states in total).
- Lossy: grid step 0.0625 MWh (81 states in total), because charging and discharging have a 0.95 loss factor, so the grid needs to be finer.
- The starting energy of each training sample is drawn at random: 0 MWh (60%), 2.5 MWh (20%), 5 MWh (20%). These shares were set by hand, not derived from the data. In deployment the battery is emptied by the end of every day, so every day except the first (5 MWh) starts at 0. Experiment 270 retrained with "always 0" and with the deployment share (0 for 365/366, 5 MWh for 1/366): the final pipelines changed by +24 / +14 and +53 / +8 dollars on the dev data, inside the noise scale (about 110 / 100), with the two seeds pointing in opposite directions, so the original setting stays (section 16).

**Combining it with plain error**

- Total loss = α × plain error + (1 − α) × scheduling loss ÷ scale.
- Scale = price standard deviation × 5 MWh, about 165 dollars. It means the amount of money from "one trade of the full capacity at a price spread of one standard deviation", so the two losses are similar in size.
- `dfl_44`, `tl_spo_a0.5`: α = 0.5.
- `e5fourier_dfl`: α = 0, pure scheduling loss.
- `e1full_mse`: does not use the scheduling loss.

## 8. Training and validation

### 8.1 How the data is split: training, validation, hold-out, test

![How the data is split](img/en/data_split.png)

**In one sentence**: the training year is cut into 13 consecutive blocks. 10 blocks are used to choose models (taking turns as the exam), 3 blocks are locked away for the final check; after the choice is made, the recipe stays fixed and all 366 days are used to retrain; the real score comes from another, unpublished period on the leaderboard.

**How it is split**

| Use | Blocks | Days | What for |
|---|---|---|---|
| dev data | 0, 1, 2, 4, 5, 6, 8, 9, 10, 12 | 282 | choose members, hyperparameters, training epochs, blend weights |
| hold-out | 3 (3/25–4/21), 7 (7/15–8/11), 11 (11/4–12/1) | 84 | final check after choosing, looked at twice in total |
| retrain | all 13 blocks | 366 | the 12 shipped model files |
| external test | Tester leaderboard | about 367 (estimated) | the real score |

- Each block is 28 days; the last block (12/2–12/31) is 30 days.
- We also read the 7 days before the training data (the initial history) at the very start, as history for features like "average of the past 7 days".
- Code: `bess/data.py` (`BLOCK_LEN`, `HOLDOUT_BLOCKS`, `cv_folds`).

**Three kinds of validation, each answering one question**

| Validation | How | Question it answers |
|---|---|---|
| dev cross-validation (10 folds) | each fold uses 1 dev block as the exam and trains on the other 9 | Which model, which set of weights is better? |
| rolling forward (7 folds, 198 days) | train only on "earlier" dev blocks, test on the next dev block | When we can only see the past, is the advantage still there? |
| hold-out (84 days) | opened only after choosing | Does what we chose still do well on days that took no part in choosing? |

- Rolling-forward result: the shipped blend earns 3.0 / 4.4 dollars more per day than the past-7-day average (198 days total +602 / +869). Dev cross-validation gives 4.0 / 6.1 dollars more per day (nested, 282 days +1,121 / +1,714). When only the past is visible the advantage is smaller, but it is still there.
- These two numbers have different baselines: rolling forward uses the fixed shipped weights (chosen on all dev data), dev cross-validation uses the nested score. Compare only their size; do not subtract them exactly.
- Details: `results/100_TERMINAL_ROBUST_RETRAIN_CONCLUSION_AUDIT.md` point 5, `results/120_R2_FORWARD_CONCLUSION_AUDIT.md`.

**Why split it this way (intuition)**

- **Consecutive blocks, not random days.** Prices on neighbouring days are very similar. With random days, the day before and the day after an exam day would be in the training data. That is like peeking at the answers, and the score would be inflated.
- **The hold-out is spread across spring, summer and autumn.** If we only kept the end of the year, the final check would only test winter. Three separate blocks cover the seasons better.
- **Dev cross-validation trains on the "future".** For example, when testing March, the training data includes October. So we also do rolling forward, to confirm we are not relying on future information.
- **The hold-out is looked at only twice.** Each extra look makes it take part in choosing once more, and it becomes less and less like unseen data.

**The two looks at the hold-out**

- First: checking the first version (the `tl_spo` series plus the day-type average).
- Second: picking one of a few multi-member blends by a rule written down in advance (4.2, step 6). Lossless D stayed as submitted; lossy switched from 3 members to 4 members.
- So the second look took part in the final decision. The hold-out 97.5% is not a completely unused number; discount it a little.

**Stage two: retraining (on all 366 days)**

- The recipe is not changed at all; only the training data is switched to 366 days.
- Training epochs are fixed at 100, with no "stop based on the validation score" (early stopping). So retraining does not need a validation set.
- Why retrain: 84 more days, from three different seasons, so the model is less unfamiliar with similar months at test time.

**So, to be honest**

- What we validated is "this recipe", not "these 12 model files".
- The recipe's score: dev data nested cross-validation 96.35% / 96.47%, hold-out 97.5% (Section 14; the denominators differ, see the note in that section).
- The 12 model files themselves have no unseen data to be tested on locally.
- The score from replaying the full training year with them is a test on questions they have already seen. It only shows the code runs; it cannot count as a score.
- Their real exam is the Tester leaderboard. The 84,434 / 73,447 in Section 14 are the scores of **these 12 retrained model files** on unseen data.
- The price spread in the test period is only about 0.7 times that of the training data (estimated from leaderboard scores), so a test score lower than the training-data numbers does not mean the model got worse.
- The course Validator uses a different dataset according to the handout, so it also counts as an external exam. But a local check run on the training data does not count.

### 8.2 Training settings (shared by all four members)

| Item | Setting |
|---|---|
| Training data | all 366 days, one sample per day |
| Target of each sample | the actual prices for the 24 hours of that day |
| Training epochs | 100, fixed |
| Batch | 32 days |
| Optimizer | AdamW (β1 0.9, β2 0.98) |
| Learning-rate schedule | linear warm-up for the first 5% of steps, then cosine decay to 0 |
| Gradient clipping | 1.0 |
| Seeds | trained once each with 0, 1, 2; the seed sets the initial weights, the data order and the sampling of the starting charge level |
| Hardware | GPU for training, CPU for inference |

## 9. Scheduling: how prices become a charge/discharge plan

- Battery: capacity 5 MWh, at most 2.5 MWh charged or discharged per hour.
- **Lossless battery**: whatever is charged is stored. This is a linear program (LP), which can always be solved to optimality.
- **Lossy battery**: only 95% of what is charged is stored, and discharging costs an extra 5%. This needs mixed-integer programming (MILP).
- The solver is HiGHS, built into SciPy.
- Each day looks only at that day and keeps no charge for tomorrow. We tried keeping charge; it was not better (Section 15, Finding 7; Section 16).
- After solving, the battery limits are checked hour by hour; if anything fails, it raises an error instead of quietly returning all zeros.

## 10. Online hour-bias correction (only in this zip)

- The evaluation rules allow it: during an evaluation run, the model may be updated with data already revealed.
- Every morning, the evaluation program tells us yesterday's true prices.
- We record the hourly error "yesterday's forecast minus truth".
- Today's forecast subtracts 0.25 times the average error of the last 5 days.
- On the first day there is no history, so no correction.
- When a new evaluation starts (dates not consecutive), the record is cleared automatically.
- If the correction itself fails, the original forecast is used directly.

Why we chose it:

| Track | Expected gain (USD) | Probability gain > 0 | Probability of passing first place |
|---|---|---|---|
| lossless | +151 | 0.98 | 0.02 |
| lossy | +64 | 0.81 | 0.07 |

- This is a rule for "which one to upload", not proof that it works.
- On cross-validation, its difference is within the noise.

Actual test results:

| Track | Before upload | With online correction | Change | Estimated in advance |
|---|---|---|---|---|
| lossless | 84,434.28 | 84,568.74 | +134.46 | +151 |
| lossy | 73,447.50 | 73,604.78 | +157.28 | +64 |

- Both tracks are positive, and the size is the same order of magnitude as the advance estimate.
- At one point we recorded "lossless did not improve"; that came from looking at an old leaderboard, and has been corrected.
- The probabilities above were only used to rank which one to upload; do not quote them as calibrated probabilities.

## 11. `lossy_final2.zip`: the last lossy upload

**In one sentence**: the models, blend and scheduling are all the same as `lossy_final.zip`. The only difference is that the online correction gets one extra "clipping" step: each error is first clipped to within ±17.84 $/MWh, then averaged.

### 11.1 Why do it

| Item | Score |
|---|---|
| lossy shipped package | 73,447.50 |
| lossy `lossy_final.zip` (with online correction) | 73,604.78 |
| first place | 73,618.79 |
| still short by | 14.01 |
| **after upload (`lossy_final2.zip`)** | **73,646.93, 28.14 above first place** |

- Before the upload, lossy had only 1 upload left, and the best one counts.
- So 73,604.78 was already the floor, and the last upload had no downside risk. At worst it would just waste this slot.
- The question to answer: keeping the online correction exactly as it is, what extra step has the best chance of gaining 14 more dollars?

### 11.2 How it works: the clipped online correction

The original online correction (W1):

- Today's correction = 0.25 × the hourly average of "forecast minus truth" over the last 5 days.

The idea:

- Once in a while, on some day, the price in some hour shoots up far above the forecast.
- That one large error is averaged in for the next 5 days, pulling that hour's forecast up the whole time.
- But price spikes rarely come back to back. A correction held hostage by one event for 5 days may end up doing harm.
- So each error is first clipped to within ±c, then averaged. Big events still count, but their effect has a cap.

How:

- c = 17.84 $/MWh. This is the 95th percentile of the absolute out-of-fold error of the lossy blend on dev data (282 days × 24 hours).
- c is a fixed constant, written down in advance, with no parameter sweep.
- It differs from the original correction only when "some error in the last 5 days exceeds 17.84".

```text
 revealed yesterday: true prices y (24,)
   |
 residual r = p_hat - y  (24,)         p_hat = the blend's own forecast for that day
   |
 clip each hour to [-17.84, +17.84]    <- the only change from lossy_final
   |
 keep the last 5 days  (5, 24)
   |
 mean over the 5 days  (24,)
   |
 today:  p' = p_hat - 0.25 x mean      (24,)
   |
 MILP schedule
```

How often it differs:

| Data | Days that differ from the original correction |
|---|---|
| dev data (out-of-fold) | 14 / 282 days, about 5% |
| full-year replay (in-sample) | 11 / 366 days |

### 11.3 How it was chosen (method)

We wrote the preregistration first, then compared three candidates "stacked on top of the original correction". All parameters fixed, no sweeps.

| Candidate | How | Mean at test scale (vs. the original correction) |
|---|---|---|
| analog increment | blend in another 15% of an "analog-day forecast": find the 15 past days whose net-load forecast shape is most similar, and use their price shape | −83.3 |
| **clipping** | the method in this section | **+24.2** (sd 27.6) |
| analog + clipping | add both | −62.6 |
| analog blended first, then corrected (descriptive only) | blend in the analog first, then apply the online correction | −90.9 |

- Where it was compared: dev 10 folds and rolling-forward 7 folds, each run with original prices and with "prices × 0.7"; plus 5 long runs.
- "× 0.7" because the test year's price spread is about 0.7 times that of the training data.
- Each 28-day block is pooled into one value, 10 in total; then converted to the test's number of days and price-spread scale.

Four pass conditions written down in advance:

| Condition | Clipping result | Pass? |
|---|---|---|
| (a) test-scale mean > +14 | +24.2 | pass |
| (b) mean under "prices × 0.7" > 0 | +20.4 | pass |
| (c) total > 0 on blocks where the original correction helps | −8.4 | fail |
| (d) at least 6 of 10 blocks positive | 4 | fail |

- None of the three candidates passed all four.
- The rule said in advance: if no one qualifies, still package the top-ranked one, but state clearly that it is "no better than a coin flip". So clipping was packaged.

### 11.4 What to expect (honestly)

- **No better than a coin flip.** Its mean +24.2 is smaller than its own sd 27.6.
- Its benefit is concentrated in two or three large-error events; of the 10 blocks, 8 are nearly 0 under "prices × 0.7".
- If the test year has no such large-error days, the score will be almost the same as 73,604.78 and will not pass 14. Only if it does is there a chance.
- This uses test feedback to pick the last upload. The final test score cannot be treated as an unbiased estimate.

**Result**: 73,646.93, 42.15 more than `lossy_final.zip`, 28.14 more than first place, currently first on lossy. The local estimate was +24.2 (sd 27.6); the result is within range.

### 11.5 Validation

| Check | Result |
|---|---|
| With clipping turned off, is the 366-day lossy schedule the same as `lossy_final.zip`? | bit-for-bit identical |
| Daily difference between the packaged code's replay and the rolling code used for evaluation | 0.0 |
| Independent check (`scripts/96_independent_check.py`) | pass |
| Is the lossless schedule in the zip the same as the shipped package? | same |
| full-year replay (in-sample, not a score) | 108,525.27 (originally 108,455.04) |
| Longest time for a single day | 0.14 seconds |

### 11.6 Other improvement ideas we considered

Tried, not adopted:

- **Analog-day forecast stacked on the online correction**: negative (−83.3). Stacked alone on the shipped package it is positive, but used together with the online correction it gets worse on blocks where the correction helps. The two act more like substitutes than additions.
- **Raising the online correction strength from 0.25 to 0.5**: worse than 0.25 in all ten lossy comparison cells (phase 150).
- **`a15lossy` (analog only, no online correction)**: local comparisons against `lossy_final.zip` point in different directions, pooled −13.8. No evidence it is better.

Considered, not done (only ideas, not verified):

- The clipping threshold 17.84 was computed from the training data's price spread. The test year's spread is about 0.7 times, which makes the threshold relatively wider. Shrinking the threshold to the test year's scale might be closer to the original intent.
- The threshold could also be estimated from the errors already revealed in the current evaluation run, instead of a constant from the training data.
- Both would need another upload to test, but lossy has no slots left.

Details: preregistration `results/230_LOSSY_LAST_UPLOAD_PREREGISTRATION.md`, conclusion audit `results/230_LOSSY_LAST_UPLOAD_CONCLUSION_AUDIT.md`.

## 12. `lossless_final2.zip`: the last lossless upload

**In one sentence**: on top of the online correction in `lossless_final.zip`, during the evaluation run we retrain the 6 lossless models for a few steps each day on the days already revealed ("in-run fine-tuning"), and the online correction also gets the same clipping as on lossy.

### 12.1 Why we did it

| Item | Score |
|---|---|
| Lossless shipped package | 84,434.28 |
| Lossless `lossless_final.zip` (with online correction) | 84,568.74 |
| First place (before the upload) | 84,738.91 |
| Still short by | 170.17 |
| **After the upload (`lossless_final2.zip`)** | **84,967.97, 229.06 above first place** |

- The score is the best of five uploads, so 84,568.74 was already a floor. The last upload had no downside risk.
- 170 is larger than the whole effect of the online correction itself (+134). Phase 240 tried clipping, fine-tuning, and both stacked: on the pooled reading none of them came close to 170.
- The only reading big enough was in-run fine-tuning with learning rate 1e-4, **and only on long runs where "the model's training data is far from the days being tested"**. So we used it as the last shot.

### 12.2 How it works: in-run fine-tuning

- The evaluation rules allow it: during the evaluation run, the model may be updated with the data the evaluation program provides.
- Each morning, yesterday's real prices are revealed. We put "yesterday's inputs + yesterday's real prices" into a buffer of at most 100 days.
- Price-spike days (the day's maximum price is more than 3 times the median of the previous 6 days) are left out, so a single day cannot pull the model off.
- Then each of the 6 lossless models takes 3 gradient-descent steps (AdamW, learning rate 1e-4), with the same scheduling loss used in training, SPO+ (Section 7).
- To save time, each step samples only 25 random days from the buffer.
- Today's forecast uses the fine-tuned models, blended with the original weights, and then the online correction is subtracted (same as `lossless_final.zip`, plus clipping at ±23.30 $/MWh).
- When a new evaluation starts (dates not continuous), the models, optimizers and buffer are all reset to their shipped state.

### 12.3 How we chose the settings (data exploration)

We explored first, then let rules written in advance pick the settings:

- **The gain follows "how stale the model is", not the season.** On the same block, the farther the model's training data is from it, the more fine-tuning earns (0.7× price spread: +3, +31, +30, +44, +60 dollars / 28 days). On dev folds, where the model has seen the neighbouring weeks, fine-tuning is negative (−17.6 per 28 days).
- **Long runs where the model is stale** (five runs of 84 days, 0.7× price spread, 9 different blocks): +17.4 per 28 days, against a threshold of +13.1; 7 of the 9 blocks positive.
- **Does it still help after 84 days**: extending the long runs to 196 days, it is still +14.4 per 28 days after day 84, so we do not stop fine-tuning at day 84 (the stopping version only gets +5.0).
- **Time**: the course announced at most 40 minutes per evaluation run. Using the whole buffer every day takes more than 30 minutes, so we switched to sampling 25 days per step: reading +17.4, versus +18.5 with the whole buffer, almost no loss.
- **The gain is concentrated on a few days**: the gain on the first 10 days is 1.5 times the total; the other days add up to a negative.

### 12.4 What we could expect (written before the upload, honestly)

- **We cannot tell locally.** Whether the test period counts as "very stale" for our models is something we cannot measure locally.
- When the model is not stale it is negative; on the full-year replay (in-sample) it is also 194 below `lossless_final.zip`.
- Because the score takes the best upload, a negative outcome would not lose us points, so it was still worth uploading.

**Result**: 84,967.97, 399.23 above `lossless_final.zip` and 229.06 above the previous first place, currently first on lossless. The stale long run reading, converted to the test scale, is +226 (the five long runs individually +161 to +347; the reading that pools dev folds, forward folds and long runs is about −1). The test result is higher than every local average, but within the range of a single block (−210 to +770). This is consistent with "the test period is stale for the model", but it is a single result, and the upload was picked after seeing test scores, so it cannot count as validation.

### 12.5 Checks

| Check | Result |
|---|---|
| With fine-tuning and clipping both off, is the 366-day lossless schedule the same as `lossless_final.zip` | Bit-for-bit identical |
| Replaying the same zip over the full year twice, are the schedules the same | Bit-for-bit identical |
| Packaged code replay vs. the rolling code used for evaluation, day-by-day difference | 0.0 |
| After starting a new evaluation, calling the same day repeatedly, same result | Bit-for-bit identical |
| Run time for the full 366 days (local machine, 4 CPUs) | 573 seconds (24% of 40 minutes), longest single day 1.8 seconds |
| Times the time guard (stop fine-tuning once total update time exceeds about 16 minutes) fired | 0 |
| Fallbacks to the original forecast, failed updates | 0, 0 |
| Peak memory | 1.7 GB |
| Independent check (`scripts/96_independent_check.py`) | Passed |
| Full-year replay (in-sample, not a score) | 120,381.66 (`lossless_final.zip` is 120,575.44) |

### 12.6 Other improvement ideas we considered

Tried, not adopted:

- **Clipping only** (as on lossy): negative on lossless (pooled −66, all five long runs negative). What helps on lossy does not necessarily help on lossless.
- **Fine-tuning with learning rate 1e-5**: pooled +14 when stacked on the online correction, not large enough.
- **Other ways to save time**: keeping only 25 days in the buffer (+13.8), fine-tuning only every 4 days (+10.8), fine-tuning only the small models (+4.8), all worse than sampling 25 days.
- **Turning-point specialist models** (phase 260): models that only decide whether to buy, sell or stay idle each hour; stacked on top, negative at every weight.

Details: preregistration `results/250_LOSSLESS_FINETUNE_SHOT_PREREGISTRATION.md`, conclusion audits `results/250_LOSSLESS_FINETUNE_SHOT_CONCLUSION_AUDIT.md`, `results/240_LOSSLESS_LAST_UPLOAD_CONCLUSION_AUDIT.md`.

## 13. Why both final2 uploads overtook first place: what changed, and the intuition

**In one sentence**: not one of the models, blend weights or scheduler was changed. Everything both final2 uploads add is of one kind: "during the evaluation run, use the prices already revealed in the test period to make the forecast adjust to the test period". Our reading: the test is a different period, and models trained on the training data have systematic biases there; only things that learn during the evaluation run can fix them, which is why it does not show on the dev data.

![Gap to the best score of the other teams at each step, both tracks](img/en/results_overview.png)

### 13.1 What each step changed and how much it earned

| Step | What changed | Lossless | Lossy |
|---|---|---|---|
| Shipped package | Blend of Transformer members + day-type average, LP / MILP each day | 84,434.28 | 73,447.50 |
| + online hour-bias correction (`_final`) | Each day, subtract 0.25 times "the hour-by-hour average error of the last 5 days" | +134.46 | +157.28 |
| + residual clipping | Each error is clipped to within ±c before averaging (lossless c = 23.30, lossy 17.84) | Uploaded together with the next row | +42.15 (`lossy_final2`) |
| + in-run fine-tuning (lossless only) | Each day, retrain the 6 lossless models for 3 steps on the days already revealed | +399.23 (clipping + fine-tuning, `lossless_final2`) | Not done |
| **Final** | | **84,967.97, best of the other teams 84,738.91, +229.06** | **73,646.93, best of the other teams 73,618.79, +28.14** |

- Except for the last lossless step, which added clipping and fine-tuning together, each row adds just one change and everything else is the same: the same model files, the same blend weights, the same solver, the same inputs.
- On lossless, clipping and fine-tuning were uploaded together, so they cannot be separated on the test. Local readings: clipping alone on lossless is negative (−66); stacked on fine-tuning it adds +3.4 per 28 days (Section 12). So we read the +399 as coming mainly from fine-tuning, but that is inferred from local readings; it was not measured separately on the test.

### 13.2 The shared intuition: the models are from the training year, the exam is a different period

- All models have only seen the training data. The test is a different, unpublished period (about 367 days; from the scores, the price spread is only about 0.7 times the training data's; which year it is has not been announced).
- In the test period, the models will make some "same mistake every day": certain hours always guessed too high, peak hours always guessed wrong in certain situations.
- This kind of mistake barely exists on the dev data: dev data and training data are from the same year, and the models have already learned the neighbouring weeks. That is why after phase 3, every attempt to "make the model better on the training data" stayed within noise (Sections 15 and 16).
- Only things that can see the test period's data during the evaluation run can fix this kind of mistake. The course rules allow it: during the evaluation run, the model may be updated with the data the evaluation program provides. All three changes in the two final2 uploads are of this kind.

### 13.3 The intuition behind each of the three changes

**Online hour-bias correction: check yesterday's exam paper each day and fix the same mistake**

- If, in the test period, the model guesses 10 dollars too high at 18:00 every day, then the average error at 18:00 over the last 5 days is +10, and today at 18:00 it subtracts 0.25 × 10.
- It fixes the part of the error that is "the same every day", and fixes it conservatively (only 1/4), so it does not jump around because of noise on one or two days.
- Why lossy gains more (+157 vs. +134, and locally only +64 was estimated): the lossy battery only finds a charge-discharge cycle worth it when the price spread is large enough (Finding 4), so getting the price level wrong directly makes it do one cycle more or one fewer; lossless only looks at which hours are cheap and which are expensive. This is our reading; it was not verified separately.

**Residual clipping: don't let one spike hijack the next 5 days**

- Occasionally one hour on one day has a price spike, with an error of hundreds of dollars. Without clipping, that one error gets averaged into the next 5 days and keeps pulling that hour's forecast up.
- Spikes rarely come in a row, so the errors are clipped to within ±c: big events still count, but their influence is capped. The correction then only tracks "the mistakes made every day".
- It only makes a difference on days where "the last 5 days had a large error" (about 5% of days in the dev data), so the effect is small (lossy +42.15) and concentrated on a few events.
- Why it helps lossy but is negative alone on lossless: the same reason as Finding 4. Lossy is more sensitive to "one hour pulled up a notch", because that can turn a charge-discharge that was not worth it into one that is; lossless is only affected when the high-low ranking of that hour changes. This too is only a reading.

**In-run fine-tuning: not just fixing a constant, but relearning "which price to guess for which input"**

- The bias correction subtracts the same hour-by-hour constant every day, whether today is sunny, cloudy, a weekend or a weekday.
- But in the test period, the way the model errs may depend on the day's conditions: for example, the relation between net load and price has changed, or the peak hours sit in a different place under some weather. A constant cannot fix this kind of mistake.
- Fine-tuning lets the network itself learn a few more steps on the test period's data, so the correction can change with the day's inputs.
- The lossless schedule only cares about which hours are cheapest and which are most expensive (adding a constant to the whole day, or multiplying the whole day by a factor, leaves the schedule unchanged). So the only way fine-tuning can help lossless is by getting the "high-low order of the hours" more right.
- The local evidence agrees with this intuition:
  - The staler the model, the more fine-tuning earns (same block: +3, +31, +30, +44, +60 dollars / 28 days); on the dev folds, where the model is not stale, it is negative, because there is nothing new to learn and it only gets pulled off by single days.
  - The direction of the fine-tuning change and the direction of the bias correction correlate at +0.43: part of the errors they fix overlap. On dev folds the two substitute for each other (stacking them is no better than either alone); on stale long runs they add up (phase 240). We read this as "fine-tuning also fixes a part the constant cannot", but this is a reading, not measured directly.
  - The gain is concentrated on a few days: fine-tuning changes the schedule on about 70% of days, but most days go up and down and cancel out; the gain on the first 10 days is 1.5 times the total gain.
- On the test +399.23, larger than any local average (the stale long run reading converted to the test scale is +226). This is consistent with "the test period is very stale for the model", but it is a single result, not validation.

### 13.4 Why it did not show before, and why it went in later

- On the dev data none of the three changes stood out: the bias correction was +10 / −80, within noise, and did not become a candidate in phase 150; fine-tuning was negative on dev folds and was listed as a dead end in phases 150 and 180 (the dead-end table in Section 16).
- We also built a testbed that "simulates the test period": the models are trained on only some of the blocks, then run for 84 days in a row on blocks far from the training data (phases 170 and 190). Here the models are "stale", which may be closer to the test situation.
- Two readings were used when picking uploads: the "pooled reading" combines dev folds, forward folds and these long runs, one value per 28 days; the "stale long run reading" looks only at the long runs.

| Upload | Pooled reading | Stale long run reading | Actual on test | How the upload was decided |
|---|---|---|---|---|
| Lossless + bias correction (`lossless_final`) | +151 | +273 | +134.46 | Pooled reading (the upload list of phase 190) |
| Lossy + bias correction (`lossy_final`) | +64 | Not listed | +157.28 | Pooled reading (phase 190) |
| Lossy + clipping (`lossy_final2`) | +24 | Not listed | +42.15 | Pooled reading (phase 230, written in advance as "no better than a coin flip") |
| Lossless + clipping + fine-tuning (`lossless_final2`) | about −1 | +226 | +399.23 | Pooled reading said no (phase 240 ruled it not adopted); the project owner asked for a last shot, and the settings were chosen with the stale long run reading |

- The pooled reading got the direction right the first three times; the fourth time it said "no difference", and the result was +399.
- The stale long run reading got the direction right both times, but the size was once overestimated by a factor of two (bias correction +273 vs. +134) and once underestimated (fine-tuning +226 vs. +399).
- So neither reading is calibrated; they can only be used for ranking. And every time, the pick was made after seeing the earlier test scores, so it cannot count as evidence that either reading has been validated.
- What really let the last shot go in was the rule: the score is the best of five uploads. The last upload did not have to fear the case "fine-tuning gets worse when the model is not stale", which is the only reason we dared to upload something with a pooled reading of 0 that is negative on the training data.

### 13.5 What we cannot say

- We cannot say "our models are better than the other teams'": the winning margins on the two tracks are +229.06 and +28.14, only 0.27% and 0.04% of the score. The 28 dollars on lossy is smaller than any difference we can tell apart locally.
- We cannot say "in-run fine-tuning always helps": on data where the model is not stale it is negative. That it helped this time is consistent with "the test period is stale enough for the model", but it has not been proven.
- We cannot say "why" the test period differs from the training data: we only know the scores; from the scores we can infer a price spread of about 0.7×, and nothing else has been verified.
- The three "intuition" parts above are after-the-fact readings. The numbers all have sources; the explanations are mostly not verified separately.

Details: `results/150_LOSSY_GAP_CONCLUSION_AUDIT.md`, `results/190_FRAME_SHIFT_COUPLING_CONCLUSION_AUDIT.md`, `results/230_LOSSY_LAST_UPLOAD_CONCLUSION_AUDIT.md`, `results/240_LOSSLESS_LAST_UPLOAD_CONCLUSION_AUDIT.md`, `results/250_LOSSLESS_FINETUNE_SHOT_CONCLUSION_AUDIT.md`.

## 14. Results

![Revenue ladder on the dev data and the test leaderboard](img/en/results_overview.png)

**Test leaderboard** (a different, unpublished period; scores reported by teammates)

| Upload | Lossless | Lossy |
|---|---|---|
| Shipped package | 84,434.28 | 73,447.50 |
| + online hour-bias correction (Section 10) | 84,568.74 (+134.46) | 73,604.78 (+157.28) |
| + correction then clipping (Section 11, lossy only) | | **73,646.93** (+42.15) |
| + correction then clipping + in-run fine-tuning (Section 12, lossless only) | **84,967.97** (+399.23) | |
| Best score of the other teams (Earth, Wind & Wire) | 84,738.91 | 73,618.79 |
| Gap between our best upload and the best of the other teams | **+229.06** (currently first) | **+28.14** (currently first) |

**dev data** (282 days, share of "perfect foresight (the oracle)" revenue)

| Forecast method | Lossless | Lossy |
|---|---|---|
| Average of the past 7 days (starting point) | 95.15% | 94.43% |
| Best plain error loss (MSE) model `tf_03` | 95.90% | 95.70% |
| Best single member | 96.32% (`e5fourier_dfl`) | 96.25% (`dfl_44`) |
| Shipped blend, nested score | 96.35% | 96.47% |
| Perfect daily price forecast (ceiling) | 98.77% | 99.02% |
| Shipped blend on the 84-day hold-out | 97.5% | 97.5% |

- "Perfect foresight (the oracle)" = the most that can be earned when all real prices (including tomorrow's) are known in advance: dev data 93,717 / 84,146.
- The denominator in Section 4.3 is the "perfect daily price forecast", which is smaller. So for the same result, the percentages here look lower.
- The neural network rows all use "each of two seeds schedules separately, revenue averaged", the same basis as the nested score (the table in 4.3 uses a different basis, with slightly higher numbers).
- The single-member row is "the best one picked after the fact", with no deduction for the optimism of picking; the blend row has that deduction. So on lossless the two look about the same, but that does not mean the blend is useless. Compared with the first version under the same nested procedure: +41 / +323 (4.2, step 4).
- Phase 3 added 79 more candidates; the nested score became 96.41% / 96.43%, and the shipped package did not change (`results/100_TERMINAL_ROBUST_RETRAIN_CONCLUSION_AUDIT.md`).
- Almost all of our gap to the ceiling comes from price forecast error (Section 15, Finding 6).
- The test price spread is about 0.7 times the training data's, so dollar amounts on the test cannot be compared directly with the training data.
- The last two lossy uploads and the last two lossless uploads were all picked after seeing test scores; those scores are not unbiased estimates.

## 15. Key findings (experiments and intuition)

Each one comes with its source (the conclusion audits under `results/`). Numbers are from the 282 days of dev data, given as "lossless / lossy".

### Finding 1: Forecasting more accurately does not mean earning more

![Price error and revenue](img/en/finding_mae_vs_revenue.png)

- In phase one, 95 of the 98 models trained with the plain error loss forecast more accurately than "the average of the past 7 days" (error below 10.6).
- But 87 of them earned less lossless revenue than the past-7-day average.
- The shipped `e5fourier_dfl` has an error of 13.5, the largest of the four members, yet the highest lossless revenue.
- Source: `results/060_DIAGNOSTICS_CONCLUSION_AUDIT.md`; the figure data is read from `results/10_s1/` (ridge and LightGBM only have seed 0).

Intuition:

- Scheduling only cares about "which hours are cheapest, which are most expensive, and by how much".
- The plain error loss spends its effort evenly across all 24 hours, and also on "is the whole day's price too high or too low". Both of these are almost useless for lossless scheduling.
- `e5fourier_dfl` is 7.4 $/MWh too low on average over the whole day, so its error is large; but the high/low order it produces is right (Finding 4).

### Finding 2: Grade on "how much the schedule loses" instead, and the same model earns a lot more

- Same MLP, same inputs, only the loss changed from the plain error loss to the scheduling loss: +2,744 / +3,506 dollars (+3.2% / +4.6%).
- That is 17 to 23 times the noise yardstick (2× the seed spread, 158 / 154).
- This is why three of the four Transformer members use the scheduling loss (Section 7).
- Source: `results/020_S2_DFL_CONCLUSION_AUDIT.md`.

Intuition: students learn whatever the exam tests. Test price error, and the model learns to get ordinary hours right; test scheduling revenue, and the model spends its effort on the few hours that decide charging and discharging.

### Finding 3: The most valuable input is "the target day's net load forecast"

![Loss after removing one kind of information](img/en/finding_information.png)

- Three members each ran three ablations, to see how much revenue drops.
- Remove the target day's net load forecast: down 834 to 1,227.
- All information one day late: down 819 to 1,441.
- One day late, but with the target day's load forecast added back: down only −29 to 240, mostly within noise.
- Converted: of the loss from "one day late", 84% / 92% comes from the load forecast, and only 16% / 8% from prices being a day old.
- Source: `results/130_INFO_ABLATION_CONCLUSION_AUDIT.md`.

Intuition: electricity prices follow net load (correlation 0.75). The target day's load forecast directly says "which hours tomorrow will use a lot of power"; yesterday's prices only say something about yesterday.

### Finding 4: Lossless looks only at shape, lossy also looks at level

![Level test for e5fourier_dfl](img/en/finding_level.png)

- Add 7.43 (its average bias) to `e5fourier_dfl`'s forecast for the whole day: lossless revenue does not change at all, lossy drops by 30.
- Replace each day's level with the true price level (only known afterwards, just a test): lossless still unchanged, lossy up 269.
- Source: `scripts/member_diversity.py`, `docs/img/member_diversity.json`.

Intuition:

- Lossless battery: add a constant to the whole day, and "which hours are cheapest" does not change, so the schedule does not change (confirmed by measurement).
- Lossy battery: charging 1 MWh stores only 0.95, and discharging loses another 5%. A charge/discharge cycle only pays off if the price spread is big enough, and the level changes that math (for example, with negative prices, charging itself earns money).
- So the lossless track can include a member whose level is off but whose shape is right; the lossy track leans toward `e1full_mse` (4.4), whose level is also right.

### Finding 5: Blending was the only improvement in phase two that cleared the noise yardstick

- Phase two tried hyperparameters, mixture of experts, input encodings, ranking losses, CNNs, and reinforcement learning.
- Across three rounds, every "effective" candidate was a multi-member blend; not one was a single model.
- The whole pool's nested score is +41 / +323 above the first version: clear on lossy, within the noise yardstick on lossless (4.2).
- Source: `results/090_TOWARD_99_CONCLUSION_AUDIT.md`.

Intuition: single models have already been "squeezed dry" by the same data. A blend needs no new information; as long as members are wrong in different directions, averaging cancels the errors out (4.4).

### Finding 6: Almost all of the remaining gap is "price forecasts are off", not scheduling

- Even with a perfect daily price forecast, you only get 98.77% / 99.02% of perfect foresight (the figure in Section 14).
- The remaining 1.2% / 1.0% is "cross-day": the value of saving charge today for tomorrow. At most 1,151 / 825 dollars over the whole year.
- Even using tomorrow's true prices as the value of charge at midnight recovers only 32% / 34% of this piece.
- With the information available at decision time, the usable part of this piece is 0.
- Source: `results/090_TOWARD_99_CONCLUSION_AUDIT.md`, `results/100_TERMINAL_ROBUST_RETRAIN_CONCLUSION_AUDIT.md`, `results/140_CHAIN_PE_CYCLES_CONCLUSION_AUDIT.md`.

Intuition: the battery does roughly two charge/discharge cycles a day (lossless 2.00, lossy 1.75 cycles). Today already has two chances to buy low and sell high; saving charge for tomorrow means giving up one of today's cycles, which only pays off when tomorrow is sure to be more expensive, and that needs tomorrow's information.

### Finding 7: Price-spike days were already scheduled well

- On 14 high-price days (6 events), the shipped blend gets 98.9% / 98.4% of the daily maximum.
- What is really missed is the night before an event starts: for example, from 1/12 to 1/13 the whole day's price doubled, and in hindsight saving charge one day earlier would have earned 514 / 487 more.
- But if you wait until you see high prices before acting, only 74 / 53 is left. The 4 charge-saving rules that are feasible at decision time lose money in all 8 cells across both tracks (lossless −771 to −1,316, lossy −699 to −1,128).
- Source: `results/220_SPIKE_BLACK_SWAN_CONCLUSION_AUDIT.md`.

Intuition: on a spike day, even a very bad forecast knows "tonight is the most expensive". What cannot be earned is "tomorrow will spike", and that information is not in the inputs.

### Finding 8: The online hour-bias correction is invisible on the training data but helps on the test

- On the dev data: the correction at strength 0.25 gives +10 / −80, within noise.
- On the test leaderboard: lossless +134.46, lossy +157.28; adding clipping, lossy gains another +42.15.
- The direction estimated from 28-day blocks before uploading was right all three times, and the size was in the same order of magnitude (Sections 10 and 11).
- In-run fine-tuning is the same: negative on the dev folds, positive only on the stale long runs; on the test, lossless gained another +399.23 (Section 12).
- Source: `results/150_LOSSY_GAP_CONCLUSION_AUDIT.md`, `results/230_LOSSY_LAST_UPLOAD_CONCLUSION_AUDIT.md`, `results/250_LOSSLESS_FINETUNE_SHOT_CONCLUSION_AUDIT.md`.

Why it helps on the test but is invisible on the training data: we have not verified any explanation. One guess: the dev data is from the same year as the training data, so the model's bias is small; the test is a different period, where the bias may be larger. The exploration of in-run fine-tuning supports this direction: its gain tracks "how far the model's training data is from the days being tested", and its gain on the test is larger than any local average. But this is still only consistent with the guess, not a verification.

## 16. Main dead ends (tried but not adopted)

![Main dead ends](img/en/dead_ends.png)

- Each row: compared with its control, how much more (+) or less (−) it earns. Blue = lossless, orange = lossy.
- Below each row name is the control and the phase number. The conclusion audits are in `results/<number>_*_CONCLUSION_AUDIT.md`.
- The gray band is ±100 dollars. Each experiment has its own noise yardstick (100 or more); anything inside it counts as "no difference".

| Idea | Why we thought it would help | Result | Why it did not help (our reading) |
|---|---|---|---|
| Network that learns the schedule directly (030) | Skip forecasting, learn "when to charge and discharge" directly | 1,673 / 1,407 below the 7-day average | The network has to learn the solver's job on its own from 282 days. The solver already does it perfectly, so the network can only be worse |
| Diffusion model generating many scenarios (040) | Give a whole distribution instead of one forecast | 2,072 / 1,539 below the 7-day average | Revenue is linear in the schedule, so a risk-neutral scheduler only uses the "mean forecast". The rest of the distribution is unused |
| Fourier extrapolation as a forecaster (160) | Prices have daily and weekly cycles, so extrapolating them is a forecast | 3,864 / 4,156 below the shipped package | A 7-day window holds only one weekly cycle, so extrapolation drifts; the members already use the same day of last week |
| Scheduling 48 hours directly (050) | Take tomorrow into account too, save charge more cleverly | 446 / 472 below the same architecture at 24 hours | Tomorrow's forecast is less accurate, and its errors leak back into today's decisions; the cross-day room is only 1.2% to begin with |
| Saving charge for tomorrow (220) | Save more charge the night before a peak | 4 rules, even the best is 771 / 699 lower | Only useful if you already know tomorrow will spike (Finding 7) |
| Robust scheduling (100) | Be more conservative when forecasts are off, to avoid big losses | Even the mildest setting is 307 / 530 lower | Not one of the 282 days lost money; being conservative just earns less spread every day |
| Doing less when confidence is low (110) | Shrink the position on days we are unsure about | 8,250 to 20,002 lower | Shrinking the position multiplies revenue by a number below 1; the confidence signal is also not correlated with that day's loss |
| Low-pass cut of the load curve (200) | Remove noise, keep only the shape | 722 / 236 lower | The 0.8% of variance that was cut held price information the models used |
| Changing the positional encoding (140) | Help the model understand time better | `dfl_44` with rotary encoding is 165 / 91 lower | The existing 24 hour markers are already enough |
| Three-layer members cut to two or one layer (210) | Little data, so a smaller model memorizes less | 57 / 45 and 126 / 80 lower | Two layers: no difference; one layer: slightly worse; depth is not the bottleneck |
| SPO+ training start energy set to the deployment distribution (270) | 60/20/20 was set by hand; in deployment almost every day starts at 0, so training should match | Always 0: 24 / 14 higher; deployment share: 53 / 8 higher; all within noise | The two seeds point in opposite directions and the days that start at 5 MWh do not change either; only the best schedule of some SPO+ samples changes, an effect about as large as a new seed |
| Adversarial training FGSM (190A) | Make the model more robust to input noise | 945 / 205 lower | The inputs are published forecasts, not malicious perturbations; guarding against the worst case cost everyday accuracy |
| GAN generating fake data (190A) | Too little data, so make more days | 25% fake data is 254 / 87 lower | The fake days "look like an average day, not diverse enough"; mixing them in pulls training toward the average |
| Spike scarcity channel (220) | Help the model recognize high-price days | 260 / 119 lower | High-price days were already scheduled above 98%, so there was little to add |
| Online correction at strength 0.5 (150) | Correct more, track faster | 321 / 318 lower | Too sensitive; it treats a day or two of noise as a trend |
| Fine-tuning the model during evaluation (150) | Learn while being tested | lr 1e-4 is 294 / 47 lower | On the training data the model is not stale, so there is little to learn, and fine-tuning just gets pulled off course by single days. **Later overturned**: positive on the stale long runs; as the final lossless upload, stacked on the online correction, it gained +399.23 on the test (Section 12) |
| Different forecasts for buying and selling (190) | Use the most accurate member for buy points and for sell points separately | The best pairing is 703 / 641 lower | Nested selection picked the original blend in all 10 folds |
| Others: CNN, mixture of experts, ranking loss, reinforcement learning (090), different output heads (100), other positional encodings (140) | Change the architecture or the loss | All within noise or worse | Single models have already been squeezed dry by the same data (Finding 5) |
| Preprocessing that compresses the price distribution (100) | asinh and trimming so extreme prices do not dominate training | MSE models 450 to 1,542 lower | Extreme prices are exactly the hours scheduling cares about most |

- "Our reading" is an after-the-fact explanation. The numbers are verified; the explanations mostly have not been verified separately.
- One more direction: forcing one extra charge/discharge cycle per day. Every extra cycle loses money (140).

## 17. Small glossary

| Term | Plain English |
|---|---|
| Transformer | A kind of neural network that lets each hour "look at" information from the other hours |
| token | A small piece of data the model handles at a time; here it is mostly one hour per piece |
| attention | Each token decides which other tokens to look at, and how much |
| number of layers | How many rounds of attention plus feed-forward network are repeated |
| width | How many numbers are used to describe each token |
| dropout | Randomly switching off some neurons during training, to prevent memorizing |
| weight decay | Pulling the weights a little toward 0 during training, to prevent memorizing |
| seed | The random starting point; different seeds train slightly different models |
| standardization | Subtract the mean and divide by the standard deviation, so different numbers have similar sizes |
| MSE | Plain error loss: the average of the squared difference between forecast and truth |
| SPO+ | Scheduling loss: an upper bound on how much less you earn by scheduling with the forecast |
| LP / MILP | Linear programming / mixed-integer programming, mathematical tools for finding the optimal solution |
| cross-validation | Take turns using one part of the data as the exam and the rest as teaching material |
| nested cross-validation | Also take turns for the "which model to pick" step, so the score is not inflated by the picking |
| hold-out | Data never used for tuning from start to finish, only for the final check |
