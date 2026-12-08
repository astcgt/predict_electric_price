# Battery scheduling project: summary of experiments (for teammates)

[中文](TEAM_SUMMARY.md) | **English**

This is the plain-language version for teammates who did not follow the experiments.
The full numbers and details are in [REPORT.en.md](REPORT.en.md).
Exp01–Exp09 were teammates' own experiments; this summary starts with Exp10 onward.
The English labels in the figures and the text below use the same descriptive names.

## The bottom line first

- **The submitted method: take a weighted average of several models' price forecasts, then let the scheduler work out charging and discharging.**
- **It earns 97.5% of the perfect-foresight revenue.** This is on the 84 days of hold-out data that were never used for tuning, and it is the same for both batteries.
- **It earns 0.5–0.7% more than "the average price of the past 7 days".** It earns about 2% more than a single Transformer forecasting model.
- **Only three things really helped.**
  - The Transformer's output layer lets "each hour of today" read out the price for its own hour directly.
  - Training directly maximizes schedule revenue instead of minimizing price error.
  - Blending models trained on different objectives with a simple average price that uses no model.
- **99% is out of reach.** Even if today's prices were guessed perfectly and each day were planned alone, the lossless battery would only reach 98.8%.
- **No other direction beat random noise.** That includes reinforcement learning, diffusion models, convolutional networks, mixture-of-experts networks, hyperparameter search, the value of energy left at midnight, cautious scheduling, retraining every day, data preprocessing, and swapping the output layer.
- **With a different year of data, the advantage may shrink.** When training only on earlier months and testing on later months, the submitted method beats the 7-day average by 1.0% / 1.6%. On ordinary cross-validation it is 1.3% / 2.1%.

![Overview](figures/team1_overview.png)

**How to read this figure:**
- Each row is one method.
- The horizontal axis is "how much more than the 7-day average", in percentage points of the perfect-foresight revenue.
- Blue dots are ordinary cross-validation, orange dots are training only on earlier months, and purple dots are the hold-out data that was never touched.
- Only the submitted method at the top has all three dots to the right of the 0 line.

## The problem and the terms

### The task
- The battery holds 5 MWh and can charge or discharge at most 2.5 MWh per hour.
- Each morning we get past prices and today's net load forecast, and must schedule when to charge and when to discharge over today's 24 hours.
- The score is the real buy-and-sell revenue over one year.
- There are two batteries: the **lossless battery** (what goes in comes out), and the **lossy battery** (charge and discharge efficiency of 95%, and it also faces negative prices).

### Three reference points for scoring
- **Perfect-foresight revenue**: the revenue of the best schedule when all true prices are known in advance. It is the upper limit, and every percentage is relative to it as 100%.
- **7-day average**: use the average price of the same hour over the past 7 days as today's forecast, then schedule. It uses no model and is our floor.
- **Same-day-type average**: average only the days in the past 7 days that are the same type as today (weekday or weekend). It also uses no model.

### The scheduler
- Given a price forecast for today's 24 hours, **linear programming** (written as LP in the figures) works out the most profitable charge and discharge plan.
- The lossy battery needs an extra switch for "is this hour charging or discharging", so it uses **mixed-integer programming**.
- Both are solved exactly, in under 0.2 seconds per day.

### How the data is split
- The 366 days of 2024 are cut into 13 blocks of about 28 days each.
- **Dev data**: 10 of the blocks, 282 days in total. Each time one block is held out for testing and the other 9 are used for training, rotating 10 times. Used to choose models.
- **Hold-out data**: the other 3 blocks, 84 days in total. Looked at only twice, for confirmation.
- **Time-ordered test**: train only on earlier blocks and test on later blocks, 198 days in total. The closest thing to "train on this year, test on next year".
- **Random noise**: the same setting with a different random seed changes revenue by roughly $100–200 in total. A gap smaller than that is judged "no difference".

### Three key design choices in the model

**Backbone: Transformer.**
- The input is cut into many tokens, and each token stands for one hour of a day.
- Each hour of the past 2 days gets one token, holding that hour's price, actual net load and net load forecast.
- Each hour of today gets one token, holding today's net load forecast for that hour.
- One more token holds date information and a summary of the past 7 days of prices.
- Default: width 128 with 3 layers.

**Output layer: hour-by-hour readout.**
- This is a teammate's original design.
- After going through the Transformer, the token for hour h of today goes through one linear layer that directly outputs the price for hour h.
- The alternatives are: first flatten the 24 tokens, then output 24 prices at once with a fully connected layer; or attach a separate decoder.
- Only the hour-by-hour readout version beat the 7-day average.

**Training objective: price error or schedule revenue.**
- **Trained on price error**: minimize the squared difference between the forecast price and the true price.
- **Trained on revenue**: feed the forecast prices into the scheduler, compute "how much less this schedule earns than the perfect schedule", and minimize that loss directly.
- Prices forecast by revenue training are often inaccurate, but the plans they produce earn more.

### Models used in the submission
| Name (as used in this text and the figures) | What it is |
|---|---|
| Transformer, trained on price error | The backbone above plus the hour-by-hour readout, trained on price error. The phase-one baseline model. |
| Transformer, trained on revenue | The same architecture, trained on revenue instead. The best single model of phase one. The lossy-battery version is half revenue, half price error. |
| Small Transformer, revenue + price error | Width 64 and 2 layers, no random dropping of neurons during training, stronger weight decay. The loss is half revenue, half price error, and training assumes 95% battery efficiency. The best result of the hyperparameter search. |
| Transformer + hour-of-day sine/cosine inputs, revenue | Each token gets the sine and cosine of "what hour of the day it is", trained on revenue. |
| Transformer + hourly reference-price inputs, price error | Each token of today gets 6 extra reference values: the mean, standard deviation and median of that hour over the past 7 days, yesterday's price for the same hour, the same-day-type average, and how far net load is from usual. Trained on price error. |

**Submitted weights:**
- Lossless battery: 0.375 small Transformer + 0.5 Transformer with hour-of-day sine/cosine inputs + 0.125 same-day-type average.
- Lossy battery: 0.125 Transformer trained on revenue + 0.25 small Transformer + 0.375 Transformer with hourly reference-price inputs + 0.25 same-day-type average.

## The six most important comparisons

### 1. The room to gain was small from the start

![Ceiling and floor](figures/fig1_headroom.png)

- The 7-day average already earns 95.1% / 94.4% of the perfect-foresight revenue.
- All models together have only about $4,500 to fight for, roughly 5%.
- Looking only at today and ignoring tomorrow loses at most 1.2%. So planning across days is not worth doing.

### 2. A more accurate forecast does not mean more revenue

![Forecast error and revenue](figures/team10_mae.png)

- Many models have a smaller average hourly error than the 7-day average, yet earn less than the 7-day average.
- Revenue depends on "whether the most expensive and cheapest few hours are scheduled right".
- A small average error does not mean the position of the peak was guessed right.

### 3. Training on revenue beats training on price error

![Two training objectives](figures/team3_loss.png)

- The same plain fully connected network (written as MLP in the figure), trained on revenue instead, earns 3–5% more.
- Its average error actually grows 2–5 times.
- The same Transformer, trained on revenue instead, earns about $370 / $320 more.
- "revenue loss A / B" in the figure are two ways to compute the revenue loss, with similar results.

### 4. Of five approaches, only "forecast then schedule" beats the floor

![Five approaches](figures/team2_families.png)

- Both approaches that forecast prices first and then hand them to the scheduler beat the 7-day average.
- Having the network output charge and discharge actions directly, and using a diffusion model to generate price scenarios, both fall below the 7-day average.
- Forecasting two days and planning 48 hours has no room to gain.

### 5. Blending several models was the only effective change in phase two

![Comparison on the hold-out data](figures/team5_holdout.png)

- A weighted average of 3–5 models earns $150–380 more than the best single model on the dev data.
- On the hold-out data, blends with all four weightings earn about 2% more than a single Transformer, and 0 is outside the confidence intervals.
- The phase-one submission lost to the 7-day average on the hold-out data. The new blend won it back.

### 6. Why 99% is out of reach

![Reachable upper bound](figures/team4_ceiling.png)

- The horizontal axis is "what share of today's forecast error is removed". 0 is now, 1 is a perfect forecast.
- Removing half the error adds only 2 percentage points.
- With a perfect forecast of today and each day planned alone, the lossless battery reaches only 98.8%. The rest needs tomorrow's prices.

## One paragraph per experiment

Format: what we asked, what we did, the result, so what.
"$X more" always means the difference in total revenue over the 282 dev days, listed as lossless / lossy.

### Phase one: five approaches

**Exp10 Ceiling and floor**
- Asked: what is the most we can earn? How much can we earn with no model?
- Result: the 7-day average earns 95%. The upper limit for planning across days is only 1%.
- So: every method must first beat the 7-day average.

**Exp11 Forecast then schedule: big architecture search**
- Did: 88 settings. Including Transformer, plain fully connected networks, N-BEATS (a network built for time series), linear regression, and gradient-boosted trees.
- Result: only the Transformer with the hour-by-hour readout beat the 7-day average.
- Result: switched to a decoder or flattened output, all fall below the 7-day average.
- So: the design of the output layer matters more than model size.

**Exp12 Why small error but low revenue**
- Did: compared how often each model hits "the 2 most expensive hours" and "the 2 cheapest hours".
- Result: the 7-day average hits the 2 most expensive hours more often than models trained on price error.
- Result: revenue tracks the hit rate much more closely than it tracks average error.
- So: the model must learn to schedule the right hours, not to push average error down.

**Exp13 Refining the Transformer**
- Did: tried 40 more settings around the best one.
- Result: all are packed into 95.4–96.0%. Training for 50 or 150 epochs makes no difference.
- So: the Transformer trained on price error is saturated.

**Exp14 Revenue training (plain fully connected network)**
- Did: the same network, trained with two revenue losses.
- Result: 3–5% more than training on price error, while the error actually grows.
- Result: the battery efficiency assumed in training must match the real battery. That alone earns the lossy battery $1,245 more.
- So: the training objective matters more than the architecture.

**Exp15 Revenue training (Transformer)**
- Did: applied the revenue loss to the Transformer with the hour-by-hour readout.
- Result: it became the best single model on the dev data, 96.3% / 96.1%.
- Result: training from scratch beats continuing from the price-error version.
- So: this was the workhorse of phase one.

**Exp16 Having the network output charge and discharge actions directly**
- Did: the network outputs 24 hours of charge and discharge amounts, which are then projected into the battery limits. Trained on actual revenue over several days.
- Result: all fall below the 7-day average, by about 1.8%.
- So: do not make a network learn what the scheduler can compute exactly.

**Exp17 Diffusion model generating price scenarios**
- Did: generated 64 possible price paths per day, then scheduled on their average or on "only the worst few".
- Result: all fall below the 7-day average.
- So: when scheduling only one day and looking only at expected revenue, the full price distribution is of no use.

**Exp18 Planning across days and online correction**
- Did: gave the energy left at midnight a value; forecast tomorrow and scheduled 48 hours; corrected bias using the prices revealed each day.
- Result: the midnight value had no effect. Forecasting tomorrow made things worse. Online correction was within noise.
- So: tomorrow's forecast error cancels the benefit of planning across days.

**Exp19 Three more refinements and model compression**
- Did: bias correction, a half-and-half blend with the 7-day average, stress tests that scale or shift all prices, and compressing the model to 8-bit integers.
- Result: the Transformer is stable against overall price changes. The half-and-half blend with the 7-day average is even more stable.
- Result: compression gave no speedup, because the time is spent in the scheduler.
- So: the submission is not compressed.

**Exp22 Quant-trading-style combinations**
- Did: 77 combinations. Including weighted forecasts, averaged schedules, a "do not trade if the price spread is too small" threshold, and switching based on recent performance.
- Result: none beat the Transformer trained on revenue on its own.
- Result: the spread threshold hurts. Learning weights hour by hour is a disaster.
- Result: the same-day-type average is a better anchor for a blend than the 7-day average.
- So: the same-day-type average was kept for later blends.

**Exp20 First look at the hold-out data**
- Did: compared the best setting of each approach on the 84 days of hold-out data.
- Result: the 7-day average is especially strong on these 84 days, and everything is within ±1.5% of it.
- Result: training on revenue beats training on price error by 1.3% / 0.3%, and 0 is outside the confidence intervals.
- Result: the diffusion model and direct action output are significantly worse.
- Result: the losses come mainly from a few price-spike days from mid-July to August.

**Exp21 First submission**
- Did: retrained on all 366 days, packaged it, and verified it in a clean environment.
- Result: under 0.13 seconds per day, and feasible from any starting charge level.
- Result: replayed revenue after packaging matches the experiment numbers to the cent.
- Note: phase two has replaced this submission.

### Phase two: pushing for 99%

**Exp23 Is 99% reachable?**
- Did: shrank the forecast error proportionally and watched how revenue changes.
- Result: even a perfect forecast gets the lossless battery only 98.8%. The lossy battery would need 96% of the error removed.
- So: the goal became "how much better than the current best".

**Exp24 Is there overfitting?**
- Did: compared rankings on the dev data versus the hold-out data, revenue on training blocks versus test blocks, and the time-ordered test.
- Result: no overfitting at the code level. The model selection process has no "picked a lucky one" bias.
- Result: with time-ordered training, the models' advantage over the 7-day average drops to less than half.
- Result: the loss on the hold-out data comes from 2–3 price-spike days where discharge was scheduled one hour off.
- So: with a different year of data, the advantage may shrink.

**Exp25 New inputs, mixture-of-experts networks, new losses**
- Did: added hourly reference prices, a date vector, hour-of-day sine/cosine inputs, a mixture-of-experts network (several sub-networks splitting the work), and a ranking loss.
- Result: only adding hourly reference prices helped training on price error, but it did not beat the revenue-trained version.
- Result: merging 4 hours into one token smooths out the peaks, costing $1,000–2,000 in revenue.
- So: the model side is saturated.

**Exp25a Random hyperparameter search**
- Did: 96 random settings.
- Result: none clearly beats the Transformer trained on revenue.
- Result: the directions that help are all "smaller, more regularization, shorter training".
- Result: the best is a small Transformer, which later went into the submission.

**Exp26 Reinforcement learning**
- Did: trained the network with reinforcement learning, to output actions directly or to output prices and then schedule.
- Result: $4,000 less than the 7-day average.
- So: 282 days of data cannot support reinforcement learning.

**Exp27 Turning the data into images for convolutional networks**
- Did: treated "day × hour" as an image for a 2D convolutional network; turned the price series into angle images; used a 1D convolutional network as a comparison.
- Result: the best convolutional network ties with the Transformer trained on price error. The image versions are the worst.
- So: convolution is not the bottleneck.

**Exp28 Combining several models**
- Did: weighted averages of groups of 2–5 out of 8 members. Also tried a gating network that sets weights automatically, stacking that learns the weights, calibration, and multi-scenario scheduling.
- Result: a fixed-weight average of 3–5 models works. $153 / $379 more.
- Result: methods that learn weights automatically do no better than fixed weights.
- So: the gain comes from "revenue-trained model + price-error-trained model + same-day-type average" complementing each other.

**Exp29 Refining and stopping**
- Did: refined the weight grid from 0.25 to 0.125.
- Result: only $17 / $6 more, within noise.
- Result: after three rounds, the score computed with the strict selection procedure is 96.35% / 96.47%.

**Exp30 Second look at the hold-out data and a new submission**
- Did: compared blends with four weightings on the hold-out data.
- Result: all earn about 2% more than a single Transformer, reaching 97.5% of perfect foresight.
- Result: when all prices are scaled or shifted, all four transformations still beat the 7-day average.
- Result: packaging caught a bug where a feature was not passed through. It passed verification only after the fix.
- So: the submission was switched to the multi-model blend.

### Phase three: the last few directions

**Exp31 Terminal value of midnight state of charge (the value of energy left at midnight)**
- Asked: would each day's plan do better if it knew "what energy kept for tomorrow is worth"?
- Result: using only information available at the time, no setting beat leaving it out.
- Result: even peeking at tomorrow's true prices recovers only one third of the room.

![Value of energy left at midnight](figures/team6_terminal.png)

- So: what holds us back is today's forecast error, not the way we plan.

**Exp32 Cautious scheduling and price-augmentation training**
- Did: when scheduling, assume prices may turn out worse than forecast and schedule on cautious prices (cautious scheduling).
- Did: during training, randomly multiply historical prices by 0.7–1.5 and add $0–50 (price augmentation).
- Result: cautious scheduling is worse in every setting, by at least $300–500 in revenue.
- Result: price augmentation is flat on the dev data.
- Result: but when all prices rise by $50 the lossy battery goes from $383 more than the 7-day average to $977 more.

![Price-change stress test](figures/team7_stress.png)

- So: price augmentation is a trade-off of "no gain normally, more stable when prices jump". Under the rule set in advance: 不採用 (do not adopt). Whether to switch is open for discussion.

**Exp33 Retraining every day during the test period**
- Did: during the test period, retrained every day or every week with the newly revealed data added.
- Result: linear regression loses $26–73 in revenue. The neural network blend loses $7–76 in revenue.
- Result: retraining the model trained on price error every day loses about $900 in revenue.
- So: seeing a few more days of new data does not improve the forecast.

**Exp34 Data preprocessing**
- Did: 13 settings. Compressing the price distribution, normalizing with the median, weighting recent data more, capping extreme prices, and clipping spikes in the input.
- Result: none beat the noise.
- Result: compressing or capping prices hurts models trained on price error, costing up to about $1,500 in revenue.
- So: spikes are where the revenue comes from, and must not be squashed.

**Exp35 Swapping the output layer**
- Did: 12 settings. Separate losses for level and shape, outputting a price range, a learnable per-hour scale and offset, and an extra forecast of "which hours are most expensive".
- Result: the best is the small Transformer with a per-hour scale and offset, $137 more, still below the noise ruler ($195).

![Overview of small changes](figures/team9_variants.png)

**Exp36 Two rounds of scoring and the time-ordered test**
- Result: of 79 candidates, none was effective in either round. Per the rule we stopped, and the submission is unchanged.
- Result: the final score computed with the strict selection procedure is 96.41% / 96.43%.
- Result: with time-ordered training, the submitted method beats the 7-day average by 1.0% / 1.6%, and beats every one of its members.

![Time-ordered test](figures/team8_forward.png)

## Table of numbers

| Method | Dev data (282 days) | Hold-out data (84 days) | Time-ordered test (198 days) |
|---|---|---|---|
| 7-day average | 95.1% / 94.4% | 97.0% / 96.8% | 95.1% / 95.0% |
| Transformer, trained on price error | 95.9% / 95.7% | 95.7% / 95.5% | 95.3% / 95.5% |
| Transformer, trained on revenue | 96.3% / 96.1% | 96.9% / 95.8% | 95.7% / 95.1% |
| Phase-one submission | 96.4% / 96.2% | 95.8% / 95.9% | not run |
| **Current submission** | **96.5% / 96.5%** | **97.5% / 97.5%** | **96.1% / 96.5%** |
| Perfect forecast of today + each day planned alone | 98.8% / 99.0% | – | – |

- Each cell is a percentage of the perfect-foresight revenue, listed as lossless / lossy.
- The 7-day average scores differently in the three tests. The three hold-out blocks just happen to be especially easy to forecast.
- When comparing methods, look at who beats the 7-day average within the same column; do not compare across columns.

## How we made sure the results can be trusted

- Before each experiment ran, we wrote down what would be compared and how it would be judged, and committed it.
- Every conclusion went through a fixed checklist: are we comparing the same kind of quantity, is the sample large enough, is it consistent with earlier results, how large is the effect, and what can we not claim.
- The hold-out data was looked at only twice. Phase three never touched it.
- Every time the code changed, the old numbers had to be reproduced first, within $0.01, before going on.

## Still unsolved

- The only way to go higher is to cut today's forecast error in half. No existing method can do that.
- Whether to switch price-augmentation training into the submission is for the team to decide.
- The advantage on the hold-out data comes mainly from a few price-spike days. Nobody knows how many such days another year will have.

## Appendix: code names in the programs

You only need this table when looking for files.

| Name in this text | Code name |
|---|---|
| 7-day average | mean7 |
| Same-day-type average | daytype |
| Transformer, trained on price error | tf_03 |
| Transformer, trained on revenue | tl_spo_a0 (lossless), tl_spo_a0.5 (lossy, half price error) |
| Small Transformer, revenue + price error | dfl_44 |
| Transformer + hour-of-day sine/cosine inputs, revenue | e5fourier_dfl |
| Transformer + hourly reference-price inputs, price error | e1full_mse |
| Hour-by-hour readout output layer | today_linear |
| Revenue loss A / B | SPO+ / PFYL |
| Lossless / lossy battery | lossless / lossy |
| Dev data / hold-out data | dev / hold-out |

- Full record: [REPORT.en.md](REPORT.en.md)
- Figures in this text: files starting with team under figures/, generated by scripts/102_team_figures.py
- Submission package: submission/
- Raw numbers for each experiment: the folder with the matching number under results/
