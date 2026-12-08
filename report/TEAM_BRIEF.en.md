# Battery scheduling project: the one-page version (for teammates)

[中文](TEAM_BRIEF.md) | **English**

For the details of each experiment, see the long version [TEAM_SUMMARY.en.md](TEAM_SUMMARY.en.md).

## The bottom line

**Our submitted method: take a weighted average of the electricity price forecasts from several models, then use mathematical optimization to plan the charging and discharging for each hour.**

- It earns 97.5% of the "perfect-foresight revenue".
- Perfect-foresight revenue is the most money you could make if you knew today's real prices in advance.
- The 97.5% comes from 84 days of hold-out data. We never use those days when tuning models.
- We looked at these 84 days only twice in the whole project. The second look was used to switch to the current blend, so this number may be slightly optimistic.
- The simplest method: use the average price at the same hour over the past 7 days as today's forecast.
- We beat it by 0.5–0.7 percentage points.
- 99% is out of reach.
- Even if today's prices were guessed perfectly, the lossless battery would reach at most 98.8%. This is because each day is planned on its own, without seeing tomorrow.
- We worked in four phases and tried hundreds of settings.
- Only three things really helped. Nothing else beat random noise.

## The task

Each day, without knowing today's prices, we must plan 24 hours of charging and discharging in advance. The score is the revenue from the electricity actually bought and sold over the whole period.

- The battery holds 5 megawatt-hours.
- It can charge or discharge at most 2.5 megawatt-hours per hour.
- There are two kinds of battery.
- Lossless battery: everything you charge, you can discharge.
- Lossy battery: charging and discharging are each 95% efficient, and it faces negative prices.

## Where the data comes from

The instructor's data is public 2024 data from the California Independent System Operator.

- The prices are the hourly day-ahead market prices at the Southern California trading point.
- We compared all 8,784 hours of the year. 8,782 hours match exactly.
- Net load is electricity demand minus wind and solar generation.
- The net load also comes from the same organization's public web pages.
- The course documents do not say which time period the instructor's hidden test data covers.
- Course rules say we may only use the data the instructor gave us.
- So we used the public data only to confirm the source. We did not use it for training or for choosing models.

## The three things that helped

Only these three things reliably beat the 7-day average.

1. **The model outputs a separate price for each hour.**
    - Today's information for a given hour maps directly to the forecast price for that hour.
    - Versions that "output all 24 prices at once" all lost to the 7-day average.
2. **Training directly maximizes the money earned, not just minimizes price error.**
    - The prices this produces are not always the most accurate.
    - But the charging and discharging plans it produces earn more.
3. **Blending models trained in different ways.**
    - The blend also includes a "same-day-type average" that uses no model.
    - Same-day-type average: average only the days in the past 7 days that are the same type as today. That is, weekdays with weekdays and weekends with weekends.

## What is in the submitted blend

Each battery type uses its own weighted average. Each member outputs a price forecast for today's 24 hours.

| Member | Training goal | Lossless battery weight | Lossy battery weight |
|---|---|---|---|
| Transformer with added "hour of day" cycle features | Money earned | 50% | 0% |
| Small Transformer | Money earned + price error | 37.5% | 25% |
| Transformer with added hourly reference prices | Price error | 0% | 37.5% |
| Standard Transformer | Money earned, plus half of price error | 0% | 12.5% |
| Same-day-type average | No training | 12.5% | 25% |

- Transformer is the name of a type of neural network.
- After the weighted average, the scheduling program computes the charging and discharging plan.
- The scheduling program needs less than 0.2 seconds per day.

## Results

Under all three ways of checking, the current submission scores higher than the 7-day average and than single models.

| Method | Development data (282 days) | Hold-out check data (84 days) | Train on earlier months, predict later months (198 days) |
|---|---|---|---|
| 7-day average | 95.1% / 94.4% | 97.0% / 96.8% | 95.1% / 95.0% |
| Single Transformer, minimizing price error | 95.9% / 95.7% | 95.7% / 95.5% | 95.3% / 95.5% |
| Single Transformer, maximizing money earned | 96.3% / 96.1% | 96.9% / 95.8% | 95.7% / 95.1% |
| **Current submission** | **96.5% / 96.5%** | **97.5% / 97.5%** | **96.1% / 96.5%** |
| Price-augmentation version (to be decided) | 96.4% / 96.5% | Not computed | Only 2 dollars from the submission |

- Each cell is a percentage of the perfect-foresight revenue.
- Before the slash is the lossless battery. After the slash is the lossy battery.
- Compare within the same column: who beats the 7-day average.
- Do not compare across columns. Each column has a different number of days and a different difficulty.
- For the price-augmentation version, see "What the team needs to decide".

## What we tried that did not help

Each item below either did not beat random noise or made things worse.

**Changing the model**

- Bigger networks, convolutional networks, and several sub-networks splitting the work all failed to win.
- Reinforcement learning earned about 4,000 dollars less than the 7-day average.
- Letting the network output the charge and discharge amounts directly lost to the 7-day average.
- Using a generative model to produce many possible price paths also lost to the 7-day average.

**Tuning details**

- We randomly tried 96 model settings, for example the number of layers, the width and the learning speed. None was clearly better.
- 13 kinds of data preprocessing and 12 kinds of output were all within the noise.
- Clipping extreme prices made things worse, because the spikes are exactly where the money comes from.

**Changing how we schedule**

- Planning today and tomorrow together was not better.
- Giving a value to the charge left at midnight was not better either.
- Deliberately cautious scheduling earned at least 300 dollars less in every setting.
- Retraining every day with new data during the check period did not improve things.

**Three ideas from the last round**

- Supply-and-demand curve: use the relationship between net load and price over the past 7 days, plus today's net load forecast, to guess today's prices.
- Its average error is smaller than the 7-day average's, but it did not earn more.
- Using it as a model input made all four models worse.
- Forecast confidence: trading less on low-confidence days only earned less, by 8,000 dollars or more.
- The reason is that our method did not lose money on any of the 282 days.
- High confidence cannot be used to trade more either, because trades already use full power.
- Automatically re-choosing the blend from all models: it earned 150–306 dollars less than the current blend.

## Why most changes did not help

There was little room to improve from the start, and the only way to improve is to guess prices more accurately.

- The 7-day average already reaches 95% of the perfect-foresight revenue.
- The money comes from catching "the few most expensive and cheapest hours", not from lowering the average error.
- Our battery is only 2.5 megawatts. It cannot move the price.
- Each extra 1,000 megawatts of net load raises the price by only about 2.6 dollars per megawatt-hour on average.
- So the only place to improve is the forecast, and the forecast is already close to the limit of this data.

## What the team needs to decide

Everyone needs to decide whether to switch to the version that "randomly scales up or adds to past prices during training".

- As we read the course documents, this version trains only on the instructor's data and does not break the rules. It is best to ask the instructor to confirm.
- The course documents do not mention a "gray area".
- The thing to be careful about is the reason for switching. "Guessing that the test data is from another year with higher prices" relies on knowledge from outside the course data.
- On the 2024 data, it earns almost the same as the submitted version.
- On the development data it earns 102 / 63 dollars less. In the check that trains only on earlier months the difference is −2 / +2 dollars. Both are within random noise.
- The two versions mostly produce the same charging and discharging plans. Over the 198 days, 78% of days for the lossless battery and 60% of days for the lossy battery are exactly the same.
- The hours that differ are only 2% / 4%.
- The difference only shows up in an artificial test: add 50 dollars per megawatt-hour to all of the 2024 prices.
- In that test, on the lossy battery, the price-augmentation version earns 977 dollars more than the 7-day average. The submitted version earns only 383 dollars more.
- For the lossless battery the two versions are about the same: 1,218 versus 984 dollars more.
- The hold-out check data was not computed. Those 84 days have already been looked at twice. Using them again to choose a version would make them no longer a fair check.
- The course allows another way to check: the validation evaluator accepts unlimited submissions, and the course documents explicitly allow using its scores to choose model settings.
- The price-augmentation version is not yet packaged as a program that can be submitted. To compare it with the validation evaluator, it must be packaged first.
- Recommendation: switch only if the validation scores differ a lot. If the gap is small, keep the current submission.

## For more detail

- Long plain-language explanation: [TEAM_SUMMARY.en.md](TEAM_SUMMARY.en.md)
- Full experiment record: [REPORT.en.md](REPORT.en.md)
- Submission package: the submission/ folder
