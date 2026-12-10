# Battery day-ahead scheduling (ECE 4800/5280 final project)

**English** | [中文](README.zh.md)

Every day, before today's electricity prices are known, we must fix a 24-hour charge/discharge plan for a grid battery.
The score is the money the plan actually earns over the whole period.

**Our answer: blend the price forecasts of a few neural networks with a simple same-day-type average, then let an exact optimizer schedule the battery.**

- On 84 held-out days it earns **97.5% of perfect-foresight revenue** for both batteries.
  Perfect-foresight revenue is the most money you could make if you knew today's real prices in advance.
- That is **0.5–0.7 percentage points more** than the simplest baseline: use the average price of the same hour over the past 7 days, then optimize.
- **99% is out of reach.** Even with a perfect forecast of today, planning one day at a time caps the lossless battery at 98.8%.
- We tried several hundred settings in five phases. Only three ideas reliably helped (see below). Everything else stayed within random noise.
- The 84 held-out days were looked at twice over the whole project. The second look picked the current blend, so 97.5% may be slightly optimistic.

![Gain over the 7-day average on three kinds of test](report/figures/team1_overview.png)

*Gain over "7-day average price → optimizer", in percentage points of perfect-foresight revenue.
Blue: dev data (282 days, 10-fold cross-validation). Orange: train only on earlier months, test on later months (198 days). Purple: hold-out (84 days).*

## The task

| | Lossless battery | Lossy battery |
|---|---|---|
| Capacity | 5 MWh | 5 MWh |
| Max charge or discharge per hour | 2.5 MWh | 2.5 MWh |
| Efficiency | 100% | 95% charging, 95% discharging |
| Optimizer | daily linear program | daily mixed-integer program |

- Inputs each day: date, today's net-load forecast, and past revealed prices and net load. Nothing from the future.
- The data is California Independent System Operator (CAISO) 2024 public data: day-ahead prices at the Southern California trading hub, and net load (demand minus wind and solar).
  We matched 8,782 of 8,784 hourly prices. The public data was used only to confirm the source, never to train or select models (the course allows only the supplied data).

## How the submission works

1. Several Transformer networks each forecast today's 24 hourly prices.
2. The forecasts are averaged with fixed weights, together with a same-day-type average (the last 7 days of the same kind, weekday or weekend).
3. An exact optimizer turns the blended forecast into the charge/discharge plan, and the plan is projected onto the battery limits.
4. Each day takes under 0.2 seconds on a CPU.

| Member | Trained to | Lossless weight | Lossy weight |
|---|---|---|---|
| Transformer with hour-of-day cycle features (`e5fourier_dfl`) | maximize revenue | 50% | 0% |
| Small Transformer (`dfl_44`) | revenue + price error | 37.5% | 25% |
| Transformer with per-hour reference prices (`e1full_mse`) | minimize price error | 0% | 37.5% |
| Standard Transformer (`tl_spo_a0.5`) | revenue + half price error | 0% | 12.5% |
| Same-day-type average (`daytype`) | no training | 12.5% | 25% |

## Results

Share of perfect-foresight revenue (lossless / lossy). Compare rows within a column only: the columns cover different days with different difficulty.

| Method | Dev data (282 days) | Hold-out (84 days) | Earlier months → later months (198 days) |
|---|---|---|---|
| 7-day average price | 95.1% / 94.4% | 97.0% / 96.8% | 95.1% / 95.0% |
| One Transformer, trained on price error | 95.9% / 95.7% | 95.7% / 95.5% | 95.3% / 95.5% |
| One Transformer, trained on revenue | 96.3% / 96.1% | 96.9% / 95.8% | 95.7% / 95.1% |
| **Current submission** | **96.5% / 96.5%** | **97.5% / 97.5%** | **96.1% / 96.5%** |
| Price-augmentation version (undecided) | 96.4% / 96.5% | not computed | within $2 of the submission |

![Hold-out dollars over the 7-day average with 95% intervals](report/figures/team5_holdout.png)

**Test leaderboard** (course Tester, an unreleased period; best of five uploads per track): first on both tracks.

| Track | Our best upload | Score | Best other team |
|---|---|---|---|
| Lossless | `lossless_final2.zip`: hour-bias correction with clipped residuals + in-run fine-tuning | **84,967.97** | 84,738.91 |
| Lossy | `lossy_final2.zip`: hour-bias correction with clipped residuals | **73,646.93** | 73,618.79 |

The last uploads were chosen after seeing earlier test scores, so these scores are not unbiased estimates. Details: [docs/FINAL_MODELS.en.md](docs/FINAL_MODELS.en.md), sections 10–14 (section 13: why the two final2 uploads overtook first place).

## What worked

Only these three things beat the 7-day average consistently.

1. **Each hour reads out its own price.** The network's output layer maps hour *h* of today directly to the price of hour *h*. Variants that emit all 24 prices at once lost to the 7-day average.
2. **Train on revenue, not just price error.** Decision-focused learning trains the forecaster through the optimizer, so it learns to get the cheapest and most expensive hours right.
3. **Blend members trained in different ways**, plus the model-free same-day-type average.

![Same network, different training target](report/figures/team3_loss.png)

## What did not work

![Best setting of each approach on the dev data](report/figures/team2_families.png)

- Bigger networks, convolutional networks on price "images", mixture-of-experts, 96 random hyper-parameter settings.
- Reinforcement learning (about $4,000 less than the 7-day average), a network that outputs the schedule directly, diffusion-model price scenarios.
- Planning two days at a time, a value for the energy left at midnight, conservative (robust) scheduling, daily retraining.
- A supply curve fitted on the past 7 days, using forecast confidence to trade less, and re-selecting the blend from all members.

Why so little room: the 7-day average already reaches about 95%, the battery is too small to move prices
(1,000 MW more net load raises the price by only about $2.6/MWh on average), so the only lever is a better forecast,
and the gap that a perfect forecast would close is small.

![Revenue as forecast error is removed](report/figures/team4_ceiling.png)

## Open decision

A price-augmentation version (during training, past prices are randomly scaled and shifted) earns the same as the submission on 2024 data
(−2 / +2 dollars on the earlier-to-later-months test, within noise). It only helps in an artificial test where all prices are raised by $50/MWh.
Whether to switch is a team decision; the reasons and numbers are in the [team brief](report/TEAM_BRIEF.en.md#what-the-team-needs-to-decide).

## Repository layout

| Path | What is there |
|---|---|
| `submission/` | The package the course evaluator runs: `schedule_lossless.py`, `schedule_lossy.py`, `bess/`, `saved_models/` ([README](submission/README.md), [中文](submission/README.zh.md)) |
| `bess/` | Research code: data split, features, models, decision-focused training, optimizers, evaluator |
| `scripts/` | One script per experiment step (numbered by phase) |
| `results/` | Per-experiment outputs, preregistrations and conclusion audits ([English translations](results/en/)) |
| `report/` | Reports and figures |
| `data/` | `training_data.csv`, `initial_history.csv` from the course |

## Documents

| Document | English | 中文 |
|---|---|---|
| One-page overview for teammates | [TEAM_BRIEF.en.md](report/TEAM_BRIEF.en.md) ([PDF](report/TEAM_BRIEF.en.pdf)) | [TEAM_BRIEF.md](report/TEAM_BRIEF.md) ([PDF](report/TEAM_BRIEF.pdf)) |
| Plain-language summary of every experiment | [TEAM_SUMMARY.en.md](report/TEAM_SUMMARY.en.md) | [TEAM_SUMMARY.md](report/TEAM_SUMMARY.md) |
| Full experiment record (Exp10–Exp43) | [REPORT.en.md](report/REPORT.en.md) | [REPORT.md](report/REPORT.md) |
| Final models, the last uploads and why they took first place | [FINAL_MODELS.en.md](docs/FINAL_MODELS.en.md) | [FINAL_MODELS.zh.md](docs/FINAL_MODELS.zh.md) |
| Final upload zips and their files | [FINAL_ZIPS_FILES.en.md](docs/FINAL_ZIPS_FILES.en.md) | [FINAL_ZIPS_FILES.zh.md](docs/FINAL_ZIPS_FILES.zh.md) |
| Submission package | [README.md](submission/README.md) | [README.zh.md](submission/README.zh.md) |
| Preregistrations and conclusion audits | [results/en/](results/en/) | `results/*_PREREGISTRATION.md`, `results/*_CONCLUSION_AUDIT.md` |

The Chinese preregistrations and audits are the records; the English versions are translations.

## Running it

```bash
pip install -r requirements.txt          # Python 3.10; numpy, scipy>=1.11, torch>=2.4 (CPU is enough)
python scripts/build_submission.py --out submission --zip submission_ready.zip --combo-json results/final_combo2.json   # rebuild submission/ + the flat-root zip (no __pycache__)
python scripts/verify_submission.py --zip submission_ready.zip   # clean-room import, feasibility, per-day runtime on the hold-out
```

The trained models are in `submission/saved_models/`, so scheduling needs no training.
`submission/schedule_lossless.py` and `submission/schedule_lossy.py` are the two entry points the course evaluator calls.

The full training and evaluation pipeline is listed step by step in [submission/README.md](submission/README.md#reproducing-training-all-code-included).
Data split: 13 contiguous 28-day blocks; blocks 3, 7 and 11 are the hold-out; the other 10 are used for leave-one-block-out cross-validation.
