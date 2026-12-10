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
- The data is the course's released training data: 366 days of hourly day-ahead prices and net load (demand minus wind and solar), plus 7 days of initial history.

## Data use statement

- All submitted models were fit, tuned and selected using only the course's released training data (`data/training_data.csv`, `data/initial_history.csv`) and the feedback returned by the course evaluators.
- No outside datasets were used in training, tuning, model selection or evaluation. No pretrained models, and no models trained on outside data, are used.
- The submitted code runs without network access. It reads only the data the evaluator supplies and the package's own model files.
- No hidden prices or other hidden observations were looked up or hard-coded.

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

![Dev-data revenue ladder and the gap to the best other team at each test upload](docs/img/en/results_overview.png)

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
- Changing the hand-set starting energy drawn during SPO+ training (0 / 2.5 / 5 MWh = 60 / 20 / 20%) to always 0, or to the share seen in deployment (experiment 270): every difference within noise (+24 / +14 and +53 / +8 dollars); the original setting stays.

Why so little room: the 7-day average already reaches about 95%, the battery is too small to move prices
(1,000 MW more net load raises the price by only about $2.6/MWh on average), so the only lever is a better forecast,
and the gap that a perfect forecast would close is small.

![Revenue as forecast error is removed](report/figures/team4_ceiling.png)

## Open decision

A price-augmentation version (during training, past prices are randomly scaled and shifted) earns the same as the submission on the training data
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

## Figures

The figures of the final-models doc, in both languages. Running `scripts/build_findings_figures.py` and `scripts/build_model_figures.py` with `FIG_LANG=en` makes the English set.

| Figure | English | 中文 |
|---|---|---|
| Dev-data revenue ladder and the test leaderboard | [results_overview.png](docs/img/en/results_overview.png) | [results_overview.png](docs/img/results_overview.png) |
| How the 366 days are split | [data_split.png](docs/img/en/data_split.png) | [data_split.png](docs/img/data_split.png) |
| The blend on each battery | [blend.png](docs/img/en/blend.png) | [blend.png](docs/img/blend.png) |
| Blend-weight search and the hold-out second look | [blend_weights.png](docs/img/en/blend_weights.png) | [blend_weights.png](docs/img/blend_weights.png) |
| Architecture: dfl_44 | [arch_dfl_44.png](docs/img/en/arch_dfl_44.png) | [arch_dfl_44.png](docs/img/arch_dfl_44.png) |
| Architecture: e5fourier_dfl | [arch_e5fourier_dfl.png](docs/img/en/arch_e5fourier_dfl.png) | [arch_e5fourier_dfl.png](docs/img/arch_e5fourier_dfl.png) |
| Architecture: e1full_mse | [arch_e1full_mse.png](docs/img/en/arch_e1full_mse.png) | [arch_e1full_mse.png](docs/img/arch_e1full_mse.png) |
| Architecture: tl_spo_a0.5 (the basic model) | [arch_tl_spo_a0.5.png](docs/img/en/arch_tl_spo_a0.5.png) | [arch_tl_spo_a0.5.png](docs/img/arch_tl_spo_a0.5.png) |
| Day-type average | [daytype.png](docs/img/en/daytype.png) | [daytype.png](docs/img/daytype.png) |
| One SPO+ training step | [spo_training.png](docs/img/en/spo_training.png) | [spo_training.png](docs/img/spo_training.png) |
| More accurate ≠ more revenue | [finding_mae_vs_revenue.png](docs/img/en/finding_mae_vs_revenue.png) | [finding_mae_vs_revenue.png](docs/img/finding_mae_vs_revenue.png) |
| Which input is worth the most | [finding_information.png](docs/img/en/finding_information.png) | [finding_information.png](docs/img/finding_information.png) |
| Lossless sees only shape, lossy also level | [finding_level.png](docs/img/en/finding_level.png) | [finding_level.png](docs/img/finding_level.png) |
| Key dead ends | [dead_ends.png](docs/img/en/dead_ends.png) | [dead_ends.png](docs/img/dead_ends.png) |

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
