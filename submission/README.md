# ECE 4800/5280 Final Project — battery day-ahead scheduling submission

**English** | [中文](README.zh.md)

**Team / leaderboard name: The Grateful Grid**

## 1. Entry points

The evaluator imports two root-level files. Each runs on its own; they share the `bess/` package and `saved_models/`.

| File | Function |
|---|---|
| `schedule_lossless.py` | `schedule_lossless(month, day, weekday, initial_energy, days_remaining, net_load_forecast, past_net_load_forecasts, past_realized_net_load, past_realized_da_prices)` |
| `schedule_lossy.py` | `schedule_lossy(...)`, with the same nine arguments |

| Argument | Type / shape | Meaning |
|---|---|---|
| `month`, `day`, `weekday` | integers | today's date; weekday 1 = Sunday … 7 = Saturday |
| `initial_energy` | scalar, MWh | stored energy at the start of today, in [0, 5] |
| `days_remaining` | integer ≥ 0 | trading days after today (0 on the last day) |
| `net_load_forecast` | 24 × 1 | today's day-ahead net-load forecast |
| `past_net_load_forecasts`, `past_realized_net_load`, `past_realized_da_prices` | 24 × 7 each | row 1 = hour 00–01 … row 24 = hour 23–24; column 1 = yesterday … column 7 = seven days ago |

Scalars may be Python numbers, NumPy scalars or one-element arrays. The 24-hour forecast may be shaped (24,) or (24, 1).

Each function returns a NumPy array of shape (24, 1) holding finite MWh per hour: positive values charge, negative values discharge.

## 2. How a call works

`bess/deploy.py` runs these steps:

1. It checks the inputs: calendar ranges, `initial_energy` in [0, 5], shapes, and finite values.
2. It builds the model features from the nine arguments only.
3. It runs the saved forecaster ensembles on CPU and combines them with the frozen weights in `saved_models/manifest.json` (see §7).
4. It solves the daily problem on the combined 24-hour price forecast with HiGHS through SciPy. The lossless battery uses an LP (`scipy.optimize.linprog`). The lossy battery uses a MILP (`scipy.optimize.milp`) with η = 0.95 and charge/discharge binaries.
5. It clips the schedule hour by hour onto the battery limits, keeping a 1e-6 MWh margin inside them (`bess/battery.py: project`).
6. It re-checks the schedule against the official tolerance of 1e-7: SoC in [−1e-7, 5 + 1e-7] and |p| ≤ 2.5 + 1e-7.
7. It returns the (24, 1) array.

Each call reads `saved_models/` and nothing else. Models are loaded once and cached; nothing else carries over between calls. There is no network access, and today's realized price and load are never inputs.

**Errors are raised, not hidden.** These conditions raise an exception:

- a missing or unreadable model file;
- a malformed input;
- a non-finite price forecast;
- a schedule that fails the final check.

An exception stops the evaluator's run, and the Validator's private feedback shows it, so test with the Validator first (§4).

There is one targeted fallback. If HiGHS returns no solution at all for a day, a grid dynamic program solves the same forecast instead. Its schedule is always feasible.

Earlier versions caught every exception and returned an all-zero schedule. That fallback has been removed: it once hid a lossy-package bug that returned zero schedules.

## 3. Battery model

- Capacity: 5 MWh. Hourly limits: −2.5 to +2.5 MWh.
- Lossless: s′ = s + p.
- Lossy: s′ = s + 0.95·max(p, 0) + min(p, 0)/0.95.
- The evaluator starts the battery full and carries SoC between days. There is no terminal requirement, and energy left at the end earns nothing.
- Each daily problem therefore maximizes that day's forecast revenue, with no value on the end-of-day state.

## 4. Runtime and resources (Gradescope)

The latest course announcement sets these limits for each Gradescope run:

| Limit | Value |
|---|---|
| Total runtime | 40 minutes |
| CPUs | at most 4 |
| RAM | at most 6 GB |

These replace the handout's 30 × D seconds rule. The code needs no GPU and runs PyTorch with 2 threads.

Measured locally: the released data (366 days), each battery replayed from a full battery, in an isolated interpreter pinned to 4 CPUs (`scripts/96_independent_check.py`).

| | Lossless | Lossy |
|---|---|---|
| Whole run | 5.2 s | 9.3 s |
| Slowest day | 0.33 s | 0.06 s |
| Mean per day | 0.014 s | 0.025 s |

- Importing the package: 1.5 s. The models load inside the first day's call, which the per-day times above include.
- Peak memory: 0.5 GB.
- CUDA was never initialized.

The solver time limit in the manifest (`time_limit_s` = 10 s per daily LP/MILP) is a separate, internal cap on one solve. It is not the autograder's limit. No local solve has come near it. Even if every day of a 366-day run reached the cap (366 × 10 s ≈ 61 min), that would exceed the 40-minute limit, so a run's time depends on the solves staying as fast as they are locally.

**Before spending one of the five Tester submissions, run both Validator portals.** The grader's Python and package versions are not published, so only the Validator can confirm compatibility.

## 5. Dependencies

Tested with Python 3.10.10, numpy 2.2.6, scipy 1.15.3 and torch 2.4.1 (CPU).

- `requirements.txt` lists inference only: `numpy`, `scipy>=1.11` (needed for `scipy.optimize.milp`) and `torch>=2.4`. All three are on the course's approved list.
- `requirements-experiments.txt` adds the packages for training and evaluation: `pandas`, `scikit-learn` and `matplotlib`. All are approved.

**LightGBM is not on the approved list.** It is used only by the LightGBM control baseline:

- the `"lgbm"` branch of `bess/classical.py`;
- the configs from `scripts/10_s1_configs.py`, run by `scripts/run_cv.py`.

No submitted model uses it. Rerunning that one control needs the instructor's approval; it is left commented out in `requirements-experiments.txt`.

`scripts/team_brief_pdf.py` (`fpdf`, `markdown_it`) renders an internal team document and is not included.

## 6. Package layout

```
schedule_lossless.py, schedule_lossy.py   entry points
bess/                                     shared package: battery.py (limits, projection, validation), solvers.py (LP/MILP/DP),
                                          deploy.py (inference), features.py, models.py, combo.py, data.py, train.py, dfl.py, cv.py, ...
saved_models/manifest.json + member_00.pt ... member_11.pt   trained weights (CPU, float32)
scripts/                                  data processing, training, cross-validation, selection, build and check scripts
results/                                  the selection records and final member configs (small JSON files; see §8)
data/README.txt                           where to put the course CSVs (not needed for inference)
requirements.txt, requirements-experiments.txt, README.md, README.zh.md
```

## 7. Models and manifest

`saved_models/manifest.json` has a `"combo"` entry per battery with these fields:

- `spec`: a frozen weighted combination of logical members and a day-type anchor.
- `members`: maps each logical name to the files of its 3 seeds.
- `sources`: the training checkpoint each file was copied from.
- `dev_name`: the name of the selected combination.

The top-level `members` list is empty: every model is reached through `combo`. Each `member_XX.pt` holds `{"state", "norm", "cfg"}`:

- `state`: the PyTorch weights;
- `norm`: normalisation statistics computed from the 366 training days only;
- `cfg`: the architecture and training configuration.

| Files | Model | Seeds | Used by |
|---|---|---|---|
| member_00–02 | `dfl_44` | 0, 1, 2 | lossless (0.375), lossy (0.25) |
| member_03–05 | `e5fourier_dfl` | 0, 1, 2 | lossless (0.5) |
| member_06–08 | `e1full_mse` | 0, 1, 2 | lossy (0.375) |
| member_09–11 | `tl_spo_a0.5` | 0, 1, 2 | lossy (0.125) |
| — (no file) | same-weekday-type mean of the 7 past prices | — | lossless (0.125), lossy (0.25) |

## 8. Data processing, training and selection: reproducing training (all code included)

**Data.** `bess/data.py` reads `data/training_data.csv` and `data/initial_history.csv` and checks them:

- columns: `month, day_of_month, day_of_week, hour, da_net_load_forecast_mw, realized_net_load_mw, da_price_usd_per_mwh`;
- a row count that is a multiple of 24, with the first day's hours 1–24 in order (`scripts/96_independent_check.py` checks every day);
- the 7 history days come first.

It builds each day's nine inputs exactly as the evaluator does: column 1 = yesterday, and today's realized values are never used.

`bess/features.py` builds the features. Normalisation statistics are fitted on the training days of each fold only.

**Data split.** 13 contiguous 28-day blocks. Blocks 3, 7 and 11 (84 days) are the local hold-out. Leave-one-block-out cross-validation runs on the other 10 blocks.

**Seeds.** Every trained member is a 3-seed ensemble, seeds 0, 1 and 2, passed with `--seeds`. The seed appears in each source file name (`full_seed{s}.pt.final`).

`bess/train.py: set_seed` seeds `random`, NumPy and torch. Batch order uses `torch.Generator(seed*1000+17)`; the decision-focused loss uses `seed+99`.

The final members were trained on a GPU (`--device cuda`, the default). Retraining with `--device cpu` gives statistically equivalent models, not bit-identical weights.

The experiment records are pre-registrations and conclusion audits in `results/`. The full records and every intermediate checkpoint are in the project's GitHub repository. Their 54 GB of results are not shipped here.

```bash
pip install -r requirements-experiments.txt
# data: put training_data.csv and initial_history.csv in data/
python scripts/00_headroom.py                                    # perfect-foresight oracles and naive floors
python scripts/10_s1_configs.py && python scripts/run_cv.py --exp 10_s1 --configs results/10_s1/configs/neural_00.json --seeds 0,1
...                                                              # S2-S5: scripts/20_s2_configs.py ... 50_s5_configs.py; 21_s2b (DFL x today_linear)
python scripts/84_quant_combo.py                                 # 080: strategy combinations on the dev folds
python scripts/80_holdout_configs.py && python scripts/83_holdout_launch.py --chunks 4 --go   # hold-out (3 seeds)
python scripts/81_holdout_analysis.py                            # paired bootstrap CIs + the pre-registered pick
# phase 2 (prereg 090): configs from scripts/90c_hpsearch_configs.py, 90r1_configs.py, 90f_rl_configs.py run through
#   scripts/run_cv.py --mode dev --seeds 0,1   (scripts/90_launch.py only queues those run_cv jobs on our GPU scheduler)
python scripts/90h_members.py && python scripts/90h_combo.py     # round-1 bests -> members; multi-way combinations on the dev folds
python scripts/90h_combo.py --groups r3 --out results/90r3_refine # round 3: refined blend weights (simplex step 0.125)
python scripts/90_nested_score.py                                # nested dev scoring
python scripts/91_holdout2.py --prepare && python scripts/91_holdout2.py --evaluate   # second (last) hold-out look, rule 000 appendix C
# retrain the selected members on all 366 days, seeds 0,1,2:
python scripts/run_cv.py --exp 90_full --mode full --seeds 0,1,2 --configs results/90_full/configs/final_members.json   # tf_03, tl_spo_a0, tl_spo_a0.5
for f in results/90_full/configs/final_members2_*.json; do
  python scripts/run_cv.py --exp 90_full --mode full --seeds 0,1,2 --configs "$f"                                     # dfl_44, e5fourier_dfl, e1full_mse
done
# package (the selection records results/final_combo2.json etc. are included):
python scripts/build_submission.py --out submission --zip submission_ready.zip --combo-json results/final_combo2.json
```

`scripts/93_final_build2.py` regenerates `results/final_combo2.json` from the hold-out records, then calls `build_submission.py`. It and the hold-out scripts run from the repository checkout, which holds the full `results/` records; the package ships only the small JSON records listed in §6. `results/final_build2.json` records the original build command, including the server's interpreter path.

## 9. Local checks

| Script | What it checks |
|---|---|
| `scripts/89_cleanenv_check.py --zip submission_ready.zip` | Imports from the extracted zip in `python -I`, with pandas, scikit-learn, lightgbm and matplotlib blocked. Both schedules must be non-zero. |
| `scripts/verify_submission.py --zip submission_ready.zip` | Replays the hold-out blocks from the extracted zip, with start SoC 0, 1.3, 2.5 and 4.9. |
| `scripts/96_independent_check.py --zip submission_ready.zip` | Uses its own CSV reader and its own battery equations at 1e-7. Replays all 366 days per battery; runs starts at SoC 0, 1.3, 2.5, 4.9 and 5.0, input-format variants, repeated calls and stressed price histories; records runtime and memory. |
| `scripts/94_e2e_check2.py` | The packaged code reproduces the recorded hold-out totals to $0.01. Runs from the repository checkout (needs the hold-out checkpoints). |

## 10. Method summary

The method is predict-then-optimize with a small forecast combination. A rule fixed before the hold-out numbers existed chose it: `results/000_STUDY_DESIGN_PREREGISTRATION.md`, appendix C. The second look was pre-registered in `results/090_TOWARD_99_PREREGISTRATION.md`.

**Lossless.** The 24-h price forecast blends three parts, then the exact daily LP is solved:

- 0.375 × `dfl_44`;
- 0.5 × `e5fourier_dfl`;
- 0.125 × the mean of the last 7 revealed days with the same weekday type.

`dfl_44` is a small 2-layer `today_linear` Transformer (d = 64, dropout 0). It is trained with the decision-focused SPO+ loss mixed with 0.5 MSE. `e5fourier_dfl` has the same architecture with Fourier hour features, trained with the SPO+ loss.

**Lossy.** The forecast blends four parts, then the daily MILP is solved with η = 0.95:

- 0.125 × `tl_spo_a0.5`;
- 0.25 × `dfl_44`;
- 0.375 × `e1full_mse`;
- 0.25 × the same-weekday-type 7-day mean.

`tl_spo_a0.5` is a `today_linear` Transformer trained with SPO+ through the lossy proxy battery. `e1full_mse` is an MSE-trained Transformer whose today-token carries per-hour baseline channels: the 7-day mean, standard deviation and median, yesterday's price, the net-load anomaly and the same-weekday mean.

Every neural member is a 3-seed ensemble retrained on all 366 days. The blend weights were frozen on the dev folds and never fitted on the hold-out.

**Local evidence.** On the training data, the 84 hold-out days were never used for tuning; this was the second and last look.

| Comparison | Lossless | Lossy |
|---|---|---|
| Hold-out revenue | 31,825 USD (97.5 % of perfect foresight) | 29,210 USD (97.5 %) |
| vs. the plain `tf_03` forecaster | +587 USD, 95 % CI [+54, +1,629] | +598 USD, CI [+112, +1,532] |
| vs. the 7-day-mean baseline | +149 USD, CI [−11, +303] | +203 USD, CI [+54, +352] |

The intervals are paired 7-day block-bootstrap 95 % CIs.

The entrants of this look were chosen on the dev folds, so these intervals carry selection bias. On forward-chained folds, gains over the 7-day mean shrink by half or more. The expected edge on another year is 0 to +1 %.

## AI assistance

Claude (Anthropic), an AI assistant, was used:

- to write the research code: the `bess/` package, the data-processing, training and evaluation scripts, and the two scheduler entry points;
- to run and log the experiments;
- to carry out the statistical analysis and model selection: paired block-bootstrap confidence intervals, hold-out comparisons and the final-pick rule;
- to prepare and check this submission package;
- to draft the internal experiment records and this README.

All team members reviewed the method and the code. The written course report is authored by the team.
