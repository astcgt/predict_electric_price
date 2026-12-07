# ECE 4800/5280 Final Project — battery day-ahead scheduling submission

Two root-level entrypoints, as required by the evaluator:

* `schedule_lossless.py` → `schedule_lossless(month, day, weekday, initial_energy, days_remaining, net_load_forecast, past_net_load_forecasts, past_realized_net_load, past_realized_da_prices)`
* `schedule_lossy.py` → `schedule_lossy(...)` (same nine arguments)

Both delegate to `bess/deploy.py`, which (1) validates the inputs, (2) builds the legal features from the nine arguments only,
(3) runs the saved forecaster ensembles on CPU (`saved_models/member_*.pt`, listed in `saved_models/manifest.json`), (4) combines
the forecasts as the manifest's frozen `"combo"` spec says (see Method summary), (5) solves the daily LP (lossless) or MILP (lossy,
HiGHS via SciPy) on the combined forecast, (6) projects the schedule onto the exact battery constraints and re-validates it, and
(7) returns a finite 24x1 NumPy array. Any failure falls back to the always-feasible zero schedule. No file other than
`saved_models/` is read at inference; no network access; the models are loaded once and cached in memory. Nothing is persisted
between calls. Measured per-day CPU time: at most 0.13 s (lossless) / 0.02 s (lossy) on the local replay; the limit is 30 s.

## Dependencies
Python 3.10; `numpy`, `scipy>=1.11` (for `scipy.optimize.milp`), `torch>=2.4` (CPU). See `requirements.txt`.
`pandas`, `scikit-learn`, `lightgbm`, `matplotlib` are only used by the training / experiment scripts.

## Reproducing training (all code included)
```
# data: put training_data.csv and initial_history.csv in data/
python scripts/00_headroom.py                                   # perfect-foresight oracles and naive floors, gates G1/G2
python scripts/10_s1_configs.py && python scripts/run_cv.py --exp 10_s1 --configs results/10_s1/configs/neural_00.json --seeds 0,1
...                                                             # S2-S5: scripts/20_s2_configs.py ... 50_s5_configs.py; 21_s2b (DFL x today_linear)
python scripts/84_quant_combo.py                                # 080: strategy combinations on the dev folds (selection.json)
python scripts/80_holdout_configs.py && python scripts/83_holdout_launch.py --chunks 4 --go   # one-shot hold-out (3 seeds)
python scripts/82_holdout_online.py --mode bias; python scripts/82_holdout_online.py --mode blend; python scripts/85_holdout_combo.py
python scripts/81_holdout_analysis.py                           # paired bootstrap CIs + the pre-registered final pick
python scripts/run_cv.py --exp 90_full --mode full --seeds 0,1,2 --configs results/90_full/configs/final_members.json       # retrain on 366 days (tf_03, tl_spo)
python scripts/run_cv.py --exp 90_full --mode full --seeds 0,1,2 --configs 'results/90_full/configs/final_members2_*.json'  # phase-2 members (dfl_44, e5fourier_dfl, e1full_mse)
python scripts/93_final_build2.py                               # second-look pick -> results/final_combo2.json -> submission/ + submission_ready.zip
python scripts/verify_submission.py --zip submission_ready.zip  # clean-room import, feasibility, per-day runtime
python scripts/94_e2e_check2.py                                 # packaged path reproduces the hold-out numbers exactly
```
Random seeds: every training run is seeded (`--seeds`); the member files record their config and seed. Data split:
13 contiguous 28-day blocks, hold-out blocks {3,7,11}, leave-one-block-out CV on the other 10 (see `bess/data.py`).
Experiments were pre-registered (`results/*_PREREGISTRATION.md`) and each has a passed conclusion audit (`results/*_CONCLUSION_AUDIT.md`).

## Method summary
Predict-then-optimize with a small forecast combination, chosen by a rule fixed before the hold-out numbers existed
(`results/000_STUDY_DESIGN_PREREGISTRATION.md`, appendix C; second look pre-registered in `results/090_TOWARD_99_PREREGISTRATION.md`):

* **lossless**: 24-h price forecast = 0.375 x `dfl_44` + 0.5 x `e5fourier_dfl` + 0.125 x (mean of the last 7 revealed days with the
  same weekday type), then the exact daily LP. `dfl_44` = small 2-layer `today_linear` Transformer (d=64, dropout 0) trained with the
  decision-focused SPO+ loss mixed with 0.5 MSE; `e5fourier_dfl` = the same architecture with Fourier hour features, SPO+ loss.
* **lossy**: forecast = 0.125 x `tl_spo_a0.5` + 0.25 x `dfl_44` + 0.375 x `e1full_mse` + 0.25 x (same-weekday 7-day mean), then the
  daily MILP with eta = 0.95 (charge/discharge binaries). `tl_spo_a0.5` = `today_linear` Transformer trained with SPO+ through the
  lossy proxy battery; `e1full_mse` = MSE-trained Transformer whose today-token carries per-hour baseline channels (7-day mean/std/median,
  yesterday's price, net-load anomaly, same-weekday mean).
* Every neural member is a 3-seed ensemble retrained on all 366 days (`results/90_full`); the blend weights were frozen on the dev
  folds (nested selection), never fitted on the hold-out.

Local evidence (2024 data, 84 hold-out days never used for tuning; second and last look): lossless 31,825 USD (97.5 % of perfect
foresight), lossy 29,210 USD (97.5 %); versus the plain `tf_03` forecaster +587 / +598 USD (paired 7-day block-bootstrap 95 % CI
[+54, +1,629] / [+112, +1,532]), versus the 7-day-mean baseline +149 / +203 USD (CI [-11, +303] / [+54, +352]), versus the phase-1
submission (0.25 tf_03 + 0.75 tl_spo; 0.5 same-weekday mean + 0.5 tf_03) +551 / +475 USD (CI [+38, +1,571] / [-7, +1,415]).
The entrants of this second look were chosen on the dev folds, so these intervals carry selection bias; forward-chained dev folds
(train only on earlier blocks) shrink learned models' gains over the 7-day mean by half or more, so the expected edge on another
year is 0 to +1 %. The full comparison of five strategy families, the hyper-parameter / RL / MoE / CNN searches and the
multi-way combinations is in `report/REPORT.md`; `results/91_holdout2/holdout2.json` holds every entrant's hold-out numbers.

## AI assistance
Claude (Anthropic), an AI assistant, was used to write the research code (the `bess/` package, the data-processing,
training and evaluation scripts, and the two scheduler entry points), to run and log the experiments, to carry out the
statistical analysis and model selection (paired block-bootstrap confidence intervals, hold-out comparisons, the final-pick
rule), and to draft the internal experiment records and this README. All team members reviewed the method and the code.
The written course report is authored by the team.
