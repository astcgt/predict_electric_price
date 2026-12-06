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
python scripts/run_cv.py --exp 90_full --mode full --seeds 0,1,2 --configs results/90_full/configs/final_members.json  # retrain on 366 days
python scripts/87_final_build.py                                # pick -> results/final_combo.json -> submission/ + submission_ready.zip
python scripts/verify_submission.py --zip submission_ready.zip  # clean-room import, feasibility, per-day runtime
python scripts/88_e2e_check.py                                  # packaged path reproduces the hold-out numbers exactly
```
Random seeds: every training run is seeded (`--seeds`); the member files record their config and seed. Data split:
13 contiguous 28-day blocks, hold-out blocks {3,7,11}, leave-one-block-out CV on the other 10 (see `bess/data.py`).
Experiments were pre-registered (`results/*_PREREGISTRATION.md`) and each has a passed conclusion audit (`results/*_CONCLUSION_AUDIT.md`).

## Method summary
Predict-then-optimize with a small forecast combination, chosen by a rule fixed before the hold-out numbers existed
(`results/000_STUDY_DESIGN_PREREGISTRATION.md`, appendix C):

* **lossless**: 24-h price forecast = 0.25 x `tf_03` + 0.75 x `tl_spo_a0`, then the exact daily LP.
  `tf_03` = 2-layer Transformer on 2 days of history, MSE-trained; `tl_spo_a0` = the same `today_linear` Transformer trained with
  the decision-focused SPO+ loss (lossless LP in the loop). Each is a 3-seed ensemble retrained on all 366 days.
* **lossy**: forecast = 0.5 x (mean of the last 7 revealed days with the same weekday type) + 0.5 x `tf_03`, then the daily MILP
  with eta = 0.95 (charge/discharge binaries). 3-seed `tf_03` ensemble, same retrain.

Local evidence (2024 data, 84 hold-out days never used for tuning): lossless 31,274 USD (95.8 % of perfect foresight),
lossy 28,735 USD (95.9 %); versus the plain `tf_03` forecaster +37 / +123 USD and versus the 7-day-mean baseline -401 / -272 USD,
all four paired 95 % bootstrap intervals contain 0. The strongest single component alone (lossless `tl_spo_a0`) scored 373 USD
more than the combination on the hold-out, inside the same noise band; the combination is what the pre-registered rule selected. The full comparison of five strategy families (predict-then-optimize,
decision-focused learning, direct policy, diffusion scenarios, multi-day MPC + online recalibration) and of the "quant-style"
combinations is in `report/REPORT.md`; `results/holdout_summary.json` holds every candidate's hold-out numbers.

## AI assistance
Claude (Anthropic) was used to write the research code, run and log the experiments, and draft the internal experiment
records; all team members reviewed the method and the code. The written course report is authored by the team.
