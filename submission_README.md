# ECE 4800/5280 Final Project — battery day-ahead scheduling submission

Two root-level entrypoints, as required by the evaluator:

* `schedule_lossless.py` → `schedule_lossless(month, day, weekday, initial_energy, days_remaining, net_load_forecast, past_net_load_forecasts, past_realized_net_load, past_realized_da_prices)`
* `schedule_lossy.py` → `schedule_lossy(...)` (same nine arguments)

Both delegate to `bess/deploy.py`, which (1) validates the inputs, (2) builds the legal features from the nine arguments only,
(3) runs the saved forecaster ensemble on CPU (`saved_models/member_*.pt`, listed in `saved_models/manifest.json`),
(4) solves the daily LP (lossless) or MILP (lossy, HiGHS via SciPy) on the forecast, (5) projects the schedule onto the
exact battery constraints and re-validates it, and (6) returns a finite 24×1 NumPy array. Any failure falls back to the
always-feasible zero schedule. No file other than `saved_models/` is read at inference; no network access; the model is
loaded once and cached in memory. Nothing is persisted between calls.

## Dependencies
Python 3.10; `numpy`, `scipy>=1.11` (for `scipy.optimize.milp`), `torch>=2.4` (CPU). See `requirements.txt`.
`pandas`, `scikit-learn`, `lightgbm`, `matplotlib` are only used by the training / experiment scripts.

## Reproducing training (all code included)
```
# data: put training_data.csv and initial_history.csv in data/
python scripts/00_headroom.py                 # perfect-foresight oracles and naive floors
python scripts/10_s1_configs.py && python scripts/run_cv.py --exp 10_s1 --configs results/10_s1/configs/neural_00.json --seeds 0,1
...                                           # S2–S5: scripts/20_s2_configs.py, 30_s3_configs.py, 40_s4_configs.py, 50_s5_configs.py
python scripts/run_cv.py --exp final --configs <winner.json> --seeds 0,1,2 --mode full   # retrain on all 366 days
python scripts/build_submission.py --members results/final/<name>/ckpt/full_seed{0,1,2}.pt.final
python scripts/verify_submission.py --zip submission_ready.zip
```
Random seeds: every training run is seeded (`--seeds`); the member files record their config and seed. Data split:
13 contiguous 28-day blocks, hold-out blocks {3,7,11}, leave-one-block-out CV on the other 10 (see `bess/data.py`).

## Method summary
See the experiment log (report/) for the full comparison of five strategy families (predict-then-optimize,
decision-focused learning, direct policy, diffusion scenarios, multi-day MPC + online recalibration).

## AI assistance
Claude (Anthropic) was used to write the research code, run and log the experiments, and draft the internal experiment
records; all team members reviewed the method and the code. The written course report is authored by the team.
