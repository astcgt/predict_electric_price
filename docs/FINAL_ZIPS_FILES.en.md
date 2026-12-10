# Final upload zips and what the files do

**English** | [中文](FINAL_ZIPS_FILES.zh.md)

For: The Grateful Grid teammates. Explains which two zips are the final uploads, what each file inside them does, and which files were deleted.

## 0. Final status (updated 2026-12-10)

Both tracks are fully uploaded. The score is the best of five uploads, and both tracks are currently first on the leaderboard.

| Track | Best upload | Score | Best of other teams | File count | SHA-256 (first 16 chars) |
|---|---|---|---|---|---|
| Lossless | `candidates/submit/lossless_final2.zip` | **84,967.97** (+229.06) | 84,738.91 | 114 | `da460afd9cd56634` |
| Lossy | `candidates/submit/lossy_final2.zip` | **73,646.93** (+28.14) | 73,618.79 | 109 | `2e883ab1aa72ce88` |

- Both `_final2` zips go one step beyond the zips in Section 1. Lossy adds "residual clipping"; lossless adds clipping and "in-run fine-tuning" (during the evaluation run, each day the model is trained a few more steps on the days already revealed). Details are in `docs/FINAL_MODELS.en.md`, Sections 11 and 12.
- `lossless_final2.zip` has a different runtime from the other zips: 573 seconds for the full year locally (24% of 40 minutes), peak memory 1.7 GB; the other zips take under 10 seconds and 0.5 GB.
- In both `_final2` zips, the files used at run time (entry points, `bess/`, `saved_models/`) are bit-identical to their source packages (33 / 33), and the independent checks all pass.
- Compared with the file layout below, the `_final2` zips only add the few scripts that built them (lossy adds `scripts/230_last.py`; lossless adds `scripts/lib180.py`, `lib190.py`, `240_last.py`, `250_explore.py`, `250_gates.py`, `250_package.py`). `bess/online.py` and `bess/deploy.py` are newer versions, and Section 2a of `README.md` is rewritten to describe each zip's own online steps.
- Sections 1 to 8 below were written before the first-version `lossless_final.zip` / `lossy_final.zip` uploads, and are kept as a record.

## 1. The two zips to upload (first version)

| Track | File | Size | File count | SHA-256 (first 16 chars) |
|---|---|---|---|---|
| Lossless | `candidates/submit/lossless_final.zip` | 14.9 MB | 108 | `7031e837aaf4d367` |
| Lossy | `candidates/submit/lossy_final.zip` | 14.9 MB | 108 | `c345fe3f15afd669` |

- Both zips are "the method already submitted + one online correction during the evaluation run". The only difference is which track the correction is applied to.
- The lossless zip only corrects the lossless track; its lossy scheduler is the same as the one originally submitted. The lossy zip is the reverse.
- Both zips have two entry points, and each runs on its own, which meets the rule "each scheduling function must be able to run independently".

### Why these two
The upload-list rule from phase 190, pooled over 28-day blocks (n = 10), scaled to the test set's length and price spread:

| Track | Expected gain | Std. dev. | P(gain > 0) | P(beating the gap to first place) | Positive blocks |
|---|---|---|---|---|---|
| Lossless | +151 | 76 | 0.98 | 0.02 | 9 / 10 |
| Lossy | +64 | 73 | 0.81 | 0.07 | 7 / 10 |

- Only first place earns extra credit, so we look at "P(beating the gap)". On both tracks this candidate is the highest. Second is "rolling ridge" (lossless 0.014, lossy 0.021), but its expected gain is negative (−222 / −188); all other candidates are below 0.01.
- This is a rule for choosing what to upload, not a proven effect. Against the uncorrected blend, the dev total differs by +10 (lossless) / −80 (lossy), and forward folds by +175 / +17, all within the noise yardstick (dev 110.8 / 100, forward 260 / 211).
- Risk: these two zips have no test score yet. The submitted version scored 84,434.28 / 73,447.50. If the final score uses "the last upload", the lossy track has roughly a 19% chance of doing worse than the original.

## 2. Folder layout

```
lossless_final.zip / lossy_final.zip   (same file list in both; see Section 7 for the differences)
├── schedule_lossless.py      ★ Tester entry point (lossless)
├── schedule_lossy.py         ★ Tester entry point (lossy)
├── bess/                     ★ shared code package (used for inference, training and selection)
├── saved_models/             ★ trained models and settings
│   ├── manifest.json             blend weights, member files, online correction settings
│   └── member_00.pt … member_11.pt   12 model files (4 model types × 3 seeds)
├── README.md                 ● required by the instructor: dependencies, seeds, how to reproduce
├── requirements.txt          ● inference dependencies (numpy, scipy, torch)
├── requirements-experiments.txt  ● training and experiment dependencies
├── data/README.txt           ● says where the training CSVs go (the CSVs are not included)
├── results/                  ● selection records and final member settings (small JSON)
└── scripts/                  ● data processing, training, selection, packaging, check scripts (62)
```

★ = read when the Tester runs. ● = required by the instructor (for training, selection, reproduction); the Tester does not read it.

## 3. Files the Tester actually loads when it runs (most important)

Measured: calling the two scheduling functions in a clean `python -I` environment loads only the files below.

| File | Role |
|---|---|
| `schedule_lossless.py`, `schedule_lossy.py` | File and function names set by the instructor. They do one thing: pass the 9 inputs on to `bess/deploy.py`. |
| `bess/deploy.py` | **Main inference code.** Checks inputs, builds features, runs the models, blends, applies the online correction, solves the LP / MILP, projects onto the battery limits, and finally checks feasibility once more. |
| `bess/online.py` | **Online correction.** `HourBias`: uses the last 5 days already revealed in this evaluation run to compute the forecast bias for each hour, and subtracts 0.25 times it. |
| `bess/combo.py` | Takes the weighted average of the members' forecasts using the weights in the manifest; also provides the non-neural "day-type average" member. |
| `bess/features.py` | Turns the 9 inputs into model features. Training and inference share the same code, so the two sides cannot drift apart. |
| `bess/models.py` | Model architecture (Transformer). The same network must be built before the `.pt` weights are loaded. |
| `bess/solvers.py` | Daily optimization: LP for lossless, MILP for lossy (efficiency 0.95); if the solver returns no solution, it falls back to dynamic programming. |
| `bess/battery.py` | Battery physics: capacity 5 MWh, power ±2.5, projection, feasibility check (tolerance 1e-7). |
| `bess/train.py`, `bess/cv.py`, `bess/data.py`, `bess/evaluator.py` | Inference only uses small helpers from these (tensor conversion, data formats), because the import chain pulls them in. |
| `bess/__init__.py` | Package declaration. |
| `saved_models/manifest.json` | Each track's blend spec, weights, member files and online correction settings. |
| `saved_models/member_*.pt` | Weights, normalization statistics, model settings. |

### Model file map

| File | Model | Architecture notes | Used in |
|---|---|---|---|
| member_00–02 | `dfl_44` | 2-layer Transformer, width 64, half SPO+ and half MSE | lossless 0.375, lossy 0.25 |
| member_03–05 | `e5fourier_dfl` | 3 layers, width 128, plus hourly Fourier features, SPO+ | lossless 0.5 |
| member_06–08 | `e1full_mse` | 3 layers, width 128, 6 extra price-baseline channels, MSE | lossy 0.375 |
| member_09–11 | `tl_spo_a0.5` | 3 layers, width 128, half SPO+ and half MSE | lossy 0.125 |
| (no file) | day-type average | hourly average price over the past 7 days of the same type (weekday / weekend) | lossless 0.125, lossy 0.25 |

### What one call does
1. Check input format and ranges.
2. Build features from the 9 inputs.
3. Each member forecasts today's 24 hourly prices; take the weighted average.
4. If online correction is on for this track, subtract the hourly bias of the last 5 days × 0.25.
5. Solve the day's LP (lossless) or MILP (lossy).
6. Project onto the battery limits, then check again with a 1e-7 tolerance; if it fails, raise an error instead of silently returning all zeros.

## 4. Files the instructor requires but the Tester does not use

The instructor requires: data processing code, training code, code for choosing settings, models and parameters, and a README (dependencies, seeds, how to reproduce).

### Modules in `bess/` used only for training and experiments
| File | Role |
|---|---|
| `bess/dfl.py` | Decision-focused loss SPO+. The three shipped members were trained with it. |
| `bess/classical.py` | ridge / LightGBM baselines (the comparison point during selection). |
| `bess/policy.py`, `bess/rl.py`, `bess/diffusion.py` | Direct policy, reinforcement learning, diffusion model. Compared during selection and not adopted; `cv.py` loads them depending on the config. |
| `bess/supply.py` | Supply-curve forecasting (a candidate in phase 110, not adopted). |

### `scripts/` (62)
| Category | Files | Notes |
|---|---|---|
| **Training entry** | `run_cv.py` | All model training and cross-validation goes through this script. |
| Data and baselines | `00_headroom.py`, `01_naive_family.py` | Perfect-foresight ceiling and simple baselines. |
| Phase 1 search configs | `10_s1_configs.py`, `11_s1b_configs.py`, `12_s1c_configs.py`, `20_s2_configs.py`, `21_s2b_configs.py`, `30_s3_configs.py`, `31_s3b_configs.py`, `40_s4_configs.py`, `50_s5_configs.py` | Generate the config files for each strategy family. |
| Phase 1 other | `05_s5_cheap.py`, `51_s5_online.py`, `70_robustness.py`, `aggregate.py` | Online calibration and stress tests; `aggregate.py` collects the dev ranking, and `80_holdout_configs.py` reads it. |
| Combos and hold-out | `84_quant_combo.py`, `85_holdout_combo.py`, `80_holdout_configs.py`, `81_holdout_analysis.py`, `81b_pick_sensitivity.py`, `82_holdout_online.py`, `83_holdout_launch.py` | Choose combos, compare them on the hold-out, and pick by a rule fixed in advance. |
| Phase 2 (090) | `90c_hpsearch_configs.py`, `90c_top8.py`, `90r1_configs.py`, `90f_rl_configs.py`, `90_launch.py`, `90h_members.py`, `90h_combo.py`, `90_nested_score.py`, `90a_generalization.py`, `91_holdout2.py`, `95_a5_shipped.py` | Hyperparameter search, multi-way blends, nested scoring, second hold-out comparison, stress tests. **The current blend weights were chosen in this phase.** |
| Phases 3 to 5 | `100_*.py` (8 scripts), `110_combo.py`, `110_configs.py`, `110_cpu.py`, `110_nested_score.py`, `120_r2_forward.py`, `lib100.py` | Candidates and scoring from the later phases; none changed the shipped choice. They are part of the "selection process", so they are kept. |
| **Choosing the online correction** (new this time) | `lib150.py`, `150_online.py`, `150_score.py`, `lib170.py`, `170_online.py`, `170_score.py`, `190_score.py` | Screen online corrections, score them on forward folds and across blocks, apply the upload-list rule. **The correction settings in these two zips were chosen by this chain.** |
| Packaging | `build_submission.py`, `93_final_build2.py`, `150_package.py` | Build the shipped package; `150_package.py` adds the online correction on top of the shipped package and builds the source of these two zips. |
| Checks (cited in README) | `96_independent_check.py`, `89_cleanenv_check.py`, `verify_submission.py`, `94_e2e_check2.py` | Independent full-year replay, clean-environment import, hold-out replay, end-to-end consistency. |

### Other
| File | Notes |
|---|---|
| `README.md` | Required by the instructor. Dependency versions, seeds, reproduction steps, method summary, AI assistance statement. Added this time: an opening line saying which track this package is the upload for, Section 2a on the online correction, the new manifest fields in Section 7, the online correction selection and packaging commands in Section 8, and a paragraph of method summary in Section 10. |
| `requirements.txt` | Inference only needs numpy, scipy, torch. |
| `requirements-experiments.txt` | Training and experiments also need pandas, scikit-learn, matplotlib. |
| `data/README.txt` | Where the training CSVs go; the CSVs are not put in the zip. |
| `results/90_full/configs/*.json` | Training settings of the final members (retrained on all 366 days). |
| `results/final_combo2.json`, `results/final_build2.json` | Final selection and build records; `build_submission.py` reads them. |
| `results/91_holdout2/*.json` | Entrants and results of the second hold-out comparison. |
| `results/90h_combo/table.json` | Results table of the multi-way blends on the dev folds (about 1 MB); `lib100.py` reads it. |

## 5. The 27 deleted files

None of them is needed by the Tester, and none belongs to data processing, training or selection; no kept script reads their output.

| Category | Files | Why deleted |
|---|---|---|
| Chinese README | `README.zh.md` | Duplicates the English version, and the rules ask for only one README; the link at the top of the English version was removed too. |
| Audit text generators | `00_audit_text.py`, `30_audit_text.py`, `70_audit_text.py`, `84_audit_appendix.py`, `84_audit_stats.py`, `audit_stats.py`, `audit_s3_gate.py` | Only write the numbers for internal audit documents. |
| Figures and reports | `92_phase2_figures.py`, `101_phase3_figures.py`, `102_team_figures.py`, `make_report.py`, `report_tables.py` | Draw report figures and generate tables. |
| Descriptive diagnostics | `06_diagnostics.py`, `110_c3_leverage.py`, `110_caruana_insample.py`, `110_elasticity.py`, `110_m_diag.py`, `120_r2_diag.py`, `90b_ceiling.py` | Only answer "why"; they produce no candidates and take no part in selection. |
| Implementation checks | `check_zero_init.py`, `90_repro_gate.py`, `110_supply_tests.py`, `100_terminal_check.py` | One-off checks of code correctness. |
| Outdated or not runnable | `87_final_build.py`, `88_e2e_check.py`, `89b_starter_env_check.py` | The first-version packaging and check were replaced by 93 / 94; the last one needs the course starter kit, which is not in the package. |

## 6. Borderline calls (kept, but open to discussion)

- `bess/policy.py`, `rl.py`, `diffusion.py`, `supply.py`, `classical.py`: not used by the shipped models, but compared during selection, and `cv.py` loads them depending on the config, so they count as "code for choosing settings".
- Phases 3 to 5 `100_*`, `110_*`, `120_*`: all concluded not adopted, but they are part of the selection process.
- `results/90h_combo/table.json` (about 1 MB): a selection record; `lib100.py` reads it.
- The online correction selection scripts, like the hold-out scripts, can only be rerun inside the full directory of the GitHub repo: they need to read the full `results/` records. Also, `lib170.py` in the lossless zip imports a class (`StrategyHedge`) that only exists in the newer `bess/online.py` in the repo; the lossy zip does not have this problem. The lossless README says so; the run-time `bess/online.py` in the package is deliberately left unchanged, so it stays bit-identical to the verified version.

## 7. Differences between the two zips

| File | Lossless zip | Lossy zip |
|---|---|---|
| `saved_models/manifest.json` | has `online_lossless` settings | has `online_lossy` settings |
| `bess/online.py`, `bess/deploy.py` | phase 150 version | phase 190 version (a few extra unused correction classes, no effect on behavior) |
| `README.md` | Section 2a describes lossless | Section 2a describes lossy |

The other 104 files are bit-identical.

## 8. Verification results

| Check | Lossless zip | Lossy zip |
|---|---|---|
| Run-time files (entry points, `bess/`, `saved_models/`) bit-identical to the source zip | 33 / 33 | 33 / 33 |
| Full-year 366-day schedules on both tracks exactly match the source zip | Yes | Yes |
| Independent check `96_independent_check.py` | Pass | Pass |
| Clean environment `89_cleanenv_check.py` | Pass | Pass |
| 2024 full-year replay revenue (lossless / lossy) | 120,575.44 / 108,550.16 | 120,595.75 / 108,455.04 |
| Full-year runtime (corrected track) | 5.5 seconds | 9.4 seconds |
| Peak memory | 0.5 GB | 0.5 GB |

- The 2024 replay is on data the models were trained on; it does not represent the test score.
- Before uploading to the Tester, both zips must first pass the two Validators.
