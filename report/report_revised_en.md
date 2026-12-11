# Battery Day-Ahead Market Scheduling: Decision-Focused Transformer Blend and Exact Optimization

Ting-Kuan Yan, Yi Liu (The Grateful Grid)

## 1 Abstract

- This project aims, before electricity prices are announced, to decide in advance the next-day 24-hour charging and discharging schedule of a battery with a capacity of 5 MWh, in order to maximize arbitrage revenue. For a lossless (100% efficiency) and a lossy (charging and discharging efficiency 95% each) battery, this study adopts a Predict-then-Optimize framework, first forecasting electricity prices, and then solving for the optimal schedule through LP and MILP respectively.
- The electricity price forecast adopts an ensemble model of four Transformers and the same-day-type average price; the core designs include forecasting electricity prices from various input token sets, and adopting SPO+ for decision-focused training for some of the models. During evaluation, already-published electricity prices are used to perform hourly forecast bias correction, and for the lossless battery, daily model fine-tuning is additionally performed.
- On the local 84-day hold-out test set, the revenue of both batteries reaches 97.5% of the Oracle, an increase of 149 and 203 US dollars respectively over the seven-day average baseline, and an improvement of about 2% over a single MSE Transformer. In the tester, both batteries obtained first place, with revenues of 84,967.97 and 73,646.93 US dollars respectively. The version trained using only the training data fell behind in both categories, showing that the ranking reversal mainly comes from the dynamic adjustment during evaluation (online adaptation). In addition, even if the electricity price forecast is completely accurate, the daily schedule of the lossless battery can only reach 98.8% of the Oracle revenue under this evaluation condition.

## 2 Introduction

This study aims to explore how, when electricity prices are unknown, to formulate a battery charging and discharging schedule through electricity price forecasting and optimization methods, in order to maximize overall revenue. The nine items of input information available each day include date-related information, the battery's initial state of charge, the number of days remaining, the current day's net load forecast, and the past seven days' net load forecast, actual net load, and actual electricity price. The system must decide the complete charging and discharging schedule before learning the current day's actual electricity prices, and the final revenue is calculated with the actual electricity prices.

However, a lower electricity price forecast error does not necessarily bring higher revenue. The key to battery arbitrage lies in whether the periods of higher and lower electricity prices can be correctly identified, and charging and discharging carried out at the appropriate times. Therefore, compared with the accuracy of the overall electricity price forecast, whether the model can capture price changes with arbitrage value is more important.

In preliminary experiments, the baseline method that only uses the average electricity price of the past seven days as the forecast result already reached, under the lossless and lossy battery settings, 95.1% and 94.4% of the revenue of the perfect-foresight optimal solution (Oracle) respectively. This means that the existing baseline already has quite high performance, and the remaining room for revenue improvement is only about 5%, making further improvement of revenue more challenging.

Based on the above background, this study will focus on exploring the following four questions:

1. Which electricity price forecasting model architecture can stably surpass the seven-day average electricity price baseline method?
2. Does directly using scheduling revenue as the training objective improve final revenue more effectively than minimizing electricity price forecast error?
3. Can combining multiple forecasting models further improve scheduling performance? If so, which factors does the benefit mainly come from?
4. Under the existing information and battery operating constraints, what is the achievable revenue upper bound? What are the main factors causing the gap between actual revenue and the perfect-foresight optimal solution?

## 3 Related Work

Predict-Then-Optimize (PTO) is a method that separates forecasting from decision-making. First, a forecasting model is trained with minimizing mean squared error (MSE) as the objective, then the forecast electricity prices are treated as known prices, and a charging and discharging schedule is formulated through an optimization solver. The advantage of this method lies in its simple architecture, and the forecasting model and the optimization problem can be independently designed and solved. However, a lower forecast error does not necessarily bring better decision results. Lago et al. (Applied Energy, 2021) [9] organized baseline methods and evaluation standards for electricity price forecasting, providing a relevant reference for this study. The control model tf_03 in this study adopts this method.

Different from the traditional PTO method, Decision-Focused Learning (DFL) incorporates the decision quality of the downstream optimization problem into the training objective of the forecasting model. Donti et al. (NeurIPS, 2017) [1] proposed a method of directly using the downstream task loss to train the forecasting model. Subsequently, Elmachtoub and Grigas (Management Science, 2022) [2] proposed SPO+, using a convex surrogate loss as an upper bound of the original decision loss, enabling the forecasting model to be optimized for decision quality. Mandi et al. (JAIR, 2024) [3] further organized and compared different DFL methods.

This study mainly adopts SPO+ as the decision-focused training method, and in the training stage uses a discrete grid dynamic programming solver that can be executed in batches on the GPU, to reduce the computational cost required to repeatedly solve the battery scheduling problem. In addition, we also tested the PFYL method proposed by Berthet et al. (NeurIPS, 2020) [4]; experimental results show that the average revenue of SPO+ is about 285 US dollars higher than PFYL. We also tried the NCE loss function provided by PyEPO (Tang and Khalil, Mathematical Programming Computation, 2024) [5], but this method showed training divergence under the problem setting of this study.

Considering the energy losses in the battery charging and discharging process, as well as the operating constraint prohibiting simultaneous charging and discharging, the feasible set of the lossy battery scheduling problem is usually not convex. Al Taha and Bitar (arXiv, 2024) [6] analyzed under what conditions such battery optimization problems can be equivalently transformed into convex optimization problems. However, when negative electricity prices appear in the market, simultaneous charging and discharging may generate extra revenue by consuming energy, causing convex relaxation methods that ignore the mutual exclusion constraint to fail.

To avoid producing schedules that do not satisfy actual operating constraints, this study introduces one binary decision variable in each hour, ensuring that the battery cannot charge and discharge simultaneously, and solves the lossy battery's charging and discharging schedule through Mixed-Integer Linear Programming (MILP).

Besides directly using forecast electricity prices for optimization, another research direction is to incorporate forecast uncertainty into the decision process. Chenreddy and Delage (UAI, 2024) [7] and Yeh et al. (TMLR, 2025) [8] explored how to use uncertainty sets built by Conformal Prediction to improve the robustness of downstream decisions.

This study also tried using conformal prediction to build a Box Uncertainty Set, and formulated robust charging and discharging schedules accordingly. However, in all tested settings, this method caused a revenue decrease of about 300 to 500 US dollars or more. This shows that in the battery arbitrage problem of this study, the conservative decisions taken by robust optimization may sacrifice too many arbitrage opportunities, so that its benefit of reducing forecast risk is insufficient to make up for the revenue loss.

The main electricity price forecasting model of this study is based on the Transformer architecture proposed by Vaswani et al. (NeurIPS, 2017) [10], using the attention mechanism to capture the temporal dependencies between historical electricity prices and net load information. To fit the task requirement of forecasting daily 24-hour electricity prices, this study designed its own Hourly Readout output layer, enabling the model to separately produce electricity price forecast results for different periods, and provide them to the downstream battery scheduling solver.

## 4 Models and Algorithms

![](../docs/img/en/blend.png)

*Forecast blending pipeline for the two batteries.*

### 4.1 Inputs

This study can only use the nine items of input information provided by the evaluator. The model uses the hourly data of the past two days, as well as the price summaries of the past seven days. The lossless and lossy batteries adopt the same inputs; the differences lie only in the blend model members, weights, and the scheduling solver. The initial state of charge is only provided to the scheduler; the number of days remaining is used to identify a new evaluation run, reset the online state, and allocate the fine-tuning time budget; neither of the two enters the forecasting model. Online bias correction and in-evaluation fine-tuning additionally use the previously published actual electricity prices provided by the evaluator.

| token | Count | Content |
|---|---|---|
| Context | 1 | Date: 13 (sin/cos of the day of year at two frequencies, day-of-week one-hot, national holiday, weekend) + price statistics: 50 (7-day hourly mean price: 24, standard deviation: 24, mean and standard deviation of yesterday's net load forecast error: 2) |
| Today | 24 | Today's net load forecast for that hour (`e1full_mse` additionally adds 6 hourly reference values, 7 dimensions in total) |
| History | 48 | Net load forecast, actual net load, and actual electricity price for each hour of the previous 2 days |

The e1full_mse model member additionally uses six hourly reference features, including the mean, standard deviation, and median of the electricity price at the same hour over the past seven days, the previous day's same-hour electricity price, the same-day-type average electricity price, and the deviation of net load relative to the seven-day average.

### 4.2 Objective Functions

The notation is consistent with the handout. Day $i$, hour $t$: $p_{i,t}$ is the energy exchanged with the grid (MWh, positive = charging), $s_{i,t}$ is the stored energy at the beginning of that hour, $\lambda_{i,t}$ is the day-ahead electricity price (\$/MWh), and $\hat{\lambda}_{i,t}$ is our forecast.

$$
r_i = -\sum_{t=1}^{24} \lambda_{i,t}\, p_{i,t}, \qquad R = \sum_{i=1}^{D} r_i .
$$

Daily optimization only considers the current day's schedule, substituting the forecast electricity price into the first revenue formula to maximize the current day's revenue. Since the handout specifies that the final remaining energy is not counted in scoring, this study does not additionally value the energy at the end of each day. Experiments also show that introducing a terminal value did not improve revenue.

The forecast price is obtained in three steps:

$$
\begin{aligned}
\tilde{\lambda}_{i,t} &= \sum_m w_m\, \hat{\lambda}^{(m)}_{i,t} + w_{\mathrm{DT}}\, \bar{\lambda}^{\mathrm{DT}}_{i,t}, \qquad \sum_m w_m + w_{\mathrm{DT}} = 1, \\
e_{j,t} &= \operatorname{clip}\big(\tilde{\lambda}_{j,t} - \lambda_{j,t},\, -c,\, c\big), \\
\hat{\lambda}_{i,t} &= \tilde{\lambda}_{i,t} - 0.25 \cdot \frac{1}{|J_i|} \sum_{j \in J_i} e_{j,t} .
\end{aligned}
$$

$\hat{\lambda}^{(m)}$ is the average forecast of member $m$ under three random seeds.

$\bar{\lambda}^{\mathrm{DT}}$ denotes the same-day-type average, i.e., among the past seven days, the dates belonging to the same weekday or weekend type as the current day, the average electricity price at the same hour.

$J_i$ denotes the most recent five days of data, before day $i$, whose electricity prices have already been published in this evaluation run. On the first day there is no historical record yet, so no correction is performed.

The clipping threshold $c$ is the 95th percentile of the out-of-fold absolute error on the training data of that battery's blend model; lossless and lossy are 23.30 and 17.84 \$/MWh respectively. This threshold was fixed in advance, and no parameter search was performed.

Error clipping aims to limit the influence of occasional price spikes, avoiding a single abnormal error continuously dominating the bias correction of the following five days.

**In-evaluation fine-tuning (lossless only)**

Each day, after obtaining the previous day's actual electricity prices, the system adds that day's inputs and actual electricity prices to a buffer with a capacity limit of 100 days. If the day's highest electricity price exceeds three times the median of the previous six days, that day's data is not included in the buffer, to reduce the influence of abnormal prices on fine-tuning.

The six networks of the lossless battery (two members × three seeds) each perform three AdamW update steps, with a learning rate of $10^{-4}$, and continue to use the SPO+ loss of the original training stage.

To control computational cost, each update randomly samples 25 days of data from the buffer. The current day's forecast is produced by the fine-tuned networks, blended according to the original weights, and then bias-corrected. When a new evaluation run starts, the networks, the optimizer, and the buffer are all restored to their initial state. If the cumulative update time exceeds about 16 minutes (40% of the 40-minute limit), the system stops fine-tuning.

### 4.3 Constraints

Parameters: $S_{\max} = 5$ MWh, $P_{\min} = -2.5$, $P_{\max} = 2.5$ MWh, $\eta_{\mathrm{in}} = \eta_{\mathrm{out}} = \eta = 0.95$.

**Lossless (daily LP)**

$$
\begin{aligned}
\max_{p}\quad & -\sum_t \hat{\lambda}_t\, p_t \\
\text{s.t.}\quad & s_{t+1} = s_t + p_t, \quad s_1 = s_0, \\
& P_{\min} \le p_t \le P_{\max}, \quad 0 \le s_{t+1} \le S_{\max}, \quad t = 1, \dots, 24.
\end{aligned}
$$

**Lossy (daily MILP).** $c_t \ge 0$ is charging, $d_t \ge 0$ is discharging (both are grid-side energy), and $z_t \in \{0,1\}$ is the charging mode:

$$
\begin{aligned}
\max_{c,d,s,z}\quad & \sum_t \hat{\lambda}_t\, (d_t - c_t) \\
\text{s.t.}\quad & s_{t+1} = s_t + \eta\, c_t - d_t/\eta, \quad s_1 = s_0, \\
& 0 \le c_t \le P_{\max} z_t, \quad 0 \le d_t \le P_{\max}(1 - z_t), \\
& 0 \le s_{t+1} \le S_{\max}, \quad z_t \in \{0,1\}, \quad p_t = c_t - d_t.
\end{aligned}
$$

The purpose of introducing the binary variables is to prohibit simultaneous charging and discharging, avoiding the LP relaxation solution profiting by consuming energy under negative electricity prices. Both schedules call the HiGHS solver (`linprog`, `milp`) through SciPy [13, 14], with the MIP gap set to 0 and a time limit of 10 seconds per solve.

Both solvers obtain optimal solutions. The maximum revenue difference between LP and grid DP is $1.1 \times 10^{-13}$ US dollars.

### 4.4 Model Architecture

The forecasting model adopts a Transformer encoder as the backbone, feeding the 73 tokens in simultaneously, without using an attention mask. The architecture adopts pre-norm, residual connections, a GELU feed-forward network (width twice the model dimension), and four attention heads, and adds learnable hour, relative-date position, and type embeddings to each token. The output end adopts the hourly readout design, taking only the current day's 24 tokens and separately forecasting each hour's electricity price through a shared linear layer. This design is an important factor affecting revenue; switching to a decoder or flattening the output and connecting a fully connected layer, the resulting revenues were all lower than the seven-day average baseline (82k–87k vs. 89,171).

| | `dfl_44` | `e5fourier_dfl` | `e1full_mse` | `tl_spo_a0.5` |
|---|---|---|---|---|
| Layers / width | 2 / 64 | 3 / 128 | 3 / 128 | 3 / 128 |
| Parameters | 73,473 | 411,137 | 411,265 | 410,497 |
| dropout / wd / lr | 0 / 0.1 / 1e-3 | 0.1 / 0.01 / 3e-4 | 0.1 / 0.01 / 3e-4 | 0.1 / 0.01 / 3e-4 |
| Loss | 0.5 MSE + 0.5 SPO+ | SPO+ | MSE | 0.5 MSE + 0.5 SPO+ |
| SPO+ surrogate battery | Lossy $\eta = 0.95$ | Lossless | Not used | Lossless |
| Special design | Zero-initialized output layer | Hour sin/cos | 6 reference values | None |
| Lossless weight | 0.375 | 0.5 | – | – |
| Lossy weight | 0.25 | – | 0.375 | 0.125 |

Weight of the same-day-type average: lossless 0.125, lossy 0.25.

**Differences between lossless and lossy**

The lossless and lossy batteries use the LP and MILP schedulers respectively, and the model members and blend weights were also each selected on the training data. The lossy battery assigns more weight to the MSE member and the same-day-type average, while in-evaluation fine-tuning is only applied to the lossless battery. One possible explanation is that a common shift of the whole-day price has a smaller effect on lossless scheduling, but when charging and discharging have losses, the price level affects whether the arbitrage spread is sufficient to offset the losses. After increasing the whole-day forecast of e5fourier_dfl by 7.43, the lossless revenue was unchanged, while the lossy revenue decreased by 30 US dollars.

### 4.5 Training Procedures

The training data comes only from the course-provided training_data.csv (366 days in total) and initial_history.csv (the seven days before the start of training_data). Both the inputs and the forecast targets are standardized, with the mean and standard deviation computed only from training days. This study additionally tested 13 preprocessing methods, including price compression and extreme value clipping, but their improvements did not exceed the experimental noise, and some methods even reduced revenue, so in the end no additional preprocessing was adopted.

**SPO+ loss** (Elmachtoub and Grigas, 2022). $w^\star(c)$ is the minimum-cost schedule (purchase quantity) under price $c$, and $\mathcal{W}$ is the feasible schedule set:

$$
\ell_{\mathrm{SPO+}}(\hat{c}, c) = \max_{w \in \mathcal{W}} \big\{ (c - 2\hat{c})^\top w \big\} + 2\hat{c}^\top w^\star(c) - c^\top w^\star(c),
$$

$$
\nabla_{\hat{c}}\, \ell = 2\big( w^\star(c) - w^\star(2\hat{c} - c) \big).
$$

$$
\mathcal{L} = \alpha\, \mathrm{MSE}_{\text{standardized}} + (1 - \alpha)\, \frac{\overline{\ell_{\mathrm{SPO+}}}}{\sigma_\lambda \cdot 5\ \mathrm{MWh}} .
$$

In the training stage, $w^\star$ is obtained by grid DP; the lossless battery uses 11 grid points (0.5 MWh), and the lossy battery uses 81 grid points (0.0625 MWh).

The intuitive understanding of SPO+ here is that if the true optimal decision for some hour is charging, but the model did not schedule charging, then the forecast price for that hour should be lowered; hours whose schedules agree do not need a corresponding adjustment.

![](../docs/img/en/spo_training.png)

*One training step of SPO+.*

| Setting | Value |
|---|---|
| Epochs | 100, fixed, no early stop |
| Batch | 32 days |
| Optimizer | AdamW ($\beta_1 = 0.9$, $\beta_2 = 0.98$) [11] |
| Learning rate | Linear warmup for the first 5%, then cosine decay to 0 |
| Gradient clipping | 1.0 |
| Seeds | 0, 1, 2 (random, NumPy, PyTorch all set) |
| Batch order | `torch.Generator(seed*1000+17)` |
| DFL initial state of charge sampling | `seed+99` |
| Framework | PyTorch [15]; GPU training, CPU inference |

**Model selection and blend construction**

Model selection is divided into two stages. The first stage compared five classes of methods, including predict-then-schedule, DFL, directly learning the schedule, diffusion scenarios, and multi-day planning. The second stage performed a random search of 96 hyperparameter sets, and tested different input designs, MoE, new loss functions, reinforcement learning, CNN, and multi-way blends. The blend weights are restricted to multiples of 1/8 with a sum of 1; member combinations are first searched with a spacing of 0.25, and then the weights are refined with 0.125. To reduce the optimistic bias caused by model selection, nested cross-validation is adopted, with ten folds in total, each time selecting the combination from the other nine folds, and then evaluating revenue on the remaining fold. After the configuration was selected, keeping the training settings unchanged, retraining was done using all 366 days of data and three random seeds.

### 4.6 Validation Procedures

This study divides the 366 days of data into 13 consecutive blocks, each of 28 days, with the last block being 30 days. Blocks 3, 7, and 11 (3/25–4/21, 7/15–8/11, 11/4–12/1) serve as the hold-out set, 84 days in total; the remaining ten blocks, 282 days in total, serve as training data, adopting leave-one-block-out ten-fold cross-validation. In addition, forward-chaining validation only uses earlier blocks for training and tests later blocks, with seven folds and 198 days in total, to simulate cross-year deployment. Evaluation is replayed continuously following the evaluator's method: each day only the nine items of input are provided, the state of charge carries over across days, and it starts from full charge. The revenue difference caused by changing seeds under the same setting is usually 100–200 US dollars, so differences below this scale are not regarded as clear improvements. Each experiment recorded its research plan in advance, and a conclusion audit was performed after completion.

**Avoiding data leakage**

To avoid data leakage, the normalization statistics are computed only from each fold's training days, and the blend weights are also selected only on the training folds, without fitting on the hold-out set. However, the hold-out set was examined twice, and the second result participated in the selection of the final blend scheme, so its evaluation numbers may be slightly optimistic.

**Overfitting check**

After performing nested selection on 195 settings, the nested score was the same as the original best score, so selecting across folds showed no obvious winner's curse. The model's daily average revenue on the training and test blocks differs by only 0.1–0.2%. However, in forward-chaining validation, the advantage of the learned models relative to the seven-day average shrank by more than half, showing that model performance may depend on the same-year data distribution.

### 4.7 Feasibility Guarantees

The mathematical models of LP and MILP both incorporate all operating constraints.

After solving, each hour's decision is projected back onto the feasible set, retaining an internal safety margin of $10^{-6}$ MWh.

Before the schedule is returned, the energy and power limits are checked again with a tolerance of $10^{-7}$.

If HiGHS fails to return a solution, the system switches to grid DP to solve the schedule under the same forecast electricity prices, to ensure feasibility. If an error occurs in online correction or fine-tuning, the uncorrected forecast or the un-fine-tuned networks are used respectively; in the full-year replay, neither fallback mechanism was triggered. Other errors directly raise an exception rather than returning an all-zero schedule, because an early all-zero fallback once masked a packaging error.

## 5 Results

This study uses four kinds of evaluation data: 282 days of training data (ten folds), the 84-day hold-out set, 198 days of forward chaining (sorted by time within the training data), and the hidden test (leaderboard). The revenue percentages all use the perfect-foresight oracle on the same set of dates as the denominator, i.e., the optimal solution that knows the electricity prices of the whole period in advance and performs cross-day joint scheduling.

### 5.1 Revenue Comparison

*Three local evaluations, % of the perfect-foresight oracle (lossless / lossy). The local evaluations do not include online correction.*

| Method | Training 282 days | Hold-out 84 days | Forward chaining 198 days |
|---|---|---|---|
| 7-day average → scheduling | 95.1 / 94.4 | 97.0 / 96.8 | 95.1 / 95.0 |
| Transformer, MSE (`tf_03`) | 95.9 / 95.7 | 95.7 / 95.5 | 95.3 / 95.5 |
| Transformer, SPO+ (`tl_spo`) | 96.3 / 96.1 | 96.9 / 95.8 | 95.7 / 95.1 |
| **Final blend** | **96.5 / 96.5** | **97.5 / 97.5** | **96.1 / 96.5** |
| Final blend, nested score | 96.41 / 96.43 | – | – |
| Current-day prices perfectly guessed + daily scheduling | 98.77 / 99.02 | – | – |

*Hold-out 84 days (US dollars). The intervals are 95% confidence intervals of a paired 7-day block bootstrap (2,000 times) [12].*

| | Lossless | Lossy |
|---|---|---|
| Perfect-foresight oracle | 32,645 | 29,971 |
| 7-day average | 31,675 | 29,007 |
| `tf_03` | 31,237 | 28,612 |
| Final blend | 31,825 | 29,210 |
| Final blend − 7-day average | +149 [−11, +303] | +203 [+54, +352] |
| Final blend − `tf_03` | +587 [+54, +1,629] | +598 [+112, +1,532] |

*Hidden test (leaderboard). Each row has only one more change than the previous row; the last lossless row added clipping and fine-tuning at the same time.*

| | Lossless | Lossy |
|---|---|---|
| Blend trained only on 2024 | 84,434.28 | 73,447.50 |
| + Online bias correction | +134.46 | +157.28 |
| + Error clipping | (together with the next row) | +42.15 |
| + In-evaluation fine-tuning | +399.23 | – |
| **Final** | **84,967.97 (#1)** | **73,646.93 (#1)** |
| 2nd place (Earth, Wind & Wire) | 84,738.91 | 73,618.79 |
| Gap | +229.06 (0.27%) | +28.14 (0.04%) |

![](../docs/img/en/results_overview.png)

*Revenue ladder on the training data and the test leaderboard.*

On the training data, after removing the optimistic bias caused by model selection, the revenue of the lossless blend model is close to that of the best single member, and the lossy blend model still adds about 100 US dollars. The lossless and lossy revenues of the seven-day average are 89,171 and 79,460 US dollars respectively, those of the final blend model are 90,424 and 81,241 US dollars, and those of the oracle are 93,717 and 84,146 US dollars.

![](../report/figures/fig1_headroom.png)

![](../report/figures/team5_holdout.png)

*Top: upper bounds and baselines on the training data. Bottom: the amount earned above the 7-day average on the hold-out set and the 95% confidence intervals.*

### 5.2 Feasibility

Local verification covers 366 days and both batteries; with initial states of charge of 0, 1.3, 2.5, 4.9, and 5.0 MWh, all meet the feasibility requirements, with a tolerance of $10^{-7}$.

Feasibility verification uses an independently written data-reading program and battery equations, which do not share implementations with the main program. The packaged replay on the 84-day hold-out set also confirmed that the schedules under arbitrary initial state of charge are feasible. In the hidden test, both batteries successfully obtained scores, and the evaluator did not report infeasibility or timeouts.

### 5.3 Runtime

| | Lossless | Lossy |
|---|---|---|
| Local, entire 366 days (limited to 4 CPUs) | 5.2 s | 9.3 s |
| Local, slowest day | 0.33 s | 0.06 s |
| Local, average per day | 0.014 s | 0.025 s |
| Local, peak memory | 0.5 GB | |
| Gradescope, time budget used | 0.0% | 0.1% |
| Gradescope, slowest day | 0.184 s | 0.163 s |
| Local, final lossless (including fine-tuning), 366 days | 573 s | – |
| Local, final lossless, slowest day / memory | 1.8 s / 1.7 GB | – |

For this part, the handout originally set the time limit at $30 \times D$ seconds; the latest course announcement adjusted it to 40 minutes per run, 4 CPUs, and 6 GB of memory.

The computation time is mainly consumed by the scheduling solver rather than neural network inference, so model quantization brought no speedup. Online bias correction only needs to perform a small number of vector operations each day and did not add measurable execution time. Fine-tuning is the largest extra cost; local testing used 24% of the 40-minute time limit, but still did not trigger the time protection mechanism.

### 5.4 Performance Under Different Market Conditions

*Training data 10 folds, final blend (without online correction), average of 2 seeds.*

| Period (2024) | Lossless % oracle | Lossless vs. 7-day average (\$) | Lossy % oracle | Lossy vs. 7-day average (\$) |
|---|---|---|---|---|
| 1/1–1/28 | 94.0 | +73 | 92.8 | +277 |
| 1/29–2/25 | 98.7 | +62 | 98.6 | +135 |
| 2/26–3/24 | 97.4 | +281 | 96.5 | +286 |
| 4/22–5/19 | 96.2 | +117 | 96.8 | +176 |
| 5/20–6/16 | 94.5 | +218 | 95.0 | +234 |
| 6/17–7/14 | 96.4 | +199 | 97.9 | +129 |
| 8/12–9/8 | 98.6 | +42 | 98.8 | +143 |
| 9/9–10/6 | 97.0 | +121 | 97.0 | +144 |
| 10/7–11/3 | 94.8 | +156 | 94.6 | +188 |
| 12/2–12/31 | 97.5 | −18 | 97.8 | +69 |
| Total | 96.49 | +1,253 | 96.55 | +1,781 |

Among the 20 combinations of market condition and battery type, the final blend model outperformed the seven-day average in 19; the only exception is the lossless battery in December, with revenue reduced by 18 US dollars, which is still within the range of experimental noise. January, May–June, and October are the periods that are harder to forecast, with revenue ratios all below 95%. The revenue gap is mainly concentrated on a few spike days; the worst 10% of dates account for 44% and 39% of the gap relative to the daily perfect schedule for the lossless and lossy batteries respectively. For example, the price spike on 8/5 appeared at hour 19; tf_03 scheduled discharging at hours 19 and 20 and missed hour 18, causing that day's revenue to decrease by about 360 US dollars.

The three blocks of the hold-out set are relatively easy to forecast; the seven-day average baseline reaches 97.0% on the hold-out set and 95.1% on the training data. In the price level stress test on the training data (prices ×0.7, ×1.5, +20, +50), the gain of the final blend model relative to the seven-day average was positive in all cases; the weakest case is the lossy battery under the +50 setting, with a gain of 383 US dollars. Estimated from the lossless purchase quantity in the hidden test, the test period is about 367 days, and the revenue per MWh is about 0.70 times that of the training data, indicating that the arbitrage spread may be smaller.

![](../report/figures/team7_stress.png)

![](../report/figures/team8_forward.png)

*Top: price level stress test. Bottom: forward chaining 198 days.*

### 5.5 The Reversal During the Test Period: Causes and Intuition

The revenue improvement in the hidden test did not come from changing the model architecture, the blend weights, or the scheduler, but from three online adjustment mechanisms that use the electricity prices already published during evaluation, so that the forecast gradually adapts to the distribution of the test data.

All models were initially trained only with the training data, while the hidden test is another undisclosed period, estimated at about 367 days, with a spread about 0.7 times that of 2024. The model may produce persistent systematic bias during the test period, for example repeatedly overestimating the electricity price of a specific hour. And because the model has learned the data of adjacent weeks, such bias is less obvious on the training data. Therefore, the improvements to the 2024 model after the third stage mostly fell within the noise range. Based on the course rule allowing model updates during evaluation, this study uses newly published data to handle such cross-period bias.

The online bias correction we use is: for example, if the model persistently overestimates the hour-18 electricity price by 10 US dollars, the average error of the most recent five days is +10, and the current day's hour-18 forecast is reduced by 0.25 × 10.

The correction magnitude only adopts one quarter of the average error, to reduce the influence of short-term noise. The revenue gain of the lossy battery is larger (+157 vs. +134 US dollars). A possible reason is that the lossy battery needs a sufficient spread to offset the charging and discharging losses, and errors in the price level may directly change the cycling decisions, while the lossless battery is mainly affected by the identification of high- and low-price periods.

A price spike at a specific hour on a single day may cause a forecast error of hundreds of US dollars. If its influence is not limited, that error may continue to raise the forecast price for the same hour over the following five days. And since price spikes rarely occur consecutively, limiting the error to within $\pm c$ can retain the information of the abnormal event while limiting its influence.

Clipping only makes a difference when a large error has occurred in the most recent five days (about 5% of the dates in the training data), so the overall effect is small; the lossy battery increased by 42 US dollars. When applied alone to the lossless battery, the local revenue instead decreased by 66 US dollars. One possible explanation is that the lossy battery is more sensitive to a price shift in a single hour, and may therefore schedule cycles that originally had no economic benefit; the lossless battery is mainly affected when the relative relationship of prices changes.

Bias correction uses a fixed correction method for each hour, and cannot adjust according to whether the current day is a weekday, a weekend, or other market conditions. However, the forecast bias during the test period may be related to the input features, for example a change in the relationship between net load and electricity price. Fine-tuning updates the network parameters with new data, enabling the correction to change with the current day's inputs. For the lossless battery, the main value of fine-tuning lies in improving the forecast of the relative relationship of prices across different periods, thereby improving the charging and discharging decisions.

Local experiments show that the greater the time distance between the training data and the evaluation block, the more beneficial fine-tuning usually is. Under the same block, price ×0.7 setting, the gains in order are +3, +31, +30, +44, and +60 US dollars per 28 days. Conversely, on the training folds where the model had learned the data of adjacent weeks, revenue decreased by 17.6 US dollars per 28 days, and the full-year replay on the training data also decreased by 194 US dollars. To simulate the situation of an outdated model, the forward members were used for a continuous replay of 84 days, with an average increase of 17.4 US dollars per 28 days, and seven of the nine blocks were positive. When extended to 196 days, after day 84 there was still an average increase of 14.4 US dollars per 28 days, so in the end fine-tuning was not stopped midway.

The correlation coefficient of the adjustment directions of fine-tuning and bias correction is +0.43, showing that the biases the two correct partially overlap. On the training folds the two are substitutes, but in the long replays they can jointly bring gains. The revenue improvement is concentrated on a few dates; the gain of the first ten days is 1.5 times the total gain, and the remaining dates combined are negative. Converting the long replay results to the test scale, the original estimated gain was about 226 US dollars (the five replays are each +161 to +347 US dollars); the actual test gain was 399 US dollars, which still falls within the range of single-block results (−210 to +770 US dollars).

The above results are consistent with the explanation that the model was relatively outdated during the test period, but a single test is insufficient to prove this hypothesis. Because the lossless battery's clipping and fine-tuning were submitted together, the contributions of the two cannot be independently identified from the hidden test; the local results show that the gain may come mainly from fine-tuning. The advantages of the two batteries relative to second place are only 0.27% and 0.04%, among which the lossy battery's gap of about 28 US dollars is below the difference scale that local experiments can identify. Therefore, these mechanism explanations should be regarded as post-hoc inferences, most of which have not yet been verified by independent experiments.

### 5.6 Modeling Challenges

One of the important challenges of this study is that forecast error and decision revenue are not consistent. Many models forecast more accurately, with an MAE (7.0–8.6) lower than the seven-day average (10.6), but their revenue was instead lower. Compared with MAE, revenue has a stronger association with the hit rate of the two highest-price and two lowest-price hours. For example, the MAE of tl_spo is about twice that of tf_03 (13.8 vs. 6.8), but its extreme price hit rate and revenue are both higher.

In addition, the seven-day average baseline already reaches about 95% of the oracle revenue, and the room for improvement is at most about 4,500 US dollars. The revenue difference of 100–200 US dollars caused by changing random seeds is of the same order of magnitude as the effects of many design changes. However, selecting the best setting with the same two seeds that are used to score it may still cause the winner's curse; for example, after adding a third seed, the gain dropped from 140 US dollars to 91 US dollars. Forward-chaining validation also shows that cross-period distribution drift may weaken the model's advantage, and the expected gain for another year can only be estimated as 0–1%.

![](../report/figures/fig2_mae_vs_revenue.png)

*The relationship between price error (MAE) and revenue.*

### 5.7 Computational Challenges

The lossy battery scheduling is a non-convex MILP, but since each day only contains 24 hours and 24 binary variables, the HiGHS daily solve time is below 0.1 seconds. Each training update of DFL requires solving the schedule; calling the LP solver one by one is costly and inconvenient for batch computation, so GPU grid DP was used instead. Floating-point differences between GPU and CPU may change individual LP decisions, causing revenue differences of 0.5–3 US dollars; the related differences have all been traced.

The first-stage experiments involved 88 settings (68 neural settings × ten folds × two seeds, 1,360 training runs in total, plus 20 ridge/LightGBM controls × ten folds); the second stage included 413 candidate settings and 3,226 refinement settings.

### 5.8 Important Design Choices

*Effective designs (training data 282 days, lossless / lossy)*

| Design | Controlled experiment |
|---|---|
| Hourly readout | Decoder or flattened output all 82k–87k, lower than the 7-day average 89,171 |
| SPO+ training | Same architecture, +372 / +322 over MSE, positive on 8/10 and 9/10 folds; hold-out +409 [+10, +1,152] / +89 [+35, +160] |
| Matched surrogate battery efficiency | On MLP, lossy trained with $\eta = 0.95$ gives 1,245 more |
| Cross-objective blend | +153 / +379 over the best single (`tl_spo`); about 2% more than `tf_03` on the hold-out set |
| Online correction | Local long-horizon continuous replay +264 / +218 (3 of 4 runs positive, within noise); on the test +134 / +157 |
| Error clipping (lossy) | Locally only makes a difference on about 5% of days; on the test +42 |
| In-evaluation fine-tuning (lossless) | Negative on the training folds; +17.4 per 28 days on stale-model long runs; on the test, combined with clipping, +399 |

*Directions that did not help (training data 282 days)*

| Direction | Result |
|---|---|
| Directly learning the schedule | 87,499 / 78,053, lower than the 7-day average |
| Diffusion model scenarios | 87,100 / 77,921; significantly worse on the hold-out set |
| Multi-day planning | Cross-day room only about 1%; forecasting tomorrow was actually worse |
| Reinforcement learning (PPO) | 85,172 / 75,386, about 4,000 less than the 7-day average |
| CNN, imaging (GASF) | The best ties with `tf_03`; GASF is the worst |
| Merging 4 hours into one token | 1,100–2,000 less (spikes smoothed out) |
| MoE, date embedding | Within noise or worse |
| 96 hyperparameter sets | None exceeded the noise scale of `tl_spo` |
| Terminal value, conservative scheduling, daily retraining | None was better |

The forecast error correlation coefficients among the four neural network members are 0.82–0.95, while those with the same-day-type average are only 0.54–0.68, showing that the latter provides more different forecast information. The revenue differences among the neural network members are still within the noise range, so it cannot be determined which member is the most important. The revenue change from adding the hour sin/cos features alone is +14 / −246 US dollars, which does not show that this feature itself has a clear benefit.

Other in-evaluation experiments show that at a learning rate on the order of $10^{-5}$ the improvement is insufficient (+14 US dollars); fine-tuning only the small model or fine-tuning once every four days was also less effective. Additionally adding a turning-point model that judges buy, sell, or no operation all caused negative revenue changes.

![](../report/figures/team3_loss.png)

![](../report/figures/team2_families.png)

*Top: the same network, different training objectives. Bottom: the best setting of each method family on the training data.*

### 5.9 Dataset Identification

| Data | Use |
|---|---|
| Training data 282 days (10 blocks) | Training, model selection, weight selection; the numbers of the 10-fold cross-validation |
| Hold-out set 84 days (blocks 3, 7, 11) | Viewed only twice; the second time participated in the decision to switch to the current blend |
| Forward chaining 198 days | A check within the training data sorted by time, not new data |
| Stale long runs | Forward members run continuously for 84–196 days, simulating "the model is very old"; blocks reused, not new data |
| All 366 days | Final model retraining; replaying on it is only in-sample |
| Hidden test | Leaderboard score |

## 6 Conclusion

The results of this study show that in the battery arbitrage problem explored, the training objective and the output layer design are more important than the model size. A small cross-objective blend is the only change in the experiments that stably outperformed single models. The revenue upper bound is mainly limited by the current day's electricity price forecast error rather than the planning method; even if the error were halved, the revenue ratio would only increase by about two percentage points. The final ranking in the hidden test mainly came from the adjustments during evaluation; the versions trained using only the training data fell behind under both battery settings. This also shows that same-year validation has difficulty fully reflecting the benefit of cross-period adaptation, which needs to be evaluated by simulating scenarios of model staleness.

This study still has several limitations. All local evaluations use the training data, and the forward-chaining results show that the cross-year advantage may shrink. The hold-out set was examined twice, and the revenue improvement is mainly concentrated on a few spike days. The blend weights are fixed and cannot adjust with the market state, and a learned gate failed to surpass the fixed weights. The benefits of online correction and fine-tuning locally mostly fall within the noise range or depend on specific settings, and the gain in the hidden test is also only a single observation. In addition, when the model is not obviously outdated, fine-tuning may reduce revenue, so it may not be beneficial in a test period similar to the training-data year.

Future work could use the forecast errors already published during evaluation to dynamically estimate the clipping threshold, replacing the current fixed threshold set from the training data, and build a mechanism for judging the degree of model staleness, fine-tuning only when persistent bias appears. If multi-year data can be obtained, cross-year distribution drift can be directly tested, and larger models or reinforcement learning methods can be explored. Increasing computing resources and the number of random seeds also helps reduce experimental noise and identify revenue differences below 100 US dollars. How to directly learn the price ranking of the spike periods, rather than the electricity price itself, remains a question worth studying; this study tried a ranking loss, but did not succeed.

## Team Contributions

This study was completed jointly by Ting-Kuan Yan and Yi Liu. The two team members jointly participated in problem analysis, model design, experiment execution, result evaluation, and program implementation, and jointly decided the research direction and completed each task.

## AI Assistance Statement

This study used Claude (Anthropic) as an AI assistance tool to help understand technical concepts such as decision-focused learning, SPO+, and mixed-integer programming, and to support the writing and debugging of the data processing, model training, and evaluation scripts and of the two scheduling programs. AI was also used for experiment execution and recording, statistical analysis, and model selection, and the early-project Exp01–09 also used AI assistance. All team members have reviewed the research methods and code, and take responsibility for the correctness of the research claims, the experimental results, and the references.

## References

[1] P. L. Donti, B. Amos, J. Z. Kolter. Task-based end-to-end model learning in stochastic optimization. *NeurIPS*, 2017.

[2] A. N. Elmachtoub, P. Grigas. Smart "predict, then optimize". *Management Science*, 68(1):9–26, 2022.

[3] J. Mandi, J. Kotary, S. Berden, M. Mulamba, V. Bucarey, T. Guns, F. Fioretto. Decision-focused learning: foundations, state of the art, benchmark and future opportunities. *Journal of Artificial Intelligence Research*, 80, 2024.

[4] Q. Berthet, M. Blondel, O. Teboul, M. Cuturi, J.-P. Vert, F. Bach. Learning with differentiable perturbed optimizers. *NeurIPS*, 2020.

[5] B. Tang, E. B. Khalil. PyEPO: a PyTorch-based end-to-end predict-then-optimize library for linear and integer programming. *Mathematical Programming Computation*, 2024. doi:10.1007/s12532-024-00255-x.

[6] F. Al Taha, E. Bitar. When are lossy energy storage optimization models convex? arXiv:2403.14010, 2024.

[7] A. R. Chenreddy, E. Delage. End-to-end conditional robust optimization. *UAI*, PMLR 244:736–748, 2024.

[8] C. Yeh, N. Christianson, A. Wu, A. Wierman, Y. Yue. End-to-end conformal calibration for optimization under uncertainty. *TMLR*, 2025.

[9] J. Lago, G. Marcjasz, B. De Schutter, R. Weron. Forecasting day-ahead electricity prices: a review of state-of-the-art algorithms, best practices and an open-access benchmark. *Applied Energy*, 293:116983, 2021.

[10] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, I. Polosukhin. Attention is all you need. *NeurIPS*, 2017.

[11] I. Loshchilov, F. Hutter. Decoupled weight decay regularization. *ICLR*, 2019.

[12] H. R. Künsch. The jackknife and the bootstrap for general stationary observations. *Annals of Statistics*, 17(3):1217–1241, 1989.

[13] Q. Huangfu, J. A. J. Hall. Parallelizing the dual revised simplex method. *Mathematical Programming Computation*, 10:119–142, 2018.

[14] P. Virtanen et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, 17:261–272, 2020.

[15] A. Paszke et al. PyTorch: an imperative style, high-performance deep learning library. *NeurIPS*, 2019.
