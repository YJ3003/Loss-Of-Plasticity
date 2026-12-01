# Experimental Methodology (Evolving)

## 1. Dual-Engine Research Architecture

- **Transparent Reference Engine (`src/`):** Pure Python + NumPy implementation of forward propagation, MSE/BCE losses, manual chain-rule backpropagation, numerical gradient checking, vanilla gradient descent, and general-purpose activation statistics/similarity matrices. Preserved intact as an exact mathematical reference.
- **PyTorch Research Engine (`research/`):** Scalable training, dataset, reproducibility, and continual-learning benchmark infrastructure supporting CPU and Apple Silicon MPS (plus CUDA where available).

## 2. Reproducibility Protocol

- Fixed 32-bit integer seeds configured via `research.reproducibility.set_seed` across Python `random`, NumPy, and PyTorch.
- Deterministic PyTorch algorithm mode (`warn_only=True`) enabled by default for single-machine repeatability, acknowledging that bit-exact reproducibility across distinct hardware backends or software versions is not guaranteed.
- Device selection (`auto` -> CUDA -> MPS -> CPU) paired with explicit device synchronization (`synchronize_device`) around timed training/evaluation blocks.

## 3. Continual Learning Task Protocol (Established in Milestone 8)

### Permuted MNIST (`research/datasets/permuted_mnist.py`)

- **Base Dataset:** Conventional MNIST split (`60,000` train / `10,000` test, `10` classes `0..9`), normalized with `mean=(0.1307,)`, `std=(0.3081,)`.
- **Task Sequence (`TaskSequence` of `ContinualTask`):**
  - **Task 0:** Unpermuted original MNIST pixel ordering (`identity` permutation `[0, ..., 783]`).
  - **Tasks `1 .. T-1`:** Fixed random permutations over the `784` pixel indices generated deterministically from `np.random.SeedSequence([seed, task_index, salt])` and verified distinct across all tasks via SHA-256 permutation digests.
  - **Consistency:** Both training and test datasets for task `t` share the exact same permutation index tensor and reference the shared base MNIST datasets without duplicating pixel data in memory.
  - **Labels:** Unchanged (`0..9`) across all tasks.

## 4. Sequential Continual Learning Baseline Protocol (Established in Milestone 9)

- **Purpose:** Establish a conventional sequential-learning baseline on Permuted MNIST before introducing neuron-level diagnostics, loss-of-plasticity (LoP) metrics, or neuron recycling.
- **Model & Initialization:** Fresh `BaselineMLP` (`784 -> 256 ReLU -> 10` logits) initialized with `seed=42`, trained with `nn.CrossEntropyLoss` and `torch.optim.SGD(lr=0.05)` (`batch_size=64`, `test_batch_size=256`, `epochs_per_task=5`, `num_tasks=5`). Neither model parameters nor optimizer are reset between tasks.
- **Metric Consistency:** Every epoch evaluates `train_loss` and `train_accuracy` using `evaluate_model` (`eval()` + `torch.no_grad()`) on the frozen end-of-epoch weights (`end_of_epoch_eval`), matching the exact model state used for `test_loss` and `test_accuracy` while also preserving `online_train_loss` and `online_train_accuracy` from `train_one_epoch`. Training throughput (`train_samples / train_duration_sec`) strictly excludes evaluation time.
- **Cross-Task Evaluation & Accuracy Matrix:** After completing each training stage $k \in \{0, \dots, T-1\}$, the model is evaluated on all task test sets $i \in \{0, \dots, T-1\}$ producing $A_{k, i}$ and $L_{k, i}$, explicitly tagged as `"past"` ($i < k$), `"current"` ($i = k$), or `"future"` ($i > k$). Future unseen task scores are never interpreted as retention.
- **Descriptive Forgetting Metric:** For each task $i$:
  $$F_i = \max_{k \in \{i, \dots, T-1\}} A_{k, i} - A_{T-1, i}$$
  Reported per task and averaged across prior tasks $0 \dots T-2$ (`mean_forgetting_prior_tasks`). This measures descriptive retention/forgetting only and is **not** a measure of loss of plasticity.

## 5. Observational Neuron Activity Diagnostics Protocol (Established in Milestone 10)

- **Purpose:** Instrument hidden-layer ReLU activity (`784 -> 256 -> 10`) across sequential Permuted MNIST stages without modifying training behavior, parameters, gradients, or optimizer state.
- **Diagnostic Sampling:** Before training, `sample_diagnostic_indices` selects a fixed deterministic subset of `1,000` test examples per task (using `np.random.default_rng(np.random.SeedSequence([sampling_seed, task_index]))` without replacement, sorted ascending). Labels are never used in diagnostics, and diagnostic examples are never used for training.
- **Checkpoint-Based Extraction:** After each completed stage $k$, the saved stage checkpoint is loaded into `eval()` + `torch.no_grad()` mode (`collect_hidden_activations` via a temporary forward hook on `model.activation`) and evaluated on the diagnostic subsets of all 5 tasks (past, current, and future). Future-task diagnostics are strictly observational and never influence training or checkpoint selection.
- **Per-Neuron & Layer Definitions (`research/analysis/neuron_diagnostics.py`):**
  - Mean activation: $\mu_j = \frac{1}{N}\sum_{n=1}^N A_{n,j}$
  - Population standard deviation (`ddof=0`): $\sigma_j = \sqrt{\frac{1}{N}\sum_{n=1}^N (A_{n,j} - \mu_j)^2}$
  - Activation rate: $r_j = \frac{1}{N}\sum_{n=1}^N \mathbf{1}[A_{n,j} > 0]$
  - Operational dormancy indicator: $d_j = \mathbf{1}[r_j \le \tau]$ with default $\tau = 0.01$ (`1%`, configurable)
  - Additional stats: nonzero count, min, median, max activation, plus layer-level dormant count/percentage and distributions.
- **Interpretive Safeguards:**
  - Dormancy is an operational criterion and is **not** equivalent to redundancy.
  - Activation is **not** equivalent to functional usefulness.
  - These diagnostics do **not** establish loss of plasticity (LoP) or any causal link between dormant neurons and LoP.
  - Test-set activation diagnostics are strictly observational and must not influence model training.

## 6. Loss-of-Plasticity Probing Protocol (Established in Milestone 11)

- **Operational Research Question:** *Does accumulated continual-learning history affect a neural network's ability to learn an identical, previously unseen probe task, compared with a freshly initialized model trained under the same conditions?*
- **History Sequence:** Standard 5-task Permuted MNIST sequence (`H0..H4`, `history_seed=42`, `5` epochs/task, `784 -> 256 ReLU -> 10`, `SGD(lr=0.05)`, `batch_size=64`, `test_batch_size=256`).
- **Dedicated Probe Task (`permuted_mnist_probe`):** Built via `build_permuted_mnist_probe_task` (`probe_seed=10042`, `sha256=470077d38c94...`), verified distinct from all 5 history permutations, sharing the base MNIST train/test splits and normalization, never included in history training, and held constant across all stages.
- **Stage-by-Stage Paired Evaluation (`research/training/plasticity_probe.py`):**
  1. After each history stage `H_k`, save the history checkpoint and preserve global RNG states.
  2. Load an isolated copy of `H_k`'s checkpoint, attach a fresh `SGD` optimizer, and train for a fixed 5-epoch probe budget (`experienced` condition).
  3. Independently initialize a brand-new `BaselineMLP` with `fresh_init_seed=42` (`fresh_seed_mode="fixed"`) and train it on the exact same probe task and mini-batch shuffle order (`fresh_reference` condition).
  4. Record epoch `0..5` frozen `end_of_epoch_eval` train/test loss & accuracy (plus online mini-batch train metrics), learning gain (`final_test_acc - initial_test_acc`), fixed-budget gap (`exp_final_acc - fresh_final_acc`), and predefined threshold attainment (`0.90`, `0.95`, `0.97`, explicitly marked `not_reached` / `null` if unmet).
- **Interpretive Safeguards:** Neither a negative nor a positive fixed-budget gap in a 5-task pilot proves or disproves LoP in general; learning gain depends on initial accuracy, and probe evaluation is strictly isolated from history training and checkpoint selection.

## 7. Protocol Validation & Multi-Metric Plasticity Evaluation (Established in Milestone 12)

- **Accelerator RNG State Isolation Fix:** `_on_stage_complete` in `research/training/plasticity_probe.py` saves and restores `torch.mps.get_rng_state()` and `torch.cuda.get_rng_state_all()` alongside Python, NumPy, and CPU Torch RNG states whenever seeding isolated probe runs.
- **Disambiguated Probe Metrics (`research/analysis/plasticity_metrics.py`):**
  - **Normalized Trapezoidal AUC:** $\text{AUC}(B) = \frac{1}{B} \sum_{t=0}^{B-1} \frac{a_t + a_{t+1}}{2}$ over probe epochs `0..B`.
  - **Post-Start Mean Accuracy:** $\frac{1}{B} \sum_{t=1}^{B} a_t$ across epochs `1..B`, removing Epoch-0 baseline distortion (`experienced` Epoch-0 accuracy starts higher at `11.8%–15.1%` while Epoch-0 loss rises from `3.15` to `6.29`, confounding raw `final - initial` gain).
  - **Early Speed & Sub-Epoch Checkpoints:** `epoch_1_accuracy` and `evaluate_sub_epoch_probe` at mini-batch steps `(0, 25, 50, 100, 200, 400, 938)` to inspect optimization prior to Epoch-5 ceiling compression (`>97.6%`).
  - **Selective Stage Probing & Multi-Seed Paired Stats:** `probe_stage_indices` restricts expensive probes to chosen checkpoints (e.g., `H0, H4, H9`), and `summarize_paired_differences` computes Student-$t$ `95% CIs` across paired runs while flagging `n < 5` as exploratory only.
- **Validation Report:** Full audit findings, sensitivity analyses (`width=64`, `10` history tasks, budget truncation `B=1..5`, sub-epoch trajectories), exploratory `n=3` statistics, and pre-M13 requirements are recorded in [`milestone_12_validation_report.md`](milestone_12_validation_report.md).

## 8. Calibrated Benchmark Protocol Selection (Milestone 13)

- **Multi-Benchmark & Optimizer Infrastructure:** Added [`research/datasets/label_permuted_mnist.py`](../../research/datasets/label_permuted_mnist.py) (`LabelPermutedMNISTConfig`, `LabelPermutedImageDataset`, `build_label_permuted_mnist`, `build_label_permuted_mnist_probe_task`) and shared `create_optimizer` / `optimizer_name` (`"sgd" | "adam"`) across [`baseline.py`](../../research/training/baseline.py), [`continual.py`](../../research/training/continual.py), [`plasticity_probe.py`](../../research/training/plasticity_probe.py), and [`plasticity_metrics.py`](../../research/analysis/plasticity_metrics.py).
- **Calibrated Primary Regime:** Following controlled pilot comparison across `20`-task Permuted MNIST (`SGD lr=0.05`), `10`-task Label-Permuted MNIST (`SGD lr=0.05`), and `10`-task Permuted MNIST (`Adam lr=0.001`), **`10`-task Permuted MNIST with `Adam(lr=0.001)` (`BaselineMLP 784->256->10`, probing `H0, H4, H9` plus Epoch-1 sub-epoch steps `0, 25, 50, 100, 200, 400, 938`)** is selected as the primary candidate regime, with `10`-task Permuted MNIST (`SGD lr=0.05`) retained as the matched optimizer control. In probes, both `experienced` and `fresh_reference` instantiate a fresh probe optimizer (`m=0, v=0` for `Adam`) so learned weight-state plasticity is isolated cleanly.
- **Validation Report:** Full 20-section analysis, 10-criterion scoring, sub-epoch trajectories, and proposed confirmatory `n >= 5` experimental protocol are documented in [`milestone_13_benchmark_calibration_report.md`](milestone_13_benchmark_calibration_report.md).

## 9. Confirmatory Multi-Seed & Neuron Correlate Protocol (Milestone 14)

- **7-Source Seed Isolation (`experiments/milestone_14.py`):** Independently derives (`np.random.SeedSequence([14000, r, tag, salt])`) per replicate `r in 1..5`: (1) `history_model_init_seed`, (2) `history_perm_seed`, (3) `history_data_order_seed`, (4) `probe_perm_seed`, (5) `probe_shuffle_seed != probe_perm_seed`, (6) `fresh_init_seed`, and (7) separate fresh probe optimizer instances (`Adam lr=0.001` vs. matched `SGD lr=0.05` sharing replicate tuples `r=1..5` across conditions).
- **Confirmatory Inference (`research/analysis/plasticity_metrics.py`):** Evaluates replicate-level paired `exp - fresh` gaps via Student-$t$ `95% CI` and two-sided $p$-values (`student_t_two_sided_pvalue`, $df=4$), Cohen's $d_z$, exact $2^5 = 32$ sign-flip randomization $p$-values (`exact_paired_sign_flip_test`), seeded percentile bootstrap sensitivity intervals (`deterministic_bootstrap_mean_ci`), and leave-one-out bounds.
- **Observational Parameter & Similarity Diagnostics (`research/analysis/neuron_diagnostics.py`):** `compute_parameter_and_similarity_diagnostics` evaluates read-only weights (`fc1`/`fc2` L2 norms, `fc1.bias`), multi-threshold dormancy (`0, 0.001, 0.01, 0.05`), pairwise cosine/Pearson similarity (`src/neuron_analysis.py`), and spectral effective rank across both `current_task` and `unseen_probe` `1,000`-sample test subsets at `H0, H4, H9`.
- **Protocol & Validation Report:** Preregistered design in [`milestone_14_confirmatory_protocol.md`](milestone_14_confirmatory_protocol.md) and complete confirmatory findings in [`milestone_14_confirmatory_report.md`](milestone_14_confirmatory_report.md).

## 10. Controlled Neuron Recycling Protocol (Milestone 15)

- **Branch-on-Checkpoint Paired Design ([`experiments/milestone_15.py`](../../experiments/milestone_15.py)):** Reuses the `5` verified M14 `Adam(lr=0.001)` `H9` history checkpoints (`source_checkpoint_verified_unchanged=True` via SHA-256) and branches each replicate cleanly using replicate-matched probe data and shuffles across four `BaselineMLP(784->256->10)` arms (`baseline`, `random`, `dormancy`, `similarity`, `k=26/256 ≈ 10.16%`).
- **Selection-Data Safeguards & Slice Recycling ([`neuron_recycling.py`](../../research/training/neuron_recycling.py)):** Selection activations (`1,000` examples = `100`/task × `10` tasks) are gathered exclusively from historical `task.train_dataset` splits (`model.eval()` + `no_grad()`), strictly isolated from test/probe/future data. Arm C enforces strict no-relaxation operational dormancy (`<= 0.01`); Arm D computes mean top-5 finite off-diagonal `|Pearson r|` with explicit constant/NaN exclusion. `reset_hidden_neurons` reinitializes ONLY `fc1.weight[sel, :]`, `fc1.bias[sel]`, and `fc2.weight[:, sel]` matching `nn.Linear` `U(-1/sqrt(fan_in), +1/sqrt(fan_in))` bounds, and `reset_adam_optimizer_state_for_neurons` supports exact slice-level `exp_avg`/`exp_avg_sq` clearing without altering surviving neurons or `fc2.bias`.
- **Report & Protocol:** Preregistered design in [`milestone_15_intervention_protocol.md`](milestone_15_intervention_protocol.md) and complete pilot findings in [`milestone_15_intervention_report.md`](milestone_15_intervention_report.md).

## 11. Phenomenon Validation Probe-Battery Protocol (Milestone 16)

- **Crossed `5 × 5 × 3` Paired Design ([`experiments/milestone_16.py`](../../experiments/milestone_16.py)):** Pauses neuron recycling and evaluates all `5` verified M14 `Adam(lr=0.001)` history replicates across stages `H0`, `H4`, and `H9` (`15` source checkpoints, SHA-256 verified immutable) against a fixed battery of `5` independently generated Permuted MNIST probes (`probe_0..probe_4`, excluded from all `51` prior M14 hashes and M9–M15 seeds).
- **Hierarchical Replicate Inference:** Averages each replicate's `5` probe paired differences first into `n = 5` independent history-replicate summaries before running paired Student-$t$ ($df=4$), exact $2^5 = 32$ sign-flip tests, bootstrap sensitivity CIs, and per-probe heterogeneity diagnostics, accompanied by `3` automated diagnostic plots (`figures/fig1..3*.png`).
- **Protocol & Validation Report:** Preregistered design in [`milestone_16_protocol.md`](milestone_16_protocol.md) and complete phenomenon-validation report in [`milestone_16_report.md`](milestone_16_report.md).

## 12. Comparative Online Intervention Transition & Protocol (Milestone 17)

- **Targeted Method & Protocol Lock ([`milestone_17_transition_and_protocol.md`](milestone_17_transition_and_protocol.md)):** Transitions from phenomenon validation (`M1–M16`) to a locked `4`-arm online sequential continual-learning comparison protocol on `10`-task Permuted MNIST + `Adam(lr=0.001)`:
  1. **Arm A (`Vanilla Backprop`):** Standard sequential baseline (`continual.py`).
  2. **Arm B (`ReDo-Style`, Sokar et al. 2023):** Layer-mean normalized activation magnitude $s_i \le \tau$ (`tau=0.025`, evaluated every `F=250` steps on `N_win=512` recent training samples); incoming `fc1` Kaiming reinit, `fc1.bias=0`, `fc2.weight[:, i]=0`, Adam slice moments zeroed.
  3. **Arm C (`Continual Backpropagation`, Dohare et al. 2024):** Running mean-corrected contribution utility ($\eta=0.99$, maturity `m=500`, fractional rate `rho=1e-4`), age reset, `fc1` Kaiming reinit, `fc1.bias=0`, `fc2.weight[:, i]=0`, Adam slice moments zeroed.
  4. **Arm D (`Proposed Utility + Redundancy`):** Rank-percentile combination $P_i = 0.5(1-\tilde{u}_i) + 0.5\tilde{R}_i$ over mature units (`m=500`, matched rate `rho=1e-4`, evaluated every `F=250` steps on `N_win=512` training samples; constant `NaN` rows receive `R_i=0`), same safe zero-outgoing + Adam-slice reset.
- **Two-Stage Evaluation Policy:** Separate `n=2` pilot (`M19`, bug check & feasibility only; fixed pre-run hyperparameters) from `n=5` confirmatory runs (`M20`) evaluating `H9` `3`-probe mean `Epoch-1` accuracy gap and historical retention.

## 13. Four-Arm Online Intervention Engine & Integration (Milestone 18)

- **Online Intervention Engine ([`online_interventions.py`](../../research/training/online_interventions.py)):** Implements all four locked M17 continual-learning arms for `BaselineMLP(784->256->10)` over historical training batches only (strictly isolated from test/probe/future data):
  1. `vanilla`: Parity sequential baseline (`0` interventions).
  2. `redo`: Rolling historical window (`N_win=512`), every `F=250` steps evaluates `s_i = a_i / a_bar <= 0.025` (`1.0` fallback on zero denominator).
  3. `cbp`: Step-wise EMA mean-corrected contribution utility ($\eta=0.99$), strict maturity protection (`age > 500`), fractional budget accumulator (`rho=1e-4`), evaluated on `F=250` intervals.
  4. `utility_redundancy`: Shared CBP utility/maturity/budget plus rolling-window top-5 `|Pearson r|` proxy (`NaN` zero-variance rows mapped to `R_i=0`), `[0,1]` rank-percentiles, `P_i = 0.5(1 - u_tilde) + 0.5 R_tilde`, and deterministic tie-breaking.
- **Parameter & Optimizer Mechanics ([`neuron_recycling.py`](../../research/training/neuron_recycling.py)):** Extends `reset_hidden_neurons` with `"kaiming_relu"` incoming init, `zero_bias=True`, and `zero_outgoing=True`, paired with `reset_adam_optimizer_state_for_neurons` slice clears (`exp_avg`/`exp_avg_sq` zeroed while preserving Parameter `step` for surviving units).
- **Resumable Runner & Accounting ([`experiments/milestone_18.py`](../../experiments/milestone_18.py)):** Logs `intervention_events.csv`, full-cadence `interval_accounting.csv`, atomic `intervention_resume_state.pt` stage checkpoints, disjoint `pilot` (`19,000`) / `confirmatory` (`20,000`) seed plans verified collision-free against M9–M16, and complete offline verification in [`milestone_18_implementation_report.md`](milestone_18_implementation_report.md).

## 14. Controlled Pilot Validation Protocol Outcome (Milestone 19)

- **Pilot Bundle ([`results/milestone_pilot_20261130T161223Z/`](../../results/milestone_pilot_20261130T161223Z/manifest.json)):** Executed all `8` arm-replicates (`vanilla`, `redo`, `cbp`, `utility_redundancy` × `2` replicates, `103.2 min` active on `mps`) under the locked M17 protocol (`ce718952eb8e32a2066bfee3c7831bdc040ec0ee`, `0` failed runs, `0` non-finite metrics) and verified exact `--resume` bundle skip (`1.202s`, byte-identical `manifest.json`).
- **Pilot Readiness Findings ([`milestone_19_pilot_report.md`](milestone_19_pilot_report.md)):** Confirmed `CBP` (`1,131` resets) vs. `Utility + Redundancy` (`1,128` resets) diverge strongly (`2/1,128` and `12/1,128` positional matches; `234–239` vs. `171–173` unique units recycled) while `ReDo` (`tau=0.025`) cycles at `~11.9x` higher volume (`13,504` / `13,322` resets), yielding descriptive plasticity gains paired with proportional retention trade-offs. Approved `PASS` for M20 confirmatory execution without modifying preregistered settings.

## 15. Confirmatory Four-Arm Comparative Study Outcome (Milestone 20)

- **Confirmatory Bundle ([`results/milestone_20_confirmatory/`](../../results/milestone_20_confirmatory/manifest.json)):** Executed `4 arms × 5 replicates = 20` runs sequentially per arm (`vanilla`, `redo`, `cbp`, `utility_redundancy`, then `--arm all --resume`) at commit `c1bc88f4e9d7dcc67fbb48aed0576a48b22ac113` (`15,143s ≈ 4.21h` on `mps`, `0` failures, `0` non-finite metrics, `0` seed/hash collisions vs M9–M19, byte-identical `--resume` verified).
- **Confirmatory Results ([`milestone_20_confirmatory_report.md`](milestone_20_confirmatory_report.md)):** All three continuous online recycling arms significantly recovered `H9` Epoch-1 probe accuracy vs. `vanilla` (`Utility + Redundancy`: `+1.168 ± 0.225 pp`, $p = 0.00031$; `CBP`: `+0.673 ± 0.180 pp`, $p = 0.00112$; `ReDo`: `+1.364 ± 0.217 pp`, $p = 0.00015$), raising `>=97%` attainment from `3/15` to `12/15` (`CBP`) and `15/15` (`Utility + Redundancy`, `ReDo`). At matched turnover (`1,128` vs `1,131`), `Utility + Redundancy` outperformed `CBP` on `H9` Ep1 (`+0.495 ± 0.125 pp`, $p = 0.00090$) and AUC (`+0.258 pp`, $p = 0.00092$), while rotating across `232–243` unique units and trading `-5.898 pp` historical `seen_tasks_mean` vs `CBP` ($p = 0.0204$) — yet retaining `+5.687 pp` more than `ReDo` ($p = 0.0033$, `12.2x` fewer resets).

## 16. Pending Authorized Follow-Up *(Not Yet Scheduled)*

- Any post-M20 mechanistic/trade-off follow-up (`M21`, e.g. $\alpha$-sweep or utility-gated redundancy protection) awaits explicit authorization.
