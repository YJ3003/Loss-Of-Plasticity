# Experiment Log

## Milestone 01 — Baseline Transparent Forward Pass (`experiments/milestone_01.py`)

- **Date:** 2026-11-25
- **Architecture:** `2 -> 3 -> 1` MLP with sigmoid activations (`TransparentMLP`, `seed=42`)
- **Objective:** Verify deterministic initialization, exact parameter dimensions, programmatic inspection of all forward-pass tensors, and numerical correctness of `Z1`, `A1`, `Z2`, and `Y_hat`.
- **Example Input:** `X = [[0.8, -0.4]]`
- **Status:** Implemented and verified via `experiments/milestone_01.py` and `tests/test_network.py`.

## Milestone 02 — Loss Function Evaluation (`experiments/milestone_02.py`)

- **Date:** 2026-11-25
- **Architecture:** `2 -> 3 -> 1` MLP with sigmoid activations (`TransparentMLP`, `seed=42`, untrained)
- **Objective:** Evaluate Mean Squared Error (MSE) and Binary Cross-Entropy (BCE) per sample and across a 6-example labelled 2D binary dataset without modifying any weights.
- **Status:** Implemented and verified via `experiments/milestone_02.py` and `tests/test_losses.py`.

## Milestone 03 — Manual Backpropagation & Gradient Check (`experiments/milestone_03.py`)

- **Date:** 2026-11-25
- **Architecture:** `2 -> 3 -> 1` MLP with sigmoid activations (`TransparentMLP`, `seed=42`, untrained)
- **Objective:** Compute analytical BCE gradients (`dW1`, `db1`, `dW2`, `db2`) via the chain rule on the 6-example dataset and verify all 13 trainable parameters with central finite-difference numerical gradient checking (`epsilon=1e-6`).
- **Status:** Implemented and verified via `experiments/milestone_03.py` and `tests/test_backpropagation.py`.

## Milestone 04 — Gradient Descent Validation on XOR (`experiments/milestone_04.py`)

- **Date:** 2026-11-25
- **Architecture:** `2 -> 3 -> 1` MLP with sigmoid activations (`TransparentMLP`, `seed=42`)
- **Configuration:** Full-batch gradient descent (`learning_rate=1.0`, `epochs=5000`, `threshold=0.5`, `snapshot_interval=1000`)
- **Objective:** Educational implementation validation confirming that forward pass, BCE loss, manual backpropagation, and gradient descent solve XOR end-to-end (not a benchmark or research claim).
- **Status:** Implemented and verified via `experiments/milestone_04.py`, `tests/test_optimizers.py`, and `tests/test_training.py`.

## Milestone 05 — Neuron Analysis Mathematical Demonstration (`experiments/milestone_05.py`)

- **Date:** 2026-11-25
- **Scope:** Architecture-independent mathematical verification on manually constructed activation matrices (identical, opposite, shifted-magnitude, zero-norm, and constant vectors). Not an empirical redundancy study.
- **Status:** Implemented and verified via `experiments/milestone_05.py` and `tests/test_neuron_analysis.py` (including 256-neuron matrix verification).

## Milestone 06 — PyTorch Environment & MNIST Pipeline Inspection (`experiments/milestone_06.py`)

- **Date:** 2026-11-29
- **Environment:** PyTorch `2.11.0`, torchvision `0.26.0`, Apple Silicon MPS available (`mps: True`, `cuda: False`, selected device `mps`), `seed=42`, `deterministic=True`.
- **Dataset Inspection:** Downloaded MNIST to `data/` (`60,000` train / `10,000` test, `10` classes `0..9`, image shape `(1, 28, 28)` `float32`, normalized with `mean=(0.1307,)`, `std=(0.3081,)` -> train range `[-0.4242, +2.8215]`, train mean `-0.0001`, train std `1.0000`). No model training performed.
- **Status:** Implemented and verified via `experiments/milestone_06.py`, `tests/test_reproducibility.py`, and `tests/test_mnist_pipeline.py`.

## Milestone 07 — PyTorch Baseline MLP on MNIST (`experiments/milestone_07.py`)

- **Date:** 2026-11-29
- **Architecture:** `BaselineMLP` (`784 -> 256 ReLU -> 10`, `203,530` parameters)
- **Configuration:** `SGD(lr=0.05)`, `CrossEntropyLoss`, `epochs=5`, `batch_size=64`, `test_batch_size=256`, `seed=42`, `deterministic=True`, `device=mps`
- **Results:** Initial `train_loss=2.3194` (`14.64%`), `test_loss=2.3185` (`14.54%`) -> Final `train_loss=0.0661` (`98.13%`), `test_loss=0.0751` (`97.70%`); `total_train_time=14.464s` (`20,740.7 samples/s`), `total_eval_time=5.167s`, `total_elapsed=19.631s`.
- **Checkpoint:** Saved to `checkpoints/milestone_07_mnist_mlp.pt` (`799K`, git-ignored).
- **Status:** Implemented and verified via `experiments/milestone_07.py`, `tests/test_baseline_model.py`, and `tests/test_baseline_training.py`.

## Milestone 08 — Continual Learning Task Framework & Permuted MNIST (`experiments/milestone_08.py`)

- **Date:** 2026-11-29
- **Objective:** Build benchmark-agnostic continual learning task/stream abstractions (`ContinualTask`, `TaskSequence`) and a reproducible, zero-copy Permuted MNIST task generator (`PermutedImageDataset`, `build_permuted_mnist`), without training or measuring plasticity yet.
- **Implementation Summary:**
  - Added `research/datasets/tasks.py` for validated task and sequence containers extensible to class-split benchmarks.
  - Added `research/datasets/permuted_mnist.py` using index-based pixel permutations derived from `np.random.SeedSequence([seed, task_index, salt])` with Task `0` fixed to identity and SHA-256 uniqueness enforcement across tasks.
  - Added `experiments/milestone_08.py`, `tests/test_tasks.py`, `tests/test_permuted_mnist.py`, and structured research docs under `docs/research/`.
- **Files Created / Modified:** `research/datasets/tasks.py`, `research/datasets/permuted_mnist.py`, `research/datasets/__init__.py`, `experiments/milestone_08.py`, `tests/test_tasks.py`, `tests/test_permuted_mnist.py`, `docs/research/research_question.md`, `docs/research/methodology.md`, `docs/research/decisions.md`, `results/milestone_08_task_inspection.json`, `README.md`, `docs/ROADMAP.md`, `docs/EXPERIMENT_LOG.md`.
- **Configuration & Seeds:** `benchmark=PermutedMNIST`, `num_tasks=5` (`permuted_mnist_task_00`..`04`), `seed=42`, `normalize=True` (`mean=(0.1307,)`, `std=(0.3081,)`), `data_dir=data/`.
- **Environment:** Python `3.13.12`, NumPy `2.4.4`, PyTorch `2.11.0`, torchvision `0.26.0`, macOS Apple Silicon (`mps` available, `cuda=False`).
- **Verification Findings (`python3 -m experiments.milestone_08`):**
  - All 9 runtime checks passed: Task 0 identity (`784` fixed points, `sha256=b608df37c700...`), distinct non-identity permutations for Tasks 1–4 (`fixed_pts` = `0, 0, 0, 3`), exact reproducibility across runs, different permutations for `seed=43`, identical train/test permutations per task, preserved `(1, 28, 28)` `float32` shape/dtype and integer labels `0..9`, and shared base MNIST dataset references without copying images.
  - Saved structured report to `results/milestone_08_task_inspection.json`.
- **Tests Executed:** Offline suite `python3 -m unittest discover -s tests -v` (`Ran 66 tests in 0.331s` — `64` passed, `2` optional `RUN_MNIST_INTEGRATION=1` tests skipped); live Permuted MNIST check `RUN_MNIST_INTEGRATION=1 python3 -m unittest tests.test_permuted_mnist -v` also verified.
- **Decisions & Limitations:** Used index-based permutation wrappers sharing base MNIST datasets rather than dense `784x784` matrices or full image copies; sequential continual training, plasticity loss, and hardware overhead benchmarks are not yet implemented.

## Milestone 09 — Sequential Continual Learning Baseline on Permuted MNIST (`experiments/milestone_09.py`)

- **Experiment ID:** `milestone_09_20261129T093659Z_seed42`
- **Date (UTC):** `2026-11-29T09:36:59Z`
- **Git Commit:** `unavailable (not a git repository or git unavailable)`
- **Objective:** Establish a conventional sequential supervised baseline across 5 Permuted MNIST tasks without resetting parameters between tasks, measuring cross-task accuracy and descriptive forgetting (not loss of plasticity or recycling).
- **Files Created / Modified:** `research/training/continual.py`, `research/training/__init__.py`, `experiments/milestone_09.py`, `tests/test_sequential_training.py`, `results/milestone_09_20261129T093659Z_seed42/*`, `docs/research/methodology.md`, `docs/research/decisions.md`, `docs/EXPERIMENT_LOG.md`, `docs/ROADMAP.md`, `README.md`.
- **Configuration & Seed:** `BaselineMLP(784 -> 256 ReLU -> 10)` fresh initialization, `CrossEntropyLoss`, `SGD(lr=0.05)`, `num_tasks=5`, `epochs_per_task=5`, `batch_size=64`, `test_batch_size=256`, `seed=42`, `deterministic=True`, `eval_train_end_of_epoch=True`.
- **Environment & Device:** Python `3.13.12`, NumPy `2.4.4`, PyTorch `2.11.0`, torchvision `0.26.0`, macOS Apple Silicon (`device=mps`, `cuda=False`).
- **Verified Results (`results/milestone_09_20261129T093659Z_seed42/summary.json`):**
  - Immediate post-task test accuracy on each newly trained task: T0 `97.69%`, T1 `97.80%`, T2 `97.90%`, T3 `97.79%`, T4 `97.66%`.
  - Final Stage 4 accuracy across Tasks 0..4: `82.09%`, `92.99%`, `94.51%`, `96.59%`, `97.66%` (seen-tasks mean `92.77%`, past-tasks mean `91.55%`).
  - Descriptive Forgetting ($F_i = \max_{k \ge i} A_{k,i} - A_{T,i}$): `F_0=+15.60%`, `F_1=+4.81%`, `F_2=+3.39%`, `F_3=+1.20%`, `F_4=0.00%` (final task, N/A); mean forgetting over prior tasks `0..3` = `+6.25%`.
  - Timings: `total_train_time=74.800s` (`20,053.5 samples/s`), `total_eval_time=80.720s`, `total_elapsed=155.548s`.
  - Checkpoints saved per task under `checkpoints/milestone_09_20261129T093659Z_seed42/task_00..04_*.pt`.
- **Observations & Limitations:** Earlier tasks show measurable forgetting (e.g., Task 0 drops from `97.69%` to `82.09%` after 4 subsequent tasks), whereas immediate accuracy on each new task remained ~`97.7%–97.9%` over this short 5-task pilot. No claims regarding loss of plasticity, neuron dormancy, or hardware comparison are made from this baseline.
- **Tests Executed:** Offline suite `python3 -m unittest discover -s tests -v` (`Ran 70 tests in 0.367s` — `68` passed, `2` optional live MNIST tests skipped).

## Milestone 10 — Neuron Activity Diagnostics During Sequential Learning (`experiments/milestone_10.py`)

- **Experiment ID:** `milestone_10_20261129T094848Z_seed42`
- **Date (UTC):** `2026-11-29T09:48:48Z`
- **Git Commit:** `unavailable (not a git repository or git unavailable)`
- **Objective:** Collect purely observational hidden-layer ReLU diagnostics (256 hidden neurons) across all 5 Permuted MNIST stages and all 5 task test subsets without modifying training behavior or Milestone 9 artifacts.
- **Files Created / Modified:** `research/analysis/__init__.py`, `research/analysis/neuron_diagnostics.py`, `experiments/milestone_10.py`, `tests/test_neuron_diagnostics.py`, `results/milestone_10_20261129T094848Z_seed42/*`, `.gitignore`, `docs/research/methodology.md`, `docs/research/decisions.md`, `docs/EXPERIMENT_LOG.md`, `docs/ROADMAP.md`, `README.md`.
- **Configuration & Sampling:** Identical M9 sequential training (`BaselineMLP(784 -> 256 ReLU -> 10)`, `CrossEntropyLoss`, `SGD(lr=0.05)`, `5` tasks × `5` epochs, `batch_size=64`, `test_batch_size=256`, `seed=42`, `device=mps`); diagnostics on `1,000` fixed test samples/task (`sampling_seed=42`, `seeded_uniform_without_replacement_sorted`), `dormancy_threshold=0.01` (`<= 1%` activation rate).
- **Verified Results (`results/milestone_10_20261129T094848Z_seed42/`):**
  - Training/forgetting matched M9 identically: `final_seen_mean_acc=92.77%`, `mean_forgetting_prior_tasks=+6.25%`.
  - Dormant neuron counts (`out of 256`) by `(stage, eval_task)`: Stage 0: `[0, 0, 0, 0, 0]`; Stage 1: `[0, 0, 0, 0, 0]`; Stage 2: `[0, 1, 1, 0, 0]`; Stage 3: `[0, 0, 1, 5, 0]`; Stage 4: `[0, 0, 1, 4, 0]` (`0.00%–1.95%`).
  - Current-task `mean_activation_rate` / `mean_neuron_activation` across Stages 0..4: `0.5189 / 0.6831` (T0), `0.4537 / 0.5935` (T1), `0.4100 / 0.5185` (T2), `0.3726 / 0.4878` (T3), `0.3614 / 0.4773` (T4).
  - Runtime & overhead: `total_train_time=79.382s`, `total_eval_time=84.472s`, `total_diagnostic_time=0.885s` (`1.12%` of training time).
  - Saved `neuron_metrics.csv` (`6,400` rows, `1.0M`), `layer_summaries.json` (`44K`), `25` compressed `.npz` activation matrices (`(1000, 256)` `float32`, `13M` total), `raw_metrics.json`, `summary.json`, `accuracy_matrix.csv`, and 5 stage checkpoints under `checkpoints/milestone_10_20261129T094848Z_seed42/`.
- **Observations & Interpretation Safeguards:** Observed a downward shift in current-task mean activation rate (`0.5189` → `0.3614`) and low operational dormancy (`<= 1.95%`) across this 5-task pilot. Dormancy is not equivalent to redundancy, activation is not equivalent to usefulness, and these observations do not establish loss of plasticity or a causal link between dormancy and LoP.
- **Tests Executed:** Offline suite `python3 -m unittest discover -s tests -v` (`Ran 75 tests in 0.458s` — `73` passed, `2` optional live MNIST tests skipped).

## Milestone 11 — Loss-of-Plasticity Probing Protocol (`experiments/milestone_11.py`)

- **Experiment ID:** `milestone_11_20261129T100321Z_seed42`
- **Date (UTC):** `2026-11-29T10:03:21Z`
- **Git Commit & Status at Launch:** `9a15dec52b8bc38ae1b3d6959cbb183c91b2c921` (`working_tree_clean=True`, `changes_present_at_launch=False`)
- **Objective:** Measure whether 5 stages of sequential Permuted MNIST history (`H0..H4`) alter a network's 5-epoch learning curve on a fixed, previously unseen Permuted MNIST probe task compared to an independently initialized fresh reference model.
- **Files Created / Modified:** `research/training/plasticity_probe.py`, `research/training/__init__.py`, `research/datasets/permuted_mnist.py`, `research/datasets/__init__.py`, `research/reproducibility.py`, `research/__init__.py`, `experiments/milestone_11.py`, `tests/test_plasticity_probe.py`, `.gitignore`, `results/milestone_11_20261129T100321Z_seed42/*`, `docs/research/methodology.md`, `docs/research/decisions.md`, `docs/EXPERIMENT_LOG.md`, `docs/ROADMAP.md`, `README.md`.
- **Configuration:** History: `5` tasks × `5` epochs (`history_seed=42`); Probe: `permuted_mnist_probe` (`probe_seed=10042`, `sha256=470077d38c94...`, `probe_epochs=5`); Fresh reference: `fresh_init_seed=42` (`fixed`); Shared: `BaselineMLP(784 -> 256 ReLU -> 10)`, `CrossEntropyLoss`, `SGD(lr=0.05)`, `batch_size=64`, `test_batch_size=256`, `deterministic=True`, `device=mps`.
- **Verified Results (`results/milestone_11_20261129T100321Z_seed42/`):**
  - History trajectory matched M9/M10 identically: `final_seen_mean_acc=92.77%`, `mean_forgetting_prior_tasks=+6.25%`.
  - Fresh reference probe (`seed=42`, identical across stages): `init=9.19%` → `final=97.69%` (`gain=+88.50%`, `final_loss=0.0749`; epochs to `0.90/0.95/0.97` = `1 / 2 / 4`).
  - Experienced probe (`init -> final | gain | gap vs fresh | epochs to 0.90/0.95/0.97`):
    - After H0: `14.38% -> 97.92%` (`+83.54%`, gap `+0.23 pp`, epochs `1 / 2 / 2`)
    - After H1: `14.05% -> 98.12%` (`+84.07%`, gap `+0.43 pp`, epochs `1 / 2 / 2`)
    - After H2: `11.96% -> 97.92%` (`+85.96%`, gap `+0.23 pp`, epochs `1 / 2 / 2`)
    - After H3: `14.10% -> 98.05%` (`+83.95%`, gap `+0.36 pp`, epochs `1 / 1 / 2`)
    - After H4: `14.38% -> 97.86%` (`+83.48%`, gap `+0.17 pp`, epochs `1 / 2 / 2`)
  - Timings: `history_train=74.18s`, `history_eval=80.91s`, `probe_total=330.15s`.
  - Saved `raw_metrics.json` (`82K`), `summary.json` (`50K`), `probe_learning_curves.csv` (`11K`, `60` rows), `probe_stage_comparison.csv` (`1.4K`), `accuracy_matrix.csv` (`481B`), and 5 stage checkpoints under `checkpoints/milestone_11_20261129T100321Z_seed42/`.
- **Observations & Limitations:** Over this short 5-task pilot, the experienced model reached `97.86%–98.12%` on the unseen probe (`+0.17` to `+0.43 pp` above fresh reference) and reached `97%` in `2` epochs vs `4` for fresh, while starting at higher initial probe loss (`3.15` → `5.63` vs `2.32`) and showing smaller raw learning gain (`+83.48%`–`+85.96%` vs `+88.50%`). Neither positive nor negative gaps in a 5-task pilot establish or refute general LoP.
- **Tests Executed:** Offline suite `python3 -m unittest discover -s tests -v` (`Ran 79 tests in 0.488s` — `77` passed, `2` optional live MNIST tests skipped).

---

## Milestone 12 — Plasticity Protocol Validation & Experimental Sensitivity (`experiments/milestone_12.py`)

- **Experiment ID:** `milestone_12_20261129T113816Z_validation`
- **Date (UTC):** `2026-11-29`
- **Git Commit:** `0bc42f1553c41296e19e9151250311ebafa05d87` (`main`, `working_tree_clean=True`, `changes_present_at_launch=False`)
- **Command:** `python3 -m experiments.milestone_12`
- **Environment:** `Python 3.13.12`, `torch 2.11.0`, `torchvision 0.26.0`, `numpy 2.4.4`, `device=mps`, total runtime `1942.83s`
- **Code & Audit Changes:** Fixed missing `torch.mps` / `torch.cuda` RNG state save/restore in `_on_stage_complete` (`research/training/plasticity_probe.py`), added `probe_stage_indices` filtering, and created `research/analysis/plasticity_metrics.py` (`compute_curve_metrics`, `compare_probe_curves`, `summarize_across_seeds`, `summarize_paired_differences`, `evaluate_sub_epoch_probe`).
- **Executed Validation & Sensitivity Experiments:**
  - **Budget Truncation (`B=1..5` on M11 `seed=42`):** Experienced-minus-fresh accuracy separation compresses from `+1.93 pp` mean (`+1.69` to `+2.30 pp`) at `B=1` down to `+0.28 pp` mean (`+0.17` to `+0.43 pp`) at `B=5`.
  - **Sub-Epoch Check (`Epoch 1`, `steps 0..938`, `14.67s`):** Within `25` mini-batches (`1,600` samples), `m11_H0` (`85.04%`) and `m11_H4` (`83.24%`) lead `fresh_seed42` (`77.20%`) due to Permuted MNIST warm-start, while `H4` trails `H0` by `-1.80 pp` at `step=25` before converging by `step=400` (`94.76%` vs `94.68%`).
  - **Capacity Stress (`milestone_12_width64_20261129T113831Z_seed42`, `hidden_dim=64`, `491.17s`):** Mean seen accuracy drops to `82.40%` (`18.57%` prior-task forgetting), Epoch-0 probe loss reaches `5.8928`, and Epoch-5 probe gap narrows from `+0.32 pp` (`H0`) to `+0.00 pp` (`H4`: `97.21%` vs `97.21%` fresh).
  - **Extended History (`milestone_12_hist10_20261129T114642Z_seed42`, `10` tasks, `w=256`, probing `H0, H4, H9`, `508.72s`):** Mean seen accuracy drops to `79.68%` (`20.12%` forgetting), Epoch-0 probe loss reaches `6.2942` (`H9`), and `H0`/`H4` match M11 (`97.92%`, `97.86%`) before shrinking to `+0.09 pp` at `H9` (`97.78%` vs `97.69%`, `final_loss=0.0701` vs `0.0749`).
  - **Exploratory Multi-Seed Paired Runs (`n=3` seeds: M11 `42` + M12 `43` `465.52s` & `44` `462.36s`, `probe_seed=10042`):** Across `n=3` at `H4` (`exp - fresh`), `epoch1_accuracy_pct = +1.61 ± 0.66 pp`, `auc_accuracy_pct = +0.97 ± 0.35 pp`, `final_accuracy_pct = +0.23 ± 0.05 pp`, `final_loss = -0.0116 ± 0.0024`, and `learning_gain_pct = -2.06 ± 2.58 pp` (baseline-capped confound). With `n=3`, results are strictly exploratory (`no statistical significance claimed`).
- **Artifacts Saved:** `results/milestone_12_20261129T113816Z_validation/` (`raw_metrics.json`, `budget_sensitivity.csv`, `sub_epoch_probe.csv`, `sensitivity_comparison.csv`, `multiseed_paired_summary.csv`), 4 sub-experiment bundles under `results/milestone_12_*`, and [`docs/research/milestone_12_validation_report.md`](research/milestone_12_validation_report.md).
- **Tests Executed:** Offline suite `python3 -m unittest discover -s tests -v` (`82` offline tests passed across Milestones 1–12; `2` optional live MNIST tests skipped unless `RUN_MNIST_INTEGRATION=1`).

---

## Milestone 13 — Plasticity Benchmark Calibration (`experiments/milestone_13.py`)

- **Experiment ID:** `milestone_13_20261129T122747Z_calibration`
- **Date (UTC):** `2026-11-29`
- **Git Commit:** `48fdd8d0064048acaa5ade1e5998da44552d5b93` (`main`, `working_tree_clean=True`, `changes_present_at_launch=False`)
- **Command:** `python3 -m experiments.milestone_13`
- **Environment:** `Python 3.13.12`, `torch 2.11.0`, `torchvision 0.26.0`, `numpy 2.4.4`, `device=mps`, active runtime `2191.85s` (`seed=42` single-seed controlled pilots across 3 pre-registered candidates)
- **Code & Infrastructure Changes:** Added [`research/datasets/label_permuted_mnist.py`](../research/datasets/label_permuted_mnist.py), shared `create_optimizer` / `optimizer_name` (`"sgd" | "adam"`) across [`baseline.py`](../research/training/baseline.py), [`continual.py`](../research/training/continual.py), [`plasticity_probe.py`](../research/training/plasticity_probe.py), and [`plasticity_metrics.py`](../research/analysis/plasticity_metrics.py), plus offline test suite [`tests/test_label_permuted_mnist.py`](../tests/test_label_permuted_mnist.py).
- **Executed Controlled Pilots (`seed=42`):**
  - **Candidate A (`milestone_13_candA_perm20_sgd_20261129T122747Z_seed42`, `20` tasks Permuted MNIST, `SGD lr=0.05`, probing `H0,4,9,14,19`, `1054.63s` + `20.3s` sub-epoch):** History `seen_mean = 63.18%`, prior `forgetting = 36.34%`. Probe at `H19` stayed slightly above fresh (`97.72%` vs. `97.69%`, `final_gap = +0.03 pp`, `auc_gap = +0.63 pp`, `post_start_mean_gap = +0.68 pp`, `ep1_gap = +2.07 pp`).
  - **Candidate B (`milestone_13_candB_labelperm10_sgd_20261129T124635Z_seed42`, `10` tasks Label-Permuted MNIST, `SGD lr=0.05`, probing `H0,4,9`, `507.97s` + `17.4s` sub-epoch):** History `seen_mean = 16.83%`, prior `forgetting = 89.81%`. Severe Epoch-0 class anti-alignment (`0.27%` at `H4`, initial loss `14.4679`) mixed with positive `fc1` Epoch-1 transfer (`+1.24 pp` at `H9`) and `-0.14 pp` at Epoch 5 (`post_start_mean_gap = +0.29 pp`).
  - **Candidate C (`milestone_13_candC_perm10_adam_20261129T134407Z_seed42`, `10` tasks Permuted MNIST, `Adam lr=0.001`, probing `H0,4,9`, `567.65s` + `23.6s` sub-epoch):** History `seen_mean = 56.79%`, prior `forgetting = 45.21%`. Experienced checkpoints degraded monotonically below `fresh_reference` across `H0 -> H4 -> H9` (`ep1_gap = +0.11 -> -1.04 -> -2.13 pp`, `auc_gap = +0.23 -> -0.22 -> -0.97 pp`, `post_start_mean_gap = +0.02 -> -0.84 -> -1.34 pp`, `final_gap = -0.07 -> -0.43 -> -0.57 pp`, `final_loss_gap = +0.0080 -> +0.0222 -> +0.0386`, `ep_to_0.97: 2 -> 5 -> 5` vs. `2` fresh; `step=25`: `78.67% -> 65.54% -> 62.55%` vs. `84.76%` fresh).
- **Calibration Outcome & Scope Note:** Selected **`10`-task Permuted MNIST + `Adam(lr=0.001)`** (paired with `SGD lr=0.05` control) as the primary calibrated candidate benchmark; multi-seed `n >= 5` confirmatory runs and neuron-level dormancy/redundancy diagnostics remain **Proposed for M14** (`n=1` pilot results do not yet establish statistical significance).
- **Artifacts Saved:** `results/milestone_13_20261129T122747Z_calibration/` (`raw_metrics.json`, `candidate_comparison.csv`, `sub_epoch_candidates.csv`), 3 sub-experiment bundles under `results/milestone_13_*`, and [`docs/research/milestone_13_benchmark_calibration_report.md`](research/milestone_13_benchmark_calibration_report.md).
- **Tests Executed:** Offline suite `python3 -m unittest discover -s tests -v` (`86` offline tests passed across Milestones 1–13; `2` optional live MNIST tests skipped unless `RUN_MNIST_INTEGRATION=1`).

---

## Milestone 14 — Confirmatory Plasticity Validation & Neuron Correlates (`experiments/milestone_14.py`)

- **Bundle ID:** `milestone_14_20261129_confirmatory`
- **Date (UTC):** `2026-11-29`
- **Preregistered Commit:** `feaf9c32204772f5c2486b19ba3d8a186bc8f0d2` (`main`, `working_tree_clean=True`, `changes_present_at_launch=False`)
- **Protocol:** [`docs/research/milestone_14_confirmatory_protocol.md`](research/milestone_14_confirmatory_protocol.md) (`no protocol deviations`, `n=5` new replicates per optimizer sharing 7-source decoupled seed tuples from `M14_MASTER_SEED=14000`, M13 `seed=42` strictly excluded).
- **Commands Executed (`mps`, under `caffeinate -i`):**
  - Batch 1 (`--phase adam`): `python3 -u -m experiments.milestone_14 --phase adam --bundle-dir results/milestone_14_20261129_confirmatory` (`3130.6s` active across `5` replicates; mean `626.1s`/rep)
  - Batch 2 (`--phase sgd` + `--phase analyze`): `python3 -u -m experiments.milestone_14 --phase sgd` then `--phase analyze` (`2685.4s` active across `5` replicates; mean `537.1s`/rep)
- **Confirmatory Primary & Secondary Results (`n=5` replicates, `Exp - Fresh`):**
  - **`Adam(lr=0.001)` (`seen_mean = 53.92 ± 2.28%`, `forgetting = 48.29 ± 2.56%`):**
    - `H0 -> H4 -> H9` `ep1_gap`: `+0.188 ± 0.458 pp` → `-1.448 ± 0.550 pp` (`5/5` neg, $p=0.0042$) → **`-2.788 ± 0.399 pp` (`95% CI [-3.284, -2.292]`, $t=-15.62, df=4, p=0.0001$, $d_z=-6.98$, exact sign-flip $p=0.0625$, `5/5` neg: `[-3.29, -2.54, -2.44, -3.15, -2.52]`)**
    - `H9`: `post_start_mean_gap = -1.650 ± 0.181 pp`, `auc_gap = -1.469 ± 0.681 pp`, `final_gap = -1.000 ± 0.243 pp`, `final_loss_gap = +0.049 ± 0.007`, `ep_to_0.97`: `fresh` `[2,2,2,2,2]` vs. `exp` `not_reached` in `5/5`, `step=25`: `62.69%` vs. `85.52%` fresh.
  - **`SGD(lr=0.05)` Matched Control (`seen_mean = 76.96 ± 2.65%`, `forgetting = 23.13 ± 2.96%`):**
    - `H0 -> H4 -> H9` `ep1_gap`: `+1.374 ± 0.088 pp` → `+1.588 ± 0.083 pp` → **`+1.606 ± 0.279 pp` (`95% CI [+1.259, +1.953]`, $t=12.85, p=0.0002$, `5/5` pos)**; paired `Adam - SGD` at `H9` = **`-4.394 ± 0.335 pp`** ($t=-29.37, p < 0.0001$).
- **Observational Neuron Diagnostics (`H0, H4, H9`, `0.40s`–`0.42s`/rep = `0.06%–0.08%` overhead):**
  - Under `Adam`, `fc1` L2 norm grew `1.579 -> 3.416 -> 4.868`, `fc1.bias` shifted `-0.009 -> -0.105 -> -0.251`, `current_task` dormancy (`<= 1%`) rose `7.81% -> 31.48% -> 24.22%`, while `unseen_probe` pre-training activations rose `0.669 -> 3.297`, pairwise `|cos|` rose `0.325 -> 0.537`, and effective rank fell `36.25 -> 6.22`. Under `SGD`, `fc1` stayed `0.692 -> 1.259`, dormancy `<= 1.64%`, and unseen-probe effective rank remained `64.19 -> 64.95`. Within-stage `n=5` replicate correlations were noisy/inconclusive.
- **Artifacts Saved:** `results/milestone_14_20261129_confirmatory/` (`raw_metrics.json`, `statistical_analysis.json`, `manifest.json`, `replicate_stage_metrics.csv`, `sub_epoch_replicates.csv`, `neuron_stage_summary.csv`, `runtime_breakdown.csv`, `neuron_plasticity_associations.csv`, `diagnostics/*.npz`), `10` replicate directories under `results/milestone_14_*` & `checkpoints/milestone_14_*`, and [`docs/research/milestone_14_confirmatory_report.md`](research/milestone_14_confirmatory_report.md).
- **Tests Executed:** Offline suite `python3 -m unittest discover -s tests -v` (`90` offline tests passed across Milestones 1–14; `2` optional live MNIST tests skipped unless `RUN_MNIST_INTEGRATION=1`).

---

## Milestone 15 — Controlled Neuron Recycling Intervention Pilot (`experiments/milestone_15.py`)

- **Bundle ID:** `milestone_15_20261130T113225Z_intervention` (`results/milestone_15_20261130_intervention/`)
- **Date (UTC):** `2026-11-30`
- **Preregistered Commit:** `6109790f270a55f274f38b7f62e27beaa974c9e8` (`main`, `working_tree_clean=True`, `changes_present_at_launch=False`)
- **Protocol:** [`docs/research/milestone_15_intervention_protocol.md`](research/milestone_15_intervention_protocol.md) (`5` M14 `Adam` `H9` replicates branched cleanly into `baseline`, `random`, `dormancy`, `similarity` at `k = 26/256 ≈ 10.16%`; zero failed runs; source `H9` SHA-256 unchanged).
- **Command (`mps`, `caffeinate -i`, `923.2s` active across all 20 arm runs):** `python3 -u -m experiments.milestone_15 --bundle-dir results/milestone_15_20261130_intervention`
- **Primary Endpoint (`similarity - baseline` Final Ep5 Probe Accuracy Gap):**
  - **`+0.208 ± 0.224 pp`** (`95% CI [-0.070, +0.486]`, $t = +2.08, p = 0.1062$, exact sign-flip $p = 0.1250$, `4/5` positive: `[+0.25, +0.10, -0.04, +0.56, +0.17]`). Small, statistically non-significant final boost at $n = 5$.
- **Secondary Plasticity & Selection Contrasts:**
  - `Ep1` gain vs. `baseline`: `similarity = +0.614 ± 0.272 pp` (`5/5` pos, $p = 0.0072$), `random = +0.316 ± 0.241 pp` ($p = 0.0426$); `random` Ep5 `= +0.248 ± 0.079 pp` (`5/5` pos, $p = 0.0021$).
  - `similarity - random`: Ep5 `-0.040 ± 0.203 pp` ($p = 0.6815$, `1/5` pos); Ep1 `+0.298 ± 0.376 pp` ($p = 0.1507$). Both remained `-2.17` to `-2.47 pp` (`Ep1`) and `-0.75` to `-0.79 pp` (`Ep5`) behind M14 `fresh_reference`.
  - **Dormancy (Arm C):** `eligible_count = 0/256` across all `5/5` reps under pooled Tasks `0..9` (`<= 0.01`, `budget_shortfall = 26`, identical to `baseline`), whereas Task-9-only `<= 0.01` counts were `[79, 84, 77, 71, 78]`.
- **Retention Asymmetry (`10`-Task Historical Mean `53.92%` pre-intervention):**
  - Immediate post-intervention drop: `random = -2.420 ± 0.860 pp` vs. `similarity = -0.668 ± 0.401 pp` (`similarity - random = +1.752 ± 0.769 pp`, `5/5` pos, $p = 0.0070$).
  - Post-probe retention: `baseline = 45.68%`, `similarity = 44.72%` (`-0.964 pp`), `random = 42.75%` (`-2.927 pp`), giving **`similarity - random = +1.962 ± 1.207 pp` (`5/5` pos, $p = 0.0220$)**.
- **Artifacts Saved:** `results/milestone_15_20261130_intervention/` (`manifest.json`, `raw_metrics.json`, `statistical_analysis.json`, 6 CSVs, `selection/*.npz`), branch checkpoints under `checkpoints/milestone_15_milestone_15_20261130T113225Z_intervention/`, and [`docs/research/milestone_15_intervention_report.md`](research/milestone_15_intervention_report.md).
- **Tests Executed:** `python3 -m unittest discover -s tests -v` (`97` offline tests passed across Milestones 1–15; `2` optional live MNIST integration tests skipped unless `RUN_MNIST_INTEGRATION=1`).

---

## Milestone 16 — Phenomenon Validation & Characterization of History-Associated Plasticity Deficits (`experiments/milestone_16.py`)

- **Bundle ID:** `milestone_16_20261130T115910Z_validation` (`results/milestone_16_20261130_validation/`)
- **Date (UTC):** `2026-11-30`
- **Preregistered Commit:** `e1d859c7c3b1b9b1bd6340cb4e4e2bf16e47a9fc` (`main`, `working_tree_clean=True`, `changes_present_at_launch=False`)
- **Protocol:** [`docs/research/milestone_16_protocol.md`](research/milestone_16_protocol.md) (`5` M14 `Adam(lr=0.001)` history replicates × `3` stages `H0, H4, H9` × `5` fixed independent probes `probe_0..probe_4` = `75` experienced + `25` paired fresh `5`-epoch runs + sub-epoch checks; `0` failures; all `15` M14 source checkpoints SHA-256 unchanged).
- **Command (`mps`, `caffeinate -i`, `4,342.1s ≈ 72.4 min` active, peak RSS `723.3 MB`):** `python3 -u -m experiments.milestone_16 --bundle-dir results/milestone_16_20261130_validation --resume`
- **Primary Endpoint (`H9` 5-Probe Mean Epoch-1 Accuracy Gap Across `n=5` Histories):**
  - Replicate values: `[-2.820, -2.590, -3.050, -2.388, -2.280] pp` (`5/5` negative)
  - **`-2.626 ± 0.314 pp`** (`95% CI [-3.016, -2.235]`, $t = -18.68, df = 4, p = 0.000048$, exact sign-flip $p = 0.0625$, $d_z = -8.36$, LOO `[-2.712, -2.520]`).
- **Stage Progression & Budget Persistence (`n=5` Histories):**
  - `Ep1` gap: `H0 = -0.120 ± 0.065` ($p = 0.015$) → `H4 = -1.651 ± 0.198` ($p = 0.00005$) → `H9 = -2.626 ± 0.314 pp`.
  - `Ep5` final gap: `H0 = -0.058 ± 0.027` → `H4 = -0.508 ± 0.035` → `H9 = -0.833 ± 0.172 pp` ($p = 0.00042$, `0.97` threshold missed in `16/25` `H9` runs vs. `0/25` fresh; `final_loss_gap = +0.0428 ± 0.0061`).
  - `step=25`: `62.32%` (`H9`) vs. `84.76%` (`fresh`), paired with Epoch-0 loss `14.72` vs. `2.32`.
- **Probe Heterogeneity (`probe_0..probe_4`):** **`25/25` (`100%`)** of `H4` and `H9` pairings were negative at both Epoch 1 (`-1.81` to `-3.62 pp`) and Epoch 5 (`-0.22` to `-1.29 pp`); probe means at `H9` ranged `-2.25` to `-2.90 pp` (`Ep1`) and `-0.62` to `-1.02 pp` (`Ep5`).
- **Outcome Classification:** **Outcome A — Robust operational deficit** within the calibrated `BaselineMLP` + `Adam(lr=0.001)` + Permuted MNIST regime.
- **Artifacts Saved:** `results/milestone_16_20261130_validation/` (`manifest.json`, `raw_metrics.json`, `statistical_analysis.json`, `cell_stage_metrics.csv`, `learning_curves.csv`, `sub_epoch_curves.csv`, `history_replicate_summaries.csv`, `runtime_log.csv`, `blocks/rep*.json`, `figures/fig1..fig3*.png`) and [`docs/research/milestone_16_report.md`](research/milestone_16_report.md).
- **Tests Executed:** `python3 -m unittest discover -s tests -v` (`100` offline tests passed across Milestones 1–16; `2` optional live MNIST integration tests skipped unless `RUN_MNIST_INTEGRATION=1`).

---

## Milestone 17 — Research Transition, Targeted Method Audit & Comparative Intervention Protocol *(Documentation Only)*

- **Date (UTC):** `2026-11-30`
- **Scope:** Planning and protocol-locking milestone transitioning from M1–M16 LoP validation to comparative online intervention testing (`M18–M20`). Zero experimental code or historical artifacts modified; zero new runs executed.
- **Document Created:** [`docs/research/milestone_17_transition_and_protocol.md`](research/milestone_17_transition_and_protocol.md) — covers reusable infrastructure audit (`neuron_recycling.py`, `plasticity_probe.py`, `plasticity_metrics.py`, `milestone_16.py`), targeted primary-literature verification (`Sokar et al. 2023`, `arXiv:2302.12902` for ReDo; `Dohare et al. 2024`, `Nature 632` / `arXiv:2306.13812` for CBP; similarity-pruning overlap check), provisional `Utility + Redundancy` composite strategy, locked `4`-arm comparative protocol (`Vanilla`, `ReDo`, `CBP`, `Proposed`), two-stage (`n=2` pilot -> `n=5` confirmatory) statistical integrity plan, and execution roadmap (`M18–M21`).
- **Tests Executed:** `python3 -m unittest discover -s tests -v` verified unchanged `100` passing offline tests (`2` optional live MNIST skipped).

---

## Milestone 18 — Online 4-Arm Neuron-Recycling Implementation, Integration & Verification (`research/training/online_interventions.py`, `experiments/milestone_18.py`)

- **Date (UTC):** `2026-11-30`
- **Scope:** Implementation, integration, offline verification, and documentation of the locked M17 four-arm comparative protocol (`vanilla`, `redo`, `cbp`, `utility_redundancy`). **Zero live MNIST pilot (`M19`) or confirmatory (`M20`) runs executed; zero historical M1–M17 artifacts modified.**
- **Implemented Modules:**
  - [`research/training/neuron_recycling.py`](../research/training/neuron_recycling.py): Added optional `init_mode` (`"linear_default"` / `"kaiming_relu"`), `zero_bias`, and `zero_outgoing` to `reset_hidden_neurons`, plus empty-selection safety (`selected=()`).
  - [`research/training/online_interventions.py`](../research/training/online_interventions.py): Implemented `OnlineInterventionConfig`, `OnlineInterventionEngine`, `rank_percentiles_01`, `compute_redo_normalized_scores`, `compute_top_k_correlation_proxy`, `_RollingTrainingWindow`, `intervention_events.csv` + `interval_accounting.csv` logging, and resumable `run_online_intervention_experiment` (`intervention_resume_state.pt` + `stop_after_stage`).
  - [`experiments/milestone_18.py`](../experiments/milestone_18.py): Unified M19/M20 CLI driver (`--arm`, `--cohort`, `--num-replicates`, `--num-probes`, `--bundle-dir`, `--resume`, `--skip-probes`, `--device`) with M9–M16 collision-free seed plans (`19,000` pilot / `20,000` confirmatory).
- **Documents Created:** [`docs/research/milestone_18_implementation_report.md`](research/milestone_18_implementation_report.md).
- **Tests Executed:** `python3 -m unittest discover -s tests -v` (**`109` tests ran: `107` offline passed across Milestones 1–18 including `7` new tests in `tests/test_online_interventions_m18.py`, `2` optional live MNIST integration tests skipped unless `RUN_MNIST_INTEGRATION=1`**).

---

## Milestone 19 — Controlled `n = 2` Four-Arm Intervention Pilot (`experiments/milestone_18.py --cohort pilot`)

- **Bundle ID:** `milestone_pilot_20261130T161223Z` (`results/milestone_pilot_20261130T161223Z/`)
- **Date (UTC):** `2026-11-30`
- **Commit:** `ce718952eb8e32a2066bfee3c7831bdc040ec0ee` (`main`, `working_tree_clean=True`, `changes_present_at_launch=False`)
- **Command (`mps`, `caffeinate -i`, `6,194.2s ≈ 103.2 min` active across `8` arm-replicates, peak RSS `555.4–606.8 MB`):** `python3 -u -m experiments.milestone_18 --cohort pilot --num-replicates 2 --resume`
- **Pilot Sanity & Resume Verification:**
  - `8 / 8` arm-replicates (`vanilla`, `redo`, `cbp`, `utility_redundancy` × `2` replicates) completed cleanly; `failed_runs: []`; **`0` non-finite metrics**.
  - All `8` runs saved `10` stage checkpoints (`task_00`..`task_09.pt`) + `intervention_resume_state.pt`; `--resume` bundle re-run finished in `1.202s` with byte-identical `manifest.json`.
  - NumPy 2.x/Accelerate emitted benign `RuntimeWarning` in [`src/neuron_analysis.py:148`](../src/neuron_analysis.py#L148) on dead/constant columns (`note='const=...;undef_pairs=...'`), cleanly mapped to `R_i = 0.0`.
- **Replacement Accounting & Divergence (`rep1` / `rep2`):**
  - `vanilla`: `0` / `0` resets (`0` intervals).
  - `redo`: `13,504` / `13,322` resets (`52.75x` / `52.04x` turnover, `187/187` intervals triggered, `elig = 7..104` / `11..91`).
  - `cbp`: `1,131` / `1,131` resets (`4.42x` turnover, `185/187` nonzero intervals, `85` / `83` never replaced).
  - `utility_redundancy`: `1,128` / `1,128` resets (`4.41x` turnover, `185/187` nonzero intervals, `22` / `17` never replaced; only `2/1,128` and `12/1,128` positional matches vs. `cbp`, unique Jaccard `0.6397` / `0.6680`).
- **Descriptive `n = 2` Pilot Observations *(Non-Confirmatory)*:**
  - `H9` 3-probe `Ep1` gap: `vanilla -2.92 pp`, `redo -1.25 pp`, `cbp -1.83 pp`, `utility_redundancy -1.37 pp`.
  - `seen_tasks_mean`: `vanilla 54.61%`, `cbp 44.03%`, `utility_redundancy 38.97%`, `redo 32.51%`.
- **Documents Created:** [`docs/research/milestone_19_pilot_report.md`](research/milestone_19_pilot_report.md) (`PASS` verdict for M20, awaiting explicit authorization).
- **Tests Verified Unchanged:** `.venv/bin/python -m unittest tests.test_online_interventions_m18 -v` (`7` passed in `0.314s`) and `python3 -m unittest discover -s tests -v` (`107` offline passed, `2` optional live MNIST skipped).

---

## Milestone 20 — Confirmatory `n = 5` Comparative Four-Arm Study (`experiments/milestone_18.py --cohort confirmatory`)

- **Bundle ID:** `results/milestone_20_confirmatory/` (`manifest.json` + `20` `arm_runs/*.json`)
- **Date (UTC):** `2026-11-30` → `2026-12-01` (`20:03:32Z` → `00:15:55Z`, `15,143s ≈ 4h 12m 23s` wall on `mps` under `caffeinate -i`, peak RSS `554.2–608.2 MB`)
- **Launch Commit:** `c1bc88f4e9d7dcc67fbb48aed0576a48b22ac113` (`main`, `working_tree_clean=True`, `changes_present_at_launch=False`)
- **Execution Command:** Sequential per-arm loop (`for arm in vanilla redo cbp utility_redundancy all; do python3 -u -m experiments.milestone_18 --arm "$arm" --cohort confirmatory --num-replicates 5 --bundle-dir results/milestone_20_confirmatory --resume; done`)
- **Integrity & Verification:** `20/20` completed (`failed_runs: []`, `0` missing files, `0` non-finite metrics, `0` seed/hash collisions across M9–M16 and M19; standalone `--resume` re-run finished in `1.065s` with byte-identical `manifest.json`).
- **Replacement Accounting (`n = 5`):** `vanilla = 0`, `redo = 13,734.0 ± 663.8` (`53.65x` turnover, `elig 7..112`), `cbp = 1,131.0 ± 0.0` (`4.42x`, `165–188` unique units, `mean u=0.00127`), `utility_redundancy = 1,128.0 ± 0.0` (`4.41x`, `232–243` unique units, `mean u=0.05643`, `mean r=0.6359`, only `1–8 / 1,128` positional matches vs. `cbp`).
- **Confirmatory `H9` Endpoints (`n = 5`, $df = 4$, Exact Sign-Flip $p = 0.0625$ for all unanimous `5/5` contrasts):**
  - `utility_redundancy - vanilla`: `Ep1 = +1.168 ± 0.225 pp` ($t=+11.624, p=0.000313$, `5/5` pos), `Ep5 = +0.501 ± 0.147 pp` ($p=0.001595$), `PostStartMean = +0.812 pp`, `AUC = +0.615 pp`, `15/15` reaching `>=97%` (`vs 3/15` `vanilla`).
  - `utility_redundancy - cbp` *(matched rate $\rho = 10^{-4}$)*: **`Ep1 = +0.495 ± 0.125 pp`** ($t=+8.842, p=0.000903$, `5/5` pos, `95% CI [+0.339, +0.650]`), `PostStartMean = +0.384 pp` ($p=0.000455$), `AUC = +0.258 pp` ($p=0.000918$), `Ep5 = +0.208 ± 0.187 pp` ($p=0.0676$).
  - `cbp - vanilla`: `Ep1 = +0.673 ± 0.180 pp` ($p=0.001123$), `12/15` reaching `>=97%`; `redo - vanilla`: `Ep1 = +1.364 ± 0.217 pp` ($p=0.000148$), `15/15` reaching `>=97%`.
  - **Historical Retention (`seen_tasks_mean`):** `vanilla = 55.54 ± 2.94%`, `cbp = 44.50 ± 1.62%`, `utility_redundancy = 38.60 ± 3.43%`, `redo = 32.91 ± 1.65%` (`utility_redundancy - cbp = -5.898 ± 3.542 pp`, $p=0.020420$; `utility_redundancy - redo = +5.687 ± 2.033 pp`, $p=0.003329$).
- **Documents Created:** [`docs/research/milestone_20_confirmatory_report.md`](research/milestone_20_confirmatory_report.md) & updated [`docs/research/paper_writing_dossier.md`](research/paper_writing_dossier.md).
