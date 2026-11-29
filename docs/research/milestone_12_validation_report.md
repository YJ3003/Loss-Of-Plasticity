# Milestone 12 — Plasticity Protocol Validation & Experimental Sensitivity Report

- **Validation Run ID:** `milestone_12_20261129T113816Z_validation`
- **Baseline Audited:** `milestone_11_20261129T100321Z_seed42` (plus M9 `milestone_09_20261129T093659Z_seed42` and M10 `milestone_10_20261129T094848Z_seed42`)
- **Code Commit Audited (M9–M11):** `9a15dec52b8bc38ae1b3d6959cbb183c91b2c921` (`3cef302` added M11 docs)
- **M12 Validation Code Commit:** `0bc42f1553c41296e19e9151250311ebafa05d87` (`main`, `working_tree_clean=True` at launch)
- **Date (UTC):** `2026-11-29`
- **Hardware / Accelerator:** macOS `arm64`, Apple Silicon `mps` (`torch 2.11.0`, `torchvision 0.26.0`, `numpy 2.4.4`, `Python 3.13.12`)

---

## 1. Executive Summary

We audited the Milestone 9–11 continual-learning and plasticity-probing stack and executed a bounded empirical validation and sensitivity suite (`milestone_12_20261129T113816Z_validation`, total runtime `1942.83s`) to determine why the Milestone 11 Permuted MNIST pilot (`H0..H4`) showed slightly higher final probe accuracy for experienced checkpoints (`97.86%–98.12%`) than a fresh reference (`97.69%`, `+0.17` to `+0.43 pp`).

**Core Assessment:**
1. **Protocol correctness:** The Milestone 11 probe design is fundamentally sound with respect to checkpoint isolation, unseen-probe separation (`permuted_mnist_probe` permutation distinct from all history permutations via SHA-256 verification), and non-interference with the sequential history trajectory (`92.77%` mean seen accuracy and `+6.25%` mean forgetting matching M9 and M10 identically). We fixed one genuine RNG-isolation bug in `research/training/plasticity_probe.py` (`_on_stage_complete`), which previously saved and restored Python, NumPy, and CPU PyTorch RNG states without saving/restoring `torch.mps` / `torch.cuda` RNG states.
2. **Protocol sensitivity vs. regime ceiling:** In the tested Permuted MNIST setup (`MLP 784->256->10`, `SGD lr=0.05`, `batch_size=64`, `5` epochs/task), **the absence of measurable accuracy degradation is primarily explained by fast near-ceiling adaptation (`94.63%–95.24%` by Epoch 1; `97.86%–98.12%` by Epoch 5) and positive Permuted MNIST transfer, compounded by coarse epoch-only logging and confounding raw learning-gain formulas (`final - initial`).**
3. **What sensitivity sweeps revealed:**
   - Truncating the M11 probe budget from `5` epochs down to `1` epoch increases the experienced-minus-fresh accuracy separation from `+0.28 pp` mean (`+0.17` to `+0.43 pp`) to `+1.93 pp` mean (`+1.69` to `+2.30 pp`), demonstrating strong Epoch-5 ceiling compression (`>97.6%`).
   - Logging inside Epoch 1 (`steps 0, 25, 50, 100, 200, 400, 938`) shows both `H0` (`85.04%`) and `H4` (`83.24%`) adapt faster than `fresh_seed42` (`77.20%`) within the first `25` mini-batches (`1,600` images), yet also reveals a small early-step lag of `H4` behind `H0` at `step=25` (`-1.80 pp`) that completely disappears by `step=400` (`+0.08 pp`).
   - Reducing capacity (`hidden_dim=64`, 5 tasks) triples history forgetting (`6.25% -> 18.57%`) and eliminates the Epoch-5 experienced probe advantage (`H0: +0.32 pp -> H4: +0.00 pp`), while extending history to `10` tasks (`hidden_dim=256`, probing `H0, H4, H9`) raises history forgetting to `20.12%`, raises initial Epoch-0 probe loss monotonically (`3.1536 -> 5.6337 -> 6.2942`), and shrinks the Epoch-5 probe advantage from `+0.23 pp` (`H0`) to `+0.09 pp` (`H9`).
   - Across `n=3` exploratory paired seeds (`42, 43, 44`) at `H4`, `experienced` outperformed `fresh_reference` in `final_accuracy_pct` (`+0.23 ± 0.05 pp`), `auc_accuracy_pct` (`+0.97 ± 0.35 pp`), `epoch1_accuracy_pct` (`+1.61 ± 0.66 pp`), and `final_loss` (`-0.0116 ± 0.0024`), while appearing worse on raw `learning_gain_pct` (`-2.06 ± 2.58 pp`) solely because experienced Epoch-0 baselines start higher (`11.83%–14.38%` vs. `9.19%–13.28%`).
4. **Readiness for Milestone 13:** **Do NOT launch neuron-recycling interventions yet under M11's 5-task `width=256` Permuted MNIST protocol.** Because unmitigated SGD retains full or slightly elevated probe accuracy across `H0..H9` and loses at most `+0.00 pp` relative to fresh at `H4` (`width=64`), an intervention test on this regime cannot demonstrate plasticity restoration above an already near-ceiling baseline. Establish a genuine LoP-inducing benchmark (longer task horizon `20–50+` tasks or non-permuted label/feature shift such as Class-Incremental / Split CIFAR-10 / noisy-target or continually shifting regression/classification) **before** evaluating recycling interventions.

---

## 2. Audit Methodology

We performed a code-level and data-level audit across Milestones 9, 10, and 11 before writing or running M12 experiments:
- **Code inspected:**
  - `research/training/continual.py` (`SequentialTrainingConfig`, `compute_forgetting_metrics`, `run_sequential_experiment`)
  - `research/analysis/neuron_diagnostics.py` (observational hook collection)
  - `research/training/plasticity_probe.py` (`PlasticityProbeConfig`, `_on_stage_complete` in `run_plasticity_probe_experiment`, `train_probe_condition`, `compare_stage_probe`, `_select_probe_tasks`, `_validate_probe_distinct_from_history`)
  - `research/datasets/permuted_mnist.py` (`PermutedMNISTConfig`, `PermutedImageDataset`, `build_permuted_mnist`, `build_permuted_mnist_probe_task`)
  - `research/models/mlp.py` (`BaselineMLP`)
  - `research/reproducibility.py` (`set_seed`, `get_git_reproducibility_info`)
- **Raw artifacts inspected:**
  - `results/milestone_09_20261129T093659Z_seed42/{raw_metrics.json, summary.json}`
  - `results/milestone_10_20261129T094848Z_seed42/{raw_metrics.json, summary.json, diagnostics/layer_summaries.json}`
  - `results/milestone_11_20261129T100321Z_seed42/{raw_metrics.json, summary.json, probe_learning_curves.csv, probe_stage_comparison.csv, accuracy_matrix.csv}`
- **Classification criteria:** Every finding was categorized into **(1) Confirmed issue**, **(2) Potential confound**, **(3) Protocol limitation**, or **(4) No issue found**.

---

## 3. Confirmed Issues (Code & Protocol)

### Confirmed Issue 1 — Missing Accelerator RNG Save/Restore in Stage Probe Callback *(Fixed in M12)*
- **Location audited (pre-fix, commit `9a15dec`):** `research/training/plasticity_probe.py`, `run_plasticity_probe_experiment` -> `_on_stage_complete` (lines 560–641 in commit `9a15dec`).
- **Mechanism:** At the end of each history stage, `_on_stage_complete` saved `random.getstate()`, `np.random.get_state()`, and `torch.get_rng_state()`, called `set_seed(fresh_seed, deterministic=probe_config.deterministic)` inside the probe block, and restored only those three states afterward. When running on `device="mps"` (or CUDA), `torch.mps.get_rng_state()` (or `torch.cuda.get_rng_state_all()`) was NOT saved or restored, leaking post-probe accelerator RNG state back into subsequent history stages.
- **Practical impact in M11:** Negligible on M11's feed-forward `BaselineMLP` + seeded CPU DataLoaders (empirically verified: M12 `hist10` at stages `H0` and `H4` with the fix reproduced M11 `seed=42` probe numbers identically to 4 decimal places), **but dangerous if future models use GPU/MPS dropout or stochastic layers**.
- **Status:** **Fixed** in commit `0bc42f1` inside `research/training/plasticity_probe.py` (`_on_stage_complete` now saves and restores `torch.mps.get_rng_state()` and `torch.cuda.get_rng_state_all()`).

### Confirmed Issue 2 — Coarse Epoch-End-Only Logging Masks Rapid First-Epoch Adaptation
- **Location audited:** `research/training/plasticity_probe.py`, `train_probe_condition` and `results/milestone_11_20261129T100321Z_seed42/probe_learning_curves.csv`.
- **Observation:** `train_probe_condition` logs only epochs `0, 1, 2, 3, 4, 5` (`938` mini-batches per epoch at `batch_size=64` over `60,000` samples). In M11 `seed=42`, experienced checkpoints jumped from `11.96%–14.38%` (Epoch 0) to `94.63%–95.24%` by Epoch 1 (`fresh_reference`: `9.19% -> 92.94%`), then compressed into `97.86%–98.12%` vs. `97.69%` by Epoch 5 (`<= 0.43 pp` range). Over `90%` of the probe optimization happens inside Epoch 1 before the first post-training data point is recorded.
- **Status:** **Confirmed and diagnosed** via M12 Phase 3A (budget truncation) and Phase 3B (`evaluate_sub_epoch_probe` at steps `0, 25, 50, 100, 200, 400, 938`).

---

## 4. Potential Confounds

1. **Confound 1 — Baseline-Capped `learning_gain = final - initial`:**
   - In M11 (`probe_learning_curves.csv`), experienced checkpoints began Epoch 0 on `permuted_mnist_probe` with higher accuracy (`11.96%–14.38%`) than `fresh_reference` (`9.19%`), yet higher initial cross-entropy loss (`3.1536` at `H0` rising to `5.6337` at `H4`, vs. `2.3161` fresh).
   - Because accuracy cannot exceed `100%`, starting `+2.77` to `+5.19 pp` higher mechanically caps available `final - initial` gain. Consequently, M11 reported negative `learning_gain_gap` at every stage (`-2.54` to `-5.02 pp`) **even while experienced checkpoints achieved higher accuracy at every post-start epoch (`1..5`) and lower final test loss (`0.0626–0.0674` vs. `0.0749`)**. Using raw `learning_gain` alone as an LoP metric would falsely diagnose plasticity loss whenever initial probe accuracy differs.
2. **Confound 2 — Positive Output-Head / Feature-Scale Warm-Start on Permuted MNIST:**
   - Permuted MNIST permutes inputs (`784` pixels) while holding the digit label semantics (`0..9`), normalized MNIST digit statistics, and output layer (`fc2: 256 -> 10`) fixed. Prior history stages pre-calibrate `fc2` class biases/norms and hidden weight scales for MNIST digit posteriors, explaining why experienced checkpoints jump to `83.24%–85.04%` in just `25` mini-batches vs. `77.20%` for Xavier/Kaiming-initialized fresh weights. Conversely, existing task-specific `fc1` receptive fields increase pre-training logit confidence on wrong classes, raising Epoch-0 cross-entropy loss (`3.1536` at `H0` to `6.2942` at `H9`).
3. **Confound 3 — Repeated Fresh Reference Reuse (`fresh_seed_mode="fixed"`, `seed=42`) & Shared Probe Seed:**
   - M11 compared all `5` stages (`H0..H4`) against a single fresh reference realization (`fresh_init_seed=42`). As shown by `seeds 42/43/44` in M12 (`fresh` initial accuracy `9.19%`, `10.65%`, `13.28%`; Epoch-1 accuracy `92.94%`, `93.11%`, `93.31%`), single-seed reference variance on Epoch 1 (`~0.37 pp` spread across `42..44`) is modest at Epoch 5 (`97.69%–97.71%`) but non-trivial early in training.
   - Additionally, `probe_seed=10042` controls **both** the probe permutation and the probe DataLoader shuffle order (`research/training/plasticity_probe.py`), and the fresh reference `init_seed` matched `history_seed` (`42`, `43`, `44`) across M11/M12 runs, tying together history sequence and fresh initialization seed per pair.

---

## 5. Protocol Limitations

1. **Short Horizon & Benign Optimization Regime (`M11` Baseline):** `5` history tasks (`H0..H4`), `5` epochs/task, wide ReLU layer (`256` hidden units vs. `10` classes), and `SGD(lr=0.05)` produce mild history stress (`+6.25%` mean forgetting; only `0–5/256` dormant neurons in M10). Loss of plasticity in standard MLPs with unregularized SGD typically requires tens to hundreds of tasks, high input/label shift, weight-norm explosion, or Adam second-moment staleness (Dohare et al., 2024).
2. **Ceiling Saturation at Epoch 5:** Both experienced (`97.86%–98.12%`) and fresh (`97.69%`) models saturate above `97.6%` test accuracy under a 5-epoch budget (`300,000` sample presentations on a 10-class MNIST permutation), leaving minimal headroom to distinguish plastic from partially degraded models using Epoch-5 accuracy alone.
3. **Single Fixed Probe Permutation:** Across all stages and all M11/M12 seeds (`42, 43, 44`), the same `permuted_mnist_probe` (`probe_seed=10042`) was evaluated. While `10,000` test images provide tight evaluation noise, results remain specific to one unseen permutation draw.
4. **MPS Non-Bitwise Determinism Caveat:** `torch.use_deterministic_algorithms(True, warn_only=True)` does not eliminate floating-point reduction non-determinism on Apple Silicon `mps`, though cross-run checks (`hist10` at `H0, H4` vs. `m11_seed42`) showed zero drift to 4 decimal places on identical commit/hardware settings.

### Audit Findings Summary — "No Issue Found" Verification
- **Probe vs. history separation:** `_validate_probe_distinct_from_history` verifies non-identity permutation, SHA-256 uniqueness across all history tasks, and distinct seeds.
- **Non-interference with sequential history:** Loading the stage checkpoint into an isolated model (`load_model_from_checkpoint`) leaves live sequential training weights, optimizer buffers, and history accuracies (`92.77%`, `+6.25%` forgetting) identical across M9, M10, and M11.
- **Label/split hygiene:** Probe evaluation runs under `eval()` + `torch.no_grad()` exclusively on the held-out `10,000`-image MNIST test split.

---

## 6. Metrics Framework (`research/analysis/plasticity_metrics.py`)

To separate optimization speed, ceiling attainment, baseline-confounded gain, and threshold failures, we implemented a clean metric suite exported via `research/analysis/__init__.py` and tested in `tests/test_plasticity_metrics.py`:

| Metric | Definition & Purpose | Interpretable Under Unequal Epoch-0? |
|---|---|---|
| `auc_accuracy` | Trapezoidal integral over epochs `0..B`, normalized by `B`: `auc_acc(B) = (1/B) * sum_{t=0}^{B-1} 0.5*(a_t + a_{t+1})` | Partially (reflects full `0..B` curve, including Epoch 0 endpoint weight `0.5/B`) |
| `post_start_mean_accuracy` | Arithmetic mean over trained epochs `1..B`: `(1/B) * sum_{t=1}^{B} a_t` | Yes — isolates post-update accuracy without Epoch-0 contamination |
| `epoch_1_accuracy` & sub-epoch `step_k` | Early optimization speed after `1` epoch or `k in {25, 50, 100, 200, 400, 938}` batches | Yes — high sensitivity prior to ceiling saturation |
| `final_accuracy` & `final_loss` | Terminal test accuracy and cross-entropy loss at budget `B` | Yes (`final_loss` remains discriminative even when accuracy nears `98%`) |
| `learning_gain` | `final_accuracy - initial_accuracy` (`a_B - a_0`) | **No (Confounded)** — retained only with explicit baseline-cap warning |
| `loss_reduction` | `initial_loss - final_loss` | Secondary only — inflated when `initial_loss` spikes |
| `epochs_to_threshold` | First epoch `e >= 1` reaching target threshold (`0.90, 0.95, 0.97`), explicitly tracking `not_reached` (`None`) and `ThresholdComparison` statuses (`both_reached`, `exp_only_reached`, `fresh_only_reached`, `neither_reached`) | Yes — avoids sentinel values (`e.g. inf`) biasing averages |
| Paired Multi-Seed Summaries | Across seeds `s=1..n`: mean, sample `std` (`ddof=1`), `SEM`, paired `diff = exp - fresh`, two-sided Student-$t$ `95% CI` (with exact small-$n$ lookup table, $t_{0.975,2}=4.3027$), and `paired_t` statistic | Always tagged `exploratory_only_note` when `n < 5` |

---

## 7. Sensitivity Experiments Performed

| Experiment | Execution Status | Script / Experiment ID | Independent Variable Tested |
|---|---|---|---|
| **M11 Budget Truncation (`B=1..5`)** | **Executed** | `experiments/milestone_12.py` -> `milestone_12_20261129T113816Z_validation` | Post-hoc evaluation of M11 `seed=42` curves (`H0..H4`) across probe budgets `B in {1,2,3,4,5}` epochs |
| **Sub-Epoch Step Check (`Epoch 1`)** | **Executed** | `experiments/milestone_12.py` -> `evaluate_sub_epoch_probe` | Checkpoint evaluation at batches `0, 25, 50, 100, 200, 400, 938` for `m11 H0`, `m11 H4`, `fresh_seed42` |
| **Capacity Stress (`hidden_dim=64`)** | **Executed** | `milestone_12_width64_20261129T113831Z_seed42` | Reduced hidden width `256 -> 64` over `5` Permuted MNIST tasks (`seed=42`, `5` probes) |
| **Extended History (`10` Tasks, `w=256`)** | **Executed** | `milestone_12_hist10_20261129T114642Z_seed42` | Doubled sequential tasks `5 -> 10` (`seed=42`), probing selected checkpoints `(H0, H4, H9)` via `probe_stage_indices` |
| **Alternative Optimizers / Longer `20–50+` Tasks / Label-Shift Benchmarks** | **Proposed but not executed** | Planned for M12 follow-on / M13 preparation | Adam vs. SGD, `20–50` Permuted MNIST tasks, or Class-Incremental / non-MNIST continual benchmarks |

---

## 8. Seed Experiments Performed

| Seed Experiment | Execution Status | Seeds & Pairing Protocol | Role |
|---|---|---|---|
| **Exploratory Multi-Seed Paired Runs (`n=3`)** | **Executed** | `seed=42` (`milestone_11_20261129T100321Z_seed42`), `seed=43` (`milestone_12_multiseed_20261129T115511Z_seed43`), `seed=44` (`milestone_12_multiseed_20261129T120257Z_seed44`), paired on identical `permuted_mnist_probe` (`probe_seed=10042`) with `fresh_init_seed = history_seed = seed` | Quantifies seed-to-seed variance across `H0..H4` as an exploratory `n=3` pilot; **no statistical significance claims** |
| **Independent Probe Seeds & `n >= 5` Runs** | **Proposed but not executed** | `n >= 5` independent `(history_seed, fresh_init_seed, probe_seed)` triples | Needed before making confirmatory inferential claims about small effect sizes |

---

## 9. Exact Raw Data Locations

All M9–M12 generated artifacts reside under git-ignored `results/` and `checkpoints/` (preserved untouched across milestones):
- **M12 Validation Bundle:** `results/milestone_12_20261129T113816Z_validation/`
  - `raw_metrics.json` (full structured payload, `git_reproducibility`, `environment`, all tables)
  - `budget_sensitivity.csv` (`25` rows: `5` stages × `5` budgets `B=1..5`)
  - `sub_epoch_probe.csv` (`21` rows: `3` conditions × `7` batch checkpoints)
  - `sensitivity_comparison.csv` (`13` rows: `m11_ref_w256_h5`, `sens_w64_h5`, `sens_w256_h10`)
  - `multiseed_paired_summary.csv` (`25` rows: `5` stages × `5` paired metrics across `n=3` seeds)
- **M12 Sub-Experiment Directories (each with `raw_metrics.json`, `summary.json`, `accuracy_matrix.csv`, `probe_learning_curves.csv`, `probe_stage_comparison.csv`):**
  - `results/milestone_12_width64_20261129T113831Z_seed42/` (elapsed `491.17s`, probe `331.27s`)
  - `results/milestone_12_hist10_20261129T114642Z_seed42/` (elapsed `508.72s`, probe `190.08s`)
  - `results/milestone_12_multiseed_20261129T115511Z_seed43/` (elapsed `465.52s`, probe `315.04s`)
  - `results/milestone_12_multiseed_20261129T120257Z_seed44/` (elapsed `462.36s`, probe `314.26s`)
- **Unmodified Historical Baselines:**
  - `results/milestone_09_20261129T093659Z_seed42/`
  - `results/milestone_10_20261129T094848Z_seed42/`
  - `results/milestone_11_20261129T100321Z_seed42/` (`seed=42`, elapsed `485.26s`, probe `330.15s`)

---

## 10. Results and Analysis

### 10.1 Phase 3A — Probe Budget & Ceiling Sensitivity (`M11 seed=42`)

Re-evaluating M11 probe curves (`H0..H4`) under truncated budgets `B in {1, 2, 3, 4, 5}` (full table in `budget_sensitivity.csv`):

| Budget `B` (Epochs) | Fresh Acc | Experienced Range (`H0..H4`) | `final_acc_gap_pp` Range (Mean) | `auc_acc_gap_pp` Mean | `learning_gain_gap_pp` (Confounded) |
|---|---:|---:|---:|---:|---:|
| `1` | `92.94%` | `94.63%–95.24%` | `+1.69` to `+2.30 pp` (`+1.93 pp`) | `+3.26 pp` | `-0.98` to `-3.27 pp` |
| `2` | `96.39%` | `97.13%–97.51%` | `+0.74` to `+1.12 pp` (`+0.99 pp`) | `+2.36 pp` | `-1.73` to `-4.45 pp` |
| `3` | `96.81%` | `97.44%–97.61%` | `+0.63` to `+0.80 pp` (`+0.73 pp`) | `+1.78 pp` | `-2.04` to `-4.56 pp` |
| `4` | `97.34%` | `97.62%–97.77%` | `+0.28` to `+0.43 pp` (`+0.36 pp`) | `+1.53 pp` | `-2.39` to `-4.91 pp` |
| `5` | `97.69%` | `97.86%–98.12%` | `+0.17` to `+0.43 pp` (`+0.28 pp`) | `+1.29 pp` | `-2.54` to `-5.02 pp` |

**Finding:** Extending from `B=1` to `B=5` compresses the mean accuracy separation by nearly **`7x`** (`+1.93 pp -> +0.28 pp`), proving that a 5-epoch Permuted MNIST budget operates near the architectural accuracy ceiling (`~97.7%–98.1%`).

### 10.2 Phase 3B — Sub-Epoch Step Dynamics Inside Epoch 1 (`sub_epoch_probe.csv`)

Evaluating checkpoint `m11_H0`, checkpoint `m11_H4`, and `fresh_seed42` over Epoch 1 (`938` batches, runtime `14.67s`):

| Batch Step | Samples Seen | `m11_H0` Acc (Loss) | `m11_H4` Acc (Loss) | `fresh_seed42` Acc (Loss) | `H4 - H0` Acc | `H4 - Fresh` Acc |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `0` | `14.38%` (`3.1536`) | `14.38%` (`5.6337`) | `9.19%` (`2.3161`) | `+0.00 pp` | `+5.19 pp` |
| `25` | `1,600` | `85.04%` (`0.4880`) | `83.24%` (`0.5124`) | `77.20%` (`0.8733`) | `-1.80 pp` | `+6.04 pp` |
| `50` | `3,200` | `89.11%` (`0.3584`) | `88.49%` (`0.3703`) | `85.43%` (`0.5414`) | `-0.62 pp` | `+3.06 pp` |
| `100` | `6,400` | `91.76%` (`0.2858`) | `91.49%` (`0.2817`) | `89.10%` (`0.3938`) | `-0.27 pp` | `+2.39 pp` |
| `200` | `12,800` | `93.49%` (`0.2305`) | `93.33%` (`0.2172`) | `90.92%` (`0.3274`) | `-0.16 pp` | `+2.41 pp` |
| `400` | `25,600` | `94.68%` (`0.1803`) | `94.76%` (`0.1711`) | `92.24%` (`0.2652`) | `+0.08 pp` | `+2.52 pp` |
| `938` | `60,000` | `96.41%` (`0.1274`) | `96.66%` (`0.1120`) | `94.49%` (`0.1910`) | `+0.25 pp` | `+2.17 pp` |

*(Note: `step=938` reports deterministic `end_of_epoch` accuracy under the Phase 3B evaluation pass and tracks slightly higher than M11's Epoch-1 point because Phase 3B evaluates directly after `938` batches on its own single-epoch DataLoader pass without running the separate Epoch-1 train-set evaluation loop.)*

**Finding:** Both experienced checkpoints already separate sharply from `fresh_seed42` within **`25` batches (`+6.04 pp` to `+7.84 pp`)**. Importantly, sub-epoch resolution reveals a subtle **`-1.80 pp` early lag of `H4` behind `H0` at step `25`** (`83.24%` vs. `85.04%`, initial loss `5.6337` vs. `3.1536`) that vanished completely in Epoch-1 end logs (`94.91%` vs. `94.86%`).

### 10.3 Phase 4 — One-Factor-at-a-Time Regime Stress (`sensitivity_comparison.csv`)

| Condition | History Seen Mean / Prior Forgetting | Stage Probed | Exp Ep0 Loss (`Acc`) | Exp Ep1 Acc (`Gap`) | Exp Ep5 Acc (`Gap`) | Exp AUC (`Gap`) | Exp Final Loss (`Gap`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`m11_ref_w256_h5`** (`w=256, 5 tasks, fresh=97.69%`) | `92.77%` / `+6.25%` | `H0` | `3.1536` (`14.38%`) | `94.86%` (`+1.92 pp`) | `97.92%` (`+0.23 pp`) | `88.66%` (`+1.28 pp`) | `0.0674` (`-0.0075`) |
| `m11_ref_w256_h5` | `92.77%` / `+6.25%` | `H4` | `5.6337` (`14.38%`) | `94.91%` (`+1.97 pp`) | `97.86%` (`+0.17 pp`) | `88.70%` (`+1.31 pp`) | `0.0651` (`-0.0098`) |
| **`sens_w64_h5`** (`w=64, 5 tasks, fresh=97.21%`) | `82.40%` / `+18.57%` | `H0` | `2.9862` (`11.89%`) | `94.37%` (`+1.88 pp`) | `97.53%` (`+0.32 pp`) | `87.96%` (`+1.38 pp`) | `0.0846` (`-0.0098`) |
| `sens_w64_h5` | `82.40%` / `+18.57%` | `H1` | `3.6823` (`12.91%`) | `94.58%` (`+2.09 pp`) | `97.39%` (`+0.18 pp`) | `88.09%` (`+1.51 pp`) | `0.0837` (`-0.0107`) |
| `sens_w64_h5` | `82.40%` / `+18.57%` | `H4` | `5.8928` (`11.51%`) | `93.72%` (`+1.23 pp`) | **`97.21%` (`+0.00 pp`)** | `87.61%` (`+1.03 pp`) | `0.0899` (`-0.0045`) |
| **`sens_w256_h10`** (`w=256, 10 tasks, fresh=97.69%`) | `79.68%` / `+20.12%` | `H0` | `3.1536` (`14.38%`) | `94.86%` (`+1.92 pp`) | `97.92%` (`+0.23 pp`) | `88.66%` (`+1.28 pp`) | `0.0674` (`-0.0075`) |
| `sens_w256_h10` | `79.68%` / `+20.12%` | `H4` | `5.6337` (`14.38%`) | `94.91%` (`+1.97 pp`) | `97.86%` (`+0.17 pp`) | `88.70%` (`+1.31 pp`) | `0.0651` (`-0.0098`) |
| `sens_w256_h10` | `79.68%` / `+20.12%` | `H9` | `6.2942` (`15.07%`) | `94.75%` (`+1.81 pp`) | **`97.78%` (`+0.09 pp`)** | `88.66%` (`+1.27 pp`) | **`0.0701` (`-0.0048`)** |

**Key Trend:** Under both bottlenecks — reducing width to `64` OR doubling sequential tasks to `10` — **catastrophic forgetting increases more than `3x` (`+6.25% -> +18.57% / +20.12%`) while the experienced probe advantage monotonically erodes toward zero (`+0.32 -> +0.00 pp` in `width=64`; `+0.43 -> +0.17 -> +0.09 pp` in `10` tasks; `final_loss` gap halves from `-0.0108` to `-0.0045 / -0.0048`)**. Notably, **`H9` still did not cross below `fresh_reference` (`+0.09 pp`)**, indicating either that `10` tasks of `5`-epoch SGD are still too short to overwhelm Permuted MNIST warm-start benefits, or that `5`-epoch probes still give experienced weights enough budget to catch up.

---

## 11. Statistical Analysis (Exploratory `n=3` Multi-Seed Summary)

Across paired runs `seed in {42, 43, 44}` (`width=256`, `5` history tasks, `probe_seed=10042`; `df = 2`, $t_{0.975,2} = 4.3027$):

| Stage | `epoch1_accuracy_pct` (`Exp - Fresh`) | `auc_accuracy_pct` (`Exp - Fresh`) | `final_accuracy_pct` (`Exp - Fresh`) | `final_loss` (`Exp - Fresh`) | `learning_gain_pct` *(Confounded)* |
|---|---|---|---|---|---|
| **H0** | `+1.32 ± 0.52 pp` (`[+0.04, +2.61]`) | `+0.94 ± 0.39 pp` (`[-0.02, +1.91]`) | `+0.21 ± 0.05 pp` (`[+0.08, +0.34]`) | `-0.0093 ± 0.0016` (`[-0.0134, -0.0053]`) | `-3.08 ± 2.71 pp` (`[-9.81, +3.64]`) |
| **H1** | `+1.50 ± 0.20 pp` (`[+1.02, +1.99]`) | `+1.09 ± 0.36 pp` (`[+0.19, +1.99]`) | `+0.27 ± 0.14 pp` (`[-0.07, +0.62]`) | `-0.0119 ± 0.0012` (`[-0.0147, -0.0090]`) | `-3.41 ± 2.58 pp` (`[-9.81, +2.99]`) |
| **H2** | `+1.76 ± 0.21 pp` (`[+1.25, +2.27]`) | `+0.98 ± 0.25 pp` (`[+0.37, +1.60]`) | `+0.31 ± 0.11 pp` (`[+0.04, +0.57]`) | `-0.0121 ± 0.0014` (`[-0.0156, -0.0087]`) | `-1.73 ± 1.26 pp` (`[-4.85, +1.39]`) |
| **H3** | `+1.73 ± 0.60 pp` (`[+0.24, +3.23]`) | `+0.92 ± 0.46 pp` (`[-0.22, +2.06]`) | `+0.31 ± 0.09 pp` (`[+0.09, +0.54]`) | `-0.0118 ± 0.0014` (`[-0.0152, -0.0084]`) | `-0.88 ± 3.20 pp` (`[-8.83, +7.06]`) |
| **H4** | `+1.61 ± 0.66 pp` (`[-0.03, +3.25]`) | `+0.97 ± 0.35 pp` (`[+0.11, +1.84]`) | `+0.23 ± 0.05 pp` (`[+0.10, +0.36]`) | `-0.0116 ± 0.0024` (`[-0.0174, -0.0058]`) | `-2.06 ± 2.58 pp` (`[-8.48, +4.35]`) |

- **Inferential Caveat:** With `n=3`, the sample size is **below `n=5`**, all three runs shared the identical probe permutation (`probe_seed=10042`), and `t`-intervals are wide because `df=2`. **These intervals describe seed-to-seed stability in this exploratory pilot only; no claim of population-level statistical significance is made.**

---

## 12. What the Results Support

1. **The M11 probe pipeline isolates history vs. probe state cleanly** (after adding M12's MPS/CUDA RNG restoration fix): `hist10` at `H0` and `H4` matched M11's original `seed=42` numbers identically (`97.92%` / `97.86%`, initial losses `3.1536` / `5.6337`).
2. **Permuted MNIST exhibits genuine warm-start / positive transfer over `5` tasks (`width=256`, `SGD lr=0.05`)** across all three seeds (`42, 43, 44`), driven by rapid early adaptation inside Epoch 1 (`+1.32` to `+1.76 pp` at Epoch 1; `+6.04` to `+7.84 pp` at `step=25`).
3. **Epoch-5 probe accuracy suffers severe ceiling compression** (`~7x` gap shrinkage from `B=1` to `B=5`), and **raw `learning_gain` (`final - initial`) is measurably confounded** by Epoch-0 differences (`-2.06 ± 2.58 pp` while actual post-start accuracy and final loss favor experienced models).
4. **Protocol responsiveness:** Both tightening capacity (`hidden_dim=64`) and extending history (`10` tasks) monotonically attenuate the experienced probe lead (`-> +0.00 pp` at `H4` for `w=64`; `-> +0.09 pp` at `H9` for `w=256`) even as Epoch-0 loss climbs (`5.89` and `6.29`), showing the probe comparison tracks cumulative history pressure rather than returning static noise.

---

## 13. What the Results Do NOT Support

1. **They do NOT prove that continual learning lacks Loss of Plasticity in general.** Even within Permuted MNIST `width=256`, the `+0.43 pp` peak advantage at `H1` eroded to `+0.17 pp` at `H4` and `+0.09 pp` at `H9`. Testing `10` tasks cannot rule out crossover into net LoP at `20–50+` tasks, with `Adam`, or on harder non-permuted shifts.
2. **They do NOT imply M11's probe is broken.** When history was stressed (`width=64` or `10` tasks), the probe detected progressive erosion of experienced advantage (`H1 -> H4 -> H9`) and early-step lag (`step=25`).
3. **They do NOT justify statistical significance claims** (`n=3`, shared `probe_seed=10042`).
4. **They do NOT relate dormancy or redundancy to LoP,** since M10 recorded `0–5/256` dormant neurons and M12 did not introduce any redundancy metrics or recycling interventions.

---

## 14. Remaining Uncertainties & Open Questions

1. **Where does the LoP crossover occur in Permuted MNIST?** Does `H0..H49` (or `width=64` over `20` tasks, or `Adam` optimizer) cross zero so experienced falls cleanly below `fresh_reference` on `auc_accuracy_pct`, `post_start_mean_accuracy`, and `final_accuracy_pct`?
2. **Is sub-epoch `step=25` lag (`H4` trailing `H0` by `-1.80 pp`) amplified at `H9` or `width=64`?** Phase 3B ran on M11's `H0` and `H4` (`w=256`); sub-epoch trajectories at `H9` or `width=64` remain unmeasured.
3. **How much of `exp` outperforming `fresh` comes specifically from `fc2` readout scale vs. `fc1` hidden representations?** Freezing vs. resetting only the linear output head during probes could disambiguate head warm-start from hidden feature plasticity.
4. **How sensitive are results to independent probe permutations (`probe_seed != 10042`)?** Sampling `>= 5` distinct `(history_seed, fresh_seed, probe_seed)` configurations remains untested.

---

## 15. Concrete Recommendations Before Milestone 13

Before designing or evaluating **neuron recycling / Continual Backpropagation (CBP) / ReDo** in Milestone 13:

1. **Mandate multi-metric reporting (never raw gain alone):** Require `post_start_mean_accuracy`, `auc_accuracy` (with budget `B` stated), `epoch_1_accuracy` + sub-epoch checkpoints (`e.g. steps 25, 100, 400`), `final_loss`, and explicit `epochs_to_threshold` statuses (`not_reached`-safe). Keep `learning_gain` purely informational with a baseline-cap caveat.
2. **Decouple probe permutation seed from DataLoader shuffle seed & run `n >= 5` independent seeds:** In future milestones, separate `probe_perm_seed` and `probe_shuffle_seed`, and evaluate across `n >= 5` seeds (and distinct probe permutations) before making statistical claims.
3. **Validate a regime with indisputable LoP before testing interventions:** M13 must NOT claim recycling "fixes LoP" on M11's 5-task `width=256` Permuted MNIST setup (where unmitigated SGD already achieves `97.93%` vs. `97.70%` fresh). Instead, Milestone 13 (or an immediate stress-regime calibration step inside M13) should first demonstrate clear negative `exp - fresh` gaps (`< -1` to `-5 pp` in `auc_accuracy` / `post_start_mean` / `final_accuracy`) under longer task sequences (`20–50+` tasks), tighter capacity / deeper MLPs, or `Adam` / harder continual benchmarks (e.g., Split CIFAR-10 / Random-Label MNIST / Continual ImageNet subsets).

---

## 16. Complete Reproducibility Information

- **Validation Script:** `python3 -m experiments.milestone_12`
- **Code Commit Tested:** `0bc42f1553c41296e19e9151250311ebafa05d87` (`main`, `working_tree_clean=True`, `changes_present_at_launch=False`)
- **Environment:** `Python 3.13.12`, `macOS-27.0.1-arm64-arm-64bit-Mach-O`, `numpy 2.4.4`, `torch 2.11.0`, `torchvision 0.26.0`, `device=mps`
- **Seeds Executed:**
  - Historical M11 reference: `history_seed=42`, `fresh_init_seed=42`, `probe_seed=10042`, `hidden_dim=256`, `5` history tasks × `5` epochs
  - Capacity sensitivity: `seed=42`, `hidden_dim=64`, `5` history tasks × `5` epochs, `probe_seed=10042`
  - Extended history sensitivity: `seed=42`, `hidden_dim=256`, `10` history tasks × `5` epochs, `probe_stage_indices=(0, 4, 9)`, `probe_seed=10042`
  - Exploratory multi-seed pairs: `seed in {43, 44}` (`hidden_dim=256`, `5` history tasks, `fresh_init_seed=seed`, `probe_seed=10042`), combined with M11 `seed=42` (`n=3`)
- **Automated Verification Suite:** `python3 -m unittest discover -s tests -v` (`82` offline tests passed across Milestones 1–12; `2` optional live MNIST integration tests — `test_optional_live_mnist_integration` and `test_optional_live_permuted_mnist_integration` — skipped unless `RUN_MNIST_INTEGRATION=1`).
