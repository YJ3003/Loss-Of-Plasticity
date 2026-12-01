# Project Roadmap

Research investigation into **neuron redundancy** and **loss of plasticity** in continual learning.

## Research Objectives

### Research Objective 1 — Learning Dynamics
Investigate loss of plasticity during continual learning, neuron dormancy and redundancy, and whether redundancy-aware neuron recycling can help retain learning capacity.

### Research Objective 2 — Hardware Efficiency Analysis
Evaluate the computational overhead, memory requirements, and execution efficiency of the proposed neuron recycling mechanism across CPU and GPU architectures, investigating its scalability with model size and batch size.

> **Status Note:** Neither Research Objective 1 nor Research Objective 2 has been experimentally validated yet. Milestones 1–8 build the mathematical reference engine, PyTorch training pipeline, and continual-learning task framework required for upcoming empirical experiments.

## Milestone 1: Transparent Neural Network From Scratch *(Completed)*
- Build a deterministic `2 -> 3 -> 1` Multi-Layer Perceptron using only Python and NumPy.
- Expose all network parameters (`W1`, `b1`, `W2`, `b2`) and forward-pass tensors (`X`, `Z1`, `A1`, `Z2`, `Y_hat`) programmatically.
- Provide readable inspection utilities decoupled from the mathematical model.
- Establish unit tests and educational documentation.

## Milestone 2: Loss Functions *(Completed)*
- Implement Mean Squared Error (MSE) and Binary Cross-Entropy (BCE) manually using NumPy in `src/losses.py`, independent of `TransparentMLP`.
- Handle BCE numerical edge cases via safe probability clipping (`[eps, 1 - eps]`).
- Evaluate per-example and dataset-average losses on a labelled binary dataset without updating network weights.

## Milestone 3: Backpropagation and Gradient Calculation *(Completed)*
- Implement manual chain-rule backpropagation for sigmoid + BCE in `src/backpropagation.py`, exposing `dW1`, `db1`, `dW2`, `db2` (plus intermediate errors `dZ2`, `dA1`, `dZ1`) with consistent batch averaging.
- Extend `src/inspect_network.py` to display gradient shapes, per-neuron/connection breakdowns, and numerical gradient-check reports.
- Implement central finite-difference numerical gradient checking across all 13 trainable parameters with strict tolerances and automatic parameter restoration.

## Milestone 4: Gradient Descent and Training Loop *(Completed)*
- Implement `GradientDescentOptimizer` in `src/optimizers.py` applying `parameter -= learning_rate * gradient` to `W1`, `b1`, `W2`, and `b2`.
- Implement the reusable full-batch `train(...)` loop in `src/training.py` recording post-update loss, accuracy, gradient norms, and independent parameter snapshots.
- Validate end-to-end learning on the synthetic XOR problem (`experiments/milestone_04.py`).

## Milestone 5: General-Purpose Neuron Activity Analysis Infrastructure *(Completed)*
- Implement architecture-independent activation statistics (`mean`, `std`, `min`, `max`, `active_fraction`) and $H \times H$ pairwise similarity matrices (`cosine_similarity`, `pearson_correlation`) in `src/neuron_analysis.py`.
- Handle zero-norm vectors and constant vectors cleanly using `NaN` for undefined entries while enforcing exact symmetry and independent array copies.
- Provide `analyze_mlp_activations` integration and verify scalability across `256+` hidden neurons without making redundancy claims on toy networks.

## Milestone 6: PyTorch Research Environment and MNIST Data Pipeline *(Completed)*
- Add `requirements.txt` and organize the separate `research/` PyTorch engine while keeping `src/` intact as the NumPy reference implementation.
- Implement `research/reproducibility.py` for cross-library seeding (`random`, `numpy`, `torch`) and CUDA/MPS/CPU fallback.
- Implement `research/datasets/mnist.py` for configurable, normalized MNIST loading and inspect dataset statistics in `experiments/milestone_06.py` without training.

## Milestone 7: PyTorch MLP Baseline Training on MNIST *(Completed)*
- Implement configurable `BaselineMLP` (`784 -> 256 ReLU -> 10` logits) in `research/models/mlp.py`.
- Implement reusable SGD + `CrossEntropyLoss` training, `no_grad` evaluation, GPU-synchronized epoch timings, and portable `weights_only=True` checkpointing in `research/training/baseline.py`.
- Validate conventional single-task supervised learning on MNIST (`experiments/milestone_07.py`), reaching `97.70%` test accuracy in 5 epochs on `mps`.

## Milestone 8: Continual Learning Task Framework *(Completed)*
- Implement benchmark-agnostic `ContinualTask` and `TaskSequence` abstractions in `research/datasets/tasks.py`.
- Implement zero-copy, reproducible Permuted MNIST task generation (`PermutedImageDataset`, `PermutedMNISTConfig`, `build_permuted_mnist`) in `research/datasets/permuted_mnist.py` with SHA-256 permutation tracking.
- Validate task consistency, reproducibility, and memory sharing in `experiments/milestone_08.py` (saving `results/milestone_08_task_inspection.json`) and initialize structured records under `docs/research/`.

## Milestone 9: Sequential Continual Learning Baseline *(Completed)*
- Implement sequential training, cross-task evaluation, descriptive forgetting analysis ($F_i = \max_{k \ge i} A_{k,i} - A_{T,i}$), per-stage checkpointing, and non-overwriting raw/summary JSON + CSV logging in `research/training/continual.py`.
- Run 5-task Permuted MNIST sequential baseline (`experiments/milestone_09.py`) on `mps`, establishing cross-task accuracy (`92.77%` final mean) and prior-task mean forgetting (`+6.25%`) without resetting parameters or introducing plasticity/recycling interventions.

## Milestone 10: Neuron Activity Diagnostics During Sequential Learning *(Completed)*
- Implement observational hidden-layer ReLU activity diagnostics (`mean`, population `std`, `activation_rate`, configurable operational dormancy `<= 1%`, min/median/max, nonzero count, and layer summaries) in `research/analysis/neuron_diagnostics.py`.
- Evaluate stage checkpoints on fixed deterministic `1,000`-sample test subsets per task (`experiments/milestone_10.py`), persisting `neuron_metrics.csv`, `layer_summaries.json`, and compressed `.npz` activation matrices (`1.12%` runtime overhead vs. training) without modifying training behavior.

## Milestone 11: Loss-of-Plasticity Measurement Protocol *(Completed)*
- Extend Permuted MNIST with a dedicated unseen probe task (`build_permuted_mnist_probe_task`) and initialize clean Git commit/working-tree reproducibility tracking (`get_git_reproducibility_info`).
- Implement the isolated history-and-probe protocol (`research/training/plasticity_probe.py`, `experiments/milestone_11.py`), comparing experienced stage checkpoints against freshly initialized reference models (`seed=42`) over a fixed 5-epoch budget across `H0..H4`.

## Milestone 12: Plasticity Protocol Validation & Experimental Sensitivity *(Completed)*
- Audit M9–M11 code and artifacts: fix missing `torch.mps`/`torch.cuda` RNG state restoration in `_on_stage_complete` (`research/training/plasticity_probe.py`), add `probe_stage_indices` filtering, and identify Epoch-5 ceiling saturation plus baseline-capped raw `learning_gain` confounding.
- Implement formal multi-metric plasticity analysis (`research/analysis/plasticity_metrics.py`) covering trapezoidal AUC, post-start mean accuracy, Epoch-1 & sub-epoch step checks (`evaluate_sub_epoch_probe`), `final_loss`, threshold reach statuses, and small-sample Student-$t$ paired summaries.
- Execute M12 sensitivity suite (`experiments/milestone_12.py`): budget truncation (`B=1..5`), Epoch-1 sub-epoch probes (`steps 0..938`), capacity stress (`hidden_dim=64`), extended `10`-task history (`H0, H4, H9`), and exploratory `n=3` paired seeds (`42, 43, 44`), documented in [`docs/research/milestone_12_validation_report.md`](research/milestone_12_validation_report.md).

## Milestone 13: Plasticity Benchmark Calibration *(Completed)*
- Implement alternative task construction (`research/datasets/label_permuted_mnist.py`) and shared `optimizer_name` (`"sgd" | "adam"`) training/probe support (`research/training/baseline.py`, `continual.py`, `plasticity_probe.py`, `plasticity_metrics.py`).
- Execute controlled `seed=42` benchmark calibration (`experiments/milestone_13.py`) comparing `20`-task Permuted MNIST (`SGD lr=0.05`), `10`-task Label-Permuted MNIST (`SGD lr=0.05`), and `10`-task Permuted MNIST (`Adam lr=0.001`), identifying `10`-task Permuted MNIST + `Adam(lr=0.001)` (with `SGD` control) as the primary calibrated regime and defining a proposed `n >= 5` confirmatory protocol in [`docs/research/milestone_13_benchmark_calibration_report.md`](research/milestone_13_benchmark_calibration_report.md).

## Milestone 14: Confirmatory Plasticity Validation & Neuron Correlates *(Completed)*
- Preregister and commit a 7-source decoupled replicate protocol (`docs/research/milestone_14_confirmatory_protocol.md`) separating initialization, history/probe permutations, data shuffles, fresh reference init, and fresh probe optimizers across `n=5` new independent replicates per optimizer (`experiments/milestone_14.py`).
- Confirm reproducible operational plasticity deterioration at `H9` under `Adam(lr=0.001)` (`-2.79 ± 0.40 pp` Epoch-1 gap, `5/5` negative, $t = -15.62, p = 0.0001$) vs. `+1.61 ± 0.28 pp` under matched `SGD(lr=0.05)`, alongside read-only parameter/dormancy/similarity/effective-rank diagnostics (`docs/research/milestone_14_confirmatory_report.md`).

## Milestone 15: Controlled Neuron Recycling Intervention Pilot *(Completed)*
- Preregister and execute a paired `n=5` branch-from-`H9` intervention pilot reusing M14 `Adam(lr=0.001)` checkpoints across `baseline`, `random`, `dormancy` (strict no-relaxation `<= 1%`), and `similarity` (top-5 `|Pearson r|`) at `k = 26/256 ≈ 10.16%` (`research/training/neuron_recycling.py`, `experiments/milestone_15.py`).
- Establish non-significant Ep5 primary endpoint (`similarity - baseline = +0.21 ± 0.22 pp`, $p = 0.106$), equivalent final plasticity to `random` (`-0.04 pp`, $p = 0.68$), early Ep1 gains (`+0.32–0.61 pp`), `0/256` pooled-task dormancy eligibility (`vs. 28–33%` on Task 9 alone), and **`+1.96 pp` better post-probe retention for `similarity` over `random`** (`5/5` replicates, $p = 0.022$), documented in [`docs/research/milestone_15_intervention_report.md`](docs/research/milestone_15_intervention_report.md).

## Milestone 16: Phenomenon Validation & Characterization *(Completed)*
- Pause recycling algorithms and evaluate all `5` verified M14 `Adam(lr=0.001)` history replicates at `H0`, `H4`, and `H9` (`15` source checkpoints unchanged) across `5` fixed independent Permuted MNIST probes (`experiments/milestone_16.py`, [`docs/research/milestone_16_protocol.md`](docs/research/milestone_16_protocol.md)).
- Classify as **Outcome A — Robust operational deficit** within the calibrated regime: `H9` 5-probe mean Epoch-1 gap `= -2.626 ± 0.314 pp` ($t = -18.68, p = 0.000048$, exact sign-flip $p = 0.0625$, `25/25` crossed cells negative at both Ep 1 and Ep 5 across `H4` and `H9`), documented in [`docs/research/milestone_16_report.md`](docs/research/milestone_16_report.md).

## Milestone 17: Research Transition, Targeted Method Audit & Comparative Protocol *(Completed)*
- Complete targeted primary-source audit (`Vanilla Backprop`, `ReDo` Sokar et al. 2023, `CBP` Dohare et al. 2024, similarity/correlation overlap) and lock the `4`-arm comparative experimental protocol, `Utility + Redundancy` specification, and statistical integrity / two-stage (`M18–M21`) roadmap in [`docs/research/milestone_17_transition_and_protocol.md`](docs/research/milestone_17_transition_and_protocol.md).

## Milestone 18: Online Four-Arm Intervention Implementation & Verification *(Completed — Implementation Only)*
- Implement, integrate, and offline-verify all four locked M17 comparative arms (`vanilla`, `redo`, `cbp`, `utility_redundancy`) in [`research/training/online_interventions.py`](research/training/online_interventions.py), [`research/training/neuron_recycling.py`](research/training/neuron_recycling.py), and [`experiments/milestone_18.py`](experiments/milestone_18.py) with `interval_accounting.csv` / `intervention_events.csv` logging, atomic resume checkpoints, disjoint pilot/confirmatory seed planning, and `7` unit/integration tests (`107` offline tests passing, `0` failures; full MNIST runs deferred to M19/M20), documented in [`docs/research/milestone_18_implementation_report.md`](docs/research/milestone_18_implementation_report.md).

## Milestone 19: Controlled `n = 2` Four-Arm Intervention Pilot *(Completed)*
- Execute `experiments/milestone_18.py --cohort pilot --num-replicates 2 --resume` cleanly across all `8` arm-replicates (`6,194.2s ≈ 103.2 min` on `mps`, `0` failures/NaNs, verified `--resume` byte-identical `manifest.json` skip in `1.202s`), confirming `CBP` (`1,131`) vs. `Utility + Redundancy` (`1,128`) selection divergence, documenting `ReDo`'s `~11.9x` higher turnover (`13,504`/`13,322`), and issuing a **`PASS`** readiness verdict for M20 in [`docs/research/milestone_19_pilot_report.md`](docs/research/milestone_19_pilot_report.md).

## Milestone 20: Confirmatory `n = 5` Comparative 4-Arm Study & Analysis *(Completed)*
- Execute all `4 arms × 5 replicates = 20` confirmatory runs (`15,143s ≈ 4.21h` on `mps`, `0` failures/deviations, verified `--resume` & `0` seed/hash collisions) in `results/milestone_20_confirmatory/`. Confirm `Utility + Redundancy` improves `H9` Ep1 over `Vanilla` (`+1.168 pp`, $p=0.00031$) and matched-budget `CBP` (`+0.495 pp`, $p=0.00090$, `5/5` pos) while exposing a `-5.898 pp` retention trade-off behind `CBP` ($p=0.0204$) and `+5.687 pp` advantage over `ReDo` ($p=0.0033$), documented in [`docs/research/milestone_20_confirmatory_report.md`](docs/research/milestone_20_confirmatory_report.md) and [`docs/research/paper_writing_dossier.md`](docs/research/paper_writing_dossier.md).

## Planned Future Milestones *(Pending Authorization)*
1. **Milestone 21 — Pareto / Mechanistic Follow-Up *(Conditional, Pending Review)***: Test whether $\alpha > 0.5$ or utility-gated redundancy selection retains M20's `+0.495 pp` Ep1/AUC plasticity edge while recovering `CBP`-level historical retention, or investigate residual weight-norm drivers behind the remaining `~1.2–1.9 pp` Ep1 gap.
