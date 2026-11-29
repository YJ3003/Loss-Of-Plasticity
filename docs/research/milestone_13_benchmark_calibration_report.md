# Milestone 13 — Plasticity Benchmark Calibration Report

- **Calibration Suite ID:** `milestone_13_20261129T122747Z_calibration`
- **Code Commit:** `48fdd8d0064048acaa5ade1e5998da44552d5b93` (`main`, `working_tree_clean=True`, `changes_present_at_launch=False`)
- **Date (UTC):** `2026-11-29`
- **Environment:** `Python 3.13.12`, `macOS-27.0.1-arm64-arm-64bit-Mach-O`, `torch 2.11.0`, `torchvision 0.26.0`, `numpy 2.4.4`, `device=mps`
- **Status Note:** All results reported here are from bounded single-seed (`seed=42`) calibration pilots anchored against Milestone 12; multi-seed confirmatory validation (`n >= 5`) remains **Proposed**. No neuron recycling or reinitialization interventions were implemented or run.

---

## 1. Executive Summary

We conducted a bounded three-candidate calibration study (`experiments/milestone_13.py`) to identify a defensible continual-learning experimental regime for studying operational loss of plasticity (LoP) prior to Milestone 14 confirmatory diagnostics and future neuron-recycling interventions:

1. **Candidate A (`candA_perm20_sgd`, Executed):** Extended `20`-task Permuted MNIST with `SGD(lr=0.05)` (`hidden_dim=256`, probing `H0, H4, H9, H14, H19`). Even after `20` tasks (`100` sequential epochs, `36.34%` forgetting), experienced checkpoints remained slightly above `fresh_reference` on Epoch-5 accuracy (`+0.03 pp` at `H19`: `97.72%` vs. `97.69%`), `post_start_mean` (`+0.68 pp`), `auc_accuracy` (`+0.63 pp`), and Epoch-1 accuracy (`+2.07 pp`), at `1054.63s` (`~17.6 min`) compute cost.
2. **Candidate B (`candB_labelperm10_sgd`, Executed):** `10`-task Label-Permuted MNIST with `SGD(lr=0.05)` (`hidden_dim=256`, probing `H0, H4, H9`). Changing class-label bijections while keeping MNIST pixels fixed triggered severe Epoch-0 anti-alignment (`0.27%` accuracy at `H4`, initial loss `14.4679`), creating a mixed confound where `experienced` beat `fresh_reference` at Epoch 1 (`95.94%` vs. `94.70%`, `+1.24 pp`) via shared `fc1` spatial features while trailing slightly at Epoch 5 (`97.46%` vs. `97.60%`, `-0.14 pp`).
3. **Candidate C (`candC_perm10_adam`, Executed):** One-factor optimizer switch on the exact M12 `10`-task Permuted MNIST pipeline (`Adam(lr=0.001)` vs. `SGD(lr=0.05)`, `hidden_dim=256`, probing `H0, H4, H9`). Using a fresh probe `Adam` optimizer for both conditions, experienced checkpoints showed monotonic operational plasticity degradation across stages (`H0 -> H4 -> H9`): `post_start_mean_gap = +0.02 -> -0.84 -> -1.34 pp`, `auc_gap = +0.23 -> -0.22 -> -0.97 pp`, `ep1_gap = +0.11 -> -1.04 -> -2.13 pp`, `final_gap = -0.07 -> -0.43 -> -0.57 pp`, `final_loss_gap = +0.0080 -> +0.0222 -> +0.0386`, threshold `0.97` slowing `2 -> 5 -> 5` epochs (`2` for fresh), and `step=25` accuracy dropping `78.67% -> 65.54% -> 62.55%` (vs. `84.76%` fresh) — in `567.65s` (`~9.5 min`).

**Calibration Recommendation:** Adopt **`10`-task Permuted MNIST with `Adam(lr=0.001)` (`hidden_dim=256`, probing `H0, H4, H9` plus Epoch-1 sub-epoch checkpoints)** as the **primary calibrated candidate regime** going forward, paired with M12's **`10`-task Permuted MNIST with `SGD(lr=0.05)`** as the **matched optimizer control**. Because M13 executed `seed=42` (`n=1`), Milestone 14 must perform `n >= 5` independent multi-seed confirmatory runs and observational neuron dormancy/weight-norm diagnostics on this regime **before** any neuron-recycling intervention is tested.

---

## 2. Research Motivation

Milestones 9–12 established reliable continual training, checkpoint-based neuron diagnostics, isolated plasticity probing, and disambiguated probe metrics on Permuted MNIST (`BaselineMLP 784->256->10`, `SGD lr=0.05`). However:
- M11 (`5` tasks, `seed=42`) and M12 (`5` tasks across `n=3` seeds `42, 43, 44`) showed `experienced > fresh` probe accuracy (`+0.23 ± 0.05 pp` at `H4`), fast Epoch-1 convergence (`~94.7%`), and minimal neuron dormancy (`0–5/256` in M10).
- Extending to `10` tasks with `SGD` in M12 (`hist10`) raised prior forgetting (`20.12%`) and narrowed the `H9` probe gap (`+0.09 pp`), but did not cross into negative plasticity gaps or escape Epoch-5 ceiling saturation (`~97.8%`).

Testing future redundancy-aware neuron recycling on a baseline that does not lose plasticity cannot demonstrate plasticity preservation. Rather than tuning hyperparameters opportunistically to force negative numbers, M13 performs a structured calibration across three pre-registered axes to choose a scientifically clean, computationally feasible, sensitive benchmark.

---

## 3. M9–M12 Audit Summary

Code and raw artifact inspection (`continual.py`, `plasticity_probe.py`, `permuted_mnist.py`, `tasks.py`, `plasticity_metrics.py`, `milestone_09..12` outputs) identified the structural limitations of the M9–M12 baseline:

| Dimension | M9–M12 Baseline State | Confirmed Limitation / Finding |
|---|---|---|
| **History length** | `5` tasks (`H0..H4`) in M9–M11; `10` tasks in M12 | `5` tasks (`25` epochs) produces mild stress (`+6.25%` forgetting); `10` tasks reaches `+20.12%` forgetting but `SGD` still holds `+0.09 pp` over fresh at `H9`. |
| **Task similarity & invariance** | Pixel permutations, **fixed labels `0..9`** | Output head (`fc2: 256->10`) stays aligned to MNIST digit class slots, yielding fast `25`-batch warm-start (`83.24%–85.04%` vs. `77.20%` fresh). |
| **Optimizer** | Hardcoded `torch.optim.SGD(lr=0.05)` (`continual.py`, `plasticity_probe.py`) | Adaptive moment optimizers (`Adam`), standard in continual LoP studies, were untested in M9–M12 (`create_optimizer` added in M13). |
| **Capacity & budget** | `hidden_dim=256` (M12 tested `64`), `probe_epochs=5` | `B=5` compresses probe gap `~7x` vs. `B=1` (`+1.93 pp -> +0.28 pp`); Epoch-5 accuracies saturate `>97.6%`. |
| **Probe cadence & isolation** | Epoch `0..5` logs + M12 `evaluate_sub_epoch_probe`; MPS RNG fixed in M12 | Train/test split hygiene and checkpoint isolation verified sound; `learning_gain = final - initial` confirmed confounded by Epoch-0 differences. |
| **Seed variance** | `n=3` (`42, 43, 44`, shared `probe_seed=10042`) in M12 | Tight late variance (`±0.05 pp` at `H4`), moderate Epoch-1 variance (`±0.66 pp`); insufficient `n < 5` for significance claims. |
| **Retention vs. plasticity** | Kept strictly separate (`accuracy_matrix` / $F_i$ vs. `permuted_mnist_probe`) | Maintained cleanly across M11–M12. |
| **Compute scaling** | `run_sequential_experiment` evaluates all `N x N` pairs | Eval time scales quadratically (`O(N^2)` passes: `~175s` at `N=10`, `~426s` at `N=20`). |

---

## 4. Candidate Benchmark Rationale *(Pre-Registered Prior to Pilots)*

### Rejected Non-Selected Alternatives
- **Split MNIST (`0-1, 2-3, 4-5, 6-7, 8-9`):** Rejected because it caps sequences at `5` binary tasks, alters output arity (`10 -> 2`), and saturates even higher (`>99%`), reducing sensitivity rather than improving it.
- **Random-Label Memorization MNIST:** Rejected because random per-sample labels eliminate test generalization (`~10%` test accuracy), preventing valid test-accuracy and threshold-speed probing.
- **Rotated MNIST:** Not selected because bilinear rotation alters MNIST pixel statistics/padding and slows CPU per-batch preprocessing across `10–20` tasks.

### Selected Candidate Axes
1. **Candidate A (`candA_perm20_sgd`): Extended Permuted MNIST (`20` tasks, `SGD lr=0.05`)**
   - *Rationale:* M12 `hist10` showed `H1 (+0.43 pp) -> H4 (+0.17 pp) -> H9 (+0.09 pp)` monotonic attenuation. Doubling to `20` tasks (`4x` M11) tests whether prolonged Permuted MNIST under unchanged `SGD` crosses below zero while remaining computationally bounded (`~17–19 min`, vs. `50+` tasks blowing up `O(N^2)` eval) and preserving exact `H0..H9` backwards comparability.
2. **Candidate B (`candB_labelperm10_sgd`): Label-Permuted MNIST (`10` tasks, `SGD lr=0.05`)**
   - *Rationale:* Holds normalized `(1, 28, 28)` MNIST inputs invariant while applying distinct bijective `10`-class label permutations `sigma_t: {0..9} -> {0..9}` per task (`Task 0` = identity; probe = unseen bijection from `10! = 3,628,800` possibilities). Tests the orthogonal non-stationarity axis (**concept/output-head shift** vs. Candidate A's **input-coordinate shift**), removing fixed-`fc2` warm-start while preserving exact single-task MNIST difficulty (`~97.6%–97.7%`). Paired directly against `m12_ref_perm10_sgd` at `10` tasks.
   - *Known risk/limitation documented pre-run:* Shared `fc1` spatial stroke detectors could produce either strong positive feature transfer OR severe Epoch-0 output-logit anti-alignment before `fc2` adapts.
3. **Candidate C (`candC_perm10_adam`): Optimizer Protocol Factor (`10`-task Permuted MNIST + `Adam(lr=0.001)`)**
   - *Rationale:* M12 already tested width (`64`) and budget (`B=1..5`). Keeping task count (`10`), `BaselineMLP(784, 256, 10)`, and probe task (`permuted_mnist_probe`) fixed to `m12_ref_perm10_sgd`, changing **one** protocol factor (`torch.optim.Adam(lr=0.001)`, standard PyTorch default without tuning) evaluates whether adaptive second-moment updates expose clearer continual plasticity loss than vanilla `SGD`. In probes, both `experienced` and `fresh_reference` start with fresh `Adam(lr=0.001)` optimizer state so weight-state plasticity is compared cleanly.

---

## 5. Experimental Design & Controls

- **Model Architecture:** `BaselineMLP(input_dim=784, hidden_dim=256, output_dim=10)` with ReLU hidden activation and `CrossEntropyLoss` (`203,530` trainable parameters).
- **Preprocessing & Splits:** Torchvision MNIST `(1, 28, 28)` normalized (`mean=0.1307, std=0.3081`), `60,000` train / `10,000` test, `batch_size=64`, `test_batch_size=256`.
- **Seeds & Probe Isolation:** History `seed=42`, `fresh_init_seed=42` (`fixed` mode), `probe_seed=10042` (`permuted_mnist_probe`) for Candidates A/C and `probe_seed=20042` (`label_permuted_mnist_probe`) for Candidate B; full Python/NumPy/Torch CPU/MPS/CUDA RNG snapshot/restore around every stage probe.
- **Metrics Suite (`research/analysis/plasticity_metrics.py`):** Initial (`Ep0`) acc/loss, Epoch-1 (`Ep1`) acc, Epoch-5 (`Ep5`) final acc/loss, normalized trapezoidal `auc_accuracy`, `post_start_mean_accuracy` (`epochs 1..5`), `epochs_to_threshold` (`0.90, 0.95, 0.97`), raw `learning_gain` (flagged as confounded when `Ep0` differs), sub-epoch steps `(0, 25, 50, 100, 200, 400, 938)`, and separate history retention/forgetting $F_i = \max_{k \ge i} A_{k,i} - A_{T,i}$.

---

## 6. Pilot Experiments Inventory & Execution Labels

| Experiment / Group | Label | Experiment ID / Reference | Config Summary |
|---|---|---|---|
| **M12 Reference (`Permuted MNIST 10t, SGD`)** | **Executed** *(M12)* | `milestone_12_hist10_20261129T114642Z_seed42` | `10` tasks, `SGD(0.05)`, `w=256`, probes `(0,4,9)` |
| **Pilot 1 / Candidate A (`Permuted MNIST 20t, SGD`)** | **Executed** | `milestone_13_candA_perm20_sgd_20261129T122747Z_seed42` | `20` tasks, `SGD(0.05)`, `w=256`, probes `(0,4,9,14,19)` + sub-epoch |
| **Pilot 2 / Candidate B (`Label-Permuted MNIST 10t, SGD`)** | **Executed** | `milestone_13_candB_labelperm10_sgd_20261129T124635Z_seed42` | `10` tasks, `SGD(0.05)`, `w=256`, probes `(0,4,9)` + sub-epoch |
| **Pilot 3 / Candidate C (`Permuted MNIST 10t, Adam`)** | **Executed** | `milestone_13_candC_perm10_adam_20261129T134407Z_seed42` | `10` tasks, `Adam(0.001)`, `w=256`, probes `(0,4,9)` + sub-epoch |
| **Confirmatory Multi-Seed Suite (`n >= 5`)** | **Proposed** | Planned M14 | `n >= 5` independent `(hist_seed, fresh_seed, probe_seed)` triples on calibrated regime |

---

## 7. Experimental Results & 8. Learning Curves

All values below are extracted directly from [`candidate_comparison.csv`](file:///Users/yugjain/Desktop/DeepLearning/results/milestone_13_20261129T122747Z_calibration/candidate_comparison.csv), [`sub_epoch_candidates.csv`](file:///Users/yugjain/Desktop/DeepLearning/results/milestone_13_20261129T122747Z_calibration/sub_epoch_candidates.csv), and each candidate's `summary.json`.

### 7.1 Probe Endpoint & Curve Summary Across Regimes (`Exp - Fresh`)

| Candidate | Stage | Fresh `Ep1 -> Ep5` (`Loss`) | Exp `Ep0` (`Loss`) | Exp `Ep1` (`Gap`) | Exp `Ep5` (`Gap`) | `AUC Gap` | `Post-Start Mean Gap` | `Final Loss Gap` | `Ep to 0.97` (`E / F`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|:---:|
| **`m12_ref_perm10_sgd`** | `H0` | `92.94% -> 97.69%` (`0.0749`) | `14.38%` (`3.15`) | `94.86%` (`+1.92`) | `97.92%` (`+0.23`) | `+1.28` | `+0.78` | `-0.0075` | `2 / 4` |
| `m12_ref_perm10_sgd` | `H9` | `92.94% -> 97.69%` (`0.0749`) | `15.07%` (`6.29`) | `94.75%` (`+1.81`) | `97.78%` (`+0.09`) | `+1.27` | `+0.69` | `-0.0048` | `2 / 4` |
| **`candA_perm20_sgd`** | `H14` | `92.94% -> 97.69%` (`0.0749`) | `11.37%` (`8.30`) | `95.73%` (`+2.79`) | `97.83%` (`+0.14`) | `+1.14` | `+0.94` | `-0.0040` | `2 / 4` |
| `candA_perm20_sgd` | `H19` | `92.94% -> 97.69%` (`0.0749`) | `8.66%` (`7.87`) | `95.01%` (`+2.07`) | `97.72%` (`+0.03`) | `+0.63` | `+0.68` | `+0.0007` | `2 / 4` |
| **`candB_labelperm10_sgd`** | `H0` | `94.70% -> 97.60%` (`0.0800`) | `9.56%` (`10.95`) | `96.21%` (`+1.51`) | `97.72%` (`+0.12`) | `+0.50` | `+0.50` | `-0.0034` | `3 / 4` |
| `candB_labelperm10_sgd` | `H4` | `94.70% -> 97.60%` (`0.0800`) | `0.27%` (`14.47`) | `96.17%` (`+1.47`) | `97.62%` (`+0.02`) | `-0.47` | `+0.45` | `-0.0034` | `3 / 4` |
| `candB_labelperm10_sgd` | `H9` | `94.70% -> 97.60%` (`0.0800`) | `0.28%` (`12.08`) | `95.94%` (`+1.24`) | `97.46%` (`-0.14`) | `-0.61` | `+0.29` | `+0.0091` | `4 / 4` |
| **`candC_perm10_adam`** | `H0` | `96.08% -> 97.83%` (`0.0722`) | `11.21%` (`5.78`) | `96.19%` (`+0.11`) | `97.76%` (`-0.07`) | `+0.23` | `+0.02` | `+0.0080` | `2 / 2` |
| `candC_perm10_adam` | `H4` | `96.08% -> 97.83%` (`0.0722`) | `15.02%` (`19.45`) | `95.04%` (`-1.04`) | `97.40%` (`-0.43`) | `-0.22` | `-0.84` | `+0.0222` | `5 / 2` |
| `candC_perm10_adam` | `H9` | `96.08% -> 97.83%` (`0.0722`) | `12.28%` (`13.67`) | `93.95%` (`-2.13`) | `97.26%` (`-0.57`) | `-0.97` | `-1.34` | `+0.0386` | `5 / 2` |

*(All gap columns are reported in percentage points `pp`, except `Final Loss Gap`, which is cross-entropy loss `exp - fresh`.)*

### 7.2 Sub-Epoch Epoch-1 Adaptation Trajectories (`sub_epoch_candidates.csv`)

| Candidate & Condition | `step 0` | `step 25` (`1.6k`) | `step 50` (`3.2k`) | `step 100` (`6.4k`) | `step 200` (`12.8k`) | `step 400` (`25.6k`) | `step 938` (`60k`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Cand A (`SGD`)** `fresh_seed42` | `9.19%` | `77.20%` | `85.43%` | `89.10%` | `90.92%` | `92.24%` | `94.49%` |
| Cand A `H0` / `H9` / `H19` | `14.38 / 15.07 / 8.66%` | `85.04 / 83.90 / 83.33%` | `89.11 / 88.63 / 88.09%` | `91.76 / 91.79 / 91.07%` | `93.49 / 93.47 / 92.49%` | `94.68 / 94.74 / 94.59%` | `96.41 / 96.16 / 96.04%` |
| **Cand B (`LabelPerm SGD`)** `fresh_seed42` | `9.43%` | `80.56%` | `86.58%` | `89.13%` | `90.35%` | `92.65%` | `94.58%` |
| Cand B `H0` / `H4` / `H9` | `9.56 / 0.27 / 0.28%` | `82.78 / 81.00 / 79.72%` | `88.71 / 87.43 / 85.48%` | `91.32 / 91.60 / 90.47%` | `93.30 / 92.54 / 92.38%` | `95.16 / 94.71 / 94.43%` | `96.01 / 96.02 / 95.90%` |
| **Cand C (`Adam 1e-3`)** `fresh_seed42` | `9.19%` | **`84.76%`** | `88.76%` | `89.64%` | `92.50%` | `94.42%` | **`96.97%`** |
| Cand C `H0` / `H4` / `H9` | `11.21 / 15.02 / 12.28%` | `78.67 / 65.54 / 62.55%` | `86.71 / 77.09 / 75.35%` | `90.10 / 85.18 / 83.04%` | `92.43 / 89.07 / 87.32%` | `94.08 / 91.86 / 90.99%` | `96.42 / 94.38 / 94.05%` |

- **Curve Shape Finding:** Candidate C exhibits the sharpest, cleanest, epoch-wide separation across the entire learning curve: at `H9` under `Adam`, experienced trails fresh by **`-22.21 pp` at `step=25`**, **`-6.60 pp` at `step=100`**, **`-2.92 pp` at `step=938`**, **`-2.13 pp` at Epoch 1**, and **`-0.57 pp` at Epoch 5**, with complete curves `H0..H9` showing progressive monotonic loss of early and late optimization speed (`Ep0..5`: `97.76% -> 97.40% -> 97.26%`, losses `0.0802 -> 0.0944 -> 0.1109`).

---

## 9. Retention and Forgetting Analysis *(Strictly Separate from Plasticity)*

| Candidate | # Tasks | Immediate History Acc Range (`A_{i,i}`) | Final Seen Mean Accuracy | Mean Prior Forgetting (`F_i`) |
|---|---:|---:|---:|---:|
| `m12_ref_perm10_sgd` | `10` | `97.66% – 97.99%` | `79.68%` | `+20.12%` |
| `candA_perm20_sgd` | `20` | `97.45% – 97.99%` (`first 97.69%, last 97.65%`) | `63.18%` | `+36.34%` |
| `candB_labelperm10_sgd` | `10` | `97.52% – 97.90%` (`first 97.69%, last 97.72%`) | `16.83%` | `+89.81%` |
| `candC_perm10_adam` | `10` | `97.09% – 97.92%` (`first 97.92%, last 97.49%`) | `56.79%` | `+45.21%` |

- **Distinction Guardrail:** Forgetting (`F_i`) measures retention of past mappings when parameters update on new mappings — e.g., Candidate B shows extreme `+89.81%` forgetting solely because class labels are mutually inverted across tasks, while retaining `+1.24 pp` Epoch-1 forward adaptation speed (`+0.29 pp` `post_start_mean_gap`). Forgetting alone is never treated as LoP. Notably, even on immediate sequential task performance (`A_{i,i}`), `SGD` stayed flat (`~97.65%–97.9%` through Task 19), whereas `Adam` showed mild sequential decline (`97.92%` on Task 0 down to `97.09%–97.49%` on Tasks 8–9).

---

## 10. Plasticity Analysis

Evaluating operational plasticity (adaptation on an isolated, unseen probe vs. a freshly initialized baseline under matched optimizer & batch order):
- **Candidate A (`Permuted MNIST 20t, SGD`):** `H0` (`+1.28 pp` AUC) → `H9` (`+1.27 pp` AUC) → `H19` (`+0.63 pp` AUC, `+0.68 pp` `post_start_mean_gap`, `+0.03 pp` Epoch-5 gap). Shows gradual attenuation (`+0.23 -> +0.03 pp` over 20 tasks) without crossing below fresh accuracy even after `100` cumulative history epochs.
- **Candidate B (`Label-Permuted MNIST 10t, SGD`):** `Epoch-0` anti-alignment (`0.27%`, loss `14.47` at `H4`) distorts `learning_gain_gap` (`+9.18 pp`) and `auc_gap` (`-0.47 pp`), while `post_start_mean_gap` stays positive (`+0.50 -> +0.45 -> +0.29 pp`) and `Epoch-1` stays `+1.24 pp` ahead via `fc1` stroke reuse despite a `-0.14 pp` Epoch-5 dip. Confounded separation of head interference vs. feature plasticity.
- **Candidate C (`Permuted MNIST 10t, Adam`):** Clean, uniform Epoch-0 class baseline (`11.21%–15.02%` vs. `9.19%` fresh), paired with progressive deterioration across every probe metric from `H0` through `H9` (`ep1_gap: +0.11 -> -1.04 -> -2.13 pp`, `post_start_mean_gap: +0.02 -> -0.84 -> -1.34 pp`, `auc_gap: +0.23 -> -0.22 -> -0.97 pp`, `final_gap: -0.07 -> -0.43 -> -0.57 pp`, `final_loss_gap: +0.0080 -> +0.0222 -> +0.0386`, `ep_to_0.97: 2 -> 5 -> 5` vs. `2` fresh). Because the probe resets optimizer moments (`m=0, v=0`) identically for both conditions, the deficit reflects learned parameter-state deterioration rather than carried-over Adam moment mismatch.

---

## 11. Seed Analysis & 12. Statistical Analysis

- **Executed in M13:** Bounded single-seed pilots (`seed=42`, `fresh_init_seed=42`, fixed probe permutations `10042` / `20042`). With `n=1`, within-candidate standard errors and significance tests do **not** exist in M13 and no inferential claim is made.
- **Historical Variance Anchor (`M12 n=3` Paired SGD Pilot):** Across `seeds {42, 43, 44}` on `5`-task Permuted MNIST (`SGD lr=0.05`), `fresh_reference` variance was small (`97.69%–97.71%` at Epoch 5, `92.94%–93.31%` at Epoch 1) and paired `H4` `SD` was `±0.05 pp` (`final_accuracy_pct`), `±0.35 pp` (`auc_accuracy_pct`), and `±0.66 pp` (`epoch1_accuracy_pct`).
- **Proposed Seed Strategy for Confirmatory Experiments (`n >= 5`, Phase 5):**
  1. **Sample size:** Minimum **`n = 5` independent seeds** (`e.g. seed_base in {42, 43, 44, 45, 46}`), yielding `df = 4` ($t_{0.975,4} = 2.776$) vs. M12's wide `df = 2` ($t_{0.975,2} = 4.303$).
  2. **Pairing & independent randomness:** For each replicate `r in 1..5`, use a **paired comparison** at each probed stage (`experienced_r - fresh_r`) where BOTH conditions run on the same probe task and DataLoader shuffle seed, **while assigning each replicate `r` independent seeds** for history permutation stream (`history_seed_r`), fresh initialization (`fresh_init_seed_r`), probe task permutation (`probe_perm_seed_r`), and probe DataLoader shuffle (`probe_shuffle_seed_r` decoupled from `probe_perm_seed_r`). This removes single-permutation and single-init coupling present in M11/M12 (`probe_seed=10042`).
  3. **Summary & Inference Plan:** Report per-stage mean, sample `SD` (`ddof=1`), `SEM`, paired `diff = exp - fresh`, two-sided `95% Student-t CI`, paired `t`-statistic, and non-parametric sign/direction consistency across all `n` seeds, keeping `n >= 5` clearly separated from `n < 5` exploratory pilots.

---

## 13. Computational Cost

Observed wall-clock timings on Apple Silicon `mps` (`total_elapsed_sec = 2191.85s` active execution across M13, plus `~12.6s` Python orchestration overhead):

| Run | History Train | History Cross-Eval | Probes Elapsed | Sub-Epoch Check | Total Active Time |
|---|---:|---:|---:|---:|---:|
| `m12_ref_perm10_sgd` (`10t, 3 probes`) | `143.91s` | `174.68s` | `190.08s` | — | `508.72s` (`~8.5m`) |
| `candA_perm20_sgd` (`20t, 5 probes`) | `301.86s` | `426.48s` | `326.19s` | `20.3s` | `1074.9s` (`~17.9m`) |
| `candB_labelperm10_sgd` (`10t, 3 probes`) | `143.30s` | `178.80s` | `185.84s` | `17.4s` | `525.4s` (`~8.8m`) |
| `candC_perm10_adam` (`10t, 3 probes`) | `172.79s` | `184.50s` | `210.31s` | `23.6s` | `591.2s` (`~9.9m`) |

- Note on wall-clock environment: During M13 execution, macOS entered sleep between checkpoints, lengthening wall-clock elapsed duration without affecting active GPU/CPU execution or `perf_counter()` active timings recorded above (`~9.9 min` active per 10-task `Adam` replicate, meaning a full **`n=5` confirmatory sweep = `~49–50 min`** active runtime on `mps`, or `~30 min` if future-task eval cells are optionally deferred).

---

## 14. Benchmark Selection Criteria Evaluation

Evaluating each candidate against the 10 pre-specified criteria (`Pass`, `Partial`, `Weak`):

| Criterion | `candA_perm20_sgd` | `candB_labelperm10_sgd` | `candC_perm10_adam` |
|---|---|---|---|
| 1. Reproducibility | Pass | Pass | **Pass** |
| 2. Experimental isolation | Pass | Pass | **Pass** |
| 3. Learning-curve sensitivity | Weak (`+0.03 pp` at `H19`) | Partial (Epoch 0 confound) | **Pass (`Ep1 -2.13 pp`, `Ep5 -0.57 pp`, `ep97 5 vs 2`)** |
| 4. Avoidance of ceiling saturation | Weak (`97.72–97.92%`) | Partial (`97.46%` Ep5) | **Pass (`93.95–95.04%` Ep1, `97.26%` Ep5, loss `0.1109`)** |
| 5. Early adaptation discrimination | Partial (`-1.71 pp` vs `H0`) | Weak (mixed sign vs `fresh`) | **Pass (`step 25`: `62.55%` vs `84.76%` fresh)** |
| 6. Computational feasibility | Partial (`~17.9m / seed`) | Pass (`~8.8m / seed`) | **Pass (`~9.9m / seed`, `~50m` for `n=5`)** |
| 7. Task-sequence scalability | Partial (`O(N^2)` eval `426s`) | Pass (`10` tasks) | **Pass (`10` tasks already informative)** |
| 8. Suitability for neuron interventions | Weak (near-ceiling `SGD`) | Weak (output-head rewrite dominates) | **Pass (head/hidden drift measurable without label rewrite)** |
| 9. Compatibility with baselines | Pass | Partial (needs label-perm baselines) | **Pass (matches CBP / ReDo literature + M12 `SGD` control)** |
| 10. Experimental control | Pass | Partial (Epoch-0 `0.27%` skew) | **Pass (clean `Ep0 ~11–15%`, fresh Adam reset in probe)** |

---

## 15. Final Benchmark Recommendation *(Phase 6 Direct Answers)*

1. **Primary benchmark regime going forward:** **`10`-task Permuted MNIST with `Adam(lr=0.001)` (`BaselineMLP 784->256->10`)**, probing `H0, H4, H9` plus Epoch-1 sub-epoch checkpoints, alongside **`10`-task Permuted MNIST with `SGD(lr=0.05)`** retained as the **matched optimizer control**.
2. **Why more suitable than M11:** M11 (`5` tasks, `SGD`) saturated above `97.8%` with experienced beating fresh (`+0.17` to `+0.43 pp`), leaving zero degradation headroom to study plasticity loss or test future interventions; `10`-task Permuted MNIST with `Adam(lr=0.001)` exhibits clear monotonic Epoch-1 (`-2.13 pp`), AUC (`-0.97 pp`), post-start mean (`-1.34 pp`), Epoch-5 (`-0.57 pp`), final-loss (`+0.0386`), and sub-epoch (`-22.21 pp` at `step=25`) separation without introducing label-inversion confounds.
3. **Supporting evidence:** Monotonic trend across `H0 -> H4 -> H9` on `Adam` (`candC`), cleaner Epoch-0 baseline (`11.21%–15.02%`) than Candidate B (`0.27%`), `~2x` faster than `20`-task `SGD` (`candA`), and direct compatibility with M9–M12 code and CBP/ReDo baselines.
4. **Insufficient evidence:** `candC` was evaluated on **`seed=42` (`n=1`) only**; seed-to-seed reproducibility, weight-norm / dead-ReLU trajectories under `Adam`, and longer horizons (`>10` tasks) under `Adam` remain unverified.
5. **Ceiling saturation:** Substantially mitigated at early/intermediate metrics (`Ep1 = 93.95%` vs `96.08%`, `step=25 = 62.55%` vs `84.76%`, `ep_to_0.97 = 5 vs 2`), though Epoch-5 accuracy (`97.26%`) remains high and should be paired with `final_loss`, `AUC`, `post_start_mean`, and sub-epoch metrics.
6. **Probe curve informativeness:** High when reporting both full-curve `AUC` / `post_start_mean` and Epoch-1 sub-epoch steps (`0, 25, 50, 100, 200, 400, 938`).
7. **Recommended history length:** `10` Permuted MNIST tasks (`H0..H9`, `5` epochs/task = `50` history epochs); extendable cleanly once multi-seed `10`-task dynamics are confirmed.
8. **Recommended model architecture:** `BaselineMLP(784 -> 256 ReLU -> 10)` (consistent across M7–M13, fast on `mps`, sufficient neurons for M10/M14 dormancy & redundancy diagnostics).
9. **Recommended optimizer & training budget:** `Adam(lr=0.001)` (PyTorch defaults `betas=(0.9, 0.999)`) as primary LoP-exhibiting optimizer; `SGD(lr=0.05)` as matched control; `5` epochs/task history + `5` epochs probe (plus Epoch-1 sub-epoch evaluation).
10. **Recommended probe protocol:** Sparse stage probing at `H0, H4, H9` using isolated checkpoint loading, fresh probe optimizer state (`Adam lr=0.001`) for both `experienced` and `fresh_reference`, full RNG save/restore, and sub-epoch step tracking inside Epoch 1.
11. **Recommended seed strategy:** Confirmatory `n >= 5` independent paired replicates (`seed_base in {42..46}`), with independent `history_seed`, `fresh_init_seed`, `probe_perm_seed`, and decoupled `probe_shuffle_seed` per replicate.
12. **Estimated computational cost:** `~591s` (`~9.9 min`) per `seed` on Apple Silicon `mps`, i.e., `~49–50 min` for `n=5` replicates.
13. **Remaining limitations:** Single-seed status of `candC` in M13; decoupled `probe_shuffle_seed` vs `probe_perm_seed` not yet split in `PlasticityProbeConfig`; `eval` matrix `O(N^2)` quadratic cost; unmeasured hidden dormancy/weight norms under `Adam`.
14. **What M14 should investigate:** Run `n >= 5` multi-seed confirmatory runs + M10-style hidden neuron diagnostics (dormancy, dead ReLUs, weight-norm growth, pairwise activation redundancy/effective rank) on `10`-task Permuted MNIST (`Adam lr=0.001` vs `SGD lr=0.05` control) **before** implementing neuron recycling in M15.

---

## 16. Proposed Future Experimental Protocol *(Not Yet Executed — Phase 7)*

- **Benchmark:** Permuted MNIST (Primary: `Adam lr=0.001`; Secondary Control: `SGD lr=0.05`)
- **Task Sequence & History Length:** `10` Permuted MNIST tasks (`H0..H9`), `5` epochs/task (`batch_size=64`, `test_batch_size=256`, normalized MNIST `(0.1307, 0.3081)`)
- **Model Architecture:** `BaselineMLP(784, 256, 10)` (`ReLU`, `CrossEntropyLoss`)
- **Probe Task & Cadence:** Unseen `permuted_mnist_probe` per replicate (`probe_epochs=5`), probing stages `H0, H4, H9` with Epoch-1 sub-epoch steps `(0, 25, 50, 100, 200, 400, 938)` and fresh probe optimizer initialization in both arms
- **Plasticity Metrics:** `step_25..938`, `epoch_1_accuracy`, `post_start_mean_accuracy`, normalized `auc_accuracy`, `final_accuracy`, `final_loss`, `epochs_to_threshold` (`0.90, 0.95, 0.97` with `not_reached` handling), `exp - fresh` paired gaps (plus observational hidden dormancy & redundancy diagnostics)
- **Retention Metrics:** Cross-task `accuracy_matrix`, `final_seen_tasks_mean_accuracy`, and prior-task forgetting $F_i = \max_{k \ge i} A_{k,i} - A_{T,i}$ kept separate from LoP
- **Seed & Statistical Plan:** `n >= 5` independent `(history_seed, fresh_init_seed, probe_perm_seed, probe_shuffle_seed)` replicates; paired `exp - fresh` differences summarized with mean, sample `SD` (`ddof=1`), `SEM`, Student-$t$ `95% CI` ($df = n - 1$), and paired `t`-statistic; no claims below `n=5`
- **Reproducibility & Compute Logging:** Clean Git commit pre-launch (`working_tree_clean=True`), device/PyTorch/OS capture, immutable `results/` & `checkpoints/`, synchronized train/eval/probe wall-clock timings (`pytorch.mps.synchronize()`).

---

## 17. Limitations, 18. Negative / Inconclusive Findings & 19. Recommendations for M14

- **Inconclusive / Negative Findings:** Extending Permuted MNIST under `SGD(lr=0.05)` to `20` tasks (`candA`) did **not** yield negative accuracy or AUC gaps (`H19`: `+0.03 pp` final, `+0.63 pp` AUC, `97.72%` vs `97.69%`), making long `SGD` sweeps on Permuted MNIST compute-heavy (`17.9m/seed`) with very low LoP signal-to-noise. Candidate B (`LabelPermutedMNIST`, `10` tasks `SGD`) yielded massive forgetting (`89.81%`) and Epoch-0 anti-alignment (`0.27%`) without clean plasticity degradation (`post_start_mean_gap = +0.29 pp` at `H9`).
- **M14 Priorities:** (1) Decouple `probe_shuffle_seed` from `probe_seed` in `PlasticityProbeConfig`; (2) Execute `n = 5` confirmatory replicates of `10`-task Permuted MNIST (`Adam lr=0.001`) alongside `M10` neuron dormancy / activation redundancy / weight-norm tracking; (3) Keep neuron recycling / CBP deferred until M14 confirms the `n=5` baseline LoP distribution and correlates it with neuron diagnostics.

---

## 20. Complete Reproducibility Information

- **Command:** `python3 -m experiments.milestone_13`
- **Git Commit:** `48fdd8d0064048acaa5ade1e5998da44552d5b93` (`main`, `working_tree_clean=True`)
- **Output Bundle:** `results/milestone_13_20261129T122747Z_calibration/` (`raw_metrics.json`, `candidate_comparison.csv`, `sub_epoch_candidates.csv`) plus sub-experiment directories `milestone_13_candA_perm20_sgd_20261129T122747Z_seed42`, `milestone_13_candB_labelperm10_sgd_20261129T124635Z_seed42`, and `milestone_13_candC_perm10_adam_20261129T134407Z_seed42` (and corresponding `checkpoints/milestone_13_*`).
- **Tests:** `python3 -m unittest discover -s tests -v` (`86` offline tests passed across Milestones 1–13; `2` optional live MNIST integration tests — `test_optional_live_mnist_integration` and `test_optional_live_permuted_mnist_integration` — skipped unless `RUN_MNIST_INTEGRATION=1`).
