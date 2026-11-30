# Milestone 15 — Preregistered Controlled Neuron Recycling Intervention Protocol

- **Preregistration Status:** Written and committed **prior** to executing any Milestone 15 intervention runs (`experiments/milestone_15.py`). No selection algorithm, budget, recycling rule, or primary endpoint will be altered after inspecting intervention outcomes.
- **No-Tuning & Scope Guardrails:** This milestone is a bounded, controlled intervention pilot on M14's verified `Adam(lr=0.001)` `H9` history networks (`n = 5` independent replicates). It does **not** claim redundancy from correlation/dormancy, does **not** claim causality from observational M14 metrics, and does **not** modify source M14 checkpoints or historical M14 results.

---

## 1. Research Questions

1. **Primary Question:** Can selective hidden-neuron recycling at `H9` improve operational plasticity (five-epoch probe adaptation) relative to an untouched no-recycling baseline, and does a neuron-selection strategy outperform random recycling at the same intervention budget?
2. **Secondary Question:** What is the retention cost (pre-intervention vs. immediate post-intervention vs. post-probe historical-task test accuracy across Tasks `0..9`), if any, associated with each recycling strategy?

---

## 2. History Cohort Provenance & Fresh-Reference Policy

Rather than retraining history models unnecessarily, M15 branches identically from the five verified M14 `Adam(lr=0.001)` `H9` checkpoints (`BaselineMLP(784, 256, 10)`, trained sequentially across `10`-task Permuted MNIST for `5` epochs/task, `batch_size=64`):

| Replicate | Source M14 `experiment_id` | Source `H9` Checkpoint Path & SHA-256 Prefix | `history_perm_seed` | `probe_perm_seed` | `probe_shuffle_seed` | M14 `fresh_init_seed` |
|---:|---|---|---:|---:|---:|---:|
| `1` | `milestone_14_adam_rep1_20261129T151724Z_seed830505321` | `checkpoints/...rep1.../task_09_permuted_mnist_task_09.pt` (`6979b862a46a59fe`) | `767904871` | `678998159` | `276698768` | `171765610` |
| `2` | `milestone_14_adam_rep2_20261129T153113Z_seed598743022` | `checkpoints/...rep2.../task_09_permuted_mnist_task_09.pt` (`5e347600d0958bf4`) | `963501223` | `362598122` | `61016879` | `507714392` |
| `3` | `milestone_14_adam_rep3_20261129T154040Z_seed877365325` | `checkpoints/...rep3.../task_09_permuted_mnist_task_09.pt` (`02d5be2914835bef`) | `480799638` | `834799599` | `634468656` | `180323243` |
| `4` | `milestone_14_adam_rep4_20261129T155036Z_seed145131482` | `checkpoints/...rep4.../task_09_permuted_mnist_task_09.pt` (`8189db3849acb0cd`) | `867458911` | `182367363` | `335011045` | `762171060` |
| `5` | `milestone_14_adam_rep5_20261129T160006Z_seed607926208` | `checkpoints/...rep5.../task_09_permuted_mnist_task_09.pt` (`f74608aa1b09259f`) | `621474927` | `942399261` | `171880229` | `72933541` |

- **Source Checkpoint Immutability:** Source `.pt` files are opened read-only and verified by SHA-256 before and after runs. Each arm writes its own branch checkpoints under `checkpoints/milestone_15_*/`.
- **Fresh Reference Comparison:** Valid M14 `fresh_reference` trajectories (`fresh_init_seed_r` on identical `probe_perm_seed_r` and `probe_shuffle_seed_r` using `Adam lr=0.001`) are reused from M14's `results/milestone_14_adam_rep*/summary.json` and `results/milestone_14_20261129_confirmatory/sub_epoch_replicates.csv` to contextualize how much of the M14 `H9` adaptation deficit (`-2.79 pp` Epoch 1 / `-1.00 pp` Epoch 5) any arm recovers.

---

## 3. Four Intervention Arms & Selection Algorithms

Each replicate branches into four paired arms at `H9` under an intervention target budget of **`k = 26`** hidden neurons (`26 / 256 ≈ 10.16%`):

1. **Arm A (`baseline` — No Recycling Baseline):** Starts from an untouched clone of `H9` weights with a fresh `Adam(lr=0.001)` probe optimizer (`0` neurons modified).
2. **Arm B (`random` — Random Neuron Recycling):** Draws `26` distinct hidden neuron indices uniformly without replacement from `{0, ..., 255}` using `np.random.default_rng(np.random.SeedSequence([random_selection_seed_r]))` (sorted ascending). Uses zero activation, similarity, historical, or probe statistics.
3. **Arm C (`dormancy` — Operational Dormancy Recycling):**
   - Evaluates `activation_rate[j] = mean(A[:, j] > 0)` over the documented historical training sample (`A` of shape `(1000, 256)`).
   - Eligibility criterion: operational M10 threshold **`activation_rate[j] <= 0.01` (`<= 1%`)**.
   - Eligible neurons are ranked by `(activation_rate[j] ascending, mean_activation[j] ascending, neuron_index ascending)` and up to `26` are selected.
   - **Strict No-Relaxation Rule:** If `eligible_count < 26`, ONLY the eligible neurons are recycled (`selected_count = eligible_count`). The `<= 0.01` threshold is **never** relaxed, the budget is **never** artificially topped up to `26`, and `eligible_count`, `selected_count`, and `budget_shortfall = 26 - selected_count` are logged and reported explicitly as a key methodological finding/limitation.
4. **Arm D (`similarity` — Similarity-Informed Recycling):**
   - Evaluates the `256 x 256` pairwise Pearson correlation matrix `R = compute_pearson_correlation_matrix(A)` (`src/neuron_analysis.py`) on the *exact same* historical training sample matrix `A`.
   - Zeroes the self-diagonal `R[j, j]`.
   - **Explicit Undefined-Correlation Policy:** Constant-activation neurons (`std == 0` across all `1,000` samples, yielding all-`NaN` correlation rows) have `is_constant=True`, `undefined_pair_count = 255`, and score `-1.0` so they are ranked *below* all valid non-constant neurons (not fabricated with arbitrary `0` or `1` correlations, and avoiding overlap with constant/dead neurons). For every valid non-constant neuron `j`, finite off-diagonal `|R[j, m]|` values (`m != j`, ignoring any `NaN` columns) are extracted; its heuristic score is **`mean` of its top `5` largest finite off-diagonal `|R[j, m]|` values** (or all valid finite entries if fewer than `5` non-constant neurons exist).
   - Non-constant neurons are ranked by `(similarity_score[j] descending, neuron_index ascending)`, selecting the top `26`.
   - This score is strictly an operational similarity-informed heuristic, **not** proof of functional redundancy or interchangeability.

---

## 4. Selection-Data Safeguards & M15 Seed Plan

- **Historical Selection Dataset (`1,000` samples):** For each replicate `r`, rebuild `TaskSequence` (`10`-task Permuted MNIST) using `history_perm_seed_r` and sample **`100` training examples per historical task (`task_00..task_09`)** deterministically from **`task.train_dataset`** via `sample_diagnostic_indices(..., sample_size=100, seed=selection_sampling_seed_r, task_index=t)` in `model.eval()` + `torch.no_grad()`.
- **Strict Isolation Invariant:** Selection uses **zero** historical test data (`test_dataset`), **zero** unseen probe training/test inputs or labels, **zero** probe accuracy/loss values, and **zero** future tasks. Selection is run **once per replicate** before any arm probe begins, sharing the identical `(1000, 256)` historical activation matrix between Arms C and D.

M15-specific decoupled seeds (`np.random.SeedSequence([15000, r, tag, salt])`, disjoint from all M9–M14 seeds):

| Replicate | `selection_sampling_seed` | `random_selection_seed` | `param_reset_seed` | Shared Probe `shuffle_seed` (from M14) |
|---:|---:|---:|---:|---:|
| `1` | `879026070` | `644083346` | `356862736` | `276698768` |
| `2` | `935605190` | `929475970` | `212261943` | `61016879` |
| `3` | `122726633` | `558269471` | `571115865` | `634468656` |
| `4` | `979368255` | `660539894` | `858753271` | `335011045` |
| `5` | `451186151` | `367851377` | `528385784` | `171880229` |

*(Using replicate `r`'s matched `probe_shuffle_seed` identically across Arms A, B, C, and D enforces a clean randomized complete block design where arm differences are purely due to neuron selection & recycling without batch-order nuisance variance.)*

---

## 5. Audited Recycling Mechanics & Adam Optimizer-State Handling

- **Architecture Initialization Audit (`BaselineMLP`):** Both `fc1 = nn.Linear(784, 256)` and `fc2 = nn.Linear(256, 10)` in `BaselineMLP` are initialized with PyTorch's `nn.Linear` Kaiming-uniform scaling (`a = sqrt(5)`, equivalent to `U(-1/sqrt(fan_in), +1/sqrt(fan_in))`):
  - `fc1.weight`: `bound = 1 / sqrt(784) ≈ 0.035714` (row L2 norm `≈ 0.5774`)
  - `fc1.bias`: `bound = 1 / sqrt(784) ≈ 0.035714`
  - `fc2.weight`: `bound = 1 / sqrt(256) = 0.0625` (column L2 norm `≈ 0.1141`)
- **Per-Neuron Pathway Reset:** For every selected hidden neuron `j` (generated from a seeded CPU `torch.Generator(param_reset_seed_r)`):
  1. Incoming row `fc1.weight[j, :]` reinitialized from `U(-1/sqrt(784), +1/sqrt(784))`.
  2. Hidden bias `fc1.bias[j]` reinitialized from `U(-1/sqrt(784), +1/sqrt(784))`.
  3. Outgoing column `fc2.weight[:, j]` reinitialized from `U(-1/sqrt(256), +1/sqrt(256))`.
  - Unselected neurons `m != j` in `fc1.weight`, `fc1.bias`, `fc2.weight`, and the entire output bias `fc2.bias` remain bit-for-byte unchanged, verified by pre/post SHA-256 slice audits.
- **Adam Optimizer-State Audit & Slice Reset:**
  - M14 `H9` checkpoints persist model weights (`model_state_dict`) without historical Adam moments, and M14's validated probe protocol creates a fresh `torch.optim.Adam(model.parameters(), lr=0.001)` at the start of every probe run (`optimizer.state` is empty `{}` at `step=0`). Thus in M15, all four arms start probing with a fresh optimizer (`0` stale adaptive moments anywhere).
  - For general online/mid-training recycling and unit-tested completeness, `reset_adam_optimizer_state_for_neurons(optimizer, model, selected)` implements exact slice-level state clearing whenever `optimizer.state[param]` is populated: it zeros `exp_avg` and `exp_avg_sq` ONLY on `[selected, :]` (`fc1.weight`), `[selected]` (`fc1.bias`), and `[:, selected]` (`fc2.weight`), leaves all non-recycled neuron moments and `fc2.bias` state intact, and preserves `torch.optim.Adam`'s parameter-wide scalar `step` tensor so bias correction `1 / (1 - beta^t)` is never corrupted for non-recycled neurons.

---

## 6. Probe, Retention & Endpoint Definitions

- **Probe Schedule (All 4 Arms × 5 Replicates):** Identical `Adam(lr=0.001)`, `batch_size=64`, `test_batch_size=256`, `5` full epochs (no early stopping) on `permuted_mnist_probe`, plus separate Epoch-1 sub-epoch evaluation at steps `(0, 25, 50, 100, 200, 400, 938)` matching M14 (`evaluate_sub_epoch_probe`).
- **Retention Schedule (Tasks `0..9` Test Sets, Mean & Task-Wise):**
  1. **Pre-intervention:** Evaluated once on original `H9`.
  2. **Immediate post-intervention (pre-probe):** Evaluated on each intervened copy before probe training (`delta_immed = acc_post_interv - acc_pre`).
  3. **Post-probe (end of 5 probe epochs):** Evaluated on every arm (`delta_post_probe = acc_post_probe - acc_pre`, plus `arm_X - baseline`).
- **Preregistered Primary Endpoint:** **Paired difference in final 5-epoch probe test accuracy (`percentage points`, `pp`) between Arm D (`similarity`) and Arm A (`baseline`)** across the `n = 5` independent replicates:
  $$\Delta_{\text{primary}, r} = \text{FinalProbeAcc}_{r}(\text{similarity}) - \text{FinalProbeAcc}_{r}(\text{baseline}).$$
- **Secondary Plasticity Endpoints:** Initial (Ep 0), Epoch 1, Epoch 1–5 curves, sub-epoch Epoch-1 trajectory, final loss, `post_start_mean_accuracy` (Ep 1–5 mean), normalized AUC (`0..5`), learning gain (`Ep5 - Ep0`), threshold attainment (`0.90, 0.95, 0.97`), and gap relative to M14's `fresh_reference`.
- **Statistical Plan (`n = 5`):** Paired replicate differences, sample mean/SD (`ddof=1`), median/IQR, Cohen's $d_z$, two-sided paired Student-$t$ ($df = 4$) with `95% CI` and $p$-value, exact $2^5 = 32$ sign-flip randomization $p$-value, deterministic 10,000-resample bootstrap `95% CI`, direction consistency (`pos/neg` out of `5`), and leave-one-out range for: `similarity - baseline` (Primary), `random - baseline`, `dormancy - baseline`, `similarity - random`, `dormancy - random`, and `similarity - dormancy`. Multiplicity across secondary endpoints and secondary contrasts is explicitly noted (`unadjusted exploratory secondary inference`).

---

## 7. Methodological Limitations Anticipated at $n = 5$

1. Small sample size ($n = 5, df = 4$): minimum exact two-sided $2^5$ sign-flip $p$-value is `2/32 = 0.0625`; consistency across replicates, magnitude, and retention trade-offs matter jointly with $p$-values.
2. Global historical pooling across Tasks `0..9` at `<= 1%` activation rate may yield `eligible_count < 26` (even `0`) if neurons remain active on earlier tasks despite shifting off Task 9; under our strict no-relaxation rule, this budget shortfall is preserved and reported rather than concealed.
3. Because M14 `H9` checkpoints saved model weights only (no history Adam `exp_avg`/`exp_avg_sq`), M15 tests **parameter recycling under fresh probe optimization** (`t = 0`), not stale-history-moment clearing during uninterrupted continual training (reserved for M16 if warranted).
