# Milestone 14 — Preregistered Confirmatory Protocol

- **Preregistration Status:** Committed **prior** to executing any M14 confirmatory runs (`experiments/milestone_14.py`). No protocol edits will be made after examining confirmatory outputs except to document unavoidable deviations if any occur.
- **Exclusion of Exploratory Pilot:** Milestone 13's `seed=42` pilot (`milestone_13_candC_perm10_adam_20261129T134407Z_seed42`) is strictly exploratory and **must not** be pooled into the `n = 5` M14 confirmatory sample.
- **No-Intervention Guardrail:** Milestone 14 is strictly confirmatory and observational. No neuron recycling, reinitialization, Continual Backpropagation (CBP), neuron selection, or gradient/weight mutation during diagnostics is permitted.

---

## 1. Hypotheses

- **Primary Confirmatory Hypothesis ($H_1$):** At history stage `H9` (`10` sequential Permuted MNIST tasks) under **`Adam(lr=0.001)`**, the experienced network's **Epoch-1 probe test accuracy** minus its paired, independently initialized fresh `Adam(lr=0.001)` reference network (`exp - fresh`, in percentage points `pp`) is reproducibly negative (`mean < 0`).
- **Secondary Progression Hypothesis ($H_2$):** Under `Adam(lr=0.001)`, the paired `exp - fresh` Epoch-1 probe gap becomes more negative from early to late sequential history (`H9 - H0 < 0`).
- **Matched Optimizer Contrast ($H_3$):** Under the matched **`SGD(lr=0.05)`** control condition across the identical task sequences, probe tasks, and replicate seeds, experienced networks do not suffer equivalent negative Epoch-1 adaptation gaps (`Adam_gap - SGD_gap < 0` at `H9`), reflecting optimizer-dependent plasticity dynamics *(note: comparative differences do not alone prove a causal mechanism)*.
- **Exploratory Observational Hypothesis ($H_4$):** Replicate-level hidden neuron characteristics collected at `H0, H4, H9` without intervention (dormant neuron fraction across operational thresholds, weight L2 norms, pairwise activation correlation/cosine similarity, effective rank) vary systematically across history stages and correlate descriptively with replicate-level probe adaptation gaps.

---

## 2. Experimental Conditions

| Parameter | Primary Condition (`adam`) | Control Condition (`sgd`) |
|---|---|---|
| Dataset & Splits | MNIST normalized `(0.1307, 0.3081)`, `(1, 28, 28)`, `60k` train / `10k` test | Identical |
| History Task Sequence | `10`-task Permuted MNIST (`Task 0` identity, `Tasks 1..9` bijective pixel permutations) | Identical |
| Model Architecture | `BaselineMLP(input_dim=784, hidden_dim=256, output_dim=10)` (`ReLU`, `CrossEntropyLoss`) | Identical |
| History Budget | `5` epochs/task × `10` tasks (`50` cumulative epochs), `batch_size=64`, `test_batch_size=256` | Identical |
| Optimizer & Learning Rate | `torch.optim.Adam(lr=0.001)` (`betas=(0.9, 0.999)`) | `torch.optim.SGD(lr=0.05)` |
| Probed History Stages | `H0`, `H4`, `H9` (`probe_stage_indices=(0, 4, 9)`) | Identical |
| Unseen Probe Task | Replicate-specific `permuted_mnist_probe` (`probe_perm_seed_r`), verified SHA-256 distinct from `H0..H9` | Identical |
| Probe Training Budget | `5` epochs (with fresh probe optimizer instance for BOTH experienced and fresh arms) | Identical |
| Device | Apple Silicon `mps` (`resolve_device("auto")`) | Identical |

---

## 3. Seed Strategy & Decoupled Replicate Table

Each replicate `r in {1, 2, 3, 4, 5}` is derived deterministically via `np.random.SeedSequence([14000, r, source_tag, salt])` avoiding prior seeds `{42, 43, 44, 10042, 20042}`, isolating all `7` stochasticity sources:

1. History-model initialization (`history_model_init_seed`)
2. History task permutations (`history_perm_seed`)
3. History training data shuffle & training RNG (`history_data_order_seed`)
4. Probe pixel permutation (`probe_perm_seed`)
5. Probe training data shuffle order (`probe_shuffle_seed != probe_perm_seed`)
6. Fresh reference model initialization (`fresh_init_seed`)
7. Fresh probe optimizer instance separately created for every probe run (`experienced` and `fresh_reference`)

Both optimizer conditions (`adam` and `sgd`) share the identical replicate seed tuple `r` so `r=1..5` form independent replicates within each optimizer AND matched replicate pairs between optimizers:

| Replicate | `history_model_init_seed` | `history_perm_seed` | `history_data_order_seed` | `probe_perm_seed` | `probe_shuffle_seed` | `fresh_init_seed` |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `12895550` | `767904871` | `830505321` | `678998159` | `276698768` | `171765610` |
| `2` | `640994259` | `963501223` | `598743022` | `362598122` | `61016879` | `507714392` |
| `3` | `24005871` | `480799638` | `877365325` | `834799599` | `634468656` | `180323243` |
| `4` | `280877848` | `867458911` | `145131482` | `182367363` | `335011045` | `762171060` |
| `5` | `877636693` | `621474927` | `607926208` | `942399261` | `171880229` | `72933541` |

- **Statistical unit:** The experimental replicate (`n = 5` independent networks per optimizer condition). Epochs, mini-batches, stages, and individual neurons are **never** treated as independent replicates.
- **Within-replicate pairing:** Within replicate `r`, stages `H0`, `H4`, and `H9` are paired against replicate `r`'s independently initialized fresh reference (`fresh_init_seed_r`) trained on the same `probe_perm_seed_r` and `probe_shuffle_seed_r`, yielding paired gaps for `(H0 vs fresh)`, `(H4 vs fresh)`, `(H9 vs fresh)` and within-history contrasts `(H4 - H0)`, `(H9 - H4)`, `(H9 - H0)`.

---

## 4. Endpoints & Cadence

- **Preregistered Primary Endpoint:** **Paired experienced-minus-fresh Epoch-1 probe test accuracy gap (`pp`) at Stage `H9` under `Adam(lr=0.001)` (`n = 5` replicates).** *(Fixed before launch; will not be swapped after inspecting results.)*
- **Primary Curve Metrics:** `ep1_gap_pp`, `auc_accuracy_gap_pp` (normalized trapezoidal integral `0..5`), `post_start_mean_accuracy_gap_pp` (mean across epochs `1..5`), `final_accuracy_gap_pp` (Epoch 5).
- **Sub-Epoch Cadence (Epoch 1):** Test loss and test accuracy at steps `(0, 25, 50, 100, 200, 400, 938)` collected via `evaluate_sub_epoch_probe` from persisted `H0, H4, H9` checkpoints + replicate `fresh` init without perturbing the `5`-epoch probes.
- **Secondary Endpoints:** `final_loss_gap`, `initial_accuracy` & `initial_loss` (Epoch 0), `learning_gain` (flagged as confounded when Epoch 0 differs), `epochs_to_threshold` (`0.90, 0.95, 0.97` with explicit `not_reached` status handling), and history retention / forgetting $F_i = \max_{k \ge i} A_{k,i} - A_{T,i}$ reported strictly separately from LoP.

---

## 5. Observational Neuron Diagnostics *(Strictly Read-Only)*

At `H0`, `H4`, and `H9` checkpoints (`eval()` + `torch.no_grad()`, zero weight or gradient modification), collect across deterministic `1,000`-sample test subsets (`sampling_seed=42`) of both the **current history task** and the **unseen probe task** (prior to probe training):
1. Activation rate, mean activation, population std (`ddof=0`), quantiles
2. Operational dormancy across multiple thresholds `tau in {0.0, 0.001, 0.01, 0.05}` *(explicitly operational, not universal definitions)*
3. Hidden fan-in (`||fc1.weight[j, :]||_2`), fan-out (`||fc2.weight[:, j]||_2`), and hidden bias (`fc1.bias[j]`) distributions
4. Pairwise activation cosine similarity & Pearson correlation summaries (`src/neuron_analysis.py`, keeping constant/zero-norm `NaN` counts explicit and distinguishing correlation/similarity from redundancy)
5. Centered activation spectral effective rank

---

## 6. Statistical Analysis, Exclusion & Interpretation Criteria

- **Parametric & Exact Nonparametric Inference (`n = 5`):** Report individual replicate differences, mean, sample `SD` (`ddof=1`), `SEM`, median, IQR, Cohen's $d_z$, two-sided Student-$t$ `95% CI` and $p$-value ($df = 4$), **exact $2^5 = 32$ paired sign-flip permutation $p$-value**, seeded percentile bootstrap `95% CI` (`10,000` resamples, explicitly noted as a sensitivity check that does not increase `n=5`), direction consistency (`k/5` negative), and leave-one-out min/max replicate mean.
- **Repeated Stages & Optimizer Contrast:** Paired `(H4 - H0)`, `(H9 - H4)`, `(H9 - H0)` tests within each optimizer (`df=4`), plus paired-by-replicate `Adam - SGD` contrasts at `H0, H4, H9`.
- **Exploratory Associations:** Replicate-level (`n = 5`) Pearson $r$ and Spearman $\rho$ between neuron metrics and operational probe gaps (explicitly exploratory only; no causal or redundancy claims).
- **Exclusion & Failed-Run Rules:** **No selective seed exclusion is permitted.** Every failed, incomplete, or negative run is preserved in `manifest.json["failed_runs"]` and reported transparently.
- **Interpretation Guardrails:** With `n = 5`, statistical power is limited ($t_{0.975,4} = 2.776$; minimum exact two-sided `2^5` sign-flip $p$-value is `2/32 = 0.0625`). Significance will **not** be overstated solely from a single CI excluding zero; replicate direction consistency, magnitude, sensitivity checks, and matched `SGD` contrast will all be evaluated jointly.
