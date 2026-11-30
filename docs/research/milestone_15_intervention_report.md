# Milestone 15 — Controlled Neuron Recycling Intervention Pilot Report

- **Bundle ID:** `milestone_15_20261130T113225Z_intervention` (`results/milestone_15_20261130_intervention/`)
- **Preregistered Protocol & Pre-Run Commit:** `6109790f270a55f274f38b7f62e27beaa974c9e8` (`main`, `working_tree_clean=True`, `changes_present_at_launch=False`)
- **Preregistered Protocol Document:** [`milestone_15_intervention_protocol.md`](milestone_15_intervention_protocol.md)
- **Hardware / Environment:** macOS `arm64`, Apple Silicon `mps`, `Python 3.13.12`, `torch 2.11.0`, `torchvision 0.26.0`, `numpy 2.4.4`
- **Source Cohort Immutability:** All `5` verified M14 `Adam(lr=0.001)` `H9` checkpoints remained cryptographically unchanged before and after every replicate (`source_checkpoint_verified_unchanged=True`, zero failures, zero excluded replicates).

---

## 1. Executive Summary

Across `n = 5` independent replicates branched from M14's `Adam(lr=0.001)` `H9` history checkpoints (`BaselineMLP 784 -> 256 -> 10`, `10`-task Permuted MNIST) at a `10.16%` budget (`k = 26 / 256` hidden neurons):

1. **Preregistered Primary Endpoint (`similarity - baseline` Final 5-Epoch Probe Accuracy Gap):** **`+0.208 ± 0.224 pp`** (`median = +0.170`, `IQR = 0.150`; `95% CI [-0.070, +0.486]`, $d_z = +0.93$, $t = +2.08, df = 4, p = 0.1062$, exact $2^5 = 32$ sign-flip $p = 0.1250$, `4/5` positive). On the preregistered primary endpoint, similarity-informed recycling did **not** reach statistical significance at $n = 5$ and closed only `~21%` of the `-1.000 pp` `H9` deficit behind M14's `fresh_reference` (`96.90%` vs. `97.70%`).
2. **Early Adaptation & Random Recycling Comparison:** Both `similarity` and `random` modestly accelerated Epoch-1 probe accuracy relative to `baseline` (`similarity - baseline`: **`+0.614 ± 0.272 pp`**, `5/5` positive, $p = 0.0072$, exact sign-flip $p = 0.0625$; `random - baseline`: `+0.316 ± 0.241 pp`, `4/5` positive, $p = 0.0426$), and `random - baseline` reached `+0.248 ± 0.079 pp` (`5/5` positive, $p = 0.0021$, exact sign-flip $p = 0.0625$) at Epoch 5. **Crucially, at identical `k = 26` budget, `similarity` did not outperform `random` in final probe plasticity** (`similarity - random Ep5 = -0.040 ± 0.203 pp`, $p = 0.6815$, `1/5` positive; `Ep1 = +0.298 ± 0.376 pp`, $p = 0.1507$). Both arms still remained `~2.2–2.5 pp` (`Ep1`) and `~0.75–0.79 pp` (`Ep5`) below M14's fresh reference.
3. **Retention Asymmetry *(Where Selection Mattered Most)*:** Whereas `random` damaged 10-task historical retention immediately (`-2.420 ± 0.860 pp` before probing, `5/5` negative) and post-probe (`-2.927 ± 1.365 pp` vs. `baseline`), `similarity` incurred roughly **`3.6x` less immediate forgetting (`-0.668 ± 0.401 pp`)** and preserved **`+1.962 ± 1.207 pp` better post-probe retention than `random`** (`5/5` positive, $p = 0.0220$, exact sign-flip $p = 0.0625$), sparing Task `9` completely (`97.1% -> 97.1%` immediately vs. `95.8%` for `random`).
4. **Operational Dormancy Limitation (Arm C):** Under the preregistered pooled-history rule (`100` training samples/task across `Tasks 0..9`, `activation_rate <= 0.01`), **`eligible_count = 0 / 256` across all `5/5` replicates** (`budget_shortfall = 26`, `0` parameters modified, identical outcomes to `baseline`), whereas `27.7%–32.8%` (`71–84 / 256`) neurons were dormant on `Task 9` alone — exposing a key multi-task pooling limitation of fixed global dormancy thresholds.

---

## 2. Research Objective

Determine in a controlled, paired pilot whether recycling `k = 26` (`~10%`) hidden neurons at Stage `H9` improves operational plasticity on an unseen Permuted MNIST probe task compared against an untouched `H9` baseline, whether preregistered selection strategies (`dormancy` or `similarity`) outperform uniform `random` recycling at the same parameter budget, and what historical-task retention cost is incurred.

---

## 3. M14 Motivation

Milestone 14 confirmed across `n = 5` decoupled replicates that `10`-task Permuted MNIST with `BaselineMLP(784 -> 256 -> 10)` and `Adam(lr=0.001)` produces reproducible negative `experienced - fresh` probe gaps at `H9` (`ep1_gap = -2.788 ± 0.399 pp`, $p = 0.0001$; `final_gap = -1.000 ± 0.243 pp`, $p = 0.0008$; `0.97` threshold `not_reached` in `5/5` replicates vs. `2` epochs fresh). M14 also documented large `fc1` norm inflation (`1.58 -> 4.87`), negative `fc1.bias` drift (`-0.251`), Task-9 operational dormancy (`24.2%`), increased pre-probe cosine similarity (`0.325 -> 0.537`), and centered spectral effective rank collapse (`36.25 -> 6.22`). Those observations motivated testing neuron recycling without presupposing causal mechanisms or ground-truth redundancy.

---

## 4. Protocol

Executed cleanly per preregistered [`milestone_15_intervention_protocol.md`](milestone_15_intervention_protocol.md) committed at `6109790` prior to launching runs. No thresholds, budgets, selection scores, seeds, or endpoints were altered after viewing outcomes. One minor console print typo (`pe["diff_stats"]` instead of `pe["paired_diff"]`) at the very end of `main()` after bundle export finished was patched afterwards without touching any experimental logic or bundle artifacts.

---

## 5. Source Checkpoint Provenance

M15 reused the exact five M14 `Adam(lr=0.001)` `H9` history checkpoints (`task_09_permuted_mnist_task_09.pt`) verified read-only by SHA-256:

| Rep | Source M14 `experiment_id` | Source `H9` SHA-256 Prefix | Untouched After Run? | `pre_retention` Mean | `H9` Task 9 Acc | M14 `fresh` Ep1 / Ep5 |
|---:|---|---|---:|---:|---:|---:|
| `1` | `milestone_14_adam_rep1_20261129T151724Z_seed830505321` | `6979b862a46a59fe` | Yes | `52.57%` | `97.19%` | `95.88% / 97.83%` |
| `2` | `milestone_14_adam_rep2_20261129T153113Z_seed598743022` | `5e347600d0958bf4` | Yes | `50.97%` | `97.16%` | `96.17% / 97.73%` |
| `3` | `milestone_14_adam_rep3_20261129T154040Z_seed877365325` | `02d5be2914835bef` | Yes | `54.06%` | `96.87%` | `95.48% / 97.53%` |
| `4` | `milestone_14_adam_rep4_20261129T155036Z_seed145131482` | `8189db3849acb0cd` | Yes | `56.90%` | `97.12%` | `96.66% / 97.74%` |
| `5` | `milestone_14_adam_rep5_20261129T160006Z_seed607926208` | `f74608aa1b09259f` | Yes | `55.08%` | `97.13%` | `96.03% / 97.65%` |

---

## 6. Experimental Cohort & Seed Plan

- **Architecture & Task:** `BaselineMLP(784 -> 256 -> 10)`, `10`-task Permuted MNIST, unseen replicate probe `permuted_mnist_probe_rep{r}` (`Adam lr=0.001`, `batch_size=64`, `test_batch_size=256`, `5` full probe epochs + Epoch-1 sub-epoch checkpoints `0, 25, 50, 100, 200, 400, 938`, `device=mps`).
- **M15 Decoupled Seeds (`SeedSequence([15000, r, tag, salt])`):** Shared replicate `r`'s M14 `history_perm_seed`, `probe_perm_seed`, and `probe_shuffle_seed` across all 4 arms for exact randomized-complete-block pairing, plus disjoint M15 `(selection_sampling_seed, random_selection_seed, param_reset_seed)`:
  - Rep 1: `(879026070, 644083346, 356862736)` | Rep 2: `(935605190, 929475970, 212261943)` | Rep 3: `(122726633, 558269471, 571115865)` | Rep 4: `(979368255, 660539894, 858753271)` | Rep 5: `(451186151, 367851377, 528385784)`.

---

## 7. Four Intervention Arms

| Arm | Strategy | Budget (`k`) | Actual Recycled | Modified Scalar Params | Post-Intervention Branch Checkpoints |
|---|---|---:|---:|---:|---|
| **A (`baseline`)** | Untouched `H9` | `0` | `0 / 5 reps` | `0` | `checkpoints/.../rep{r}/baseline_{pre,post}_probe.pt` |
| **B (`random`)** | Uniform without replacement | `26` | `26` (`10.16%`, `5/5`) | `20,670` (`26 × 795`) | `checkpoints/.../rep{r}/random_{pre,post}_probe.pt` |
| **C (`dormancy`)** | Pooled historical `rate <= 0.01` | `26` | **`0`** (`shortfall=26`, `5/5`) | `0` | `checkpoints/.../rep{r}/dormancy_{pre,post}_probe.pt` |
| **D (`similarity`)** | Top-5 `|Pearson r|` heuristic | `26` | `26` (`10.16%`, `5/5`) | `20,670` (`26 × 795`) | `checkpoints/.../rep{r}/similarity_{pre,post}_probe.pt` |

---

## 8. Selection Algorithms & Selected Neuron Provenance

- **Arm B (`random`):** Uniform draw from `range(256)` via `SeedSequence([random_selection_seed_r])`.
- **Arm C (`dormancy`):** `activation_rate = mean(A > 0)` over historical selection matrix `A (1000 x 256)`; eligible iff `<= 0.01`. Found `0` eligible neurons in all `5/5` replicates (`min_rate` across Tasks 0–9 ranged `0.035–0.050`); policy preserved `eligible_count=0`, `selected_count=0` without threshold relaxation. Meanwhile, `task9_only_dormant_le_0.01_count_diagnostic` on the last `100` Task-9 samples was `[79, 84, 77, 71, 78]` (`27.7%–32.8%`).
- **Arm D (`similarity`):** `compute_pearson_correlation_matrix(A)` (`src/neuron_analysis.py`), self-diagonal zeroed, mean of top `5` largest finite off-diagonal `|r|` values (`undefined_neuron_count=0`, `undefined_pair_count=0` across all `5/5` reps — zero constant neurons occurred). Top-26 scores spanned `~0.666–0.868` across replicates; exact indices and scores are archived in [`selection_summary.csv`](file:///Users/yugjain/Desktop/DeepLearning/results/milestone_15_20261130_intervention/selection_summary.csv).

---

## 9. Selection-Data Safeguards

`collect_historical_selection_activations` sampled `100` images/task × `10` experienced tasks = `1,000` examples strictly from `task.train_dataset` in `eval()` + `torch.no_grad()`, rejecting shared train/test objects and excluding historical test splits, unseen probe data, and future tasks. Both Arms C and D shared the identical saved `.npz` activation matrix per replicate (`results/milestone_15_20261130_intervention/selection/rep{r}_historical_selection_activations.npz`).

---

## 10. Recycling Mechanics & Parameter Isolation

`reset_hidden_neurons` (`research/training/neuron_recycling.py`) reinitialized ONLY selected pathway slices using `BaselineMLP`'s native `nn.Linear` Kaiming-uniform scaling (`a=sqrt(5)`, seeded CPU generator `param_reset_seed_r`):
- `fc1.weight[selected, :]` ~ `U(-1/sqrt(784), +1/sqrt(784))` (`20,384` elements for `k=26`)
- `fc1.bias[selected]` ~ `U(-1/sqrt(784), +1/sqrt(784))` (`26` elements)
- `fc2.weight[:, selected]` ~ `U(-1/sqrt(256), +1/sqrt(256))` (`260` elements; total `20,670` params)
- Pre/post SHA-256 and exact tensor-equality audits confirmed all `230` unselected hidden neurons and `fc2.bias` remained byte-for-byte unchanged (`unrelated_fc1_weight_unchanged=True`, `unrelated_fc1_bias_unchanged=True`, `unrelated_fc2_weight_unchanged=True`, `fc2_bias_unchanged=True`) in every replicate.

---

## 11. Optimizer-State Handling

Because M14 `H9` checkpoints persist model weights only (no historical Adam moments) and M14's validated probe protocol instantiates a fresh `torch.optim.Adam(lr=0.001)` at probe start (`step=0`, empty state `{}`), all four M15 probe arms started probing with clean zero moments (no stale history moments in any arm, `Arm A` untouched). For populated Adam optimizers (unit-tested in `tests/test_neuron_recycling_m15.py`), `reset_adam_optimizer_state_for_neurons` zeroes `exp_avg` and `exp_avg_sq` strictly on `[selected, :]`, `[selected]`, and `[:, selected]`, preserves `fc2.bias` and surviving neuron states identically, and retains PyTorch's per-parameter scalar `step` tensor so surviving bias-correction denominators stay intact.

---

## 12. Primary Endpoint

Preregistered comparison: **`similarity` final 5-epoch probe test accuracy minus `baseline` final 5-epoch probe test accuracy (`pp`)**:
- Replicate differences: `[+0.25, +0.10, -0.04, +0.56, +0.17] pp` (`4/5` positive)
- **`Mean ± SD = +0.2080 ± 0.2238 pp`** | **`Median (IQR) = +0.1700 (0.1500) pp`**
- Student-$t$ `95% CI = [-0.0698, +0.4858] pp`, Cohen's $d_z = +0.930$, $t = +2.079$ ($df = 4$), two-sided **$p = 0.1062$**
- Exact $2^5 = 32$ sign-flip $p = 0.1250$ | Deterministic 10,000-bootstrap `95% CI = [+0.0460, +0.4040] pp` | Leave-one-out range `[+0.1200, +0.2700] pp`
- **Result:** Non-significant small positive mean shift at $n = 5$ ($p = 0.1062$).

---

## 13. Secondary Endpoints & 14. Probe Learning Curves

All arm means ± SD (`n = 5`) from [`statistical_analysis.json`](file:///Users/yugjain/Desktop/DeepLearning/results/milestone_15_20261130_intervention/statistical_analysis.json) & [`learning_curves.csv`](file:///Users/yugjain/Desktop/DeepLearning/results/milestone_15_20261130_intervention/learning_curves.csv):

| Arm | `Ep0` (`Loss`) | `Ep1` (`Loss`) | `Ep2` | `Ep3` | `Ep4` | `Ep5 Final` (`Loss`) | `post_start_mean` | `AUC` (`0..5`) | `0.97` Reached (`5 reps`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`baseline`** | `9.91%` (`18.34`) | `93.26 ± 0.44%` (`0.274`) | `95.27%` | `95.98%` | `96.62%` | `96.70 ± 0.17%` (`0.126`) | `95.57 ± 0.18%` | `86.89 ± 0.53%` | `0/5` (`not_reached`) |
| **`random`** | `9.10%` (`17.61`) | `93.57 ± 0.48%` (`0.254`) | `95.61%` | `96.38%` | `96.71%` | **`96.94 ± 0.12%`** (`0.117`) | `95.84 ± 0.14%` | `87.06 ± 0.37%` | `1/5` (Rep 3 Ep `5`) |
| **`dormancy`** | `9.91%` (`18.34`) | `93.26 ± 0.44%` (`0.274`) | `95.27%` | `95.98%` | `96.62%` | `96.70 ± 0.17%` (`0.126`) | `95.57 ± 0.18%` | `86.89 ± 0.53%` | `0/5` (`not_reached`) |
| **`similarity`** | `9.56%` (`19.61`) | **`93.87 ± 0.24%`** (`0.240`) | `95.68%` | `96.43%` | `96.63%` | `96.90 ± 0.10%` (`0.119`) | **`95.90 ± 0.09%`** | **`87.17 ± 0.28%`** | `0/5` (`not_reached`) |
| `m14_fresh_ref` | `9.09%` (`2.33`) | **`96.04 ± 0.43%`** (`0.126`) | `97.21%` | `97.39%` | `97.74%` | **`97.70 ± 0.11%`** (`0.077`) | `97.22 ± 0.09%` | `88.36 ± 0.25%` | **`5/5` (Ep `2`)** |

Sub-epoch Epoch-1 checkpoints ([`sub_epoch_curves.csv`](file:///Users/yugjain/Desktop/DeepLearning/results/milestone_15_20261130_intervention/sub_epoch_curves.csv), Mean Accuracy %):
- `step=0 -> 25 -> 50 -> 100 -> 200 -> 400 -> 938`:
  - `baseline` / `dormancy`: `9.91 -> 62.69 -> 74.98 -> 82.34 -> 86.68 -> 90.02 -> 93.29%`
  - `random`: `9.10 -> 62.54 -> 75.29 -> 82.90 -> 87.34 -> 90.83 -> 93.81%`
  - `similarity`: `9.56 -> 63.07 -> 75.92 -> 83.04 -> 87.34 -> 90.66 -> 93.76%`
  - `m14_fresh_reference`: `9.09 -> 85.52 -> 88.26 -> 90.46 -> 92.67 -> 94.66 -> 96.43%`

Note how all `H9` arms (with or without `10%` neuron recycling) still suffer huge initial Epoch-0 logits/loss (`17.6–19.6` vs. `2.33` fresh) and lag `m14_fresh_reference` by `~22.5–23.0 pp` at `step=25`! Resetting `26 / 256` (`10%`) hidden neurons leaves `~90%` of the large-norm `fc1` / `fc2` pathway intact, so early loss shock persists.

---

## 15. Retention Results (`taskwise_retention.csv`)

10-task historical test accuracy (`Mean ± SD` across `n = 5` replicates):

| Arm | Pre-Intervention `H9` | Immediate Post-Intervention (`Delta vs H9`) | Post-Probe (`Delta vs H9`) | Post-Probe vs `baseline` | `T9` Immed -> Post |
|---|---:|---:|---:|---:|---:|
| **`baseline`** | `53.92 ± 2.28%` | `53.92%` (`0.000 pp`) | `45.68 ± 2.04%` (`-8.235 ± 1.202 pp`) | `0.000 pp` | `97.1% -> 91.8%` |
| **`random`** | `53.92 ± 2.28%` | `51.50%` (**`-2.420 ± 0.860 pp`**) | `42.75 ± 1.99%` (`-11.162 ± 0.771 pp`) | **`-2.927 ± 1.365 pp`** | `95.8% -> 87.5%` |
| **`dormancy`** | `53.92 ± 2.28%` | `53.92%` (`0.000 pp`) | `45.68 ± 2.04%` (`-8.235 ± 1.202 pp`) | `0.000 pp` | `97.1% -> 91.8%` |
| **`similarity`** | `53.92 ± 2.28%` | `53.25%` (**`-0.668 ± 0.401 pp`**) | `44.72 ± 1.71%` (`-9.199 ± 1.318 pp`) | **`-0.964 ± 0.626 pp`** | **`97.1% -> 90.5%`** |

---

## 16. Statistical Analysis & 21. Primary & 22. Secondary Comparisons

All paired tests use `n = 5` replicates ($df = 4$; minimum possible two-sided $2^5$ sign-flip $p = 2/32 = 0.0625$; secondary comparisons are unadjusted exploratory analyses):

| Contrast | Metric | Paired Diff Mean ± SD | Student-$t$ `95% CI` | $t$ ($df=4$) / $p$ | Exact Sign-Flip $p$ | `pos/neg` |
|---|---|---:|---:|---:|---:|:---:|
| **`similarity - baseline` *(PRIMARY)*** | `final_accuracy_pp` | **`+0.208 ± 0.224`** | `[-0.070, +0.486]` | `+2.08` / `0.1062` | `0.1250` | `4/1` |
| `similarity - baseline` *(sec)* | `ep1_accuracy_pp` | `+0.614 ± 0.272` | `[+0.277, +0.951]` | `+5.05` / `0.0072` | `0.0625` | **`5/0`** |
| `similarity - baseline` *(sec)* | `post_start_mean_pp` | `+0.338 ± 0.231` | `[+0.051, +0.625]` | `+3.27` / `0.0308` | `0.1250` | `4/1` |
| `similarity - baseline` *(sec)* | `immed_retention_delta_pp` | `-0.668 ± 0.401` | `[-1.167, -0.170]` | `-3.73` / `0.0204` | `0.0625` | `0/5` |
| `similarity - baseline` *(sec)* | `post_probe_retention_pp` | `-0.964 ± 0.626` | `[-1.742, -0.187]` | `-3.44` / `0.0262` | `0.0625` | `0/5` |
| `random - baseline` *(sec)* | `final_accuracy_pp` | **`+0.248 ± 0.079`** | `[+0.151, +0.346]` | `+7.06` / `0.0021` | `0.0625` | **`5/0`** |
| `random - baseline` *(sec)* | `ep1_accuracy_pp` | `+0.316 ± 0.241` | `[+0.017, +0.615]` | `+2.94` / `0.0426` | `0.1250` | `4/1` |
| `random - baseline` *(sec)* | `post_start_mean_pp` | `+0.278 ± 0.098` | `[+0.156, +0.399]` | `+6.35` / `0.0032` | `0.0625` | **`5/0`** |
| `random - baseline` *(sec)* | `immed_retention_delta_pp` | `-2.420 ± 0.860` | `[-3.488, -1.352]` | `-6.29` / `0.0033` | `0.0625` | `0/5` |
| `random - baseline` *(sec)* | `post_probe_retention_pp` | `-2.927 ± 1.365` | `[-4.622, -1.231]` | `-4.79` / `0.0087` | `0.0625` | `0/5` |
| **`similarity - random`** *(sec)* | `final_accuracy_pp` | **`-0.040 ± 0.203`** | `[-0.291, +0.211]` | `-0.44` / `0.6815` | `0.5625` | `1/4` |
| **`similarity - random`** *(sec)* | `ep1_accuracy_pp` | `+0.298 ± 0.376` | `[-0.168, +0.764]` | `+1.77` / `0.1507` | `0.1875` | `4/1` |
| **`similarity - random`** *(sec)* | **`immed_retention_delta_pp`** | **`+1.752 ± 0.769`** | `[+0.796, +2.707]` | **`+5.09` / `0.0070`** | `0.0625` | **`5/0`** |
| **`similarity - random`** *(sec)* | **`post_probe_retention_pp`** | **`+1.962 ± 1.207`** | `[+0.464, +3.461]` | **`+3.64` / `0.0220`** | `0.0625` | **`5/0`** |
| `dormancy - baseline` *(sec)* | all metrics | `0.000 ± 0.000` | `[0.000, 0.000]` | — | `1.0000` | `0/0` |
| `dormancy - random` *(sec)* | `final_accuracy_pp` | `-0.248 ± 0.079` | `[-0.346, -0.151]` | `-7.06` / `0.0021` | `0.0625` | `0/5` |

---

## 17. Replicate-Level Results (`replicate_arm_metrics.csv`)

| Rep | Arm | `Ep1 (%)` | `Ep5 (%)` | `post_start (%)` | `Final Loss` | `Immed Ret (Delta)` | `Post-Probe Ret (vs Base)` |
|---:|---|---:|---:|---:|---:|---:|---:|
| `1` | `baseline` / `dormancy` | `92.59` | `96.64` | `95.44` | `0.1224` | `52.57% (0.00)` | `45.52% (0.00)` |
| `1` | `random` | `92.99` | `96.92` | `95.79` | `0.1200` | `50.57% (-2.00)` | `42.45% (-3.07)` |
| `1` | `similarity` | `93.50` | `96.89` | `95.98` | `0.1229` | `51.90% (-0.68)` | `44.78% (-0.74)` |
| `2` | `baseline` / `dormancy` | `93.63` | `96.83` | `95.76` | `0.1156` | `50.97% (0.00)` | `43.41% (0.00)` |
| `2` | `random` | `94.06` | `96.98` | `95.96` | `0.1133` | `48.03% (-2.94)` | `39.85% (-3.56)` |
| `2` | `similarity` | `94.15` | `96.93` | `95.76` | `0.1160` | `50.56% (-0.41)` | `43.05% (-0.36)` |
| `3` | `baseline` / `dormancy` | `93.04` | `96.78` | `95.38` | `0.1309` | `54.06% (0.00)` | `44.02% (0.00)` |
| `3` | `random` | `93.28` | `97.08` | `95.79` | `0.1106` | `52.93% (-1.13)` | `43.19% (-0.83)` |
| `3` | `similarity` | `93.93` | `96.74` | `95.91` | `0.1300` | `53.57% (-0.49)` | `43.20% (-0.82)` |
| `4` | `baseline` / `dormancy` | `93.51` | `96.42` | `95.49` | `0.1336` | `56.90% (0.00)` | `48.08% (0.00)` |
| `4` | `random` | `93.45` | `96.75` | `95.67` | `0.1218` | `54.18% (-2.72)` | `45.43% (-2.65)` |
| `4` | `similarity` | `93.95` | `96.98` | `95.89` | `0.1114` | `56.50% (-0.41)` | `47.20% (-0.89)` |
| `5` | `baseline` / `dormancy` | `93.51` | `96.81` | `95.76` | `0.1255` | `55.08% (0.00)` | `47.38% (0.00)` |
| `5` | `random` | `94.08` | `96.99` | `96.01` | `0.1181` | `51.78% (-3.30)` | `42.86% (-4.53)` |
| `5` | `similarity` | `93.82` | `96.98` | `95.98` | `0.1136` | `53.72% (-1.36)` | `45.36% (-2.02)` |

---

## 18. Random Recycling Analysis (Arm B)

Uniformly resetting `26 / 256` (`10.16%`) neurons produced a very consistent, small final-probe gain (`+0.248 ± 0.079 pp`, `5/5` positive, $p = 0.0021$), `+0.278 ± 0.098 pp` `post_start_mean`, and `+0.316 pp` at Epoch 1. However, it inflicted the steepest historical forgetting (`-2.42 pp` immediately before probing, `-2.93 pp` post-probe vs. `baseline`) and still left `75%` (`-0.752 pp`) of the Epoch-5 gap and `89%` (`-2.472 pp`) of the Epoch-1 gap vs. M14 `fresh_reference` unresolved.

---

## 19. Dormancy Recycling Analysis (Arm C)

Under our preregistered pooled historical rule (`100` samples/task × `10` tasks, `rate <= 0.01`), `0 / 256` neurons qualified in all `5/5` replicates. Why? Because Permuted MNIST activates different subsets of hidden units across Tasks `0..9`; units dormant on Task `9` (`27.7%–32.8%`) remained active on `>= 3.5%–5.0%` of samples when pooled across Tasks `0..9`. Thus **Possibility #5 / #9 applies literally as designed**: a strict global `<= 1%` threshold pooled equally over ten distinct tasks is blind to task-specialized dormancy and results in zero intervention (`budget_shortfall = 26`).

---

## 20. Similarity-Informed Recycling Analysis (Arm D)

`similarity` achieved consistent early probe improvement (`Ep1 = +0.614 ± 0.272 pp`, `5/5` positive, $p = 0.0072$), borderline `post_start_mean` gain (`+0.338 pp`, $p = 0.0308$), and non-significant Epoch-5 difference (`+0.208 ± 0.224 pp`, $p = 0.1062$). **Critically:** relative to `random` at the same `k = 26` budget (**Possibilities #4, #6, #7 evaluated carefully**), `similarity` did **not** beat `random` on final probe accuracy (`-0.040 pp`, $p = 0.6815$) and showed only an inconclusive `+0.298 pp` Ep 1 hint (`p = 0.151`), yet preserved **substantially more historical knowledge** (`+1.752 pp` immediate, `+1.962 pp` post-probe, `5/5` replicates). Even here, we do **not** claim high-correlation units are functionally interchangeable or "redundant": top-`|Pearson r|` units could be lower-impact on recent tasks (`T8/T9`) for reasons unrelated to strict equivalence.

---

## 23. Computational Overhead (`runtime_breakdown.csv`)

Measured on Apple Silicon `mps` (`total across all 4 arms × 5 reps = 923.2s ≈ 15.4 min` active runtime):
- **`baseline`:** `44.24s`/rep (`35.43s` probe, `3.26s` post-ret, `5.53s` sub-epoch).
- **`random`:** `47.52s`/rep (`+0.031s` reset, `+3.29s` immed retention eval). Excluding extra retention benchmarking, intervention mechanics added `< 0.1%` (`0.031s`).
- **`dormancy`:** `44.60s`/rep (`0.039s` historical activation collection, `0.0002s` scoring = `0.09%`).
- **`similarity`:** `48.27s`/rep (`0.039s` selection collection, `0.0034s` Pearson matrix/top-5 ranking, `0.022s` reset; selection+reset overhead `= 0.064s` or **`0.13%`** before extra retention evals).

---

## 24. Failed or Incomplete Experiments & 25. Tests

- **Failed / Incomplete Runs:** `0` (`5/5` replicates × `4` arms completed cleanly; `manifest.json["failed_runs"] = []`).
- **Offline Tests Executed:** `python3 -m unittest discover -s tests -v` — **`Ran 99 tests in 0.999s — OK (skipped=2)`** (`97` offline unit tests pass across Milestones 1–15, including `7` new tests in [`tests/test_neuron_recycling_m15.py`](file:///Users/yugjain/Desktop/DeepLearning/tests/test_neuron_recycling_m15.py); `2` optional live MNIST integration tests — `test_optional_live_mnist_integration` and `test_optional_live_permuted_mnist_integration` — skipped unless `RUN_MNIST_INTEGRATION=1`).

---

## 26. Limitations

1. **Small Sample Size ($n = 5, df = 4$):** Primary endpoint $p = 0.1062$ is underpowered for small effect sizes (`~0.2 pp`) near `~97%` probe ceilings, and minimum exact $2^5$ sign-flip $p$ is `0.0625`.
2. **Budget Scale (`k = 26 / 256 = 10.16%`) & One-Shot Timing:** Recycling only `10%` of neurons *once at H9* leaves `~90%` of the large-norm `fc1`/`fc2` network unchanged (`Ep0` probe loss `17.6–19.6`), recovering `< 25%` of the fresh-reference gap.
3. **Global Dormancy Blind Spot:** Pooling across `10` permuted tasks prevented Arm C from recycling even a single neuron (`eligible = 0`), leaving selectivity vs. recency-weighted / task-local dormancy untested here.
4. **Weights-Only H9 Source Checkpoints:** Because M14 saved model weights without Adam moments, M15 isolated parameter resetting under fresh probe optimization; online Adam moment clearing during uninterrupted continual training was unit-tested cleanly but not exercised inside M15 training.
5. **Single Heuristic & Single Budget:** Only one similarity rule (top-5 `|Pearson r|`) and one budget (`10%`) were tested; no L2 / Shrink-and-Perturb or continuous-history recycling baselines were run.

---

## 27. What Is Established & 28. What Is Not Established

- **Established (for `BaselineMLP 784->256->10`, 10-task Permuted MNIST, `Adam lr=0.001`, `k=26` one-shot at `H9`):**
  1. Recycling `10%` of hidden neurons yields reliable but small early probe gains (`+0.32 to +0.61 pp` at Epoch 1) while leaving `~75%–89%` of M14's `fresh_reference` adaptation deficit unresolved.
  2. Similarity-informed selection does **not** outperform `random` recycling on 5-epoch final probe accuracy (`-0.04 pp`, $p = 0.68$), failing to reach significance on the primary endpoint (`+0.21 pp`, $p = 0.106$).
  3. Similarity-informed selection **reduces retention loss substantially relative to random recycling** at identical parameter budget (`-0.67 pp` vs. `-2.42 pp` immediately; `+1.96 pp` better post-probe, `5/5` replicates, $p = 0.022$).
  4. Strict global `<= 1%` historical activation-rate dormancy across `10` diverse tasks fails to trigger any recycling (`0/256` eligible in `5/5` replicates), unlike Task-9-only dormancy (`28%–33%`).
- **Not Established:**
  1. Whether larger recycling budgets, continuous between-task recycling (e.g., after every task `T_0..T_9`), or weight-magnitude regularization (L2 / Shrink-and-Perturb) would recover full `fresh_reference` plasticity (`~97.7%`, `Ep1 ~96.0%`).
  2. Whether recency-weighted or current-task operational dormancy differs from random or similarity-informed recycling.
  3. Whether similarity-selected neurons are functionally "redundant" rather than simply lower-salience on recent tasks.

---

## 29. Recommended Milestone 16

1. **Test Task-Boundary / Continuous Recycling & Control Regularizers:** Contrast between-task continuous neuron recycling (after *every* task `t = 0..9` with live Adam moment-slice clearing, higher cumulative budget or adaptive utility/similarity rules, AND recency-weighted/task-local dormancy) against weight-scale controls (**L2 weight decay**, **Shrink-and-Perturb**, and **`fc2` head reset**) on the same M14 `10`-task Permuted MNIST `Adam(lr=0.001)` benchmark (`n >= 5`). That directly tests whether M14's large-norm `fc1` / negative-bias / rank-collapse mechanism is remediable online during sequential learning, where one-shot `10%` `H9` resetting falls short.
