# Milestone 16 — Phenomenon Validation & Characterization Report

- **Bundle ID:** `milestone_16_20261130T115910Z_validation` (`results/milestone_16_20261130_validation/`)
- **Preregistered Protocol & Commit:** [`milestone_16_protocol.md`](milestone_16_protocol.md), committed pre-run at `e1d859c7c3b1b9b1bd6340cb4e4e2bf16e47a9fc` (`main`, `working_tree_clean=True`, `changes_present_at_launch=False`) *(zero retroactive protocol edits)*
- **Hardware / Environment:** macOS `arm64`, Apple Silicon `mps`, `Python 3.13.12`, `torch 2.11.0`, `torchvision 0.26.0`, `numpy 2.4.4`, `matplotlib 3.10.8`
- **Outcome Classification (Phase 6 Rules):** **Outcome A — Robust operational deficit** *(strictly scoped to `BaselineMLP 784->256->10`, `10`-task Permuted MNIST, `Adam lr=0.001`, fixed `5`-epoch probes; not a claim of universal LoP across untested optimizers/benchmarks)*

---

## 1. Research Motivation

Milestone 15 tested one-shot hidden-neuron recycling (`k = 26/256`) at `H9` without achieving significant final-probe recovery (`+0.21 ± 0.22 pp`, $p = 0.106$) or beating random selection (`-0.04 pp`). Before further algorithmic development, M16 paused all recycling work to test whether the history-associated adaptation deficit reported in M14 is genuinely robust across independently generated probe tasks or driven by single-probe variation or specific evaluation metrics.

---

## 2. M14 Findings Motivating This Experiment

On a single replicate-paired Permuted MNIST probe task (`Adam lr=0.001`, `BaselineMLP 784->256->10`), M14 observed monotonic degradation across `H0 -> H4 -> H9` (`ep1_gap`: `+0.188 -> -1.448 -> -2.788 ± 0.399 pp`, `5/5` negative at `H9`, $t = -15.62, p = 0.0001$; `final_gap = -1.000 ± 0.243 pp`), alongside `0.97` threshold non-attainment (`5/5` experienced vs. `Epoch 2` fresh). However, each replicate tested only one unseen probe permutation, leaving probe-task dependence unmeasured.

---

## 3. M16 Preregistered Protocol & 4. Experimental Design

Committed verbatim at `e1d859c` in [`milestone_16_protocol.md`](milestone_16_protocol.md):
- **Crossed Paired Battery:** All `5` verified M14 `Adam(lr=0.001)` history replicates (`rep1..rep5`) at untouched source stages **`H0`, `H4`, and `H9`** (`15` source checkpoints, SHA-256 verified unchanged before & after every block) evaluated against a **fixed confirmatory battery of `5` independently generated Permuted MNIST probes (`probe_0..probe_4`)** (`75` experienced runs paired against `25` `(replicate r, probe p)` matched fresh `BaselineMLP` references using `fresh_seed_mode="fixed"` identically to M14, plus sub-epoch Epoch-1 checkpoints `0, 25, 50, 100, 200, 400, 938`).
- **Statistical Unit:** Strictly the **`n = 5` independent history replicates** (the `5` probe differences are averaged within each replicate before any paired Student-$t$ or exact $2^5 = 32$ sign-flip inference).

---

## 5. Probe Generation & Verification & 6. Seed Plan

All `5` probe tasks were generated from `np.random.SeedSequence([16000, 0, p, salt])` (`p=0..4`), excluded from all `51` prior M14 history/probe hashes and all prior M9–M15 integer seeds:
- `probe_0`: seed `417453886`, SHA-256 `1078349e...02e29b6e`, fixed points `2/784`
- `probe_1`: seed `379353719`, SHA-256 `ce043f6b...45420848`, fixed points `0/784`
- `probe_2`: seed `457475020`, SHA-256 `40f5d656...7720f7790`, fixed points `1/784`
- `probe_3`: seed `650339562`, SHA-256 `12bf4a62...06a4e7e41`, fixed points `0/784`
- `probe_4`: seed `352036198`, SHA-256 `e2cf1a54...da2b302b`, fixed points `1/784`

All `25` `(replicate r, probe p)` blocks received unique isolated `(fresh_init_seed, probe_shuffle_seed)` pairs derived deterministically from `SeedSequence([16000, r, p, tag, salt])` (documented in [`milestone_16_protocol.md`](milestone_16_protocol.md) and [`raw_metrics.json`](file:///Users/yugjain/Desktop/DeepLearning/results/milestone_16_20261130_validation/raw_metrics.json)).

---

## 7. Results & 8. Primary Analysis (`H9` 5-Probe Mean Epoch-1 Gap)

Preregistered Primary Endpoint ($\bar{g}_r^{(H9)} = \frac{1}{5}\sum_{p=0}^4 (\text{Exp}_{r,p,\text{Ep1}} - \text{Fresh}_{r,p,\text{Ep1}})$, `n = 5` independent history replicates):
- **Individual History-Replicate Means (`r=1..5`):** `[-2.820, -2.590, -3.050, -2.388, -2.280] pp` (`5/5` negative)
- **`Mean ± SD = -2.6256 ± 0.3143 pp`** | **`Median (IQR) = -2.5900 (0.4320) pp`**
- **Student-$t$ `95% CI = [-3.0158, -2.2354] pp`** ($d_z = -8.355$, $t = -18.681$, $df = 4$, parametric two-sided $p = 0.000048$)
- **Exact $2^5 = 32$ Sign-Flip Randomization:** **`p = 0.0625`** *(minimum mathematically attainable two-sided $p$-value at $n = 5$)*
- **Sensitivity Checks:** 10,000-resample bootstrap `95% CI = [-2.8660, -2.4040] pp`; leave-one-out replicate mean range **`[-2.7120, -2.5195] pp`** (zero single-replicate fragility).

Notice close agreement with M14's single-probe pilot estimate (`-2.788 ± 0.399 pp`) — averaging across 5 brand-new independent probes reduced cross-replicate SD from `0.399` to `0.314 pp`.

---

## 9. Secondary Analysis & 11. History-Stage Sensitivity (`n = 5` Histories)

| Stage / Contrast | Metric | `Exp` Mean ± SD | `Fresh` Mean ± SD | Paired Diff Mean ± SD (`95% CI`) | $t$ ($df=4$) / $p$ | Exact Sign-Flip $p$ | `Neg/Pos` |
|---|---|---:|---:|---:|---:|---:|:---:|
| **`H0`** | `ep1_gap_pp` | `96.21 ± 0.10` | `96.33 ± 0.09` | **`-0.120 ± 0.065`** (`[-0.200, -0.039]`) | `-4.11` / `0.0147` | `0.0625` | `5/0` |
| `H0` | `post_start_mean_pp` | — | — | `-0.105 ± 0.026` (`[-0.138, -0.072]`) | `-8.86` / `0.0009` | `0.0625` | `5/0` |
| `H0` | `final_gap_pp` (Ep 5) | `97.66 ± 0.06` | `97.71 ± 0.07` | `-0.058 ± 0.027` (`[-0.092, -0.025]`) | `-4.81` / `0.0086` | `0.0625` | `5/0` |
| **`H4`** | `ep1_gap_pp` | `94.68 ± 0.24` | `96.33 ± 0.09` | **`-1.651 ± 0.198`** (`[-1.896, -1.406]`) | `-18.70` / `0.00005` | `0.0625` | `5/0` |
| `H4` | `post_start_mean_pp` | — | — | `-0.945 ± 0.079` (`[-1.043, -0.848]`) | `-26.93` / `0.00001` | `0.0625` | `5/0` |
| `H4` | `final_gap_pp` (Ep 5) | `97.21 ± 0.06` | `97.71 ± 0.07` | `-0.508 ± 0.035` (`[-0.551, -0.465]`) | `-32.47` / `0.00001` | `0.0625` | `5/0` |
| **`H9`** | `ep1_gap_pp` *(Primary)* | `93.71 ± 0.35` | `96.33 ± 0.09` | **`-2.626 ± 0.314`** (`[-3.016, -2.235]`) | `-18.68` / `0.00005` | `0.0625` | **`5/0`** |
| `H9` | `post_start_mean_pp` | — | — | `-1.506 ± 0.087` (`[-1.614, -1.397]`) | `-38.59` / `<0.00001` | `0.0625` | `5/0` |
| `H9` | `auc_gap_pp` (`0..5`) | — | — | `-1.284 ± 0.270` (`[-1.620, -0.948]`) | `-10.62` / `0.0004` | `0.0625` | `5/0` |
| `H9` | `final_gap_pp` (Ep 5) | `96.88 ± 0.13` | `97.71 ± 0.07` | **`-0.833 ± 0.172`** (`[-1.047, -0.619]`) | `-10.80` / `0.0004` | `0.0625` | **`5/0`** |
| `H9` | `final_loss_gap` | `0.120 ± 0.004` | `0.077 ± 0.002` | **`+0.043 ± 0.006`** (`[+0.035, +0.050]`) | `+15.75` / `0.00009` | `0.0625` | `0/5` *(all higher loss)* |
| `H9` | `initial_acc_gap_pp` | `11.46 ± 2.04` | `10.07 ± 2.12` | `+1.385 ± 2.081` (`[-1.200, +3.969]`) | `+1.49` / `0.211` | `0.2500` | `2/3` |
| `H9` | `initial_loss_gap` | `14.72 ± 2.40` | `2.32 ± 0.02` | `+12.398 ± 2.409` (`[+9.407, +15.389]`) | `+11.51` / `0.0003` | `0.0625` | `0/5` *(all higher loss)* |
| `H9` | `learning_gain_gap_pp` | — | — | `-2.218 ± 2.161` (`[-4.901, +0.466]`) | `-2.29` / `0.083` | `0.1250` | `4/1` |

- **Cross-Stage Progression (`H0 -> H4 -> H9`):** Monotonic across every `1/5..5/5` replicate (`H4 - H0 ep1 = -1.532 ± 0.241 pp`, $p = 0.00014$; `H9 - H4 ep1 = -0.974 ± 0.270 pp`, $p = 0.00128$; `H9 - H0 ep1 = -2.506 ± 0.323 pp`, $p = 0.00006$; `H9 - H0 Ep5 = -0.775 ± 0.174 pp`, $p = 0.00058$).
- **Early vs. Budget Persistence:** Additional training from Epoch 1 to Epoch 5 reduces the mean accuracy gap by `68%` (`-2.626 pp -> -0.833 pp`), yet the deficit **persists through the entire 5-epoch budget**: `16 / 25` (`64%`) `H9` cells and `3 / 25` `H4` cells failed to reach `0.97` accuracy within 5 epochs vs. **`0 / 25` (`0%`)** of paired fresh runs, and sub-epoch `step=25` showed a `-22.44 pp` gap (`62.32%` at `H9` vs. `84.76%` fresh; `s0` loss `14.72` vs. `2.32`).

---

## 10. Probe Heterogeneity (`probe_0..probe_4` Separately, `n = 5` Histories per Probe)

| Probe | `H0` `Ep1` (`Neg`) | `H4` `Ep1` (`Neg`) | `H9` `Ep1 ± SD` `[Min, Max]` (`Neg`) | `H9` `Ep5 ± SD` (`Neg`) | `H9` `PostStart` / `AUC` / `LossGap` |
|---|---:|---:|---|---:|---|
| **`probe_0`** | `-0.284` (`4/5`) | `-1.682` (`5/5`) | `-2.904 ± 0.683` `[-3.62, -1.82]` (`5/5`) | `-0.762 ± 0.352` (`5/5`) | `-1.583` / `-1.499 pp` / `+0.0427` |
| **`probe_1`** | `-0.210` (`5/5`) | `-1.546` (`5/5`) | `-2.740 ± 0.564` `[-3.25, -1.96]` (`5/5`) | `-0.972 ± 0.289` (`5/5`) | `-1.495` / `-1.297 pp` / `+0.0507` |
| **`probe_2`** | `+0.070` (`2/5`) | `-1.806` (`5/5`) | `-2.676 ± 0.547` `[-3.34, -1.83]` (`5/5`) | `-0.794 ± 0.413` (`5/5`) | `-1.561` / `-1.354 pp` / `+0.0421` |
| **`probe_3`** | `-0.060` (`4/5`) | `-1.510` (`5/5`) | `-2.250 ± 0.245` `[-2.59, -1.95]` (`5/5`) | `-1.020 ± 0.191` (`5/5`) | `-1.442` / `-1.172 pp` / `+0.0472` |
| **`probe_4`** | `-0.114` (`4/5`) | `-1.712` (`5/5`) | `-2.558 ± 0.715` `[-3.61, -1.81]` (`5/5`) | `-0.616 ± 0.210` (`5/5`) | `-1.448` / `-1.097 pp` / `+0.0315` |

Across all `25` `(replicate × probe)` pairings: **`25 / 25` (`100%`) at `H4` and `25 / 25` (`100%`) at `H9` were negative at BOTH Epoch 1 and Epoch 5** (`H9` Ep1 cell range `-1.81` to `-3.62 pp`; Ep5 cell range `-0.22` to `-1.29 pp`). Mild probe variation (`0.65 pp` spread across probe means) does not alter the uniform direction of effect.

---

## 12. Figures

Generated deterministically from raw results into [`results/milestone_16_20261130_validation/figures/`](file:///Users/yugjain/Desktop/DeepLearning/results/milestone_16_20261130_validation/figures/fig1_adaptation_trajectories_by_stage.png):
1. **[`fig1_adaptation_trajectories_by_stage.png`](file:///Users/yugjain/Desktop/DeepLearning/results/milestone_16_20261130_validation/figures/fig1_adaptation_trajectories_by_stage.png):** Experienced vs. paired fresh `Epoch 0..5` accuracy (`Mean ± 1 SD` over `n=5` history means) and cross-entropy loss at `H0`, `H4`, and `H9`.
2. **[`fig2_primary_endpoint_and_stage_progression.png`](file:///Users/yugjain/Desktop/DeepLearning/results/milestone_16_20261130_validation/figures/fig2_primary_endpoint_and_stage_progression.png):** History-replicate `H0 -> H4 -> H9` paired Ep-1 trajectories and stage×metric bars with Student-$t$ `95% CI`.
3. **[`fig3_probe_heterogeneity_heatmap_and_bars.png`](file:///Users/yugjain/Desktop/DeepLearning/results/milestone_16_20261130_validation/figures/fig3_probe_heterogeneity_heatmap_and_bars.png):** `5 histories × 5 probes` `H9` Ep-1 gap heatmap (`25/25` negative cells) and per-probe `H9` Ep-1 & Ep-5 bars (`Mean ± SD`).

---

## 13. Interpretation & Phase 6 Decision

- **Conservative Classification:** **Outcome A — Robust operational deficit.** Within `BaselineMLP(784->256->10)`, `10`-task Permuted MNIST, and `Adam(lr=0.001)`, the history-associated adaptation deficit replicates across all `5/5` history seeds and all `5/5` newly generated independent probes (`25/25` negative cells at `H4` and `H9` across both early Ep 1 and final Ep 5), growing monotonically with accumulated history (`-0.12 -> -1.65 -> -2.63 pp` at Ep 1; `-0.06 -> -0.51 -> -0.83 pp` at Ep 5).
- **Terminology Guardrail:** Results justify calling this a **reproducible, regime-specific operational adaptation deficit** (largest early in optimization, `-22.4 pp` at `step=25` paired with `6.3x` higher Epoch-0 cross-entropy loss `14.72` vs. `2.32`, narrowing to `-0.83 pp` by Epoch 5). We explicitly do **not** claim universal "Loss of Plasticity", neuron redundancy, causality of effective rank, or an algorithmic recycling solution.

---

## 14. Limitations

1. Fixed history replicate cohort (`n = 5` from M14; exact two-sided `2^5` sign-flip floor $p = 0.0625$ despite `5/5` unanimous replicates and $t$-test $p = 0.000048$).
2. Weights-only historical checkpoints probe under fresh `Adam` initialization at step 0 (`exp_avg = 0, exp_avg_sq = 0`), testing parameter-state plasticity rather than stale optimizer buffers.
3. Fixed `5`-epoch budget: `-0.83 pp` accuracy and `+0.043` loss gaps persist at Epoch 5 (`64%` missing `0.97`), leaving open whether `15–20` probe epochs eventually eliminate the accuracy gap.
4. Scoped to one architecture (`784->256->10`), one task family (Permuted MNIST), and `Adam(lr=0.001)` (matched M14 `SGD(lr=0.05)` had positive probe gaps).

---

## 15. Failures or Exclusions & 16. Reproducibility Details

- **Failures / Exclusions:** `0` failed blocks, `0` excluded probes or replicates (`25/25` blocks completed cleanly; `num_failed_runs = 0`).
- **Command Executed:** `caffeinate -i python3 -u -m experiments.milestone_16 --bundle-dir results/milestone_16_20261130_validation --resume` (`4,342.1s ≈ 72.4 min` active across `25` blocks, mean `173.7s`/block, peak RSS `723.3 MB` on `mps`; git `e1d859c7c3b1`, `working_tree_clean=True`).
- **Tests Executed:** `python3 -m unittest discover -s tests -v` (`100` offline unit tests passed across Milestones 1–16; `2` optional live MNIST tests skipped unless `RUN_MNIST_INTEGRATION=1`).

---

## 17. Recommended Next Research Direction *(Phase 6)*

**Recommendation #1 & #2 Combined — Deeper Regime & Budget Characterization Before Any New Intervention:**
Now that M16 confirms the `Adam(lr=0.001)` Permuted MNIST adaptation deficit is robust across independent probes (`25/25` negative at `H4`/`H9`), next characterize **(a) longer probe budgets (`10–20` epochs)** and **(b) controlled ablations isolating *why* `Adam` develops this deficit** (`fc1` weight-norm growth + `fc1.bias` drift + Epoch-0 `14.72` loss shock vs. `SGD` / `L2` weight decay / `Shrink-and-Perturb` / `fc2`-only reset), **before** resuming selective neuron-recycling algorithm development.
