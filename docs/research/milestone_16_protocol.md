# Milestone 16 — Preregistered Phenomenon Validation & Characterization Protocol

- **Preregistration Status:** Written and committed **prior** to executing any Milestone 16 confirmatory probe evaluations (`experiments/milestone_16.py`). No probe permutation, endpoint, aggregation rule, or classification criterion will be altered after observing results.
- **Scope Guardrail:** M16 is strictly a **phenomenon-validation and characterization milestone** (neuron recycling and intervention optimization are paused). No historical training checkpoints are modified or retrained.

---

## 0. Phase 0 Infrastructure Audit Summary

1. **Definition of `H0`, `H4`, and `H9`:** In [`research/training/continual.py`](../../research/training/continual.py), `BaselineMLP(784 -> 256 -> 10)` trains continuously without resets across `10` Permuted MNIST tasks (`Task 0`: original identity ordering; `Tasks 1..9`: distinct fixed pixel permutations via `SeedSequence([history_perm_seed, task_index, salt])`), `5` epochs/task (`batch_size=64`), `Adam(lr=0.001)`. `H0`, `H4`, and `H9` are the checkpoints saved immediately after Task `0` (`5` epochs), Task `4` (`25` epochs), and Task `9` (`50` epochs).
2. **Checkpoint Storage & Reuse Verification:** All `15` M14 `Adam(lr=0.001)` checkpoints (`rep1..rep5 × {H0, H4, H9}`) exist intact under `checkpoints/milestone_14_adam_rep*/task_0{0,4,9}_*.pt`, verified via SHA-256 and `weights_only=True` loads (`cur_acc: 97.3–97.9%` at `H0`, `97.2–97.6%` at `H4`, `96.9–97.2%` at `H9`). Checkpoints store weights and metadata only (no historical Adam moments).
3. **Fresh Reference & Optimizer Consistency:** Consistent with [`plasticity_probe.py`](../../research/training/plasticity_probe.py) and [`milestone_14.py`](../../experiments/milestone_14.py) (`fresh_seed_mode="fixed"`), every probe run initializes a brand-new `torch.optim.Adam(lr=0.001)` optimizer at step `0`, and each `(history_replicate r, probe p)` block uses one dedicated deterministic fresh `BaselineMLP` (`fresh_init_seed_{r,p}`) and shared batch-order seed (`probe_shuffle_seed_{r,p}`) compared across stages `H0, H4, H9` without within-block fresh-init jitter.
4. **Technical Distinction Between History & Probe Generation:** History tasks use `task_index in 0..9` (`Task 0` identity) keyed by `history_perm_seed`. Probe tasks use `generate_task_permutation(..., task_index=1, seen_hashes=excluded_hashes)` keyed by distinct probe seeds and checked against **all** `51` prior hashes (`5 reps × 10 history tasks` + `5` M14 single probes; note `Task 0` identity hash repeats across reps = `46 + 5 = 51` unique hashes), plus mutual distinctness across `probe_0..probe_4`.
5. **M14 Primary Endpoint Audited:** `H9 Adam (exp_ep1_test_acc - fresh_ep1_test_acc)` = `-2.788 ± 0.399 pp` (`5/5` negative, $t = -15.62, p = 0.0001$, exact $2^5$ sign-flip $p = 0.0625$) on a single replicate-specific probe.
6. **Methodological Limitations Inherent to Reused Regime:** At `n = 5` independent history replicates ($df = 4$), exact two-sided `2^5` sign-flip resolution has floor `2/32 = 0.0625`; probing weights-only checkpoints isolates weight-history effects under fresh `Adam` probing and applies specifically to `BaselineMLP 784->256->10` / `Adam(lr=0.001)` / Permuted MNIST over a fixed `5`-epoch budget.

---

## 1. Research Questions

- **Primary Question:** Does the history-associated adaptation deficit observed in M14 persist across a battery of five independently generated probe tasks, rather than being dependent on a single probe permutation?
- **Secondary Questions:**
  1. Does the deficit grow with accumulated history across `H0 -> H4 -> H9`?
  2. Is it consistently observable across all `5` independent M14 history replicates?
  3. Is it primarily an early-epoch deficit, or does it persist across the full `5`-epoch budget?
  4. How heterogeneous is the deficit across independent probe permutations?
  5. Do results corroborate M14, or show probe-specific / weak / non-replicated behavior?

---

## 2. Experimental Conditions & Reused History Cohort

- **Regime Preserved Identically from M14:** `Permuted MNIST` (`60,000` train / `10,000` test, `(0.1307, 0.3081)` normalization), `BaselineMLP(784 -> 256 -> 10)` (`ReLU`, `CrossEntropyLoss`), `Adam(lr=0.001)`, `batch_size=64`, `test_batch_size=256`, `5` probe epochs (`Epoch 0..5` train+test metrics plus Epoch-1 sub-epoch test steps `0, 25, 50, 100, 200, 400, 938`), `device=mps`.
- **Reused Source Checkpoints (SHA-256 Verified Unchanged Before & After):**
  - `rep1`: `milestone_14_adam_rep1_20261129T151724Z_seed830505321` (`H0: ff6fe43d510e5b6a`, `H4: 8d51c77aa67725d0`, `H9: 6979b862a46a59fe`)
  - `rep2`: `milestone_14_adam_rep2_20261129T153113Z_seed598743022` (`H0: 27863d0c26c8aa2c`, `H4: 28d0736ef17f8ddf`, `H9: 5e347600d0958bf4`)
  - `rep3`: `milestone_14_adam_rep3_20261129T154040Z_seed877365325` (`H0: 9beb5c76df16ffde`, `H4: 02c10b7cd878af26`, `H9: 02d5be2914835bef`)
  - `rep4`: `milestone_14_adam_rep4_20261129T155036Z_seed145131482` (`H0: 60cf7736b1fd1e03`, `H4: 94b1cc65dc17a214`, `H9: 8189db3849acb0cd`)
  - `rep5`: `milestone_14_adam_rep5_20261129T160006Z_seed607926208` (`H0: 7c302e250bd30def`, `H4: ef598e582cf63a70`, `H9: f74608aa1b09259f`)

---

## 3. Fixed Confirmatory 5-Probe Battery

Derived once deterministically via `np.random.SeedSequence([16000, 0, probe_idx, salt])` (disjoint from M9–M15 seeds and SHA-256 distinct from all `51` prior M14 history/probe permutations):

| Probe ID | `probe_perm_seed` | Permutation `sha256` | Fixed Points (`/784`) |
|---|---:|---|---:|
| `probe_0` | `417453886` | `1078349e0469339753ea61f8a0f18c902c9d4b359192492e8816d35202e29b6e` | `2` |
| `probe_1` | `379353719` | `ce043f6b2b51b482ff2857e6e2a4f44ccd458a68ebecfb9687aaed2a45420848` | `0` |
| `probe_2` | `457475020` | `40f5d65665d1d6a17f46aa7d0faaac4b8123d116f79a936eda7096d7720f7790` | `1` |
| `probe_3` | `650339562` | `12bf4a62996c55c431ba013859363ea89df1fb34f04353b7528a19006a4e7e41` | `0` |
| `probe_4` | `352036198` | `e2cf1a549c4bd19b5d72e0ec439aa2e229a7ecc7cd7b70c1dae5669ada2b302b` | `1` |

---

## 4. Paired Design & Complete `25`-Block Seed Plan

Full crossed design: **`5` history replicates × `5` fixed probes × `3` stages (`H0, H4, H9`) = `75` experienced evaluations** paired against **`25` `(replicate r, probe p)` matched fresh references** (matching M14's `fresh_seed_mode="fixed"` across `{H0, H4, H9}` within each `(r, p)` block):

| Rep | `probe_0 (fresh, shuf)` | `probe_1 (fresh, shuf)` | `probe_2 (fresh, shuf)` | `probe_3 (fresh, shuf)` | `probe_4 (fresh, shuf)` |
|---:|---|---|---|---|---|
| `1` | `(619106938, 330470213)` | `(411129112, 896367355)` | `(212474723, 824882958)` | `(761975300, 796411240)` | `(234626084, 168052249)` |
| `2` | `(803116611, 770961586)` | `(805214874, 510621810)` | `(399821415, 269347607)` | `(450471755, 287798380)` | `(14235927, 815173071)` |
| `3` | `(963562076, 948095777)` | `(638584282, 278139208)` | `(144524789, 389009427)` | `(177838069, 181595020)` | `(290510914, 312279744)` |
| `4` | `(889451283, 572301285)` | `(330859632, 594347837)` | `(281478649, 765767743)` | `(768416538, 199792456)` | `(944215597, 801814169)` |
| `5` | `(881621456, 659076452)` | `(58462784, 424631699)` | `(924283279, 98674961)` | `(822450381, 250099309)` | `(439848782, 130481441)` |

*(Every seed above was drawn deterministically from `SeedSequence([16000, r, probe_idx, tag, salt])` and verified mutually disjoint from all prior M9–M15 seeds.)*

---

## 5. Primary Endpoint & Hierarchy of Inference

- **Preregistered Primary Endpoint:** **`H9` experienced-minus-fresh Epoch-1 probe test accuracy gap (`pp`), averaged across the `5` fixed probes within each independent history replicate (`r = 1..5`)**:
  $$\bar{g}_r^{(H9)} = \frac{1}{5} \sum_{p=0}^{4} \left( \text{Acc}^{(H9, \text{exp})}_{r,p,\text{ep1}} - \text{Acc}^{(\text{fresh})}_{r,p,\text{ep1}} \right).$$
- **Primary Hypothesis:** $\mu(\bar{g}^{(H9)}) < 0$.
- **Statistical Unit Guardrail:** The statistical unit is strictly the **`n = 5` independent history replicates**, never `25` history×probe pairings or `75` stage observations. We report all `5` history means `g_bar_1..5`, mean, `SD` (`ddof=1`), median, IQR, Cohen's $d_z$, Student-$t$ `95% CI` and two-sided $p$-value ($df=4$), exact $2^5 = 32$ paired sign-flip $p$-value *(explicitly noting its `2/32 = 0.0625` resolution floor at $n=5$)*, seeded 10,000-resample bootstrap `95% CI`, and leave-one-out bounds.

---

## 6. Prespecified Secondary Analyses & Figures

- **A. History-Stage Sensitivity (`H0` vs. `H4` vs. `H9`):** Paired differences across `H0`, `H4`, `H9` (each replicate's 5-probe average) for `ep1_gap`, `final_gap` (Ep 5), `post_start_mean_gap` (Ep 1–5 mean), `auc_gap` (`0..5` trapezoidal normalized), and `final_loss_gap`, plus paired `H4 - H0`, `H9 - H4`, `H9 - H0` comparisons.
- **B. Adaptation Trajectories (`Epoch 0..5` & Sub-Epoch Steps):** Aggregated experienced vs. fresh curves across histories and probes showing mean ± cross-history SD / replicate spread at `H0`, `H4`, and `H9`.
- **C. Final Adaptation (Epoch 5) & Time/Budget Persistence:** Whether early Ep-1 deficits persist, shrink, or disappear by Epoch 5 (without running unplanned extra epochs).
- **D. Probe Heterogeneity (`probe_0..probe_4` separately):** Descriptive per-probe mean, SD, min/max, and all `5` history values at `H0, H4, H9` to assess permutation dependence without treating probes as independent histories.
- **E. Initial Performance (Epoch 0 Accuracy & Loss) & F. Learning Gain (`Ep5 - Ep0`):** Reported separately and interpreted cautiously given Epoch-0 starting-point shifts.
- **Prespecified Figures (`results/milestone_16_*/figures/`):**
  1. `fig1_adaptation_trajectories_by_stage.png`: Fresh vs. experienced `Epoch 0..5` accuracy and loss curves at `H0`, `H4`, and `H9` (`± 1 SD` across `n=5` history replicates).
  2. `fig2_primary_endpoint_and_stage_progression.png`: History-replicate `H0 -> H4 -> H9` progression (`n=5` lines) + `H9` Epoch-1 vs. Epoch-5 mean paired gaps (`95% CI`).
  3. `fig3_probe_heterogeneity_heatmap_and_bars.png`: `5 histories × 5 probes` heatmap of `H9` Epoch-1 and Epoch-5 paired gaps (`pp`) + per-probe summary across `H0, H4, H9`.

---

## 7. Conservative Outcome Classification Rules (Fixed Pre-Run)

Results will be classified conservatively without post-hoc threshold tuning:
- **Outcome A — Robust operational deficit:** Reproducible negative primary endpoint across independent probes and history replicates, consistently negative across probes/histories without single-probe dominance.
- **Outcome B — Probe-dependent deficit:** Deficit occurs on some probes but varies strongly or reverses across independent probes.
- **Outcome C — Weak or inconclusive deficit:** Directional hint across probes lacks consistency across histories/endpoints.
- **Outcome D — No replicated deficit under tested conditions:** M14's negative `H9` pattern fails to replicate across the independent probe battery.
