# Research Paper Writing Dossier & Master Empirical Reference

> **Purpose:** Single authoritative, publication-ready reference consolidating the problem formulation, calibrated continual-learning benchmark, formal equations, verified empirical tables (`M14–M19`), methodological guardrails, bibliography, reproducibility specifications, and artifact index across **Milestones 1–19** for drafting the research paper.
>
> **Status Boundary (`2026-12-01`):**
> - **Confirmatory Established Evidence:** M14 (`n=5` `Adam` vs `SGD`), M16 (`5 × 5 × 3` independent probe battery), **M20 (`n=5` 4-arm online confirmatory comparison)**.
> - **Exploratory / Pilot Intervention Evidence:** M15 (one-shot `H9` recycling, `n=5`), M19 (`4`-arm online pilot sanity check, `n=2`, non-confirmatory).
> - **Next Follow-Up:** Potential exploratory ablations ($\alpha$-weight / utility-gating Pareto sweep) await explicit user authorization.

---

## 1. Working Title Options, Scope & Claim Discipline

### Candidate Titles (Scoped Faithfully to Actual Evidence)
1. **Conservative Empirical Title:** *History-Associated Plasticity Deficits and Utility-Redundancy Neuron Recycling in Sequential Permuted MNIST Training*
2. **Systems + Continual Learning Title:** *Operational Plasticity Deterioration, Selective Neuron Recycling, and Retention–Plasticity Trade-Offs Under Adam Continual Learning*

### Abstract Skeleton (Ready for Final M20 Numbers)
- **Context:** Sequential training on non-stationary continual-learning tasks can impair a network's ability to adapt to future tasks, alongside growing weight norms, biased representations, and dormant or highly correlated hidden units.
- **Calibrated Phenomenon (`M14`, `M16`):** On `10`-task Permuted MNIST with `BaselineMLP(784 -> 256 -> 10)` trained under `Adam(lr=0.001)`, experienced checkpoints reproducibly lag matched fresh networks on unseen probe tasks across `5/5` independent histories and `25/25` crossed `(replicate × probe)` pairings at `H4` and `H9` (`H9` 5-probe Epoch-1 gap: **`-2.626 ± 0.314 pp`**, $t = -18.68, df = 4, p = 0.000048$; Epoch-5 gap: **`-0.833 ± 0.172 pp`**, with `16/25` missing `97%` vs. `0/25` fresh), contrasting sharply with positive warm-start transfer under matched `SGD(lr=0.05)` controls (`+1.606 ± 0.279 pp`, $p = 0.0002$).
- **From One-Shot Reset (`M15`) to Continuous Online Recycling (`M17–M20`):** One-shot recycling of `k = 26/256` (`10.16%`) neurons at `H9` improved Epoch-1 adaptation (`+0.614 ± 0.272 pp`, $p = 0.0072$) and preserved `+1.962 ± 1.207 pp` better post-probe retention than random resetting ($p = 0.0220$), but failed to recover final Epoch-5 probe accuracy significantly (`+0.208 ± 0.224 pp`, $p = 0.1062$) and revealed pooled-task dormancy failure (`0/256` eligible at `<= 1%`). Motivated by primary-source **ReDo** (`Sokar et al. 2023`) and **Continual Backpropagation (CBP)** (`Dohare et al. 2024`), we evaluate online continuous neuron recycling (outgoing weights zeroed + Adam slice moment clearing preserving surviving `step`) across four paired arms: `Vanilla`, `ReDo (tau=0.025)`, `CBP (eta=0.99, m=500, rho=1e-4)`, and a joint `Utility + Redundancy-Proxy` rank-percentile rule (`alpha=0.5`, matched `rho=1e-4`).
- **M19 Sanity Pilot (`n=2`) & M20 Confirmatory Findings (`n=5`, `c1bc88f`):** After pilot verification (`103.2 min`), full `n=5` sequential runs (`15,143s ≈ 4.21h` on `mps`, `20/20` completed, `0` failures) establish that continuous recycling significantly improves `H9` Epoch-1 probe accuracy over `Vanilla` (`Utility + Redundancy`: `+1.168 ± 0.225 pp`, $p = 0.00031$; `CBP`: `+0.673 ± 0.180 pp`, $p = 0.00112$; `ReDo`: `+1.364 ± 0.217 pp`, $p = 0.00015$), raising `>=97%` attainment from `3/15` (`Vanilla`) to `12/15` (`CBP`) and `15/15` (`Utility + Redundancy`, `ReDo`). At matched rate $\rho = 10^{-4}$ (`1,128` vs. `1,131` resets), `Utility + Redundancy` outperforms `CBP` on `H9` Ep1 (`+0.495 ± 0.125 pp`, $p = 0.00090$, `5/5` pos), Post-Start Mean (`+0.384 pp`, $p = 0.00046$), and AUC (`+0.258 pp`, $p = 0.00092$), while matching `ReDo` on Ep5 (`+0.071 pp`, $p = 0.423$) with `~12.2x` fewer resets (`1,128` vs. `13,734`) and `+5.687 pp` better historical retention ($p = 0.0033$). Critically, however, `Utility + Redundancy` sacrifices `-5.898 pp` historical `seen_tasks_mean` vs. `CBP` (`38.60%` vs `44.50%`, $p = 0.0204$) by rotating resets across `232–243` unique neurons (`~44x` higher utility) rather than confining resets to `165–188` lowest-utility units — establishing a clear plasticity–retention Pareto trade-off.

### Strict Claims Boundary (What the Paper MAY vs. MUST NOT Claim)

| Allowed, Evidence-Backed Claims | Prohibited Overclaims (Do NOT Write) |
|---|---|
| "`BaselineMLP` under `10`-task Permuted MNIST + `Adam(lr=0.001)` exhibits a reproducible, probe-general operational adaptation deficit across `H0 -> H4 -> H9`." | Do **not** claim "universal Loss of Plasticity across all architectures/optimizers/datasets." |
| "`Adam(lr=0.001)` and `SGD(lr=0.05)` diverge sharply under identical seed/task schedules (`-4.394 pp` at `H9` Ep1)." | Do **not** claim "`Adam` is uniquely causal" independently of effective step-size scale, weight decay, or regularization. |
| "Unseen-probe spectral effective rank collapses (`36.25 -> 6.22`), `fc1` L2 norm inflates (`1.58 -> 4.87`), and pairwise correlation rises (`0.325 -> 0.537`) under `Adam`." | Do **not** claim within-stage cross-replicate correlation (`n=5`) proves any single diagnostic metric predicts individual replicate plasticity (`M14` found `n=5` within-stage correlations noisy/inconclusive). |
| "High off-diagonal `|Pearson r|` (`R_i`) serves as a statistical co-variation proxy for joint selection." | Do **not** claim correlation proves functional redundancy (two co-varying units can have distinct `fc2` readouts). |
| "Confounding plasticity with historical retention is avoided by logging `seen_tasks_mean_accuracy` and prior forgetting $F_i$ separately from unseen probe curves." | Do **not** treat a plasticity gain that destroys prior retention as free improvement, and do **not** report M19 (`n=2`) means as statistical findings. |

---

## 2. Story Arc & Section-by-Section Paper Blueprint

1. **Section 1 — Introduction:** Frame why operational plasticity degradation in sequential learning matters separately from catastrophic forgetting (`retention`), why single-seed/single-probe pilots risk confounding warmup effects or permutation quirks, and summarize our 3 contributions: (i) rigorous calibrated benchmark & multi-probe protocol, (ii) empirical characterization distinguishing Adam operational deficit + norm/rank geometry from SGD warm-start + failure modes of naive one-shot `H9` dormancy recycling, and (iii) controlled 4-arm online comparison (`Vanilla`, `ReDo`, `CBP`, `Utility+Redundancy`) evaluating both unseen plasticity and historical forgetting under matched budgets (`CBP` vs `Proposed`).
2. **Section 2 — Calibrated Benchmark & Measurement Methodology (`M8–M14, M16`):** Define `BaselineMLP`, zero-copy Permuted MNIST streams, 7-source decoupled seeding, sub-epoch checkpoints, AUC/Epoch-1/final metrics vs. paired fresh references, and read-only neuron diagnostics.
3. **Section 3 — Phenomenon Validation & Diagnostic Characterization (`M14, M16`):** Report `H0 -> H4 -> H9` deficit under `Adam`, `Adam` vs `SGD` contrast, `5 × 5 × 3` probe-heterogeneity proof (`25/25` negative cells), norm inflation, Ep0 loss shock (`14.72` vs `2.32`), Task-9 vs unseen dormancy divergence, and effective-rank collapse.
4. **Section 4 — Failure Modes of One-Shot `H9` Recycling (`M15`):** Report why `k=26` (`10.16%`) at `H9` yielded only `+0.208 pp` Ep5 ($p=0.106$) and failed to beat `random` (`-0.040 pp`), why pooled global `<= 1%` dormancy found `0/256` units, yet why `similarity` cut historical retention loss `3.6x` (`+1.962 pp` vs random, $p=0.022$).
5. **Section 5 — Continuous Online Recycling Arms (`M17, M18`):** Detail mathematical specs of `Vanilla`, `ReDo`, `CBP`, and `Utility + Redundancy`, including zeroing outgoing `fc2` weights and Adam slice resets preserving scalar `step`.
6. **Section 6 — Comparative Evaluation (`M19` Pilot Calibration + `M20` Confirmatory `[Pending]`):** Report replacement turnover (`~13.4k` ReDo vs `~1.13k` CBP/Proposed), selection divergence, Ep1/Ep5/AUC recovery, prior-task retention costs, and runtime overhead (`~11%` of history compute).
7. **Section 7 — Limitations, Validity Threats & Conclusion:** Present balanced synthesis without overclaiming.

---

## 3. Experimental Setup, Architecture & Reproducibility Matrix

### 3.1 Model, Optimization & Task Protocol
- **Network Architecture (`BaselineMLP`, [`research/models/mlp.py`](../../research/models/mlp.py)):**
  - Input: Flattened MNIST $28 \times 28 = 784$ (`MNIST_MEAN = (0.1307,)`, `MNIST_STD = (0.3081,)` normalized float32).
  - Hidden Layer `fc1`: `nn.Linear(784, 256)` + `ReLU` (`200,704` weights + `256` biases).
  - Output Layer `fc2`: `nn.Linear(256, 10)` raw logits (`2,560` weights + `10` biases; total **`203,530`** trainable parameters).
- **Continual Task Stream (`10`-Task Permuted MNIST, [`permuted_mnist.py`](../../research/datasets/permuted_mnist.py)):**
  - `task_00` = identity pixel permutation (`0..783`); `task_01..task_09` = distinct random pixel permutations seeded per replicate and verified collision-free via SHA-256 digests (`60,000` train / `10,000` test per task, zero-copy wrapper `PermutedImageDataset`).
  - Sequential history training: `5` epochs/task, `batch_size = 64` (`938` optimizer steps/epoch × `50` total epochs = **`46,900`** history gradient steps), `test_batch_size = 256`, `CrossEntropyLoss`, `Adam(lr = 0.001)` (matched control in M14 used `SGD(lr = 0.05)`).
- **Plasticity Probe Protocol (`H0, H4, H9`, [`plasticity_probe.py`](../../research/training/plasticity_probe.py)):**
  - Deep-copy history checkpoint (`H0` after Task 0, `H4` after Task 4, `H9` after Task 9) into an isolated probe model; never mutates history weights or optimizer trajectory.
  - Initialize a fresh paired `Adam(lr=0.001)` optimizer for the experienced probe arm (note: fresh reference models initialize fresh `BaselineMLP` + fresh `Adam(lr=0.001)`).
  - Train `5` epochs on unseen probe task(s) (`batch_size = 64`), logging Epoch `0..5` train/test loss & accuracy plus Epoch-1 sub-epoch evaluations at mini-batch steps `{0, 25, 50, 100, 200, 400, 938}`.

### 3.2 Cohort Seed Isolation & SHA-256 Provenance Across Milestones

| Milestone | Cohort Role | Master / Derivation Scheme | Replicates | Probes | Collision Isolation |
|---|---|---|---|---|---|
| **M13** | Calibration pilot | Fixed `seed=42` | `n=1` | `1` (`Cand A/B/C`) | Baseline reference |
| **M14** | Confirmatory Adam vs SGD | `SeedSequence([14000, r, tag, salt])` | `n=5` | `1`/rep | Excludes `{42,43,44,10042,20042}` |
| **M15** | One-shot `H9` recycling | Reuses M14 `H9` ckpts + `[15000, r, tag]` | `n=5` | `1`/rep (`M14`) | Source `H9` SHA-256 immutable |
| **M16** | Crossed probe validation | Reuses M14 `H0,H4,H9` + `[16000, ...]` | `n=5` | `5` shared (`probe_0..4`) | Excluded from all `51` M14 hashes & M9–M15 seeds |
| **M19** | Online 4-arm pilot | `SeedSequence([19000, ...])` | `n=2` | `3` shared (`pilot_probe_0..2`) | Excluded from all M9–M16 hashes & seeds |
| **M20** | Confirmatory 4-arm (`Pending`) | `SeedSequence([20000, ...])` | `n=5` | `3` shared (`confirmatory_probe_0..2`) | Excluded from M9–M16 + M19 (`19000`) streams |

---

## 4. Formal Definitions & Equations (Paper-Ready Notation)

### 4.1 Continual Retention, Forgetting & Operational Plasticity Metrics
Let $A_{k, i} \in [0, 1]$ denote test accuracy on task $i$ after finishing training stage $k$:
- **Seen-Tasks Mean Accuracy (at final stage $T=9$):** $\bar{A}_T = \frac{1}{T+1}\sum_{i=0}^{T} A_{T, i}$.
- **Prior-Task Forgetting (`compute_forgetting_metrics`, [`continual.py`](../../research/training/continual.py)):**
  $$F_i = \max_{k \ge i} A_{k, i} - A_{T, i} \quad (i < T), \qquad \bar{F} = \frac{1}{T}\sum_{i=0}^{T-1} F_i.$$
- **Paired Plasticity Gap at Metric $M$ (`Exp - Fresh`, reported in percentage points $\text{pp} = 100 \times \Delta$):**
  $$\Delta_{\text{Ep1}}^{(r)} = 100\cdot\left(\text{Acc}_{\text{exp}, r}^{(1)} - \text{Acc}_{\text{fresh}, r}^{(1)}\right), \qquad \Delta_{\text{final}}^{(r)} = 100\cdot\left(\text{Acc}_{\text{exp}, r}^{(5)} - \text{Acc}_{\text{fresh}, r}^{(5)}\right).$$
- **Normalized Probe Trapezoidal AUC (`auc_accuracy` over epochs $0..B$, [`plasticity_metrics.py`](../../research/analysis/plasticity_metrics.py)):** Trapezoidal integral of test accuracy over $[0, B]$ divided by budget $B$. *(Empirical note from M12 & M14: prefer `ep1_gap`, `post_start_mean_gap` over epochs $1..5$, and `auc_gap` rather than raw `final - init` learning gain, whose SD balloons due to noisy Epoch-0 guesses.)*

### 4.2 Observational Representation Diagnostics ([`neuron_diagnostics.py`](../../research/analysis/neuron_diagnostics.py))
Over `N = 1,000` evaluation samples ($A \in \mathbb{R}_{\ge 0}^{N \times H}$, $H = 256$):
- **Binary Firing Rate & $\theta$-Dormancy:** $r_i = \frac{1}{N}\sum_{n=1}^N \mathbb{I}[A_{n,i} > 0]$; neuron $i$ is $\theta$-dormant iff $r_i \le \theta$ ($\theta \in \{0, 0.001, 0.01, 0.05\}$).
- **Centered Spectral Effective Rank (Roy & Vetterli, 2007):** Center $\tilde{A} = A - \mathbf{1}\bar{a}^\top$, compute singular values $\{\sigma_k\}_{k=1}^r$ of $\tilde{A}$, define $p_k = \sigma_k / \sum_j \sigma_j$ (when non-zero), and compute $\text{erank}(A) = \exp\!\left(-\sum_k p_k \ln p_k\right) \in [1, \min(N, H)]$.

### 4.3 Online Four-Arm Intervention Formulations ([`online_interventions.py`](../../research/training/online_interventions.py))
Let `fc1` have weights $W^{(1)} \in \mathbb{R}^{256 \times 784}$, biases $b^{(1)} \in \mathbb{R}^{256}$, and `fc2` have weights $W^{(2)} \in \mathbb{R}^{10 \times 256}$.

1. **Common Safe Replacement Operator (`reset_hidden_neurons`, [`neuron_recycling.py`](../../research/training/neuron_recycling.py)):**
   For each selected unit $i$:
   - Incoming: $W^{(1)}_{i, :} \sim \text{KaimingUniform}(\text{nonlinearity}=\text{relu})$ ($\pm\sqrt{6 / 784} = \pm 0.087482$).
   - Hidden bias: $b^{(1)}_i \leftarrow 0.0$.
   - Outgoing: $W^{(2)}_{:, i} \leftarrow \mathbf{0}$ (instantaneous forward-pass preservation per Sokar et al. 2023 & Dohare et al. 2024).
   - Adam state (`reset_adam_optimizer_state_for_neurons`): zero `exp_avg` & `exp_avg_sq` slices for $W^{(1)}_{i, :}$, $b^{(1)}_i$, $W^{(2)}_{:, i}$ while preserving per-Parameter scalar `step` so surviving neurons' Adam bias correction remains intact.

2. **Arm B — ReDo-Style (Sokar et al., ICML 2023; `tau = 0.025`, `F = 250`, `N_win = 512`):**
   On rolling historical training buffer $\mathcal{D}_{\text{win}}$ (training inputs only):
   $$a_i = \mathbb{E}_{x \sim \mathcal{D}_{\text{win}}}[h_i(x)], \qquad \bar{a} = \frac{1}{H}\sum_{j=1}^H a_j, \qquad s_i = \begin{cases} a_i / \bar{a}, & \bar{a} > 10^{-12} \\ 1.0, & \text{otherwise.} \end{cases}$$
   Recycle all units satisfying $s_i \le 0.025$ every `250` updates.

3. **Arm C — Continual Backpropagation (Dohare et al., *Nature* 2024; `eta = 0.99`, `m = 500`, `rho = 1e-4`):**
   Maintain age $a_i \in \mathbb{N}$ (+1/step), running activation EMA $f_i$, and mean-corrected contribution utility $u_i$:
   $$\hat{f}_i = \frac{f_i}{1 - \eta^{a_i}}, \qquad z_i = \left(\frac{1}{B}\sum_{b=1}^B |h_{b, i} - \hat{f}_i|\right)\sum_{c=1}^{10} |W^{(2)}_{c, i}|,$$
   $$f_i \leftarrow \eta f_i + (1 - \eta)\bar{h}_{\text{batch}, i}, \qquad u_i \leftarrow \eta u_i + (1 - \eta)z_i, \qquad \hat{u}_i = \frac{u_i}{1 - \eta^{a_i}}.$$
   Every step accumulate $\text{acc} \leftarrow \text{acc} + \rho \cdot |\{j : a_j > m\}|$; whenever $\text{acc} \ge 1.0$, replace $\lfloor \text{acc} \rfloor$ lowest-$\hat{u}_i$ mature units and reset $(a_i, f_i, u_i) \leftarrow (0, 0, 0)$.

4. **Arm D — Utility + Redundancy-Proxy (`alpha = 0.5`, `top_k = 5`, `F = 250`, `N_win = 512`, `m = 500`, `rho = 1e-4`):**
   Reuses Arm C's exact utility tracker, maturity guard, and fractional rate $\rho$. On every `250`-step boundary where $\lfloor \text{acc} \rfloor \ge 1$, compute Pearson correlation matrix $C$ over $\mathcal{D}_{\text{win}}$ activations (`NaN` zero-variance rows mapped explicitly to $R_i = 0.0$; otherwise $R_i = \text{mean top-}5\text{ finite }|C_{i, j}|_{j \ne i}$). Map $\hat{u}_i, R_i$ over mature candidates ($a_i > m$) to `[0, 1]` mid-rank percentiles $\tilde{u}_i, \tilde{R}_i$, and select highest:
   $$P_i = 0.5\,(1 - \tilde{u}_i) + 0.5\,\tilde{R}_i,$$
   breaking ties deterministically by smallest $(-P_i, \hat{u}_i, -R_i, i)$.

---

## 5. Master Verified Empirical Results (`M14`, `M15`, `M16`, `M19`)

### Table 1 — Confirmatory Phenomenon Validation: `Adam(lr=0.001)` vs. `SGD(lr=0.05)` Across `M14` (`n=5`, Single Probe) & `M16` (`n=5` Histories × `5` Probes = `25` Cells)

| Dataset / Study | Stage / Group | `Exp` Mean ± SD | `Fresh` Mean ± SD | Paired Diff Mean ± SD (`95% CI`) | $t$ ($df=4$) / $p$ | Sign-Flip $p$ |
|---|---|---:|---:|---:|---:|---:|
| M14 `Adam` | `H0` `ep1_gap_pp` | `96.23 ± 0.43%` | `96.04 ± 0.43%` | `+0.188 ± 0.458` (`[-0.381, +0.757]`) | `+0.92` / `0.4106` | `0.4375` |
| M14 `Adam` | `H4` `ep1_gap_pp` | `94.60 ± 0.21%` | `96.04 ± 0.43%` | `-1.448 ± 0.550` (`[-2.131, -0.765]`) | `-5.89` / `0.0042` | `0.0625` |
| **M14 `Adam`** *(Primary)* | **`H9` `ep1_gap_pp`** | `93.26 ± 0.44%` | `96.04 ± 0.43%` | **`-2.788 ± 0.399`** (`[-3.284, -2.292]`) | **`-15.62` / `0.0001`** | `0.0625` |
| M14 `Adam` | `H9` `final_gap_pp` (Ep 5) | `96.70 ± 0.17%` | `97.70 ± 0.11%` | `-1.000 ± 0.243` (`[-1.302, -0.698]`) | `-9.19` / `0.0008` | `0.0625` |
| M14 `SGD` *(Control)* | `H9` `ep1_gap_pp` | `96.37 ± 0.23%` | `94.76 ± 0.19%` | **`+1.606 ± 0.279`** (`[+1.259, +1.953]`) | **`+12.85` / `0.0002`** | `0.0625` |
| M14 `Adam - SGD` | `H9` `ep1_gap_pp` contrast | — | — | **`-4.394 ± 0.335`** (`[-4.809, -3.979]`) | **`-29.37` / `<0.0001`** | `0.0625` |
| **M16 `Adam` (`5`-Probe)** | **`H9` `ep1_gap_pp`** *(Primary)* | `93.71 ± 0.35%` | `96.33 ± 0.09%` | **`-2.626 ± 0.314`** (`[-3.016, -2.235]`) | **`-18.68` / `0.00005`** | `0.0625` |
| M16 `Adam` (`5`-Probe) | `H4` `ep1_gap_pp` | `94.68 ± 0.24%` | `96.33 ± 0.09%` | `-1.651 ± 0.198` (`[-1.896, -1.406]`) | `-18.70` / `0.00005` | `0.0625` |
| M16 `Adam` (`5`-Probe) | `H9` `final_gap_pp` (Ep 5) | `96.88 ± 0.13%` | `97.71 ± 0.07%` | `-0.833 ± 0.172` (`[-1.047, -0.619]`) | `-10.80` / `0.0004` | `0.0625` |
| M16 `Adam` (`5`-Probe) | `H9` `auc_gap_pp` (`0..5`) | — | — | `-1.284 ± 0.270` (`[-1.620, -0.948]`) | `-10.62` / `0.0004` | `0.0625` |

*M14–M16 key diagnostic findings:* `Adam` unseen-probe `step=25` dropped to `62.32%` (`H9`, M16) / `62.69%` (`H9`, M14) vs. `84.76%–85.52%` fresh (`Ep0` loss `14.72–18.34` vs `2.32–2.33`); `25/25` crossed M16 cells were negative at both `H4` & `H9`, and `16/25` M16 `H9` cells failed to reach `97%` (`vs 0/25` fresh). Observational checkpoints (`M14`): `fc1` norm `1.579 -> 4.868`, `fc1` bias `-0.009 -> -0.251`, Task-9 dormancy (`<= 1%`) `7.8% -> 24.2%–31.5%`, unseen-probe `< 0.1%` dormancy with `6.2x` higher activation scale (`3.297`), pairwise `|cos| 0.325 -> 0.537`, and centered spectral effective rank `36.25 -> 6.22` (`vs 64.19 -> 64.95` in `SGD`).

### Table 2 — One-Shot `H9` Intervention Pilot (`M15`, `n=5`, `k = 26/256 ≈ 10.16%`)

| Contrast (`n=5`) | Endpoint | Paired Mean ± SD (`95% CI`) | $t$ ($df=4$) / $p$ | Sign-Flip $p$ | Pos / Neg | Interpretation |
|---|---|---|---|---|---|---|
| `similarity - baseline` | Ep5 Probe Acc *(Primary)* | **`+0.208 ± 0.224 pp`** (`[-0.070, +0.486]`) | `+2.08` / `0.1062` | `0.1250` | `4/1` | Null final primary (`~21%` recovery) |
| `similarity - baseline` | Ep1 Probe Acc | `+0.614 ± 0.272 pp` | `p = 0.0072` | `0.0625` | `5/0` | Modest early boost |
| `random - baseline` | Ep5 Probe Acc | `+0.248 ± 0.079 pp` | `p = 0.0021` | `0.0625` | `5/0` | Random matches final plasticity |
| `similarity - random` | Ep5 Probe Acc | **`-0.040 ± 0.203 pp`** | `p = 0.6815` | — | `1/4` | Zero final advantage over random |
| `similarity - random` | Immediate Retention | `+1.752 ± 0.769 pp` | `p = 0.0070` | `0.0625` | `5/0` | Similarity cuts immediate forgetting `3.6x` (`-0.67` vs `-2.42 pp`) |
| `similarity - random` | **Post-Probe Retention** | **`+1.962 ± 1.207 pp`** | **`p = 0.0220`** | `0.0625` | **`5/0`** | Retention preservation advantage |
| `dormancy` (Arm C) | Eligible `/256` (`<= 1%`) | **`0 / 256`** (`5/5` reps) | Identical to `baseline` | — | — | Global `<= 1%` fails on pooled Tasks `0..9` (`vs 71–84` on Task 9) |

### Table 3 — Online Four-Arm Pilot Calibration (`M19`, `n=2`, Descriptive Sanity Check Only — NOT Confirmatory)

| Arm (`M19`, `n=2` `mps`) | Total Resets (`rep1 / rep2`) | Mean Turnover | Never Reset (`/256`) | `H9` `Ep1` Gap (`pp`) | `H9` `Ep5` Gap (`pp`) | `>=97%` Reached | `seen_tasks_mean` (`Forgetting`) | Runtime / Run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | `0` / `0` | `0.00x` | `256` / `256` | `-2.92` | `-0.92` | `0/3`, `0/3` | `54.61%` (`47.58 pp`) | `754s` |
| `redo` ($\tau=0.025$) | `13,504` / `13,322` | `52.40x` | `8` / `7` | `-1.25` | `-0.31` | `3/3`, `3/3` | `32.51%` (`72.13 pp`) | `788s` |
| `cbp` ($\rho=10^{-4}$) | `1,131` / `1,131` | `4.42x` | `85` / `83` | `-1.83` | `-0.72` | `1/3`, `2/3` | `44.03%` (`59.37 pp`) | `754s` |
| `utility_redundancy` ($\rho=10^{-4}$) | `1,128` / `1,128` | `4.41x` | `22` / `17` | `-1.37` | `-0.32` | `2/3`, `3/3` | `38.97%` (`65.03 pp`) | `802s` |

*Key `M19` mechanistic note for paper discussion:* Under locked primary-source thresholds, `ReDo` triggers `~11.9x` higher turnover than `CBP` / `Utility + Redundancy` and trades `~22.1 pp` historical accuracy vs `vanilla` (`~10.6 pp` for `CBP`, `~15.6 pp` for `Utility + Redundancy`). At matched budget (`1,131` vs `1,128`), `CBP` and `Utility + Redundancy` share only `2–12 / 1,128` positional choices while spreading resets across `234–239` vs. `171–173` unique units.

### Table 4 — Confirmatory 4-Arm Study (`M20`, `n=5`, `results/milestone_20_confirmatory/`)

| Confirmatory Contrast (`M20`, `n=5`) | `H9` `Ep1` Gap Diff (`pp`) | `H9` `Ep5` Gap Diff (`pp`) | `H9` `AUC` Gap Diff (`pp`) | `seen_tasks_mean` Diff (`pp`) | Student-$t$ ($df=4$) / Sign-Flip $p$ (`Ep1`) |
|---|---|---|---|---|---|
| `utility_redundancy - vanilla` | `+1.168 ± 0.225` | `+0.501 ± 0.147` | `+0.615 ± 0.164` | `-16.939 ± 2.625` | `+11.62` ($p = 0.00031$) / `0.0625` (`5/0`) |
| `utility_redundancy - cbp` | `+0.495 ± 0.125` | `+0.208 ± 0.187` | `+0.258 ± 0.066` | `-5.898 ± 3.542` | `+8.84` ($p = 0.00090$) / `0.0625` (`5/0`) |
| `cbp - vanilla` | `+0.673 ± 0.180` | `+0.293 ± 0.150` | `+0.356 ± 0.190` | `-11.041 ± 4.009` | `+8.35` ($p = 0.00112$) / `0.0625` (`5/0`) |
| `redo - vanilla` | `+1.364 ± 0.217` | `+0.431 ± 0.170` | `+0.872 ± 0.283` | `-22.625 ± 1.914` | `+14.08` ($p = 0.00015$) / `0.0625` (`5/0`) |
| `utility_redundancy - redo` | `-0.196 ± 0.153` | `+0.071 ± 0.177` | `-0.257 ± 0.225` | `+5.687 ± 2.033` | `-2.87` ($p = 0.04558$) / `0.0625` (`0/5`) |
| `redo - cbp` | `+0.691 ± 0.076` | `+0.137 ± 0.150` | `+0.515 ± 0.266` | `-11.585 ± 2.406` | `+20.29` ($p = 0.00004$) / `0.0625` (`5/0`) |

*Matched-budget capacity note:* At `1,131` vs `1,128` resets, `CBP` concentrated resets on `165–188` lowest-utility units (`mean u=0.00127`), whereas `Utility + Redundancy` recycled `232–243` unique units (`mean u=0.05643`), driving both higher `H9` probe plasticity (`+0.495 pp` Ep1) and faster historical forgetting (`-5.898 pp` `seen_tasks_mean`) — a key empirical correction over M15 one-shot expectations.

---

## 6. Consolidated Threats to Validity & Methodological Limitations

1. **Small-Replicate Exact Inference Floor ($n = 5 \implies 2^5 = 32$):** Two-sided exact sign-flip randomization cannot produce $p < 0.0625$ at $n=5$; therefore unanimous `5/5` directional effects must be reported jointly with paired Student-$t$ ($df=4$), Cohen's $d_z$, confidence intervals, and leave-one-out stability.
2. **Regime & Optimizer Scope:** Confirmed LoP-like deficits hold in `BaselineMLP(784 -> 256 -> 10)` on Permuted MNIST with `Adam(lr=0.001)`. Matched `SGD(lr=0.05)` shows warm-start positive transfer, and step-size/regularization invariance is not claimed across deeper CNNs/ResNets or alternative benchmarks.
3. **Unmatched Effective Churn (`ReDo` vs `CBP`):** Preregistered Sokar et al. `tau = 0.025` induces `~11.9x` larger turnover than `rho = 10^-4`; fair comparison in the paper must contrast plasticity curves **jointly** with total cumulative replacements and historical retention drops (`accuracy_matrix` / `seen_tasks_mean`), rather than comparing plasticity in isolation. *(Only `CBP` vs. `Utility + Redundancy` share a directly matched replacement budget.)*
4. **Correlation Is Only a Proxy for Redundancy:** Pairwise Pearson $|r_{ij}|$ ignores `fc2` readout orthogonality and higher-order nonlinear combinations; M14 also proved within-stage (`n=5`) correlations with plasticity were statistically inconclusive across `252` unadjusted pairs.
5. **PyTorch Per-Parameter Scalar `step` in Adam:** `torch.optim.Adam` tracks one scalar `step` tensor per Parameter rather than per hidden neuron. Zeroing `exp_avg` / `exp_avg_sq` slices preserves scalar `step` to avoid distorting surviving units' bias correction; this engineering constraint should be explicitly noted in Implementation Details.
6. **Hardware Overhead Context:** Read-only M10/M14 diagnostics take `0.06%–0.08%` runtime (`0.40s` / rep). Continuous online intervention (`redo` / `cbp` / `utility_redundancy`) adds `49–54s` (`~11%`) to `~350s` history training, with peak RSS remaining `<= 607 MB` (`M19`) / `723 MB` (`M16`).

---

## 7. Primary Bibliography (Verified Sources)

- **ReDo (Dormant Neuron Recycling):** Sokar, G., Agarwal, R., Castro, P. S., & Evci, U. (2023). *The Dormant Neuron Phenomenon in Deep Reinforcement Learning.* Proceedings of ICML 2023 (`arXiv:2302.12902`, `https://arxiv.org/abs/2302.12902`).
- **Continual Backpropagation (CBP) & Loss of Plasticity:** Dohare, S., Hernandez-Garcia, J. F., Rahman, P., Mahmood, A. R., & Sutton, R. S. (2024). *Loss of plasticity in deep continual learning.* *Nature*, 632, 768–774 (`DOI: 10.1038/s41586-024-07711-7`, `arXiv:2306.13812`).
- **Spectral Effective Rank:** Roy, O., & Vetterli, M. (2007). *The effective rank: A measure of effective dimensionality.* 15th European Signal Processing Conference (EUSIPCO).

---

## 8. Master Artifact, Code & Figure Index

| Stage | Commit SHA | Report / Protocol Document | Primary Results Bundle |
|---|---|---|---|
| M12 Validation | `0bc42f1` | [`milestone_12_validation_report.md`](milestone_12_validation_report.md) | `results/milestone_12_20261129T113816Z_validation/` |
| M13 Calibration | `48fdd8d` | [`milestone_13_benchmark_calibration_report.md`](milestone_13_benchmark_calibration_report.md) | `results/milestone_13_20261129T122747Z_calibration/` |
| M14 Confirmatory | `feaf9c3` | [`milestone_14_confirmatory_protocol.md`](milestone_14_confirmatory_protocol.md) / [`milestone_14_confirmatory_report.md`](milestone_14_confirmatory_report.md) | `results/milestone_14_20261129_confirmatory/` |
| M15 Pilot Intervention | `6109790` | [`milestone_15_intervention_protocol.md`](milestone_15_intervention_protocol.md) / [`milestone_15_intervention_report.md`](milestone_15_intervention_report.md) | `results/milestone_15_20261130_intervention/` |
| M16 Probe Battery | `e1d859c` | [`milestone_16_protocol.md`](milestone_16_protocol.md) / [`milestone_16_report.md`](milestone_16_report.md) | `results/milestone_16_20261130_validation/` (incl. `figures/fig1..3*.png`) |
| M17 Transition | `d534bdd` | [`milestone_17_transition_and_protocol.md`](milestone_17_transition_and_protocol.md) | Protocol Lock |
| M18 Implementation | `a5057f1` / `ce71895` | [`milestone_18_implementation_report.md`](milestone_18_implementation_report.md) | [`online_interventions.py`](../../research/training/online_interventions.py), [`experiments/milestone_18.py`](../../experiments/milestone_18.py) |
| M19 Pilot (`n=2`) | `ce71895` (`767ac7e` docs) | [`milestone_19_pilot_report.md`](milestone_19_pilot_report.md) | [`results/milestone_pilot_20261130T161223Z/`](../../results/milestone_pilot_20261130T161223Z/manifest.json) |
| M20 Confirmatory | `c1bc88f` | [`milestone_20_confirmatory_report.md`](milestone_20_confirmatory_report.md) | [`results/milestone_20_confirmatory/`](../../results/milestone_20_confirmatory/manifest.json) |
