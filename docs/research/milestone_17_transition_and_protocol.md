# Milestone 17 — Research Transition, Targeted Method Audit & Comparative Intervention Protocol

- **Milestone Type:** Time-boxed Research Planning, Method Audit & Protocol Lock *(zero algorithm code modified, zero new experiments run, M1–M16 results preserved intact)*
- **Transition Purpose:** Move directly from phenomenon validation (`M1–M16`) into literature-grounded comparative implementation and evaluation (`M18+`) of **Vanilla Backpropagation**, **ReDo-style Dormant Neuron Recycling**, **Continual Backpropagation (CBP)**, and **Our Proposed Utility + Redundancy-Proxy Recycling Strategy**.

---

## 1. Transition Summary & Project Infrastructure Audit (`M1–M16`)

### What M1–M16 Established *(Source-Grounded & Conservatively Scoped)*
1. **Verified Reference & Research Engine (`src/`, `research/`):**
   - `BaselineMLP(784 -> 256 -> 10)` (`ReLU`, `CrossEntropyLoss`) in [`research/models/mlp.py`](../../research/models/mlp.py).
   - Zero-copy `10`-task `PermutedMNIST` + distinct `probe_task` generators ([`permuted_mnist.py`](../../research/datasets/permuted_mnist.py)) and `LabelPermutedMNIST` ([`label_permuted_mnist.py`](../../research/datasets/label_permuted_mnist.py)).
   - Sequential training & forgetting metrics (`run_sequential_experiment`, `accuracy_matrix`, `ForgettingSummary`) in [`continual.py`](../../research/training/continual.py), supporting `SGD` & `Adam` via [`baseline.py`](../../research/training/baseline.py).
   - Isolated plasticity probing (`run_plasticity_probe_experiment`, `train_probe_condition`) with CPU/Python/NumPy/MPS/CUDA RNG save/restore in [`plasticity_probe.py`](../../research/training/plasticity_probe.py).
   - Multi-metric plasticity & statistical suite (`evaluate_sub_epoch_probe`, `compute_curve_metrics`, `compare_probe_curves`, `run_confirmatory_paired_analysis` with paired Student-$t$, Cohen's $d_z$, exact $2^n$ sign-flip test, bootstrap sensitivity CIs) in [`plasticity_metrics.py`](../../research/analysis/plasticity_metrics.py).
   - Read-only hidden neuron & parameter diagnostics (`fc1`/`fc2` L2 norms, biases, multi-threshold operational dormancy, centered spectral effective rank, pairwise cosine & Pearson matrices) in [`neuron_diagnostics.py`](../../research/analysis/neuron_diagnostics.py) and [`src/neuron_analysis.py`](../../src/neuron_analysis.py).
   - Audited slice-level parameter & Adam moment resetting (`reset_hidden_neurons`, `reset_adam_optimizer_state_for_neurons`, SHA-256 slice audits) in [`neuron_recycling.py`](../../research/training/neuron_recycling.py).
   - Resumable multi-probe validation harness & reproducible plotting in [`milestone_16.py`](../../experiments/milestone_16.py).
2. **Confirmed Benchmark Phenomenon (`M13`, `M14`, `M16`):**
   - Under `5`-task `SGD(lr=0.05)` (`M9–M12`), experienced networks adapted slightly *faster* than fresh networks. Switching to `10`-task Permuted MNIST + `Adam(lr=0.001)` (`M13–M14`, `n=5` replicates) established reproducible negative adaptation gaps at `H9` (`-2.788 ± 0.399 pp` Epoch 1, `-1.000 ± 0.243 pp` Epoch 5) alongside `fc1` norm inflation (`1.58 -> 4.87`), negative `fc1.bias` drift (`-0.251`), Task-9 dormancy (`24.2%`), and unseen-probe effective-rank collapse (`36.25 -> 6.22`), contrasting cleanly with positive matched `SGD(lr=0.05)` controls (`+1.606 ± 0.279 pp`).
   - **M16 (`5 × 5 × 3` crossed probe battery)** classified the deficit as **Outcome A — Robust operational deficit** within this exact regime: across `5` brand-new independent probes, `H9` 5-probe mean Epoch-1 gap was **`-2.626 ± 0.314 pp`** ($t = -18.68, p = 0.000048$, exact sign-flip $p = 0.0625$), Epoch-5 gap `-0.833 ± 0.172 pp` ($p = 0.00042$), **`25/25` crossed cells negative at `H4` and `H9` (both Ep 1 and Ep 5)**, monotonic progression `H0 -> H4 -> H9`, and `16/25` `H9` runs failing to reach `97%` (`vs. 0/25` fresh).
3. **One-Shot Recycling Pilot (`M15`):**
   - One-shot `10%` (`k = 26/256`) recycling at `H9` yielded modest Ep-1 gains (`similarity = +0.614 pp`, `random = +0.316 pp`), non-significant Ep-5 primary endpoint (`similarity - baseline = +0.208 ± 0.224 pp`, $p = 0.106$), zero final advantage over `random` (`-0.040 pp`), and `0/256` pooled historical dormancy eligibility under a fixed global `<= 1%` threshold — yet showed **`similarity` preserved `+1.962 pp` more post-probe retention than `random`** ($p = 0.022$, `5/5`).

### What Remains Unestablished & Immediate Implementation Gaps
- Whether **continuous online intervention during sequential training** (rather than one-shot `H9` reset on weights-only checkpoints) prevents `Adam`'s adaptation deficit across tasks `0..9`.
- Whether ReDo-style normalized dormancy, CBP-style low-utility replacement, and a joint utility + redundancy strategy perform differently on **both** unseen-probe plasticity **and** historical-task retention.
- **Technical Gaps to Bridge cleanly in `M18` (without unnecessary refactoring):**
  1. `train_one_epoch` in `baseline.py` runs an unbroken mini-batch loop without step-level hooks — `M18` only needs a clean optional step-callback hook (or specialized online sequential trainer reusing `BaselineMLP`, `TaskSequence`, and `reset_adam_optimizer_state_for_neurons`) plus **zeroing `fc2.weight[:, selected]`** as required by both ReDo and CBP.
  2. Live online Adam state reset already exists in [`neuron_recycling.py`](../../research/training/neuron_recycling.py) (`reset_adam_optimizer_state_for_neurons`) and only needs an option for outgoing-zero vs. Kaiming-reinit.

---

## 2. Targeted Literature & Method Audit

*Every primary formula and assumption below separates **Source-Backed Facts**, **Our Architecture Adaptations**, and **Working Hypotheses**.*

### A. Arm A — Vanilla Backpropagation (Control Condition)
- **Protocol:** Standard sequential training of `BaselineMLP(784 -> 256 -> 10)` across Tasks `0..9` (`Adam lr=0.001`, `5` epochs/task, `batch_size=64`) with **no neuron replacement, no parameter reset, and no optimizer-state alteration**.
- **Reuse Status:** Directly reusable via [`continual.py`](../../research/training/continual.py) (`run_sequential_experiment`), preserving exact parity with M14/M16 checkpoints.

### B. Arm B — ReDo-Style Dormant Neuron Recycling
- **Primary Source:** Sokar, G., Agarwal, R., Castro, P. S., & Evci, U. (2023). *The Dormant Neuron Phenomenon in Deep Reinforcement Learning.* ICML 2023 (`arXiv:2302.12902`, `https://arxiv.org/abs/2302.12902`).
- **Source-Backed Specification:**
  1. **Score Metric (Layer-Normalized Activity):** Over an evaluation distribution $\mathcal{D}$, each hidden unit $i$ in layer $\ell$ receives normalized score
     $$s_i^\ell = \frac{\mathbb{E}_{x \sim \mathcal{D}}\!\left[|h_i^\ell(x)|\right]}{\frac{1}{H^\ell} \sum_{k=1}^{H^\ell} \mathbb{E}_{x \sim \mathcal{D}}\!\left[|h_k^\ell(x)|\right]}, \qquad \frac{1}{H^\ell} \sum_{i=1}^{H^\ell} s_i^\ell = 1.$$
     For post-ReLU activations $h_i^\ell(x) \ge 0$, $|h_i^\ell(x)| = h_i^\ell(x)$. *(Crucial distinction from M10/M15: ReDo normalizes activation magnitude by the layer mean rather than using unnormalized binary firing frequency `mean(A > 0) <= 0.01`, which failed in M15 across multi-task pooling!)*
  2. **Dormancy Rule:** Unit $i$ is $\tau$-dormant iff $s_i^\ell \le \tau$. Paper default uses $\tau = 0.025$ (with $\tau = 0.1$ also used in stricter/higher-churn regimes).
  3. **Cadence:** Periodic check every $F$ gradient updates during training (e.g., $F$ updates over replay/recent training batches $\mathcal{D}$).
  4. **Weight & Optimizer Reset:** Reinitialize incoming weights (`fc1.weight[i, :]`) and bias (`fc1.bias[i]`) from original layer init distribution; **set outgoing weights (`fc2.weight[:, i]`) to zero** so current network outputs remain instantaneously unchanged; zero Adam's `exp_avg` & `exp_avg_sq` moment slices for recycled parameters so stale gradient accumulators do not immediately drive revived units back to zero.
- **Explicit Adaptation for Permuted MNIST `BaselineMLP`:**
  - Evaluate $\mathcal{D}$ on a deterministic buffer of `N_win = 512` recent training inputs from the **current/recent training stream** (`train_dataset` only — zero test/probe/future data) in `eval()` + `torch.no_grad()` every **$F = 250$ gradient steps** (~`3.75` checks per 938-step epoch; `187` checks over 50 history epochs).
  - Preregister paper default **$\tau = 0.025$** (or record $\tau = 0.1$ only as a pre-specified pilot sensitivity check, never picked post hoc). Keep exact ReDo outgoing-zero + Adam moment-slice zeroing + preserved per-parameter `step` counter.

### C. Arm C — Continual Backpropagation (CBP)
- **Primary Source:** Dohare, S., Hernandez-Garcia, J. F., Rahman, P., Mahmood, A. R., & Sutton, R. S. (2024). *Loss of plasticity in deep continual learning.* *Nature* 632, 768–774 (`DOI: 10.1038/s41586-024-07711-7`; preprint `arXiv:2306.13812`, `https://arxiv.org/abs/2306.13812`).
- **Source-Backed Specification:**
  1. **Running Mean-Corrected Contribution Utility (`u_i`):** After each mini-batch update, track per-neuron EMA baseline $f_i \leftarrow \eta f_i + (1 - \eta)\bar{h}_i$ ($\eta = 0.99$) so bias-constant neurons do not earn spurious high utility, and update running contribution utility using mean-corrected activation magnitude times outgoing L1 weight magnitude (optionally normalized by incoming weight magnitude in overall adaptation utility; we track explicit contribution utility faithfully):
     $$u_i \leftarrow \eta u_i + (1 - \eta) \, |\bar{h}_i - f_i| \sum_{k=1}^{n_{\text{out}}} |w^{(2)}_{k, i}|,$$
     using step/age bias correction $\hat{u}_i = u_i / (1 - \eta^{a_i})$ (`eta=0.99`, `a_i` incremented every mini-batch update).
  2. **Age & Maturity Threshold (`m`):** Newly initialized/reset units start at age $a_i = 0$ and cannot be replaced until $a_i \ge m$ (preventing premature recycling before utility estimates stabilize).
  3. **Fractional Replacement Rate (`rho`):** Every gradient step increments a fractional replacement accumulator by $\rho \cdot |\{i : a_i \ge m\}|$ ($\rho \in [10^{-5}, 10^{-3}]$). Whenever the accumulator reaches $\ge 1.0$, select the mature neuron with lowest bias-corrected utility $\hat{u}_i$ and decrement the accumulator by `1.0`.
  4. **Weight, Tracker & Optimizer Reset:** Reinitialize `fc1.weight[i, :]` (`nn.Linear` Kaiming uniform) and `fc1.bias[i]` (`0` or Kaiming bias — explicitly `0.0` or Kaiming uniform documented pre-run; we use `0.0` bias / Kaiming incoming consistent with Dohare et al. + `BaselineMLP`), **set outgoing weights `fc2.weight[:, i] = 0.0`**, reset age $a_i = 0$, $f_i = 0$, $u_i = 0$, and clear Adam `exp_avg`/`exp_avg_sq` moment slices for `[i, :]`, `[i]`, `[:, i]`.
- **Explicit Adaptation for Permuted MNIST Mini-Batch `Adam`:**
  - Track $\bar{h}_i$ per mini-batch (`batch_size = 64`) cleanly inside the update loop (`with torch.no_grad()` on post-ReLU `h`), use maturity $m = 500$ gradient steps (~`0.53` epochs of `60k/64 = 938` steps), and preregister $\rho = 10^{-4}$ (`~46,900 × 256 × 1e-4 ≈ 1,200` total unit replacements over 10 tasks if mature units stay available — i.e., ~`4.7` full-layer turnovers or ~`120` replacements/task, `~6–7` units per `250`-step block).

### D. Arm D — Our Proposed Method: Utility + Redundancy-Proxy Recycling
- **Targeted Literature Overlap Check:**
  - *Existing work:* **ReDo** (`Sokar et al. 2023`) uses normalized activation magnitude alone; **CBP** (`Dohare et al. 2024`) uses mean-corrected outgoing-weighted utility alone; **Maintain Your Ranks / Cosine-Graph Pruning / Load-Balancing Neurons** (`arXiv:24–26`, `OpenReview`) apply pairwise cosine similarity or eigenvector centrality to *prune/cluster* redundant feature maps or equalize firing rates, typically for compression or RL rank control rather than combining **CBP-style per-unit utility** with **pairwise correlation** inside fixed-width continual-learning recycling.
  - **Honest Assessment of Overlap & Limits of Novelty:** Combining a utility score and a similarity score is an incremental composite heuristic, **not** a fundamentally new paradigm, and **high activation correlation does not prove functional redundancy** (two co-varying units could carry orthogonal `fc2` readout vectors or jointly reinforce a critical direction).
  - **Minimal Meaningful Research Adjustment:** Rather than claiming "redundancy discovery," explicitly frame Arm D as **testing whether prioritizing replacement of low-utility units that are ALSO statistically co-linear with other hidden units reduces historical task forgetting / stabilizes capacity better than pure low-utility CBP at the identical replacement budget $\rho$**.

---

## 3. Exact Provisional Definition of Arm D (`Utility + Redundancy`)

1. **Utility Component (`\hat{u}_i`):** Identical to CBP (`u_i` EMA with $\eta = 0.99$ of $|\bar{h}_i - f_i| \sum_k |w^{(2)}_{k,i}|$, age $a_i$, maturity $m = 500$ updates, bias-corrected $\hat{u}_i$).
2. **Redundancy-Proxy Component (`R_i`):** Every $F = 250$ steps, evaluate `eval()`/`torch.no_grad()` activations $A \in \mathbb{R}^{512 \times 256}$ on the same `N_win = 512` recent training-stream samples (`train_dataset` only; **never** test, probe, or future data). Compute pairwise Pearson correlation matrix $C = \text{corr}(A)$ ([`compute_pearson_correlation_matrix`](../../src/neuron_analysis.py)).
   - *Constant / NaN Policy:* Zero-variance columns (`std == 0`) yield `NaN` rows and receive $R_i = 0$ *(never fabricated correlation)* while naturally obtaining minimal $\hat{u}_i = 0$ so genuinely dead units remain eligible through the utility term. For active units, $R_i = \text{mean}(\text{top-}5\text{ finite } |C_{i, j}|, j \ne i) \in [0, 1]$.
3. **Composite Selection Score (`P_i`, Higher = Replace First):** Normalize $\hat{u}_i$ and $R_i$ across all **mature** neurons ($a_i \ge m$) into rank-percentiles $\tilde{u}_i, \tilde{R}_i \in [0, 1]$ (`0` = lowest utility/correlation, `1` = highest), and rank descending by:
   $$P_i = \alpha \,(1 - \tilde{u}_i) + (1 - \alpha)\,\tilde{R}_i, \qquad \text{with preregistered provisional } \alpha = 0.5$$
   *(Tie-break deterministically by lower raw $\hat{u}_i$, then smaller neuron index `i`.)*
4. **Matched Budget, Cadence & Reset Mechanics:**
   - Checked every **$F = 250$ gradient updates** (same periodic window as Arm B ReDo).
   - **Matched Replacement Budget:** Uses the **same effective replacement rate $\rho = 10^{-4}$** over the elapsed `F = 250` steps: `acc += 250 * rho * |mature|`; replace `floor(acc)` top-$P_i$ mature units (`acc -= n_rep`) — matching CBP's total replacement churn (`~1,200` events over 10 tasks) while cleanly separating utility-only vs. utility+similarity selection!
   - **Identical Safe Reset:** Incoming `fc1.weight[i, :]` (`nn.Linear` Kaiming uniform), `fc1.bias[i] = 0.0`, **outgoing `fc2.weight[:, i] = 0.0`**, reset `(a_i, f_i, u_i) = (0, 0, 0)`, and clear Adam `exp_avg`/`exp_avg_sq` moment slices for `[i, :]`, `[i]`, `[:, i]` while preserving surviving neurons' moments and per-parameter `step`.
5. **Safeguards & Cost:** Zero probe/test/future labels ever touch selection; per-250-step cost adds only one `512`-sample no-grad forward pass + `256 x 256` Gram matrix (~`5–10 ms` per check = `< 2s` overhead across all 50 history epochs!).

---

## 4. Comparative Experimental Protocol (4 Arms)

| Arm | Method | Selection Rule | Replacement Budget & Cadence | Reset Target |
|---|---|---|---|---|
| **A** | **Vanilla Backprop** | None (`control`) | `0` replacements | None |
| **B** | **ReDo-Style** | Normalized magnitude $s_i \le \tau$ ($\tau = 0.025$) | Emergent all $\tau$-dormant every `250` steps | `fc1` Kaiming, `fc1.b=0`, `fc2=0`, Adam slices |
| **C** | **Continual Backprop (CBP)** | Lowest mature bias-corrected $\hat{u}_i$ ($m=500$) | Rate $\rho = 10^{-4}$ per update | `fc1` Kaiming, `fc1.b=0`, `fc2=0`, Adam slices |
| **D** | **Proposed (Utility + Redundancy)** | Highest mature $P_i = 0.5(1-\tilde{u}_i) + 0.5\tilde{R}_i$ ($m=500$) | Matched $\rho = 10^{-4}$ batched every `250` steps | `fc1` Kaiming, `fc1.b=0`, `fc2=0`, Adam slices |

### Shared Experimental Conditions
- **Benchmark Choice & Justification:** **`10`-task Permuted MNIST + `Adam(lr=0.001)` (`BaselineMLP 784->256->10`, `batch_size=64`, `test_batch_size=256`, `5` epochs/task)** — chosen directly over ad-hoc alternatives because `M14` and `M16` rigorously established its reproducible, probe-general operational deficit (`-2.626 pp` at `H9` Ep1 across `25/25` crossed cells), enabling immediate comparative evaluation without an extra calibration delay.
- **Evaluation & Multi-Probe Schedule:**
  - History evaluation after every task `0..9` (`10 × 10` `accuracy_matrix`, `ForgettingSummary`, current/prior retention).
  - Unseen probe evaluation at **`H0, H4, H9`** across a fixed **`3`-probe independent battery** per replicate (`5` probe epochs + Epoch-1 sub-epoch checkpoints `0, 25, 50, 100, 200, 400, 938`, paired fresh `BaselineMLP` + fresh `Adam` reference per `(replicate, probe)` block matching M16). *(Using `3` independent probes cuts probe overhead 40% vs. `5` probes while still preventing single-probe anomalies.)*
- **Required Logged Metrics (Clearly Separated):**
  - *Plasticity (vs. Fresh Reference):* `ep1_gap_pp`, `post_start_mean_gap_pp`, `auc_gap_pp`, `final_gap_pp` (Ep 5), `final_loss_gap`, Epoch-`0..5` + sub-epoch trajectories, `epochs_to_0.97`.
  - *Retention & Historical Performance (Never Conflated with LoP):* Sequential `seen_tasks_mean_accuracy`, prior forgetting $F_i$, Task-9 accuracy.
  - *Internal Health & Cost:* Dormancy (`s_i <= tau` and `rate <= 0.01`), `u_i` & `R_i` distributions, `replacement_count`, `fc1`/`fc2` weight norms, effective rank, wall-clock overhead, and peak RSS (`MB`).

---

## 5. Statistical & Experimental Integrity Plan

- **Strict Two-Stage Separation (No Post-Hoc Selection):**
  - **Pilot (`M19`, `n = 2` seeds):** Bug checking, runtime profiling, sanity-checking replacement counts (`0` pathologies like 100% turnover or zero turnover), and fixing `alpha = 0.5, tau = 0.025, rho = 1e-4, m = 500` **prior** to confirmatory launch. Pilot seeds are excluded cleanly from confirmatory inference.
  - **Confirmatory (`M20`, `n = 5` new independent replicates):** Shares identical 7-source decoupled seed tuples across all `4` paired arms.
- **Primary & Secondary Inference (`n = 5` History Replicates):**
  - **Primary Endpoint (`n = 5`):** `H9` `3`-probe mean **`Epoch-1` probe accuracy gap (`exp - fresh`, `pp`)** comparing **Arm D (Proposed) vs. Arm A (Vanilla)** and **Arm D vs. Arm C (CBP)** *(with historical `H9 seen_tasks_mean_accuracy` as pre-specified key retention check so any plasticity gain that destroys retention is flagged honestly)*.
  - Report individual `5` replicate values, mean, SD, median/IQR, paired Student-$t$ ($df = 4$, `95% CI`, exact $2^5 = 32$ sign-flip test acknowledging its `0.0625` resolution floor), Cohen's $d_z$, and `10k` bootstrap sensitivity CI. Zero post-hoc hyperparameter tuning or replicate exclusions allowed; any crashed/incomplete run is preserved in `failed_runs.json`.

---

## 6. Time-Constrained Execution Roadmap (`M18–M21`)

1. **Step 1 — Implementation (`M18`, Essential):** Add optional outgoing-zero weight reset & clean online trainer module supporting Arms A/B/C/D (`ReDo`, `CBP`, `Utility+Redundancy`) + exhaustive offline unit tests (ReDo normalized formula, CBP age/maturity/EMA/accumulator math, Adam slice resets, data isolation, zero test/probe leakage).
2. **Step 2 — Small Pilot & Sanity Verification (`M19`, Essential):** Run `n = 2` seeds across all `4` arms (~`20–25 min` on `mps`), verify replacement counts, runtime/memory overhead, and absence of training instability before freezing confirmatory settings.
3. **Step 3 — Confirmatory 4-Arm Comparison (`M20`, Essential):** Execute phased `--phase armA|armB|armC|armD --resume` across `n = 5` independent replicates (~`55 min/arm` on `mps`, ~`3.7h` total resumable cleanly) + multi-probe evaluation & figures.
4. **Step 4 — Analysis & Decision (`M21`, Essential):** Evaluate plasticity + retention trade-off across all 4 arms neutrally. *Defer deeper mechanistic studies (e.g., $\alpha$-sweeps, Rank/Hessian audits, or L2/Shrink-and-Perturb ablations) unless confirmatory evidence warrants follow-up.*

---

## 7. Unresolved Scientific Questions

1. Does continuous between-task recycling (`CBP` / `ReDo` / `Proposed`) eliminate M16's `fc1` norm explosion (`4.87`) and Epoch-0 probe loss shock (`14.72`) where one-shot `10%` `H9` recycling (`M15`) did not?
2. Under `ReDo` ($\tau = 0.025$), how many neurons actually qualify during online Permuted MNIST vs. `rho = 1e-4` in CBP — and do any arms suffer catastrophic forgetting on earlier tasks (`T0..T4`)?
3. Does weighting similarity proxy $R_i$ into replacement (`Arm D`) meaningfully reduce historical forgetting relative to `CBP` (`Arm C`) without sacrificing Epoch-1 probe plasticity recovery?
