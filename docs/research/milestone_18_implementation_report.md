# Milestone 18 — Implementation Report: Four Online Neuron-Recycling Intervention Arms

**Milestone Type:** Implementation, Integration, and Verification Only (No Pilot or Confirmatory MNIST Experiments Run)
**Parent Protocol:** [`milestone_17_transition_and_protocol.md`](milestone_17_transition_and_protocol.md)
**Target Architecture:** `BaselineMLP(784 -> 256 -> 10)` (`fc1` hidden ReLU layer + `fc2` linear classifier)

---

## 1. Scope & Research Compliance

Milestone 18 implements, integrates, and offline-verifies the four locked comparative online continual-learning intervention arms specified in Milestone 17:

1. **Arm A (`vanilla`)** — Standard sequential backpropagation control with zero hidden-unit replacements.
2. **Arm B (`redo`)** — ReDo-style layer-mean normalized activation magnitude recycling (Sokar et al., ICML 2023; `arXiv:2302.12902`).
3. **Arm C (`cbp`)** — Continual Backpropagation with running mean-corrected contribution utility, age/maturity protection, and fractional replacement accumulator (Dohare et al., *Nature* 2024; `arXiv:2306.13812`).
4. **Arm D (`utility_redundancy`)** — Proposed mature-unit composite priority combining CBP utility and historical-window top-5 `|Pearson r|` correlation proxy.

In strict compliance with Milestone 18 constraints:
- **Zero full MNIST pilot (`M19`) or confirmatory (`M20`) runs** were launched.
- **Zero M1–M17 historical reports, raw results bundles, or source checkpoints** were modified.

---

## 2. Architecture & Minimal Reuse Strategy

Rather than building a generic layer-graph framework, M18 targets `BaselineMLP(784 -> 256 -> 10)` with hidden ReLU layer `fc1` (`256` units) and linear output head `fc2` (`10` outputs), reusing existing repository infrastructure:

- **Reused Directly:**
  - `BaselineMLP` (`research/models/mlp.py`)
  - Task, dataset, and permutation utilities (`research/datasets/tasks.py`, `mnist.py`, `permuted_mnist.py`)
  - Baseline optimizer & checkpoint helpers (`research/training/baseline.py`)
  - Sequential data/evaluation/forgetting structures (`StageSummary`, `SequentialExperimentResult`, `compute_forgetting_metrics`, `save_stage_checkpoint` in `research/training/continual.py`)
  - Plasticity probing and paired curve/seed inference (`research/training/plasticity_probe.py`, `research/analysis/plasticity_metrics.py`)
  - Pairwise correlation matrix helper (`compute_pearson_correlation_matrix` in `src/neuron_analysis.py`)
  - Prior M9–M15 seed plan helpers (`derive_replicate_seed_plan` in `experiments/milestone_14.py` and `derive_m15_seed_tuple` in `experiments/milestone_15.py`), extended cleanly inside `experiments/milestone_18.py` (`collect_prior_hashes_and_seeds`) with M16 seed/hash reservation and zero `matplotlib` import dependency so `.venv` runs cleanly using `requirements.txt` only.
- **Minimally Extended:**
  - [`research/training/neuron_recycling.py`](../../research/training/neuron_recycling.py): Added optional `init_mode` (`"linear_default"` preserving M15 backward compatibility vs. `"kaiming_relu"` for M17/M18), `zero_bias`, and `zero_outgoing` to `reset_hidden_neurons`, alongside pre-existing `reset_adam_optimizer_state_for_neurons`.
- **Newly Added:**
  - [`research/training/online_interventions.py`](../../research/training/online_interventions.py): Core 4-arm engine (`OnlineInterventionConfig`, `OnlineInterventionEngine`), helper scoring primitives, and resumable sequential trainer (`run_online_intervention_experiment`).
  - [`experiments/milestone_18.py`](../../experiments/milestone_18.py): M19/M20-ready comparative experiment driver (`derive_comparative_seed_and_probe_plan`, `run_arm_replicate`, `compute_comparative_bundle_statistics`, CLI).
  - [`tests/test_online_interventions_m18.py`](../../tests/test_online_interventions_m18.py): Comprehensive offline verification suite (`7` tests covering unit math, isolation, exact resume, and end-to-end 4-arm execution).

---

## 3. Exact Mathematical & Algorithmic Specifications

### 3.1 Common Intervention Geometry (`BaselineMLP`)

For every recycled hidden neuron index `i` in `fc1`:
1. **Incoming weights:** `fc1.weight[i, :]` reinitialized using He/Kaiming uniform scaling for ReLU (`kaiming_uniform_(a=0.0, nonlinearity="relu")`, bound $\sqrt{6 / \text{input\_dim}}$, exact gain $\sqrt{2}$).
2. **Hidden bias:** `fc1.bias[i] = 0.0` (`zero_bias=True`).
3. **Outgoing weights:** `fc2.weight[:, i] = 0.0` (`zero_outgoing=True`) so replacing units produces zero instantaneous output perturbation on existing forward passes while allowing gradients to revive incoming features immediately.
4. **Adam optimizer state (`reset_adam_optimizer_state_for_neurons`):** Zeros only `exp_avg[i, :]` / `exp_avg_sq[i, :]` (`fc1.weight`), `exp_avg[i]` / `exp_avg_sq[i]` (`fc1.bias`), and `exp_avg[:, i]` / `exp_avg_sq[:, i]` (`fc2.weight`).
   - *Design choice on Adam scalar `step`:* PyTorch `torch.optim.Adam` tracks one scalar `step` tensor per Parameter rather than per neuron. Resetting Parameter `step` globally would corrupt bias correction (`1 - beta1^t`, `1 - beta2^t`) for all surviving units, so `step` is preserved on surviving slices while moment tensors on recycled slices start cleanly at zero.

### 3.2 Arm A — `vanilla`

- Identical hyperparameter configuration (`Adam(lr=0.001)`, batch size `64`, `5` epochs/task, deterministic task shuffling).
- Every update interval performs zero replacements (`num_recycled=0`) while still recording `interval_accounting.csv` rows identically for balanced cross-arm comparisons.

### 3.3 Arm B — `redo` (Sokar et al., ICML 2023)

Adapted strictly to `BaselineMLP`:
- Maintains an online circular rolling buffer (`_RollingTrainingWindow`, capacity `N_win = 512`) populated strictly from historical training batches seen during training (`Batch` inputs added right after minibatch sampling).
- Every `F = 250` training steps (`eval_frequency=250`), runs a read-only `torch.no_grad()` evaluation pass over the rolling training window (`window_size=512` inputs, or fewer before buffer warmup).
- Computes per-neuron mean absolute hidden ReLU activation magnitude $a_i = \mathbb{E}[|h_i(x)|]$ (equal to $\mathbb{E}[h_i(x)]$ for ReLU) and layer mean $\bar{a} = \frac{1}{H}\sum_{j=1}^H a_j$.
- Normalized dormancy score:
  $$s_i = \begin{cases} a_i / \bar{a}, & \bar{a} > 10^{-12} \\ 1.0, & \text{otherwise (safe non-degenerate fallback preventing spurious mass reset)} \end{cases}$$
- Selects every hidden unit satisfying $s_i \le \tau$ (`redo_tau = 0.025`, deterministic ascending index order).
- **Deviation from M15 legacy dormancy:** Unlike M15's frequency-based `P(h_i(x) > 0) <= 0.01`, M18 `redo` strictly uses Sokar et al.'s layer-mean normalized magnitude ratio $a_i / \bar{a} \le 0.025$. Both functions remain cleanly separated (`neuron_diagnostics.py` unchanged for M15 compatibility vs. `compute_redo_normalized_scores` in `online_interventions.py`).

### 3.4 Arm C — `cbp` (Dohare et al., *Nature* 2024)

Adapted cleanly for Adam-trained `BaselineMLP`:
- Per-neuron state buffers: age $a_i \in \mathbb{N}$ (incremented `+1` after every optimizer step), running EMA activation mean $\bar{f}_i$, running EMA contribution utility $u_i$, and fractional replacement accumulator `fractional_accumulator`.
- At every training step (using post-forward training batch hidden activations $h_{b,i}$ without touching test/probe data):
  1. Batch mean activation $f_{\text{batch}, i} = \text{mean}_b(h_{b,i})$ and mean outgoing $L_1$ magnitude $\|w_{\text{out}, i}\|_1 = \sum_{c} |W_{\text{out}}[c, i]|$.
  2. Instantaneous mean-corrected contribution magnitude:
     $$z_i = \text{mean}_b\left|h_{b,i} - \bar{f}_{\text{batch-corrected}, i}\right| \cdot \|w_{\text{out}, i}\|_1$$
     (where bias-corrected running mean is computed using current age bias factor $1 - \eta^{a_i}$ prior to updating $\bar{f}_i$).
  3. EMA updates with $\eta = 0.99$ (`ema_decay=0.99`):
     $$\bar{f}_i \leftarrow \eta \bar{f}_i + (1-\eta) f_{\text{batch}, i}, \qquad u_i \leftarrow \eta u_i + (1-\eta) z_i$$
     yielding bias-corrected utility $\hat{u}_i = u_i / (1 - \eta^{a_i})$ at evaluation time.
- Budget accumulation at every step: $\text{acc} \leftarrow \text{acc} + \rho H_{\text{eligible}}$ (`replacement_rate = 1e-4`), where mature units require $a_i > m$ (`maturity_threshold = 500`, strictly matching Dohare et al.'s strict inequality / protected warmup window).
- On interval boundaries (`step % 250 == 0`), up to $k = \min(\lfloor\text{acc}\rfloor, |\text{eligible}|)$ lowest-utility mature neurons are recycled (decrementing `acc` by $k$), resetting replaced neurons' age $a_i = 0$, $\bar{f}_i = 0$, $u_i = 0$, and clearing outgoing weights & Adam slice state.
- **Note on exact per-step vs. interval budget:** Accumulating $\rho |\text{eligible}|$ every gradient step and executing at `F = 250` preserves exact equivalence with Dohare et al.'s expected cumulative replacement budget (`256 * 1e-4 * 9380 ≈ 240` slots over `~9,380` total 10-task steps once mature) while keeping evaluation intervals synchronized across `ReDo`, `CBP`, and `Utility + Redundancy`.

### 3.5 Arm D — `utility_redundancy` (Proposed Composite Proxy)

Shares Arm C's exact utility tracker ($\eta = 0.99$), maturity guard (`m = 500`), and replacement budget accumulator ($\rho = 10^{-4}$), isolating selection quality as the sole difference against `CBP`:
- Every `F = 250` steps with positive mature replacement budget (`k >= 1`), runs a `no_grad()` pass on the historical `_RollingTrainingWindow` (`N_win = 512` recent training inputs) and calls `compute_pearson_correlation_matrix`.
- Off-diagonal self-correlations are masked; rows belonging to constant/zero-variance units (`NaN` rows in Pearson matrix) explicitly receive redundancy score $R_i = 0.0$ (never dropped or NaN-propagated, cleanly separating dead units from redundant active units).
- For every non-constant neuron $i$, $R_i$ equals the mean of its top-`k` (`top_k_correlations = 5`) finite off-diagonal $|r_{ij}|$ values across hidden peers.
- Across mature candidates $i \in \mathcal{M}$:
  - Rank-percentiles $\tilde{u}_i \in [0, 1]$ (ascending $\hat{u}_i$, mid-rank ties) and $\tilde{R}_i \in [0, 1]$ (ascending $R_i$, mid-rank ties) are normalized to $[0, 1]$ (`rank_percentiles_01`).
  - Composite priority score (`alpha = 0.5`):
    $$P_i = \alpha (1 - \tilde{u}_i) + (1 - \alpha)\tilde{R}_i$$
  - Highest-$P_i$ mature units are recycled, with deterministic tie-breaking by lowest `( -P_i, u_hat_i, -R_i, neuron_index )`.

---

## 4. Logging, Accounting, Checkpointing, and Resume Persistence

Each run under `run_online_intervention_experiment` writes complete, auditable outputs:
- `raw_metrics.json`, `summary.json`, `accuracy_matrix.csv` (matching standard `continual.py` contract plus `intervention_config` & `intervention_accounting`).
- `intervention_events.csv` — Per-event log (`experiment_id`, `arm`, `stage_index`, `task_id`, `global_step`, `epoch_in_stage`, `batch_in_epoch`, `num_mature`, `num_eligible`, `budget_before`, `k_selected`, `selected_indices`, `selected_scores`, `mean_selected_utility`, `mean_selected_redundancy`, `redo_mean_layer_act`, `fraction_recycled_cumul`).
- `interval_accounting.csv` — Logged at **every** `eval_frequency = 250` checkpoint (including zero-replacement intervals and pre-maturity steps) so silent zero-replacement regimes cannot go undetected.
- **Stage Checkpoints & Exact Resume (`intervention_resume_state.pt`):** Saved atomically (`*.tmp -> replace`) after every task stage containing:
  - `model_state_dict`, `optimizer_state_dict`, full `engine_state` (ages, running mean activations, running utilities, rolling buffer tensor + write pointer + count, fractional accumulator, replacement counts, accumulated event/interval logs), completed `stages`, `accuracy_matrix`, `loss_matrix`, `next_stage_index`, and complete Python/NumPy/PyTorch CPU/CUDA/MPS `rng_states`.
  - Early-stop testing support via `stop_after_stage` ensures exact bit-for-bit resume identity (verified directly in unit tests).

---

## 5. Experiment Runner & Seed Isolation (`experiments/milestone_18.py`)

`experiments/milestone_18.py` prepares M19 (`--cohort pilot --num-replicates 2`) and M20 (`--cohort confirmatory --num-replicates 5`) without requiring edits to algorithm code:
- **Disjoint Seed Masters:** `M18_PILOT_MASTER_SEED = 19_000`, `M18_CONFIRMATORY_MASTER_SEED = 20_000`.
- **Collision Guarding:** `derive_comparative_seed_and_probe_plan` collects all prior M9–M16 permutation hashes and RNG seeds via `collect_prior_hashes_and_seeds` and deterministically samples distinct replicate history seeds, intervention reset seeds, and `3` independent unseen Permuted MNIST probe specs (`probe_0..probe_2`, each paired across `vanilla`, `redo`, `cbp`, and `utility_redundancy` replicates).
- **Per-Arm / Per-Replicate Resumability:** `--arm`, `--cohort`, `--num-replicates`, `--num-probes`, `--bundle-dir`, `--resume`, `--skip-probes`, and `--device`, writing incremental `blocks/<arm>_rep<k>.json`, `runtime_log.csv`, `manifest.json`, and paired `statistical_analysis.json`.

---

## 6. Offline Verification Summary (`tests/test_online_interventions_m18.py`)

All `7` new M18 tests in `tests/test_online_interventions_m18.py` and the full repository offline suite were executed after final code edits with **0 failures and 0 errors**:

| Test Method (`TestOnlineInterventionsM18`) | Verified Contract |
| :--- | :--- |
| `test_zero_outgoing_kaiming_relu_and_adam_slice_reset` | `kaiming_relu` scale/bounds, `fc1.bias=0`, `fc2.weight[:, sel]=0`, output invariance on zero outgoing slices, surviving parameter immutability, exact Adam `exp_avg`/`exp_avg_sq` slice clears preserving `step` & surviving moments, empty `selected=()` safety |
| `test_redo_normalized_magnitude_vs_frequency_and_zero_denom` | Exact match to magnitude ratio $a_i/\bar{a} \le \tau$, separation from pure firing frequency, all-zero fallback $s_i = 1.0$ |
| `test_cbp_exact_ema_bias_correction_maturity_and_accumulator` | Closed-form verification of CBP $\bar{f}_i$, $u_i$, $(1-\eta^{a_i})$ bias correction, strict `age > m` maturity threshold, fractional accumulator carry-over |
| `test_utility_redundancy_correlation_percentiles_ties_and_budget` | Top-`k` `|Pearson r|` proxy computation, constant `NaN` row `R_i=0` handling, $[0,1]$ rank-percentiles, deterministic tie-breaking, identical budget to `cbp` |
| `test_arm_a_vanilla_parity_and_test_data_isolation` | Bit-exact parity between `vanilla` and legacy `run_sequential_experiment`; invariance under `NaN`-poisoned unseen test tensors proving zero test leakage |
| `test_checkpoint_save_and_exact_resume_bit_identical` | Stop after stage `0` -> resume through stage `1` produces bit-identical weights, Adam moments, engine state, matrices, and logs vs. uninterrupted run |
| `test_synthetic_four_arm_integration_and_seed_isolation` | End-to-end 4-arm synthetic runner integration + `pilot`/`confirmatory` disjoint seed/hash verification |

Full repository offline test execution (`python3 -m unittest discover -s tests -v`): **`109` tests ran (`107` offline passed, `2` optional live MNIST integration tests skipped unless `RUN_MNIST_INTEGRATION=1`)**.

---

## 7. Known Limitations & M19 Readiness

1. **MPS RNG State Restore:** When running on Apple Silicon `mps`, PyTorch MPS generator state is also saved/restored if `torch.mps` supports `get_rng_state`/`set_rng_state`; otherwise CPU/NumPy/Python states remain deterministically synchronized.
2. **Replacement Budget Calibration Deferred to M19:** Per Milestone 17 & 18 instructions, locked defaults (`tau=0.025`, `F=250`, `N_win=512`, `eta=0.99`, `m=500`, `rho=1e-4`, `alpha=0.5`, `top_k=5`) are implemented untouched; `M19` (`--cohort pilot --num-replicates 2 --resume`) is ready to verify runtime, actual replacement counts, and probe curves cleanly before `M20` confirmatory launch.
