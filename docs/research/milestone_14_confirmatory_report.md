# Milestone 14 — Confirmatory Plasticity Validation & Neuron Correlates Report

- **Confirmatory Bundle ID:** `milestone_14_20261129_confirmatory`
- **Preregistered Protocol Commit & Code Hash:** `feaf9c32204772f5c2486b19ba3d8a186bc8f0d2` (`main`, `working_tree_clean=True` at launch of both Batch 1 and Batch 2)
- **Preregistered Protocol Document:** [`milestone_14_confirmatory_protocol.md`](milestone_14_confirmatory_protocol.md) *(no post-hoc protocol deviations occurred)*
- **Hardware / Environment:** macOS `arm64`, Apple Silicon `mps`, `Python 3.13.12`, `torch 2.11.0`, `torchvision 0.26.0`, `numpy 2.4.4`
- **Validation Scope:** `5` new independent replicates per optimizer condition (`adam` and `sgd`, `10` total runs); M13's exploratory `seed=42` pilot was strictly excluded. Zero failed/incomplete runs occurred, zero seeds were excluded, and zero weight interventions were performed.

---

## 1. Executive Summary *(Confirmatory vs. Exploratory Distinction)*

**Primary Confirmatory Result (`Adam lr=0.001`, Stage `H9`, `n=5` new independent replicates):**
Operational probe adaptation on the unseen Permuted MNIST task dropped reproducibly below independently initialized fresh `Adam` reference networks across **`5/5` replicates**:
- **Primary Endpoint (`H9` paired `exp - fresh` Epoch-1 probe accuracy gap):** **`-2.788 ± 0.399 pp`** (`median = -2.540`, `IQR = 0.630`; replicate values `[-3.29, -2.54, -2.44, -3.15, -2.52] pp`), **Student-$t$ 95% CI `[-3.284, -2.292] pp`** ($t = -15.62, df = 4, p = 0.0001$, Cohen's $d_z = -6.98$), percentile bootstrap 95% CI `[-3.108, -2.492] pp`, leave-one-out mean range `[-2.875, -2.662] pp`, and exact $2^5 = 32$ sign-flip randomization $p = 0.0625$ *(minimum attainable two-sided $p$-value at $n = 5$)*.
- Every secondary probe endpoint at `H9` (`Adam`) corroborated this pattern in `5/5` replicates: `post_start_mean_gap = -1.650 ± 0.181 pp` ($p < 0.0001$), `auc_gap = -1.469 ± 0.681 pp` ($p = 0.0085$), `final_gap` (Ep5) `= -1.000 ± 0.243 pp` ($p = 0.0008$), `final_loss_gap = +0.049 ± 0.007` ($p = 0.0001$), and threshold `0.97` changed from **`2` epochs (`5/5` fresh)** to **`not_reached` within `5` epochs (`5/5` experienced at `H9`)**.
- **Matched `SGD(lr=0.05)` Control (`n=5` on identical replicate seeds):** Every replicate showed the opposite direction (`5/5` positive at `H9`): `ep1_gap = +1.606 ± 0.279 pp` (`95% CI [+1.259, +1.953]`, $t = 12.85, p = 0.0002$), `final_gap = +0.238 ± 0.159 pp`, giving a matched paired `Adam - SGD` difference of **`-4.394 ± 0.335 pp`** at `H9` Epoch 1 (`t = -29.37, p < 0.0001`).

**Exploratory Observational Neuron Correlates:**
Read-only diagnostics on the exact `H0, H4, H9` checkpoints revealed stark longitudinal divergence between `Adam` and `SGD`: under `Adam`, `fc1` L2 weight norms grew `3.08x` (`1.579 -> 3.416 -> 4.868`), hidden biases drifted negative (`-0.009 -> -0.105 -> -0.251`), current-task dormancy (`<= 1%`) rose (`7.81% -> 31.48% -> 24.22%`), while on unseen probe inputs *before* probing, mean ReLU magnitude surged `4.9x` (`0.669 -> 3.297`), off-diagonal cosine similarity rose (`0.325 -> 0.537`), and spectral effective rank collapsed `5.8x` (`36.25 -> 6.22` out of `256`). Under `SGD`, `fc1` norms stayed small (`0.692 -> 1.259`), `current_task` dormancy remained `<= 1.64%`, and unseen-probe effective rank remained high and flat (`64.19 -> 64.95`). Within-stage cross-replicate neuron correlations across only `n=5` replicates were noisy/inconclusive.

---

## 2. M13 Motivation & 3. Protocol & 4. Confirmatory Hypotheses

- **M13 Motivation:** Milestone 13 identified `10`-task Permuted MNIST with `Adam(lr=0.001)` (`candC`) as exhibiting monotonic negative probe gaps across `H0 -> H4 -> H9`, whereas `20`-task `SGD` (`candA`) did not cross below fresh (`+0.03 pp`) and `Label-Permuted MNIST` (`candB`) suffered severe Epoch-0 class anti-alignment (`0.27%`). However, M13 evaluated only `seed=42` (`n=1`).
- **Protocol Executed:** [`milestone_14_confirmatory_protocol.md`](milestone_14_confirmatory_protocol.md) was committed before any execution (commit `feaf9c3`). Hypotheses tested:
  - **$H_1$ (Primary):** Paired `H9 Adam exp - fresh` Epoch-1 accuracy gap `< 0`.
  - **$H_2$ (Stage Progression):** `Adam` Epoch-1 gap becomes increasingly negative (`H9 - H0 < 0`).
  - **$H_3$ (Matched Optimizer Contrast):** `Adam` and `SGD` diverge cleanly (`Adam_gap - SGD_gap < 0` at `H9`) under identical architectures, tasks, and seeds.
  - **$H_4$ (Exploratory Neuron Diagnostics):** Hidden dormancy, weight norms, bias shifts, pairwise similarity, and effective rank differ across stages and optimizers and correlate descriptively with probe adaptation.

---

## 5. Seed Design & 6. Experimental Conditions

Seven randomness sources were isolated per replicate `r in 1..5` using `np.random.SeedSequence([14000, r, tag, salt])` (`experiments/milestone_14.py`, disjoint from prior seeds `{42, 43, 44, 10042, 20042}`):
1. `history_model_init_seed`, 2. `history_perm_seed`, 3. `history_data_order_seed`, 4. `probe_perm_seed`, 5. `probe_shuffle_seed != probe_perm_seed`, 6. `fresh_init_seed`, 7. fresh probe optimizer state per probe arm (`Adam` or `SGD`).
Both `adam` (`lr=0.001`) and `sgd` (`lr=0.05`) shared the identical `5` replicate seed tuples (`BaselineMLP 784->256->10`, `batch_size=64`, `test_batch_size=256`, `10` tasks × `5` epochs history, `5` epochs probe at `H0, H4, H9`, `device=mps`).

---

## 7. Primary Endpoint & 8. Secondary Endpoints & 9. Statistical Analysis

| Group / Stage | Metric | Exp Mean ± SD | Fresh Mean ± SD | Paired Diff Mean ± SD (`95% CI`) | Median (`IQR`) | $d_z$ | $t$ ($df=4$) / $p$ | Exact Sign-Flip $p$ | Boot `95% CI` (`10k`) | Neg/Pos |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`adam H9` *(Primary)*** | **`ep1_gap_pp`** | `93.26 ± 0.44` | `96.04 ± 0.43` | **`-2.788 ± 0.399`** (`[-3.284, -2.292]`) | `-2.54` (`0.63`) | `-6.98` | **`-15.62` / `0.0001`** | `0.0625` | `[-3.108, -2.492]` | **`5/0`** |
| `adam H4` | `ep1_gap_pp` | `94.60 ± 0.21` | `96.04 ± 0.43` | `-1.448 ± 0.550` (`[-2.131, -0.765]`) | `-1.58` (`0.15`) | `-2.63` | `-5.89` / `0.0042` | `0.0625` | `[-1.836, -0.956]` | `5/0` |
| `adam H0` | `ep1_gap_pp` | `96.23 ± 0.43` | `96.04 ± 0.43` | `+0.188 ± 0.458` (`[-0.381, +0.757]`) | `+0.24` (`0.59`) | `+0.41` | `+0.92` / `0.4106` | `0.4375` | `[-0.168, +0.536]` | `2/3` |
| `adam H9` | `auc_gap_pp` | `86.89 ± 0.54` | `88.36 ± 0.25` | `-1.469 ± 0.681` (`[-2.314, -0.623]`) | `-1.42` (`0.69`) | `-2.16` | `-4.82` / `0.0085` | `0.0625` | `[-1.992, -0.919]` | `5/0` |
| `adam H9` | `post_start_mean_gap_pp` | `95.57 ± 0.18` | `97.22 ± 0.09` | `-1.650 ± 0.181` (`[-1.875, -1.425]`) | `-1.70` (`0.33`) | `-9.11` | `-20.37` / `<0.0001` | `0.0625` | `[-1.793, -1.508]` | `5/0` |
| `adam H9` | `final_gap_pp` | `96.70 ± 0.17` | `97.70 ± 0.11` | `-1.000 ± 0.243` (`[-1.302, -0.698]`) | `-0.90` (`0.35`) | `-4.11` | `-9.19` / `0.0008` | `0.0625` | `[-1.198, -0.816]` | `5/0` |
| `adam H9` | `final_loss_gap` | `0.126 ± 0.007` | `0.077 ± 0.006` | `+0.049 ± 0.007` (`[+0.040, +0.057]`) | `+0.048` (`0.010`) | `+7.24` | `+16.19` / `0.0001` | `0.0625` | `[+0.043, +0.054]` | `0/5` |
| **`sgd H9` *(Control)*** | `ep1_gap_pp` | `96.37 ± 0.23` | `94.76 ± 0.19` | **`+1.606 ± 0.279`** (`[+1.259, +1.953]`) | `+1.69` (`0.02`) | `+5.75` | **`+12.85` / `0.0002`** | `0.0625` | `[+1.348, +1.778]` | **`0/5`** |
| `sgd H9` | `auc_gap_pp` | `88.44 ± 0.27` | `87.73 ± 0.25` | `+0.715 ± 0.507` (`[+0.085, +1.344]`) | `+0.96` (`0.58`) | `+1.41` | `+3.15` / `0.0344` | `0.1250` | `[+0.270, +1.079]` | `1/4` |
| `sgd H9` | `post_start_mean_gap_pp` | `97.29 ± 0.10` | `96.58 ± 0.04` | `+0.713 ± 0.139` (`[+0.540, +0.885]`) | `+0.72` (`0.13`) | `+5.13` | `+11.48` / `0.0003` | `0.0625` | `[+0.598, +0.808]` | `0/5` |
| `sgd H9` | `final_gap_pp` | `97.82 ± 0.08` | `97.58 ± 0.11` | `+0.238 ± 0.159` (`[+0.041, +0.435]`) | `+0.26` (`0.28`) | `+1.50` | `+3.35` / `0.0286` | `0.0625` | `[+0.112, +0.364]` | `0/5` |
| `sgd H9` | `final_loss_gap` | `0.071 ± 0.002` | `0.079 ± 0.002` | `-0.008 ± 0.003` (`[-0.011, -0.005]`) | `-0.007` (`0.001`) | `-3.05` | `-6.83` / `0.0024` | `0.0625` | `[-0.010, -0.006]` | `5/0` |

- **Leave-one-out robustness (`adam H9 ep1_gap_pp`):** Mean stays in `[-2.875, -2.662] pp` regardless of which replicate is dropped.
- **Learning-gain caveat (`final - init`):** At `adam H9`, raw `learning_gain_gap_pp = -1.818 ± 6.474 pp` ($p = 0.5641$) has huge variance purely from Epoch-0 baseline fluctuations (`exp_init_acc` `4.71%–15.97%` vs. `fresh` `6.97%–12.06%`), confirming M12's finding that raw gain must never replace `ep1`, `post_start_mean`, or `auc` gaps.
- **Thresholds (`0.95` and `0.97`):**
  - `Adam`: `fresh` hit `0.95` at Epoch `1` (`5/5`) and `0.97` at Epoch `2` (`5/5`). Experienced hit `0.97` in `[2, 2, 2, 2, 3]` at `H0`, slowed to `[3, 4, not_reached, 4, 5]` at `H4`, and was **`not_reached` in all `5/5` replicates at `H9`** (with `0.95` slowing from Epoch `1` to `2`).
  - `SGD`: `fresh` hit `0.97` at `[4, 3, 4, 4, 3]`, while experienced hit `0.97` faster at every stage: `[2, 2, 2, 2, 3]` at `H0`/`H4` and `[2, 2, 2, 3, 3]` at `H9`.

---

## 10. Replicate Results & 11. Complete Learning Curves

Per-replicate metrics from [`replicate_stage_metrics.csv`](file:///Users/yugjain/Desktop/DeepLearning/results/milestone_14_20261129_confirmatory/replicate_stage_metrics.csv):

| Condition & Rep | Seen Mean (`Forgetting`) | `H0` `Ep1` (`Ep5`) Gap | `H4` `Ep1` (`Ep5`) Gap | `H9` `Ep1` (`Ep5`) Gap | `H9` `post_start_mean` Gap | `H9` `Final Loss Gap` |
|---|---:|---:|---:|---:|---:|---:|
| `adam rep1` | `52.57%` (`49.75%`) | `-0.39` (`+0.09`) | `-1.47` (`-0.45`) | `-3.29` (`-1.19`) | `-1.81 pp` | `+0.0533` |
| `adam rep2` | `50.97%` (`51.62%`) | `+0.24` (`+0.08`) | `-1.62` (`-0.44`) | `-2.54` (`-0.90`) | `-1.48 pp` | `+0.0413` |
| `adam rep3` | `54.06%` (`48.10%`) | `+0.76` (`+0.14`) | `-0.54` (`-0.58`) | `-2.44` (`-0.75`) | `-1.70 pp` | `+0.0478` |
| `adam rep4` | `56.90%` (`44.89%`) | `-0.13` (`+0.02`) | `-2.03` (`-0.32`) | `-3.15` (`-1.32`) | `-1.83 pp` | `+0.0572` |
| `adam rep5` | `55.08%` (`47.07%`) | `+0.46` (`+0.05`) | `-1.58` (`-0.37`) | `-2.52` (`-0.84`) | `-1.44 pp` | `+0.0431` |
| `sgd rep1` | `75.19%` (`25.15%`) | `+1.41` (`+0.25`) | `+1.46` (`+0.12`) | `+1.70` (`+0.06`) | `+0.69 pp` | `-0.0070` |
| `sgd rep2` | `73.19%` (`27.32%`) | `+1.50` (`+0.23`) | `+1.59` (`+0.30`) | `+1.68` (`+0.26`) | `+0.83 pp` | `-0.0051` |
| `sgd rep3` | `78.69%` (`21.22%`) | `+1.26` (`+0.20`) | `+1.64` (`+0.27`) | `+1.84` (`+0.41`) | `+0.83 pp` | `-0.0084` |
| `sgd rep4` | `78.43%` (`21.47%`) | `+1.35` (`+0.04`) | `+1.57` (`+0.11`) | `+1.12` (`+0.09`) | `+0.49 pp` | `-0.0073` |
| `sgd rep5` | `79.32%` (`20.50%`) | `+1.35` (`+0.24`) | `+1.68` (`+0.27`) | `+1.69` (`+0.37`) | `+0.72 pp` | `-0.0121` |

### Sub-Epoch Epoch-1 Adaptation Mean ± SD (`sub_epoch_replicates.csv`)

| Arm | `step=0` (`Loss`) | `step=25` | `step=50` | `step=100` | `step=200` | `step=400` | `step=938` (`Loss`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Adam fresh`** | `9.09 ± 2.41%` (`2.33`) | `85.52 ± 0.46%` | `88.26 ± 1.07%` | `90.46 ± 0.81%` | `92.67 ± 0.41%` | `94.66 ± 0.08%` | `96.43 ± 0.22%` (`0.12`) |
| `Adam H0` | `9.91 ± 2.60%` (`5.71`) | `77.38 ± 0.90%` | `85.52 ± 0.41%` | `89.55 ± 0.70%` | `92.29 ± 0.36%` | `94.56 ± 0.27%` | `96.47 ± 0.09%` (`0.12`) |
| `Adam H4` | `9.30 ± 2.03%` (`13.82`) | `67.83 ± 1.37%` | `79.05 ± 0.81%` | `84.99 ± 0.74%` | `89.05 ± 0.53%` | `92.22 ± 0.37%` | `94.76 ± 0.15%` (`0.19`) |
| `Adam H9` | `9.91 ± 4.41%` (`18.34`) | **`62.69 ± 2.61%`** | `74.98 ± 1.13%` | `82.34 ± 0.82%` | `86.68 ± 0.56%` | `90.02 ± 0.62%` | `93.29 ± 0.40%` (`0.27`) |
| **`SGD fresh`** | `9.09 ± 2.41%` (`2.33`) | `81.48 ± 1.19%` | `86.26 ± 0.48%` | `88.83 ± 0.27%` | `90.59 ± 0.32%` | `92.70 ± 0.15%` | `94.87 ± 0.07%` (`0.18`) |
| `SGD H0` | `9.05 ± 2.68%` (`3.04`) | `84.57 ± 0.80%` | `88.93 ± 0.31%` | `91.29 ± 0.30%` | `92.97 ± 0.20%` | `94.81 ± 0.21%` | `96.23 ± 0.18%` (`0.13`) |
| `SGD H4` | `10.46 ± 4.27%` (`5.43`) | `85.00 ± 0.74%` | `89.05 ± 0.55%` | `91.60 ± 0.39%` | `93.67 ± 0.17%` | `95.25 ± 0.21%` | `96.49 ± 0.09%` (`0.11`) |
| `SGD H9` | `9.35 ± 2.90%` (`8.15`) | `85.16 ± 0.65%` | `88.62 ± 0.78%` | `91.25 ± 0.48%` | `93.43 ± 0.33%` | `95.09 ± 0.12%` | `96.53 ± 0.19%` (`0.11`) |

---

## 12. Adam Analysis & 13. SGD Analysis & 14. Adam-versus-SGD Comparison

- **Within-`Adam` Stage Progression ($H_2$ Confirmed):** `ep1_gap_pp` deteriorated monotonically at every step: `H4 - H0 = -1.636 ± 0.420 pp` (`95% CI [-2.157, -1.115]`, $t = -8.71, p = 0.0010$), `H9 - H4 = -1.340 ± 0.482 pp` (`[-1.938, -0.742]`, $t = -6.22, p = 0.0034$), and `H9 - H0 = -2.976 ± 0.155 pp` (`[-3.169, -2.783]`, $t = -42.88, p < 0.0001$). Similarly `post_start_mean_gap` (`H9 - H0 = -1.674 ± 0.230 pp`, $p = 0.0001$), `final_gap` (`H9 - H0 = -1.076 ± 0.218 pp`, $p = 0.0004$), and `final_loss_gap` (`+0.048 ± 0.005`, $p < 0.0001$) degraded systematically across stages. Sequential history retention (`Adam`): `seen_mean = 53.92 ± 2.28%`, prior forgetting `= 48.29 ± 2.56%`.
- **Within-`SGD` Stage Progression:** Rather than degrading, `SGD` experienced checkpoints maintained warm-start positive gaps through `H9` (`H9 - H0 ep1_gap = +0.232 ± 0.297 pp`, $p = 0.1554$; `final_gap H9 - H0 = +0.046 ± 0.150 pp`, $p = 0.5304$). Sequential history retention (`SGD`): `seen_mean = 76.96 ± 2.65%`, prior forgetting `= 23.13 ± 2.96%`.
- **Matched Paired `Adam - SGD` Contrast ($H_3$):**
  - `H0`: `ep1_gap = -1.186 ± 0.507 pp` ($t = -5.23, p = 0.0064$), `final_gap = -0.116 ± 0.072 pp` ($p = 0.0230$) *(even after Task 0, fresh `Adam` matches experienced `Adam` faster in `25` batches than `SGD`, removing `SGD`'s warm-start edge)*.
  - `H4`: `ep1_gap = -3.036 ± 0.534 pp` ($t = -12.70, p = 0.0002$), `post_start_mean_gap = -1.574 ± 0.154 pp` ($p < 0.0001$), `final_gap = -0.646 ± 0.160 pp` ($p = 0.0008$).
  - `H9`: `ep1_gap = -4.394 ± 0.335 pp` (`95% CI [-4.809, -3.979]`, $t = -29.37, p < 0.0001$), `post_start_mean_gap = -2.363 ± 0.152 pp` ($t = -34.78, p < 0.0001$), `auc_gap = -2.183 ± 0.409 pp` ($p = 0.0003$), `final_gap = -1.238 ± 0.103 pp` ($t = -26.80, p < 0.0001$), `final_loss_gap = +0.057 ± 0.007` ($t = 18.72, p < 0.0001$).
  - *(Note: Optimizer contrast alone does not prove `Adam` is the causal mechanism—learning rate scaling, effective update size, and regularization differ between `Adam 1e-3` and `SGD 0.05`.)*

---

## 15. Neuron Diagnostics & 16. Dormancy & 17. Weight Norms & 18. Similarity *(Observational)*

Extracted read-only at `H0, H4, H9` from [`neuron_stage_summary.csv`](file:///Users/yugjain/Desktop/DeepLearning/results/milestone_14_20261129_confirmatory/neuron_stage_summary.csv) (`1,000`-sample deterministic subsets, `sampling_seed=42`, Mean ± SD across `n=5` replicates):

| Group / Context / Stage | `Dorm <= 0 / 0.001 / 0.01 / 0.05 (%)` | Act Rate | Mean Act | `||W1[j]||_2` | `||W2[:,j]||_2` | `Bias b1` | `|Cos|` Mean | `|Pear|` Mean | Eff. Rank (`/256`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Adam` `current_task` `H0`** | `7.3 / 7.3 / 7.8 / 9.6%` | `0.305` | `1.036` | `1.579 ± 0.014` | `0.309` | `-0.009` | `0.196` | `0.139` | `40.51 ± 0.98` |
| `Adam` `current_task` `H4` | `16.8 / 20.5 / 31.5 / 45.1%` | `0.143` | `0.653` | `3.416 ± 0.007` | `0.485` | `-0.105` | `0.090` | `0.078` | `40.29 ± 3.11` |
| `Adam` `current_task` `H9` | `8.6 / 11.6 / 24.2 / 45.1%` | `0.135` | `0.706` | **`4.868 ± 0.035`** | `0.472` | **`-0.251`** | `0.100` | `0.087` | `40.89 ± 1.94` |
| **`Adam` `unseen_probe` `H0`** | `0.0 / 0.0 / 0.0 / 0.5%` | `0.493` | `0.669` | `1.579` | `0.309` | `-0.009` | `0.325` | `0.162` | `36.25 ± 4.98` |
| `Adam` `unseen_probe` `H4` | `0.0 / 0.0 / 0.1 / 0.2%` | `0.492` | `1.733` | `3.416` | `0.485` | `-0.105` | `0.452` | `0.275` | `13.02 ± 1.10` |
| `Adam` `unseen_probe` `H9` | `0.0 / 0.0 / 0.1 / 0.2%` | `0.557` | **`3.297`** | **`4.868`** | `0.472` | **`-0.251`** | **`0.537`** | **`0.338`** | **`6.22 ± 0.80`** |
| **`SGD` `current_task` `H0`** | `0.0 / 0.0 / 0.2 / 0.5%` | `0.515` | `0.671` | `0.692 ± 0.001` | `0.353` | `+0.001` | `0.326` | `0.178` | `29.70 ± 0.54` |
| `SGD` `current_task` `H4` | `0.0 / 0.2 / 0.9 / 3.6%` | `0.362` | `0.475` | `0.992 ± 0.002` | `0.626` | `-0.007` | `0.211` | `0.131` | `37.97 ± 0.71` |
| `SGD` `current_task` `H9` | `0.0 / 0.0 / 1.6 / 6.7%` | `0.308` | `0.426` | **`1.259 ± 0.003`** | `0.766` | **`-0.029`** | `0.175` | `0.112` | `43.46 ± 1.56` |
| **`SGD` `unseen_probe` `H0..H9`** | `0.0 / 0.0 / 0.0–0.1 / 0.4–0.8%` | `0.503–0.520` | `0.276–0.526` | `0.692–1.259` | `0.353–0.766` | `+0.001` to `-0.029` | `0.317–0.330` | `0.110–0.112` | **`64.19 -> 64.95`** |

- **Key Observational Insights (Explicit Guardrails Applied):**
  1. Operational dormancy `activation_rate <= 0.01` is strictly threshold- and input-dependent: under `Adam`, `current_task` dormancy rose to `24.2%–31.5%` (`45.1%` at `<=0.05`, mean rate halving `0.305 -> 0.135`), whereas on **pre-probe unseen permuted inputs**, dormancy stayed **`< 0.1%` (`0–1` neuron)** because unaligned random projections pushed large `fc1` weights (`4.868`) above negative biases (`-0.251`) on half the samples (`act_rate = 0.557`), yielding huge activation scale (`3.297`, `6.2x` SGD's `0.526`) and high `Ep0` probe loss (`18.34`).
  2. Under `Adam`, `unseen_probe` pairwise off-diagonal `|cos|` rose `0.325 -> 0.537` (`|r|` `0.162 -> 0.338`) and centered activation **effective rank fell nearly `6x` (`36.25 -> 6.22`)**, whereas `SGD` maintained `64.19 -> 64.95`. Higher similarity / lower effective rank indicates correlated pre-probe activation geometry, **not** proven functional redundancy (`zero redundancy claim made here`).

---

## 19. Plasticity-Neuron Correlations *(Exploratory Only)* & 22. Inconclusive Within-Stage Associations

We tested `252` stage×context×feature×metric pairs in [`neuron_plasticity_associations.csv`](file:///Users/yugjain/Desktop/DeepLearning/results/milestone_14_20261129_confirmatory/neuron_plasticity_associations.csv) using replicate-level `n = 5` arrays (`df = 3`):
- **Cross-stage (`H0 -> H4 -> H9`):** Longitudinal loss of probe plasticity in `Adam` closely tracks rising `fc1` weight norms (`1.58 -> 4.87`), negative bias shift (`-0.01 -> -0.25`), `current_task` dormancy (`7.8% -> 24.2%–31.5%`), and `unseen_probe` similarity growth / effective-rank collapse (`36.3 -> 6.2`).
- **Within-stage cross-replicate (`n = 5` at fixed `H9`):** Within `Adam` at `H9`, cross-replicate variance of neuron metrics was tight (`fc1_norm SD = 0.035`, `erank SD = 0.799`), and **no** neuron feature showed statistically reliable linear/rank association across the `5` replicates (`unseen_probe` `erank` vs `ep1_gap`: $r = -0.816, p = 0.092$; `dormant_le_0.01_pct` vs `final_gap`: $r = -0.736, p = 0.157$; `fc1_norm` vs `ep1_gap`: $r = +0.558, p = 0.328$). While a few `H4` exploratory correlations had nominal $p < 0.05$ (`H4 fc2_norm` vs `ep1_gap` $r = -0.929, p = 0.022$ yet `+0.840, p = 0.075` vs `final_gap`; `H4 unseen_probe mean_activation_rate` vs `auc_gap` $r = -0.943, p = 0.016$), `252` unadjusted tests at $n=5$ are strictly hypothesis-generating and **inconclusive**.

---

## 20. Computational Overhead (`runtime_breakdown.csv`)

Measured on Apple Silicon `mps` across all `10` runs (`total ≈ 5816.0s ≈ 96.9 min` active execution; zero sleep interruptions under `caffeinate -i`):
- **`Adam` (`5` replicates, total `3130.6s`, mean `626.1s`/rep):** history train `184.3s`, history cross-eval `194.8s`, probes `224.7s`, sub-epoch Epoch-1 `21.8s`, read-only M10/weight/similarity neuron diagnostics **`0.398s` (`0.06%` of replicate runtime)**.
- **`SGD` (`5` replicates, total `2685.4s`, mean `537.1s`/rep):** history train `145.8s`, history cross-eval `177.1s`, probes `193.3s`, sub-epoch Epoch-1 `20.3s`, read-only neuron diagnostics **`0.420s` (`0.08%` of replicate runtime)**.

---

## 21. Statistical Limitations

1. **Sample size (`n = 5`, $df = 4$):** Student-$t$ CIs assume approximate normality of replicate paired differences; exact finite-sample $2^5 = 32$ sign-flip test has minimum two-sided $p = 2/32 = 0.0625$ (reached by `5/5` unanimous metrics). Bootstrap 95% CIs resample only `5` points.
2. **Paired replicate scope & fixed hyperparameters:** Comparing `Adam(lr=0.001)` vs. `SGD(lr=0.05)` compares two full training regimes at their standard default/baseline rates; it does not isolate optimizer update rule independently of step-size scale or effective regularization.
3. **Observational multiplicity:** `252` unadjusted exploratory `n=5` within-stage correlation tests cannot establish specific neuron metrics as predictors.

---

## 23. Interpretation & 24. What Is Established & 25. What Is Not Established

- **Established:**
  1. Sequential `10`-task Permuted MNIST training with `Adam(lr=0.001)` (`BaselineMLP 784->256->10`) **reproducibly degrades operational probe learning relative to an independently initialized fresh `Adam` network** across `5/5` decoupled replicates (`H9 ep1_gap = -2.79 pp`, `post_start_mean_gap = -1.65 pp`, `final_gap = -1.00 pp`, `final_loss_gap = +0.049`, `ep_to_0.97` failing `5/5`).
  2. Degradation progresses monotonically (`H0 -> H4 -> H9`: `-2.98 pp` shift in Epoch-1 gap, `p < 0.0001`).
  3. Matched `SGD(lr=0.05)` replicates across the same seeds do **not** show probe degradation (`+1.61 pp` at `H9`), producing a stark `-4.39 pp` `Adam - SGD` divergence.
  4. `Adam` co-occurs with `fc1` L2 norm growth (`3.1x`), negative bias drift (`-0.25`), task-specific dormancy (`24–31%`), and unseen-probe representation rank collapse (`36.2 -> 6.2`) + cosine inflation (`0.33 -> 0.54`).
- **Not Established:**
  1. That `Adam`'s plasticity deficit is *caused* by hidden dormancy, `fc1` norm explosion, or effective-rank collapse *(interventions are required in M15+ to test causality)*.
  2. That dormant or correlated neurons are functionally *redundant*.
  3. Whether the observed deficit stems primarily from `fc1` hidden weights vs. `fc2` output weights / bias calibration, or whether `Adam` step-size / weight decay tuning changes the crossover.

---

## 26. Recommendations for Milestone 15

1. **Ready for Controlled Intervention Baseline (M15):** Use M14's calibrated `10`-task Permuted MNIST `Adam(lr=0.001)` protocol (`n >= 5` independent decoupled replicates, probing `H0, H4, H9` + Epoch-1 sub-epoch checkpoints) to evaluate **selective neuron recycling** baselines (e.g., Continual Backpropagation / ReDo / utility- or dormancy-based reinitialization) against unmitigated `Adam` and the `SGD` control.
2. **Test Diagnostic Interventions Carefully:** Include control ablations (e.g., `L2`/Shrink-and-Perturb vs. targeted hidden reinitialization vs. output-head reset comparisons) to disambiguate `fc1` norm control from dormant-neuron recycling and correlation-aware recycling, measuring both plasticity restoration AND CPU/`mps` computational overhead.

---

## 27. Complete Reproducibility Information

- **Preregistration & Experiment Commit:** `feaf9c32204772f5c2486b19ba3d8a186bc8f0d2` (`working_tree_clean=True`)
- **Commands Executed:**
  - `caffeinate -i python3 -u -m experiments.milestone_14 --phase adam --bundle-dir results/milestone_14_20261129_confirmatory`
  - `caffeinate -i bash -c 'python3 -u -m experiments.milestone_14 --phase sgd --bundle-dir results/milestone_14_20261129_confirmatory && python3 -u -m experiments.milestone_14 --phase analyze --bundle-dir results/milestone_14_20261129_confirmatory'`
- **Raw Data Bundle:** [`results/milestone_14_20261129_confirmatory/`](file:///Users/yugjain/Desktop/DeepLearning/results/milestone_14_20261129_confirmatory/raw_metrics.json) (`raw_metrics.json`, `statistical_analysis.json`, `manifest.json`, `replicate_stage_metrics.csv`, `sub_epoch_replicates.csv`, `neuron_stage_summary.csv`, `runtime_breakdown.csv`, `neuron_plasticity_associations.csv`, `diagnostics/*.npz`), plus 10 individual `results/milestone_14_*` and `checkpoints/milestone_14_*` directories.
- **Automated Tests:** `python3 -m unittest discover -s tests -v` (`90` offline tests passed across Milestones 1–14; `2` optional live MNIST integration tests — `test_optional_live_mnist_integration` and `test_optional_live_permuted_mnist_integration` — skipped unless `RUN_MNIST_INTEGRATION=1`).
