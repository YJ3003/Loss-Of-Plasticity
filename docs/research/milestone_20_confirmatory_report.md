# Milestone 20 — Confirmatory Four-Arm Comparative Intervention Report

**Bundle Directory:** [`results/milestone_20_confirmatory/`](../../results/milestone_20_confirmatory/manifest.json)
**Launch Commit & Cleanliness:** `c1bc88f4e9d7dcc67fbb48aed0576a48b22ac113` (`main`, `working_tree_clean=True`, `changes_present_at_launch=False`)
**Hardware / Environment:** macOS Apple Silicon `mps`, Python 3.10 `.venv`, `caffeinate -i`
**Preregistered Parent Documents:** [`milestone_17_transition_and_protocol.md`](milestone_17_transition_and_protocol.md), [`milestone_18_implementation_report.md`](milestone_18_implementation_report.md), [`milestone_19_pilot_report.md`](milestone_19_pilot_report.md)

---

## 1. Completion Status (`20 / 20` Arm-Replicates)

All **`20 / 20`** confirmatory runs (`4` preregistered arms × `5` independent replicates) executed sequentially per arm (`--arm vanilla`, `redo`, `cbp`, `utility_redundancy`, followed by aggregating `--arm all --resume` at `--cohort confirmatory --num-replicates 5 --bundle-dir results/milestone_20_confirmatory --resume`) and exited with code `0` (`completed_runs: 20`).

---

## 2. Failures, Exclusions & Deviations

- **Failures (`failed_runs: []`):** `0` crashes, `0` failed replicates, `0` excluded seeds (`failed_runs.json` not generated because zero errors occurred).
- **Non-Finite Metrics:** **`0`** `NaN`/`Inf` entries across all sequential `accuracy_matrix`, `loss_matrix`, and probe epoch curves.
- **Protocol Deviations:** Zero deviations from locked M17 hyperparameters, architecture (`BaselineMLP 784->256->10`, `Adam lr=0.001`), probe stages (`H0, H4, H9`), or statistical tests. Running the four arms sequentially inside fresh Python processes via `--arm ... --resume` followed by `--arm all --resume` preserved per-arm memory hygiene while generating the exact same `20`-run `manifest.json`.

---

## 3. Seed & Hash Isolation

Confirmatory seeds (`M18_CONFIRMATORY_MASTER_SEED = 20_000`) generated `3` shared unseen Permuted MNIST probes (`confirmatory_probe_0`: seed `761442888`, SHA-256 prefix `95abd10fc7a9981d`, fixed points `2/784`; `confirmatory_probe_1`: seed `619598129`, prefix `240d2993801ec78e`, `0/784`; `confirmatory_probe_2`: seed `445751002`, prefix `a2300b264edd2d76`, `0/784`) and `5` independent replicate seed tuples (`53` unique confirmatory integers total).

Independent verification against all M9–M16 historical hashes/seeds and M19 pilot hashes/seeds confirmed **`0` seed collisions and `0` permutation-hash collisions** (`overlap_M9_16 = 0/0`, `overlap_M19 = 0/0`).

---

## 4. Checkpoint & Resume Verification

- Every one of the `20` sequential history runs wrote all `10` stage checkpoints (`task_00_permuted_mnist_task_00.pt`..`task_09_permuted_mnist_task_09.pt`) plus `intervention_resume_state.pt` under [`checkpoints/`](../../checkpoints).
- Both the end-of-pipeline `--arm all --resume` (`1s`) and a standalone post-completion verification re-run (`time .venv/bin/python -u -m experiments.milestone_18 --arm all --cohort confirmatory --num-replicates 5 --bundle-dir results/milestone_20_confirmatory --resume`, `1.065s` total) skipped all `20` completed runs cleanly and kept [`manifest.json`](../../results/milestone_20_confirmatory/manifest.json) **byte-for-byte identical (`True`)**.

---

## 5. Actual Neuron Replacement Counts & Turnover Rates (`n = 5`)

| Arm | Per-Replicate Totals (`rep1..rep5`) | Mean ± SD Replacements | Mean Turnover / Neuron | Effective Rate / Step | Never Replaced (`/256`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `vanilla` | `[0, 0, 0, 0, 0]` | `0.0 ± 0.0` | `0.00x` | `0.000e+00` | `[256, 256, 256, 256, 256]` |
| `redo` ($\tau=0.025$) | `[13201, 14695, 13253, 13359, 14162]` | `13,734.0 ± 663.8` | `53.65x` | `1.144e-03` | `[6, 7, 7, 5, 9]` |
| `cbp` ($\rho=10^{-4}$) | `[1131, 1131, 1131, 1131, 1131]` | `1,131.0 ± 0.0` | `4.42x` | `9.420e-05` | `[85, 91, 68, 85, 75]` |
| `utility_redundancy` ($\rho=10^{-4}$) | `[1128, 1128, 1128, 1128, 1128]` | `1,128.0 ± 0.0` | `4.41x` | `9.395e-05` | `[18, 22, 13, 24, 14]` |

- `ReDo` replaced **`~12.1x–12.2x`** more neurons than `CBP` (`1,131`) and `Utility + Redundancy` (`1,128`), which match each other in budget within `0.27%`.

---

## 6. Eligibility & Intervention Accounting

- **`vanilla`:** `0` evaluation intervals run (`control`).
- **`redo`:** `187` interval evaluations per replicate (`steps = 250..46,750`); `eligible_count` ranged `7..112` per check; `layer_mean_activation` ranged `0.4270..1.1254`.
- **`cbp`:** `187` interval rows (`steps = 250..46,750`); `eligible_count` (`age > 500`) ranged `0..256`; `layer_mean_activation` ranged `0.4466..1.1439`; step-wise accumulator draining yielded `1,131` events per replicate.
- **`utility_redundancy`:** `187` interval rows (`steps = 250..46,750`); `eligible_count` ranged `0..256`; `layer_mean_activation` ranged `0.4190..1.0191`; interval-batched draining yielded `1,128` events per replicate. All `187/187` intervals across every replicate logged `const=...;undef_pairs=...` cleanly where zero-variance units occurred (`R_i = 0.0` fallback active and finite).

---

## 7. Selection Behavior & Neuron-Selection Differences (`CBP` vs. `Utility + Redundancy`)

Across all `5` paired replicates at matched turnover (`1,131` vs `1,128`):
- **Positional Overlap (`rep1..rep5`):** Only **`6, 4, 1, 3, 8` out of `1,128` (`0.09%–0.71%`)** positional selections matched between `CBP` and `Utility + Redundancy` (mean per-task unique set Jaccard `0.0919..0.1222`; cumulative unique set Jaccard `0.6024..0.7240`).
- **Breadth vs. Concentration:**
  - `CBP` rotated resets over a smaller pool of **`165–188`** unique neurons (`[171, 165, 188, 171, 181]`), leaving **`68–91` (`26.6%–35.5%`)** higher-utility mature hidden units completely unreset across all 10 tasks (`mean utility_score = 0.001270`).
  - `Utility + Redundancy` distributed replacements broadly across **`232–243` (`90.6%–94.9%`)** unique neurons (`[238, 234, 243, 232, 242]`, leaving only `13–24` untouched) and selected neurons with **`44.4x` higher mean utility (`mean utility_score = 0.056426`, `mean redundancy_score = 0.6359`)** due to $\alpha = 0.5$ equal weighting of correlation rank-percentile.

---

## 8. `H0`, `H4`, and `H9` Probe Learning Curves (`n = 5`, 3-Probe Means)

Paired fresh 3-probe references (`n = 5` replicates): **`Ep1 = 96.45 ± 0.06%`**, **`Ep5 = 97.77 ± 0.12%`**, **`AUC = 0.8853`**.

| Stage | Arm | `step=25` | `Ep0 -> Ep1 -> Ep2 -> Ep3 -> Ep4 -> Ep5 (%)` | `Ep1` Gap ± SD (`pp`) | `Ep5` Gap ± SD (`pp`) | `>=97%` Reached |
|---|---|---:|---|---:|---:|---:|
| **`H0`** | `vanilla` | `77.48%` | `10.73 -> 96.28 -> 97.09 -> 97.43 -> 97.51 -> 97.60` | `-0.167 ± 0.089` | `-0.168 ± 0.181` | `15/15` |
| `H0` | `redo` | `77.43%` | `11.00 -> 96.18 -> 97.07 -> 97.34 -> 97.55 -> 97.61` | `-0.266 ± 0.080` | `-0.159 ± 0.154` | `15/15` |
| `H0` | `cbp` | `77.58%` | `11.46 -> 96.36 -> 97.09 -> 97.35 -> 97.48 -> 97.61` | `-0.085 ± 0.083` | `-0.162 ± 0.170` | `15/15` |
| `H0` | `utility_redundancy` | `77.78%` | `11.95 -> 96.19 -> 97.10 -> 97.35 -> 97.57 -> 97.60` | `-0.263 ± 0.131` | `-0.167 ± 0.148` | `15/15` |
| **`H4`** | `vanilla` | `67.25%` | `10.69 -> 94.82 -> 96.18 -> 96.70 -> 97.07 -> 97.23` | `-1.624 ± 0.133` | `-0.544 ± 0.212` | `13/15` |
| `H4` | `redo` | `69.64%` | ` 9.70 -> 95.37 -> 96.63 -> 97.11 -> 97.36 -> 97.39` | `-1.077 ± 0.129` | `-0.383 ± 0.161` | `15/15` |
| `H4` | `cbp` | `69.41%` | `11.39 -> 95.17 -> 96.45 -> 96.97 -> 97.22 -> 97.33` | `-1.280 ± 0.182` | `-0.437 ± 0.083` | `15/15` |
| `H4` | `utility_redundancy` | `67.83%` | `10.04 -> 95.28 -> 96.61 -> 96.98 -> 97.38 -> 97.46` | `-1.163 ± 0.126` | `-0.311 ± 0.149` | `15/15` |
| **`H9`** | `vanilla` | `61.64%` | `11.43 -> 93.85 -> 95.47 -> 96.08 -> 96.67 -> 96.86` | **`-2.603 ± 0.267`** | **`-0.911 ± 0.206`** | **`3/15`** |
| `H9` | `redo` | `69.60%` | `11.86 -> 95.21 -> 96.58 -> 97.05 -> 97.15 -> 97.29` | **`-1.239 ± 0.162`** | **`-0.481 ± 0.207`** | **`15/15`** |
| `H9` | `cbp` | `65.07%` | `11.01 -> 94.52 -> 95.86 -> 96.62 -> 96.91 -> 97.15` | **`-1.929 ± 0.195`** | **`-0.618 ± 0.103`** | **`12/15`** |
| `H9` | `utility_redundancy` | `65.88%` | ` 9.96 -> 95.01 -> 96.43 -> 97.01 -> 97.17 -> 97.36` | **`-1.435 ± 0.140`** | **`-0.410 ± 0.233`** | **`15/15`** |

*(At `H4`, all 3 online intervention arms outperform `vanilla` on Ep1: `u_r - vanilla = +0.461 ± 0.129 pp`, $p = 0.0013$; `cbp - vanilla = +0.344 ± 0.128 pp`, $p = 0.0038$; `redo - vanilla = +0.547 ± 0.138 pp`, $p = 0.0009$; `u_r - cbp` at `H4` Ep1 is `+0.117 ± 0.137 pp`, $p = 0.1287$.)*

---

## 9–12. Preregistered `H9` Confirmatory Paired Analyses (`n = 5`, $df = 4$)

All arms still remained below `fresh_reference` at `H9` (`vanilla`: `-2.603 pp` Ep1, $t = -21.81, p = 0.000026$; `cbp`: `-1.929 pp`, $p = 0.000025$; `utility_redundancy`: `-1.435 pp`, $p = 0.000021$; `redo`: `-1.239 pp`, $p = 0.000069$ — partial recovery rather than full parity with fresh initialization).

| Confirmatory Contrast (`H9`, `n = 5`) | Metric | Paired Mean ± SD (`95% CI`) | Median (`IQR`) | $t$ ($df=4$) / $p$ | Exact Sign-Flip $p$ | $d_z$ | Boot `95% CI` | `Pos/Neg` | LOO Mean Range |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---|
| **`utility_redundancy - vanilla`** | **`Ep1_gap_pp` *(Primary)*** | **`+1.168 ± 0.225`** (`[+0.889, +1.447]`) | `+1.240` (`0.103`) | **`+11.624` / `0.000313`** | `0.0625` | `+5.20` | `[+0.978, +1.321]` | **`5/0`** | `[+1.108, +1.259]` |
| `utility_redundancy - vanilla` | `Ep5_gap_pp` | `+0.501 ± 0.147` (`[+0.319, +0.684]`) | `+0.563` (`0.173`) | `+7.617` / `0.001595` | `0.0625` | `+3.41` | `[+0.374, +0.609]` | `5/0` | `[+0.463, +0.554]` |
| `utility_redundancy - vanilla` | `PostStartMean_pp` | `+0.812 ± 0.123` (`[+0.659, +0.964]`) | `+0.745` (`0.160`) | `+14.782` / `0.000122` | `0.0625` | `+6.61` | `[+0.722, +0.916]` | `5/0` | `[+0.769, +0.842]` |
| `utility_redundancy - vanilla` | `AUC_gap_pp` | `+0.615 ± 0.164` (`[+0.412, +0.818]`) | `+0.661` (`0.210`) | `+8.395` / `0.001102` | `0.0625` | `+3.75` | `[+0.492, +0.736]` | `5/0` | `[+0.560, +0.658]` |
| `utility_redundancy - vanilla` | `FinalLoss_gap` | `-0.0278 ± 0.0074` (`[-0.0370, -0.0186]`) | `-0.0311` (`0.0068`) | `-8.395` / `0.001102` | `0.0625` | `-3.75` | `[-0.0327, -0.0212]` | `0/5` | `[-0.0309, -0.0265]` |
| **`utility_redundancy - cbp`** | **`Ep1_gap_pp` *(Primary)*** | **`+0.495 ± 0.125`** (`[+0.339, +0.650]`) | `+0.480` (`0.160`) | **`+8.842` / `0.000903`** | `0.0625` | `+3.95` | `[+0.401, +0.595]` | **`5/0`** | `[+0.449, +0.526]` |
| `utility_redundancy - cbp` | `Ep5_gap_pp` | `+0.208 ± 0.187` (`[-0.024, +0.440]`) | `+0.203` (`0.243`) | `+2.489` / `0.067591` | `0.0625` | `+1.11` | `[+0.070, +0.353]` | `5/0` | `[+0.139, +0.251]` |
| `utility_redundancy - cbp` | `PostStartMean_pp` | `+0.384 ± 0.081` (`[+0.283, +0.485]`) | `+0.393` (`0.104`) | `+10.561` / `0.000455` | `0.0625` | `+4.72` | `[+0.320, +0.446]` | `5/0` | `[+0.359, +0.410]` |
| `utility_redundancy - cbp` | `AUC_gap_pp` | `+0.258 ± 0.066` (`[+0.177, +0.340]`) | `+0.287` (`0.086`) | `+8.804` / `0.000918` | `0.0625` | `+3.94` | `[+0.203, +0.307]` | `5/0` | `[+0.244, +0.283]` |
| `utility_redundancy - cbp` | `FinalLoss_gap` | `-0.0105 ± 0.0083` (`[-0.0208, -0.0001]`) | `-0.0121` (`0.0142`) | `-2.807` / `0.048447` | `0.0625` | `-1.26` | `[-0.0170, -0.0039]` | `0/5` | `[-0.0128, -0.0081]` |
| `cbp - vanilla` | `Ep1_gap_pp` | `+0.673 ± 0.180` (`[+0.450, +0.897]`) | `+0.760` (`0.203`) | `+8.354` / `0.001123` | `0.0625` | `+3.74` | `[+0.515, +0.803]` | `5/0` | `[+0.628, +0.739]` |
| `cbp - vanilla` | `Ep5_gap_pp` | `+0.293 ± 0.150` (`[+0.107, +0.479]`) | `+0.253` (`0.073`) | `+4.379` / `0.011882` | `0.0625` | `+1.96` | `[+0.201, +0.429]` | `5/0` | `[+0.229, +0.324]` |
| `cbp - vanilla` | `PostStartMean_pp` | `+0.427 ± 0.124` (`[+0.274, +0.581]`) | `+0.461` (`0.145`) | `+7.732` / `0.001507` | `0.0625` | `+3.46` | `[+0.324, +0.519]` | `5/0` | `[+0.392, +0.470]` |
| `redo - vanilla` | `Ep1_gap_pp` | `+1.364 ± 0.217` (`[+1.095, +1.633]`) | `+1.463` (`0.250`) | `+14.076` / `0.000148` | `0.0625` | `+6.29` | `[+1.174, +1.517]` | `5/0` | `[+1.320, +1.448]` |
| `redo - vanilla` | `Ep5_gap_pp` | `+0.431 ± 0.170` (`[+0.220, +0.641]`) | `+0.423` (`0.250`) | `+5.674` / `0.004761` | `0.0625` | `+2.54` | `[+0.299, +0.562]` | `5/0` | `[+0.375, +0.477]` |
| `redo - vanilla` | `PostStartMean_pp` | `+0.871 ± 0.123` (`[+0.718, +1.024]`) | `+0.873` (`0.144`) | `+15.823` / `0.000093` | `0.0625` | `+7.08` | `[+0.783, +0.968]` | `5/0` | `[+0.825, +0.900]` |
| `utility_redundancy - redo` | `Ep1_gap_pp` | `-0.196 ± 0.153` (`[-0.386, -0.006]`) | `-0.223` (`0.243`) | `-2.868` / `0.045577` | `0.0625` | `-1.28` | `[-0.315, -0.077]` | `0/5` | `[-0.239, -0.151]` |
| `utility_redundancy - redo` | `Ep5_gap_pp` | `+0.071 ± 0.177` (`[-0.149, +0.291]`) | `+0.113` (`0.190`) | `+0.892` / `0.422908` | `0.5000` | `+0.40` | `[-0.057, +0.201]` | `3/2` | `[+0.009, +0.122]` |

- **Individual replicate differences for primary contrasts (`rep1..rep5`):**
  - `utility_redundancy - vanilla (Ep1)`: `[+0.803, +1.143, +1.407, +1.240, +1.247] pp` (`5/5` positive)
  - `utility_redundancy - cbp (Ep1)`: `[+0.393, +0.370, +0.553, +0.480, +0.677] pp` (`5/5` positive)

---

## 13. Historical Retention & Forgetting (`n = 5`)

| Arm | `H9` Current Task Acc | `seen_tasks_mean` (`T0..T9`) | `past_tasks_mean` (`T0..T8`) | Mean Prior Forgetting | Max Forgetting |
|---|---:|---:|---:|---:|---:|
| `vanilla` | `97.22 ± 0.11%` | `55.54 ± 2.94%` | `50.91 ± 3.28%` | `46.52 ± 3.31 pp` | `76.90 pp` |
| `cbp` | `97.39 ± 0.12%` | `44.50 ± 1.62%` | `38.62 ± 1.80%` | `58.91 ± 1.81 pp` | `86.21 pp` |
| `utility_redundancy` | `97.41 ± 0.19%` | `38.60 ± 3.43%` | `32.07 ± 3.82%` | `65.41 ± 3.82 pp` | `87.20 pp` |
| `redo` | `97.51 ± 0.13%` | `32.91 ± 1.65%` | `25.74 ± 1.83%` | `71.82 ± 1.87 pp` | `89.21 pp` |

**Confirmatory Paired Retention Contrasts (`seen_tasks_mean_pp`):**
- `utility_redundancy - vanilla`: **`-16.939 ± 2.625 pp`** (`95% CI [-20.198, -13.680]`, $t = -14.431, p = 0.000134$, `0/5` pos; forgetting `+18.888 pp`)
- `cbp - vanilla`: **`-11.041 ± 4.009 pp`** (`95% CI [-16.019, -6.063]`, $t = -6.158, p = 0.003529$, `0/5` pos)
- `utility_redundancy - cbp`: **`-5.898 ± 3.542 pp`** (`95% CI [-10.296, -1.500]`, $t = -3.723, p = 0.020420$, `0/5` pos; forgetting `+6.508 pp`)
- `utility_redundancy - redo`: **`+5.687 ± 2.033 pp`** (`95% CI [+3.163, +8.211]`, $t = +6.256, p = 0.003329$, `5/5` pos — better retention than `ReDo` with `~12.2x` fewer resets)
- `redo - vanilla`: **`-22.625 ± 1.914 pp`** (`t = -26.433, p = 0.000012`, `0/5` pos)

---

## 14. Computational Overhead & Runtime (`mps`)

- **Total Wall Time (`20` runs + `1s` `--arm all` merge):** `20:03:32Z -> 00:15:55Z` = **`4h 12m 23s` (`15,143s`)** (`vanilla`: `3,592.2s` / `718.4s` rep; `redo`: `3,869.8s` / `774.0s` rep; `cbp`: `3,795.9s` / `759.2s` rep; `utility_redundancy`: `3,879.9s` / `776.0s` rep).
- **History Intervention Overhead (`intervention_overhead_sec` / `history_elapsed_sec`):**
  - `vanilla`: `0.0s` (`0.0%` of `305.6s`)
  - `redo`: `47.7s` (`13.5%` of `353.3s`)
  - `cbp`: `56.8s` (`16.2%` of `351.5s`)
  - `utility_redundancy`: `50.2s` (`14.1%` of `355.0s`)

---

## 15. Memory Usage & Stability

- Running arms sequentially in separate Python processes held peak RSS completely flat:
  - `vanilla`: mean `554.2 MB`, max `555.0 MB`
  - `redo`: mean `596.6 MB`, max `608.2 MB`
  - `cbp`: mean `591.0 MB`, max `598.3 MB`
  - `utility_redundancy`: mean `593.9 MB`, max `599.1 MB`

---

## 16. Artifact Completeness & Reproducibility

Verified `0` missing files across all components:
- Master bundle: [`results/milestone_20_confirmatory/manifest.json`](../../results/milestone_20_confirmatory/manifest.json) + all `20` per-run summaries in `arm_runs/<arm>_rep{1..5}.json`.
- Sequential runs: `20` `results/m18_confirmatory_rep*_20261130T*/` directories each containing `raw_metrics.json`, `summary.json`, `accuracy_matrix.csv`, `intervention_events.csv`, and `interval_accounting.csv`.
- Checkpoints: `20` `checkpoints/m18_confirmatory_rep*_20261130T*/` directories each containing `10` `.pt` checkpoints + `intervention_resume_state.pt`.

---

## 17. Unexpected Behavior & Methodological Limitations

1. **Hypothesized Retention Advantage of `Utility + Redundancy` Over `CBP` Was Refuted Online:** Unlike M15's single-shot `H9` reset (`k = 26` sparing Task 9 vs `random`), continuous online `alpha = 0.5` utility + correlation selection rotated resets through `232–243 / 256` unique hidden units (`~44x` higher mean utility than `CBP`) and therefore lost **`-5.898 ± 3.542 pp`** more prior-task accuracy than `CBP` ($p = 0.0204$) while achieving stronger early plasticity (`+0.495 pp` Ep1, $p = 0.0009$). Tuning $\alpha > 0.5$ or adding explicit Task/utility protection thresholds was *not* done post hoc in M20.
2. **Turnover Disparity (`ReDo` vs `CBP` / `Proposed`):** Under preregistered primary-source thresholds, `ReDo` cycled `~12.1x` more units (`13,734`) than `CBP` (`1,131`) and `Utility + Redundancy` (`1,128`), confounding pure selection quality comparisons against `ReDo`.
3. **NumPy 2.x/Accelerate Stderr Warning:** `src/neuron_analysis.py:148` emitted `RuntimeWarning` in `gram = matrix.T @ matrix` when constant/zero-variance rows appeared across all `187/187` `utility_redundancy` intervals; handled cleanly via finite masks mapping `NaN` rows to `R_i = 0.0` (`0` non-finite metrics).
4. **Finite-Sample Exact Sign-Flip Floor ($n = 5$):** Unanimous `5/5` contrasts have minimum attainable two-sided sign-flip $p = 2/32 = 0.0625$; interpretation rests jointly on $t$ ($df=4$), `95% CI`s, $d_z$, and leave-one-out bounds.

---

## 18. Final Scientific Interpretation *(Confirmatory vs. Exploratory Distinction)*

- **Confirmatory Findings (`M20`, `n = 5`):**
  1. Sequential continuous recycling in `BaselineMLP` + `Adam(lr=0.001)` reproducibly mitigates `H9` operational plasticity loss across **`5/5` replicates**: `Utility + Redundancy` (`+1.168 ± 0.225 pp`, $p = 0.000313$), `CBP` (`+0.673 ± 0.180 pp`, $p = 0.001123$), and `ReDo` (`+1.364 ± 0.217 pp`, $p = 0.000148$) all strongly outperform `Vanilla` on `H9` Epoch-1 accuracy, raising `>= 97%` attainment from `20%` (`3/15`) to `80%` (`CBP`, `12/15`) and `100%` (`Utility + Redundancy` and `ReDo`, `15/15`), though none fully restore `fresh_reference` levels (`-1.24` to `-1.93 pp` residual Ep1 lag).
  2. At **matched replacement rate ($\rho = 10^{-4}$)**, `Utility + Redundancy` (`1,128` resets) yields a consistent, statistically significant **plasticity advantage over `CBP` (`1,131` resets)** on `H9` Epoch-1 (`+0.495 ± 0.125 pp`, $p = 0.000903$, `5/5` pos), Post-Start Mean (`+0.384 ± 0.081 pp`, $p = 0.000455$), and AUC (`+0.258 ± 0.066 pp`, $p = 0.000918$), while also nearly matching `ReDo`'s final Ep5 accuracy (`+0.071 pp`, $p = 0.42$) with `~12.2x` fewer resets and `+5.687 pp` better retention than `ReDo` ($p = 0.0033$).
  3. Continuous recycling exposes a fundamental **plasticity–retention Pareto trade-off**: `seen_tasks_mean` drops from `55.54%` (`vanilla`) to `44.50%` (`cbp`), `38.60%` (`utility_redundancy`), and `32.91%` (`redo`). Against `CBP`, our preregistered $\alpha = 0.5$ weighting sacrificed `-5.898 pp` historical accuracy ($p = 0.0204$) to buy `+0.495 pp` Ep1 / `+0.258 pp` AUC probe plasticity.
- **Exploratory Hypotheses (Deferred Pending User Authorization):** Whether increasing $\alpha \in (0.5, 1.0)$ or gating redundancy selection strictly to lowest-utility candidates preserves the `+0.495 pp` plasticity gain while closing the `-5.90 pp` retention gap behind `CBP`, and whether gradient/weight-norm mechanisms explain why all continuous arms still lag `fresh` by `~1.2–1.9 pp` at Epoch 1, remain open hypotheses for future authorized work.
