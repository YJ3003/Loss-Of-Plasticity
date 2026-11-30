# Milestone 19 — Controlled `n = 2` Four-Arm Intervention Pilot Report

**Bundle Directory:** [`results/milestone_pilot_20261130T161223Z/`](../../results/milestone_pilot_20261130T161223Z/manifest.json)
**Commit Tested:** `ce718952eb8e32a2066bfee3c7831bdc040ec0ee` (`main`, `working_tree_clean=True`, `changes_present_at_launch=False`)
**Device:** `mps` (macOS Apple Silicon, Python 3.10 `.venv`, PyTorch `2.14.1`)
**Command:** `python3 -u -m experiments.milestone_18 --cohort pilot --num-replicates 2 --resume`
**Parent Protocol:** [`milestone_17_transition_and_protocol.md`](milestone_17_transition_and_protocol.md) & [`milestone_18_implementation_report.md`](milestone_18_implementation_report.md)

> [!IMPORTANT]
> **Pilot Sanity Check Only (`n = 2`):** Per the preregistered two-stage validation protocol, Milestone 19 verifies execution stability, replacement dynamics, checkpoint/resume correctness, runtime scaling, and selection divergence across all four arms (`vanilla`, `redo`, `cbp`, `utility_redundancy`). **No confirmatory statistical claims are made from `n = 2` replicates.**

---

## 1. Execution Summary & Environment Compliance

- **Completion:** All **`8 / 8` arm-replicates** (`4` arms × `2` replicates) finished cleanly with exit code `0` (`completed_runs: 8`, `failed_runs: []`).
- **Source & Protocol Freeze:** Zero edits were made to implementation code, locked hyperparameters, selection criteria, or historical `M1–M17` artifacts before or during the run.
- **Total Wall Time:** `6,194.2s` (`103.2 min`) active runtime across the `8` arm-replicates (`history = 2,788.9s`, `probes = 3,405.0s`, `intervention_overhead = 307.7s` = `11.0%` of history compute). Peak RSS reached `555.4–606.8 MB`.
- **Stale Pre-Run Remnants Noted:** Earlier interrupted directory starts (`milestone_pilot_20261130T155352Z`, `m18_pilot_rep1_vanilla_20261130T155352Z_seed530302794`, `m18_pilot_rep2_vanilla_20261130T160714Z_seed704454735`) existed prior to the clean `21:42` launch and were excluded from `milestone_pilot_20261130T161223Z`.

---

## 2. Checkpointing & Resume Verification

1. **Per-Stage Checkpoints:** Every one of the `8` runs saved all `10` sequential task checkpoints (`task_00_permuted_mnist_task_00.pt` through `task_09_permuted_mnist_task_09.pt`) plus atomic `intervention_resume_state.pt` under [`checkpoints/`](../../checkpoints).
2. **`--resume` Bundle Caching Check:** Re-running `.venv/bin/python -u -m experiments.milestone_18 --cohort pilot --num-replicates 2 --bundle-dir results/milestone_pilot_20261130T161223Z --resume` completed in `1.202s`, skipped all `8` completed runs in `arm_runs/`, and left `manifest.json` byte-for-byte identical.

---

## 3. Neuron Replacement Counts, Intervals & Eligibility

| Arm | Rep 1 / Rep 2 Total Replacements | Mean Turnover / Neuron | Effective Rate / Step | Never Replaced (`/256`) | Interval Rows (`nonzero`) | `eligible_count` Range |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla` | `0` / `0` | `0.00` / `0.00` | `0.0` | `256` / `256` | `0` (`0`) | — |
| `redo` | `13,504` / `13,322` | `52.75` / `52.04` | `1.125e-3` / `1.110e-3` | `8` / `7` | `187` (`187`) | `7..104` / `11..91` |
| `cbp` | `1,131` / `1,131` | `4.42` / `4.42` | `9.420e-5` / `9.420e-5` | `85` / `83` | `187` (`185`) | `0..256` |
| `utility_redundancy` | `1,128` / `1,128` | `4.41` / `4.41` | `9.395e-5` / `9.395e-5` | `22` / `17` | `187` (`185`) | `0..256` |

Key mechanistic observations:
- **Order-of-Magnitude Turnover Asymmetry (`ReDo` vs. `CBP` / `Utility + Redundancy`):** Under Sokar et al.'s `tau = 0.025`, `ReDo` replaced `~11.9x` more units than `CBP` / `Utility + Redundancy`, firing heavily on Tasks `1–9` (`1,211–1,647` per task vs. `187` on Task `0`), with layer mean activation `0.4681..1.0892` (`rep1`) / `0.4932..1.0598` (`rep2`).
- **Cadence Difference Between `CBP` and `Utility + Redundancy`:** `CBP` drains fractional accumulator per step (`first event = step 539`, `last = step 46,871`, `final_accumulator = 0.0647`), whereas `Utility + Redundancy` accumulates identically every step and drains at `F = 250` intervals (`step 750..46,750`, leaving `final_accumulator = 3.8472` across remaining steps `46,751..46,900`), producing closely matched budgets (`1,131` vs `1,128`, `0.27%` difference).

---

## 4. Neuron Selection Divergence (`CBP` vs. `Utility + Redundancy`)

Despite matched total turnover, the two utility-based strategies chose largely distinct hidden units:
- **Positional Step Identity:** Only `2 / 1,128` (`rep1`) and `12 / 1,128` (`rep2`) exact sequence matches (first 12 units in `rep1`: `CBP [97, 6, 76, 249, 140, 15, ...]` vs. `Utility+Redundancy [165, 94, 236, 72, 189, 29, ...]`).
- **Capacity Breadth:** `CBP` concentrated repeated resets on `171` (`rep1`) / `173` (`rep2`) unique neurons (leaving `85` / `83` untouched), whereas `Utility + Redundancy` distributed replacements across `234` (`rep1`) / `239` (`rep2`) unique neurons (`unique Jaccard = 0.6397` / `0.6680`; per-task Jaccard `0.009..0.178`).
- **Selected Properties:** `CBP` targeted near-zero utility units (`mean utility_score = 0.001612` / `0.001104`), while `Utility + Redundancy` intentionally traded some utility to prune high-correlation units (`mean utility_score = 0.055559` / `0.054145`, `mean redundancy_score = 0.6365` / `0.6394`).

---

## 5. Descriptive `n = 2` Probe Adaptation & Historical Retention

### 5.1 Stage `H9` 3-Probe Adaptation Summary (Descriptive Means Across `n = 2`)

Fresh reference 3-probe means were identical across arms per replicate (`rep1`: `Ep1 = 96.49%`, `Ep5 = 97.66%`, `AUC = 0.8873`; `rep2`: `Ep1 = 96.71%`, `Ep5 = 97.64%`, `AUC = 0.8854`).

| Arm | `H9` `Ep1` Gap (`pp`) | `H9` `Ep5` Gap (`pp`) | `H9` `AUC` Gap (`pp`) | `>=97%` Reached (`rep1`, `rep2`) | `step=25` Acc (`rep1` / `rep2`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vanilla` | `-2.92` | `-0.92` | `-1.59` | `0/3`, `0/3` | `60.77%` / `61.36%` |
| `redo` | `-1.25` | `-0.31` | `-0.45` | `3/3`, `3/3` | `70.18%` / `69.18%` |
| `cbp` | `-1.83` | `-0.72` | `-1.02` | `1/3`, `2/3` | `66.80%` / `64.88%` |
| `utility_redundancy` | `-1.37` | `-0.32` | `-0.70` | `2/3`, `3/3` | `68.50%` / `65.46%` |

- At `H0`, all four arms performed near fresh parity (`Ep1 gap = -0.07` to `-0.53 pp`, `3/3` reaching `>=97%`). At `H4`, `Ep1` gaps widened to `vanilla -1.86 pp`, `cbp -1.36 pp`, `utility_redundancy -1.07 pp`, and `redo -1.05 pp`.
- Descriptive `H9` pairwise differences (`n = 2`): `utility_redundancy - vanilla = +1.552 pp` (`Ep1`) / `+0.597 pp` (`Ep5`), `utility_redundancy - cbp = +0.463 pp` (`Ep1`) / `+0.397 pp` (`Ep5`), `redo - vanilla = +1.672 pp` (`Ep1`) / `+0.612 pp` (`Ep5`).

### 5.2 Historical Task Retention & Forgetting

| Arm | `H9` Current Task (`rep1` / `rep2`) | `seen_tasks_mean` (`rep1` / `rep2`) | `past_tasks_mean` (`rep1` / `rep2`) | Mean Prior Forgetting (`rep1` / `rep2`) |
| :--- | :---: | :---: | :---: | :---: |
| `vanilla` | `97.21%` / `97.29%` | `55.65%` / `53.57%` | `51.03%` / `48.72%` | `46.42 pp` / `48.75 pp` |
| `redo` | `97.17%` / `97.35%` | `30.93%` / `34.08%` | `23.57%` / `27.05%` | `73.92 pp` / `70.35 pp` |
| `cbp` | `97.24%` / `97.28%` | `44.06%` / `44.01%` | `38.16%` / `38.09%` | `59.36 pp` / `59.38 pp` |
| `utility_redundancy` | `97.42%` / `97.47%` | `38.97%` / `38.97%` | `32.48%` / `32.47%` | `65.03 pp` / `65.03 pp` |

All active arms reduced probe deficit while trading off prior-task retention relative to `vanilla` (`cbp -10.58 pp`, `utility_redundancy -15.64 pp`, `redo -22.10 pp` on `seen_tasks_mean`).

---

## 6. Numerical Stability, Anomalies & Runtime Breakdown

- **Numerical Health:** **`0` non-finite metrics** across all `accuracy_matrix`, `loss_matrix`, and probe curve evaluations.
- **Benign Stderr Warning:** NumPy 2.x/Accelerate emitted `RuntimeWarning: divide by zero / overflow / invalid value encountered in matmul` in [`src/neuron_analysis.py:148`](../../src/neuron_analysis.py#L148) during `utility_redundancy` intervals containing dead/constant units (`note='const=...;undef_pairs=...'` in `interval_accounting.csv`), handled cleanly by mapping `NaN` correlation rows to `R_i = 0.0`.
- **Per-Arm Wall Time & Peak RSS:**
  - `vanilla`: `754.4s` / `753.3s` (`324.4s` / `323.1s` hist, `429.9s` / `430.2s` probe, `0.000s` int_oh, `555.4–555.9 MB`)
  - `redo`: `795.7s` / `779.6s` (`362.6s` / `360.6s` hist, `433.0s` / `418.9s` probe, `49.89s` / `49.21s` int_oh, `601.1–605.1 MB`)
  - `cbp`: `752.6s` / `755.4s` (`345.7s` / `348.4s` hist, `406.9s` / `406.9s` probe, `53.82s` / `54.04s` int_oh, `605.3 MB`)
  - `utility_redundancy`: `789.9s` / `813.4s` (`355.8s` / `368.3s` hist, `434.1s` / `445.1s` probe, `48.75s` / `51.94s` int_oh, `606.8 MB`)

---

## 7. M20 Readiness Verdict

**Verdict: `PASS` — Ready for M20 Confirmatory Launch (`n = 5`), pending explicit user authorization:**
1. All `8` pilot runs, logging CSVs, atomic resume checkpoints, and `manifest.json` summaries executed cleanly with zero bugs requiring code edits.
2. Keep locked preregistered parameters unchanged for M20 (`n = 5` confirmatory), while interpreting `ReDo` alongside its `~11.9x` higher turnover rate and `~22.1 pp` retention drop relative to `vanilla`.
3. Schedule M20 (`--cohort confirmatory --num-replicates 5 --bundle-dir results/milestone_20_confirmatory --resume`) expecting **`~4.3–4.5 hours`** wall time under `caffeinate -i` on `mps`.
