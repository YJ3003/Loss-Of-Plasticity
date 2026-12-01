# Research Question, Scope, and Objectives

## Primary Research Question

How do individual hidden neurons behave during sequential continual learning, how do dormant or redundant representations emerge across task boundaries, and can **redundancy-aware neuron recycling** preserve learning plasticity without excessive computational or memory overhead?

## Sub-Questions

1. **Representation Dynamics:** When a neural network trains sequentially across non-stationary tasks (such as Permuted MNIST), how do neuron activation distributions, dormancy rates, and pairwise activation similarities evolve?
2. **Plasticity Preservation:** Does selectively reinitializing dormant or redundant neurons help retain adaptability on new tasks compared to standard SGD baselines and existing continual-learning baselines?
3. **Systems & Hardware Cost:** What is the runtime, memory, and throughput overhead of tracking redundancy metrics and executing neuron recycling across CPU and Apple Silicon / GPU backends as hidden width and batch size scale?

## Research Objectives

### Research Objective 1 — Learning Dynamics

Investigate loss of plasticity during continual learning, neuron dormancy and redundancy, and whether redundancy-aware neuron recycling can help retain learning capacity.

### Research Objective 2 — Hardware Efficiency Analysis

Evaluate the computational overhead, memory requirements, and execution efficiency of the proposed neuron recycling mechanism across CPU and GPU architectures, investigating its scalability with model size and batch size.

> **Current Validation Status (Updated After Milestone 20):**
> - **Learning Dynamics & Phenomenon Validation (Objective 1):** Under `10`-task Permuted MNIST (`BaselineMLP 784->256->10`, `Adam lr=0.001`), Milestones 14 and 16 established a reproducible, probe-general operational adaptation deficit (`H9` Epoch-1 mean gap `-2.63 ± 0.31 pp` and Epoch-5 gap `-0.83 ± 0.17 pp` across all `5/5` history replicates and `25/25` crossed pairings across `5` independent probes, $t = -18.68, p = 0.00005$; monotonic across `H0 -> H4 -> H9`; contrasted with positive `+1.61 pp` gaps under matched `SGD lr=0.05`). Under M15's one-shot `10%` (`k=26`) `H9` intervention pilot, similarity selection improved Epoch-1 adaptation (`+0.61 pp`) and preserved `+1.96 pp` more post-probe retention than uniform random recycling, but did not yield statistically significant Epoch-5 improvement (`+0.21 pp`, $p = 0.106$) or beat random recycling in final probe accuracy (`-0.04 pp`).
> - **Confirmatory Online 4-Arm Study (Milestones 18–20, Objective 1 & 2):** Across `n = 5` confirmatory replicates (`results/milestone_20_confirmatory/`, `4h 12m` on `mps`, `13.5%–16.2%` history intervention overhead, peak RSS `554–608 MB`), all three online recycling arms significantly recovered `H9` Epoch-1 probe accuracy vs. `Vanilla` (`Utility + Redundancy`: `+1.168 ± 0.225 pp`, $p = 0.00031$; `CBP`: `+0.673 ± 0.180 pp`, $p = 0.00112$; `ReDo`: `+1.364 ± 0.217 pp`, $p = 0.00015$), raising `>=97%` attainment from `3/15` (`Vanilla`) to `12/15` (`CBP`) and `15/15` (`Utility + Redundancy`, `ReDo`). At matched turnover (`1,128` vs. `1,131` resets), `Utility + Redundancy` outperformed `CBP` on `H9` Epoch-1 (`+0.495 ± 0.125 pp`, $p = 0.00090$, `5/5` pos), Post-Start Mean (`+0.384 pp`, $p = 0.00046$), and AUC (`+0.258 pp`, $p = 0.00092$), while matching `ReDo` on Ep5 (`+0.071 pp`, $p = 0.423$) with `~12.2x` fewer resets (`1,128` vs. `13,734`) and `+5.687 pp` better retention ($p = 0.0033$) — while incurring a `-5.898 pp` historical `seen_tasks_mean` trade-off relative to `CBP` ($p = 0.0204$) due to wider turnover across `232–243` unique units (`vs 165–188` in `CBP`).

## Distinction Between Status Categories

- **Verified Results:** Passing unit tests and deterministic baseline checks recorded in [EXPERIMENT_LOG.md](../EXPERIMENT_LOG.md) and `results/`.
- **Observations:** Measurements from inspection runs (e.g., Milestone 7 supervised MNIST accuracy `97.70%` and Milestone 8 task verification checks).
- **Hypotheses:** Expected relationships between neuron redundancy, loss of plasticity, and selective recycling (untested until later milestones).
- **Future Work:** Sequential continual-learning training, plasticity/redundancy tracking, recycling interventions, and hardware profiling.
