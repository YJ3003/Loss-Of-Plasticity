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

> **Current Validation Status (Updated After Milestone 17):**
> - **Learning Dynamics & Phenomenon Validation (Objective 1):** Under `10`-task Permuted MNIST (`BaselineMLP 784->256->10`, `Adam lr=0.001`), Milestones 14 and 16 established a reproducible, probe-general operational adaptation deficit (`H9` Epoch-1 mean gap `-2.63 ± 0.31 pp` and Epoch-5 gap `-0.83 ± 0.17 pp` across all `5/5` history replicates and `25/25` crossed pairings across `5` independent probes, $t = -18.68, p = 0.00005$; monotonic across `H0 -> H4 -> H9`; contrasted with positive `+1.61 pp` gaps under matched `SGD lr=0.05`). Under M15's one-shot `10%` (`k=26`) `H9` intervention pilot, similarity selection improved Epoch-1 adaptation (`+0.61 pp`) and preserved `+1.96 pp` more post-probe retention than uniform random recycling, but did not yield statistically significant Epoch-5 improvement (`+0.21 pp`, $p = 0.106$) or beat random recycling in final probe accuracy (`-0.04 pp`). **Milestone 17** formalizes the transition from validation to comparative online intervention testing across **Vanilla Backprop**, **ReDo-style (`tau=0.025`)**, **Continual Backpropagation (`CBP`, `rho=1e-4, m=500`)**, and our **Utility + Redundancy-Proxy composite score** (framing high activation correlation neutrally as a statistical similarity proxy rather than proven functional redundancy), to be implemented in Milestone 18 and evaluated across pilot (`M19`) and confirmatory (`M20`) phases alongside **Objective 2** overhead profiling.

## Distinction Between Status Categories

- **Verified Results:** Passing unit tests and deterministic baseline checks recorded in [EXPERIMENT_LOG.md](../EXPERIMENT_LOG.md) and `results/`.
- **Observations:** Measurements from inspection runs (e.g., Milestone 7 supervised MNIST accuracy `97.70%` and Milestone 8 task verification checks).
- **Hypotheses:** Expected relationships between neuron redundancy, loss of plasticity, and selective recycling (untested until later milestones).
- **Future Work:** Sequential continual-learning training, plasticity/redundancy tracking, recycling interventions, and hardware profiling.
