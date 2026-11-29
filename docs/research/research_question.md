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

> **Current Validation Status:** **Neither Research Objective 1 nor Research Objective 2 has been experimentally validated yet.** Milestones 1–8 have established the mathematical reference engine (`src/`), PyTorch baseline infrastructure, and the Permuted MNIST continual-learning task stream. Continual learning runs, plasticity measurements, redundancy interventions, and hardware benchmarks remain planned future work.

## Distinction Between Status Categories

- **Verified Results:** Passing unit tests and deterministic baseline checks recorded in [EXPERIMENT_LOG.md](../EXPERIMENT_LOG.md) and `results/`.
- **Observations:** Measurements from inspection runs (e.g., Milestone 7 supervised MNIST accuracy `97.70%` and Milestone 8 task verification checks).
- **Hypotheses:** Expected relationships between neuron redundancy, loss of plasticity, and selective recycling (untested until later milestones).
- **Future Work:** Sequential continual-learning training, plasticity/redundancy tracking, recycling interventions, and hardware profiling.
