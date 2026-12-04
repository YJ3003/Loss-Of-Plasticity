# Neuron Redundancy and Loss of Plasticity Research

An incremental, from-scratch NumPy research codebase built to study individual neuron behavior, redundant representations, and plasticity preservation in continual learning.

**Current Milestone:** **Milestone 20 — Confirmatory `n = 5` Four-Arm Comparative Study (`20/20` Complete)** (executed sequentially across all four locked arms on `mps` in `4h 12m`; confirmed `Utility + Redundancy` significantly outperforms both `Vanilla` and matched-budget `CBP` on `H9` probe adaptation while uncovering a `-5.90 pp` retention trade-off vs. `CBP` and `+5.69 pp` retention advantage over high-churn `ReDo`).

---

## Project Structure

```text
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── docs/
│   ├── ROADMAP.md
│   ├── EXPERIMENT_LOG.md
│   └── research/
│       ├── decisions.md         # Chronological implementation & research decisions
│       ├── methodology.md       # Evolving benchmark & evaluation protocols
│       ├── milestone_12_validation_report.md # M12 audit, sensitivity & protocol assessment
│       ├── milestone_13_benchmark_calibration_report.md # M13 benchmark calibration report
│       ├── milestone_14_confirmatory_protocol.md # M14 preregistered confirmatory protocol
│       ├── milestone_14_confirmatory_report.md   # M14 multi-seed validation & diagnostics report
│       ├── milestone_15_intervention_protocol.md # M15 preregistered recycling intervention protocol
│       ├── milestone_15_intervention_report.md   # M15 paired 4-arm intervention & retention report
│       ├── milestone_16_protocol.md # M16 preregistered 5-probe validation protocol
│       ├── milestone_16_report.md   # M16 phenomenon validation & heterogeneity report
│       ├── milestone_17_transition_and_protocol.md # M17 method audit & 4-arm comparative protocol
│       ├── milestone_18_implementation_report.md   # M18 4-arm online engine & test report
│       ├── milestone_19_pilot_report.md            # M19 n=2 4-arm pilot sanity & readiness report
│       ├── milestone_20_confirmatory_report.md     # M20 n=5 4-arm confirmatory comparative report
│       ├── paper_writing_dossier.md                # Consolidated paper-ready reference, equations & tables
│       └── research_question.md # Research objectives, questions, and scope
├── results/
│   ├── milestone_08_task_inspection.json        # Structured Milestone 8 report
│   ├── milestone_09_20261129T093659Z_seed42/    # Milestone 9 raw/summary JSON & CSV
│   ├── milestone_10_20261129T094848Z_seed42/    # Milestone 10 training + diagnostics outputs
│   ├── milestone_11_20261129T100321Z_seed42/    # Milestone 11 history + probe comparison outputs
│   ├── milestone_12_20261129T113816Z_validation/# Milestone 12 audit & sensitivity outputs
│   ├── milestone_13_20261129T122747Z_calibration/# Milestone 13 candidate benchmark calibration
│   ├── milestone_14_20261129_confirmatory/      # Milestone 14 n=5 confirmatory tables & summaries
│   ├── milestone_15_20261130_intervention/      # Milestone 15 n=5 4-arm recycling bundle
│   ├── milestone_16_20261130_validation/        # Milestone 16 5x5x3 probe battery & PNG figures
│   ├── milestone_pilot_20261130T161223Z/        # Milestone 19 n=2 4-arm pilot bundle & manifest
│   └── milestone_20_confirmatory/               # Milestone 20 n=5 4-arm confirmatory bundle & manifest
├── src/                    # Educational/reference NumPy engine (Milestones 1–5)
│   ├── __init__.py
│   ├── activations.py      # Element-wise sigmoid implementation
│   ├── losses.py           # MSE and Binary Cross-Entropy (BCE) losses
│   ├── backpropagation.py  # Manual chain-rule gradients & numerical gradient checking
│   ├── optimizers.py       # Vanilla gradient descent optimizer
│   ├── training.py         # Full-batch training loop, metrics, and snapshots
│   ├── neuron_analysis.py  # Architecture-independent neuron statistics & similarity
│   ├── network.py          # TransparentMLP and ForwardPass data structures
│   └── inspect_network.py  # Formatting/printing helpers decoupled from model math
├── research/               # PyTorch research engine (Milestone 6+)
│   ├── __init__.py
│   ├── reproducibility.py  # Seed management, CUDA/MPS/CPU fallback, device sync
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── neuron_diagnostics.py # Observational hidden-layer ReLU activity diagnostics
│   │   └── plasticity_metrics.py # AUC, post-start mean, sub-epoch & paired seed stats
│   ├── datasets/
│   │   ├── __init__.py
│   │   ├── mnist.py          # Configurable torchvision MNIST dataset & DataLoader pipeline
│   │   ├── tasks.py          # Generic ContinualTask and TaskSequence abstractions
│   │   ├── permuted_mnist.py # Zero-copy Permuted MNIST continual task generator
│   │   └── label_permuted_mnist.py # Zero-copy Label-Permuted MNIST task generator
│   ├── models/
│   │   ├── __init__.py
│   │   └── mlp.py          # Configurable BaselineMLP (784 -> 256 ReLU -> 10 logits)
│   └── training/
│       ├── __init__.py
│       ├── baseline.py         # Single-task SGD + CrossEntropyLoss loop & checkpoints
│       ├── continual.py        # Sequential continual learning loop, eval matrix & forgetting
│       ├── neuron_recycling.py # Controlled neuron selection, pathway reset & Adam state slices
│       ├── online_interventions.py # M18 4-arm online recycling engine (vanilla/redo/cbp/utility_redundancy)
│       └── plasticity_probe.py # History-and-probe LoP measurement protocol
├── experiments/
│   ├── __init__.py
│   ├── milestone_01.py     # Seeded 2-3-1 forward-pass demonstration
│   ├── milestone_02.py     # Evaluate MSE and BCE on a labelled dataset
│   ├── milestone_03.py     # Compute gradients & verify with central finite differences
│   ├── milestone_04.py     # Full-batch gradient descent validation on XOR
│   ├── milestone_05.py     # Mathematical demo of neuron statistics & similarity matrices
│   ├── milestone_06.py     # Inspect PyTorch environment & MNIST splits (no training)
│   ├── milestone_07.py     # Train & evaluate BaselineMLP on MNIST (supervised baseline)
│   ├── milestone_08.py     # Inspect Permuted MNIST continual task sequence (no training)
│   ├── milestone_09.py     # Sequential Permuted MNIST baseline & forgetting report
│   ├── milestone_10.py     # Sequential Permuted MNIST + neuron activity diagnostics
│   ├── milestone_11.py     # History-and-probe plasticity measurement protocol
│   ├── milestone_12.py     # Protocol validation, sensitivity sweeps & multi-seed runs
│   ├── milestone_13.py     # Controlled candidate calibration across tasks & optimizers
│   ├── milestone_14.py     # Confirmatory n=5 Adam vs. SGD study & neuron diagnostics
│   ├── milestone_15.py     # Paired n=5 4-arm H9 neuron-recycling intervention pilot
│   ├── milestone_16.py     # Crossed 5x5x3 independent-probe phenomenon validation battery
│   └── milestone_18.py     # M19/M20-ready 4-arm comparative intervention driver
└── tests/
    ├── __init__.py
    ├── test_network.py             # Milestone 1 tests (shapes, math, bounds, determinism)
    ├── test_losses.py              # Milestone 2 tests (MSE, BCE, clipping, shapes)
    ├── test_backpropagation.py     # Milestone 3 tests (chain rule, batch mean, grad check)
    ├── test_optimizers.py          # Milestone 4 tests (gradient descent step & validation)
    ├── test_training.py            # Milestone 4 tests (training loop, snapshots, XOR)
    ├── test_neuron_analysis.py     # Milestone 5 tests (stats, cosine, Pearson, 256+ neurons)
    ├── test_reproducibility.py     # Milestone 6 tests (seeding & CPU fallback)
    ├── test_mnist_pipeline.py      # Milestone 6 tests (synthetic offline MNIST pipeline)
    ├── test_baseline_model.py      # Milestone 7 tests (BaselineMLP shapes & logits)
    ├── test_baseline_training.py   # Milestone 7 tests (SGD loop, eval, checkpoints)
    ├── test_tasks.py               # Milestone 8 tests (ContinualTask & TaskSequence)
    ├── test_permuted_mnist.py      # Milestone 8 tests (Permuted MNIST & memory sharing)
    ├── test_sequential_training.py # Milestone 9 tests (sequential loop, matrix, forgetting)
    ├── test_neuron_diagnostics.py  # Milestone 10 tests (activation stats & dormancy)
    ├── test_plasticity_probe.py    # Milestone 11 tests (probe isolation, curves & gaps)
    ├── test_plasticity_metrics.py  # Milestone 12 tests (AUC, sub-epoch, CI & stage filter)
    ├── test_label_permuted_mnist.py # Milestone 13 tests (Label-Permuted MNIST & Adam)
    ├── test_confirmatory_m14.py    # Milestone 14 tests (seed isolation, sign-flip, stats)
    ├── test_neuron_recycling_m15.py # Milestone 15 tests (selection, reset & Adam state slices)
    ├── test_validation_m16.py      # Milestone 16 tests (5-probe uniqueness, resume & figures)
    └── test_online_interventions_m18.py # Milestone 18 tests (4 arms, resume, isolation & math)
```

---

## Installation & Environment Setup (macOS)

Dependencies are listed in [`requirements.txt`](requirements.txt) (`numpy>=2.0.0`, `torch>=2.2.0`, `torchvision>=0.17.0`, `matplotlib>=3.8.0`).

On macOS (Apple Silicon with MPS acceleration or CPU fallback):

```bash
python3 -m pip install -r requirements.txt
```

If using a dedicated virtual environment (note: `.venv/` in this workspace does not include `matplotlib` unless you install `requirements.txt` inside it):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Excluded Heavy Artifacts:** Raw MNIST downloads (`data/`), model weights (`checkpoints/`, `*.pt`, `*.pth`), and compressed hidden-activation tensors (`*.npz`) are omitted from Git via [`.gitignore`](.gitignore). All summary metrics, per-interval/per-epoch CSVs, statistical analyses, and figures are committed under `results/`, and the omitted binary artifacts can be regenerated deterministically by running the corresponding `experiments/milestone_*.py` scripts.

---

## Running the Code

Run the Milestone 1 demonstration:

```bash
python3 -m experiments.milestone_01
```

Run the Milestone 2 loss-evaluation experiment:

```bash
python3 -m experiments.milestone_02
```

Run the Milestone 3 backpropagation and gradient-checking experiment:

```bash
python3 -m experiments.milestone_03
```

Run the Milestone 4 XOR gradient-descent validation experiment:

```bash
python3 -m experiments.milestone_04
```

Run the Milestone 5 neuron-analysis mathematical demonstration:

```bash
python3 -m experiments.milestone_05
```

Run the Milestone 6 MNIST dataset inspection experiment (downloads MNIST to `data/` if missing; does not train a model):

```bash
python3 -m experiments.milestone_06
```

Run the Milestone 7 supervised MNIST baseline training experiment (supports CLI flags such as `--epochs`, `--batch-size`, `--learning-rate`, `--hidden-dim`, `--seed`, `--device`, and `--checkpoint-path`):

```bash
python3 -m experiments.milestone_07
```

Run the Milestone 8 Permuted MNIST continual-task inspection experiment (no model training; writes structured JSON report to `results/milestone_08_task_inspection.json`):

```bash
python3 -m experiments.milestone_08
```

Run the Milestone 9 sequential Permuted MNIST continual-learning baseline (supports CLI flags such as `--num-tasks`, `--epochs-per-task`, `--learning-rate`, `--batch-size`, `--hidden-dim`, `--seed`, and `--device`):

```bash
python3 -m experiments.milestone_09
```

Run the Milestone 10 sequential Permuted MNIST experiment with observational neuron activity diagnostics:

```bash
python3 -m experiments.milestone_10
```

Run the Milestone 11 history-and-probe plasticity measurement protocol:

```bash
python3 -m experiments.milestone_11
```

Run the full offline unit test suite:

```bash
python3 -m unittest discover -s tests -v
```

To also include the optional live MNIST download integration test:

```bash
RUN_MNIST_INTEGRATION=1 python3 -m unittest discover -s tests -v
```

---

## Educational Guide: How This Neural Network Works

### 1. What Is a Multi-Layer Perceptron (MLP)?

A **Multi-Layer Perceptron (MLP)** is a feedforward neural network made of layers of computational units (**neurons**), where every neuron in one layer connects to every neuron in the next layer (a *fully connected* or *dense* network). Data flows strictly forward from inputs to outputs without loops.

Our Milestone 1 network has a deliberately tiny **`2 -> 3 -> 1`** architecture:
- **Input layer (`2` neurons):** Holds the 2 numerical features of each input sample (`x_0`, `x_1`).
- **Hidden layer (`3` neurons):** Combines the inputs into 3 intermediate features (`h_0`, `h_1`, `h_2`) using learned weights, biases, and a nonlinear activation function.
- **Output layer (`1` neuron):** Combines the 3 hidden activations into a single scalar prediction $\hat{y}$.

In [`src/network.py`](src/network.py), this architecture is configured in `TransparentMLP.__init__(input_size=2, hidden_size=3, output_size=1, seed=42)`.

---

### 2. What Weights and Biases Represent

Each connection between two neurons has a **weight**, and each neuron in a hidden or output layer has a **bias**:

- **Weights (`W1`, `W2`):** Control *how strongly* and *in what direction* (positive = excitatory, negative = inhibitory) each incoming signal influences a neuron.
  - $W^{(1)}_{i, j}$ (`W1[i, j]`) is the weight from input neuron $i$ to hidden neuron $j$.
  - $W^{(2)}_{j, k}$ (`W2[j, k]`) is the weight from hidden neuron $j$ to output neuron $k$.
- **Biases (`b1`, `b2`):** Act as an adjustable offset added to a neuron's weighted sum *before* activation. Intuitively, a bias shifts how easy or hard it is for that neuron to activate even when its inputs are zero.
  - $b^{(1)}_j$ (`b1[0, j]`) is the bias of hidden neuron $j$.
  - $b^{(2)}_0$ (`b2[0, 0]`) is the bias of output neuron $0$.

In `TransparentMLP.__init__`, weights are initialized with a seeded `np.random.default_rng(seed)` using Xavier/Glorot normal scaling $\sigma = \sqrt{\frac{2}{n_{\text{in}} + n_{\text{out}}}}$, and biases use small seeded normal values ($\sigma = 0.1$) so their offset effect is clearly visible during forward-pass inspection.

---

### 3. Parameter Dimensions

For a batch of $N$ input samples (for a single example, $N = 1$):

| Symbol | Role | Shape | Mathematical Space | Python Attribute |
| :--- | :--- | :--- | :--- | :--- |
| $X$ | Input data | `(N, 2)` | $\mathbb{R}^{N \times 2}$ | `trace.X` |
| $W^{(1)}$ | Input-to-hidden weights | `(2, 3)` | $\mathbb{R}^{2 \times 3}$ | `network.W1` |
| $b^{(1)}$ | Hidden-layer bias vector | `(1, 3)` | $\mathbb{R}^{1 \times 3}$ | `network.b1` |
| $Z^{(1)}$ | Hidden pre-activations | `(N, 3)` | $\mathbb{R}^{N \times 3}$ | `trace.Z1` |
| $A^{(1)}$ | Hidden activations | `(N, 3)` | $\mathbb{R}^{N \times 3}$ | `trace.A1` |
| $W^{(2)}$ | Hidden-to-output weights | `(3, 1)` | $\mathbb{R}^{3 \times 1}$ | `network.W2` |
| $b^{(2)}$ | Output-layer bias | `(1, 1)` | $\mathbb{R}^{1 \times 1}$ | `network.b2` |
| $Z^{(2)}$ | Output pre-activation | `(N, 1)` | $\mathbb{R}^{N \times 1}$ | `trace.Z2` |
| $\hat{Y}$ | Final prediction | `(N, 1)` | $\mathbb{R}^{N \times 1}$ | `trace.Y_hat` |

Notice why `(1, 3)` and `(1, 1)` are convenient for biases: when $N = 1$, `X @ W1` has shape `(1, 3)`, matching `b1` `(1, 3)` directly; when $N > 1$, NumPy broadcasts axis `0` across all $N$ samples automatically.

---

### 4. How Matrix Multiplication Works in This Network

For a single input sample $x = [x_0, x_1]$ (shape `(1, 2)`), hidden neuron $j \in \{0, 1, 2\}$ computes a weighted sum of both inputs plus its bias:

$$z^{(1)}_j = x_0 W^{(1)}_{0, j} + x_1 W^{(1)}_{1, j} + b^{(1)}_j$$

Writing this for all 3 hidden neurons simultaneously is a single matrix multiplication plus bias addition:

$$Z^{(1)} = X W^{(1)} + b^{(1)}$$

With concrete shapes:

$$\underbrace{(1, 2)}_{X} \;\times\; \underbrace{(2, 3)}_{W^{(1)}} \;+\; \underbrace{(1, 3)}_{b^{(1)}} \;=\; \underbrace{(1, 3)}_{Z^{(1)}}$$

The inner dimensions (`2` and `2`) match and sum out, leaving `1` row (the sample) and `3` columns (one value per hidden neuron).

Similarly, the output neuron computes a weighted sum of the 3 hidden activations $a^{(1)}_0, a^{(1)}_1, a^{(1)}_2$:

$$z^{(2)}_0 = a^{(1)}_0 W^{(2)}_{0, 0} + a^{(1)}_1 W^{(2)}_{1, 0} + a^{(1)}_2 W^{(2)}_{2, 0} + b^{(2)}_0$$

In matrix form:

$$\underbrace{(1, 3)}_{A^{(1)}} \;\times\; \underbrace{(3, 1)}_{W^{(2)}} \;+\; \underbrace{(1, 1)}_{b^{(2)}} \;=\; \underbrace{(1, 1)}_{Z^{(2)}}$$

In [`src/network.py`](src/network.py), Python's `@` operator performs these exact matrix multiplications:

```python
Z1 = X @ self.W1 + self.b1
...
Z2 = A1 @ self.W2 + self.b2
```

---

### 5. Pre-Activation vs. Activation

Each layer performs two distinct operations:

1. **Pre-activation ($Z$):** The linear transformation $Z = X W + b$. Because it is purely linear, stacking multiple linear layers without anything in between would collapse into a single linear function.
2. **Activation ($A$):** A nonlinear function $\sigma(Z)$ applied element-wise to $Z$. Nonlinearity gives a multi-layer network the ability to represent curved, non-linear relationships and lets different neurons specialize.

---

### 6. How Sigmoid Works

The **logistic sigmoid** function maps any real number $z \in (-\infty, +\infty)$ smoothly into the open interval $(0, 1)$:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

Key properties:
- When $z = 0$, $\sigma(0) = \frac{1}{1 + 1} = 0.5$.
- When $z \gg 0$ (large positive), $e^{-z} \to 0$, so $\sigma(z) \to 1$.
- When $z \ll 0$ (large negative), $e^{-z}$ grows huge, so $\sigma(z) \to 0$.
- Because extreme negative values cause $e^{-z}$ to overflow floating-point limits, [`src/activations.py`](src/activations.py) evaluates $z \ge 0$ as $\frac{1}{1 + e^{-z}}$ and $z < 0$ using the algebraically equivalent $\frac{e^z}{1 + e^z}$, where $e^z \in (0, 1)$ never overflows.

---

### 7. Complete Forward-Propagation Sequence

Putting every step together, `TransparentMLP.forward(x)` in [`src/network.py`](src/network.py) executes:

1. **Normalize input:**
   $$X \in \mathbb{R}^{N \times 2}$$
   ```python
   X = self._validate_input(x)
   ```
2. **Hidden pre-activation:**
   $$Z^{(1)} = X W^{(1)} + b^{(1)}$$
   ```python
   Z1 = X @ self.W1 + self.b1
   ```
3. **Hidden activation:**
   $$A^{(1)} = \sigma(Z^{(1)})$$
   ```python
   A1 = sigmoid(Z1)
   ```
4. **Output pre-activation:**
   $$Z^{(2)} = A^{(1)} W^{(2)} + b^{(2)}$$
   ```python
   Z2 = A1 @ self.W2 + self.b2
   ```
5. **Final prediction:**
   $$\hat{Y} = \sigma(Z^{(2)})$$
   ```python
   Y_hat = sigmoid(Z2)
   ```

All five arrays (`X`, `Z1`, `A1`, `Z2`, `Y_hat`) are returned in an immutable `ForwardPass` object (and cached on `network.last_forward`) so inspection tools or future visualization layers can query exact values directly from the Python engine.

---

## Milestone 2: Loss Functions (`src/losses.py`)

### 1. What Is a Loss Function?

A **loss function** $L(Y, \hat{Y})$ is a scalar measure of how wrong a model's predictions $\hat{Y}$ are compared to the true target labels $Y$:

- **Smaller loss** means the predictions are closer to the ground truth.
- **Larger loss** means the predictions are farther from the ground truth.
- Loss functions live outside the network class (`src/losses.py`) because they evaluate *output quality* rather than performing forward computation.

---

### 2. Prediction vs. Loss

It is important not to confuse a **prediction** with a **loss**:

- **Prediction ($\hat{y}$):** Produced by the network during forward propagation (`network.forward(X).Y_hat`). With a sigmoid output neuron, $\hat{y} \in (0, 1)$ represents the model's estimated probability that the input belongs to class `1`.
- **Loss ($L(y, \hat{y})$):** Computed *after* forward propagation by comparing the prediction $\hat{y}$ against the known true label $y$. A single forward pass produces $\hat{y}$ even without labels; computing a loss requires both $y$ and $\hat{y}$.

---

### 3. Mean Squared Error (MSE): Derivation and Intuition

**Mean Squared Error** measures the average squared vertical distance between true values $y_i$ and predicted values $\hat{y}_i$ over $N$ samples:

1. Start from the per-sample residual (error):
   $$e_i = y_i - \hat{y}_i$$
2. Square each residual so positive and negative errors do not cancel out, and larger errors are penalized quadratically:
   $$e_i^2 = (y_i - \hat{y}_i)^2$$
3. Average across all $N$ examples so the scale does not depend on batch size:
   $$\text{MSE}(Y, \hat{Y}) = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2$$

In [`src/losses.py`](src/losses.py):

```python
squared_errors = (y_true_arr - y_pred_arr) ** 2
return float(np.mean(squared_errors))
```

**Intuition:** MSE treats predictions as continuous numbers. An error of `0.6` produces $0.6^2 = 0.36$, whereas an error of `0.3` produces $0.3^2 = 0.09$ (four times smaller).

---

### 4. Binary Cross-Entropy (BCE): Derivation and Intuition

For binary labels $y_i \in \{0, 1\}$, we can treat the sigmoid output $\hat{y}_i \in (0, 1)$ as the predicted probability $P(y_i = 1 \mid x_i) = \hat{y}_i$, and therefore $P(y_i = 0 \mid x_i) = 1 - \hat{y}_i$.

Using the **Bernoulli probability mass function**, the likelihood assigned to the true label $y_i$ is:

$$P(y_i \mid x_i) = \hat{y}_i^{y_i} (1 - \hat{y}_i)^{1 - y_i}$$

- When $y_i = 1$, this simplifies to $\hat{y}_i$.
- When $y_i = 0$, this simplifies to $1 - \hat{y}_i$.

Taking the negative logarithm turns products across independent samples into sums and converts maximizing likelihood into minimizing loss (**negative log-likelihood**):

$$-\log P(y_i \mid x_i) = -\left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$

Averaging over $N$ samples gives **Binary Cross-Entropy (BCE)**:

$$\text{BCE}(Y, \hat{Y}) = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$

---

### 5. Why BCE Is Useful for Binary Classification

Although MSE can still be evaluated on binary targets, BCE is the standard loss for binary classification with sigmoid outputs because:

1. **Probabilistic meaning:** BCE directly measures the cross-entropy (KL divergence up to a constant) between the true Bernoulli distribution $y_i$ and the predicted probability $\hat{y}_i$.
2. **Strong penalty for confident mistakes:** Because $-\log(p) \to +\infty$ as $p \to 0^+$, predicting $\hat{y} = 0.001$ when $y = 1$ yields a huge BCE ($\approx 6.91$), whereas MSE caps the error at $(1 - 0.001)^2 \approx 0.998$.
3. **Better optimization behavior (preview for Milestone 3):** When combined with a sigmoid output layer, BCE avoids the flat gradient plateau that MSE suffers when a sigmoid neuron is saturated in the wrong direction.

---

### 6. Numerical Stability and Clipping

In floating-point arithmetic, $\log(0)$ evaluates to $-\infty$ (and `0.0 * -inf` produces `NaN`). This happens if $\hat{y}_i = 0$ when $y_i = 1$, or $\hat{y}_i = 1$ when $y_i = 0$.

To guarantee finite, well-defined losses at all probability boundaries—and avoid floating-point cancellation when evaluating `1.0 - (1.0 - eps)` near `1.0`—[`src/losses.py`](src/losses.py) clips both $\hat{y}$ and $1 - \hat{y}$ into $[\varepsilon, 1 - \varepsilon]$ with $\varepsilon = 10^{-12}$ before taking logarithms:

```python
p_pos = np.clip(y_pred_arr, eps, 1.0 - eps)
p_neg = np.clip(1.0 - y_pred_arr, eps, 1.0 - eps)
per_sample_bce = -(
    y_true_arr * np.log(p_pos)
    + (1.0 - y_true_arr) * np.log(p_neg)
)
return float(np.mean(per_sample_bce))
```

This preserves exact behavior for normal predictions while bounding extreme edge cases cleanly.

---

## Milestone 3: Backpropagation and Gradient Calculation (`src/backpropagation.py`)

### 1. What Is a Derivative?

A **derivative** $\frac{df}{dx}$ measures the instantaneous sensitivity of an output $f(x)$ to a tiny change in a single input variable $x$:

$$\frac{df}{dx} = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}$$

- If $\frac{\partial L}{\partial w} > 0$, slightly increasing weight $w$ **increases** the loss $L$.
- If $\frac{\partial L}{\partial w} < 0$, slightly increasing weight $w$ **decreases** the loss $L$.
- Its magnitude $|\frac{\partial L}{\partial w}|$ tells us *how strongly* that parameter currently affects the loss.

---

### 2. What Is a Gradient?

A **gradient** generalizes the derivative to a function of multiple variables (all weights and biases in our network). Collecting every partial derivative gives the gradient arrays matching each parameter's exact shape:

$$\nabla_{W^{(1)}} L = \frac{\partial L}{\partial W^{(1)}}, \quad \nabla_{b^{(1)}} L = \frac{\partial L}{\partial b^{(1)}}, \quad \nabla_{W^{(2)}} L = \frac{\partial L}{\partial W^{(2)}}, \quad \nabla_{b^{(2)}} L = \frac{\partial L}{\partial b^{(2)}}$$

Each entry $(i, j)$ in `dW1` holds $\frac{\partial L}{\partial W^{(1)}_{i,j}}$—the slope of the loss with respect to that exact connection.

---

### 3. The Chain Rule

Our loss $L$ depends on first-layer weights $W^{(1)}$ through a chain of compositions:

$$W^{(1)} \;\longrightarrow\; Z^{(1)} \;\longrightarrow\; A^{(1)} \;\longrightarrow\; Z^{(2)} \;\longrightarrow\; \hat{Y} \;\longrightarrow\; L$$

The **chain rule** lets us multiply local derivatives step by step from the output back to any earlier variable:

$$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial u} \cdot \frac{\partial u}{\partial x}$$

Instead of re-deriving one giant formula for every weight, backpropagation caches the error signal at each layer and passes it backward one step at a time.

---

### 4. How Backpropagation Works

While **forward propagation** moves left-to-right computing activations ($X \to Z^{(1)} \to A^{(1)} \to Z^{(2)} \to \hat{Y} \to L$), **backpropagation** moves right-to-left computing how much each layer's pre-activation $Z$ and parameters $(W, b)$ contributed to $L$:

1. Compute output-layer pre-activation error `dZ2`.
2. Use `dZ2` and `A1` to compute `dW2` and `db2`.
3. Propagate `dZ2` backward through $W^{(2)}$ to get `dA1`.
4. Multiply by the sigmoid derivative to get hidden pre-activation error `dZ1`.
5. Use `dZ1` and `X` to compute `dW1` and `db1`.

---

### 5. Derivation of the Sigmoid + BCE Output Gradient

For a single sample with binary label $y \in \{0, 1\}$, sigmoid prediction $\hat{y} = \sigma(z^{(2)})$, and BCE loss $\ell = -\left[y \log(\hat{y}) + (1 - y) \log(1 - \hat{y})\right]$:

1. Differentiate BCE with respect to $\hat{y}$:
   $$\frac{\partial \ell}{\partial \hat{y}} = -\frac{y}{\hat{y}} + \frac{1 - y}{1 - \hat{y}} = \frac{\hat{y} - y}{\hat{y}(1 - \hat{y})}$$
2. Differentiate sigmoid $\hat{y} = \sigma(z^{(2)})$ with respect to $z^{(2)}$:
   $$\frac{\partial \hat{y}}{\partial z^{(2)}} = \hat{y}(1 - \hat{y})$$
3. Multiply them via the chain rule—the $\hat{y}(1 - \hat{y})$ denominator and numerator **cancel out cleanly**:
   $$\frac{\partial \ell}{\partial z^{(2)}} = \frac{\hat{y} - y}{\hat{y}(1 - \hat{y})} \cdot \hat{y}(1 - \hat{y}) = \hat{y} - y$$

For a batch of $N$ samples where total loss is the mean $L = \frac{1}{N} \sum_{n=1}^{N} \ell_n$:

$$\text{dZ2} = \frac{\partial L}{\partial Z^{(2)}} = \frac{\hat{Y} - Y}{N}$$

In [`src/backpropagation.py`](src/backpropagation.py):

```python
dZ2 = (Y_hat - Y) / float(batch_size)
```

From `dZ2` (shape `(N, 1)`), since $Z^{(2)} = A^{(1)} W^{(2)} + b^{(2)}$:

$$\text{dW2} = \frac{\partial L}{\partial W^{(2)}} = (A^{(1)})^T \, \text{dZ2}, \qquad \text{db2} = \frac{\partial L}{\partial b^{(2)}} = \sum_{n=1}^{N} \text{dZ2}_n$$

```python
dW2 = A1.T @ dZ2
db2 = np.sum(dZ2, axis=0, keepdims=True)
```

---

### 6. Propagating Gradients Through the Hidden Layer

Next, pass the error backward from $Z^{(2)}$ through $W^{(2)}$ into the hidden activations $A^{(1)}$:

$$\text{dA1} = \frac{\partial L}{\partial A^{(1)}} = \text{dZ2} \, (W^{(2)})^T$$

Then multiply element-wise by the local derivative of sigmoid $A^{(1)} = \sigma(Z^{(1)})$, which is $\sigma'(Z^{(1)}) = A^{(1)} (1 - A^{(1)})$:

$$\text{dZ1} = \frac{\partial L}{\partial Z^{(1)}} = \text{dA1} \odot A^{(1)} \odot (1 - A^{(1)})$$

Finally, since $Z^{(1)} = X W^{(1)} + b^{(1)}$, compute the first-layer parameter gradients:

$$\text{dW1} = \frac{\partial L}{\partial W^{(1)}} = X^T \, \text{dZ1}, \qquad \text{db1} = \frac{\partial L}{\partial b^{(1)}} = \sum_{n=1}^{N} \text{dZ1}_n$$

In [`src/backpropagation.py`](src/backpropagation.py):

```python
dA1 = dZ2 @ W2.T
dZ1 = dA1 * A1 * (1.0 - A1)
dW1 = X.T @ dZ1
db1 = np.sum(dZ1, axis=0, keepdims=True)
```

Because `dZ2` was already divided by $N$, every gradient (`dW2`, `db2`, `dW1`, `db1`) is consistently averaged over the batch.

---

### 7. Backpropagation vs. Gradient Descent

These two concepts are frequently confused, so we keep them strictly separate in code:

- **Backpropagation (`src/backpropagation.py`):** *Measures* the gradients ($\frac{\partial L}{\partial W}, \frac{\partial L}{\partial b}$) using the chain rule. It leaves every weight and bias completely untouched.
- **Gradient Descent (future Milestone 4):** *Uses* those gradients to actually update weights and biases (e.g., $W \leftarrow W - \eta \, \nabla_W L$).

---

### 8. Numerical Gradient Checking

Manual chain-rule derivations are easy to get subtly wrong (a missing `1/N`, a wrong transpose, or a dropped activation derivative). To mathematically verify every single parameter gradient, [`src/backpropagation.py`](src/backpropagation.py) implements **central finite differences** in `numerical_gradient_check`:

$$\frac{\partial L}{\partial w} \approx \frac{L(w + \varepsilon) - L(w - \varepsilon)}{2\varepsilon}, \qquad \varepsilon = 10^{-6}$$

For each of the 13 scalar parameters in our `2 -> 3 -> 1` network (`6` in `W1`, `3` in `b1`, `3` in `W2`, `1` in `b2`), we:
1. Perturb that single scalar by $+\varepsilon$ and evaluate BCE via forward propagation.
2. Perturb it by $-\varepsilon$ and evaluate BCE again.
3. Restore the original parameter value immediately.
4. Compare the numerical estimate against the analytical gradient from `backpropagate`, reporting both maximum absolute error and maximum relative error and failing if tolerances (`abs_tol=1e-7`, `rel_tol=1e-6`) are exceeded.

---

## Milestone 4: Gradient Descent and Training Loop (`src/optimizers.py`, `src/training.py`)

### 1. Full-Batch Gradient Descent

Once backpropagation supplies $\nabla_\theta L$, **gradient descent** updates each parameter $\theta \in \{W^{(1)}, b^{(1)}, W^{(2)}, b^{(2)}\}$ in the direction opposite to its gradient:

$$\theta \leftarrow \theta - \eta \, \nabla_\theta L$$

where $\eta > 0$ is the **learning rate**. In [`src/optimizers.py`](src/optimizers.py), `GradientDescentOptimizer.step(network, gradients)` applies `param -= self.learning_rate * grad` directly in-place across all four tensors after validating finiteness and matching shapes.

### 2. Full-Batch Training Loop & Post-Update Metrics

[`src/training.py`](src/training.py) implements `train(network, x, y_true, optimizer, epochs, snapshot_interval, threshold)`:

1. **Epoch 0 (Pre-training baseline):** Evaluates initial BCE loss, accuracy (at `threshold=0.5`), initial predictions, and stores an independent parameter snapshot.
2. **Each epoch `1..epochs`:**
   - Computes analytical gradients via `backpropagate`.
   - Applies one full-batch update via `optimizer.step`.
   - Evaluates forward propagation on the **updated** parameters and records end-of-epoch `loss`, `accuracy`, total L2 `gradient_norm`, and per-parameter gradient norms.
   - Saves independent `.copy()` parameter snapshots at `snapshot_interval` and at the final epoch so historical snapshots are never mutated by later updates.

### 3. XOR Validation Experiment (`experiments/milestone_04.py`)

To validate that forward propagation, BCE loss, manual backpropagation, and gradient descent work together on a non-linearly-separable problem, `experiments/milestone_04.py` trains the existing `2 -> 3 -> 1` sigmoid MLP (`seed=42`) on the 4-example XOR truth table:

- **Hyperparameters:** `learning_rate = 1.0`, `epochs = 5000`, `threshold = 0.5`, `snapshot_interval = 1000`.
- **Outcome:** Loss decreases from `0.702648` (`50.00%` accuracy) to `0.002106` (`100.00%` accuracy), with all 4 XOR inputs classified correctly.
- **Scope Note:** XOR is purely an educational synthetic validation test of our training pipeline, not a benchmark or research conclusion.

---

## Milestone 5: General-Purpose Neuron Activity Analysis Infrastructure (`src/neuron_analysis.py`)

### 1. Why This Is Infrastructure, Not a Research Experiment

A 3-hidden-neuron MLP evaluated on 4 XOR examples is far too small to draw meaningful conclusions about neuron redundancy or loss of plasticity. Milestone 5 builds general-purpose, architecture-independent analysis tools in [`src/neuron_analysis.py`](src/neuron_analysis.py) that accept any 2D hidden activation matrix $A \in \mathbb{R}^{N \times H}$ (for any sample count $N \ge 1$ and hidden width $H \ge 1$, tested up to $H \ge 256$), completely independent of optimizers and training loops.

### 2. Module Architecture

- **`analyze_activations(activations, threshold=0.5) -> NeuronAnalysisResult`:** Pure matrix entry point; copies `activations` and computes `NeuronActivationStats`, `cosine_similarity`, and `pearson_correlation`.
- **`compute_neuron_statistics(activations, threshold=0.5)`:** Per-neuron descriptive statistics.
- **`compute_cosine_similarity_matrix(activations)`:** $H \times H$ pairwise cosine similarity.
- **`compute_pearson_correlation_matrix(activations)`:** $H \times H$ pairwise Pearson correlation.
- **`analyze_mlp_activations(network, x, threshold=0.5)`:** Convenience wrapper that calls `network.forward(x)`, extracts `ForwardPass.A1`, and passes it to `analyze_activations` without altering network weights or biases.

### 3. Mathematical Definitions

For hidden neuron $j \in \{0, \dots, H-1\}$ with column vector $a_j = A_{:, j} \in \mathbb{R}^N$:

- **Mean activation:**
  $$\mu_j = \frac{1}{N} \sum_{n=1}^{N} A_{n, j}$$
- **Population standard deviation (`ddof=0`):**
  $$\sigma_j = \sqrt{\frac{1}{N} \sum_{n=1}^{N} (A_{n, j} - \mu_j)^2}$$
- **Minimum & Maximum:**
  $$\min_j = \min_{n} A_{n, j}, \qquad \max_j = \max_{n} A_{n, j}$$
- **Active fraction (default $\tau = 0.5$):**
  $$f_j(\tau) = \frac{1}{N} \sum_{n=1}^{N} \mathbf{1}[A_{n, j} > \tau]$$
  *(Descriptive only: low active fraction does not automatically label a neuron as dormant.)*
- **Cosine similarity ($H \times H$):**
  $$\text{cos}(i, j) = \frac{a_i \cdot a_j}{\|a_i\|_2 \, \|a_j\|_2}$$
- **Pearson correlation ($H \times H$):**
  $$r(i, j) = \frac{(a_i - \mu_i) \cdot (a_j - \mu_j)}{\|a_i - \mu_i\|_2 \, \|a_j - \mu_j\|_2}$$

### 4. Edge-Case & Symmetry Decisions

- **Zero-norm vectors (Cosine similarity):** When $\|a_i\|_2 = 0$ or $\|a_j\|_2 = 0$, the angle is mathematically undefined, so `cos[i, j]` is set to `NaN` (including `cos[i, i] = NaN`) rather than `0.0`, avoiding division-by-zero warnings and avoiding misleadingly treating a zero vector as orthogonal to itself or active neurons.
- **Constant vectors (Pearson correlation):** Any constant neuron (where $\max_n A_{n, j} = \min_n A_{n, j}$, guarded via `np.ptp(A, axis=0) == 0.0` against floating-point mean rounding residuals) has zero variance, so its entire Pearson row/column—including the diagonal—is set to `NaN`.
- **Diagonal & symmetry:** Valid neurons have exact diagonal `1.0` in both matrices, off-diagonal valid entries are clipped to `[-1.0, 1.0]`, and matrices are symmetrized (`0.5 * (M + M.T)`) so `M == M.T` holds exactly.
- **Returned arrays:** All arrays in `NeuronAnalysisResult` and `NeuronActivationStats` are independent copies; mutating inputs or exported copies never alters stored results or network state.

---

## Milestone 6: PyTorch Research Environment & MNIST Data Pipeline (`research/`)

### 1. Why Transition to PyTorch (and Role of `src/`)

- **Why PyTorch (`research/`):** Studying neuron redundancy and loss of plasticity in continual learning requires wider networks (e.g., hundreds of hidden units), multi-task image benchmarks like MNIST, mini-batch `DataLoader` pipelines, and fast hardware execution (Apple Silicon MPS / GPU / CPU).
- **Role of the NumPy engine (`src/`):** Preserved completely intact as our transparent educational and mathematical reference implementation (forward propagation, losses, manual chain-rule backpropagation, finite-difference checks, and matrix-level activation analysis).

### 2. Reproducibility & Device Handling (`research/reproducibility.py`)

- `set_seed(seed=42, deterministic=True, device="auto")` seeds Python `random`, NumPy, and PyTorch (`torch.manual_seed`, `torch.mps.manual_seed` when MPS is available, and `torch.cuda.manual_seed_all` + cuDNN deterministic flags **only** when CUDA is available).
- `resolve_device("auto")` picks `cuda` if available, else Apple Silicon `mps` if available, and falls back cleanly to `cpu` without requiring a GPU.
- **Deterministic tradeoff & limitations:** Enabling `torch.use_deterministic_algorithms(True, warn_only=True)` improves run-to-run consistency on the same machine, may modestly impact throughput, and uses `warn_only=True` so Apple Silicon MPS kernels without deterministic variants warn rather than crashing. Seeded runs do **not** guarantee bit-identical results across different hardware backends, operating systems, or PyTorch versions.

### 3. MNIST Data Pipeline (`research/datasets/mnist.py`)

- Uses the conventional MNIST split (`60,000` training images, `10,000` test images across 10 digit classes `0..9`), stored locally in `data/` (`DEFAULT_DATA_DIR`).
- Configured via `MNISTConfig` (`batch_size`, optional `test_batch_size`, `shuffle_train=True`, `shuffle_test=False` by default, `normalize=True`, `seed=42`, `num_workers=0`, `download=True`).
- `build_mnist_transform(normalize=True)` applies `ToTensor()` (scaling `uint8` `[0, 255]` to `float32` `[0.0, 1.0]` with shape `(1, 28, 28)`) followed by `Normalize((0.1307,), (0.3081,))`, producing normalized pixel values in `[-0.4242, +2.8215]` (train mean `-0.0001`, std `1.0000`).
- `load_mnist(config)` returns an `MNISTDataBundle` exposing both the underlying `Dataset` objects and `DataLoader` objects (with a seeded CPU `torch.Generator` for reproducible training shuffling).

### 4. Scope, Limitations, and Tests

- **Scope:** Infrastructure and dataset inspection (`experiments/milestone_06.py`) only—no model training, continual learning, plasticity loss measurement, or neuron recycling yet.
- **Tests:** `tests/test_reproducibility.py` and `tests/test_mnist_pipeline.py` run offline using synthetic datasets and mocks (so regular `unittest` runs never require downloading MNIST), alongside an optional `RUN_MNIST_INTEGRATION=1` integration test.

---

## Milestone 7: PyTorch MLP Baseline Training on MNIST (`research/models/`, `research/training/`)

### 1. Model Architecture (`research/models/mlp.py`)

`BaselineMLP` is a configurable single-hidden-layer PyTorch MLP returning **raw class logits** (not softmax probabilities):

- **Input:** Flattens `(B, 1, 28, 28)` MNIST images (or accepts `(B, 784)`) into `(B, 784)`.
- **Hidden layer:** `nn.Linear(784, hidden_dim)` (`hidden_dim=256` default) followed by `nn.ReLU()`.
- **Output layer:** `nn.Linear(hidden_dim, 10)` returning `(B, 10)` logits (`203,530` trainable parameters at default width).

### 2. Training Pipeline, Loss, and Optimizer (`research/training/baseline.py`)

- **Loss & Optimizer:** `nn.CrossEntropyLoss()` (which expects raw logits) and `torch.optim.SGD(model.parameters(), lr=learning_rate)`.
- **Configurable parameters (`BaselineTrainingConfig` & `experiments/milestone_07.py` CLI):** `epochs` (`5`), `batch_size` (`64`), `test_batch_size` (`256`), `learning_rate` (`0.05`), `hidden_dim` (`256`), `seed` (`42`), `device` (`auto`, `cpu`, `mps`, `cuda`), `deterministic` (`True`), and `checkpoint_path` (`checkpoints/milestone_07_mnist_mlp.pt`).
- **Training vs. Evaluation:** `train_one_epoch` uses `model.train()` with `optimizer.zero_grad()`, `loss.backward()`, and `optimizer.step()`, accumulating sample-weighted loss and accuracy across all mini-batches using detached scalars (never retaining computation graphs). `evaluate_model` uses `model.eval()` and `torch.no_grad()`, ensuring test data never triggers gradient updates.

### 3. Timing, Throughput, and Hardware Limitations

- **Asynchronous GPU/MPS synchronization:** `synchronize_device(device)` runs before and after each epoch's training loop and evaluation loop (never per-batch) so wall-clock durations capture queued GPU/MPS work accurately.
- **Separated timings & throughput:** `train_duration_sec` and `eval_duration_sec` are measured separately. `train_samples_per_sec` equals `train_samples / train_duration_sec` and strictly **excludes** evaluation time.
- **Comparison limitation:** Absolute timings and throughput depend strongly on hardware, OS, thermal throttling, PyTorch/MPS driver versions, and DataLoader host overhead, so they should not be compared directly across different machines or backends.

### 4. Checkpointing & Baseline Verification Results

- **Checkpointing:** `save_checkpoint` writes CPU-detached `model_state_dict`, `model_config`, `training_config`, `final_metrics`, and `seed` using plain built-in Python types so `load_checkpoint(..., weights_only=True)` loads safely. Local `checkpoints/` files are git-ignored via `.gitignore`.
- **Observed `milestone_07.py` run (`device=mps`, `epochs=5`, `lr=0.05`, `batch_size=64`, `seed=42`):**
  - Initial (Epoch 0): `train_loss=2.3194`, `train_acc=14.64%`, `test_loss=2.3185`, `test_acc=14.54%`.
  - Final (Epoch 5): `train_loss=0.0661`, `train_acc=98.13%`, `test_loss=0.0751`, `test_acc=97.70%`.
  - Timings: `total_train_time=14.464s` (`20,740.7 samples/s`), `total_eval_time=5.167s` (including `3.710s` initial eval), `total_elapsed=19.631s`.
- **Tests:** All `56` offline tests across Milestones 1–7 pass (`1` optional live MNIST download integration test skipped unless `RUN_MNIST_INTEGRATION=1`).

---

## Milestone 8: Continual Learning Task Framework (`research/datasets/tasks.py`, `research/datasets/permuted_mnist.py`)

### 1. Generic Task & Sequence Abstractions (`research/datasets/tasks.py`)

- **`ContinualTask`:** Immutable task descriptor exposing `task_id`, `task_index`, `train_dataset`, `test_dataset`, `classes`, `image_shape`, `transform_info`, `metadata`, `task_config`, `make_dataloaders(...)`, and `to_metadata_dict()`.
- **`TaskSequence`:** Validated, ordered task stream supporting `len()`, iteration, integer/slice indexing, string `task_id` lookup, containment checks, and metadata serialization. Designed so future benchmarks (such as class-split tasks like Split MNIST) plug into the exact same interface without redesigning the stream.

### 2. Permuted MNIST (`research/datasets/permuted_mnist.py`)

- **Task 0:** Preserves original MNIST pixel ordering (`[0, ..., 783]`, `is_identity=True`).
- **Tasks `1..num_tasks-1`:** Each task applies a deterministic, distinct random permutation over the `784` pixel indices generated via `np.random.SeedSequence([seed, task_index, salt])` and verified unique via SHA-256 permutation digests.
- **Zero-copy index transform:** `PermutedImageDataset` references the shared base MNIST train/test `Dataset` objects (no full-dataset copies in memory) and transforms each image via `image.reshape(-1)[permutation].reshape(orig_shape)` while preserving `(1, 28, 28)` shape, `float32` dtype, and integer labels `0..9`. Both train and test splits of task `t` share the identical permutation.

### 3. Research Documentation & Structured Results

- Research records are maintained under [`docs/research/`](docs/research/research_question.md): [`research_question.md`](docs/research/research_question.md), [`methodology.md`](docs/research/methodology.md), and [`decisions.md`](docs/research/decisions.md).
- `python3 -m experiments.milestone_08` verifies all 9 task-framework checks and saves [`results/milestone_08_task_inspection.json`](results/milestone_08_task_inspection.json).
- **Tests:** `64` offline unit tests across Milestones 1–8 pass (`2` optional live MNIST integration tests skipped unless `RUN_MNIST_INTEGRATION=1`). No continual-learning training or plasticity experiments are implemented yet.

---

## Milestone 9: Sequential Continual Learning Baseline (`research/training/continual.py`)

### 1. Sequential Protocol & Cross-Task Evaluation

- Trains a single freshly initialized `BaselineMLP(784 -> 256 ReLU -> 10)` sequentially across a `TaskSequence` (`PermutedMNIST`, tasks `0..4`) with `CrossEntropyLoss` and `SGD(lr=0.05)` (`5` epochs/task, `batch_size=64`, `seed=42`), never resetting weights between tasks.
- Evaluates every task's test set after each stage to build a `(T, T)` `accuracy_matrix` and `loss_matrix`, explicitly tagging entries as `past`, `current`, or `future` (never interpreting unseen future task scores as retention).
- Measures descriptive forgetting via $F_i = \max_{k \ge i} A_{k,i} - A_{T,i}$ (`compute_forgetting_metrics`), strictly separated from loss-of-plasticity claims.
- Archives non-overwriting per-stage checkpoints (`checkpoints/<experiment_id>/`) and structured results (`raw_metrics.json`, `summary.json`, `accuracy_matrix.csv` under `results/<experiment_id>/`).

### 2. Pilot Baseline Results (`milestone_09_20261129T093659Z_seed42`, `device=mps`)

- Immediate post-task test accuracy on Tasks `0..4`: `97.69%`, `97.80%`, `97.90%`, `97.79%`, `97.66%`.
- Final accuracy after Task 4 across Tasks `0..4`: `82.09%`, `92.99%`, `94.51%`, `96.59%`, `97.66%` (`92.77%` seen mean).
- Prior-task forgetting: `F_0=+15.60%`, `F_1=+4.81%`, `F_2=+3.39%`, `F_3=+1.20%` (`+6.25%` mean across Tasks `0..3`).
- **Tests:** `68` offline unit tests across Milestones 1–9 pass (`2` optional live MNIST integration tests skipped unless `RUN_MNIST_INTEGRATION=1`).

---

## Milestone 10: Neuron Activity Diagnostics During Sequential Learning (`research/analysis/neuron_diagnostics.py`)

### 1. Diagnostic Protocol & Metrics

- **Observational design:** After each completed sequential stage, the stage checkpoint is loaded into `eval()` + `torch.no_grad()` mode and evaluated on fixed, deterministically sampled `1,000`-example test subsets per task (`sampling_seed=42`, labels ignored, never used for training).
- **Per-neuron metrics (`256` hidden ReLU neurons):** `mean_activation`, population `std_activation` (`ddof=0`), `activation_rate` (fraction `> 0`), operational dormancy indicator `is_dormant` (`activation_rate <= dormancy_threshold`, `0.01` default), `nonzero_count`, `min_activation`, `median_activation`, and `max_activation`.
- **Saved artifacts (`results/<experiment_id>/diagnostics/`):** `neuron_metrics.csv` (6,400 rows across 5 stages × 5 eval tasks × 256 neurons), `layer_summaries.json`, and compressed `.npz` `(1000, 256)` `float32` activation matrices with `sample_indices`.

### 2. Pilot Observations & Interpretation Safeguards (`milestone_10_20261129T094848Z_seed42`)

- **Observed activity:** Dormant neuron counts (`<= 1%` activation rate) remained `0–5` out of `256` (`0.00%–1.95%`), while current-task mean activation rate shifted from `0.5189` (Task 0) to `0.3614` (Task 4). Total diagnostic overhead was `0.885s` (`1.12%` of training time).
- **Critical disclaimers:**
  - Dormancy is an operational threshold and is **not** equivalent to redundancy.
  - Activation is **not** equivalent to usefulness.
  - These diagnostics do **not** establish loss of plasticity (LoP), nor do they establish a causal relationship between dormant neurons and LoP.
  - Test-set activation diagnostics are strictly observational and must not influence model training.
- **Tests:** `73` offline unit tests across Milestones 1–10 pass (`2` optional live MNIST integration tests skipped unless `RUN_MNIST_INTEGRATION=1`).

---

## Milestone 11: Loss-of-Plasticity Measurement Protocol (`research/training/plasticity_probe.py`)

### 1. History-and-Probe Protocol

- **History Sequence:** `H0..H4` Permuted MNIST (`history_seed=42`, `5` epochs/task, `784 -> 256 ReLU -> 10`, `SGD(lr=0.05)`).
- **Probe Task:** Dedicated `permuted_mnist_probe` (`probe_seed=10042`, `sha256=470077d38c94...`) distinct from all 5 history permutations and never used during history training.
- **Paired Comparison:** After each stage `H_k`, an isolated copy of `H_k`'s checkpoint (`experienced`) and a newly initialized `BaselineMLP` (`fresh_reference`, `fresh_init_seed=42`) are trained independently for `5` epochs on `permuted_mnist_probe` using identical mini-batch order (`probe_seed=10042`). Global RNG states are restored after each stage's probe block so history training is completely unperturbed.

### 2. Pilot Results & Safeguards (`milestone_11_20261129T100321Z_seed42`, `device=mps`)

- **Git traceability:** Launched on clean commit `9a15dec52b8bc38ae1b3d6959cbb183c91b2c921` (`working_tree_clean=True`).
- **Fresh reference (`seed=42`):** `9.19%` → `97.69%` (`gain=+88.50%`, `final_loss=0.0749`; epochs to `0.90/0.95/0.97` = `1/2/4`).
- **Experienced probe (`H0..H4`):** Final accuracy `97.86%–98.12%` (`+0.17` to `+0.43 pp` gap vs. fresh; gains `+83.48%`–`+85.96%`; epochs to `0.97` = `2`).
- **Artifacts:** Saved `raw_metrics.json`, `summary.json`, `probe_learning_curves.csv`, `probe_stage_comparison.csv`, and `accuracy_matrix.csv` under `results/milestone_11_20261129T100321Z_seed42/`.
- **Scope note:** A positive or negative fixed-budget gap over a short 5-task pilot does not establish or refute general loss of plasticity.
- **Tests:** `77` offline unit tests across Milestones 1–11 pass (`2` optional live MNIST integration tests skipped unless `RUN_MNIST_INTEGRATION=1`).

---

## Milestone 12: Plasticity Protocol Validation & Experimental Sensitivity (`research/analysis/plasticity_metrics.py`)

### 1. Audit & Metrics Framework

- **Code & Protocol Audit:** Fixed missing `torch.mps` / `torch.cuda` RNG save/restore in `_on_stage_complete` (`research/training/plasticity_probe.py`), added `probe_stage_indices` selection, and verified checkpoint/history isolation across M9–M11.
- **Disambiguated Metrics (`research/analysis/plasticity_metrics.py`):** Normalized trapezoidal `auc_accuracy`, `post_start_mean_accuracy` (excluding Epoch-0 baseline shifts), `epoch_1_accuracy`, `evaluate_sub_epoch_probe` (`steps 0..938`), `final_loss`, `not_reached`-safe `epochs_to_threshold`, and Student-$t$ paired seed summaries (explicitly flagged exploratory for `n < 5`).

### 2. Validation & Sensitivity Findings (`milestone_12_20261129T113816Z_validation`, `device=mps`)

- **Budget Truncation (`B=1..5` on M11 `seed=42`):** Experienced-minus-fresh accuracy separation compresses from `+1.93 pp` mean (`B=1`) down to `+0.28 pp` mean (`B=5`), exposing strong Epoch-5 ceiling saturation.
- **Sub-Epoch Check (`steps 0..938`):** Both `m11_H0` (`85.04%`) and `m11_H4` (`83.24%`) exceed `fresh_seed42` (`77.20%`) within `25` mini-batches, while `H4` exhibits a transient `-1.80 pp` early lag vs. `H0` at `step=25` that disappears by `step=400`.
- **Sensitivity Runs (`seed=42`):** Tightening capacity (`hidden_dim=64`, `5` tasks) triples prior-task forgetting (`6.25% -> 18.57%`) and shrinks `H4` Epoch-5 probe gap to `+0.00 pp`; extending history (`10` tasks, `w=256`, probing `H0, H4, H9`) raises forgetting to `20.12%` and narrows `H9` probe gap to `+0.09 pp` while Epoch-0 probe loss climbs to `6.2942`.
- **Exploratory Multi-Seed Pairs (`n=3`: `seeds 42, 43, 44`, `probe_seed=10042`):** At `H4` (`exp - fresh`), `epoch1_accuracy_pct = +1.61 ± 0.66 pp`, `auc_accuracy_pct = +0.97 ± 0.35 pp`, `final_accuracy_pct = +0.23 ± 0.05 pp`, `final_loss = -0.0116 ± 0.0024`, and `learning_gain_pct = -2.06 ± 2.58 pp` (baseline-capped confound; `n=3` is exploratory only, no significance claimed).
- **Report:** Full validation report in [`docs/research/milestone_12_validation_report.md`](docs/research/milestone_12_validation_report.md).
- **Tests:** `82` offline unit tests across Milestones 1–12 pass (`2` optional live MNIST integration tests skipped unless `RUN_MNIST_INTEGRATION=1`).

---

## Milestone 13: Plasticity Benchmark Calibration (`experiments/milestone_13.py`)

### 1. Candidate Infrastructure & Pilot Design

- **Alternative Regime & Optimizer Support:** Added `LabelPermutedMNIST` (`research/datasets/label_permuted_mnist.py`) and shared `create_optimizer` / `optimizer_name` (`"sgd" | "adam"`) across `baseline.py`, `continual.py`, `plasticity_probe.py`, and `plasticity_metrics.py`.
- **Bounded Controlled Pilots (`seed=42`, `device=mps`, `milestone_13_20261129T122747Z_calibration`):**
  - **Candidate A (`candA_perm20_sgd`, `20` tasks, `SGD lr=0.05`):** `63.18%` history mean / `36.34%` forgetting; `H19` probe remained slightly above fresh (`97.72%` vs. `97.69%`, `+0.03 pp` final, `+0.68 pp` post-start mean) at `1054.63s` (`+20.3s` sub-epoch).
  - **Candidate B (`candB_labelperm10_sgd`, `10` tasks, `SGD lr=0.05`):** `16.83%` history mean / `89.81%` forgetting; Epoch-0 class anti-alignment (`0.27%` accuracy, `14.47` loss at `H4`) mixed with positive `fc1` Epoch-1 transfer (`+1.24 pp` at `H9`) and `-0.14 pp` Epoch-5 gap (`507.97s` + `17.4s` sub-epoch).
  - **Candidate C (`candC_perm10_adam`, `10` tasks, `Adam lr=0.001`):** `56.79%` history mean / `45.21%` forgetting; monotonic degradation across `H0 -> H4 -> H9` (`ep1_gap: +0.11 -> -1.04 -> -2.13 pp`, `auc_gap: +0.23 -> -0.22 -> -0.97 pp`, `post_start_mean_gap: +0.02 -> -0.84 -> -1.34 pp`, `final_gap: -0.07 -> -0.43 -> -0.57 pp`, `final_loss_gap: +0.0080 -> +0.0222 -> +0.0386`, `ep_to_0.97: 2 -> 5 -> 5` vs. `2` fresh; `step=25`: `62.55%` vs. `84.76%` fresh) in `567.65s` (`+23.6s` sub-epoch).
- **Recommendation & Proposed Protocol:** Adopts **`10`-task Permuted MNIST + `Adam(lr=0.001)`** (paired with `SGD lr=0.05` control) as the primary calibrated benchmark candidate for `n >= 5` confirmatory runs and neuron diagnostics in Milestone 14 prior to any neuron recycling.
- **Report:** Full 20-section calibration study and proposed confirmatory protocol in [`docs/research/milestone_13_benchmark_calibration_report.md`](docs/research/milestone_13_benchmark_calibration_report.md).
- **Tests:** `86` offline unit tests across Milestones 1–13 pass (`2` optional live MNIST integration tests skipped unless `RUN_MNIST_INTEGRATION=1`).

### Milestone 14 (Confirmatory Plasticity Validation & Neuron Correlates)
- **Preregistered Experiment ([`milestone_14_confirmatory_protocol.md`](docs/research/milestone_14_confirmatory_protocol.md)):** Tested `n = 5` new independent replicates (excluding M13 `seed=42`) on `10`-task Permuted MNIST (`BaselineMLP 784->256->10`) for primary **`Adam(lr=0.001)`** and matched **`SGD(lr=0.05)`** control, isolating all 7 randomness sources (`model_init`, `perm`, `data_order`, `probe_perm`, `probe_shuffle`, `fresh_init`, fresh optimizer) and evaluating `H0, H4, H9` without intervention.
- **Confirmatory Results (`results/milestone_14_20261129_confirmatory/`):**
  - **Primary Endpoint (`H9 Adam ep1_gap_pp`):** `-2.788 +/- 0.399 pp` (`95% CI [-3.284, -2.292]`, `t = -15.62, df = 4, p = 0.0001`, exact `2^5` sign-flip `p = 0.0625`, `5/5` negative replicates, `H9 - H0` progression `-2.976 +/- 0.155 pp`). `Adam` replicates all failed to reach `97%` probe accuracy within 5 epochs at `H9` (`fresh = 2 epochs`, `exp = not_reached` in `5/5`; `step=25`: `62.69%` vs. `85.52%` fresh).
  - **Matched `SGD(lr=0.05)` Control & Optimizer Contrast:** `SGD` remained positive at `H9` (`ep1_gap = +1.606 +/- 0.279 pp`, `p = 0.0002`, `5/5` positive); paired `Adam - SGD` difference at `H9` was `-4.394 +/- 0.335 pp` (`t = -29.37, p < 0.0001`).
  - **Observational Neuron Correlates:** Under `Adam`, `unseen_probe` effective rank fell monotonically (`36.25 -> 13.02 -> 6.22`), `fc1` L2 norm grew (`1.58 -> 3.42 -> 4.87`), `fc1.bias` drifted negative (`-0.009 -> -0.251`), mean probe activation rose (`0.67 -> 3.30`), cosine similarity increased (`0.325 -> 0.537`), and `current_task` operational dormancy (`<=1%`) rose (`7.81% -> 31.48% -> 24.22%`), whereas `SGD` held stable effective rank (`~64–65`) and near-zero dormancy (`0.23% -> 1.64%`). Within-stage cross-replicate neuron correlations (`n = 5`) were inconclusive and hypothesis-generating only.
- **Report:** Full 27-section report in [`docs/research/milestone_14_confirmatory_report.md`](docs/research/milestone_14_confirmatory_report.md).
- **Tests:** `90` offline unit tests pass across Milestones 1–14 (`2` optional live MNIST integration tests skipped unless `RUN_MNIST_INTEGRATION=1`).

### Milestone 15 (Controlled Neuron Recycling Intervention Pilot)
- **Preregistered Protocol ([`milestone_15_intervention_protocol.md`](docs/research/milestone_15_intervention_protocol.md)):** Reused M14's `5` verified `Adam(lr=0.001)` `H9` checkpoints (`source_checkpoint_verified_unchanged=True`), branching each replicate cleanly into `Arm A (baseline)`, `Arm B (random, k=26)`, `Arm C (dormancy <= 1% on 1,000 historical train samples, strict no-relaxation)`, and `Arm D (similarity top-5 |Pearson r|, k=26)`.
- **Intervention Results (`results/milestone_15_20261130_intervention/`, `923.2s` active across 20 arms on `mps`):**
  - **Primary Endpoint (`similarity - baseline` Ep5 Probe Accuracy):** `+0.208 +/- 0.224 pp` (`95% CI [-0.070, +0.486]`, `t = +2.08, p = 0.1062`, exact sign-flip `p = 0.1250`, `4/5` positive) — small and non-significant at `n = 5`, recovering `~21%` of M14's `H9` vs. fresh gap.
  - **Early Plasticity vs. Random:** `Ep1` probe accuracy improved cleanly for both `similarity` (`+0.614 +/- 0.272 pp`, `5/5` pos, `p = 0.0072`) and `random` (`+0.316 +/- 0.241 pp`, `p = 0.0426`), and `random` reached `+0.248 +/- 0.079 pp` (`p = 0.0021`) at `Ep5`; however `similarity - random` showed zero final advantage (`-0.040 pp`, `p = 0.6815`).
  - **Retention Advantage:** `similarity` lost `~3.6x` less historical accuracy immediately (`-0.668 pp` vs. `random -2.420 pp`) and preserved **`+1.962 +/- 1.207 pp` better post-probe retention than `random`** (`5/5` reps, `p = 0.0220`).
  - **Dormancy Limitation:** Pooled Tasks `0..9` activation rates never fell below `3.5%`, leaving `eligible = 0/256` across all `5/5` replicates (`vs. 71–84 / 256` dormant on Task `9` alone).
- **Report:** Full 29-section report in [`docs/research/milestone_15_intervention_report.md`](docs/research/milestone_15_intervention_report.md).
- **Tests:** `97` offline unit tests pass across Milestones 1–15 (`2` optional live MNIST integration tests skipped unless `RUN_MNIST_INTEGRATION=1`).

### Milestone 16 (Phenomenon Validation & Characterization of History-Associated Plasticity Deficits)
- **Preregistered Protocol ([`milestone_16_protocol.md`](docs/research/milestone_16_protocol.md)):** Paused recycling interventions and evaluated all `5` verified M14 `Adam(lr=0.001)` history replicates at `H0`, `H4`, and `H9` (`15` source checkpoints unchanged) across `5` independently generated Permuted MNIST probe tasks (`75` experienced + `25` paired fresh `5`-epoch runs + sub-epoch checks, `4,342.1s ≈ 72.4 min` on `mps`, peak RSS `723.3 MB`).
- **Validation Results (`results/milestone_16_20261130_validation/`):**
  - **Primary Endpoint (`H9` 5-Probe Mean Epoch-1 Gap across `n=5` Histories):** **`-2.626 +/- 0.314 pp`** (`95% CI [-3.016, -2.235]`, `t = -18.68, p = 0.000048`, exact sign-flip `p = 0.0625`, `5/5` negative replicates: `[-2.820, -2.590, -3.050, -2.388, -2.280]`).
  - **Cross-Stage & Probe Robustness:** Deficit grew monotonically (`H0: -0.120` → `H4: -1.651` → `H9: -2.626 pp` at `Ep1`; `-0.058 -> -0.508 -> -0.833 pp` at `Ep5`), with **`25/25` (`100%`)** of crossed cells negative at both `H4` and `H9` (`Ep1` and `Ep5`), `16/25` `H9` runs failing to reach `97%` (`vs. 0/25` fresh), and `step=25` lag (`62.32%` vs. `84.76%` fresh) paired with `6.3x` higher Epoch-0 loss (`14.72` vs. `2.32`).
- **Classification:** **Outcome A — Robust operational deficit** within `BaselineMLP` + `Adam(lr=0.001)` + Permuted MNIST.
- **Report & Figures:** Full 17-section report in [`docs/research/milestone_16_report.md`](docs/research/milestone_16_report.md) and 3 diagnostic plots in [`results/milestone_16_20261130_validation/figures/`](results/milestone_16_20261130_validation/figures/fig1_adaptation_trajectories_by_stage.png).
- **Tests:** `100` offline unit tests pass across Milestones 1–16 (`2` optional live MNIST integration tests skipped unless `RUN_MNIST_INTEGRATION=1`).

### Milestone 17 (Research Transition, Targeted Method Audit & Intervention Protocol)
- **Planning & Protocol Document ([`milestone_17_transition_and_protocol.md`](docs/research/milestone_17_transition_and_protocol.md)):** Audited M1–M16 reusable components, verified primary-source specifications for **Vanilla Backprop**, **ReDo** (`Sokar et al. 2023`, `arXiv:2302.12902`), **CBP** (`Dohare et al. 2024`, `Nature 632` / `arXiv:2306.13812`), and activation-similarity pruning/recycling overlap, locked our composite **Utility + Redundancy-Proxy** selection score (`P_i = 0.5(1 - u_tilde) + 0.5 R_tilde`, outgoing `fc2 = 0`, Adam slice clears), and established the two-stage (`n=2` pilot `M19` -> `n=5` confirmatory `M20`) comparative protocol and execution roadmap (`M18–M21`) without altering code or historical results.
- **Tests:** Existing offline suite verified unchanged (`100` passed, `2` optional live MNIST integration tests skipped unless `RUN_MNIST_INTEGRATION=1`).

### Milestone 18 (Online Four-Arm Intervention Implementation & Verification)
- **Implementation Modules ([`online_interventions.py`](research/training/online_interventions.py), [`neuron_recycling.py`](research/training/neuron_recycling.py), [`experiments/milestone_18.py`](experiments/milestone_18.py)):** Implemented, integrated, and offline-verified all four locked comparative arms (`vanilla`, `redo`, `cbp`, `utility_redundancy`) with `kaiming_relu` incoming weight reinit, zeroed `fc1.bias` & outgoing `fc2.weight[:, i]`, Adam slice moment resets preserving surviving `step`, `intervention_events.csv` + full-cadence `interval_accounting.csv`, atomic stage resume (`intervention_resume_state.pt`), and M9–M16 collision-free `pilot` / `confirmatory` seed planning. Full MNIST runs are intentionally deferred to M19 (`pilot`) and M20 (`confirmatory`).
- **Implementation Report:** [`docs/research/milestone_18_implementation_report.md`](docs/research/milestone_18_implementation_report.md).
- **Tests:** `107` offline unit tests pass across Milestones 1–18 (`7` new tests in [`tests/test_online_interventions_m18.py`](tests/test_online_interventions_m18.py); `2` optional live MNIST integration tests skipped unless `RUN_MNIST_INTEGRATION=1`).

### Milestone 19 (Controlled `n = 2` Four-Arm Intervention Pilot)
- **Pilot Execution ([`results/milestone_pilot_20261130T161223Z/`](results/milestone_pilot_20261130T161223Z/manifest.json)):** Executed `python3 -u -m experiments.milestone_18 --cohort pilot --num-replicates 2 --resume` (`ce71895`, `mps`, `6,194.2s ≈ 103.2 min`) across all `8` arm-replicates (`0` failures, `0` non-finite metrics) and verified `1.202s` `--resume` caching with byte-identical `manifest.json`.
- **Pilot Findings *(Descriptive `n = 2`, Non-Confirmatory)*:** `ReDo` triggered `13,504`/`13,322` resets (`~11.9x` higher turnover than `CBP` `1,131` and `Utility + Redundancy` `1,128`); `CBP` vs. `Utility + Redundancy` diverged cleanly (`2–12 / 1,128` positional matches, `234–239` vs. `171–173` unique units recycled). `H9` 3-probe `Ep1` gaps averaged `vanilla -2.92`, `redo -1.25`, `cbp -1.83`, `utility_redundancy -1.37 pp`, paired with `seen_tasks_mean` retention of `54.61%`, `32.51%`, `44.03%`, and `38.97%`.
- **Report & Verdict:** [`docs/research/milestone_19_pilot_report.md`](docs/research/milestone_19_pilot_report.md) (`PASS` — ready for M20 pending explicit authorization).

### Milestone 20 (Confirmatory `n = 5` Comparative Four-Arm Study)
- **Confirmatory Execution ([`results/milestone_20_confirmatory/`](results/milestone_20_confirmatory/manifest.json)):** Executed all `4 arms × 5 replicates = 20` confirmatory runs sequentially per arm at commit `c1bc88f4e9d7dcc67fbb48aed0576a48b22ac113` (`15,143s ≈ 4h 12m` on `mps`, `0` failures, `0` non-finite metrics, `0` seed/hash collisions across M9–M19, byte-identical `--resume` verified in `1.065s`).
- **Confirmatory Results (`H9`, `n = 5`):** `Utility + Redundancy` beat `Vanilla` by **`+1.168 ± 0.225 pp`** (`Ep1`, $p = 0.00031$) and beat matched-budget `CBP` (`1,128` vs. `1,131` resets) by **`+0.495 ± 0.125 pp`** (`Ep1`, $p = 0.00090$, `5/5` pos) and **`+0.258 ± 0.066 pp`** (`AUC`, $p = 0.00092$), reaching `>=97%` on `15/15` runs vs. `12/15` (`CBP`) and `3/15` (`Vanilla`). However, rotating across `232–243` unique units (`vs. 165–188` in `CBP`) traded `-5.898 ± 3.542 pp` historical `seen_tasks_mean` vs. `CBP` ($p = 0.0204$) while remaining `+5.687 pp` higher than `ReDo` ($p = 0.0033$, `13,734` resets).
- **Reports:** [`docs/research/milestone_20_confirmatory_report.md`](docs/research/milestone_20_confirmatory_report.md) & consolidated [`docs/research/paper_writing_dossier.md`](docs/research/paper_writing_dossier.md).
