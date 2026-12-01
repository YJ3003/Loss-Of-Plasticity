# Research & Implementation Decisions Log

## Decision 1 — Dual Codebase (`src/` NumPy Reference + `research/` PyTorch Engine)
- **Milestone:** 6
- **Decision:** Keep Milestones 1–5 untouched under `src/` and introduce PyTorch infrastructure in a separate `research/` package.
- **Rationale:** Preserves an auditable, zero-autograd mathematical reference while allowing scalable MNIST and continual-learning experiments on larger widths (`256+` neurons) and hardware accelerators.
- **Alternatives Considered:** Rewriting `src/` in PyTorch (rejected because it would erase the educational from-scratch reference).

## Decision 2 — Portable `weights_only=True` Checkpoints
- **Milestone:** 7
- **Decision:** Save CPU-detached state dictionaries and plain Python built-in types (`str`, `int`, `float`, `bool`, `list`, `dict`) in checkpoints instead of pickled dataclasses or `Path` objects.
- **Rationale:** Ensures `torch.load(..., weights_only=True)` succeeds across PyTorch 2.6+ without security warnings or device-deserialization errors on CPU-only machines.

## Decision 3 — Synchronize GPU/MPS Only Around Epoch/Eval Boundaries
- **Milestone:** 7
- **Decision:** Call `synchronize_device` before and after `train_one_epoch` and `evaluate_model` rather than on every mini-batch.
- **Rationale:** Captures asynchronous MPS/CUDA execution accurately in wall-clock timings without artificially throttling mini-batch pipelining.

## Decision 4 — Index-Based `PermutedImageDataset` Sharing Base Datasets
- **Milestone:** 8
- **Decision:** Implement Permuted MNIST via a lightweight wrapper (`PermutedImageDataset`) holding a reference to the shared base MNIST train/test `Dataset` and a 784-element `int64` index tensor (`image.reshape(-1)[perm].reshape(orig_shape)`), rather than building `784 x 784` permutation matrices or copying `60,000` images per task.
- **Rationale:** Avoids $O(T \cdot N \cdot D)$ memory duplication and avoids $O(D^2)$ matrix multiplication overhead while preserving exact shapes, dtypes, and labels.
- **Alternatives Considered:** Pre-materializing permuted tensors for every task in RAM (rejected due to memory growth with task count) or constructing dense `784 x 784` permutation matrices (unnecessary memory/compute).

## Decision 5 — Per-Task Permutation Seeding via `SeedSequence([seed, task_index, salt])`
- **Milestone:** 8
- **Decision:** Derive Task `0` as the explicit identity permutation and Task `t > 0` from `np.random.SeedSequence([seed, task_index, salt])` checked against SHA-256 digests of prior permutations.
- **Rationale:** Guarantees that Task `t`'s permutation is reproducible even when `num_tasks` changes (e.g., tasks `0..2` remain identical between 3-task and 5-task configs) and prevents collisions with Task `0` or earlier tasks.
- **Alternatives Considered:** Drawing sequentially from a single RNG (works for fixed `num_tasks`, though still valid; `SeedSequence` additionally makes individual task IDs self-contained and extensible).

## Decision 6 — Unified `ContinualTask` and `TaskSequence` Abstractions
- **Milestone:** 8
- **Decision:** Include explicit `classes`, `image_shape`, `transform_info`, `metadata`, and `task_config` fields on `ContinualTask`, and enforce unique `task_id` and sequential `task_index` in `TaskSequence`.
- **Rationale:** Supports index-transformed benchmarks (Permuted MNIST) immediately while naturally accommodating class-subset benchmarks (such as Split MNIST) in future milestones without redesigning the task stream API.

## Decision 7 — Consistent End-of-Epoch Training Evaluation & Preserved Online Metrics
- **Milestone:** 9
- **Decision:** Default `eval_train_end_of_epoch=True` in `SequentialTrainingConfig`, evaluating `train_loss`/`train_accuracy` on frozen end-of-epoch weights alongside `test_loss`/`test_accuracy`, while also storing `online_train_loss`/`online_train_accuracy` and isolating `train_duration_sec` strictly to `train_one_epoch`.
- **Rationale:** Ensures `train_loss`/`train_accuracy` and `test_loss`/`test_accuracy` reflect the exact same model state without distorting training throughput calculations.

## Decision 8 — Timestamped Non-Overwriting Experiment Directories & Failed-Run Preservation
- **Milestone:** 9
- **Decision:** Assign each sequential experiment a collision-free `experiment_id` (`milestone_09_<UTC_TIMESTAMP>_seed<seed>`), writing `raw_metrics.json`, `summary.json`, and `accuracy_matrix.csv` under `results/<experiment_id>/` and per-stage checkpoints under `checkpoints/<experiment_id>/`, with `try ... except` persistence of `status="failed"` records.
- **Rationale:** Prevents accidental overwriting of prior runs or Milestone 7's single-task checkpoint and guarantees complete research traceability even on failed runs.

## Decision 9 — Checkpoint-Loaded Hook-Based Activation Collection (`eval()` + `no_grad()`)
- **Milestone:** 10
- **Decision:** Collect hidden ReLU activations in `research/analysis/neuron_diagnostics.py` by loading each stage's saved checkpoint inside the `on_stage_complete` callback and capturing `model.activation` outputs via a temporary PyTorch forward hook under `eval()` + `torch.no_grad()`.
- **Rationale:** Guarantees by construction that diagnostics cannot alter the live training model, gradients, optimizer state, or training trajectory (matching Milestone 9's exact accuracy matrix), while validating that diagnostics operate directly on stage checkpoints.

## Decision 10 — Flattened CSV + Layer JSON + Compressed `.npz` Activation Storage
- **Milestone:** 10
- **Decision:** Save per-neuron records in `diagnostics/neuron_metrics.csv` (`6,400` rows for 5×5×256), layer summaries/metadata in `diagnostics/layer_summaries.json`, and sampled `(1000, 256)` `float32` activation matrices in compressed `.npz` archives (`diagnostics/activations/stage_XX_eval_YY.npz`, git-ignored via `*.npz`).
- **Rationale:** Supports both immediate tabular tracking of individual neurons across stages/tasks and future offline redundancy/similarity analysis without bloating JSON logs or repository diffs.

## Decision 11 — Fixed Fresh Reference Seed & RNG State Isolation for Probing
- **Milestone:** 11
- **Decision:** Keep the fresh reference model initialization seed fixed (`fresh_init_seed=42`, `fresh_seed_mode="fixed"`) across all history stages while instantiating a brand-new `BaselineMLP` and `SGD` optimizer at every stage, and snapshot/restore Python, NumPy, and PyTorch CPU RNG states around each stage's probe block.
- **Rationale:** Holds the fresh reference baseline constant across stages without reusing trained weights, ensures both conditions see identical probe batch order (`probe_seed=10042`), and guarantees probing has zero effect on subsequent history tasks `H_{k+1}`.

## Decision 12 — Git Repository Initialization & Ignoring Generated Artifacts
- **Milestone:** 11
- **Decision:** Initialize Git (`main`) with `data/`, `checkpoints/`, `results/`, `*.npz`, `.venv/`, `__pycache__/`, `*.tmp`, and `*.log` in `.gitignore`, committing code/docs prior to launching `milestone_11` and recording `commit_hash`, `working_tree_clean`, and `changes_present_at_launch` via `get_git_reproducibility_info`.
- **Rationale:** Enables exact commit-level code traceability for experiments while preserving historical outputs on disk and keeping generated artifacts from dirtying the working tree.

## Decision 13 — Accelerator RNG State Isolation & Multi-Metric Plasticity Framework
- **Milestone:** 12
- **Decision:** Save and restore `torch.mps` / `torch.cuda` RNG states around isolated stage probes in `research/training/plasticity_probe.py`, add `probe_stage_indices` for targeted long-horizon probing, and adopt `research/analysis/plasticity_metrics.py` (`post_start_mean_accuracy`, normalized trapezoidal `auc_accuracy`, sub-epoch batch checks, `final_loss`, and explicit `not_reached` threshold comparisons) as primary metrics over baseline-capped `learning_gain`.
- **Rationale:** M12 auditing revealed Epoch-0 initial-accuracy/loss shifts confound `final - initial` gain (`-2.06 ± 2.58 pp` despite faster adaptation and lower final loss), Epoch-5 probes compress near `97.7%–98.1%`, and accelerator RNG state was previously unsaved across probes.

## Decision 14 — Gate Milestone 13 Interventions Behind an LoP-Inducing Regime
- **Milestone:** 12
- **Decision:** Defer neuron recycling / Continual Backpropagation (CBP) interventions until experiments target a regime with clear unmitigated plasticity loss, rather than M11's 5-task `width=256` Permuted MNIST pilot where experienced checkpoints remain `>=` fresh (`+0.23 ± 0.05 pp` across `n=3` seeds at `H4`).
- **Rationale:** Evaluating recycling when the baseline experiences no net accuracy deficit cannot measure plasticity recovery. M12 sensitivity runs confirm increasing forgetting (`18.57%` at `width=64`; `20.12%` at `10` tasks) monotonically shrinks the probe lead (`-> +0.00 pp` and `+0.09 pp`).

## Decision 15 — Reject Label-Permuted MNIST & 20-Task SGD as Primary; Select 10-Task Permuted MNIST + `Adam(lr=0.001)`
- **Milestone:** 13
- **Decision:** Select **`10`-task Permuted MNIST with `Adam(lr=0.001)` (`hidden_dim=256`, probing `H0, H4, H9` plus Epoch-1 sub-epoch steps)** as the primary calibrated candidate benchmark (paired with `10`-task Permuted MNIST `SGD(lr=0.05)` as matched control), and propose `n >= 5` independent confirmatory seeds with decoupled `probe_perm_seed` / `probe_shuffle_seed` before implementing neuron recycling.
- **Rationale:** In controlled M13 pilots (`seed=42`), `20`-task Permuted MNIST `SGD` still avoided net LoP (`+0.03 pp` Epoch-5, `+0.68 pp` post-start mean at `H19`, `1074.9s`), and `10`-task Label-Permuted MNIST `SGD` suffered severe Epoch-0 class anti-alignment (`0.27%` accuracy, `14.47` loss) confounding early vs. late probe gaps. Conversely, switching only the optimizer to `Adam(lr=0.001)` produced clean monotonic operational plasticity loss across `H0 -> H4 -> H9` (`ep1_gap: +0.11 -> -1.04 -> -2.13 pp`; `post_start_mean_gap: +0.02 -> -0.84 -> -1.34 pp`; `final_loss_gap: +0.0080 -> +0.0222 -> +0.0386`; `step=25`: `62.55%` vs. `84.76%` fresh) without label-inversion confounds in `591.2s` per seed.

## Decision 16 — Adopt Preregistered 7-Source Seed Isolation & Establish Baseline LoP Regime Before M15 Interventions
- **Milestone:** 14
- **Decision:** Preregister and enforce `7`-source seed decoupling across `n=5` new independent replicates (`M14_MASTER_SEED=14000`, strictly excluding M13 `seed=42`), adopt `H9 Adam exp - fresh` Epoch-1 accuracy gap as the confirmatory primary endpoint, and clear `10`-task Permuted MNIST `Adam(lr=0.001)` (with `SGD(lr=0.05)` control) as the validated baseline for Milestone 15 intervention studies.
- **Rationale:** All `5/5` confirmatory `Adam` replicates reproduced negative probe adaptation at `H9` (`ep1_gap = -2.79 ± 0.40 pp`, $t = -15.62, p = 0.0001$; `final_gap = -1.00 ± 0.24 pp`; `0.97` threshold `not_reached` in `5/5`), contrasting starkly against `5/5` positive gaps in matched `SGD` controls (`+1.61 ± 0.28 pp`). While observational `fc1` norm inflation (`4.87` vs. `1.26`), negative bias drift (`-0.251`), current-task dormancy (`24–31%`), and unseen-probe rank collapse (`36.2 -> 6.2`) co-occurred under `Adam`, causal attribution awaits controlled M15 interventions.

## Decision 17 — Transition from One-Shot H9 Recycling to Online Task-Boundary Recycling & Weight-Scale Controls
- **Milestone:** 15
- **Decision:** Enforce strict no-relaxation on pooled historical dormancy (`eligible=0/256` at `<=1%` across Tasks `0..9`), report similarity vs. random retention asymmetry and primary endpoint non-significance (`+0.21 ± 0.22 pp`, $p = 0.106$) neutrally, and target **continuous between-task recycling + weight-norm controls (`L2` / Shrink-and-Perturb)** in Milestone 16 rather than tuning one-shot `H9` heuristics post hoc.
- **Rationale:** One-shot `k=26` (`10.16%`) recycling at `H9` left `~90%` of large-norm weights untouched (`Ep0` loss `17.6–19.6`), yielded small early gains (`+0.32–0.61 pp` at Ep 1) without surpassing `random` on final probe accuracy (`-0.04 pp`, $p = 0.68$), yet proved `similarity` cuts retention loss substantially vs. `random` (`-0.67 pp` vs. `-2.42 pp` immediately; `+1.96 pp` better post-probe, `5/5` reps, $p = 0.022$). Pooling `10` distinct permuted tasks hid `28–33%` Task-9 dormancy, showing why task-boundary online recycling and norm regularizers are needed next.

## Decision 18 — Classify M16 as Outcome A (Regime-Specific Robust Operational Deficit) & Prioritize Mechanistic / Budget Characterization
- **Milestone:** 16
- **Decision:** Classify Milestone 16 conservatively under **Outcome A — Robust operational deficit** within `BaselineMLP(784->256->10)`, `10`-task Permuted MNIST, and `Adam(lr=0.001)` (`H9` 5-probe mean Epoch-1 gap `-2.626 ± 0.314 pp`, `25/25` negative blocks at `H4` and `H9` across both Ep 1 and Ep 5), while strictly refraining from claiming universal Loss of Plasticity or neuron redundancy, and prioritize longer-budget (`15–20` epoch) and mechanistic weight-norm/head-reset ablations (`M17`) before restarting recycling heuristics.
- **Rationale:** Evaluating `5` independent unseen probes ruled out single-probe fluke explanations (`probe_0..probe_4` means spanned `-2.25` to `-2.90 pp` at Ep 1 and `-0.62` to `-1.02 pp` at Ep 5 with `0/25` sign reversals). Because early loss shock (`14.72` vs. `2.32` fresh; `-22.44 pp` at `step=25`) and residual Ep 5 gap (`-0.833 pp`; `64%` missing `0.97` vs. `0%` fresh) are robustly established, diagnosing the optimization/norm driver first directly guides effective interventions.

## Decision 19 — Transition Directly to Comparative Online Recycling Benchmarks (`M18–M20`) Under Preregistered `4`-Arm Protocol
- **Milestone:** 17
- **Decision:** Lock a time-boxed `4`-arm online sequential continual-learning comparison protocol (`Vanilla Backprop`, `ReDo-style tau=0.025`, `CBP eta=0.99/m=500/rho=1e-4`, and `Proposed Utility + Redundancy alpha=0.5/rho=1e-4`) on the M14/M16-validated `10`-task Permuted MNIST `Adam(lr=0.001)` benchmark (`3`-probe multi-probe battery at `H0, H4, H9`), deferring additional mechanistic LoP validation unless confirmatory comparative results warrant follow-up.
- **Rationale:** M14 and M16 already validated a reproducible, probe-general operational deficit in this regime (`25/25` negative blocks), whereas M15 showed one-shot `H9` resetting on `10%` of weights misses continuous online dynamics (`ReDo` / `CBP` zero outgoing weights and clear Adam moments online during sequential training). Locking exact primary-source baselines (`Sokar et al. 2023`, `Dohare et al. 2024`), separating `n=2` pilot (`M19`) from `n=5` confirmatory (`M20`), and framing correlation as a statistical proxy prevents repeated validation delays and avoids post-hoc algorithm tuning.

## Decision 20 — Targeted Minimal Extension & Exact Resume Persistence for M18 Online Arms
- **Milestone:** 18
- **Decision:** Keep M15's legacy dormancy/linear-default API intact by extending `reset_hidden_neurons` with opt-in `init_mode="kaiming_relu"`, `zero_bias=True`, and `zero_outgoing=True` rather than building a generic layer-graph system; isolate online intervention math, rolling training windows, interval accounting, and bit-identical atomic stage resume (`intervention_resume_state.pt`) inside `research/training/online_interventions.py` and `experiments/milestone_18.py`; defer all live MNIST execution to `M19` (`pilot`) and `M20` (`confirmatory`).
- **Rationale:** Minimal opt-in flags eliminate any risk of mutating historical M1–M17 modules or behaviors while delivering exact Sokar et al. (`ReDo`), Dohare et al. (`CBP`), and `Utility + Redundancy` semantics on `BaselineMLP`. Preserving PyTorch's per-Parameter scalar `step` during Adam slice resets avoids corrupting bias correction for surviving units, and interval-level accounting (`0`-replacement steps included) guarantees full visibility during the upcoming M19 pilot check.

## Decision 21 — Approve M19 Pilot (`PASS`) & Preserve Locked M17 Parameters for M20 Confirmatory Study
- **Milestone:** 19
- **Decision:** Accept Milestone 19 (`n = 2` pilot, bundle `milestone_pilot_20261130T161223Z`, `8/8` completed, `0` failures/NaNs, verified `--resume` identity) as **`READY FOR M20`** without modifying preregistered hyperparameters, selection criteria, or source code, and schedule `M20` (`n = 5` confirmatory, `~4.3–4.5 hours` on `mps`) only after explicit authorization while reporting effective turnover and historical retention alongside plasticity.
- **Rationale:** Although `ReDo` (`tau=0.025`) resets `~11.9x` more units (`13,504`/`13,322`) than `CBP` (`1,131`) and `Utility + Redundancy` (`1,128`) and drops `~22.1 pp` retention vs. `vanilla`, this reflects the primary-source Sokar et al. rule faithfully rather than a software defect. Preserving pre-committed M17 definitions avoids post-hoc tuning bias, and `CBP` vs. `Utility + Redundancy` already exhibit clean mechanistic separation (`2–12 / 1,128` positional matches, `234–239` vs. `171–173` unique units recycled) at matched replacement volume.

## Decision 22 — Report Matched-Budget Plasticity Gain Alongside Verified Retention Trade-Off (`M20`) & Defer Post-Hoc Sweeps
- **Milestone:** 20
- **Decision:** Publish Milestone 20 (`n = 5` confirmatory, `results/milestone_20_confirmatory/`, `20/20` complete, `0` deviations) neutrally with both confirmed results: (1) `Utility + Redundancy` significantly beats both `Vanilla` (`+1.168 ± 0.225 pp`, $p = 0.000313$) and matched-budget `CBP` (`+0.495 ± 0.125 pp`, $p = 0.000903$, `5/5` pos) on `H9` Epoch-1 adaptation and AUC (`+0.258 pp`, $p = 0.000918$), AND (2) under preregistered $\alpha = 0.5$, `Utility + Redundancy` incurs lower historical retention than `CBP` (`-5.898 ± 3.542 pp`, $p = 0.020420$) while outperforming `ReDo` (`+5.687 pp`, $p = 0.003329$ at `12.2x` lower turnover). Freeze confirmatory reporting as-is without post-hoc hyperparameter changes; defer $\alpha > 0.5$ or utility-gated Pareto ablations to explicit user-authorized M21 work.
- **Rationale:** One-shot `H9` results in M15 suggested similarity selection spared retention vs. random, whereas continuous online recycling in M20 falsified the retention-advantage hypothesis relative to pure low-utility `CBP` because $\alpha=0.5$ rotated resets across `232–243` unique units (`mean u=0.0564` vs `CBP` `0.0013` over `165–188` units). Keeping preregistered hypotheses intact preserves scientific credibility.
