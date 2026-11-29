"""Milestone 11 experiment: Loss-of-Plasticity probing protocol on Permuted MNIST.

Trains a single 784 -> 256 (ReLU) -> 10 MLP continuously across 5 Permuted MNIST
history tasks (H0..H4). After each history stage, compares fixed-budget probe
learning curves between an isolated copy of the experienced checkpoint and a
freshly initialized reference model on a fixed, previously unseen Permuted MNIST
probe task.
"""

import argparse
from pathlib import Path

from research.datasets.mnist import DEFAULT_DATA_DIR
from research.datasets.permuted_mnist import (
    PermutedMNISTConfig,
    build_permuted_mnist,
    build_permuted_mnist_probe_task,
)
from research.training.baseline import DEFAULT_CHECKPOINT_DIR
from research.training.continual import DEFAULT_RESULTS_DIR
from research.training.plasticity_probe import (
    PlasticityProbeConfig,
    run_plasticity_probe_experiment,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Milestone 11."""
    parser = argparse.ArgumentParser(
        description="History-and-probe plasticity measurement protocol (Milestone 11)."
    )
    parser.add_argument("--num-history-tasks", type=int, default=5)
    parser.add_argument("--history-epochs", type=int, default=5)
    parser.add_argument("--probe-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--test-batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", "--lr", dest="learning_rate", type=float, default=0.05)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--history-seed", type=int, default=42)
    parser.add_argument("--probe-seed", type=int, default=10042)
    parser.add_argument("--fresh-init-seed", type=int, default=42)
    parser.add_argument(
        "--fresh-seed-mode",
        type=str,
        default="fixed",
        choices=["fixed", "per_stage"],
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--no-deterministic", action="store_true")
    return parser.parse_args(argv)


def run_milestone_11(argv: list[str] | None = None) -> None:
    """Execute Milestone 11 history-and-probe experiment."""
    args = parse_args(argv)
    deterministic = not args.no_deterministic

    history_seq = build_permuted_mnist(
        PermutedMNISTConfig(
            num_tasks=args.num_history_tasks,
            seed=args.history_seed,
            data_dir=args.data_dir,
            normalize=True,
            download=True,
        )
    )
    probe_task = build_permuted_mnist_probe_task(
        history_seq,
        probe_seed=args.probe_seed,
        task_id="permuted_mnist_probe",
    )

    cfg = PlasticityProbeConfig(
        num_history_tasks=args.num_history_tasks,
        history_epochs_per_task=args.history_epochs,
        history_seed=args.history_seed,
        probe_seed=args.probe_seed,
        probe_epochs=args.probe_epochs,
        fresh_init_seed=args.fresh_init_seed,
        fresh_seed_mode=args.fresh_seed_mode,
        batch_size=args.batch_size,
        test_batch_size=args.test_batch_size,
        learning_rate=args.learning_rate,
        hidden_dim=args.hidden_dim,
        deterministic=deterministic,
        device=args.device,
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
    )

    print("=" * 88)
    print("MILESTONE 11: LOSS-OF-PLASTICITY PROBING PROTOCOL (PERMUTED MNIST)")
    print("=" * 88)
    print(f"History Sequence  : {args.num_history_tasks} tasks x {args.history_epochs} epochs (seed={args.history_seed})")
    print(
        f"Probe Task        : {probe_task.task_id} (seed={args.probe_seed}, "
        f"sha256={probe_task.transform_info['permutation_sha256'][:12]}..., "
        f"budget={args.probe_epochs} epochs)"
    )
    print(f"Fresh Reference   : seed={args.fresh_init_seed} (mode={args.fresh_seed_mode})")
    print(f"Architecture      : 784 -> {args.hidden_dim} (ReLU) -> 10 | SGD(lr={args.learning_rate})")
    print()

    result = run_plasticity_probe_experiment(
        history_sequence=history_seq,
        probe_task=probe_task,
        config=cfg,
        experiment_prefix="milestone_11",
        verbose=True,
    )

    print("=" * 88)
    print(f"MILESTONE 11 SUMMARY — Experiment ID: {result.experiment_id}")
    print("=" * 88)
    print(
        f"Git Reproducibility: commit={result.git_reproducibility['commit_hash']} | "
        f"clean={result.git_reproducibility['working_tree_clean']}"
    )
    print(f"Device             : {result.history_result.device}")
    print(
        f"History Mean Acc   : {sum(result.history_result.accuracy_matrix[-1]) / len(result.history_result.task_ids):.2%}"
    )
    if result.history_result.forgetting.mean_forgetting_prior_tasks is not None:
        print(
            f"History Forgetting : {result.history_result.forgetting.mean_forgetting_prior_tasks:+.2%} "
            "(mean prior tasks)"
        )
    print()
    print(
        "Stage | Exp Init -> Final (Gain)     | Fresh Init -> Final (Gain)   | Gap (Exp-Fresh)"
    )
    print("-" * 88)
    for comp in result.stage_comparisons:
        e = comp.experienced
        f = comp.fresh_reference
        print(
            f"  H{comp.stage_index}  | "
            f"{e.initial_test_accuracy:6.2%} -> {e.final_test_accuracy:6.2%} ({e.learning_gain:+6.2%}) | "
            f"{f.initial_test_accuracy:6.2%} -> {f.final_test_accuracy:6.2%} ({f.learning_gain:+6.2%}) | "
            f"{comp.final_accuracy_gap_pp:+6.2f} pp"
        )
    print()
    print(
        f"Timings: history_train={result.history_result.total_train_time_sec:.2f}s, "
        f"history_eval={result.history_result.total_eval_time_sec:.2f}s, "
        f"probe_total={result.total_probe_time_sec:.2f}s"
    )
    print(f"Results Directory  : {result.results_dir}")


if __name__ == "__main__":
    run_milestone_11()
