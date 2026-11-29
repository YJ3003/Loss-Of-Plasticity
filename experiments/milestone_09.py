"""Milestone 9 experiment: sequential continual learning baseline on Permuted MNIST.

Trains a single freshly initialized 784 -> 256 (ReLU) -> 10 MLP sequentially
across Permuted MNIST tasks without resetting parameters between tasks,
evaluates across all task test sets after every stage, computes descriptive
forgetting metrics, and archives checkpoints and structured JSON/CSV results.
"""

import argparse
from pathlib import Path

from research.datasets.mnist import DEFAULT_DATA_DIR
from research.datasets.permuted_mnist import PermutedMNISTConfig, build_permuted_mnist
from research.training.baseline import DEFAULT_CHECKPOINT_DIR
from research.training.continual import (
    DEFAULT_RESULTS_DIR,
    SequentialTrainingConfig,
    StageSummary,
    run_sequential_experiment,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Milestone 9 sequential Permuted MNIST run."""
    parser = argparse.ArgumentParser(
        description="Sequential continual learning baseline on Permuted MNIST (Milestone 9)."
    )
    parser.add_argument("--num-tasks", type=int, default=5, help="Number of Permuted MNIST tasks.")
    parser.add_argument("--epochs-per-task", type=int, default=5, help="Training epochs per task.")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    parser.add_argument("--test-batch-size", type=int, default=256, help="Evaluation batch size.")
    parser.add_argument(
        "--learning-rate", "--lr", dest="learning_rate", type=float, default=0.05,
        help="SGD learning rate.",
    )
    parser.add_argument("--hidden-dim", type=int, default=256, help="Hidden ReLU width.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="Compute device selection (default: auto).",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Local MNIST directory."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR,
        help="Base checkpoint output directory.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Base structured results output directory.",
    )
    parser.add_argument(
        "--no-deterministic",
        action="store_true",
        help="Disable PyTorch deterministic algorithm mode.",
    )
    parser.add_argument(
        "--skip-end-of-epoch-train-eval",
        action="store_true",
        help="Use online mini-batch train metrics instead of end-of-epoch frozen train eval.",
    )
    return parser.parse_args(argv)


def _print_stage_progress(stage: StageSummary) -> None:
    """Print readable epoch and cross-task evaluation summaries for one stage."""
    print(f"--- Stage {stage.stage_index}: Completed Training on {stage.task_id} ---")
    for ep in stage.epochs:
        print(
            f"  Epoch {ep.epoch}/{len(stage.epochs)}: "
            f"train_loss={ep.train_loss:.4f} ({ep.train_metric_mode}), "
            f"train_acc={ep.train_accuracy:.2%}, "
            f"test_loss={ep.test_loss:.4f}, test_acc={ep.test_accuracy:.2%} | "
            f"train={ep.train_duration_sec:.2f}s ({ep.train_samples_per_sec:,.0f} samples/s), "
            f"eval={ep.eval_duration_sec:.2f}s"
        )
    past_str = (
        f"{stage.past_tasks_mean_accuracy:.2%}"
        if stage.past_tasks_mean_accuracy is not None
        else "N/A (first task)"
    )
    print(
        f"  Stage Summary: current_acc={stage.current_task_accuracy:.2%}, "
        f"seen_mean_acc={stage.seen_tasks_mean_accuracy:.2%}, "
        f"past_mean_acc={past_str}"
    )
    eval_parts = [
        f"T{ev.eval_task_index}({ev.relation[0].upper()}): {ev.test_accuracy:.2%}"
        for ev in stage.evaluations
    ]
    print("  Cross-Task Test Acc : " + " | ".join(eval_parts))
    print(f"  Checkpoint Saved    : {stage.checkpoint_path}")
    print()


def run_milestone_09(argv: list[str] | None = None) -> None:
    """Execute the Milestone 9 sequential Permuted MNIST baseline experiment."""
    args = parse_args(argv)
    deterministic = not args.no_deterministic

    perm_cfg = PermutedMNISTConfig(
        num_tasks=args.num_tasks,
        seed=args.seed,
        data_dir=args.data_dir,
        normalize=True,
        download=True,
    )
    sequence = build_permuted_mnist(perm_cfg)

    train_cfg = SequentialTrainingConfig(
        num_tasks=args.num_tasks,
        epochs_per_task=args.epochs_per_task,
        batch_size=args.batch_size,
        test_batch_size=args.test_batch_size,
        learning_rate=args.learning_rate,
        hidden_dim=args.hidden_dim,
        seed=args.seed,
        deterministic=deterministic,
        device=args.device,
        eval_train_end_of_epoch=not args.skip_end_of_epoch_train_eval,
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
    )

    print("=" * 88)
    print("MILESTONE 9: SEQUENTIAL CONTINUAL LEARNING BASELINE (PERMUTED MNIST)")
    print("=" * 88)
    print(f"Benchmark         : {sequence.benchmark_name} ({len(sequence)} tasks)")
    print(f"Architecture      : 784 -> {args.hidden_dim} (ReLU) -> 10 (fresh initialization)")
    print(f"Loss / Optimizer  : CrossEntropyLoss / SGD (lr={args.learning_rate})")
    print(f"Epochs / Task     : {args.epochs_per_task}")
    print(f"Batch Sizes       : train={args.batch_size}, test={args.test_batch_size}")
    print(f"Seed / Determin.  : seed={args.seed}, deterministic={deterministic}")
    print(f"Requested Device  : {args.device}")
    print()

    result = run_sequential_experiment(
        task_sequence=sequence,
        config=train_cfg,
        experiment_prefix="milestone_09",
        on_stage_complete=_print_stage_progress,
    )

    print("=" * 88)
    print(f"FINAL SUMMARY — Experiment ID: {result.experiment_id}")
    print("=" * 88)
    print(f"Status / Device   : {result.status} | device={result.device}")
    print(f"Git Commit        : {result.git_commit}")
    print()

    header = "After \\ Eval | " + " | ".join(
        f"  Task {i}  " for i in range(len(result.task_ids))
    )
    print("Accuracy Matrix (rows = after training stage k, cols = task i test set):")
    print("  " + header)
    print("  " + "-" * len(header))
    for k, row in enumerate(result.accuracy_matrix):
        cells = []
        for i, val in enumerate(row):
            tag = "*" if i == k else (" " if i < k else "u")
            cells.append(f"{val * 100:6.2f}%{tag}")
        print(f"  Stage Task {k} | " + " | ".join(cells))
    print("  (* = just trained current task, u = future unseen task, blank = past task)")
    print()

    print(f"Descriptive Forgetting ({result.forgetting.formula}):")
    for item in result.forgetting.per_task:
        note = "" if item.applicable else " [final task: not applicable]"
        print(
            f"  Task {item.task_index} ({item.task_id}): "
            f"imm={item.immediate_accuracy:.2%}, "
            f"max={item.max_accuracy:.2%} (stage {item.max_accuracy_stage}), "
            f"final={item.final_accuracy:.2%}, "
            f"F_{item.task_index}={item.forgetting:+.2%}{note}"
        )
    if result.forgetting.mean_forgetting_prior_tasks is not None:
        print(
            f"  Mean Forgetting (prior tasks 0..{len(result.task_ids) - 2}): "
            f"{result.forgetting.mean_forgetting_prior_tasks:+.2%}"
        )
    print()

    print(f"Total Training Time   : {result.total_train_time_sec:.3f}s (excludes eval)")
    print(f"Total Evaluation Time : {result.total_eval_time_sec:.3f}s")
    print(f"Total Elapsed Time    : {result.total_elapsed_time_sec:.3f}s")
    print(
        f"Mean Train Throughput : {result.mean_train_samples_per_sec:,.1f} samples/s "
        "(training time only)"
    )
    print(f"Structured Results    : {result.results_dir}")


if __name__ == "__main__":
    run_milestone_09()
