"""Milestone 7 experiment: train and evaluate a PyTorch BaselineMLP on MNIST.

This is a conventional single-task supervised baseline used to validate the
PyTorch research training pipeline before introducing continual learning or
neuron recycling in later milestones.
"""

import argparse
from pathlib import Path

from research.datasets.mnist import DEFAULT_DATA_DIR, MNISTConfig, load_mnist
from research.models.mlp import BaselineMLP
from research.reproducibility import set_seed
from research.training.baseline import (
    DEFAULT_CHECKPOINT_DIR,
    BaselineTrainingConfig,
    save_checkpoint,
    train_baseline,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Milestone 7 MNIST baseline run."""
    parser = argparse.ArgumentParser(
        description="Train a baseline PyTorch MLP on MNIST (Milestone 7)."
    )
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    parser.add_argument(
        "--test-batch-size", type=int, default=256, help="Evaluation batch size."
    )
    parser.add_argument(
        "--learning-rate", "--lr", dest="learning_rate", type=float, default=0.05,
        help="SGD learning rate.",
    )
    parser.add_argument(
        "--hidden-dim", type=int, default=256, help="Number of hidden ReLU neurons."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="Compute device selection (default: auto).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory for MNIST data.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR / "milestone_07_mnist_mlp.pt",
        help="Destination path for the trained model checkpoint.",
    )
    parser.add_argument(
        "--no-deterministic",
        action="store_true",
        help="Disable PyTorch deterministic algorithm mode.",
    )
    return parser.parse_args(argv)


def run_milestone_07(argv: list[str] | None = None) -> None:
    """Execute the Milestone 7 supervised MNIST baseline experiment."""
    args = parse_args(argv)
    deterministic = not args.no_deterministic

    repro = set_seed(
        seed=args.seed,
        deterministic=deterministic,
        device=args.device,
    )

    mnist_cfg = MNISTConfig(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        test_batch_size=args.test_batch_size,
        shuffle_train=True,
        shuffle_test=False,
        download=True,
        normalize=True,
        seed=args.seed,
    )
    bundle = load_mnist(mnist_cfg)

    model = BaselineMLP(
        input_dim=784,
        hidden_dim=args.hidden_dim,
        output_dim=bundle.num_classes,
    )

    train_cfg = BaselineTrainingConfig(
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=args.batch_size,
        test_batch_size=args.test_batch_size,
        hidden_dim=args.hidden_dim,
        seed=args.seed,
        deterministic=deterministic,
        device=repro.selected_device,
        checkpoint_dir=args.checkpoint_path.parent,
    )

    print("=" * 84)
    print("MILESTONE 7: PYTORCH BASELINE MLP TRAINING ON MNIST (SUPERVISED BASELINE)")
    print("=" * 84)
    print(f"Architecture    : 784 -> {args.hidden_dim} (ReLU) -> {bundle.num_classes} (logits)")
    print(f"Parameters      : {model.count_parameters():,}")
    print(f"Loss / Optimizer: CrossEntropyLoss / SGD (lr={args.learning_rate})")
    print(
        f"Batch Sizes     : train={args.batch_size} (shuffle=True), "
        f"test={args.test_batch_size} (shuffle=False)"
    )
    print(f"Epochs / Seed   : epochs={args.epochs}, seed={args.seed}, deterministic={deterministic}")
    print(
        f"Device          : selected={repro.selected_device} "
        f"(cuda={repro.cuda_available}, mps={repro.mps_available})"
    )
    print()

    summary = train_baseline(
        model=model,
        train_loader=bundle.train_loader,
        test_loader=bundle.test_loader,
        config=train_cfg,
    )
    saved_path = save_checkpoint(
        checkpoint_path=args.checkpoint_path,
        model=model,
        training_config=train_cfg,
        summary=summary,
    )

    print(
        f"Epoch  0 (init): train_loss={summary.initial_train_loss:.4f}, "
        f"train_acc={summary.initial_train_accuracy:.2%}, "
        f"test_loss={summary.initial_test_loss:.4f}, "
        f"test_acc={summary.initial_test_accuracy:.2%} "
        f"(init_eval={summary.initial_eval_time_sec:.3f}s)"
    )
    for rec in summary.epochs:
        print(
            f"Epoch {rec.epoch:2d}/{args.epochs:<2d}     : "
            f"train_loss={rec.train_loss:.4f}, train_acc={rec.train_accuracy:.2%}, "
            f"test_loss={rec.test_loss:.4f}, test_acc={rec.test_accuracy:.2%} | "
            f"train={rec.train_duration_sec:.3f}s, eval={rec.eval_duration_sec:.3f}s, "
            f"throughput={rec.train_samples_per_sec:,.0f} samples/s"
        )

    print()
    print("-" * 84)
    print("FINAL SUMMARY")
    print("-" * 84)
    print(
        f"Initial Train Loss / Acc : {summary.initial_train_loss:.4f} / "
        f"{summary.initial_train_accuracy:.2%}"
    )
    print(
        f"Final Train Loss / Acc   : {summary.final_train_loss:.4f} / "
        f"{summary.final_train_accuracy:.2%}"
    )
    print(
        f"Initial Test Loss / Acc  : {summary.initial_test_loss:.4f} / "
        f"{summary.initial_test_accuracy:.2%}"
    )
    print(
        f"Final Test Loss / Acc    : {summary.final_test_loss:.4f} / "
        f"{summary.final_test_accuracy:.2%}"
    )
    print(f"Total Training Time      : {summary.total_train_time_sec:.3f}s (excludes eval)")
    print(f"Total Evaluation Time    : {summary.total_eval_time_sec:.3f}s (includes init eval)")
    print(f"Total Elapsed Time       : {summary.total_elapsed_time_sec:.3f}s")
    print(
        f"Mean Train Throughput    : {summary.mean_train_samples_per_sec:,.1f} samples/s "
        "(training time only, excludes evaluation)"
    )
    print(f"Checkpoint Saved         : {saved_path}")


if __name__ == "__main__":
    run_milestone_07()
