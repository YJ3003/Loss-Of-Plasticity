"""Milestone 8 experiment: inspect the Continual Learning Task Framework & Permuted MNIST.

This script builds and inspects a Permuted MNIST task sequence, verifies
reproducibility, train/test permutation consistency, distinctness across tasks,
label preservation, and memory sharing, and saves a structured JSON report under
``results/``. It does NOT train any model.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch
import torchvision

from research.datasets.mnist import DEFAULT_DATA_DIR
from research.datasets.permuted_mnist import PermutedMNISTConfig, build_permuted_mnist
from research.reproducibility import get_device_info, set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "results" / "milestone_08_task_inspection.json"


def _label_distribution(dataset: torch.utils.data.Dataset) -> dict[str, int]:
    """Count integer class occurrences without transforming images unnecessarily."""
    base = getattr(dataset, "base_dataset", dataset)
    if hasattr(base, "targets"):
        targets = base.targets
        counts = Counter(int(v) for v in targets.tolist())
    else:
        counts = Counter(int(dataset[i][1]) for i in range(len(dataset)))
    return {str(digit): counts.get(digit, 0) for digit in range(10)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Milestone 8 inspection script."""
    parser = argparse.ArgumentParser(
        description="Inspect Permuted MNIST continual learning task sequence (Milestone 8)."
    )
    parser.add_argument("--num-tasks", type=int, default=5, help="Number of tasks to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Master seed for permutations.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Local MNIST data directory.",
    )
    parser.add_argument(
        "--results-path",
        type=Path,
        default=DEFAULT_RESULTS_PATH,
        help="Destination path for structured JSON inspection report.",
    )
    return parser.parse_args(argv)


def run_milestone_08(argv: list[str] | None = None) -> None:
    """Generate, inspect, verify, and archive a Permuted MNIST task sequence."""
    args = parse_args(argv)
    repro = set_seed(seed=args.seed, deterministic=True, device="auto")

    cfg = PermutedMNISTConfig(
        num_tasks=args.num_tasks,
        seed=args.seed,
        data_dir=args.data_dir,
        normalize=True,
        download=True,
    )
    sequence = build_permuted_mnist(cfg)
    sequence_repeat = build_permuted_mnist(cfg)
    sequence_alt = build_permuted_mnist(
        PermutedMNISTConfig(
            num_tasks=args.num_tasks,
            seed=args.seed + 1,
            data_dir=args.data_dir,
            normalize=True,
            download=True,
        )
    )

    # Verification checks
    task_0 = sequence[0]
    base_train_ref = task_0.train_dataset.base_dataset
    base_test_ref = task_0.test_dataset.base_dataset

    reproducible_permutations = all(
        torch.equal(t1.train_dataset.permutation, t2.train_dataset.permutation)
        for t1, t2 in zip(sequence, sequence_repeat)
    )

    train_test_consistent = all(
        torch.equal(task.train_dataset.permutation, task.test_dataset.permutation)
        for task in sequence
    )

    perm_hashes = [task.transform_info["permutation_sha256"] for task in sequence]
    distinct_task_permutations = len(set(perm_hashes)) == len(sequence)

    task_0_is_identity = bool(task_0.transform_info["is_identity"]) and torch.equal(
        task_0.train_dataset.permutation,
        torch.arange(784, dtype=torch.int64),
    )

    shared_base_datasets = all(
        (task.train_dataset.base_dataset is base_train_ref)
        and (task.test_dataset.base_dataset is base_test_ref)
        for task in sequence
    )

    sample_0_base_img, sample_0_base_lbl = task_0.train_dataset[0]
    test_0_base_img, test_0_base_lbl = task_0.test_dataset[0]
    labels_preserved = all(
        (task.train_dataset[0][1] == sample_0_base_lbl)
        and (task.test_dataset[0][1] == test_0_base_lbl)
        for task in sequence
    )

    # Confirm manual permutation matches dataset output and differs across tasks.
    transformations_exact = True
    images_differ_across_tasks = True
    for task in sequence:
        perm = task.train_dataset.permutation
        tr_img, _ = task.train_dataset[0]
        te_img, _ = task.test_dataset[0]
        expected_tr = sample_0_base_img.reshape(-1)[perm].reshape(sample_0_base_img.shape)
        expected_te = test_0_base_img.reshape(-1)[perm].reshape(test_0_base_img.shape)
        if not (torch.equal(tr_img, expected_tr) and torch.equal(te_img, expected_te)):
            transformations_exact = False
        if task.task_index > 0 and torch.equal(tr_img, sample_0_base_img):
            images_differ_across_tasks = False

    different_seed_differs = True
    if len(sequence) > 1:
        different_seed_differs = not torch.equal(
            sequence[1].train_dataset.permutation,
            sequence_alt[1].train_dataset.permutation,
        )

    train_dist = _label_distribution(task_0.train_dataset)
    test_dist = _label_distribution(task_0.test_dataset)

    verification_outcomes = {
        "reproducible_with_same_seed": reproducible_permutations,
        "different_seed_produces_distinct_permutations": different_seed_differs,
        "train_test_same_permutation_per_task": train_test_consistent,
        "distinct_permutations_across_tasks": distinct_task_permutations,
        "task_0_preserves_original_ordering": task_0_is_identity,
        "labels_preserved_across_tasks": labels_preserved,
        "shared_base_datasets_no_duplication": shared_base_datasets,
        "manual_index_transform_matches_dataset": transformations_exact,
        "transformed_images_differ_from_task_0": images_differ_across_tasks,
    }
    all_passed = all(verification_outcomes.values())

    print("=" * 84)
    print("MILESTONE 8: CONTINUAL LEARNING TASK FRAMEWORK & PERMUTED MNIST INSPECTION")
    print("=" * 84)
    print(f"Benchmark         : {sequence.benchmark_name}")
    print(f"Number of Tasks   : {len(sequence)}")
    print(f"Task Ordering     : {list(sequence.task_ids)}")
    print(f"Seed              : {cfg.seed}")
    print(f"Image Shape/Dtype : {task_0.image_shape} | {sample_0_base_img.dtype}")
    print(f"Classes           : {list(task_0.classes)} (count={task_0.num_classes})")
    print()

    print("Task Details:")
    for task in sequence:
        info = task.transform_info
        preview = info["permutation"][:10]
        print(
            f"  [{task.task_index}] {task.task_id} | train={task.train_size}, "
            f"test={task.test_size} | identity={info['is_identity']} | "
            f"fixed_pts={info['fixed_points']} | sha256={info['permutation_sha256'][:12]}... | "
            f"perm[:10]={preview}"
        )
    print()

    print(f"Label Distribution (shared across all tasks; train N={task_0.train_size}, test N={task_0.test_size}):")
    for digit in range(10):
        print(
            f"  Class {digit}: train={train_dist[str(digit)]:>5d}, test={test_dist[str(digit)]:>5d}"
        )
    print()

    print("Verification Outcomes:")
    for check_name, passed in verification_outcomes.items():
        print(f"  {check_name:<48}: {'PASS' if passed else 'FAIL'}")
    print()

    report_payload = {
        "experiment_id": "milestone_08_permuted_mnist_inspection",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": sequence.sequence_config,
        "seed": cfg.seed,
        "dataset_information": {
            "train_size": task_0.train_size,
            "test_size": task_0.test_size,
            "image_shape": list(task_0.image_shape),
            "image_dtype": str(sample_0_base_img.dtype),
            "label_type": type(sample_0_base_lbl).__name__,
            "classes": list(task_0.classes),
            "train_label_distribution": train_dist,
            "test_label_distribution": test_dist,
        },
        "task_sequence": sequence.to_metadata_dict(include_full_transform=True),
        "verification_outcomes": {
            **verification_outcomes,
            "all_checks_passed": all_passed,
        },
        "environment_information": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "torchvision_version": torchvision.__version__,
            "reproducibility_state": {
                "seed": repro.seed,
                "deterministic": repro.deterministic,
                "selected_device": repro.selected_device,
            },
            "device_info": get_device_info(),
        },
        "test_summary": {
            "runtime_checks_total": len(verification_outcomes),
            "runtime_checks_passed": sum(1 for v in verification_outcomes.values() if v),
            "unit_test_modules": [
                "tests/test_tasks.py",
                "tests/test_permuted_mnist.py",
            ],
            "unit_test_command": "python3 -m unittest discover -s tests -v",
        },
    }

    results_path = Path(args.results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Structured report saved to: {results_path}")

    if not all_passed:
        raise AssertionError("One or more Milestone 8 runtime verification checks failed.")


if __name__ == "__main__":
    run_milestone_08()
