"""Milestone 10 experiment: sequential Permuted MNIST with neuron activity diagnostics.

Reuses the Milestone 9 sequential training protocol unchanged (5 tasks, 5 epochs
per task, 784 -> 256 ReLU -> 10, SGD lr=0.05, seed=42) and collects purely
observational hidden-layer neuron activity diagnostics from each stage's saved
checkpoint on fixed deterministic subsets of 1,000 test examples per task.
"""

import argparse
import json
from pathlib import Path

from research.analysis.neuron_diagnostics import (
    DiagnosticConfig,
    StageTaskDiagnostics,
    evaluate_model_diagnostics_on_dataset,
    sample_diagnostic_indices,
    save_diagnostics_csv,
    save_diagnostics_summary_json,
)
from research.datasets.mnist import DEFAULT_DATA_DIR
from research.datasets.permuted_mnist import PermutedMNISTConfig, build_permuted_mnist
from research.datasets.tasks import TaskSequence
from research.reproducibility import resolve_device
from research.training.baseline import DEFAULT_CHECKPOINT_DIR, load_model_from_checkpoint
from research.training.continual import (
    DEFAULT_RESULTS_DIR,
    SequentialExperimentResult,
    SequentialTrainingConfig,
    StageSummary,
    run_sequential_experiment,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Milestone 10 continual-learning diagnostics run."""
    parser = argparse.ArgumentParser(
        description="Sequential Permuted MNIST with neuron activity diagnostics (Milestone 10)."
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
    parser.add_argument("--seed", type=int, default=42, help="Training and task seed.")
    parser.add_argument(
        "--diagnostic-samples",
        type=int,
        default=1000,
        help="Number of fixed diagnostic test samples per task.",
    )
    parser.add_argument(
        "--diagnostic-seed",
        type=int,
        default=42,
        help="Seed for deterministic diagnostic test subset sampling.",
    )
    parser.add_argument(
        "--dormancy-threshold",
        type=float,
        default=0.01,
        help="Operational dormancy threshold on activation rate (default: 0.01 = 1%).",
    )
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
        "--no-activation-matrices",
        action="store_true",
        help="Skip saving compressed .npz hidden activation matrices.",
    )
    parser.add_argument(
        "--no-deterministic",
        action="store_true",
        help="Disable PyTorch deterministic algorithm mode.",
    )
    return parser.parse_args(argv)


def run_milestone_10_pipeline(
    task_sequence: TaskSequence,
    train_config: SequentialTrainingConfig,
    diag_config: DiagnosticConfig,
    *,
    experiment_prefix: str = "milestone_10",
    verbose: bool = True,
) -> tuple[SequentialExperimentResult, list[StageTaskDiagnostics], float]:
    """Run sequential training unchanged and collect stage-by-task checkpoint diagnostics."""
    # Pre-sample fixed diagnostic test indices once per task before training begins.
    diagnostic_indices_by_task = {
        task.task_index: sample_diagnostic_indices(
            dataset_size=len(task.test_dataset),
            sample_size=diag_config.sample_size,
            seed=diag_config.sampling_seed,
            task_index=task.task_index,
        )
        for task in task_sequence
    }

    all_diagnostics: list[StageTaskDiagnostics] = []
    stage_diag_times: dict[int, float] = {}
    device = resolve_device(train_config.device)

    def _on_stage_complete(stage: StageSummary) -> None:
        # Derive experiment_id and results directory directly from stage checkpoint path.
        ckpt_path = Path(stage.checkpoint_path)
        exp_id = ckpt_path.parent.name
        diag_root = Path(train_config.results_dir) / exp_id / "diagnostics"
        act_dir = diag_root / "activations"

        # Load the saved stage checkpoint into eval mode so training state cannot be touched.
        ckpt_model, _ = load_model_from_checkpoint(ckpt_path, device=device)

        stage_records: list[StageTaskDiagnostics] = []
        stage_diag_sec = 0.0
        for eval_task in task_sequence:
            if eval_task.task_index < stage.stage_index:
                relation = "past"
            elif eval_task.task_index == stage.stage_index:
                relation = "current"
            else:
                relation = "future"

            act_path = (
                act_dir / f"stage_{stage.stage_index:02d}_eval_{eval_task.task_index:02d}.npz"
                if diag_config.save_activation_matrices
                else None
            )
            diag = evaluate_model_diagnostics_on_dataset(
                model=ckpt_model,
                dataset=eval_task.test_dataset,
                sample_indices=diagnostic_indices_by_task[eval_task.task_index],
                device=device,
                config=diag_config,
                experiment_id=exp_id,
                training_stage=stage.stage_index,
                stage_task_id=stage.task_id,
                eval_task_index=eval_task.task_index,
                eval_task_id=eval_task.task_id,
                eval_relation=relation,
                activation_output_path=act_path,
            )
            stage_records.append(diag)
            all_diagnostics.append(diag)
            stage_diag_sec += diag.diagnostic_duration_sec

        stage_diag_times[stage.stage_index] = stage_diag_sec

        if verbose:
            print(
                f"--- Stage {stage.stage_index}: {stage.task_id} "
                f"(current_acc={stage.current_task_accuracy:.2%}, "
                f"seen_mean={stage.seen_tasks_mean_accuracy:.2%}) ---"
            )
            for d in stage_records:
                ls = d.layer_stats
                print(
                    f"  Diag -> {d.eval_task_id} [{d.eval_relation:<7}] | "
                    f"dormant={ls.dormant_neuron_count:>3d}/{ls.num_hidden_neurons} "
                    f"({ls.dormant_neuron_percentage:5.2f}%) | "
                    f"mean_rate={ls.mean_activation_rate:.4f}, "
                    f"med_rate={ls.median_activation_rate:.4f}, "
                    f"mean_act={ls.mean_neuron_activation:.4f}"
                )
            print(
                f"  Stage times: train={stage.stage_train_time_sec:.2f}s, "
                f"eval={stage.stage_eval_time_sec:.2f}s, "
                f"diagnostics={stage_diag_sec:.3f}s"
            )
            print()

    result = run_sequential_experiment(
        task_sequence=task_sequence,
        config=train_config,
        experiment_prefix=experiment_prefix,
        on_stage_complete=_on_stage_complete,
    )

    total_diag_time = sum(stage_diag_times.values())
    res_dir = Path(result.results_dir)
    diag_dir = res_dir / "diagnostics"
    csv_path = save_diagnostics_csv(diag_dir / "neuron_metrics.csv", all_diagnostics)

    sampling_meta = {
        "sample_size_requested": diag_config.sample_size,
        "sampling_seed": diag_config.sampling_seed,
        "sampling_method": "seeded_uniform_without_replacement_sorted",
        "per_task": {
            task.task_id: {
                "task_index": task.task_index,
                "test_dataset_size": len(task.test_dataset),
                "diagnostic_sample_count": int(len(diagnostic_indices_by_task[task.task_index])),
                "sample_indices_preview": diagnostic_indices_by_task[task.task_index][:10].tolist(),
            }
            for task in task_sequence
        },
    }
    summary_json_path = save_diagnostics_summary_json(
        diag_dir / "layer_summaries.json",
        experiment_id=result.experiment_id,
        config=diag_config,
        sampling_metadata=sampling_meta,
        diagnostics_records=all_diagnostics,
        total_diagnostic_time_sec=total_diag_time,
    )

    # Enrich raw_metrics.json and summary.json with traceable diagnostic metadata & paths.
    diag_addon = {
        "diagnostic_config": diag_config.to_serializable(),
        "total_diagnostic_time_sec": float(total_diag_time),
        "diagnostic_overhead_vs_train_pct": (
            100.0 * total_diag_time / result.total_train_time_sec
            if result.total_train_time_sec > 0.0
            else 0.0
        ),
        "diagnostics_files": {
            "neuron_metrics_csv": str(csv_path),
            "layer_summaries_json": str(summary_json_path),
            "activation_matrices_dir": (
                str(diag_dir / "activations") if diag_config.save_activation_matrices else None
            ),
        },
        "stage_task_diagnostic_summaries": [d.to_summary_dict() for d in all_diagnostics],
    }

    for fname in ("raw_metrics.json", "summary.json"):
        fpath = res_dir / fname
        payload = json.loads(fpath.read_text(encoding="utf-8"))
        payload["neuron_diagnostics"] = diag_addon
        fpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return result, all_diagnostics, total_diag_time


def run_milestone_10(argv: list[str] | None = None) -> None:
    """CLI entry point for Milestone 10."""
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
        eval_train_end_of_epoch=True,
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
    )
    diag_cfg = DiagnosticConfig(
        sample_size=args.diagnostic_samples,
        sampling_seed=args.diagnostic_seed,
        dormancy_threshold=args.dormancy_threshold,
        batch_size=args.test_batch_size,
        save_activation_matrices=not args.no_activation_matrices,
    )

    print("=" * 88)
    print("MILESTONE 10: SEQUENTIAL PERMUTED MNIST + NEURON ACTIVITY DIAGNOSTICS")
    print("=" * 88)
    print(f"Tasks / Epochs    : {args.num_tasks} Permuted MNIST tasks, {args.epochs_per_task} epochs/task")
    print(f"Architecture      : 784 -> {args.hidden_dim} (ReLU) -> 10 | SGD(lr={args.learning_rate})")
    print(
        f"Diagnostics       : {args.diagnostic_samples} fixed test samples/task "
        f"(seed={args.diagnostic_seed}), dormancy_threshold={args.dormancy_threshold:.2%}"
    )
    print()

    result, diagnostics, total_diag_time = run_milestone_10_pipeline(
        task_sequence=sequence,
        train_config=train_cfg,
        diag_config=diag_cfg,
        experiment_prefix="milestone_10",
        verbose=True,
    )

    print("=" * 88)
    print(f"MILESTONE 10 SUMMARY — Experiment ID: {result.experiment_id}")
    print("=" * 88)
    print(f"Status / Device        : {result.status} | device={result.device}")
    print(f"Final Seen Mean Acc    : {sum(result.accuracy_matrix[-1]) / len(result.task_ids):.2%}")
    if result.forgetting.mean_forgetting_prior_tasks is not None:
        print(f"Mean Forgetting (T0..3): {result.forgetting.mean_forgetting_prior_tasks:+.2%}")
    print()
    print("Dormant Neuron Count Matrix (rows = stage k, cols = eval task i):")
    n_tasks = len(result.task_ids)
    lookup = {(d.training_stage, d.eval_task_index): d for d in diagnostics}
    header = "Stage \\ Eval | " + " | ".join(f"   Task {i}   " for i in range(n_tasks))
    print("  " + header)
    print("  " + "-" * len(header))
    for k in range(n_tasks):
        cells = []
        for i in range(n_tasks):
            ls = lookup[(k, i)].layer_stats
            cells.append(f"{ls.dormant_neuron_count:>3d} ({ls.dormant_neuron_percentage:4.1f}%)")
        print(f"  Stage Task {k} | " + " | ".join(cells))
    print()
    print(f"Total Training Time    : {result.total_train_time_sec:.3f}s")
    print(f"Total Eval Time        : {result.total_eval_time_sec:.3f}s")
    print(
        f"Total Diagnostic Time  : {total_diag_time:.3f}s "
        f"({100.0 * total_diag_time / result.total_train_time_sec:.2f}% of train time)"
    )
    print(f"Results Directory      : {result.results_dir}")


if __name__ == "__main__":
    run_milestone_10()
