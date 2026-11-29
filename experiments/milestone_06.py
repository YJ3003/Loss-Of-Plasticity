"""Milestone 6 experiment: inspect the PyTorch environment and MNIST data pipeline.

This script inspects dataset shapes, pixel ranges, label distributions,
DataLoader batch structure, and available compute devices. It does NOT train
any model.
"""

from collections import Counter

import torch

from research.datasets.mnist import MNISTConfig, load_mnist
from research.reproducibility import get_device_info, set_seed


def _compute_dataset_stats(
    loader: torch.utils.data.DataLoader,
) -> tuple[float, float, float, float, Counter[int]]:
    """Compute min, max, mean, std, and label counts across all batches."""
    label_counts: Counter[int] = Counter()
    pixel_min = float("inf")
    pixel_max = float("-inf")
    total_sum = 0.0
    total_sq_sum = 0.0
    total_pixels = 0

    for images, labels in loader:
        pixel_min = min(pixel_min, float(images.min().item()))
        pixel_max = max(pixel_max, float(images.max().item()))
        total_sum += float(images.sum().item())
        total_sq_sum += float((images ** 2).sum().item())
        total_pixels += images.numel()

        for lbl in labels.tolist():
            label_counts[int(lbl)] += 1

    mean = total_sum / total_pixels
    variance = max(0.0, (total_sq_sum / total_pixels) - (mean**2))
    std = variance**0.5
    return pixel_min, pixel_max, mean, std, label_counts


def _ascii_preview(image_tensor: torch.Tensor, stride: int = 2) -> str:
    """Render a compact ASCII preview of a ``(1, 28, 28)`` normalized MNIST tensor."""
    img = image_tensor.squeeze(0)
    img_min = float(img.min().item())
    img_max = float(img.max().item())
    span = max(img_max - img_min, 1e-8)
    palette = " .:-=+*#%@"

    lines = []
    for r in range(0, img.shape[0], stride):
        chars = []
        for c in range(0, img.shape[1], 1):
            norm_val = (float(img[r, c].item()) - img_min) / span
            idx = min(len(palette) - 1, max(0, int(norm_val * (len(palette) - 1))))
            chars.append(palette[idx])
        lines.append("    " + "".join(chars))
    return "\n".join(lines)


def _format_distribution(counts: Counter[int], total: int) -> list[str]:
    """Format digit 0..9 counts and percentages."""
    lines = []
    for digit in range(10):
        cnt = counts.get(digit, 0)
        pct = (100.0 * cnt / total) if total > 0 else 0.0
        lines.append(f"  Class {digit}: {cnt:>5d} ({pct:5.2f}%)")
    return lines


def run_milestone_06() -> None:
    """Inspect PyTorch environment, reproducibility config, and MNIST splits."""
    repro_state = set_seed(seed=42, deterministic=True, device="auto")
    device_info = get_device_info()

    config = MNISTConfig(
        batch_size=64,
        test_batch_size=128,
        shuffle_train=True,
        shuffle_test=False,
        download=True,
        num_workers=0,
        normalize=True,
        seed=42,
    )
    bundle = load_mnist(config)

    sample_image, sample_label = bundle.train_dataset[0]
    train_batch_images, train_batch_labels = next(iter(bundle.train_loader))
    test_batch_images, test_batch_labels = next(iter(bundle.test_loader))

    train_min, train_max, train_mean, train_std, train_counts = _compute_dataset_stats(
        bundle.train_loader
    )
    test_min, test_max, test_mean, test_std, test_counts = _compute_dataset_stats(
        bundle.test_loader
    )

    print("=" * 74)
    print("MILESTONE 6: PYTORCH ENVIRONMENT & MNIST DATA PIPELINE INSPECTION")
    print("=" * 74)
    print("Environment & Device Availability:")
    print(f"  PyTorch Version    : {torch.__version__}")
    print(f"  Seed / Determinist.: seed={repro_state.seed}, deterministic={repro_state.deterministic}")
    print(f"  CUDA Available     : {device_info['cuda_available']}")
    print(f"  MPS Built / Avail. : {device_info['mps_built']} / {device_info['mps_available']}")
    print(f"  Selected Device    : {repro_state.selected_device}")
    print()

    print("DataLoader Configuration:")
    print(f"  Data Directory     : {config.resolved_data_dir}")
    print(f"  Normalization      : mean={bundle.mean}, std={bundle.std} (enabled={config.normalize})")
    print(f"  Train Batch Size   : {config.batch_size} (shuffle={config.shuffle_train})")
    print(f"  Test Batch Size    : {config.resolved_test_batch_size} (shuffle={config.shuffle_test})")
    print(f"  Num Workers        : {config.num_workers}")
    print()

    print("Dataset Summary:")
    print(f"  Train Dataset Size : {len(bundle.train_dataset)}")
    print(f"  Test Dataset Size  : {len(bundle.test_dataset)}")
    print(f"  Number of Classes  : {bundle.num_classes} (labels 0..9)")
    print(f"  Single Image Shape : {tuple(sample_image.shape)} | dtype={sample_image.dtype}")
    print(f"  Single Label Type  : {type(sample_label).__name__} (example={sample_label})")
    print(
        f"  Train Batch Shapes : images={tuple(train_batch_images.shape)} ({train_batch_images.dtype}), "
        f"labels={tuple(train_batch_labels.shape)} ({train_batch_labels.dtype})"
    )
    print(
        f"  Test Batch Shapes  : images={tuple(test_batch_images.shape)} ({test_batch_images.dtype}), "
        f"labels={tuple(test_batch_labels.shape)} ({test_batch_labels.dtype})"
    )
    print()

    print("Normalized Pixel Statistics:")
    print(
        f"  Train Split        : min={train_min:+.4f}, max={train_max:+.4f}, "
        f"mean={train_mean:+.4f}, std={train_std:.4f}"
    )
    print(
        f"  Test Split         : min={test_min:+.4f}, max={test_max:+.4f}, "
        f"mean={test_mean:+.4f}, std={test_std:.4f}"
    )
    print()

    print(f"Train Label Distribution (N={len(bundle.train_dataset)}):")
    for line in _format_distribution(train_counts, len(bundle.train_dataset)):
        print(line)
    print()

    print(f"Test Label Distribution (N={len(bundle.test_dataset)}):")
    for line in _format_distribution(test_counts, len(bundle.test_dataset)):
        print(line)
    print()

    print("Sample Training Images (ASCII Preview from train_dataset[0..1]):")
    for idx in range(2):
        img, lbl = bundle.train_dataset[idx]
        print(
            f"  Sample {idx}: label={lbl}, min={float(img.min()):+.4f}, "
            f"max={float(img.max()):+.4f}"
        )
        print(_ascii_preview(img))


if __name__ == "__main__":
    run_milestone_06()
