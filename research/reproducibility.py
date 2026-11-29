"""Reproducibility and compute-device utilities for the PyTorch research engine.

Supports Apple Silicon (MPS), CUDA (when present), and CPU fallback without
assuming GPU hardware or silently enabling CUDA-only flags on non-CUDA hosts.
"""

from dataclasses import dataclass
from pathlib import Path
import random
import subprocess

import numpy as np
import torch


MAX_SEED = 2**32 - 1


@dataclass(frozen=True)
class ReproducibilityState:
    """Summary of seed and device configuration applied to the runtime."""

    seed: int
    deterministic: bool
    cuda_available: bool
    mps_available: bool
    selected_device: str


def _validate_seed(seed: int) -> int:
    """Validate that ``seed`` is a non-negative 32-bit integer."""
    if isinstance(seed, bool) or not isinstance(seed, int) or not (0 <= seed <= MAX_SEED):
        raise ValueError(
            f"seed must be an integer in [0, {MAX_SEED}], got {seed!r}."
        )
    return seed


def get_device_info() -> dict[str, object]:
    """Inspect available compute backends without requiring a GPU."""
    cuda_available = bool(torch.cuda.is_available())
    mps_built = bool(torch.backends.mps.is_built()) if hasattr(torch.backends, "mps") else False
    mps_available = (
        bool(torch.backends.mps.is_available()) if hasattr(torch.backends, "mps") else False
    )
    return {
        "cuda_available": cuda_available,
        "cuda_device_count": int(torch.cuda.device_count()) if cuda_available else 0,
        "mps_built": mps_built,
        "mps_available": mps_available,
        "default_device": str(resolve_device("auto")),
    }


def resolve_device(device: str | torch.device | None = "auto") -> torch.device:
    """Select an appropriate ``torch.device`` with safe CPU fallback.

    Args:
        device: ``"auto"`` or ``None`` picks CUDA if available, else Apple Silicon
            MPS if available, else CPU. An explicit ``"cpu"``, ``"mps"``, or
            ``"cuda"`` requests that backend (raising ``RuntimeError`` if an
            explicit GPU backend is unavailable).
    """
    if isinstance(device, torch.device):
        requested = device.type
    elif device is None or str(device).lower() == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    else:
        requested = str(device).lower()

    if requested == "cpu":
        return torch.device("cpu")
    if requested == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS device requested, but MPS is not available on this system.")
        return torch.device("mps")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested, but CUDA is not available on this system.")
        return torch.device("cuda")

    raise ValueError(f"Unsupported device specification: {device!r}.")


def set_seed(
    seed: int = 42,
    deterministic: bool = True,
    device: str | torch.device | None = "auto",
) -> ReproducibilityState:
    """Set random seeds across Python ``random``, NumPy, and PyTorch.

    Tradeoffs & Limitations:
        Setting ``deterministic=True`` enables PyTorch's deterministic algorithm
        mode (``warn_only=True`` so non-deterministic MPS kernels warn rather than
        crashing) and only configures CUDA settings when CUDA is actually present.
        Even with fixed seeds, bit-exact reproducibility cannot be guaranteed across
        different hardware architectures (e.g., CPU vs. MPS vs. CUDA), OSes, or
        library versions.

    Args:
        seed: Non-negative 32-bit integer seed.
        deterministic: Whether to enable PyTorch deterministic algorithms.
        device: Target device preference (``"auto"`` uses CUDA -> MPS -> CPU).

    Returns:
        ``ReproducibilityState`` describing the applied configuration.
    """
    valid_seed = _validate_seed(seed)

    random.seed(valid_seed)
    np.random.seed(valid_seed)
    torch.manual_seed(valid_seed)

    cuda_available = bool(torch.cuda.is_available())
    mps_available = (
        bool(torch.backends.mps.is_available()) if hasattr(torch.backends, "mps") else False
    )

    if cuda_available:
        torch.cuda.manual_seed_all(valid_seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    if mps_available and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(valid_seed)

    # Use warn_only=True so platforms with partial deterministic kernel coverage
    # (such as Apple Silicon MPS) do not fail unexpectedly.
    torch.use_deterministic_algorithms(bool(deterministic), warn_only=True)

    selected = resolve_device(device)
    return ReproducibilityState(
        seed=valid_seed,
        deterministic=bool(deterministic),
        cuda_available=cuda_available,
        mps_available=mps_available,
        selected_device=str(selected),
    )


def make_torch_generator(seed: int) -> torch.Generator:
    """Create a seeded CPU ``torch.Generator`` for DataLoader shuffling."""
    valid_seed = _validate_seed(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(valid_seed)
    return generator


def seed_worker(worker_id: int) -> None:
    """Seed NumPy and Python ``random`` inside multi-process DataLoader workers."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def synchronize_device(device: torch.device) -> None:
    """Synchronize asynchronous GPU execution before reading wall-clock timers."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif (
        device.type == "mps"
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "synchronize")
    ):
        torch.mps.synchronize()


def get_git_reproducibility_info(repo_dir: Path | str | None = None) -> dict[str, object]:
    """Inspect Git commit hash and working-tree cleanliness safely."""
    target_dir = Path.cwd() if repo_dir is None else Path(repo_dir)
    info: dict[str, object] = {
        "git_available": False,
        "is_git_repo": False,
        "commit_hash": "unavailable (not a git repository or git unavailable)",
        "branch": None,
        "working_tree_clean": None,
        "changes_present_at_launch": None,
        "dirty_entries_preview": [],
    }

    try:
        inside = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(target_dir),
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return info

    info["git_available"] = True
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        return info

    info["is_git_repo"] = True

    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(target_dir),
        capture_output=True,
        text=True,
        check=False,
        timeout=3,
    )
    if rev.returncode == 0 and rev.stdout.strip():
        info["commit_hash"] = rev.stdout.strip()
    else:
        info["commit_hash"] = "unavailable (no commits yet)"

    branch = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=str(target_dir),
        capture_output=True,
        text=True,
        check=False,
        timeout=3,
    )
    if branch.returncode == 0 and branch.stdout.strip():
        info["branch"] = branch.stdout.strip()

    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(target_dir),
        capture_output=True,
        text=True,
        check=False,
        timeout=3,
    )
    if status.returncode == 0:
        dirty_lines = [line for line in status.stdout.splitlines() if line.strip()]
        is_clean = len(dirty_lines) == 0
        info["working_tree_clean"] = is_clean
        info["changes_present_at_launch"] = not is_clean
        info["dirty_entries_preview"] = dirty_lines[:20]

    return info
