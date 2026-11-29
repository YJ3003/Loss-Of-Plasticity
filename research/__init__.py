"""PyTorch research engine for continual learning, plasticity, and redundancy."""

from research.reproducibility import (
    ReproducibilityState,
    get_device_info,
    get_git_reproducibility_info,
    make_torch_generator,
    resolve_device,
    seed_worker,
    set_seed,
    synchronize_device,
)

__all__ = [
    "ReproducibilityState",
    "get_device_info",
    "get_git_reproducibility_info",
    "make_torch_generator",
    "resolve_device",
    "seed_worker",
    "set_seed",
    "synchronize_device",
]
