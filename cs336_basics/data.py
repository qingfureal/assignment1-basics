"""Data loading and checkpointing."""

from __future__ import annotations

import os
from typing import IO, BinaryIO

import numpy as np
import numpy.typing as npt
import torch


def get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str, generator: np.random.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `batch_size` random windows of length context_length+1 from a 1-D token array."""
    rng = generator if generator is not None else np.random.default_rng()
    starts = rng.integers(0, len(dataset) - context_length, size=batch_size)
    idx = starts[:, None] + np.arange(context_length + 1)[None, :]
    window = torch.from_numpy(np.asarray(dataset[idx]).astype(np.int64))
    x, y = window[:, :-1], window[:, 1:]
    if device.startswith("cuda"):
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x.contiguous(), y.contiguous()


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
    **extra,
) -> None:
    # Unwrap torch.compile'd modules so checkpoints load into plain models.
    m = getattr(model, "_orig_mod", model)
    torch.save({"model": m.state_dict(), "optimizer": optimizer.state_dict(), "iteration": iteration, **extra}, out)


def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes], model: torch.nn.Module, optimizer: torch.optim.Optimizer | None = None
) -> int:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    m = getattr(model, "_orig_mod", model)
    m.load_state_dict(ckpt["model"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt["iteration"]
