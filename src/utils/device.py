"""Device selection and placement helpers (Stage 12c).

Every runner picks its device with :func:`get_device` and moves each
built model with :func:`place`. CPU numerics are unchanged: ``.to("cpu")``
is a no-op, factories seeded identically, so results stay bit-identical
to the CPU-era runs; GPU runs differ only by float reduction order.

Why ``place`` also touches ``model.memory``: the engram/Hebbian memory
objects hold PLAIN tensors (not nn.Module parameters/buffers), so
``model.to(device)`` cannot see them.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def get_device() -> torch.device:
    """CUDA if available, else CPU (with a one-line log either way)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}"
          + (f" — {torch.cuda.get_device_name(0)}" if device.type == "cuda"
             else ""))
    return device


def place(model: nn.Module, device: torch.device) -> nn.Module:
    """Move a built model (params + buffers + plain memory state) to `device`.

    Covers nn.Parameters and buffers via ``.to(device)`` AND the plain
    tensor state of the non-Module memory objects (EngramHopfield /
    HebbianMemory), which ``.to()`` cannot see.

    Returns the model for chaining.
    """
    model.to(device)
    mem = getattr(model, "memory", None)
    if mem is not None and hasattr(mem, "to"):
        mem.to(device)
    return model
