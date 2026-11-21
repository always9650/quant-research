"""Torch device for training and model loading: one rule, used by every call site in `modules/train.py`.

`auto` picks CUDA, then Apple MPS, then CPU (the order in CLAUDE.md). An explicit `cuda`／`mps`／`cpu`
is honoured, and asking for a backend this machine does not have is an error rather than a silent
fallback, so a run's device is always the one its config says.

MPS caveats (why `run.device cpu` exists):

- SB3 itself never picks MPS for `device="auto"`; it is chosen here. MPS has no float64: any tensor
  built from a float64 numpy array on the device raises (`Cannot convert a MPS Tensor to float64`).
  The environments emit float32 observations, but an extension that moves float64 arrays to the
  device (for example an auxiliary-target lookup) fails on MPS and must run with `--run.device cpu`.
- Rollouts here are a single `DummyVecEnv` with batch-1 forward passes, which is dominated by kernel
  launch overhead on any GPU; MPS can be slower than CPU. `tools/device_bench` measures it.
- Readings recorded before platform 1.14.10 on Apple machines were trained on CPU (the old rule was
  CUDA or CPU). To reproduce one bit for bit, pass `--run.device cpu`.
"""
from __future__ import annotations

import torch

DEVICE_CHOICES = ("auto", "cuda", "mps", "cpu")


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def select_device(preference: str = "auto") -> torch.device:
    """The torch device for `preference` (one of DEVICE_CHOICES)."""
    if preference not in DEVICE_CHOICES:
        raise ValueError(f"run.device must be one of {DEVICE_CHOICES}, got {preference!r}")
    available = {"cuda": torch.cuda.is_available(), "mps": _mps_available(), "cpu": True}
    if preference == "auto":
        name = next(n for n in ("cuda", "mps", "cpu") if available[n])
        return torch.device(name)
    if not available[preference]:
        raise RuntimeError(
            f"run.device={preference} requested but {preference} is not available on this machine; "
            "use --run.device auto or cpu"
        )
    return torch.device(preference)
