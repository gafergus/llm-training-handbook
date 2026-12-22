"""Hardware auto-detection and precision helpers for Apple Silicon (MPS), CUDA, and CPU.

Apple Silicon (MPS) notes:
- `torch.backends.mps.is_available()` enables Metal acceleration on M1/M2/M3/M4 Macs.
- `pin_memory=True` is unsupported on MPS and emits warnings; we disable it on MPS.
- `float32` is the default on MPS for numerical stability across all ops (especially
  RL/PPO/GRPO log-ratio and KL computations), while CUDA Ampere+ defaults to `bfloat16`.
- Complex-number ops (e.g. `view_as_complex`) are avoided throughout this codebase so
  RoPE and attention execute natively on MPS without CPU fallbacks.
"""

from __future__ import annotations

import contextlib
import random
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch


@dataclass(frozen=True)
class DeviceConfig:
    """Resolved compute device and precision configuration."""

    device: torch.device
    dtype: torch.dtype
    use_amp: bool
    use_grad_scaler: bool
    pin_memory: bool
    device_name: str

    def autocast(self) -> contextlib.AbstractContextManager:
        """Return an autocast context manager safe for CUDA, MPS, or CPU."""
        if not self.use_amp:
            return contextlib.nullcontext()
        return torch.amp.autocast(device_type=self.device.type, dtype=self.dtype)

    def synchronize(self) -> None:
        """Synchronize the active accelerator for accurate timing."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def empty_cache(self) -> None:
        """Release cached accelerator memory when available."""
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()

    def summary(self) -> str:
        amp_str = f"AMP({self.dtype})" if self.use_amp else f"no-AMP({self.dtype})"
        return f"Device: {self.device} ({self.device_name}) | Precision: {amp_str}"


def _resolve_device(requested: str = "auto") -> tuple[torch.device, str]:
    req = requested.lower().strip()
    if req == "auto":
        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            return torch.device("cuda"), torch.cuda.get_device_name(idx)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps"), "Apple Silicon (Metal MPS)"
        return torch.device("cpu"), "CPU"

    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        dev = torch.device(req)
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        return dev, torch.cuda.get_device_name(idx)

    if req == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("Apple Silicon MPS was requested but is not available.")
        return torch.device("mps"), "Apple Silicon (Metal MPS)"

    if req == "cpu":
        return torch.device("cpu"), "CPU"

    raise ValueError(f"Unsupported device specification: {requested!r}")


def _resolve_dtype(device: torch.device, requested_dtype: str = "auto") -> tuple[torch.dtype, bool, bool]:
    """Return (dtype, use_amp, use_grad_scaler)."""
    req = requested_dtype.lower().strip()
    if req == "auto":
        if device.type == "cuda":
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16, True, False
            return torch.float16, True, True
        if device.type == "mps":
            # float32 is the most reliable default across all macOS/PyTorch MPS versions,
            # especially for RL log-ratio and KL estimators.
            return torch.float32, False, False
        return torch.float32, False, False

    mapping = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    if req not in mapping:
        raise ValueError(f"Unsupported dtype: {requested_dtype!r}")

    dtype = mapping[req]
    if dtype == torch.float32:
        return torch.float32, False, False
    if device.type == "cuda":
        return dtype, True, (dtype == torch.float16)
    if device.type == "mps":
        return dtype, True, False
    # CPU supports bfloat16 autocast on modern PyTorch, not float16 GradScaler
    return dtype, (dtype == torch.bfloat16), False


def get_device_config(device: str = "auto", dtype: str = "auto") -> DeviceConfig:
    """Detect and configure the optimal device and numerical precision."""
    dev, name = _resolve_device(device)
    resolved_dtype, use_amp, use_grad_scaler = _resolve_dtype(dev, dtype)
    return DeviceConfig(
        device=dev,
        dtype=resolved_dtype,
        use_amp=use_amp,
        use_grad_scaler=use_grad_scaler,
        pin_memory=(dev.type == "cuda"),
        device_name=name,
    )


def seed_everything(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, CPU, CUDA, and MPS."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


@contextlib.contextmanager
def inference_mode_eval(model: torch.nn.Module) -> Iterator[None]:
    """Temporarily set a module to eval mode and disable gradients."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        if was_training:
            model.train()
