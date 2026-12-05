"""Moves of tensors and modules between devices. A copy between two different CUDA devices goes through host memory,
so nothing depends on a working peer-to-peer path between the GPUs. No branch on a model name or type."""

import torch


def _cuda_index(device) -> int | None:
    """The index of a CUDA device (the current one for a bare "cuda"); None for any other device."""
    if isinstance(device, (str, int)):
        device = torch.device(device)
    if getattr(device, "type", None) != "cuda":
        return None
    if device.index is not None:
        return device.index
    return torch.cuda.current_device() if torch.cuda.is_available() else 0


def _between_two_cuda_devices(source, target) -> bool:
    a, b = _cuda_index(source), _cuda_index(target)
    return a is not None and b is not None and a != b


def to_device(t: torch.Tensor, device) -> torch.Tensor:
    """`t` on `device`; through host memory when `t` is on one CUDA device and `device` is another."""
    if _between_two_cuda_devices(t.device, device):
        return t.cpu().to(device)
    return t.to(device)


def module_to_device(module: torch.nn.Module, device) -> torch.nn.Module:
    """`module` (parameters and buffers) on `device`, one tensor at a time like `Module.to` (a tied parameter stays one
    object); a tensor on one CUDA device that goes to another passes through host memory. Returns the module."""
    return module._apply(lambda t: to_device(t, device))
