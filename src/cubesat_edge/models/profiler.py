"""Hardware-agnostic model complexity profiler (Params, MACs, FLOPs, theoretical FP32 size)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def profile_model_complexity(
    model: nn.Module,
    input_shape: tuple[int, int, int, int] = (1, 4, 256, 256),
) -> dict[str, Any]:
    """Measure exact Params, Conv/Linear MACs, FLOPs (2*MACs), and theoretical FP32 size.

    Hardware-agnostic metrics are independent of x86/ARM host quirks and serve as the
    primary complexity reference for CubeSat OBC/VPU feasibility sizing.
    """
    was_training = model.training
    model.eval()

    macs_total = 0
    handles: list[Any] = []

    def conv_hook(module: nn.Conv2d, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal macs_total
        batch, out_c, out_h, out_w = out.shape
        k_h, k_w = module.kernel_size
        kernel_ops = (module.in_channels // module.groups) * k_h * k_w
        macs_total += int(batch * out_c * out_h * out_w * kernel_ops)

    def linear_hook(module: nn.Linear, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal macs_total
        batch = out.numel() // module.out_features
        macs_total += int(batch * module.in_features * module.out_features)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    device = next(model.parameters()).device
    dummy = torch.zeros(input_shape, dtype=torch.float32, device=device)
    with torch.no_grad():
        _ = model(dummy)

    for h in handles:
        h.remove()
    if was_training:
        model.train()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    fp32_size_mb = (total_params * 4) / (1024.0 * 1024.0)
    flops_total = 2 * macs_total

    return {
        "input_shape": list(input_shape),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "params_m": round(total_params / 1e6, 4),
        "macs": int(macs_total),
        "gmacs": round(macs_total / 1e9, 4),
        "flops": int(flops_total),
        "gflops": round(flops_total / 1e9, 4),
        "theoretical_fp32_mb": round(fp32_size_mb, 3),
    }
