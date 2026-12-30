"""Unit tests for lightweight 4-band architectures and hardware-agnostic FLOPs profiler."""

from __future__ import annotations

import torch

from cubesat_edge.models.profiler import profile_model_complexity
from cubesat_edge.models.tiny_unet import build_model


def test_mobilenetv2_lite_unet_shape_and_size_budget() -> None:
    model = build_model("mobilenetv2_lite_unet", in_channels=4, num_classes=4, pretrained=False)
    x = torch.randn(2, 4, 256, 256)
    y = model(x)
    assert y.shape == (2, 4, 256, 256)

    prof = profile_model_complexity(model, input_shape=(1, 4, 256, 256))
    assert prof["total_params"] > 0
    assert prof["gflops"] > 0
    assert prof["theoretical_fp32_mb"] < 5.0, (
        f"Expected FP32 model < 5 MB for CubeSat edge target, got {prof['theoretical_fp32_mb']} MB"
    )


def test_tiny_depthwise_unet_shape_and_profiler() -> None:
    model = build_model("tiny_depthwise_unet", in_channels=4, num_classes=4, pretrained=False)
    x = torch.randn(1, 4, 128, 128)
    y = model(x)
    assert y.shape == (1, 4, 128, 128)
    prof = profile_model_complexity(model, input_shape=(1, 4, 256, 256))
    assert prof["theoretical_fp32_mb"] < 1.0
