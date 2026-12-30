"""Lightweight 4-band L1C cloud segmentation models designed for CubeSat edge inference.

All layers rely strictly on INT8-quantization-friendly primitives (Conv2d, BatchNorm2d,
ReLU/ReLU6, bilinear upsampling) to preserve accuracy under ONNX Static INT8 PTQ.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


class DepthwiseSeparableConv(nn.Module):
    """Compact depthwise-separable Conv-BN-ReLU block."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    """Bilinear upsampling + skip concatenation + depthwise-separable fusion."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.fuse = nn.Sequential(
            DepthwiseSeparableConv(in_ch + skip_ch, out_ch),
            DepthwiseSeparableConv(out_ch, out_ch),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([x, skip], dim=1))


class MobileNetV2LiteUNet(nn.Module):
    """Truncated MobileNetV2 (stride 2..16) encoder + lightweight depthwise UNet decoder.

    Why truncated at stride 16 (features[:14]):
      - Drops the heavy 320->1280 tail blocks that dominate parameter count (>75% of MobileNetV2).
      - Keeps total size ~0.55M params (~2.2 MB FP32, ~0.6 MB INT8), well below the <5 MB budget.
      - Uses strictly ReLU/ReLU6 activations for clean ONNX Static INT8 quantization.
      - Adapts stem Conv2d from 3 -> 4 channels (B02, B03, B04, B08) cleanly from ImageNet weights.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v2(weights=weights).features

        # Adapt first conv from 3 channels to 4 (RGB+NIR) without breaking pretrained initialization
        orig_conv: nn.Conv2d = backbone[0][0]
        new_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=orig_conv.out_channels,
            kernel_size=orig_conv.kernel_size,
            stride=orig_conv.stride,
            padding=orig_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            if pretrained and in_channels >= 3:
                # CloudSEN12 bands are [B02(Blue), B03(Green), B04(Red), B08(NIR)]
                # Map RGB weights in B,G,R order and initialize NIR with mean RGB weights
                w = orig_conv.weight  # (32, 3, 3, 3) in R,G,B order
                new_conv.weight[:, 0] = w[:, 2]  # Blue
                new_conv.weight[:, 1] = w[:, 1]  # Green
                new_conv.weight[:, 2] = w[:, 0]  # Red
                if in_channels == 4:
                    new_conv.weight[:, 3] = w.mean(dim=1)
        backbone[0][0] = new_conv

        # Encoder stages:
        # s1 (stride 2): 16 ch  | features[0:2]
        # s2 (stride 4): 24 ch  | features[2:4]
        # s3 (stride 8): 32 ch  | features[4:7]
        # s4 (stride 16): 96 ch | features[7:14]
        self.enc1 = nn.Sequential(*backbone[0:2])
        self.enc2 = nn.Sequential(*backbone[2:4])
        self.enc3 = nn.Sequential(*backbone[4:7])
        self.enc4 = nn.Sequential(*backbone[7:14])

        # Lightweight skip stem at full resolution (stride 1) for sharp cloud edges
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )

        self.up3 = UpBlock(96, 32, 48)
        self.up2 = UpBlock(48, 24, 32)
        self.up1 = UpBlock(32, 16, 24)
        self.up0 = UpBlock(24, 16, 16)
        self.head = nn.Conv2d(16, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)

        d3 = self.up3(s4, s3)
        d2 = self.up2(d3, s2)
        d1 = self.up1(d2, s1)
        d0 = self.up0(d1, s0)
        return self.head(d0)


class TinyDepthwiseUNet(nn.Module):
    """Ultra-compact scratch-trainable depthwise UNet (~160k params, <0.7 MB FP32)."""

    def __init__(self, in_channels: int = 4, num_classes: int = 4, base_ch: int = 24) -> None:
        super().__init__()
        self.e1 = nn.Sequential(
            nn.Conv2d(in_channels, base_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.ReLU(inplace=True),
            DepthwiseSeparableConv(base_ch, base_ch),
        )
        self.e2 = nn.Sequential(nn.MaxPool2d(2), DepthwiseSeparableConv(base_ch, base_ch * 2))
        self.e3 = nn.Sequential(nn.MaxPool2d(2), DepthwiseSeparableConv(base_ch * 2, base_ch * 4))
        self.e4 = nn.Sequential(nn.MaxPool2d(2), DepthwiseSeparableConv(base_ch * 4, base_ch * 6))

        self.u3 = UpBlock(base_ch * 6, base_ch * 4, base_ch * 4)
        self.u2 = UpBlock(base_ch * 4, base_ch * 2, base_ch * 2)
        self.u1 = UpBlock(base_ch * 2, base_ch, base_ch)
        self.head = nn.Conv2d(base_ch, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.e1(x)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        b = self.e4(s3)
        d3 = self.u3(b, s3)
        d2 = self.u2(d3, s2)
        d1 = self.u1(d2, s1)
        return self.head(d1)


def build_model(
    arch: str = "mobilenetv2_lite_unet",
    in_channels: int = 4,
    num_classes: int = 4,
    pretrained: bool = True,
) -> nn.Module:
    """Factory for supported lightweight CubeSat cloud segmentation architectures."""
    if arch == "mobilenetv2_lite_unet":
        return MobileNetV2LiteUNet(
            in_channels=in_channels,
            num_classes=num_classes,
            pretrained=pretrained,
        )
    if arch == "tiny_depthwise_unet":
        return TinyDepthwiseUNet(in_channels=in_channels, num_classes=num_classes)
    raise ValueError(f"Unsupported architecture '{arch}'")
