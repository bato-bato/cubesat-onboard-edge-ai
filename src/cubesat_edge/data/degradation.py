"""CubeSat Sensor Degradation Test Suite.

Sentinel-2 MSI has higher optical MTF, narrower SNR bounds, and finer radiometric
calibration than typical 3U CubeSat optical imagers. This module deterministically
simulates CubeSat-like optical & sensor degradation on 4-band TOA reflectance patches
so model robustness can be quantitatively stress-tested.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

from cubesat_edge.config import DegradationConfig

DEGRADATION_PRESETS: dict[str, DegradationConfig] = {
    "clean": DegradationConfig(
        psf_sigma_px=0.0,
        gsd_downsample_factor=1.0,
        shot_noise_scale=0.0,
        readout_noise_std=0.0,
        gain_drift=0.0,
        seed=42,
    ),
    "mild": DegradationConfig(
        psf_sigma_px=0.8,
        gsd_downsample_factor=1.5,
        shot_noise_scale=0.010,
        readout_noise_std=0.005,
        gain_drift=0.03,
        seed=42,
    ),
    "moderate": DegradationConfig(
        psf_sigma_px=1.2,
        gsd_downsample_factor=2.0,
        shot_noise_scale=0.015,
        readout_noise_std=0.008,
        gain_drift=0.05,
        seed=42,
    ),
    "severe": DegradationConfig(
        psf_sigma_px=1.8,
        gsd_downsample_factor=3.0,
        shot_noise_scale=0.025,
        readout_noise_std=0.015,
        gain_drift=0.10,
        seed=42,
    ),
}


def degrade_l1c_patch(
    image: np.ndarray,
    config: DegradationConfig,
    sample_seed: int | None = None,
    clip_max: float = 1.5,
) -> np.ndarray:
    """Apply deterministic CubeSat optical & sensor degradation to a (C, H, W) float32 patch.

    Steps:
      1. Optical Point Spread Function (PSF) Gaussian blur.
      2. GSD spatial resolution downgrade (downsample then bilinear upsample back to HxW).
      3. Per-band radiometric gain/exposure drift.
      4. Signal-dependent photon shot noise + additive Gaussian readout noise.
    """
    if image.ndim != 3:
        raise ValueError(f"Expected (C, H, W) patch, got shape {image.shape}")

    out = image.astype(np.float32, copy=True)
    channels, height, width = out.shape
    rng = np.random.default_rng(config.seed if sample_seed is None else sample_seed)

    # 1. Optical PSF blur
    if config.psf_sigma_px > 0.0:
        for c in range(channels):
            out[c] = gaussian_filter(out[c], sigma=config.psf_sigma_px, mode="reflect")

    # 2. Spatial resolution downgrade (e.g., 10m -> 20m/30m equivalent GSD)
    if config.gsd_downsample_factor > 1.0:
        inv_factor = 1.0 / config.gsd_downsample_factor
        low_h = max(8, int(round(height * inv_factor)))
        low_w = max(8, int(round(width * inv_factor)))
        scale_down = (low_h / height, low_w / width)
        scale_up = (height / low_h, width / low_w)
        for c in range(channels):
            down = zoom(out[c], zoom=scale_down, order=1)
            up = zoom(down, zoom=scale_up, order=1)
            if up.shape[0] < height or up.shape[1] < width:
                pad_h = max(0, height - up.shape[0])
                pad_w = max(0, width - up.shape[1])
                up = np.pad(up, ((0, pad_h), (0, pad_w)), mode="edge")
            out[c] = up[:height, :width]

    # 3. Mild per-channel radiometric gain drift
    if config.gain_drift > 0.0:
        gains = rng.uniform(
            1.0 - config.gain_drift,
            1.0 + config.gain_drift,
            size=(channels, 1, 1),
        ).astype(np.float32)
        out = out * gains

    # 4. Photon shot noise + readout noise
    if config.shot_noise_scale > 0.0:
        shot_std = config.shot_noise_scale * np.sqrt(np.clip(out, 0.0, clip_max))
        out = out + rng.normal(0.0, 1.0, size=out.shape).astype(np.float32) * shot_std

    if config.readout_noise_std > 0.0:
        out = out + rng.normal(0.0, config.readout_noise_std, size=out.shape).astype(np.float32)

    return np.clip(out, 0.0, clip_max).astype(np.float32)


class CubeSatDegradation:
    """Callable deterministic degradation transform for datasets and evaluation."""

    def __init__(self, config: DegradationConfig, clip_max: float = 1.5) -> None:
        self.config = config
        self.clip_max = clip_max

    def __call__(self, image: np.ndarray, index: int = 0) -> np.ndarray:
        return degrade_l1c_patch(
            image=image,
            config=self.config,
            sample_seed=self.config.seed + index * 9973,
            clip_max=self.clip_max,
        )
