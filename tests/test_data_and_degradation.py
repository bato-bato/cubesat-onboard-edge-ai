"""Unit tests for 4-band L1C data loader and CubeSat sensor degradation suite."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cubesat_edge.config import DegradationConfig
from cubesat_edge.data.cloudsen12 import (
    CloudSEN12L1CDataset,
    cloud_fraction_from_mask,
    validate_cubesat_bands,
)
from cubesat_edge.data.degradation import (
    DEGRADATION_PRESETS,
    CubeSatDegradation,
    degrade_l1c_patch,
)


def test_validate_cubesat_bands_prevents_swir_cirrus_leakage() -> None:
    assert validate_cubesat_bands(("B02", "B03", "B04", "B08")) == [2, 3, 4, 8]
    assert validate_cubesat_bands(("B02", "B03", "B04")) == [2, 3, 4]
    for bad_band in ("B09", "B10", "B11", "B12"):
        with pytest.raises(ValueError, match="SWIR/Cirrus"):
            validate_cubesat_bands(("B02", "B03", "B04", bad_band))


def test_degradation_is_deterministic_and_modifies_signal() -> None:
    rng = np.random.default_rng(0)
    patch = rng.uniform(0.05, 0.8, size=(4, 64, 64)).astype(np.float32)

    clean = degrade_l1c_patch(patch, DEGRADATION_PRESETS["clean"])
    np.testing.assert_allclose(clean, patch, atol=1e-6)

    mod_a = degrade_l1c_patch(patch, DEGRADATION_PRESETS["moderate"], sample_seed=123)
    mod_b = degrade_l1c_patch(patch, DEGRADATION_PRESETS["moderate"], sample_seed=123)
    mod_c = degrade_l1c_patch(patch, DEGRADATION_PRESETS["moderate"], sample_seed=456)

    np.testing.assert_array_equal(mod_a, mod_b)
    assert not np.allclose(mod_a, mod_c)
    assert mod_a.shape == patch.shape
    assert mod_a.dtype == np.float32
    assert float(mod_a.min()) >= 0.0
    assert float(mod_a.max()) <= 1.5


def test_psf_blur_reduces_high_frequency_variance() -> None:
    checker = np.indices((64, 64)).sum(axis=0) % 2
    patch = np.stack([checker.astype(np.float32) * 0.8] * 4, axis=0)
    cfg = DegradationConfig(
        psf_sigma_px=1.5,
        gsd_downsample_factor=1.0,
        shot_noise_scale=0.0,
        readout_noise_std=0.0,
        gain_drift=0.0,
    )
    blurred = degrade_l1c_patch(patch, cfg)
    assert float(blurred.std()) < float(patch.std()) * 0.6


def test_cloud_fraction_from_mask() -> None:
    mask = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    assert cloud_fraction_from_mask(mask, include_shadow=False) == pytest.approx(0.5)
    assert cloud_fraction_from_mask(mask, include_shadow=True) == pytest.approx(0.75)


def test_dataset_lazy_loading_and_degradation_transform(tmp_path: Path) -> None:
    split_dir = tmp_path / "train"
    split_dir.mkdir(parents=True)
    img = np.full((4, 32, 32), 2500, dtype=np.uint16)
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[:16, :] = 1
    np.savez_compressed(split_dir / "sample_0.npz", image=img, mask=mask)

    manifest = pd.DataFrame(
        [
            {
                "sample_id": "sample_0",
                "split": "train",
                "file_path": "train/sample_0.npz",
                "country": "TestLand",
                "roi_id": "ROI_1",
                "s2_id": "S2A_TEST",
                "centroid_wkt": "POINT (0 0)",
                "time_start": 0.0,
                "clear_frac": 0.5,
                "thick_cloud_frac": 0.5,
                "thin_cloud_frac": 0.0,
                "cloud_shadow_frac": 0.0,
                "cloud_frac": 0.5,
            }
        ]
    )
    manifest.to_csv(tmp_path / "manifest.csv", index=False)

    ds = CloudSEN12L1CDataset(
        tmp_path,
        split="train",
        degradation=CubeSatDegradation(DEGRADATION_PRESETS["mild"]),
    )
    x, y = ds[0]
    assert x.shape == (4, 32, 32)
    assert y.shape == (32, 32)
    assert float(x.min()) >= 0.0
    assert set(y.unique().tolist()) == {0, 1}

    ds_aug = CloudSEN12L1CDataset(tmp_path, split="train", augment=True, seed=123)
    xa, ya = ds_aug[0]
    assert xa.shape == (4, 32, 32)
    assert ya.shape == (32, 32)
    assert ds_aug._rng is not None


def test_degradation_handles_odd_patch_shapes_without_zoom_crash() -> None:
    rng = np.random.default_rng(7)
    for h, w in [(63, 65), (51, 49), (37, 41)]:
        patch = rng.uniform(0.05, 0.85, size=(4, h, w)).astype(np.float32)
        for preset in ("mild", "moderate", "severe"):
            out = degrade_l1c_patch(patch, DEGRADATION_PRESETS[preset], sample_seed=99)
            assert out.shape == (4, h, w)
            assert out.dtype == np.float32
            assert np.isfinite(out).all()
