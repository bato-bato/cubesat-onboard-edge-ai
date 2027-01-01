"""Typed configuration models and YAML loader for cubesat-onboard-edge-ai."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

ALLOWED_CUBESAT_BANDS = ("B02", "B03", "B04", "B08")


class DataConfig(BaseModel):
    """Dataset configuration strictly limited to 4-band L1C (RGB + NIR)."""

    dataset_id: str = "tacofoundation:cloudsen12-l1c"
    bands: tuple[str, ...] = Field(
        default=ALLOWED_CUBESAT_BANDS,
        description="Strictly RGB+NIR optical bands matching 3U CubeSat payloads (no SWIR/Cirrus).",
    )
    patch_size: int = Field(default=256, ge=64, le=512)
    max_samples: int = Field(default=480, ge=30)
    train_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    seed: int = 42
    reflectance_scale: float = Field(default=10000.0, gt=0.0)
    clip_max: float = Field(default=1.5, gt=0.0)

    @field_validator("bands")
    @classmethod
    def validate_no_swir_or_cirrus_leakage(cls, bands: tuple[str, ...]) -> tuple[str, ...]:
        forbidden = {"B09", "B10", "B11", "B12"}
        leaked = forbidden.intersection(bands)
        if leaked:
            raise ValueError(
                f"Forbidden Sentinel-2 SWIR/Cirrus bands detected: {sorted(leaked)}. "
                f"Only CubeSat-like RGB/RGB+NIR bands {ALLOWED_CUBESAT_BANDS} are permitted."
            )
        if not set(bands).issubset(set(ALLOWED_CUBESAT_BANDS)):
            raise ValueError(f"Unsupported bands {bands}; allowed: {ALLOWED_CUBESAT_BANDS}")
        if len(bands) not in (3, 4):
            raise ValueError("CubeSat optical payload config must use 3 (RGB) or 4 (RGB+NIR) bands.")
        return bands


class DegradationConfig(BaseModel):
    """CubeSat sensor degradation test suite parameters."""

    psf_sigma_px: float = Field(default=1.2, ge=0.0)
    gsd_downsample_factor: float = Field(default=2.0, ge=1.0)
    shot_noise_scale: float = Field(default=0.015, ge=0.0)
    readout_noise_std: float = Field(default=0.008, ge=0.0)
    gain_drift: float = Field(default=0.05, ge=0.0, le=0.5)
    seed: int = 42


class OrbitConfig(BaseModel):
    """3U CubeSat LEO SSO orbit & Hanoi ground-station parameters."""

    satellite_name: str = "VIN-CUBESAT-3U-SIM"
    altitude_km: float = Field(default=550.0, ge=300.0, le=1200.0)
    inclination_deg: float = Field(default=97.6, ge=0.0, le=180.0)
    duration_days: int = Field(default=14, ge=1, le=90)
    step_seconds: int = Field(default=30, ge=5, le=300)
    ground_station_name: str = "Hanoi-GS"
    ground_station_lat: float = Field(default=21.0285, ge=-90.0, le=90.0)
    ground_station_lon: float = Field(default=105.8542, ge=-180.0, le=180.0)
    ground_station_elev_m: float = Field(default=15.0, ge=-100.0, le=9000.0)
    min_elevation_deg: float = Field(default=10.0, ge=0.0, le=60.0)


class DownlinkConfig(BaseModel):
    """Onboard buffer and downlink simulation parameters."""

    downlink_rate_mbps: float = Field(default=10.0, gt=0.1, le=500.0)
    protocol_overhead: float = Field(default=0.15, ge=0.0, lt=0.8)
    onboard_buffer_mb: float = Field(default=256.0, gt=1.0)
    scene_size_mb: float = Field(default=12.0, gt=0.1)
    cloud_discard_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    usable_ground_truth_threshold: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Ground-truth cloud fraction below which a scene is considered scientifically usable.",
    )
    policy: Literal[
        "no_filter",
        "heuristic",
        "heuristic_priority",
        "edge_ai_fifo",
        "edge_ai_priority",
    ] = "edge_ai_priority"


class ProjectConfig(BaseModel):
    """Top-level configuration container."""

    data: DataConfig = Field(default_factory=DataConfig)
    degradation: DegradationConfig = Field(default_factory=DegradationConfig)
    orbit: OrbitConfig = Field(default_factory=OrbitConfig)
    downlink: DownlinkConfig = Field(default_factory=DownlinkConfig)


def load_config(path: str | Path) -> ProjectConfig:
    """Load and validate a YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return ProjectConfig.model_validate(raw)
