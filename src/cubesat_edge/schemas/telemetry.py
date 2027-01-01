"""Telemetry Calibration Schema (Simulator -> Operational Digital Twin) & Handoff Schema.

This module explicitly defines the real satellite telemetry inputs required to calibrate
this pre-flight simulator into an operational Digital Twin once flight hardware is on orbit,
as well as the Space-to-Ground metadata handoff format consumed by `vietflood-sar-optical`.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class OrbitalTelemetry(BaseModel):
    """Live orbital state telemetry needed to synchronize ground-pass windows."""

    timestamp_utc: datetime
    tle_line1: str = Field(..., min_length=60, max_length=72, description="NORAD TLE line 1")
    tle_line2: str = Field(..., min_length=60, max_length=72, description="NORAD TLE line 2")
    altitude_km: float = Field(..., ge=200.0, le=2000.0)
    in_sunlight: bool = Field(..., description="True when illuminated; False during eclipse.")
    nadir_off_pointing_deg: float = Field(default=0.0, ge=0.0, le=60.0)


class RFLinkTelemetry(BaseModel):
    """Measured ground-station RF link telemetry used to calibrate downlink throughput."""

    ground_station_id: str = Field(..., min_length=2)
    pass_id: str = Field(..., min_length=2)
    band: Literal["UHF", "S-band", "X-band"] = "X-band"
    elevation_deg: float = Field(..., ge=0.0, le=90.0)
    snr_db: float = Field(..., ge=-20.0, le=50.0, description="Measured signal-to-noise ratio (dB)")
    rssi_dbm: float = Field(..., ge=-150.0, le=-20.0, description="Received signal strength (dBm)")
    packet_loss_rate: float = Field(..., ge=0.0, le=1.0)
    measured_goodput_mbps: float = Field(..., ge=0.0, le=500.0)


class OBCEPSHealthTelemetry(BaseModel):
    """Onboard Computer (OBC) & Electrical Power System (EPS) health telemetry."""

    obc_cpu_load_pct: float = Field(..., ge=0.0, le=100.0)
    obc_temp_c: float = Field(..., ge=-40.0, le=105.0)
    buffer_used_mb: float = Field(..., ge=0.0)
    buffer_capacity_mb: float = Field(..., gt=0.0)
    battery_soc_pct: float = Field(..., ge=0.0, le=100.0)
    battery_voltage_v: float = Field(..., ge=5.0, le=32.0)
    safe_mode_active: bool = False

    @model_validator(mode="after")
    def validate_buffer_not_exceeding_capacity(self) -> OBCEPSHealthTelemetry:
        if self.buffer_used_mb > self.buffer_capacity_mb:
            raise ValueError(
                f"buffer_used_mb ({self.buffer_used_mb}) cannot exceed "
                f"buffer_capacity_mb ({self.buffer_capacity_mb})."
            )
        return self


class TelemetryCalibrationPacket(BaseModel):
    """Unified telemetry packet bridging pre-flight simulation to an Operational Digital Twin."""

    schema_version: str = Field(default="1.0.0")
    satellite_id: str = Field(..., min_length=2)
    received_at_utc: datetime
    orbital: OrbitalTelemetry
    rf_link: RFLinkTelemetry | None = Field(
        default=None,
        description="Present during active ground-station contact passes.",
    )
    obc_eps: OBCEPSHealthTelemetry


class SpaceToGroundHandoffRecord(BaseModel):
    """Per-scene metadata emitted by onboard screening for ground-segment tasking.

    Consumed by sister repository `vietflood-sar-optical`: when `recommended_ground_action`
    is `sar_fallback`, the ground pipeline automatically prioritizes Sentinel-1 SAR inference.
    """

    scene_id: str = Field(..., min_length=3)
    captured_at_utc: datetime
    bbox_wgs84: tuple[float, float, float, float] = Field(
        ...,
        description="[min_lon, min_lat, max_lon, max_lat] in WGS84 degrees.",
    )
    predicted_cloud_fraction: float = Field(..., ge=0.0, le=1.0)
    onboard_decision: Literal[
        "downlink",
        "discard",
        "dropped_buffer_overflow",
        "buffered_pending",
    ]
    recommended_ground_action: Literal[
        "optical_ready",
        "sar_fallback",
        "retry_capture",
        "pending_downlink",
    ]
    model_variant: str = Field(..., description="e.g. tiny_unet_int8_onnx")
    policy: Literal[
        "no_filter",
        "heuristic",
        "heuristic_priority",
        "edge_ai_fifo",
        "edge_ai_priority",
    ]
    pass_id: str | None = Field(default=None, description="Assigned Hanoi downlink pass ID.")

    @model_validator(mode="after")
    def validate_bbox(self) -> SpaceToGroundHandoffRecord:
        min_lon, min_lat, max_lon, max_lat = self.bbox_wgs84
        if not (-180.0 <= min_lon < max_lon <= 180.0):
            raise ValueError(f"Invalid longitude bounds in bbox: {self.bbox_wgs84}")
        if not (-90.0 <= min_lat < max_lat <= 90.0):
            raise ValueError(f"Invalid latitude bounds in bbox: {self.bbox_wgs84}")
        return self


class SpaceToGroundHandoffBatch(BaseModel):
    """Batch container of Space-to-Ground handoff records for a simulation window."""

    schema_version: str = Field(default="1.0.0")
    mission_id: str
    generated_at_utc: datetime
    ground_station: str
    records: list[SpaceToGroundHandoffRecord]


def export_json_schemas(output_dir: str | Path) -> dict[str, Path]:
    """Export versioned JSON Schema files for Telemetry Calibration and Handoff contracts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    telemetry_path = out / "telemetry_calibration.schema.json"
    handoff_path = out / "space_to_ground_handoff.schema.json"

    telemetry_path.write_text(
        json.dumps(TelemetryCalibrationPacket.model_json_schema(), indent=2) + "\n",
        encoding="utf-8",
    )
    handoff_path.write_text(
        json.dumps(SpaceToGroundHandoffBatch.model_json_schema(), indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "telemetry_calibration": telemetry_path,
        "space_to_ground_handoff": handoff_path,
    }
