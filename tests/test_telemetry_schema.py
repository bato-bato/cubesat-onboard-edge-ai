"""Unit tests for configuration validation and Telemetry Calibration / Handoff schemas."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from cubesat_edge.config import DataConfig, load_config
from cubesat_edge.schemas import (
    OBCEPSHealthTelemetry,
    OrbitalTelemetry,
    RFLinkTelemetry,
    SpaceToGroundHandoffBatch,
    SpaceToGroundHandoffRecord,
    TelemetryCalibrationPacket,
    export_json_schemas,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_default_yaml_config_loads_cleanly() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    assert cfg.data.bands == ("B02", "B03", "B04", "B08")
    assert cfg.orbit.ground_station_name == "Hanoi-GS"
    assert cfg.orbit.duration_days == 14


def test_data_config_rejects_swir_and_cirrus_leakage() -> None:
    with pytest.raises(ValidationError, match="SWIR/Cirrus"):
        DataConfig(bands=("B02", "B03", "B04", "B10"))
    with pytest.raises(ValidationError, match="SWIR/Cirrus"):
        DataConfig(bands=("B02", "B03", "B04", "B11"))


def test_telemetry_calibration_packet_valid() -> None:
    packet = TelemetryCalibrationPacket(
        satellite_id="VIN-CUBESAT-3U-01",
        received_at_utc=datetime(2026, 12, 30, 6, 0, tzinfo=UTC),
        orbital=OrbitalTelemetry(
            timestamp_utc=datetime(2026, 12, 30, 5, 59, tzinfo=UTC),
            tle_line1="1 99999U 26001A   26364.25000000  .00001234  00000-0  65000-4 0  9991",
            tle_line2="2 99999  97.6000 100.0000 0001500  90.0000 270.0000 15.06000000    12",
            altitude_km=550.2,
            in_sunlight=True,
        ),
        rf_link=RFLinkTelemetry(
            ground_station_id="Hanoi-GS",
            pass_id="PASS-20261230-01",
            band="X-band",
            elevation_deg=34.5,
            snr_db=14.2,
            rssi_dbm=-82.5,
            packet_loss_rate=0.012,
            measured_goodput_mbps=18.4,
        ),
        obc_eps=OBCEPSHealthTelemetry(
            obc_cpu_load_pct=42.0,
            obc_temp_c=31.5,
            buffer_used_mb=96.0,
            buffer_capacity_mb=256.0,
            battery_soc_pct=84.5,
            battery_voltage_v=8.1,
        ),
    )
    assert packet.obc_eps.buffer_used_mb < packet.obc_eps.buffer_capacity_mb


def test_obc_rejects_buffer_overflow_above_capacity() -> None:
    with pytest.raises(ValidationError, match="cannot exceed"):
        OBCEPSHealthTelemetry(
            obc_cpu_load_pct=50.0,
            obc_temp_c=35.0,
            buffer_used_mb=300.0,
            buffer_capacity_mb=256.0,
            battery_soc_pct=70.0,
            battery_voltage_v=7.9,
        )


def test_space_to_ground_handoff_valid_and_invalid_bbox() -> None:
    record = SpaceToGroundHandoffRecord(
        scene_id="S2A_VN_20260715_T48PXS",
        captured_at_utc=datetime(2026, 7, 15, 3, 25, tzinfo=UTC),
        bbox_wgs84=(105.5, 9.8, 106.0, 10.3),
        predicted_cloud_fraction=0.82,
        onboard_decision="discard",
        recommended_ground_action="sar_fallback",
        model_variant="tiny_unet_int8_onnx",
        policy="edge_ai_priority",
    )
    batch = SpaceToGroundHandoffBatch(
        mission_id="VN-14D-REPLAY",
        generated_at_utc=datetime(2026, 12, 30, 7, 0, tzinfo=UTC),
        ground_station="Hanoi-GS",
        records=[record],
    )
    assert len(batch.records) == 1

    pending_rec = SpaceToGroundHandoffRecord(
        scene_id="S2A_VN_20260714_PENDING",
        captured_at_utc=datetime(2026, 7, 14, 3, 30, tzinfo=UTC),
        bbox_wgs84=(105.5, 9.8, 106.0, 10.3),
        predicted_cloud_fraction=0.18,
        onboard_decision="buffered_pending",
        recommended_ground_action="pending_downlink",
        model_variant="rgb_nir_heuristic",
        policy="heuristic_priority",
    )
    assert pending_rec.onboard_decision == "buffered_pending"
    assert pending_rec.recommended_ground_action == "pending_downlink"

    with pytest.raises(ValidationError, match="Invalid longitude"):
        SpaceToGroundHandoffRecord(
            scene_id="BAD_BBOX",
            captured_at_utc=datetime(2026, 7, 15, 3, 25, tzinfo=UTC),
            bbox_wgs84=(106.0, 9.8, 105.5, 10.3),
            predicted_cloud_fraction=0.1,
            onboard_decision="downlink",
            recommended_ground_action="optical_ready",
            model_variant="tiny_unet_int8_onnx",
            policy="edge_ai_priority",
        )


def test_export_json_schemas_matches_checked_in_files(tmp_path: Path) -> None:
    exported = export_json_schemas(tmp_path)
    for key, filename in [
        ("telemetry_calibration", "telemetry_calibration.schema.json"),
        ("space_to_ground_handoff", "space_to_ground_handoff.schema.json"),
    ]:
        checked_in = REPO_ROOT / "schemas" / filename
        assert checked_in.exists(), f"Missing checked-in schema: {checked_in}"
        assert json.loads(exported[key].read_text("utf-8")) == json.loads(
            checked_in.read_text("utf-8")
        )
