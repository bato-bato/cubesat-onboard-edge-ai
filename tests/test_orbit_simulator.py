"""Unit tests for 14-day LEO CubeSat orbit propagation and Hanoi pass scheduling."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from cubesat_edge.config import OrbitConfig
from cubesat_edge.sim.orbit import (
    compute_pass_budget_mb,
    satellite_from_tle,
    simulate_hanoi_passes,
)


def test_compute_pass_budget_mb() -> None:
    # 10 Mbps * (1 - 0.15) = 8.5 Mbps -> over 80 seconds = 85 MB
    assert compute_pass_budget_mb(80.0, 10.0, 0.15) == pytest.approx(85.0)
    assert compute_pass_budget_mb(0.0, 10.0, 0.15) == 0.0


def test_14day_sso_hanoi_passes_geometry_and_determinism() -> None:
    cfg = OrbitConfig(duration_days=14, min_elevation_deg=10.0, altitude_km=550.0)
    start = datetime(2026, 7, 1, 0, 0, 0, tzinfo=UTC)

    res_a = simulate_hanoi_passes(cfg, start_utc=start, downlink_rate_mbps=10.0)
    res_b = simulate_hanoi_passes(cfg, start_utc=start, downlink_rate_mbps=10.0)

    # Deterministic repeatability
    assert len(res_a.passes) == len(res_b.passes)
    assert 520.0 <= res_a.mean_altitude_km <= 585.0
    # 550 km SSO over Hanoi (~21N) yields roughly 2-4 passes/day above 10 deg
    assert 20 <= len(res_a.passes) <= 70
    assert 0.50 <= res_a.sunlit_fraction <= 0.85
    assert len(res_a.imaging_opportunities) >= 5

    for p in res_a.passes:
        assert p.aos_utc < p.los_utc
        assert p.aos_utc <= p.max_elev_utc <= p.los_utc
        assert p.max_elevation_deg >= cfg.min_elevation_deg - 0.1
        assert 10.0 <= p.duration_sec <= 900.0
        assert p.downlink_capacity_mb > 0.0


def test_real_norad_tle_ingestion() -> None:
    # Sample valid Sentinel-2A style SSO NORAD TLE
    line1 = "1 40697U 15028A   26182.50000000  .00000123  00000-0  52000-4 0  9995"
    line2 = "2 40697  98.5680 250.1234 0001200  90.0000 270.0000 14.30818000570001"
    sat = satellite_from_tle("SENTINEL-2A-SAMPLE", line1, line2)
    cfg = OrbitConfig(duration_days=3, min_elevation_deg=10.0)
    res = simulate_hanoi_passes(
        cfg,
        start_utc=datetime(2026, 7, 1, 0, 0, 0, tzinfo=UTC),
        satellite=sat,
    )
    assert len(res.passes) >= 3
    assert 750.0 <= res.mean_altitude_km <= 820.0


def test_orbit_imaging_opportunities_flushes_active_tail_span() -> None:
    # Find a known daytime Vietnam overpass and end a 1-day window right inside that overpass
    cfg_full = OrbitConfig(duration_days=1, min_elevation_deg=10.0, altitude_km=550.0)
    start_full = datetime(2026, 7, 1, 0, 0, 0, tzinfo=UTC)
    res_full = simulate_hanoi_passes(cfg_full, start_utc=start_full)
    assert len(res_full.imaging_opportunities) >= 1

    # Shift start so the exact overpass falls at the very end of the 1-day window
    opp_t = res_full.imaging_opportunities[0].timestamp_utc
    from datetime import timedelta

    from cubesat_edge.sim.orbit import build_sso_satellite

    sat = build_sso_satellite(cfg_full, epoch_utc=start_full)
    # Last sample in np.arange(0, 86400, step_seconds) is at start + 86400 - step_seconds,
    # so this places the final grid timestamp exactly on opp_t (guaranteeing in_vn[-1] == True).
    tail_start = opp_t - timedelta(days=1) + timedelta(seconds=cfg_full.step_seconds)
    res_tail = simulate_hanoi_passes(cfg_full, start_utc=tail_start, satellite=sat)
    assert len(res_tail.imaging_opportunities) >= 1
    assert abs((res_tail.imaging_opportunities[-1].timestamp_utc - opp_t).total_seconds()) <= 180.0
