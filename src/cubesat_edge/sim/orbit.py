"""14-day 3U CubeSat LEO Sun-Synchronous Orbit & Hanoi ground-station pass simulator.

Uses `skyfield` + `sgp4` with analytical solar illumination checks so orbital geometry
is deterministic, fast, and runnable completely offline (with optional live TLE input).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sgp4.api import WGS72, Satrec
from skyfield.api import EarthSatellite, load, wgs84

from cubesat_edge.config import OrbitConfig

EARTH_RADIUS_KM = 6378.137
EARTH_MU_KM3_S2 = 398600.4418

# Vietnam geographic AOI bounding box [min_lon, min_lat, max_lon, max_lat]
VIETNAM_BBOX = (102.0, 8.5, 110.0, 23.5)


@dataclass(frozen=True)
class GroundPass:
    """Single ground-station contact window above minimum elevation."""

    pass_id: str
    ground_station: str
    aos_utc: datetime
    max_elev_utc: datetime
    los_utc: datetime
    duration_sec: float
    max_elevation_deg: float
    sunlit_at_culmination: bool
    downlink_capacity_mb: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["aos_utc"] = self.aos_utc.isoformat()
        d["max_elev_utc"] = self.max_elev_utc.isoformat()
        d["los_utc"] = self.los_utc.isoformat()
        return d


@dataclass(frozen=True)
class ImagingOpportunity:
    """Daytime sunlit satellite overpass inside the Vietnam AOI."""

    opp_id: str
    timestamp_utc: datetime
    subsat_lat: float
    subsat_lon: float
    altitude_km: float


@dataclass
class OrbitSimulationResult:
    """Complete 14-day orbital & Hanoi ground-pass simulation output."""

    satellite_name: str
    start_utc: datetime
    end_utc: datetime
    duration_days: int
    ground_station: str
    min_elevation_deg: float
    downlink_rate_mbps: float
    protocol_overhead: float
    passes: list[GroundPass]
    imaging_opportunities: list[ImagingOpportunity]
    sunlit_fraction: float
    mean_altitude_km: float

    def passes_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([p.to_dict() for p in self.passes])

    def summary_dict(self) -> dict[str, Any]:
        durations = [p.duration_sec for p in self.passes]
        elevations = [p.max_elevation_deg for p in self.passes]
        total_contact_min = sum(durations) / 60.0
        total_cap_mb = sum(p.downlink_capacity_mb for p in self.passes)

        by_rate = {}
        for rate in (2.0, 10.0, 50.0):
            cap = sum(
                compute_pass_budget_mb(d, rate, self.protocol_overhead) for d in durations
            )
            by_rate[f"{int(rate)}_mbps_total_mb"] = round(cap, 2)
            by_rate[f"{int(rate)}_mbps_daily_avg_mb"] = round(cap / self.duration_days, 2)

        return {
            "satellite_name": self.satellite_name,
            "ground_station": self.ground_station,
            "window_start_utc": self.start_utc.isoformat(),
            "window_end_utc": self.end_utc.isoformat(),
            "duration_days": self.duration_days,
            "min_elevation_deg": self.min_elevation_deg,
            "mean_altitude_km": round(self.mean_altitude_km, 2),
            "sunlit_fraction": round(self.sunlit_fraction, 4),
            "total_hanoi_passes": len(self.passes),
            "passes_per_day": round(len(self.passes) / self.duration_days, 2),
            "total_contact_minutes": round(total_contact_min, 2),
            "mean_pass_duration_sec": round(float(np.mean(durations)), 1) if durations else 0.0,
            "max_pass_duration_sec": round(float(np.max(durations)), 1) if durations else 0.0,
            "mean_max_elevation_deg": round(float(np.mean(elevations)), 2) if elevations else 0.0,
            "vietnam_daytime_imaging_opportunities": len(self.imaging_opportunities),
            "configured_downlink_rate_mbps": self.downlink_rate_mbps,
            "protocol_overhead": self.protocol_overhead,
            "total_downlink_capacity_mb": round(total_cap_mb, 2),
            "daily_avg_downlink_capacity_mb": round(total_cap_mb / self.duration_days, 2),
            "capacity_sensitivity_by_rate": by_rate,
        }


def compute_pass_budget_mb(
    duration_sec: float,
    downlink_rate_mbps: float,
    protocol_overhead: float = 0.15,
) -> float:
    """Compute usable payload downlink budget in Megabytes (decimal MB = 8 Mb) for a pass."""
    if duration_sec <= 0.0 or downlink_rate_mbps <= 0.0:
        return 0.0
    effective_mbps = downlink_rate_mbps * (1.0 - protocol_overhead)
    return float((effective_mbps * duration_sec) / 8.0)


def _approx_sun_unit_eci(jd_ut1: float) -> np.ndarray:
    """Low-precision astronomical Sun direction unit vector in ECI (accurate to ~0.01 deg)."""
    n = jd_ut1 - 2451545.0
    mean_lon_deg = (280.460 + 0.9856474 * n) % 360.0
    mean_anom_rad = math.radians((357.528 + 0.9856003 * n) % 360.0)
    ecl_lon_rad = math.radians(
        mean_lon_deg + 1.915 * math.sin(mean_anom_rad) + 0.020 * math.sin(2.0 * mean_anom_rad)
    )
    obliquity_rad = math.radians(23.439 - 0.0000004 * n)
    x = math.cos(ecl_lon_rad)
    y = math.cos(obliquity_rad) * math.sin(ecl_lon_rad)
    z = math.sin(obliquity_rad) * math.sin(ecl_lon_rad)
    vec = np.array([x, y, z], dtype=np.float64)
    return vec / np.linalg.norm(vec)


def is_satellite_sunlit_cylindrical(pos_eci_km: np.ndarray, jd_ut1: float) -> bool:
    """Cylindrical Earth umbra check: True if satellite is sunlit, False if in Earth's shadow."""
    sun_u = _approx_sun_unit_eci(jd_ut1)
    proj = float(np.dot(pos_eci_km, sun_u))
    if proj >= 0.0:
        return True  # Sunward hemisphere
    perp_vec = pos_eci_km - proj * sun_u
    perp_dist_km = float(np.linalg.norm(perp_vec))
    return perp_dist_km > EARTH_RADIUS_KM


def build_sso_satellite(
    config: OrbitConfig,
    epoch_utc: datetime,
    ltan_hours: float = 10.5,
) -> EarthSatellite:
    """Construct a deterministic 3U CubeSat LEO Sun-Synchronous Orbit `EarthSatellite`."""
    ts = load.timescale(builtin=True)
    semi_major_km = EARTH_RADIUS_KM + config.altitude_km
    # Mean motion in radians per minute
    mean_motion_rad_s = math.sqrt(EARTH_MU_KM3_S2 / (semi_major_km**3))
    no_kozai = mean_motion_rad_s * 60.0

    # Compute epoch days since 1949-12-31 00:00:00 UTC (sgp4init convention)
    epoch_utc = epoch_utc.astimezone(UTC)
    ref_1949 = datetime(1949, 12, 31, 0, 0, 0, tzinfo=UTC)
    epoch_days = (epoch_utc - ref_1949).total_seconds() / 86400.0

    # Approximate RAAN for desired LTAN (10:30 AM typical EO CubeSat)
    t_sky = ts.from_datetime(epoch_utc)
    sun_u = _approx_sun_unit_eci(float(t_sky.ut1))
    sun_ra_rad = math.atan2(sun_u[1], sun_u[0])
    raan_rad = (sun_ra_rad + math.radians((ltan_hours - 12.0) * 15.0)) % (2.0 * math.pi)

    satrec = Satrec()
    satrec.sgp4init(
        WGS72,
        "i",
        99901,
        epoch_days,
        0.00012,  # bstar drag term typical for 3U CubeSat at 550 km
        0.0,
        0.0,
        0.0005,  # near-circular eccentricity
        math.radians(90.0),  # argument of perigee
        math.radians(config.inclination_deg),
        math.radians(0.0),  # mean anomaly at epoch
        no_kozai,
        raan_rad,
    )
    sat = EarthSatellite.from_satrec(satrec, ts)
    sat.name = config.satellite_name
    return sat


def satellite_from_tle(name: str, line1: str, line2: str) -> EarthSatellite:
    """Create a `skyfield.EarthSatellite` directly from a real NORAD TLE (e.g. CelesTrak)."""
    ts = load.timescale(builtin=True)
    return EarthSatellite(line1.strip(), line2.strip(), name.strip(), ts)


def simulate_hanoi_passes(
    config: OrbitConfig,
    start_utc: datetime | None = None,
    downlink_rate_mbps: float = 10.0,
    protocol_overhead: float = 0.15,
    satellite: EarthSatellite | None = None,
    off_nadir_margin_deg: float = 2.0,
) -> OrbitSimulationResult:
    """Propagate orbit over `config.duration_days` and compute Hanoi passes & Vietnam imaging opps."""
    ts = load.timescale(builtin=True)
    start = (start_utc or datetime(2026, 7, 1, 0, 0, 0, tzinfo=UTC)).astimezone(UTC)
    end = start + timedelta(days=config.duration_days)

    sat = satellite or build_sso_satellite(config, epoch_utc=start)
    gs = wgs84.latlon(
        config.ground_station_lat,
        config.ground_station_lon,
        elevation_m=config.ground_station_elev_m,
    )

    t0 = ts.from_datetime(start)
    t1 = ts.from_datetime(end)
    times_ev, events = sat.find_events(gs, t0, t1, altitude_degrees=config.min_elevation_deg)

    # Pair rise (0), culminate (1), set (2) into complete GroundPass intervals
    passes: list[GroundPass] = []
    cur_aos: Any = None
    cur_max_t: Any = None
    cur_max_el: float = 0.0
    pass_idx = 0

    for t_ev, ev_code in zip(times_ev, events, strict=True):
        if ev_code == 0:
            cur_aos = t_ev
            cur_max_t = None
            cur_max_el = 0.0
        elif ev_code == 1 and cur_aos is not None:
            diff = (sat - gs).at(t_ev)
            alt_angle, _, _ = diff.altaz()
            cur_max_t = t_ev
            cur_max_el = float(alt_angle.degrees)
        elif ev_code == 2 and cur_aos is not None:
            los_dt = t_ev.utc_datetime().replace(tzinfo=UTC)
            aos_dt = cur_aos.utc_datetime().replace(tzinfo=UTC)
            if cur_max_t is None:
                mid_dt = aos_dt + (los_dt - aos_dt) / 2
                cur_max_t = ts.from_datetime(mid_dt)
                alt_angle, _, _ = (sat - gs).at(cur_max_t).altaz()
                cur_max_el = float(alt_angle.degrees)
            max_dt = cur_max_t.utc_datetime().replace(tzinfo=UTC)
            dur_s = max(0.0, (los_dt - aos_dt).total_seconds())
            pos_km = np.array(sat.at(cur_max_t).position.km, dtype=np.float64)
            sunlit_culm = is_satellite_sunlit_cylindrical(pos_km, float(cur_max_t.ut1))
            pass_idx += 1
            passes.append(
                GroundPass(
                    pass_id=f"HN-PASS-{pass_idx:03d}",
                    ground_station=config.ground_station_name,
                    aos_utc=aos_dt,
                    max_elev_utc=max_dt,
                    los_utc=los_dt,
                    duration_sec=round(dur_s, 1),
                    max_elevation_deg=round(cur_max_el, 2),
                    sunlit_at_culmination=sunlit_culm,
                    downlink_capacity_mb=round(
                        compute_pass_budget_mb(dur_s, downlink_rate_mbps, protocol_overhead), 2
                    ),
                )
            )
            cur_aos = None

    # Sample orbital state every `step_seconds` for sunlit fraction, altitude, and Vietnam AOI imaging
    total_sec = int(config.duration_days * 86400)
    step = config.step_seconds
    step_offsets = np.arange(0, total_sec, step, dtype=np.float64)
    t_grid = ts.tt_jd(t0.tt + step_offsets / 86400.0)
    geoc = sat.at(t_grid)
    subpts = wgs84.subpoint_of(geoc)
    lats = np.asarray(subpts.latitude.degrees)
    lons = np.asarray(subpts.longitude.degrees)
    alts = np.asarray(wgs84.height_of(geoc).km)
    positions_km = np.asarray(geoc.position.km).T  # (N, 3)
    ut1s = np.asarray(t_grid.ut1)

    sunlit_flags = np.array(
        [is_satellite_sunlit_cylindrical(positions_km[i], float(ut1s[i])) for i in range(len(ut1s))],
        dtype=bool,
    )

    min_lon, min_lat, max_lon, max_lat = VIETNAM_BBOX
    # Include modest cross-track off-nadir slew access (~20 deg roll at 550 km ~= 2.0 deg)
    in_vn = (
        (lons >= min_lon - off_nadir_margin_deg)
        & (lons <= max_lon + off_nadir_margin_deg)
        & (lats >= min_lat)
        & (lats <= max_lat)
        & sunlit_flags
    )

    # Group contiguous steps inside Vietnam AOI into distinct imaging opportunities
    imaging_opps: list[ImagingOpportunity] = []
    in_span = False
    span_start = 0
    opp_idx = 0
    for i, flag in enumerate(in_vn):
        if flag and not in_span:
            in_span = True
            span_start = i
        elif not flag and in_span:
            mid = (span_start + i - 1) // 2
            opp_idx += 1
            dt_mid = start + timedelta(seconds=float(step_offsets[mid]))
            imaging_opps.append(
                ImagingOpportunity(
                    opp_id=f"VN-IMG-{opp_idx:03d}",
                    timestamp_utc=dt_mid,
                    subsat_lat=round(float(lats[mid]), 3),
                    subsat_lon=round(float(lons[mid]), 3),
                    altitude_km=round(float(alts[mid]), 2),
                )
            )
            in_span = False

    if in_span:
        mid = (span_start + len(in_vn) - 1) // 2
        opp_idx += 1
        dt_mid = start + timedelta(seconds=float(step_offsets[mid]))
        imaging_opps.append(
            ImagingOpportunity(
                opp_id=f"VN-IMG-{opp_idx:03d}",
                timestamp_utc=dt_mid,
                subsat_lat=round(float(lats[mid]), 3),
                subsat_lon=round(float(lons[mid]), 3),
                altitude_km=round(float(alts[mid]), 2),
            )
        )

    return OrbitSimulationResult(
        satellite_name=sat.name or config.satellite_name,
        start_utc=start,
        end_utc=end,
        duration_days=config.duration_days,
        ground_station=config.ground_station_name,
        min_elevation_deg=config.min_elevation_deg,
        downlink_rate_mbps=downlink_rate_mbps,
        protocol_overhead=protocol_overhead,
        passes=passes,
        imaging_opportunities=imaging_opps,
        sunlit_fraction=float(np.mean(sunlit_flags)),
        mean_altitude_km=float(np.mean(alts)),
    )
