"""V1.6 external uplink demand and highest-elevation association.

Rates are bit/s internally. Arrivals are integrated over half-open UTC periods.
User uplink is assumed sufficient, service is direct, and periods are independent.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from zoneinfo import ZoneInfo

import numpy as np

from .orbit import SatelliteState, utc
from .visibility import GroundSite, teme_to_ecef


@dataclass(frozen=True)
class Region:
    region_id: str
    latitude_deg: float
    longitude_deg: float
    population: float
    terminals_per_person: float
    active_fraction: float
    user_ul_mbps: float
    timezone_id: str
    profile_id: str
    study_area_id: str = ""
    west_deg: float | None = None
    south_deg: float | None = None
    east_deg: float | None = None
    north_deg: float | None = None
    area_km2: float | None = None
    population_coverage_fraction: float | None = None
    population_year: int | None = None

    def __post_init__(self):
        GroundSite(self.region_id, self.latitude_deg, self.longitude_deg)
        values = (self.population, self.terminals_per_person,
                  self.active_fraction, self.user_ul_mbps)
        if not self.region_id or not all(isfinite(v) and v >= 0 for v in values):
            raise ValueError("Region ID and finite nonnegative demand parameters required")
        if self.active_fraction > 1:
            raise ValueError("active_fraction must be in [0, 1]")
        ZoneInfo(self.timezone_id)
        bounds = (self.west_deg, self.south_deg, self.east_deg, self.north_deg)
        if any(value is not None for value in bounds):
            if not all(value is not None and isfinite(value) for value in bounds):
                raise ValueError("All four finite grid bounds required")
            if not (-180 <= self.west_deg < self.longitude_deg < self.east_deg <= 180
                    and -90 <= self.south_deg < self.latitude_deg < self.north_deg <= 90):
                raise ValueError("Grid center must lie inside valid bounds")
            if self.area_km2 is None or not isfinite(self.area_km2) or self.area_km2 <= 0:
                raise ValueError("Grid area must be finite and positive")
        if self.population_coverage_fraction is not None:
            if not isfinite(self.population_coverage_fraction) or not 0 <= self.population_coverage_fraction <= 1:
                raise ValueError("Population raster coverage must be in [0, 1]")


@dataclass(frozen=True)
class Burst:
    event_id: str
    region_id: str
    start: datetime
    duration_seconds: float
    amplitude_mbps: float

    def __post_init__(self):
        utc(self.start)
        if not self.event_id or not self.region_id:
            raise ValueError("Burst IDs must be nonempty")
        if not isfinite(self.duration_seconds) or self.duration_seconds <= 0:
            raise ValueError("Burst duration must be finite and positive")
        if not isfinite(self.amplitude_mbps) or self.amplitude_mbps < 0:
            raise ValueError("Burst amplitude must be finite and nonnegative")


def normalized_profile(weights):
    values = np.asarray(weights, dtype=float)
    if values.shape != (24,) or not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Profile requires 24 finite nonnegative hourly weights")
    if values.mean() <= 0:
        raise ValueError("Profile must have positive mean")
    return values / values.mean()


def demand_bits(region, profile, bursts, start, end, scale=1.0):
    """Integrate periodic linear local-hour profile and rectangular events.

    Split at UTC minute boundaries to handle local-hour knots and modern
    minute-aligned timezone transitions, including DST. Midpoint integration
    is exact on each resulting linear segment.
    """
    start, end = utc(start), utc(end)
    if end <= start or not isfinite(scale) or scale < 0:
        raise ValueError("Positive interval and finite nonnegative scale required")
    profile = normalized_profile(profile)
    zone = ZoneInfo(region.timezone_id)
    cursor, weighted_seconds = start, 0.0
    while cursor < end:
        next_minute = cursor.replace(second=0, microsecond=0) + timedelta(minutes=1)
        stop = min(end, next_minute)
        local = (cursor + (stop - cursor) / 2).astimezone(zone)
        fraction = (local.minute * 60 + local.second + local.microsecond / 1e6) / 3600
        weight = profile[local.hour] * (1 - fraction) + profile[(local.hour + 1) % 24] * fraction
        weighted_seconds += weight * (stop - cursor).total_seconds()
        cursor = stop
    base = (region.population * region.terminals_per_person * region.active_fraction
            * region.user_ul_mbps * 1e6 * weighted_seconds * scale)
    burst = 0.0
    for event in bursts:
        if event.region_id == region.region_id:
            event_start = utc(event.start)
            event_end = event_start + timedelta(seconds=event.duration_seconds)
            overlap = max(0.0, (min(end, event_end) - max(start, event_start)).total_seconds())
            burst += overlap * event.amplitude_mbps * 1e6 * scale
    return base, burst


def hea_associations(regions: list[Region], states: list[SatelliteState], min_elevation_deg=25.0):
    """Return (satellite ID, elevation) per region. Ties use lexical ID order.

    Convert satellite coordinates once, vectorize over satellites per region.
    Geometry and frame conventions match qv_sim.visibility.observe.
    """
    if not isfinite(min_elevation_deg) or not 0 <= min_elevation_deg <= 90:
        raise ValueError("User elevation mask must be in [0, 90]")
    ordered = sorted(states, key=lambda state: state.satellite_id)
    if len({state.satellite_id for state in ordered}) != len(ordered):
        raise ValueError("Duplicate satellite IDs")
    if len({utc(state.time) for state in ordered}) > 1:
        raise ValueError("Satellite states must share one epoch")
    if not ordered:
        return [(None, None) for _ in regions]
    positions = np.asarray([teme_to_ecef(state) for state in ordered])
    if not np.all(np.isfinite(positions)):
        raise ValueError("Satellite positions must be finite")
    result = []
    for region in regions:
        site = GroundSite(region.region_id, region.latitude_deg, region.longitude_deg)
        delta = positions - np.asarray(site.position_ecef_km())
        lat, lon = np.radians([region.latitude_deg, region.longitude_deg])
        east = -np.sin(lon) * delta[:, 0] + np.cos(lon) * delta[:, 1]
        north = (-np.sin(lat) * np.cos(lon) * delta[:, 0]
                 - np.sin(lat) * np.sin(lon) * delta[:, 1] + np.cos(lat) * delta[:, 2])
        up = (np.cos(lat) * np.cos(lon) * delta[:, 0]
              + np.cos(lat) * np.sin(lon) * delta[:, 1] + np.sin(lat) * delta[:, 2])
        if np.any(np.linalg.norm(delta, axis=1) == 0):
            raise ValueError("Satellite coincides with region center")
        elevations = np.degrees(np.arctan2(up, np.hypot(east, north)))
        best = int(np.argmax(elevations))
        elevation = float(elevations[best])
        result.append((ordered[best].satellite_id, elevation)
                      if elevation >= min_elevation_deg else (None, None))
    return result
