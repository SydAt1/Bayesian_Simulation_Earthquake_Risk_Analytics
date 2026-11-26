"""Tectonic source zone loading, geodesic area calculation, and event-to-zone assignment."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Point, Polygon, shape

EARTH_RADIUS_KM = 6371.0088


@dataclass(frozen=True)
class TectonicZone:
    zone_id: str
    name: str
    regime: str
    rake_deg: float
    dip_deg: float
    strike_deg: float
    z_tor_km: float
    default_depth_km: float
    max_depth_km: float
    mmax_prior_mean: float
    mmax_prior_sd: float
    mmax_prior_min: float
    mmax_prior_max: float
    polygon: Polygon
    area_km2: float


def polygon_geodesic_area_km2(poly: Polygon) -> float:
    """Compute spherical Earth polygon area in km^2 via equal-area sinusoidal projection."""
    coords = np.asarray(poly.exterior.coords, dtype=float)
    lons_rad = np.deg2rad(coords[:, 0])
    lats_rad = np.deg2rad(coords[:, 1])
    lat0 = np.mean(lats_rad)
    x = EARTH_RADIUS_KM * (lons_rad - np.mean(lons_rad)) * np.cos(lats_rad)
    y = EARTH_RADIUS_KM * (lats_rad - lat0)
    # Shoelace formula
    return float(0.5 * np.abs(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1])))


def load_tectonic_zones(geojson_path: str | Path) -> list[TectonicZone]:
    """Load tectonic source zones from GeoJSON."""
    raw = json.loads(Path(geojson_path).read_text(encoding="utf-8"))
    zones: list[TectonicZone] = []
    for feat in raw["features"]:
        props = feat["properties"]
        poly = shape(feat["geometry"])
        area = polygon_geodesic_area_km2(poly)
        zones.append(
            TectonicZone(
                zone_id=props["zone_id"],
                name=props["name"],
                regime=props["regime"],
                rake_deg=float(props["rake_deg"]),
                dip_deg=float(props["dip_deg"]),
                strike_deg=float(props["strike_deg"]),
                z_tor_km=float(props["z_tor_km"]),
                default_depth_km=float(props["default_depth_km"]),
                max_depth_km=float(props["max_depth_km"]),
                mmax_prior_mean=float(props["mmax_prior_mean"]),
                mmax_prior_sd=float(props["mmax_prior_sd"]),
                mmax_prior_min=float(props["mmax_prior_min"]),
                mmax_prior_max=float(props["mmax_prior_max"]),
                polygon=poly,
                area_km2=area,
            )
        )
    return zones


def assign_events_to_zones(
    df: pd.DataFrame,
    zones: list[TectonicZone],
    study_bbox: dict[str, float],
    boundary_lat_shift_deg: float = 0.0,
) -> pd.DataFrame:
    """Assign each catalog earthquake to a Himalayan tectonic zone or buffer.

    Events inside the study bounding box with hypocentral depth > 38 km are mapped to
    `FORELAND_DEEP` (Indian lower-crust / Moho intraslab seismicity beneath the MHT, e.g.,
    1988 Udayapur 57 km and 2011 Sikkim 50 km). Shallow events (<= 38 km) are mapped by
    spatial polygon containment. `boundary_lat_shift_deg` supports formal source-zone
    geometry sensitivity / Sobol perturbation tests.
    """
    out = df.copy()
    lats = out["lat"].to_numpy(dtype=float)
    lons = out["lon"].to_numpy(dtype=float)
    depths = out["depth_km"].fillna(15.0).to_numpy(dtype=float)

    in_study = (
        (lats >= study_bbox["min_lat"])
        & (lats <= study_bbox["max_lat"])
        & (lons >= study_bbox["min_lon"])
        & (lons <= study_bbox["max_lon"])
    )
    out["in_study_bbox"] = in_study

    zone_ids = []
    regimes = []
    shallow_zones = [z for z in zones if z.zone_id != "FORELAND_DEEP"]
    deep_zone = next(z for z in zones if z.zone_id == "FORELAND_DEEP")

    for lat, lon, dep, inside in zip(lats, lons, depths, in_study):
        if not inside:
            zone_ids.append("BUFFER")
            regimes.append("buffer")
            continue
        if dep > 38.0:
            zone_ids.append(deep_zone.zone_id)
            regimes.append(deep_zone.regime)
            continue

        # Apply optional north-south zone-boundary perturbation for sensitivity analysis
        pt = Point(float(lon), float(lat - boundary_lat_shift_deg))
        matched = None
        for z in shallow_zones:
            if z.polygon.covers(pt):
                matched = z
                break
        if matched is None and deep_zone.polygon.covers(pt):
            matched = deep_zone
        if matched is None:
            # Nearest polygon fallback for perturbed boundary edges
            dists = [z.polygon.distance(pt) for z in zones]
            matched = zones[int(np.argmin(dists))]
        zone_ids.append(matched.zone_id)
        regimes.append(matched.regime)

    out["zone_id"] = zone_ids
    out["regime"] = regimes
    return out
