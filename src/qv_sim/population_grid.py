"""Aggregate georeferenced population counts to explicit latitude-longitude cells."""

from math import ceil, floor, isfinite

import numpy as np
from pyproj import Geod
from rasterio.windows import Window, from_bounds

GEOD = Geod(ellps="WGS84")


def grid_geometry(west, south, east, north):
    if not all(isfinite(v) for v in (west, south, east, north)):
        raise ValueError("Finite bounds required")
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("Invalid grid bounds")
    ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
    area, _ = GEOD.polygon_area_perimeter(*zip(*ring))
    lon, lat = (west + east) / 2, (south + north) / 2
    _, _, width = GEOD.inv(west, lat, east, lat)
    _, _, height = GEOD.inv(lon, south, lon, north)
    return {"type": "Polygon", "coordinates": [ring]}, abs(area) / 1e6, width / 1000, height / 1000


def population_in_bounds(dataset, west, south, east, north):
    """Sum people-per-pixel with fractional overlap; report valid-data area share.

    Fractional latitude overlap uses spherical strip areas. Counts in partly
    intersected source pixels are assumed uniformly distributed inside pixels.
    Nodata contributes no estimate and is reported through coverage_fraction.
    """
    grid_geometry(west, south, east, north)
    transform = dataset.transform
    if dataset.crs is None or dataset.crs.to_epsg() != 4326:
        raise ValueError("Population raster must use EPSG:4326")
    if transform.b != 0 or transform.d != 0 or transform.a <= 0 or transform.e >= 0:
        raise ValueError("North-up, unrotated population raster required")
    window = from_bounds(west, south, east, north, transform)
    col, row = floor(window.col_off), floor(window.row_off)
    end_col, end_row = ceil(window.col_off + window.width), ceil(window.row_off + window.height)
    if col < 0 or row < 0 or end_col > dataset.width or end_row > dataset.height:
        raise ValueError("Study window extends beyond population raster")
    values = dataset.read(1, window=Window(col, row, end_col - col, end_row - row), masked=True)
    if np.any((~np.ma.getmaskarray(values)) & (~np.isfinite(values.data) | (values.data < 0))):
        raise ValueError("Invalid unmasked population count")
    left = transform.c + np.arange(col, end_col) * transform.a
    right = left + transform.a
    top = transform.f + np.arange(row, end_row) * transform.e
    bottom = top + transform.e
    dx = np.maximum(0, np.minimum(right, east) - np.maximum(left, west))
    lat_overlap = np.maximum(0, np.sin(np.radians(np.minimum(top, north)))
                             - np.sin(np.radians(np.maximum(bottom, south))))
    lat_full = np.sin(np.radians(top)) - np.sin(np.radians(bottom))
    weights = (lat_overlap / lat_full)[:, None] * (dx / transform.a)[None, :]
    population = float(np.sum(values.filled(0).astype(float) * weights, dtype=np.float64))
    overlap_area = lat_overlap[:, None] * dx[None, :]
    valid = ~np.ma.getmaskarray(values)
    coverage = float(np.sum(overlap_area * valid) / np.sum(overlap_area))
    return population, min(1.0, max(0.0, coverage))
