"""
ewkb.py — Shared utilities for the bird radar classification project.

Contains:
  - A pure-Python EWKB parser (stdlib only) for decoding trajectory and
    observer-position geometries from PostGIS hex strings.
  - UTM projection utilities using pyproj for converting WGS-84 (EPSG:4326)
    coordinates to UTM Zone 32N (EPSG:32632), which provides metric Cartesian
    coordinates suitable for kinematic feature engineering.

All trajectory points are projected to UTM on parse so that downstream
feature sets never operate on angular degrees.
"""

import struct
from typing import List, Tuple, Dict, Any

from pyproj import Transformer

# ── EWKB flag masks ──────────────────────────────────────────────────────────
_WKB_Z_FLAG = 0x80000000
_WKB_M_FLAG = 0x40000000
_WKB_SRID_FLAG = 0x20000000
_TYPE_MASK = 0x000000FF  # lower byte = base geometry type

_WKB_POINT = 1
_WKB_LINESTRING = 2

# ── Projection: WGS-84 geographic → UTM Zone 32N metric ─────────────────────
# EPSG:4326  — input  (lon/lat in decimal degrees, WGS-84)
# EPSG:32632 — output (easting/northing in metres, UTM Zone 32N)
# always_xy=True ensures input is always (longitude, latitude) regardless
# of the axis-order convention defined by the CRS, avoiding a common silent
# swap bug in pyproj.
# Eemshaven (53.45°N, 6.83°E) sits comfortably within Zone 32N (6°E–12°E).
_TO_UTM: Transformer = Transformer.from_crs("EPSG:4326", "EPSG:32632", always_xy=True)


# ── Internal helpers ─────────────────────────────────────────────────────────


def _read(buf: bytes, offset: int, fmt: str):
    """Unpack *fmt* from *buf* at *offset*; return (values, new_offset)."""
    size = struct.calcsize(fmt)
    vals = struct.unpack_from(fmt, buf, offset)
    return vals, offset + size


def _parse_header(buf: bytes) -> Dict[str, Any]:
    """
    Parse the EWKB header common to all geometry types.

    EWKB extends ISO WKB by encoding Z/M presence and an optional SRID
    in the type integer's upper bits rather than via type offsets (1001,
    2001, …) used by some other conventions.

    Returns a dict with keys:
        byte_order : '<' (little-endian / NDR) or '>' (big-endian / XDR)
        base_type  : int   1 = Point, 2 = LineString, …
        has_z      : bool  third dimension present (altitude)
        has_m      : bool  fourth dimension present (RCS in this dataset)
        srid       : int | None
        offset     : int   byte position immediately after the header
    """
    if buf[0] == 1:
        bo = "<"
    elif buf[0] == 0:
        bo = ">"
    else:
        raise ValueError(f"Unknown byte-order marker: {buf[0]:#x}")

    (type_int,), off = _read(buf, 1, f"{bo}I")

    base_type = type_int & _TYPE_MASK
    has_z = bool(type_int & _WKB_Z_FLAG)
    has_m = bool(type_int & _WKB_M_FLAG)
    has_srid = bool(type_int & _WKB_SRID_FLAG)

    srid = None
    if has_srid:
        (srid,), off = _read(buf, off, f"{bo}I")

    return {
        "byte_order": bo,
        "base_type": base_type,
        "has_z": has_z,
        "has_m": has_m,
        "srid": srid,
        "offset": off,
    }


# ── Public API ───────────────────────────────────────────────────────────────


def parse_ewkb_point(hex_str: str) -> Dict[str, float]:
    """
    Decode an EWKB PointZ (observer_position column) into WGS-84 coordinates.

    The observer_position encodes the most recent bird position in the radar
    track at the moment the observer submitted the species label.  It is
    stored as a PointZ in EPSG:4326 with no M dimension.

    Raw WGS-84 coordinates are retained here (rather than projecting) because
    observer_position is used to compute observer-to-bird distance features,
    which require pairing with a trajectory point.  Projection of both is
    handled together in TrackData to keep the coordinate system consistent.

    Parameters
    ----------
    hex_str : str
        Hex-encoded EWKB string.

    Returns
    -------
    dict with keys:
        'lon' : float  — WGS-84 longitude in decimal degrees
        'lat' : float  — WGS-84 latitude  in decimal degrees
        'alt' : float  — altitude in metres (if Z present)
    """
    buf = bytes.fromhex(hex_str)
    hdr = _parse_header(buf)
    if hdr["base_type"] != _WKB_POINT:
        raise ValueError(
            f"Expected Point (type 1), got geometry type {hdr['base_type']}"
        )
    bo, off = hdr["byte_order"], hdr["offset"]

    (lon, lat), off = _read(buf, off, f"{bo}2d")
    result: Dict[str, float] = {"lon": lon, "lat": lat}

    if hdr["has_z"]:
        (alt,), off = _read(buf, off, f"{bo}d")
        result["alt"] = alt
    if hdr["has_m"]:
        (m,), off = _read(buf, off, f"{bo}d")
        result["m"] = m

    return result


# Named tuple would also work here; plain tuple keeps zero dependencies.
# Order: (easting_m, northing_m, alt_m, rcs_dBm2, lon_deg, lat_deg)
TrajectoryPoint = Tuple[float, float, float, float, float, float]


def parse_ewkb_trajectory(hex_str: str) -> List[TrajectoryPoint]:
    """
    Decode an EWKB LineStringZM (trajectory column) and project to UTM.

    Each radar measurement in the trajectory is a 4D vertex:
        Longitude  (decimal degrees, WGS-84 EPSG:4326)
        Latitude   (decimal degrees, WGS-84 EPSG:4326)
        Altitude   (metres above radar height)
        RCS        (Radar Cross Section, dBm²)

    Points are projected from WGS-84 to UTM Zone 32N (EPSG:32632) so that
    all downstream kinematic computations (speed, acceleration, curvature,
    displacement) operate on metric Cartesian coordinates without angular
    distortion.  At Eemshaven (53.45°N) a naive degree-based distance
    underestimates east-west separations by ~cos(53.45°) ≈ 40%.

    Raw lon/lat are preserved in the output for debugging and map
    visualisation; feature sets must use the UTM columns (x, y).

    Parameters
    ----------
    hex_str : str
        Hex-encoded EWKB string from the `trajectory` column.

    Returns
    -------
    List of tuples, one per radar rotation (≈ 1 Hz), each containing:
        x    : float  — UTM easting  in metres  (EPSG:32632)
        y    : float  — UTM northing in metres  (EPSG:32632)
        alt  : float  — altitude in metres above radar height
        rcs  : float  — Radar Cross Section in dBm²
        lon  : float  — original WGS-84 longitude (retained for reference)
        lat  : float  — original WGS-84 latitude  (retained for reference)
    """
    buf = bytes.fromhex(hex_str)
    hdr = _parse_header(buf)
    if hdr["base_type"] != _WKB_LINESTRING:
        raise ValueError(
            f"Expected LineString (type 2), got geometry type {hdr['base_type']}"
        )
    bo, off = hdr["byte_order"], hdr["offset"]

    (n_points,), off = _read(buf, off, f"{bo}I")

    dims = 2 + int(hdr["has_z"]) + int(hdr["has_m"])
    fmt = f"{bo}{dims}d"
    pt_size = struct.calcsize(fmt)

    points: List[TrajectoryPoint] = []
    for _ in range(n_points):
        vals = struct.unpack_from(fmt, buf, off)
        off += pt_size

        lon = vals[0]
        lat = vals[1]
        alt = vals[2] if dims >= 3 else 0.0
        rcs = vals[3] if dims >= 4 else float("nan")

        x, y = _TO_UTM.transform(lon, lat)
        points.append((x, y, alt, rcs, lon, lat))

    return points
