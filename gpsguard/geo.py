"""
Small geometry helpers.

Distances are computed on a local flat map around Sundsvall (metres east and
north of a fixed point). Within 20 km of the centre – where almost all trips
are – the error is under 0.05 %; at Härnösand, 42 km away, it is 0.25 %. Both
are far smaller than GPS noise, and the flat map keeps the maths simple and
fast with NumPy.
"""

import math

import numpy as np

EARTH_RADIUS_M = 6_371_000.0
ORIGIN = (62.3912, 17.3069)          # Stora torget, Sundsvall

_M_PER_DEG_LAT = math.pi * EARTH_RADIUS_M / 180
_M_PER_DEG_LON = _M_PER_DEG_LAT * math.cos(math.radians(ORIGIN[0]))


def to_xy(lat, lon):
    """Latitude/longitude → metres east (x) and north (y) of Stora torget."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    return (lon - ORIGIN[1]) * _M_PER_DEG_LON, (lat - ORIGIN[0]) * _M_PER_DEG_LAT


def to_latlon(x, y):
    """Metres east/north of Stora torget → latitude/longitude."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return ORIGIN[0] + y / _M_PER_DEG_LAT, ORIGIN[1] + x / _M_PER_DEG_LON


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres (used to check the flat map in tests)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(h))


def heading_deg(dx, dy):
    """Compass heading of a movement: 0 = north, 90 = east."""
    return (np.degrees(np.arctan2(dx, dy)) + 360) % 360


def turn_angle_deg(h1, h2):
    """Smallest angle between two headings, 0–180."""
    d = abs(h1 - h2) % 360
    return min(d, 360 - d)
