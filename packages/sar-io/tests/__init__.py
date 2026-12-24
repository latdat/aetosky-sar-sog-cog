"""Synthetic inputs shared by the tests. No real data."""
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import sys

import numpy as np

# Appended, not inserted: an installed copy of the package is tested in preference to the source tree.
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from aetos_sar_io import geodetic_to_ecef, enu_basis

EPOCH = datetime(2025, 1, 1, tzinfo=timezone.utc)
LAT0, LON0 = 55.0, 12.0
H, W = 96, 120


def states(times=range(-10, 11, 2)):
    """Circular north-going orbit west of (LAT0, LON0), so the radar looks east (right)."""
    lat, lon = LAT0, LON0 - 4.0
    up = geodetic_to_ecef(lat, lon, 0.0)
    up /= np.linalg.norm(up)
    north = enu_basis(lat, lon)[1]
    north = north - np.dot(north, up) * up
    north /= np.linalg.norm(north)
    radius, speed = 6_950_000.0, 7600.0
    out = []
    for t in times:
        a = speed / radius * t
        out.append({"time": (EPOCH + timedelta(seconds=t)).isoformat().replace("+00:00", "Z"),
                    "position": list(radius * (math.cos(a) * up + math.sin(a) * north)),
                    "velocity": list(speed * (-math.sin(a) * up + math.cos(a) * north))})
    return out


def rpc():
    """Line (slant range) grows eastwards, sample (azimuth) grows northwards."""
    def coeffs(**terms):
        c = [0.0] * 20
        for index, value in terms.items():
            c[int(index[1:])] = value
        return c

    return {"lat_off": LAT0, "lat_scale": 0.01, "long_off": LON0, "long_scale": 0.01,
            "height_off": 40.0, "height_scale": 500.0,
            "line_off": H / 2, "line_scale": H / 2, "samp_off": W / 2, "samp_scale": W / 2,
            "line_num_coeff": coeffs(c1=1.0, c3=0.02, c4=0.01), "line_den_coeff": coeffs(c0=1.0, c2=0.001),
            "samp_num_coeff": coeffs(c2=1.0, c3=0.01, c8=0.005), "samp_den_coeff": coeffs(c0=1.0, c1=0.001)}


def props():
    return {"datetime": "2025-01-01T00:00:00Z", "iceye:orbit_states": states(), "iceye:rpc": rpc(),
            "iceye:average_scene_height": 40.0, "iceye:processing_mode": "spotlight",
            "sar:center_frequency": 9.65e9, "sar:pixel_spacing_range": 0.4, "sar:pixel_spacing_azimuth": 0.1,
            "iceye:processing_prf": 60000.0, "iceye:processing_bandwidth_azimuth": 50000.0,
            "view:incidence_angle": 30.0, "iceye:pulse_bandwidth": 3.0e8}
