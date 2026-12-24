"""Unit tests for WGS84 geodetic/ECEF/ENU conversions."""
import math
import unittest
import numpy as np

from aetos_sar_io.wgs84 import (
    ecef_to_enu,
    ecef_to_geodetic,
    enu_to_ecef,
    geodetic_to_ecef,
    heading_from_ecef_vel,
)


class TestWGS84(unittest.TestCase):
    """Roundtrip accuracy and local frame orientation checks."""

    def test_geodetic_ecef_roundtrip_submillimeter(self):
        pts = [
            (0.0, 0.0, 0.0),
            (55.630177, 12.678830, 37.0),
            (-33.8688, 151.2093, 125.4),
            (78.2232, 15.6267, 500.0),
            (-89.9, 45.0, -20.0),
        ]
        for lat, lon, h in pts:
            xyz = geodetic_to_ecef(lat, lon, h)
            lat2, lon2, h2 = ecef_to_geodetic(xyz)
            xyz2 = geodetic_to_ecef(lat2, lon2, h2)
            err_mm = float(np.linalg.norm(xyz2 - xyz)) * 1000.0
            self.assertLess(err_mm, 1.0, f"Roundtrip error {err_mm} mm >= 1 mm at {(lat, lon, h)}")
            self.assertAlmostEqual(h2, h, places=4)

    def test_enu_roundtrip_and_heading(self):
        lat0, lon0, h0 = 55.63, 12.68, 37.0
        enu = np.array([1234.5, -678.9, 12.3])
        xyz = enu_to_ecef(enu, lat0, lon0, h0)
        enu2 = ecef_to_enu(xyz, lat0, lon0, h0)
        self.assertLess(float(np.linalg.norm(enu2 - enu)), 1e-6)

        p = geodetic_to_ecef(lat0, lon0, 600000.0)
        # Pure east velocity -> heading 90 deg; pure south -> 180 deg
        from aetos_sar_io import enu_basis
        e_E, e_N, _ = enu_basis(lat0, lon0)
        self.assertAlmostEqual(heading_from_ecef_vel(p, e_E * 7500.0), 90.0, places=6)
        self.assertAlmostEqual(heading_from_ecef_vel(p, -e_N * 7500.0), 180.0, places=6)
        hdg_n = heading_from_ecef_vel(p, e_N * 7500.0)
        self.assertLess(abs(((hdg_n + 180.0) % 360.0) - 180.0), 1e-6)


if __name__ == "__main__":
    unittest.main()
