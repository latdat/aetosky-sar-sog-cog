"""Doppler geometry checked against numerical range derivatives on a synthetic orbit."""
import unittest

import numpy as np

from aetos_sar_io import OrbitPoly, compute_target_geometry, geodetic_to_ecef
from tests import LAT0, LON0, props, states


class TestSarGeometry(unittest.TestCase):
    def test_range_history(self):
        orb = OrbitPoly.from_iceye_states(states(), props()["datetime"])
        P = geodetic_to_ecef(LAT0, LON0, 40.0)
        g = compute_target_geometry(*orb.eval(0.0), P, 9.65e9)
        dt = 0.5
        r0, r1, r2 = (float(np.linalg.norm(orb.eval(t)[0] - P)) for t in (-dt, 0.0, dt))
        self.assertAlmostEqual(g["R"], r1, places=6)
        self.assertAlmostEqual(g["R_dot_s"], (r2 - r0) / (2 * dt), delta=0.01)
        self.assertAlmostEqual(g["R_ddot_s"], (r2 - 2 * r1 + r0) / dt ** 2, delta=0.01)
        self.assertEqual(g["K_s"], -2.0 * g["R_ddot_s"] / g["lam"])
        self.assertAlmostEqual(float(np.dot(g["e_az"], g["u_hat"])), 0.0, places=12)
        # North-going platform looking east
        self.assertAlmostEqual(g["psi_sat_deg"] % 360.0, 0.0 if g["psi_sat_deg"] < 180 else 360.0, delta=1.0)
        self.assertAlmostEqual(float(np.dot(g["g_hat"], g["e_E"])), 1.0, delta=0.01)


if __name__ == "__main__":
    unittest.main()
