"""OrbitPoly fitting, extrapolation guard and zero-Doppler solver on a synthetic circular orbit."""
import unittest

import numpy as np

from aetos_sar_io import OrbitExtrapolationError, OrbitPoly, geodetic_to_ecef
from tests import LAT0, LON0, props, states


class TestOrbit(unittest.TestCase):
    def setUp(self):
        self.orb = OrbitPoly.from_iceye_states(states(), props()["datetime"])

    def test_fit_and_no_extrapolation(self):
        self.assertLessEqual(self.orb.max_pos_err, 0.01)
        self.assertLessEqual(self.orb.max_vel_err, 0.01)
        S, S_dot, S_ddot = self.orb.eval(0.0)
        self.assertEqual(S.shape, (3,))
        self.assertAlmostEqual(float(np.linalg.norm(S_dot)), 7600.0, delta=0.01)
        self.assertAlmostEqual(float(np.linalg.norm(S_ddot)), 7600.0 ** 2 / 6_950_000.0, delta=0.01)
        np.testing.assert_array_equal(self.orb.eval_positions([0.0])[0], S)
        for t in (self.orb.t_max + 0.6, self.orb.t_min - 0.6):
            with self.assertRaises(OrbitExtrapolationError):
                self.orb.eval(t)

    def test_zero_doppler(self):
        P = geodetic_to_ecef(LAT0, LON0, 0.0)
        S, S_dot, _ = self.orb.eval(self.orb.zero_doppler_time(P))
        self.assertLess(abs(np.dot(S_dot, S - P)) / np.linalg.norm(S - P), 1e-4)

    def test_too_few_states(self):
        with self.assertRaises(ValueError):
            OrbitPoly.from_iceye_states(states()[:5], props()["datetime"])


if __name__ == "__main__":
    unittest.main()
