import unittest
from unittest import mock
import numpy as np
from aetos_sar_refocus import estimate_vaz_refocus
from aetos_sar_refocus._spectral import deramp_to_spectrum
from ._sim import synthetic_chip

class TestRefocus(unittest.TestCase):
    def test_synthetic_vaz_values(self):
        for v_true in (-8.0, 0.0, 5.0):
            chip, p = synthetic_chip(v_true)
            S = deramp_to_spectrum(chip, p["d_tau"], p["d_eta"], 0.0, 0.0)
            res = estimate_vaz_refocus(
                S, p["d_tau"], p["d_eta"], p["f_c"], 0.0, 0.0,
                p["K_s"], p["V_perp"], p["V_eff2"], p["R"],
                (48, 80, 900, 1150), T_win=6.0, v_min=-12.0, v_max=12.0,
                v_step=0.1, v_span=12.0, return_image=False,
            )
            self.assertTrue(res["clear"])
            self.assertAlmostEqual(res["v_az"], v_true, delta=0.01)

    def test_refocus_chip_end_to_end(self):
        from aetos_sar_refocus import RadarParams, refocus_chip
        from aetos_sar_refocus._geometry import compute_target_geometry, enu_basis, geodetic_to_ecef
        lat, lon, f_c = 55.6, 12.7, 9.6e9
        P = geodetic_to_ecef(lat, lon, 0.0)
        e_E, e_N, e_U = enu_basis(lat, lon)
        S = P + 560e3 * e_U + 450e3 * e_E  # side-looking; velocity along north is perpendicular to the LOS
        V = 7600.0 * e_N
        A = -3.986004418e14 * S / np.linalg.norm(S) ** 3
        geom = compute_target_geometry(S, V, A, P, f_c)
        for v_true in (-8.0, 5.0):
            # The chip is built with the geometry refocus_chip must recompute from the state vector.
            chip, p = synthetic_chip(v_true, K_s=geom["K_s"], V_perp=geom["V_perp_mag"], R=geom["R"])
            radar = RadarParams(p["d_tau"], p["d_eta"], f_c, 300e6, 14.0, S, V, A, lat, lon, 0.0, f_dc0=0.0)
            res = refocus_chip(chip, radar, (48, 80, 900, 1150))
            self.assertAlmostEqual(res.geometry["K_s"], geom["K_s"], places=9)
            self.assertTrue(res.clear)
            self.assertAlmostEqual(res.v_az, v_true, delta=0.01)
            self.assertEqual(len(res.seg_vals), 3)
            self.assertEqual(res.c_refocused.shape, chip.shape)
        # A conjugated product with sigma_conj left at +1 reverses the sign, and nothing warns about it.
        wrong = refocus_chip(np.conj(chip), radar, (48, 80, 900, 1150))
        self.assertAlmostEqual(wrong.v_curv, -v_true, delta=0.05)
        self.assertTrue(wrong.clear)

    @staticmethod
    def _small_case(**orientation):
        from aetos_sar_refocus import RadarParams
        rng = np.random.default_rng(0)
        chip = rng.standard_normal((64, 1024)) + 1j * rng.standard_normal((64, 1024))
        radar = RadarParams(5.5e-10, 1.2e-5, 9.6e9, 300e6, 14.0, [4e6, 1e6, 5.6e6], [0.0, 7600.0, 0.0],
                            [-4.0, -1.0, -6.0], 55.6, 12.7, 0.0, f_dc0=0.0, **orientation)
        return chip, radar

    def test_kaiser_beta_reaches_all_five_windows(self):
        from aetos_sar_refocus import RefocusConfig, refocus_chip
        chip, radar = self._small_case()
        with mock.patch.object(np, "kaiser", wraps=np.kaiser) as kaiser:
            refocus_chip(chip, radar, (10, 50, 700, 800), RefocusConfig(kaiser_beta=6.0, v_min=-1.0, v_max=1.0))
        self.assertEqual([c.args[1] for c in kaiser.call_args_list], [6.0] * 5)

    def test_bbox_and_output_use_normalised_frame(self):
        from aetos_sar_refocus import RefocusConfig, refocus_chip
        cfg, bbox = RefocusConfig(v_min=-1.0, v_max=1.0, v_span_6s=0.01), (10, 50, 700, 800)
        chip, radar = self._small_case()
        ref = refocus_chip(chip, radar, bbox, cfg)
        _, raw_radar = self._small_case(o_r=-1, o_a=-1, sigma_conj=-1)
        res = refocus_chip(np.conj(chip[::-1, ::-1]), raw_radar, bbox, cfg)
        self.assertGreater(res.roi[2], chip.shape[1] // 2)  # a box flipped with the chip would land in the left half
        self.assertEqual(res.roi, ref.roi)
        self.assertEqual(res.v_az, ref.v_az)
        np.testing.assert_array_equal(res.c_refocused, ref.c_refocused)

    def test_input_validation(self):
        from aetos_sar_refocus import RadarParams, refocus_chip
        radar = RadarParams(1.0, 1.0, 1.0, 1.0, 1.0, [1, 0, 0], [0, 1, 0], [0, 0, 0], 0, 0, 0)
        cases = [(np.zeros((4, 4)), (0, 2, 0, 2)), (np.zeros((4, 4), complex)[..., None], (0, 2, 0, 2)),
                 (np.array([[np.nan + 1j]], complex), (0, 1, 0, 1)), (np.ones((4, 4), complex), (-1, 2, 0, 2)),
                 (np.zeros((4, 4), complex), (0, 2, 0, 2))]
        for chip, bbox in cases:
            with self.assertRaisesRegex(ValueError, "complex|2-D|finite|inside|non-zero"):
                refocus_chip(chip, radar, bbox)
        good = dict(d_tau=1.0, d_eta=1.0, f_c=1.0, B_r=1.0, T_ap=1.0, satellite_position_ecef=[1, 0, 0],
                    satellite_velocity_ecef=[0, 1, 0], satellite_acceleration_ecef=[0, 0, 0],
                    target_lat_deg=0, target_lon_deg=0, target_height_m=0)
        for bad in ({"o_r": 0}, {"o_a": 2}, {"sigma_conj": 7}, {"d_eta": 0.0}, {"T_ap": -1.0}):
            with self.assertRaisesRegex(ValueError, next(iter(bad))):
                RadarParams(**{**good, **bad})

if __name__ == "__main__":
    unittest.main()
