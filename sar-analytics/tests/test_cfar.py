import unittest

import numpy as np

from aetos_sar_analytics import block_multilook, ca_cfar_gamma, find_target_blobs


class TestCfar(unittest.TestCase):
    def test_gamma_cfar(self):
        rng = np.random.default_rng(42)
        # 4-look speckle background (L=4 Gamma)
        I_ml = rng.gamma(shape=4.0, scale=0.25, size=(120, 120))
        I_ml[55:65, 58:62] = 35.0
        det, info = ca_cfar_gamma(I_ml, guard_half=12, train_width=10, p_fa=1e-6)
        self.assertAlmostEqual(info["L_eff"], 4.0, delta=0.5)
        blobs = find_target_blobs(det, I_ml)
        self.assertEqual(len(blobs), 1)
        cr, cc = blobs[0]["centroid_rc"]
        self.assertAlmostEqual(cr, 59.5, delta=0.6)
        self.assertAlmostEqual(cc, 59.5, delta=0.6)

    def test_block_multilook_averages_power(self):
        chip = np.zeros((5, 4), dtype=np.complex64)
        chip[0:2, 0:2] = 3 + 4j
        np.testing.assert_array_equal(block_multilook(chip, 2, 2), [[25.0, 0.0], [0.0, 0.0]])


if __name__ == "__main__":
    unittest.main()
