import unittest

import numpy as np

from aetos_sar_analytics import DetectConfig, detect_ships
from aetos_sar_analytics.ships import _merge_blobs


def blob(col, value):
    return dict(centroid_rc=(10, col), bbox_rc=(9, 12, col - 1, col + 2), sum_I=value)


class TestMerge(unittest.TestCase):
    def test_anchor_merge_not_transitive(self):
        targets = _merge_blobs([blob(10, 10), blob(15, 8), blob(20, 7)], (24, 24), (1.0, 1.0), DetectConfig())
        self.assertEqual([t.n_blobs for t in targets], [2, 1])
        self.assertAlmostEqual(targets[0].col, ((10.5) * 24 - .5) * 10 / 18 + ((15.5) * 24 - .5) * 8 / 18)
        self.assertEqual(targets[0].bbox_rc, (216, 288, 216, 408))
        self.assertEqual(targets[0].extent_m, (72.0, 192.0))
        self.assertEqual(targets[0].sum_I, 18)

    def test_minimum_extent_15_m(self):
        small = dict(centroid_rc=(2, 2), bbox_rc=(1, 3, 1, 3), sum_I=100)
        self.assertEqual(_merge_blobs([small], (24, 24), (.3, .3), DetectConfig()), [])
        self.assertEqual(len(_merge_blobs([small], (24, 24), (15 / 48, .3), DetectConfig())), 1)


class TestInputChecks(unittest.TestCase):
    image = np.ones((20, 20))

    def check(self, message, intensity=None, looks=(4, 4), spacing=(2.0, 2.0), **kwargs):
        with self.assertRaisesRegex(ValueError, message):
            detect_ships(self.image if intensity is None else intensity, looks, spacing, **kwargs)

    def test_not_2d(self):
        self.check("2-D", np.ones(20))

    def test_complex(self):
        self.check("complex", self.image.astype(np.complex64))

    def test_negative(self):
        image = self.image.copy()
        image[3, 3] = -20.0
        self.check("negative", image)

    def test_land_mask_shape(self):
        self.check("land_mask", land_mask=np.zeros((20, 19), dtype=bool))

    def test_land_mask_dtype(self):
        self.check("land_mask", land_mask=np.zeros((20, 20), dtype=np.uint8))

    def test_looks(self):
        for looks in ((0, 4), (4, -1), (4.0, 4), 4, (4, 4, 4)):
            self.check("looks", looks=looks)

    def test_spacing(self):
        for spacing in ((0.0, 2.0), (2.0, -1.0), (np.nan, 2.0), (2.0, np.inf), 2.0):
            self.check("pixel_spacing_m", spacing=spacing)

    def test_p_fa(self):
        for value in (0.0, 1.0, np.nan):
            self.check("p_fa", config=DetectConfig(p_fa=value))

    def test_window_and_pixel_counts(self):
        for name in ("guard_half", "train_width", "min_pixels"):
            self.check(name, config=DetectConfig(**{name: 0}))

    def test_distances(self):
        for name in ("merge_distance_m", "min_length_m"):
            self.check(name, config=DetectConfig(**{name: -1.0}))

    def test_all_nan_returns_empty(self):
        self.assertEqual(detect_ships(np.full((50, 60), np.nan), (4, 4), (2.0, 2.0)), [])


if __name__ == "__main__":
    unittest.main()
