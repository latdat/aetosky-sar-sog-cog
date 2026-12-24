"""Land-mask tests (need shapely). Projection is linear: row = 2400 * lat, col = 2400 * lon."""
import importlib.util
import unittest

import numpy as np

from aetos_sar_analytics import build_land_mask, detect_ships

HAS_SHAPELY = importlib.util.find_spec("shapely") is not None
FOOTPRINT = [(0, 0), (0, 1), (1, 0), (1, 1)]  # (lat, lon)


def ground_to_image(lat, lon):
    return 2400 * np.asarray(lat), 2400 * np.asarray(lon)


@unittest.skipUnless(HAS_SHAPELY, "shapely is not installed")
class TestLandMask(unittest.TestCase):
    def test_projection_buffer_and_detection(self):
        from shapely.geometry import box
        mask = build_land_mask([box(0, 0, .1, .1)], FOOTPRINT, ground_to_image, (100, 100), (24, 24), (1.0, 1.0))
        self.assertTrue(mask[5, 5])
        self.assertTrue(mask[5, 20])   # 264 m from the last land cell
        self.assertFalse(mask[5, 24])  # 360 m from the last land cell
        intensity = np.random.default_rng(1).exponential(1, (100, 100))
        for c in (4, 18, 60):
            intensity[4:7, c:c + 3] = 1e6
        targets = detect_ships(intensity, (24, 24), (1.0, 1.0), land_mask=mask)
        self.assertEqual(len(targets), 1)
        self.assertGreater(targets[0].col, 1000)

    def test_hole_multipolygon_and_clip_before_projection(self):
        from shapely.geometry import MultiPolygon, Polygon, box
        seen = []

        def recording(lat, lon):
            seen.append((np.min(lat), np.min(lon)))
            return ground_to_image(lat, lon)

        holed = Polygon([(-50, -50), (.5, -50), (.5, .5), (-50, .5)], [list(box(.2, .2, .3, .3).exterior.coords)])
        land = MultiPolygon([holed, box(.7, .7, .8, .8)])
        mask = build_land_mask([land, box(5, 5, 6, 6)], FOOTPRINT, recording, (100, 100), (24, 24), (1.0, 1.0),
                               buffer_m=0)
        self.assertTrue(mask[10, 10])
        self.assertFalse(mask[25, 25])  # inside the hole
        self.assertTrue(mask[75, 75])
        self.assertFalse(mask[60, 60])
        self.assertGreaterEqual(np.min(seen), -.05 - 1e-12)  # far vertices never reach the projection

    def test_input_checks(self):
        good = dict(shape=(10, 10), looks=(24, 24), pixel_spacing_m=(1.0, 1.0))
        for name, value in (("shape", (10, 0)), ("looks", (0, 24)), ("pixel_spacing_m", (1.0, 0.0)),
                            ("buffer_m", -1.0)):
            with self.assertRaisesRegex(ValueError, name):
                build_land_mask([], FOOTPRINT, ground_to_image, **{**good, name: value})


@unittest.skipUnless(HAS_SHAPELY, "shapely is not installed")
class TestEndToEnd(unittest.TestCase):
    """Default arguments throughout: speckle, five ships, coastal land with one bright target."""

    def test_five_ships_no_false_alarm(self):
        from shapely.geometry import box
        looks, spacing, shape = (4, 4), (2.0, 2.0), (400, 400)  # 8 m cells
        intensity = np.random.default_rng(7).gamma(shape=4.0, scale=0.25, size=shape)
        intensity[:, :60] *= 8.0                       # land clutter, columns 0..59
        ships = [(40, 43, 150, 160), (60, 70, 330, 333), (200, 203, 220, 232), (320, 324, 140, 148),
                 (340, 343, 350, 361)]                 # (row0, row1, col0, col1) in multilook cells
        for r0, r1, c0, c1 in ships + [(180, 184, 20, 28)]:  # the last one is on land
            intensity[r0:r1, c0:c1] = 60.0
        land = box(-1.0, -1.0, 60 * looks[1] / 2400, 2.0)
        mask = build_land_mask([land], FOOTPRINT, ground_to_image, shape, looks, spacing)
        targets = detect_ships(intensity, looks, spacing, land_mask=mask)
        self.assertEqual(len(targets), 5)
        for r0, r1, c0, c1 in ships:
            row, col = (r0 + r1) / 2 * looks[0] - .5, (c0 + c1) / 2 * looks[1] - .5
            near = [t for t in targets if abs(t.row - row) <= looks[0] and abs(t.col - col) <= looks[1]]
            self.assertEqual(len(near), 1, f"ship at ({row}, {col})")
        # Control: without the mask the target on land is reported.
        unmasked = detect_ships(intensity, looks, spacing)
        self.assertTrue(any(abs(t.row - 727.5) <= 4 and abs(t.col - 95.5) <= 4 for t in unmasked))


if __name__ == "__main__":
    unittest.main()
