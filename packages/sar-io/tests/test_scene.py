"""End-to-end on a synthetic TIFF + JSON, plus window and multilook checks."""
import json
from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np

from aetos_sar_io import IceyeScene, compute_target_geometry, geodetic_to_ecef, open_iceye_slc
from tests import H, LAT0, LON0, W, props
from tests._tiffio import write_tiled_tiff

PARAM_KEYS = ["id", "mode", "h_sea_m", "f_c_hz", "lam_m", "B_r_hz", "B_az_hz", "prf_proc_hz", "dr_m", "da_m",
              "dr_ground_m", "inc_deg", "dtau_s", "deta_s", "rho_nom", "T_ap_s", "tiff_W", "tiff_H", "tiff_dtype",
              "R_center_m", "V_perp_ms", "K_s_hzs", "psi_sat_deg", "o_r", "o_a", "orbit_max_pos_err_m",
              "orbit_max_vel_err_ms"]
RADAR_KEYS = {"d_tau", "d_eta", "f_c", "B_r", "T_ap", "satellite_position_ecef", "satellite_velocity_ecef",
              "satellite_acceleration_ecef", "target_lat_deg", "target_lon_deg", "target_height_m", "o_r", "o_a"}
TILE = 32


def write_scene(folder, properties, skip=(), seed=1):
    """Write TIFF + JSON; tiles listed in skip are left empty. Returns paths and the full band array."""
    nx, ny = -(-W // TILE), -(-H // TILE)
    bands = np.random.default_rng(seed).uniform(1, 10, (ny * TILE, nx * TILE, 2)).astype("<f4")
    tiles = {ty * nx + tx: bands[ty * TILE:(ty + 1) * TILE, tx * TILE:(tx + 1) * TILE]
             for ty in range(ny) for tx in range(nx) if ty * nx + tx not in skip}
    tif, meta = Path(folder) / "scene.tif", Path(folder) / "scene.json"
    write_tiled_tiff(tif, dict(W=W, H=H, tw=TILE, th=TILE, spp=2, dtype="<f4",
                               band_names=["AMPLITUDE", "PHASE"]), tiles)
    meta.write_text(json.dumps({"id": "SYNTHETIC", "properties": properties}), encoding="utf-8")
    return tif, meta, bands[:H, :W]


class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def test_every_public_method_with_defaults(self):
        tif, meta, _ = write_scene(self.folder, props())
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            scene = open_iceye_slc(tif, meta)
        self.assertIsInstance(scene, IceyeScene)
        self.assertEqual(scene.scene_id, "SYNTHETIC")
        self.assertEqual(scene.shape, (H, W))
        self.assertEqual(scene.properties, props())
        self.assertEqual(list(scene.params), PARAM_KEYS)
        self.assertEqual((scene.params["o_r"], scene.params["o_a"]), (1, 1))
        self.assertEqual(scene.orbit.eval(0.0)[0].shape, (3,))

        chip, nodata = scene.read_chip((0, H, 0, W))
        self.assertEqual((chip.shape, chip.dtype, nodata.shape), ((H, W), np.complex64, (H, W)))
        self.assertFalse(nodata.any())
        ml = scene.multilook_intensity()
        self.assertEqual((ml.shape, ml.dtype), ((H // 24, W // 24), np.float64))
        self.assertTrue(np.isfinite(ml).all())

        lat, lon = scene.image_to_ground(10, 20)
        row, col = scene.ground_to_image(lat, lon)
        self.assertLessEqual(max(abs(row - 10), abs(col - 20)), 0.01)
        rows, cols = scene.ground_to_image(np.array([lat, lat]), np.array([lon, lon]))
        self.assertEqual((rows.shape, cols.shape), ((2,), (2,)))

        corners = scene.footprint()
        self.assertEqual(len(corners), 4)
        for (lat_c, lon_c), expected in zip(corners, ((0, 0), (0, W - 1), (H - 1, W - 1), (H - 1, 0))):
            np.testing.assert_allclose(scene.ground_to_image(lat_c, lon_c), expected, atol=0.01)

        radar = scene.radar_params(lat, lon)
        self.assertEqual(set(radar), RADAR_KEYS)
        self.assertEqual(radar["target_height_m"], 40.0)
        self.assertEqual(scene.radar_params(lat, lon, height_m=0.0)["target_height_m"], 0.0)
        geom = compute_target_geometry(
            radar["satellite_position_ecef"], radar["satellite_velocity_ecef"],
            radar["satellite_acceleration_ecef"], geodetic_to_ecef(LAT0, LON0, 40.0), radar["f_c"])
        self.assertEqual(geom["K_s"], scene.params["K_s_hzs"])

    def test_flipped_axes(self):
        properties = props()
        for name in ("line_num_coeff", "samp_num_coeff"):
            properties["iceye:rpc"][name] = [-v for v in properties["iceye:rpc"][name]]
        scene = open_iceye_slc(*write_scene(self.folder, properties)[:2])
        self.assertEqual((scene.params["o_r"], scene.params["o_a"]), (-1, -1))

    def test_missing_fields_and_stem_id(self):
        tif, meta, _ = write_scene(self.folder, {})
        with self.assertRaisesRegex(ValueError, "iceye:orbit_states.*iceye:pulse_bandwidth"):
            open_iceye_slc(tif, meta)
        for document in ({"properties": None}, [1]):
            meta.write_text(json.dumps(document), encoding="utf-8")
            with self.subTest(document=document), self.assertRaisesRegex(ValueError, "Missing JSON fields"):
                open_iceye_slc(tif, meta)
        meta.write_text(json.dumps({"properties": props()}), encoding="utf-8")
        self.assertEqual(open_iceye_slc(tif, meta).scene_id, "scene")

    def test_missing_nested_fields_and_swapped_files(self):
        properties = props()
        del properties["iceye:rpc"]["lat_off"], properties["iceye:orbit_states"][2]["velocity"]
        tif, meta, _ = write_scene(self.folder, properties)
        with self.assertRaisesRegex(ValueError, r"iceye:rpc\.lat_off.*orbit_states\[2\]\.velocity"):
            open_iceye_slc(tif, meta)
        with self.assertRaisesRegex(ValueError, "is not a JSON file"):
            open_iceye_slc(meta, tif)

    def test_window_rejected_and_linearise_flag(self):
        properties = props()
        properties["iceye:amplitude_mapping"] = {"function": "power", "parameters": {"scale": 1, "exponent": .25}}
        tif, meta, bands = write_scene(self.folder, properties)
        scene = open_iceye_slc(tif, meta)
        for window in ((0, 0, 0, 5), (5, 3, 0, 5), (-1, 5, 0, 5), (0, H + 1, 0, 5), (0, 5, 0, W + 1)):
            with self.subTest(window=window), self.assertRaises(ValueError):
                scene.read_chip(window)
        raw, _ = scene.read_chip((2, 10, 3, 9), linearise=False)
        np.testing.assert_allclose(np.abs(raw), bands[2:10, 3:9, 0], rtol=1e-6)
        linear, _ = scene.read_chip((2, 10, 3, 9))
        np.testing.assert_allclose(np.median(np.abs(linear)), 100.0, rtol=1e-5)

    def test_multilook_values_nan_and_power_mapping(self):
        properties = props()
        properties["iceye:amplitude_mapping"] = {"function": "power", "parameters": {"scale": 1, "exponent": .5}}
        tif, meta, bands = write_scene(self.folder, properties, skip=(0,))
        scene = open_iceye_slc(tif, meta)
        intensity = (bands[..., 0].astype(np.float64) ** 2.0) ** 2
        intensity[:TILE, :TILE] = np.nan
        for lr, la in ((24, 24), (5, 7)):
            with self.subTest(lr=lr, la=la):
                h, w = H // lr, W // la
                expected = intensity[:h * lr, :w * la].reshape(h, lr, w, la).mean(axis=(1, 3))
                actual = scene.multilook_intensity(lr, la)
                self.assertTrue(np.isnan(actual[0, 0]))
                np.testing.assert_allclose(actual, expected, rtol=1e-12)
        for looks in ((0, 24), (24, -1), (H + 1, 24), (24, W + 1)):
            with self.subTest(looks=looks), self.assertRaises(ValueError):
                scene.multilook_intensity(*looks)


if __name__ == "__main__":
    unittest.main()
