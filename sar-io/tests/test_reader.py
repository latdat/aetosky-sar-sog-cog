"""Synthetic local TIFF decoding, sparse masks and metadata validation."""
from contextlib import contextmanager
import math
from pathlib import Path
import socket
import struct
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np

from aetos_sar_io._tiff import open_local_slc, read_amplitude_block, read_window, tile_available
from aetos_sar_io.scene import REQUIRED_PROPS, _linearise, _validate_props
from tests._tiffio import write_tiled_tiff


@contextmanager
def temporary_path(suffix=".tif"):
    with tempfile.TemporaryDirectory() as folder:
        yield Path(folder) / ("synthetic" + suffix)


def synthetic_index(dtype="<f4"):
    return dict(W=13, H=11, tw=8, th=8, spp=2, dtype=dtype, band_names=["AMPLITUDE", "PHASE"])


class TestReader(unittest.TestCase):
    def test_formats_bitwise_without_network(self):
        for dtype in ("<f4", "<u2"):
            for big in (False, True):
                for bo in ("<", ">"):
                    with self.subTest(dtype=dtype, big=big, bo=bo), temporary_path() as path:
                        rng = np.random.default_rng(4)
                        tiles = {k: rng.uniform(1, 100, (8, 8, 2)).astype(dtype) for k in range(4)}
                        write_tiled_tiff(path, synthetic_index(dtype), tiles, bigtiff=big, byte_order=bo)
                        full = np.concatenate([np.concatenate([tiles[0], tiles[1]], axis=1),
                                               np.concatenate([tiles[2], tiles[3]], axis=1)], axis=0)
                        bands = full[2:11, 3:13].astype(np.float32)
                        phase = bands[..., 1] if dtype == "<f4" else (bands[..., 1] / 65535.0) * (2.0 * math.pi)
                        expected = (bands[..., 0] * np.exp(1j * phase)).astype(np.complex64)
                        with patch.object(socket.socket, "connect", side_effect=AssertionError("network")):
                            local = open_local_slc(path)
                            actual, mask = read_window(local, 2, 11, 3, 13)
                        self.assertEqual(local["byte_order"], bo)
                        self.assertTrue(tile_available(local).all())
                        self.assertFalse(mask.any())
                        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    def test_sparse_and_edge_tiles(self):
        with temporary_path() as path:
            tile = np.zeros((8, 8, 2), dtype="f4")
            tile[..., 0] = 7
            write_tiled_tiff(path, synthetic_index(), {0: tile, 3: tile})
            idx = open_local_slc(path)
            np.testing.assert_array_equal(tile_available(idx), [[True, False], [False, True]])
            chip, mask = read_window(idx, 0, 11, 0, 13)
            self.assertTrue(np.isnan(chip[mask]).all())
            self.assertEqual(mask.sum(), 8 * 5 + 3 * 8)
            self.assertEqual(chip[-1, -1], 7 + 0j)
            amp = read_amplitude_block(idx, 0, 11, 0, 13)
            self.assertEqual(amp.dtype, np.float64)
            np.testing.assert_array_equal(np.isnan(amp), mask)

    def test_cartesian_bands(self):
        with temporary_path() as path:
            idx = synthetic_index()
            idx["band_names"] = ["REAL", "IMAGINARY"]
            tile = np.ones((8, 8, 2), dtype="f4")
            tile[..., 1] = -2
            write_tiled_tiff(path, idx, {0: tile})
            parsed = open_local_slc(path)
            chip, mask = read_window(parsed, 0, 8, 0, 8)
            np.testing.assert_array_equal(chip, 1 - 2j)
            self.assertFalse(mask.any())
            np.testing.assert_allclose(read_amplitude_block(parsed, 0, 8, 0, 8), np.sqrt(5))

    def test_invalid_tiff_and_unsupported_tags(self):
        for tag, value in ((259, 5), (284, 2)):  # compressed, planar
            with self.subTest(tag=tag), temporary_path() as path:
                write_tiled_tiff(path, synthetic_index(), {})
                with path.open("r+b") as stream:
                    stream.seek(16)
                    n = struct.unpack("<Q", stream.read(8))[0]
                    for i in range(n):
                        stream.seek(24 + i * 20)
                        if struct.unpack("<H", stream.read(2))[0] == tag:
                            stream.seek(24 + i * 20 + 12)
                            stream.write(struct.pack("<H", value))
                            break
                with self.assertRaises(ValueError):
                    open_local_slc(path)
        with temporary_path() as path:
            path.write_bytes(b"not a tiff")
            with self.assertRaises(ValueError):
                open_local_slc(path)
        with temporary_path() as path:  # truncated tile data
            write_tiled_tiff(path, synthetic_index(), {0: np.ones((8, 8, 2), dtype="f4")})
            path.write_bytes(path.read_bytes()[:-10])
            with self.assertRaises(ValueError):
                open_local_slc(path)

    def test_metadata_all_missing_and_dimension_warning(self):
        with self.assertRaises(ValueError) as caught:
            _validate_props({}, dict(H=10, W=20))
        for field in REQUIRED_PROPS:
            self.assertIn(field, str(caught.exception))
        props = dict.fromkeys(REQUIRED_PROPS, 1)
        props["iceye:rpc"] = dict(line_off=50, samp_off=100)
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            _validate_props(props, dict(H=10, W=20))
        self.assertEqual(len(emitted), 2)
        self.assertTrue(all(w.category is UserWarning for w in emitted))

    def test_linearise_power(self):
        amplitude = np.array([[1, 16, 81]], dtype=np.float64)
        phase = np.array([[0.2, -0.3, 0.4]])
        stored = (amplitude ** 0.25 * np.exp(1j * phase)).astype(np.complex64)
        props = {"iceye:amplitude_mapping": {"function": "power", "parameters": {"scale": 1, "exponent": .25}}}
        actual, applied = _linearise(stored, props)
        self.assertTrue(applied)
        np.testing.assert_allclose(np.abs(actual), amplitude * 100 / 16, rtol=1e-6)
        np.testing.assert_allclose(np.angle(actual), phase, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
