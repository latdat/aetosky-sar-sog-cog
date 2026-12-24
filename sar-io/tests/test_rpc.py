"""Forward/inverse RPC projection on a small synthetic RPC."""
import unittest

from aetos_sar_io import rpc_ground_to_image, rpc_image_to_ground
from tests import H, W, rpc


class TestRPC(unittest.TestCase):
    def test_roundtrip(self):
        for line, samp in ((0.0, 0.0), (10.5, 100.0), (H - 1.0, W - 1.0), (3 * H, -W)):
            lat, lon = rpc_image_to_ground(rpc(), line, samp, h_m=40.0)
            line2, samp2 = rpc_ground_to_image(rpc(), lat, lon, 40.0)
            self.assertLess(abs(line2 - line), 0.01)
            self.assertLess(abs(samp2 - samp), 0.01)


if __name__ == "__main__":
    unittest.main()
