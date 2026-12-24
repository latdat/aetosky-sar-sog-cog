"""Standalone SAR ship detection: Gamma CA-CFAR with an optional land mask."""
from .cfar import block_multilook, ca_cfar_gamma, find_target_blobs
from .land import build_land_mask
from .ships import DetectConfig, Detection, detect_ships

__version__ = "0.1.0"
__all__ = ["detect_ships", "DetectConfig", "Detection", "build_land_mask", "block_multilook", "ca_cfar_gamma",
           "find_target_blobs", "__version__"]
