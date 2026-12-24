"""Ship detection on a multilooked intensity image: CA-CFAR, blob labelling and box merging."""
from dataclasses import dataclass

import numpy as np

from .cfar import ca_cfar_gamma, find_target_blobs


@dataclass(frozen=True)
class DetectConfig:
    """Default detection settings. The reference results in the README were made with these values."""
    guard_half: int = 100            # multilook cells
    train_width: int = 50            # multilook cells
    p_fa: float = 1e-6
    min_pixels: int = 4              # multilook cells
    merge_distance_m: float = 180.0
    min_length_m: float = 15.0


@dataclass(frozen=True)
class Detection:
    """One target. Axis 0 is range (rows), axis 1 is azimuth (columns)."""
    row: float                             # intensity-weighted centroid, full-resolution pixels
    col: float
    bbox_rc: tuple[int, int, int, int]     # (row0, row1, col0, col1), half-open, full-resolution pixels
    extent_m: tuple[float, float]          # (range, azimuth) extent on the ground
    sum_I: float
    n_blobs: int


def _positive_int_pair(value, name):
    if np.shape(value) != (2,) or not all(isinstance(v, (int, np.integer)) and v > 0 for v in value):
        raise ValueError(f"{name} must be two positive integers (range, azimuth)")
    return int(value[0]), int(value[1])


def _spacing_pair(value):
    spacing = np.asarray(value, dtype=np.float64)
    if spacing.shape != (2,) or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError("pixel_spacing_m must be two positive finite numbers (ground range, azimuth)")
    return float(spacing[0]), float(spacing[1])


def _merge_blobs(blobs, looks, pixel_spacing_m, config):
    """Brightest-anchor box merging, without transitive chaining."""
    lr, la = int(looks[0]), int(looks[1])
    dr, da = float(pixel_spacing_m[0]), float(pixel_spacing_m[1])
    pending = [dict(b, fr=(b["centroid_rc"][0] + .5) * lr - .5,
                    fc=(b["centroid_rc"][1] + .5) * la - .5) for b in blobs]
    pending.sort(key=lambda b: b["sum_I"], reverse=True)
    targets = []
    while pending:
        anchor = pending[0]
        group, rest = [], []
        for blob in pending:
            close = (abs(blob["fr"] - anchor["fr"]) * dr <= config.merge_distance_m
                     and abs(blob["fc"] - anchor["fc"]) * da <= config.merge_distance_m)
            (group if close else rest).append(blob)
        pending = rest
        bbox = [min(b["bbox_rc"][0] for b in group) * lr, max(b["bbox_rc"][1] for b in group) * lr,
                min(b["bbox_rc"][2] for b in group) * la, max(b["bbox_rc"][3] for b in group) * la]
        ext_r, ext_a = (bbox[1] - bbox[0]) * dr, (bbox[3] - bbox[2]) * da
        if max(ext_r, ext_a) < config.min_length_m:
            continue
        total = sum(b["sum_I"] for b in group)
        targets.append(Detection(row=sum(b["fr"] * b["sum_I"] for b in group) / total,
                                 col=sum(b["fc"] * b["sum_I"] for b in group) / total,
                                 bbox_rc=tuple(bbox), extent_m=(ext_r, ext_a),
                                 sum_I=total, n_blobs=len(group)))
    targets.sort(key=lambda t: t.sum_I, reverse=True)
    return targets


def detect_ships(intensity: np.ndarray, looks: tuple[int, int], pixel_spacing_m: tuple[float, float],
                 land_mask: np.ndarray | None = None, config: DetectConfig | None = None) -> list[Detection]:
    """Detect bright targets and return them brightest first.

    intensity: multilooked LINEAR power, 2-D; NaN or 0 means no data.
    looks: (range, azimuth) multilook factors already applied to intensity.
    pixel_spacing_m: (ground range, azimuth) spacing of one full-resolution pixel, metres.
    land_mask: optional bool array of the same shape as intensity, True on land.
    """
    cfg = DetectConfig() if config is None else config
    image = np.asarray(intensity)
    if image.ndim != 2:
        raise ValueError("intensity must be a 2-D array")
    if np.iscomplexobj(image):
        raise ValueError("intensity must be real linear power, not complex samples")
    image = image.astype(np.float64, copy=False)
    if np.any(np.isfinite(image) & (image < 0)):
        raise ValueError("intensity has negative values: pass linear power, not dB")
    if land_mask is not None:
        land_mask = np.asarray(land_mask)
        if land_mask.dtype != bool or land_mask.shape != image.shape:
            raise ValueError("land_mask must be a bool array with the same shape as intensity")
    looks = _positive_int_pair(looks, "looks")
    pixel_spacing_m = _spacing_pair(pixel_spacing_m)
    if not 0 < cfg.p_fa < 1:
        raise ValueError("config.p_fa must be between 0 and 1 (exclusive)")
    for name in ("guard_half", "train_width", "min_pixels"):
        if not getattr(cfg, name) >= 1:
            raise ValueError(f"config.{name} must be at least 1")
    for name in ("merge_distance_m", "min_length_m"):
        if not getattr(cfg, name) >= 0:
            raise ValueError(f"config.{name} must be 0 or more")

    detected, _ = ca_cfar_gamma(image, guard_half=cfg.guard_half, train_width=cfg.train_width,
                                p_fa=cfg.p_fa, land_mask_ml=land_mask)
    blobs = find_target_blobs(detected, image, min_pixels=cfg.min_pixels)
    return _merge_blobs(blobs, looks, pixel_spacing_m, cfg)
