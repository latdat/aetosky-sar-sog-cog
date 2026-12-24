# aetos-sar-analytics

## Overview

`aetos-sar-analytics` is a standalone Python 3.11+ package that detects ships in a multilooked SAR intensity image and can mask land. The detector is a cell-averaging CFAR (constant false alarm rate) with a Gamma background model: a cell is a detection if it is much brighter than the ring around it. The package does not depend on the sensor. Version 0.1.0 contains ship detection only. Terms are explained in the glossary of the repository README. It uses NumPy and SciPy; the land-mask builder also needs shapely. The main API is

```text
detect_ships(intensity, looks, pixel_spacing_m, land_mask=None, config=None) -> list[Detection]
build_land_mask(polygons, footprint, ground_to_image, shape, looks, pixel_spacing_m, buffer_m=300.0) -> bool array
```

Axis 0 is range (rows) and axis 1 is azimuth (columns). The package reads no files and makes no network calls.

## Installation

From the package directory, install the core package with

```text
python -m pip install .
```

To use `build_land_mask`, install the optional extra

```text
python -m pip install ".[landmask]"
```

shapely is BSD-3-Clause and its wheels bundle the geometry library GEOS (LGPL-2.1); use in the product needs review by Legal.

## Quick start

```python
import numpy as np
from aetos_sar_analytics import detect_ships

# Synthetic image: take intensity, looks and pixel spacing from your own product.
intensity = np.random.default_rng(0).gamma(shape=4.0, scale=0.25, size=(400, 400))
intensity[200:203, 220:232] = 60.0
for ship in detect_ships(intensity, looks=(4, 4), pixel_spacing_m=(2.0, 2.0)):
    print(ship.row, ship.col, ship.bbox_rc, ship.extent_m)
```

With a land mask (needs the `landmask` extra; sketch, the inputs are yours):

```python
from aetos_sar_analytics import build_land_mask

mask = build_land_mask(polygons, footprint, ground_to_image, intensity.shape, looks, pixel_spacing_m)
ships = detect_ships(intensity, looks, pixel_spacing_m, land_mask=mask)
```

`polygons`, `footprint` and `ground_to_image` come from your coastline source and your product geometry; with `aetos-sar-io` they are `scene.footprint()` and `scene.ground_to_image`.

## Inputs

`detect_ships` takes the following arguments.

| Argument | Meaning |
| --- | --- |
| `intensity` | 2-D multilooked **linear** power (not dB, not complex). NaN or 0 means no data. |
| `looks` | `(range, azimuth)` multilook factors already applied to `intensity`; positive integers |
| `pixel_spacing_m` | `(ground range, azimuth)` spacing of **one full-resolution pixel**, metres; with `aetos-sar-io`: `(params["dr_ground_m"], params["da_m"])` |
| `land_mask` | optional bool array with the shape of `intensity`, `True` on land |
| `config` | optional `DetectConfig` |

`build_land_mask` takes the following arguments.

| Argument | Meaning |
| --- | --- |
| `polygons` | iterable of shapely `Polygon`/`MultiPolygon` in (lon, lat) |
| `footprint` | iterable of (lat, lon) scene corners; the box around them is padded by 0.05 degrees |
| `ground_to_image` | `f(lat, lon) -> (row, col)` in full-resolution pixels; must accept arrays |
| `shape`, `looks` | shape of the multilooked grid and its `(range, azimuth)` multilook factors |
| `pixel_spacing_m` | as above |
| `buffer_m` | ground distance added around land, metres; default `300.0` |

Polygons are clipped to the padded box before projection. Invalid input raises `ValueError`. An all-NaN image returns `[]`.

## Configuration

`DetectConfig` holds the default settings, which were also used for the reference results below. A "cell" is one pixel of the multilooked image.

| Field | Default | Unit |
| --- | ---: | --- |
| `guard_half` | `100` | cells |
| `train_width` | `50` | cells |
| `p_fa` | `1e-6` | probability |
| `min_pixels` | `4` | cells |
| `merge_distance_m` | `180.0` | m |
| `min_length_m` | `15.0` | m |

## Outputs

`detect_ships` returns a list of `Detection`, brightest first (`sum_I`). Pixel positions are full-resolution, 0-based, in the orientation of the input: if a later step flips the image (as `aetos-sar-refocus` does for `o_r` or `o_a` = -1), flip `bbox_rc` in the same way.

| Field | Meaning |
| --- | --- |
| `row`, `col` | intensity-weighted centroid |
| `bbox_rc` | `(row0, row1, col0, col1)`, half-open |
| `extent_m` | `(range, azimuth)` extent of the box on the ground, metres |
| `sum_I` | summed intensity of the cells in the target, in input units |
| `n_blobs` | number of connected blobs merged into the target |

Blobs within `merge_distance_m` of the brightest remaining blob, on both axes, are merged; merging is not chained. Targets whose longer side is below `min_length_m` are dropped. There is no limit on the number of targets.

The building blocks `block_multilook`, `ca_cfar_gamma` and `find_target_blobs` are also exported. Their positions and boxes are in multilook cells, not in full-resolution pixels.

## Validation summary

Acceptance checks of version 0.1.0. The first two compare with the proof of concept (the internal research code this package was copied from). They need that code and its data, so they cannot be repeated from this repository.

- **Ships.** On six ICEYE scenes (24 targets in total), count, order and every `Detection` field are identical to the proof of concept.
- **Land mask.** On the same six scenes, every mask cell is identical to the proof of concept. One of the six scenes has no land, so it tests little.
- **End to end.** A synthetic scene with five ships and one bright target on land gives exactly five detections with default arguments (`tests/test_land.py`; needs shapely).
- **Input validation.** Each input check raises `ValueError` (`tests/test_ships.py`, `tests/test_land.py`).
- **Independence.** Core dependencies are NumPy and SciPy only. In a fresh virtual environment the installed package passes its tests without the extra (land-mask tests skipped) and with it (none skipped).

These checks show that the copy is faithful. They do not measure detection accuracy.

Run the tests from the package directory:

```text
python -m unittest discover -s tests -t .
```

## Limitations

- The package finds bright targets. It does not classify them: fixed structures or other bright objects at sea are reported too.
- No wake detection, hull segmentation or oriented boxes.
- The land mask is only as complete as the polygons you supply. A scene that crosses the 180 degree meridian is not supported.
- On images with a side shorter than 600 cells, the default guard width is reduced to one sixth of that side; the training width is reduced on sides shorter than 300 cells.
- The package does not read sensor products or multilook them from a product file.

## Licence

`LicenseRef-Aetosky-Proprietary`, terms to be confirmed by Legal. Do not share outside Aetosky before that.
