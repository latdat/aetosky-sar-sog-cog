# aetos-sar

Python packages that find ships in satellite radar (SAR) images and measure how fast they move along the satellite track. They are the first SAR functions for Aetos OS, the Aetosky platform, and were copied from the company's internal research code (called "the proof of concept" here; it is not included).

| Package | Import | Does | Runtime dependencies |
| --- | --- | --- | --- |
| [`packages/sar-io`](packages/sar-io) | `aetos_sar_io` | Reads ICEYE radar images from local files and gives image windows and geometry | numpy |
| [`packages/sar-analytics`](packages/sar-analytics) | `aetos_sar_analytics` | Finds ships; can mask land | numpy, scipy; shapely for the land mask |
| [`packages/sar-refocus`](packages/sar-refocus) | `aetos_sar_refocus` | Sharpens one moving ship and measures one velocity component | numpy, scipy |

The packages do not depend on each other. Each README describes its functions, inputs and limits.

**Status: version 0.1.0, first internal release.** Read [What it does not do](#what-it-does-not-do) before you use a result.

## Install

Python 3.11 or newer. From the repository root:

```text
python -m pip install ./packages/sar-io ./packages/sar-analytics ./packages/sar-refocus
```

## First result, no data needed

```text
python examples/synthetic_velocity.py --speed 5
```

This simulates one moving ship and measures its velocity (about 15 seconds):

```text
true +5.000 m/s, measured +5.000 m/s, clear=True, seg_spread=0.000 m/s, peak 10 times higher after refocusing
```

## With an ICEYE product

You need the SLC GeoTIFF and its JSON file. No product is included; ask the SAR team or use the ICEYE open-data catalogue.

```text
python examples/ship_velocity.py <scene>_SLC.tif <scene>_SLC.json --ships 1
```

[`examples/ship_velocity.py`](examples/ship_velocity.py) is also the shortest complete example of how the three packages fit together: read, detect, cut a window, convert the box, refocus.

## What it does not do

- **No speed or course over ground.** The result, `v_curv`, is one component of the velocity: positive if the ship moves in the satellite's flight direction, negative against it. Speed and course need a second component, which is not measured.
- **Accuracy is not established.** The result was compared with AIS for two ships in one scene; the differences were -0.12 and +0.23 m/s. All other checks show only that the packages give the same numbers as the proof of concept.
- **ICEYE only.** `sar-io` reads no other sensor. The other two packages accept arrays from any sensor but were tested on ICEYE only.

## Three mistakes that raise no error

1. **Box in the wrong frame.** `sar-io` and `sar-analytics` use the raw image grid. `sar-refocus` needs the box in the flipped ("normalised") window. See [Orientation](packages/sar-refocus/README.md#orientation-and-bounding-box).
2. **Wrong `sigma_conj`.** It flips the sign of the velocity. `+1` is supported by one ICEYE Spot scene; check it for anything else. See [Sign convention](packages/sar-refocus/README.md#sign-convention).
3. **Satellite state at the wrong time.** It must be the centre of the aperture. `scene.radar_params` gives the right one for spotlight images. See [Inputs](packages/sar-refocus/README.md#inputs).

## Which grid a box is in

| Where | Unit | Frame |
| --- | --- | --- |
| `sar-analytics`: `find_target_blobs` | multilook cells | raw image |
| `sar-analytics`: `Detection.bbox_rc` | full-resolution pixels | raw image, whole scene |
| `sar-io`: `read_chip(window)` | full-resolution pixels | raw image, whole scene |
| `sar-refocus`: `bbox_rc`, `roi`, `c_refocused` | full-resolution pixels | flipped window, relative to its corner |

## Glossary

| Term | Meaning |
| --- | --- |
| SAR | synthetic aperture radar: a radar image formed from echoes collected along the flight path |
| SLC | single-look complex image: one complex number per pixel, phase kept |
| range, azimuth | across and along the flight path; slant range is measured along the line of sight, not on the ground |
| synthetic aperture | the part of the flight path (here about 14 to 17 s) used to form one image |
| chip | a small image window around one ship |
| multilooked | averaged over blocks of pixels to reduce noise |
| CFAR | constant false alarm rate: a detector whose threshold follows the local background |
| refocusing | correcting the phase for the ship's motion until the ship is sharp |
| Shannon entropy | here a measure of sharpness: lower means sharper |
| Doppler centroid | centre frequency of the azimuth spectrum |
| deramping | removing a known frequency offset or slope from the phase |
| zero-Doppler time | the moment when the target is exactly abeam of the satellite |
| squint | the radar looks ahead of or behind the exact sideways direction |
| RPC | rational polynomial coefficients: the formula from latitude, longitude and height to image row and column |
| ECEF | Earth-centred, Earth-fixed coordinates, in metres |
| ROI | region of interest |
| AIS | Automatic Identification System: position, speed and course broadcast by ships |

## Repeating the comparison with the proof of concept

[`examples/check_reproduction.py`](examples/check_reproduction.py) runs `sar-io` and `sar-refocus` on three real ships and compares them with stored values. It needs the product `ICEYE_SXKDQK_20251024T210843Z_6729165_X50_SLF` (spotlight image, 2025-10-24 21:08 UTC, Black Sea near the Bosphorus). On 2026-12-24 all three ships matched with no difference (NumPy 2.5.5, SciPy 1.18.1). There was no AIS for them, so their velocities are unverified, and the third one should not be trusted; the reason is in [`examples/iceye_ships.json`](examples/iceye_ships.json).

## Tests

From each package directory:

```text
python -m unittest discover -s tests -t .
```

Run the packages one at a time; one `pytest` call from the repository root does not work, because each package has its own `tests` folder.

## Data sources

No SAR images are stored here. `examples/iceye_ships.json` contains positions and velocities derived from an ICEYE image. The terms of use of that data must be confirmed by Legal before anything is shared outside Aetosky.

## Contact

Maintainer: Aetosky SAR team. Questions and bugs: open an issue in this repository.

## Licence

`LicenseRef-Aetosky-Proprietary`, terms to be confirmed by Legal. Do not share outside Aetosky before that.
