# aetos-sar

Python packages that find ships in satellite radar (SAR) images and measure how fast they move along the satellite track. They are the first SAR functions for Aetos OS, the Aetosky platform, and were copied from the company's internal research code (called "the proof of concept" here; it is not included).

| Package | Import | Does | Runtime dependencies |
| --- | --- | --- | --- |
| [`sar-io`](sar-io) | `aetos_sar_io` | Reads ICEYE radar images from local files and gives image windows and geometry | numpy |
| [`sar-analytics`](sar-analytics) | `aetos_sar_analytics` | Finds ships; can mask land | numpy, scipy; shapely for the land mask |
| [`sar-refocus`](sar-refocus) | `aetos_sar_refocus` | Sharpens one moving ship and measures one velocity component | numpy, scipy |

The packages do not depend on each other. Each README describes its functions, inputs and limits.

## What it looks like

A ship that moves while the image is taken appears as a smear. `sar-refocus` finds the velocity that makes it sharp. Four real ships from two ICEYE spotlight scenes:

**Scene 1: Øresund, near Copenhagen, 2025-10-24 22:40 UTC**

![Ships A and B before and after refocusing](docs/images/before_after_scene_1.jpg)

**Scene 2: northern Bosphorus strait, 2025-10-24 21:08 UTC**

![Ships C and D before and after refocusing](docs/images/before_after_scene_2.jpg)

| Ship | Velocity along the satellite track, measured | Spread of the estimate over the image time (`seg_spread`) | The same velocity, computed from AIS | Speed and course from AIS |
| --- | ---: | ---: | ---: | ---: |
| A | -4.56 m/s | 1.24 m/s | -4.44 m/s | 4.76 m/s, 354.3° |
| B | +4.75 m/s | 1.44 m/s | +4.52 m/s | 5.11 m/s, 168.8° |
| C | +4.23 m/s | 0.86 m/s | no AIS available, unverified | - |
| D | +3.83 m/s | 0.74 m/s | no AIS available, unverified | - |

**How to read the table.** The radar measures only the part of the velocity along the satellite track, not the full speed of the ship. `+` means with the satellite, `-` against it. The AIS speed and course were converted to the same quantity before comparing; the [sar-refocus README](sar-refocus/README.md#validation) gives the formula and the numbers, so you can repeat it. There the value is called `v_curv`. It is the along-track part divided by the cosine of the squint angle, so it is about 4 % larger in scene 1; the AIS column uses the same scale.

The differences from AIS are -0.12 and +0.23 m/s. In both cases the radar gives the larger magnitude, by 3 % and 5 %. Two ships in one scene are too few to state an accuracy. `seg_spread` is not a measured change of the ship's speed: part of it comes from approximations of the method.

Ships A and B move in opposite directions, so their velocities have opposite signs and their smears curve in opposite directions. Ships C and D are `ship_1` and `ship_2` in `examples/iceye_ships.json`.

**How to read the pictures.**

- *Before* is the image as delivered, formed from the full time on target (16.9 s in scene 1, 14.8 s in scene 2). *After* is corrected for motion and uses the central 6 s. The shorter time alone shortens the smear to about 35 to 40 % of its length; the correction does the rest.
- Down is away from the radar, on the ground. Right is roughly the flight direction, but not exactly: the radar looked 16° (scene 1) and 10° (scene 2) ahead of the sideways direction, which turns the image axes by 34° and 23° from the satellite heading (computed from the geolocation data of the products). The radar looked to the left of the flight direction in both scenes, so the pictures are mirrored compared with a map. The incidence angles are 38.8° and 33.7°. Do not read a ship's course directly from the picture. The 100 m bar is valid in both directions.
- A sharp ship shows that the motion was corrected. It does not prove the speed: that needs a comparison such as AIS.

Images: ICEYE, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped and processed; see [Data sources](#data-sources).

**Status: version 0.1.0, first internal release.** Read [What it does not do](#what-it-does-not-do) before you use a result.

## Install

Python 3.11 or newer. From the repository root:

```text
python -m pip install ./sar-io ./sar-analytics ./sar-refocus
```

## First result, no data needed

```text
python examples/synthetic_velocity.py --speed 5
```

This simulates one moving ship and measures its velocity (about 15 seconds). The blur is made with the same formula that the package inverts, so the result checks the installation, not the physics:

```text
true +5.000 m/s, measured +5.000 m/s, clear=True, seg_spread=0.000 m/s, peak 10 times higher after refocusing
```

`clear` says whether the search found one distinct best velocity. `seg_spread` is how much the estimates from three parts of the image time differ; it is not a measured change of the ship's speed. See [How to read the result](sar-refocus/README.md#how-to-read-the-result).

## With an ICEYE product

You need the SLC GeoTIFF and its JSON file. No product is included. Free products are in the [ICEYE open-data catalogue](https://registry.opendata.aws/iceye-opendata/).

```text
python examples/ship_velocity.py <scene>_SLC.tif <scene>_SLC.json --ships 1
```

A product can be 15 GB. Each ship takes about 5 to 10 minutes and 3 GB of memory.

[`examples/ship_velocity.py`](examples/ship_velocity.py) is also the shortest complete example of how the three packages fit together: read, detect, cut a window, convert the box, refocus.

## What it does not do

- **No speed or course over ground.** The result is one component of the velocity, the part along the satellite track (`v_curv` in the code, exact definition [here](sar-refocus/README.md#what-v_curv-is)): positive if the ship moves in the satellite's flight direction, negative against it. Speed and course need a second component, which is not measured. If you already know the course of the ship, you can compute the speed: see [From `v_curv` to speed over ground](sar-refocus/README.md#from-v_curv-to-speed-over-ground).
- **Accuracy is not established.** The result was compared with AIS for two ships in one scene; the differences were -0.12 and +0.23 m/s. The other checks are tests on simulated ships and comparisons with the proof of concept; they do not measure accuracy.
- **ICEYE only.** `sar-io` reads no other sensor. The other two packages accept arrays from any sensor but were tested on ICEYE only.

## Three mistakes that raise no error

1. **Box in the wrong frame.** `sar-io` and `sar-analytics` use the raw image grid. `sar-refocus` needs the box in the flipped ("normalised") window. See [Orientation](sar-refocus/README.md#orientation-and-bounding-box).
2. **Wrong `sigma_conj`.** It flips the sign of the velocity. `+1` is supported by one ICEYE spotlight scene; check it for anything else. See [Sign convention](sar-refocus/README.md#sign-convention).
3. **Satellite state at the wrong time.** It must be the centre of the aperture. `scene.radar_params` gives the right one for spotlight images. See [Inputs](sar-refocus/README.md#inputs).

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
| synthetic aperture | the part of the flight path (here about 15 to 17 s) used to form one image |
| chip | a small image window around one ship |
| multilooked | averaged over blocks of pixels to reduce noise |
| CFAR | constant false alarm rate: a detector whose threshold follows the local background |
| refocusing | correcting the phase for the ship's motion until the ship is sharp |
| Shannon entropy | here a measure of sharpness: lower means sharper |
| Doppler centroid | centre frequency of the azimuth spectrum |
| deramping | removing a known frequency offset or slope from the phase |
| zero-Doppler time | the moment when the target is exactly abeam of the satellite |
| incidence angle | angle between the line of sight and the vertical at the target |
| squint | the radar looks ahead of or behind the exact sideways direction |
| spotlight, stripmap | imaging modes: the beam stays on one area (longer time, finer detail), or moves along with the satellite |
| SOG, COG | speed over ground, course over ground |
| normalised chip | a chip flipped so that rows grow away from the radar and columns grow with the flight direction |
| RPC | rational polynomial coefficients: the formula from latitude, longitude and height to image row and column |
| ECEF | Earth-centred, Earth-fixed coordinates, in metres |
| ROI | region of interest |
| AIS | Automatic Identification System: position, speed and course broadcast by ships |

## Repeating the comparison with the proof of concept

[`examples/check_reproduction.py`](examples/check_reproduction.py) runs `sar-io` and `sar-refocus` on three real ships and compares them with stored values. It needs the product `ICEYE_SXKDQK_20251024T210843Z_6729165_X50_SLF` (spotlight image, 2025-10-24 21:08 UTC, northern Bosphorus strait). On 2026-12-24 all three ships matched with no difference (NumPy 2.5.5, SciPy 1.18.1). There was no AIS for them, so their velocities are unverified, and the third one should not be trusted; the reason is in [`examples/iceye_ships.json`](examples/iceye_ships.json).

## Tests

From each package directory:

```text
python -m unittest discover -s tests -t .
```

Run the packages one at a time; one `pytest` call from the repository root does not work, because each package has its own `tests` folder.

## Data sources

No SAR products are stored here. The two pictures in `docs/images/` and the positions and velocities in `examples/iceye_ships.json` were derived from products of the [ICEYE Open Data Program](https://sar.iceye.com/6.0.6/opendata/opendata/), which ICEYE provides under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (checked 2026-12-24). Keep the credit to ICEYE when you reuse them.

| Picture | Product |
| --- | --- |
| Scene 1 | `ICEYE_U3CH2X_20251024T224054Z_6733326_X50_SLF` |
| Scene 2 | `ICEYE_SXKDQK_20251024T210843Z_6729165_X50_SLF` |

AIS for scene 1: historical AIS data of the Danish Maritime Authority, 2025-10-24. Only the speed and course of two ships are given here, as a straight-line fit to their positions within 30 s of the image time. The terms of use must be confirmed by Legal before anything is shared outside Aetosky.

## Contact

Maintainer: Aetosky SAR team. Questions and bugs: open an issue in this repository.

## Licence

`LicenseRef-Aetosky-Proprietary`, terms to be confirmed by Legal. Do not share outside Aetosky before that.
