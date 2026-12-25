# aetos-sar-refocus

## Overview

A ship that moves while the radar looks at it appears blurred in the image. `aetos-sar-refocus` tries many velocities, corrects the phase of the image for each one, and keeps the velocity that gives the sharpest ship. The result is one velocity component, `v_curv`, and the refocused image.

It is a standalone Python 3.11+ package and uses NumPy and SciPy. It reads no files: `aetos-sar-io` reads ICEYE products and prepares the inputs. Terms are explained in the glossary of the repository README.

```text
refocus_chip(chip, radar: RadarParams, bbox_rc, config: RefocusConfig | None = None) -> RefocusResult
```

`chip` is a complex 2-D image window around one ship: axis 0 is slant range, axis 1 is azimuth. `bbox_rc` is `(row0, row1, col0, col1)`, half-open, in the **normalised** chip (see [Orientation](#orientation-and-bounding-box)).

## Installation

From the package directory:

```text
python -m pip install .
```

## Quick start

To see it work without any data, run `examples/synthetic_velocity.py` from the repository root. It needs `aetos-sar-io` as well.

With a real product (sketch; `ship` is one detection, `box` is converted as shown in [Orientation](#orientation-and-bounding-box)):

```python
from aetos_sar_io import open_iceye_slc
from aetos_sar_refocus import RadarParams, refocus_chip

scene = open_iceye_slc("scene_SLC.tif", "scene_SLC.json")
chip, nodata = scene.read_chip(window)
radar = RadarParams(**scene.radar_params(lat, lon), sigma_conj=1)
result = refocus_chip(chip, radar, box)
print(result.v_curv, result.clear, result.seg_spread)
```

`examples/ship_velocity.py` in the repository root is the complete version, from the product file to velocities.

## What `v_curv` is

`v_curv` is the ship velocity projected on the direction of the satellite velocity, scaled for the viewing angle:

```text
v_curv = (S_dot . v_ship) / |V_perp|  =  v_az - (R_dot / |V_perp|) * v_los
```

| Symbol | Meaning |
| --- | --- |
| `S_dot` | satellite velocity vector |
| `V_perp` | part of `S_dot` perpendicular to the line of sight; `\|V_perp\|` is about 7000 to 7600 m/s |
| `v_az` | ship velocity along `V_perp`, m/s; positive in the flight direction. Not the output field `v_az`, see [Outputs](#outputs) |
| `v_los` | ship velocity along the line of sight, m/s; positive when moving away from the satellite |
| `R_dot` | rate of change of the satellite-target distance, m/s; 0 when the target is exactly abeam |

If the radar looks exactly sideways, `R_dot = 0` and `v_curv = v_az`. If it looks forward or backward (squint), `v_curv` also contains a part of `v_los`. The vector `result.geometry["e_curv"]` gives the projection for any ship velocity in ECEF coordinates: `v_curv = dot(e_curv, v_ship)`.

**Why `S_dot` and not `V_perp`.** Let `u` be the unit vector from the target to the satellite, `R` the satellite-target distance and `R_ddot` its second time derivative.

1. A ship with velocity `v_ship` has range rate `R_dot - v_ship . u` and range acceleration `R_ddot - 2 (V_perp . v_ship) / R`.
2. The image shows the ship where a stationary point has the same range and the same range rate. That point has range acceleration `R_ddot + 2 R_dot (v_ship . u) / R`.
3. The blur, and so the method, depends on the difference: `-2 (S_dot . v_ship) / R`, because `S_dot = V_perp + R_dot u`.

Terms in `|v_ship|^2` and the small change of the satellite acceleration term are neglected.

`v_curv` is **not** speed or course over ground. Those need a second velocity component, which this package does not measure. If you know the direction of the ship, see [From `v_curv` to speed over ground](#from-v_curv-to-speed-over-ground).

### Sign convention

- **`v_curv > 0`: the ship moves in the satellite's flight direction. `v_curv < 0`: against it.**
- The sign is right only if `sigma_conj` is right. `sigma_conj` says whether the product stores the complex image (`+1`) or its complex conjugate (`-1`). **The wrong value flips the sign of `v_curv`, and `clear` stays `True`.** `o_r` and `o_a` do not change the sign.
- **`sigma_conj = +1` is supported by one ICEYE spotlight scene only**: with `+1`, the sign agrees with AIS for two ships that moved in opposite directions (see [Validation](#validation)). It has not been checked for other ICEYE modes, other processor versions or other sensors. Check it with a ship of known direction before you rely on the sign. The package cannot detect a wrong value.

## Inputs

| Field of `RadarParams` | Meaning | Unit | Default |
| --- | --- | --- | --- |
| `d_tau` | range sample interval, two-way time: 2 x slant-range spacing / c | s | required |
| `d_eta` | azimuth sample interval | s | required |
| `f_c` | carrier frequency | Hz | required |
| `B_r` | range (pulse) bandwidth | Hz | required |
| `T_ap` | full synthetic aperture time | s | required |
| `satellite_position_ecef` | satellite position, shape `(3,)` | m | required |
| `satellite_velocity_ecef` | satellite velocity, shape `(3,)` | m/s | required |
| `satellite_acceleration_ecef` | satellite acceleration, shape `(3,)` | m/s² | required |
| `target_lat_deg`, `target_lon_deg` | ship position, WGS84 | degrees | required |
| `target_height_m` | height above the WGS84 ellipsoid | m | required |
| `f_dc0` | Doppler centroid of the **normalised** chip (flipping axis 1 or conjugating changes its sign); `None` estimates it from the chip | Hz | `None` |
| `a_skew_deramp` | slope of the Doppler centroid against range frequency to remove; `None` uses `RefocusConfig` | - | `None` |
| `o_r` | `+1`: rows grow away from the satellite; `-1`: towards it | - | `1` |
| `o_a` | `+1`: columns grow with the flight direction; `-1`: against it. Under squint the axis is not exactly parallel to the flight direction | - | `1` |
| `sigma_conj` | see [Sign convention](#sign-convention) | - | `1` |
| `a_skew`, `rho_nom` | metadata only, not read by `refocus_chip` | - | `None` |

**Time of the satellite state.** Position, velocity and acceleration must be taken at the **centre of the synthetic aperture**, not at the zero-Doppler time (when the target is exactly abeam). For ICEYE spotlight images this is the `datetime` field of the product, the same for every target in the scene, and `scene.radar_params` of `aetos-sar-io` returns it. In stripmap images the aperture centre differs from target to target, so that state is right only near the scene centre. The two times can differ by many seconds: about 30 s in the validation scene, where the squint is 16 degrees. In a synthetic test with 17 degrees of squint, using the zero-Doppler state gave 6.1 m/s for a true 5.0 m/s, with `clear=True`. (Both numbers come from separate tests and cannot be repeated from this repository.)

### Orientation and bounding box

`refocus_chip` first normalises the chip: it flips axis 0 if `o_r == -1`, flips axis 1 if `o_a == -1`, and conjugates if `sigma_conj == -1`. It does **not** flip `bbox_rc`. Give the box in the normalised frame. The returned `roi` and `c_refocused` are in the same frame.

If your box is relative to the raw chip of shape `(rows, cols)`, convert it first:

```python
if o_r == -1:
    row0, row1 = rows - row1, rows - row0
if o_a == -1:
    col0, col1 = cols - col1, cols - col0
```

A box left in the raw frame raises no error. The entropy is then measured on the wrong part of the chip and the velocity can be wrong; `clear` is not a reliable guard against this.

### Chip size

The search needs image columns on both sides of the box, because a wrong trial velocity spreads the ship in azimuth. The margin it uses is, in columns,

```text
ceil(|V_perp| * v_span * T_win / (V_eff2 * d_eta)) + 100
```

This is about 1200 columns with the default settings and ICEYE spotlight sampling. If the chip is smaller, the region is cut at the chip edge without a warning. Rows are not extended.

A chip with NaN or infinite values is rejected. Choose a window without missing pixels.

## Configuration

`RefocusConfig` holds the default settings. The reference results below were made with them.

| Field | Default | Unit | Used by |
| --- | ---: | --- | --- |
| `T_win_primary_s` | `6.0` | s | main run: length of the azimuth window |
| `v_min`, `v_max` | `-15.0`, `15.0` | m/s | search range of the main run and outer limit of the others |
| `v_step` | `0.1` | m/s | grid step of the main run |
| `v_span_6s`, `v_span_full` | `15.0`, `3.0` | m/s | speed that sizes the margin (see Chip size): main run, full-aperture run |
| `seg_dur_s` | `5.6` | s | length of each segment; shortened if three do not fit in `T_ap` |
| `kaiser_beta` | `2.5` | - | shape of the azimuth window, all runs |
| `a_skew_deramp` | `0.0` | - | used when `RadarParams.a_skew_deramp` is `None` |

Fixed in the code: the full-aperture run searches ±3 m/s around the main result with a step of 0.1 m/s; the segments search ±5 m/s with a step of 0.2 m/s and size their margin for 5 m/s. Every run ends with a fine search within ±0.15 m/s of the best grid value.

## Outputs

| Field of `RefocusResult` | Meaning |
| --- | --- |
| `v_curv` | the main result, m/s (6 s window) |
| `v_az` | the same number as `v_curv`. Despite its name it is not the `v_az` of the formula above |
| `v_coarse` | best grid value of the main run, m/s |
| `clear`, `clear_info` | whether the entropy curve has one distinct minimum, and the numbers behind it: `margin_05_frac` and `second_min_gap_frac` (the two quantities described below, as fractions of the range `H_span`) and `unique_global` (whether the best grid value agrees with the refined result) |
| `v_full` | `v_curv` from the full aperture, m/s |
| `seg_vals`, `seg_spread` | `v_curv` from three segments of the aperture; largest minus smallest, m/s |
| `H_best` | Shannon entropy at the minimum, in nats; it depends on the size of the region, so do not compare ships |
| `roi` | region where the entropy is measured, `(row0, row1, col0, col1)` |
| `geometry` | dictionary, see below |
| `c_refocused` | complex image refocused at `v_curv` |

### How to read the result

- `clear=True` means that the entropy 0.5 m/s to each side of the result is higher by at least 1 % of the curve's range, and that any other local minimum more than 0.5 m/s away is higher by at least 20 % of it. It describes the shape of the curve. It does not prove that the box, the sign or the satellite state is right.
- `clear=False`: do not use the velocity. A ship faster than the search range ends at its edge with `clear=False`.
- `seg_spread` is the spread of three estimates, not a measured change of the ship's speed. The method uses one constant `K_s` for the whole aperture, which shifts the estimates of the outer segments. A simulated ship at constant velocity gave a spread of 0.5 to 0.8 m/s at 16.5 degrees of squint, while the main result stayed within 0.01 m/s (separate test, not in this repository). There is no validated threshold. For the two ships compared with AIS it was 1.24 and 1.44 m/s.

### Keys of `geometry`

| Key | Meaning |
| --- | --- |
| `lam`, `R` | wavelength, m; satellite-target distance, m |
| `R_dot_s`, `R_ddot_s` | first and second time derivative of the distance, m/s, m/s² |
| `V_perp`, `V_perp_mag` | satellite velocity perpendicular to the line of sight: vector and length, m/s |
| `V_eff2` | `R * R_ddot_s`, m²/s² |
| `K_s` | azimuth frequency rate of a stationary target, Hz/s (negative) |
| `f_D_abs`, `a_pred` | Doppler frequency at the aperture centre, Hz; the same divided by the carrier frequency |
| `S_dot`, `e_curv` | satellite velocity, m/s; `S_dot / V_perp_mag`, the projection vector of `v_curv` |
| `u_hat` | unit vector from target to satellite |
| `e_az`, `e_az_horiz`, `e_az_horiz_mag` | unit vector along `V_perp`; its horizontal direction; length of its horizontal part |
| `az_heading_deg`, `psi_sat_deg` | heading of `e_az_horiz` at the target, and of the satellite at the point below it, degrees clockwise from north |
| `g_hat` | horizontal unit vector pointing away from the satellite |
| `e_E`, `e_N` | local east and north unit vectors |
| `lat_deg`, `lon_deg`, `h_m` | target position |

Vectors are in ECEF coordinates.

## From `v_curv` to speed over ground

The package does not give speed over ground (SOG). If you know the direction in which the ship moves, you can compute it. Divide `v_curv` by the part of a unit vector in that direction that the radar measures:

```python
import numpy as np

def speed_over_ground(result, course_deg):
    """SOG in m/s for a course in degrees clockwise from north."""
    g, c = result.geometry, np.radians(course_deg)
    k = np.dot(g["e_curv"], np.sin(c) * g["e_E"] + np.cos(c) * g["e_N"])
    return result.v_curv / k
```

Use it only when `result.clear` is `True`. If you know only the axis of the ship, not which end is the bow, try both directions: the one that gives a positive SOG is right, provided that `sigma_conj` is right and that neither `v_curv` nor `k` is close to 0. The function does not check any of this.

**The course is an input. It cannot be computed from `v_curv`.** It can come from AIS, from a shipping lane, or from the axis of the hull. Do not pass an angle measured on the picture: the image axes are not north and east, and the picture can be mirrored, so the axis must first be converted to ground coordinates. This package does not measure the hull axis. The proof of concept did, for the two ships in [Validation](#validation) (these two courses cannot be repeated from this repository):

| Ship | Course from hull axis | SOG with the hull axis | SOG with the AIS course | SOG from AIS |
| --- | ---: | ---: | ---: | ---: |
| A | 359.2° | 4.70 m/s | 4.89 m/s | 4.76 m/s |
| B | 178.8° | 4.91 m/s | 5.37 m/s | 5.11 m/s |

The hull axis gives values closer to AIS here only because its error partly cancels the error of `v_curv` for both ships. It is not better than the true course.

Before you use it:

- **The hull axis is not the course.** For ships A and B it differed from the AIS course by 5 and 10 degrees. Two causes are possible: drift from wind and current, and errors in measuring the axis. The heading that the ships sent by AIS (353 and 177 degrees) suggests mostly the second for ship A and mostly the first for ship B.
- **An error in the course changes the speed.** In this scene an error of 5 degrees changes SOG by about 5 % for a course of 354 degrees, up to 18 % at 260 degrees and up to 87 % at 280 degrees.
- **Errors grow when the ship crosses the satellite track.** An error in `v_curv` is multiplied by `1 / |k|`, which is 1.0 to 1.1 for ships A and B. In the same scene it would be about 1.9 for a course of 260 degrees and about 5 for 280 degrees. Near 111 and 291 degrees `k` is 0 and no speed can be computed.
- **Two ships do not validate this step.** Treat the result as an estimate.

## Method

For a trial velocity `v`, the azimuth frequency rate is `K_m = K_s + 4 * |V_perp| * v / (lam * R)`. The 2-D spectrum of the chip is multiplied by `exp(j * phi)` with

```text
phi = pi * f_eta^2 / (1 + f_tau / f_c) * (1/|K_s| - 1/|K_m|)
```

where `f_tau` is range frequency (0 at the carrier) and `f_eta` is Doppler frequency relative to the Doppler centroid `f_dc0`, which is removed first. The azimuth window keeps `|f_eta| <= |K_s| * T_win / 2`.

The image `c` is formed again and its Shannon entropy is measured inside `roi`: `H = -sum(p * ln(p))` with `p = |c|^2 / sum(|c|^2)`. The velocity with the lowest entropy is the result.

## Validation

**Comparison with AIS** (positions broadcast by the ships): two ships in one ICEYE spotlight scene, `ICEYE_U3CH2X_20251024T224054Z_6733326_X50_SLF`. That is too few to state an accuracy.

AIS does not send `v_curv`. Speed (SOG) and course over ground (COG) are a straight-line fit to the AIS positions within 30 s of the image time. They were converted with the formula above, `v_curv = dot(e_curv, v_ship)`. For this scene the horizontal part of `e_curv` is -0.3688 to the east and -0.9744 to the north, so you can repeat the calculation:

```text
v_curv = SOG * (-0.3688 * sin(COG) - 0.9744 * cos(COG))
```

`e_curv` is 1.04 long instead of 1 because of the squint: 1 / cos(16.4 degrees). It points to 200.7 degrees at the ship. The satellite heading, 196.7 degrees, is measured at the point below the satellite, where north has a different direction. Use the vector above, not the heading.

| Ship | SOG, COG from AIS | `v_curv` computed from AIS | `v_curv` measured | Difference |
| --- | ---: | ---: | ---: | ---: |
| A | 4.76 m/s, 354.3° | -4.44 m/s | -4.56 m/s | -0.12 m/s |
| B | 5.11 m/s, 168.8° | +4.52 m/s | +4.75 m/s | +0.23 m/s |

**Comparison with the proof of concept** (the internal research code this package was copied from): all 12 values for these two ships are identical (`v_curv` for the 6 s window, the full aperture and three segments, and `seg_spread`). This shows that the copy is faithful, not that the velocities are accurate. It needs that code and its data, so it cannot be repeated from this repository.

**Tests in this package:** the simulated ships are blurred with the same formula that the solver inverts, so these tests check the code, not the physics. Synthetic point targets at -8, 0 and +5 m/s are recovered within 0.01 m/s; the full chain from a satellite state vector; the bounding-box frame; and rejection of invalid input. Point targets are ideal, so exact recovery shows that the chain is wired correctly, not how accurate it is on real ships.

Run the tests from the package directory:

```text
python -m unittest discover -s tests -t .
```

If the package is installed, the tests use the installed copy; otherwise they use `src/`.

## Limitations

- One velocity component only; no speed or course over ground.
- One rigid ship at constant velocity per box. Accelerating or turning ships are not modelled. `seg_spread` can be large for them, but a large value alone does not prove that the ship accelerated.
- Compared with AIS on two ships only.
- Some ICEYE products store amplitude with a power mapping. The amplitude must be made linear first; `aetos-sar-io` does this.
- The geometry code is a deliberate copy of the one in `aetos-sar-io`, so that the package stays independent. Change both together.

## Licence

`LicenseRef-Aetosky-Proprietary`, terms to be confirmed by Legal. Do not share outside Aetosky before that.
