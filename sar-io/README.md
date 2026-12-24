# aetos-sar-io

## Overview

`aetos-sar-io` is a standalone Python 3.11+ package that opens an ICEYE single-look complex (SLC) image and gives complex chips (small image windows), multilooked intensity and geometry. The product is two local files: a GeoTIFF with the pixels and a JSON with the metadata. Terms are explained in the glossary of the repository README. Its only runtime dependency is NumPy. It makes no network access.

Image coordinates are always the raw TIFF grid: `row` = line = slant range, `col` = sample = azimuth, 0-based. The image is never flipped; `params["o_r"]` is `+1` if rows grow away from the satellite and `-1` if they grow towards it; `params["o_a"]` is `+1` if columns grow with the flight direction and `-1` if against it. If the radar looks ahead or behind (squint), the column axis is not exactly parallel to the flight direction.

## Installation

From the package directory, install the package with

```text
python -m pip install .
```

## Quick start

Replace the two file names with your own product; no sample product is included.

```python
from aetos_sar_io import open_iceye_slc

scene = open_iceye_slc("scene_SLC.tif", "scene_SLC.json")
chip, nodata = scene.read_chip((0, 1024, 0, 2048))     # (row0, row1, col0, col1), half-open
intensity = scene.multilook_intensity()                # 24 x 24 looks, NaN where data are missing
lat, lon = scene.image_to_ground(512, 1024)            # WGS84 degrees at params["h_sea_m"]
row, col = scene.ground_to_image(lat, lon)
radar = scene.radar_params(lat, lon)                   # keyword arguments for aetos_sar_refocus.RadarParams
```

## Inputs

- An uncompressed, chunky, tiled TIFF or BigTIFF with two SLC bands. Bands named `AMPLITUDE`, `PHASE` are read as polar (16-bit unsigned phase is scaled to 0 to 2π); any other names are read as real and imaginary. Empty tiles (byte count 0) are missing data.
- A JSON file with a `properties` object holding: `iceye:orbit_states` (at least 6), `datetime`, `iceye:rpc`, `sar:center_frequency`, `sar:pixel_spacing_range`, `sar:pixel_spacing_azimuth`, `iceye:processing_prf`, `iceye:processing_bandwidth_azimuth`, `view:incidence_angle`, `iceye:pulse_bandwidth`. Optional: `iceye:average_scene_height` (default 0 m), `iceye:processing_mode`, `iceye:amplitude_mapping`.

This JSON is the metadata item delivered with an ICEYE product (STAC format: SpatioTemporal Asset Catalog). Unreadable TIFF files and missing JSON fields raise `ValueError` (all missing fields are listed in one message). `iceye:orbit_states` is a list of `{"time": ISO 8601 UTC, "position": [x, y, z] in m, "velocity": [x, y, z] in m/s}`, both vectors in ECEF. `iceye:rpc` holds `line_`, `samp_`, `lat_`, `long_` and `height_` with the endings `off` and `scale`, plus `line_num_coeff`, `line_den_coeff`, `samp_num_coeff` and `samp_den_coeff` with 20 numbers each.

If the RPC image centre differs from the TIFF size by more than 10 %, a `UserWarning` says that the two files may not match.

## API

| Name | Result |
| --- | --- |
| `open_iceye_slc(tif_path, json_path)` | `IceyeScene` |
| `scene.scene_id`, `scene.shape`, `scene.properties` | JSON `id` (else TIFF file stem), `(H, W)`, raw JSON properties |
| `scene.params` | scene geometry and sampling values (dict, see below) |
| `scene.orbit` | `OrbitPoly` anchored at `properties["datetime"]` |
| `scene.read_chip(window, linearise=True)` | `(complex64 chip, bool nodata mask)`; an empty or out-of-image window raises `ValueError` |
| `scene.multilook_intensity(range_looks=24, azimuth_looks=24)` | float64 array, NaN for every cell with a missing pixel |
| `scene.image_to_ground(row, col, height_m=None)` | `(lat_deg, lon_deg)` |
| `scene.ground_to_image(lat_deg, lon_deg, height_m=None)` | `(row, col)`, scalars or NumPy arrays |
| `scene.footprint()` | four `(lat, lon)` corners: (0,0), (0,W-1), (H-1,W-1), (H-1,0) |
| `scene.radar_params(lat_deg, lon_deg, height_m=None)` | dict: `d_tau`, `d_eta`, `f_c`, `B_r`, `T_ap`, `satellite_position_ecef`, `satellite_velocity_ecef`, `satellite_acceleration_ecef`, `target_lat_deg`, `target_lon_deg`, `target_height_m`, `o_r`, `o_a` |

`height_m=None` means `params["h_sea_m"]`. Also exported: `OrbitPoly`, `OrbitExtrapolationError`, `compute_target_geometry`, `rpc_ground_to_image`, `rpc_image_to_ground`, `geodetic_to_ecef`, `ecef_to_geodetic`, `enu_basis`. The keys returned by `compute_target_geometry` are listed under "Keys of `geometry`" in the `aetos-sar-refocus` README.

### Keys of `scene.params`

Values are for the scene centre at mean scene height.

| Key | Meaning |
| --- | --- |
| `id`, `mode` | scene identifier; processing mode from the JSON |
| `h_sea_m` | mean scene height above the WGS84 ellipsoid, m |
| `f_c_hz`, `lam_m` | carrier frequency, Hz; wavelength, m |
| `B_r_hz`, `B_az_hz`, `prf_proc_hz` | range bandwidth, azimuth bandwidth, azimuth sampling frequency, Hz |
| `dr_m`, `dr_ground_m`, `da_m` | pixel spacing: slant range, ground range, azimuth, m |
| `dtau_s`, `deta_s` | sample interval: range (two-way time), azimuth, s |
| `rho_nom` | occupied fraction of the azimuth band, `B_az * deta` |
| `T_ap_s` | synthetic aperture time, s |
| `inc_deg` | incidence angle, degrees |
| `R_center_m`, `V_perp_ms`, `K_s_hzs` | range, m; satellite speed perpendicular to the line of sight, m/s; azimuth frequency rate of a stationary target, Hz/s |
| `psi_sat_deg` | satellite heading, degrees clockwise from north |
| `o_r`, `o_a` | direction of the axes, see Overview |
| `tiff_H`, `tiff_W`, `tiff_dtype` | image size and stored data type |
| `orbit_max_pos_err_m`, `orbit_max_vel_err_ms` | largest residual of the orbit fit |

`detect_ships` of `aetos-sar-analytics` needs `(dr_ground_m, da_m)` as pixel spacing, not `dr_m`.

## Axis frame when a box is passed on

Chips, windows and pixel positions are in the raw TIFF grid. A processor that flips the chip with `o_r` and `o_a`, as `aetos-sar-refocus` does, expects its bounding box in the **flipped** chip. `o_a = -1` occurs in real ICEYE products, and a raw box then gives a wrong result without any error. Convert a box that is relative to a chip of shape `(rows, cols)` first:

```python
row0, row1, col0, col1 = box
if scene.params["o_r"] == -1:
    row0, row1 = rows - row1, rows - row0
if scene.params["o_a"] == -1:
    col0, col1 = cols - col1, cols - col0
```

## Validation summary

Acceptance checks of version 0.1.0 on six ICEYE scenes, compared with the proof of concept (the internal research code this package was copied from) with no tolerance. The comparison needs that code and its data, so it cannot be repeated from this repository:

- **Chips.** All 30 distinct chip windows are bit for bit identical, with equal nodata masks.
- **Geometry.** `params`, orbit states, Doppler geometry and both RPC directions are identical; the RPC round trip is below 0.01 px.
- **Multilook.** The 24 x 24 multilooked intensity of all six scenes is identical.
- **Tests and independence.** The synthetic tests pass from the source tree and from an installed copy in a fresh virtual environment.
- **Three-package chain.** On two ships of one scene, the chain `aetos-sar-io` -> `aetos-sar-analytics` (CFAR) -> `aetos-sar-refocus` reproduces the 12 reference velocities within 1e-6 m/s.

These checks show that the copy is faithful, not that the geometry is accurate on the ground.

Run the tests from the package directory with the package installed:

```text
python -m unittest discover -s tests -t .
```

## Limitations

- ICEYE SLC only, local files only, uncompressed tiled TIFF only.
- `sigma_conj` (the phase sign convention) is not returned by `radar_params`: the reader cannot determine it. The value `+1` is supported by one ICEYE spotlight scene; see "Sign convention" in the `aetos-sar-refocus` README.
- `radar_params` uses the satellite state at the centre of the synthetic aperture (`properties["datetime"]`, time offset 0) and scene-centre sampling values, including `T_ap`. This is the state `aetos-sar-refocus` needs for spotlight images. In stripmap images the aperture centre differs from target to target, so it is right only near the scene centre. Do not replace it with the state at `scene.orbit.zero_doppler_time(...)`.
- Pixels in missing tiles are NaN. `aetos-sar-refocus` rejects a chip with NaN: choose another window.
- For products with `amplitude_mapping.function == "power"`, `read_chip` linearises the amplitude and rescales each chip to median amplitude 100, so it is not calibrated and not comparable between chips. `multilook_intensity` linearises without this rescaling, so the two are on different scales.
- `amplitude_mapping` functions other than `power` (`minmax` with exponent 1 and scale 1 in the products seen so far) are returned as stored.
- The axis check expects columns = azimuth and rows = range, and raises `RuntimeError` otherwise.
- The orbit is a 5th-degree polynomial; queries more than 0.5 s outside the state vectors raise `OrbitExtrapolationError`.

## Licence

`LicenseRef-Aetosky-Proprietary`, terms to be confirmed by Legal. Do not share outside Aetosky before that.
