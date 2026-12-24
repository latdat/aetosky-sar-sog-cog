"""An ICEYE SLC (GeoTIFF + STAC-like JSON) on local disk: chips, multilooked intensity and geometry.

Image coordinates are always the raw TIFF grid: row = line = slant range, col = sample = azimuth, 0-based.
"""
from collections.abc import Sequence
from dataclasses import dataclass, field
import json
import math
from os import PathLike
from pathlib import Path
import warnings

import numpy as np

from ._tiff import open_local_slc, read_amplitude_block, read_window, tile_available
from .orbit import OrbitPoly
from .rpc import rpc_ground_to_image, rpc_image_to_ground
from .sar_geometry import C0, compute_target_geometry
from .wgs84 import ecef_to_geodetic, geodetic_to_ecef

REQUIRED_PROPS = ("iceye:orbit_states", "datetime", "iceye:rpc", "sar:center_frequency",
                  "sar:pixel_spacing_range", "sar:pixel_spacing_azimuth", "iceye:processing_prf",
                  "iceye:processing_bandwidth_azimuth", "view:incidence_angle", "iceye:pulse_bandwidth")


def _validate_props(props, idx):
    """Raise once with all missing fields; warn if the JSON and TIFF sizes differ."""
    missing = [name for name in REQUIRED_PROPS if props.get(name) is None]
    if missing:
        raise ValueError("Missing JSON fields: " + ", ".join(missing))
    for key, axis in (("line_off", "H"), ("samp_off", "W")):
        if abs(2 * float(props["iceye:rpc"][key]) - idx[axis]) > 0.1 * idx[axis]:
            warnings.warn(f"JSON and TIFF may not match: 2*rpc.{key} differs from {axis} by more than 10%",
                          UserWarning, stacklevel=3)


def _validate_nested(props):
    """Raise once with all fields missing inside iceye:rpc and iceye:orbit_states."""
    parts = [f"{axis}_{s}" for axis in ("line", "samp") for s in ("off", "scale", "num_coeff", "den_coeff")]
    parts += [f"{c}_{s}" for c in ("lat", "long", "height") for s in ("off", "scale")]
    rpc = props.get("iceye:rpc")
    missing = [f"iceye:rpc.{k}" for k in parts if rpc is not None and k not in rpc]
    missing += [f"iceye:orbit_states[{i}].{k}" for i, state in enumerate(props.get("iceye:orbit_states") or [])
                for k in ("time", "position", "velocity") if k not in state]
    if missing:
        raise ValueError("Missing JSON fields: " + ", ".join(missing))


def _linearise(chip, props):
    """Undo iceye:amplitude_mapping 'power' (stored = scale * A**e). Phase is unchanged."""
    m = props.get("iceye:amplitude_mapping") or {}
    if m.get("function") != "power":
        return chip, False
    par = m.get("parameters", {}) or {}
    e = float(par.get("exponent", 1.0) or 1.0)
    sc = float(par.get("scale", 1.0) or 1.0)
    amp = (np.abs(chip).astype(np.float64) / sc) ** (1.0 / e)
    # A = v**4 reaches 1e15-1e17 for these products: power spectra then overflow complex64.
    # A constant gain (median -> 100) does not change detection or refocusing results.
    med = float(np.median(amp[amp > 0])) if np.any(amp > 0) else 1.0
    amp *= 100.0 / med
    return (amp * np.exp(1j * np.angle(chip))).astype(np.complex64), True


def _determine_axis_orientations(props, geom_center, h_sea):
    """Project +100 m along flight (e_az) and ground range (g_hat) to get axis orientations (o_r, o_a)."""
    rpc = props["iceye:rpc"]
    lat0 = float(rpc["lat_off"])
    lon0 = float(rpc["long_off"])
    P0 = geodetic_to_ecef(lat0, lon0, h_sea)
    lat_az, lon_az, _ = ecef_to_geodetic(P0 + 100.0 * geom_center["e_az_horiz"])
    lat_rg, lon_rg, _ = ecef_to_geodetic(P0 + 100.0 * geom_center["g_hat"])

    l0, s0 = rpc_ground_to_image(rpc, lat0, lon0, h_sea)
    l_az, s_az = rpc_ground_to_image(rpc, lat_az, lon_az, h_sea)
    l_rg, s_rg = rpc_ground_to_image(rpc, lat_rg, lon_rg, h_sea)

    dl_az, ds_az = l_az - l0, s_az - s0
    dl_rg, ds_rg = l_rg - l0, s_rg - s0

    # Verify standard ICEYE convention: line(row)=range, samp(col)=azimuth
    col_is_az = abs(ds_az) > abs(dl_az) and abs(dl_rg) > abs(ds_rg)
    if not col_is_az:
        raise RuntimeError(
            f"Unexpected axis orientation: d_az=({dl_az:.2f}, {ds_az:.2f}), d_rg=({dl_rg:.2f}, {ds_rg:.2f})"
        )
    o_a = 1 if ds_az > 0 else -1
    o_r = 1 if dl_rg > 0 else -1
    return {
        "o_r": o_r,
        "o_a": o_a,
        "dline_az_100m": float(dl_az),
        "dsamp_az_100m": float(ds_az),
        "dline_rg_100m": float(dl_rg),
        "dsamp_rg_100m": float(ds_rg),
    }


def _scene_params(sid, props, tiff_idx, orbit):
    S, Sd, Sdd = orbit.eval(0.0)
    h_sea = float(props.get("iceye:average_scene_height", 0.0))
    rpc = props["iceye:rpc"]
    P0 = geodetic_to_ecef(float(rpc["lat_off"]), float(rpc["long_off"]), h_sea)
    geom = compute_target_geometry(S, Sd, Sdd, P0, float(props["sar:center_frequency"]))
    orient = _determine_axis_orientations(props, geom, h_sea)
    dr = float(props["sar:pixel_spacing_range"])
    da = float(props["sar:pixel_spacing_azimuth"])
    prf_proc = float(props["iceye:processing_prf"])
    deta = 1.0 / prf_proc
    B_az = float(props["iceye:processing_bandwidth_azimuth"])
    inc = math.radians(float(props["view:incidence_angle"]))
    return {
        "id": sid, "mode": props.get("iceye:processing_mode"), "h_sea_m": h_sea,
        "f_c_hz": float(props["sar:center_frequency"]), "lam_m": geom["lam"],
        "B_r_hz": float(props["iceye:pulse_bandwidth"]), "B_az_hz": B_az, "prf_proc_hz": prf_proc,
        "dr_m": dr, "da_m": da, "dr_ground_m": dr / math.sin(inc), "inc_deg": math.degrees(inc),
        "dtau_s": 2.0 * dr / C0, "deta_s": deta, "rho_nom": B_az * deta,
        "T_ap_s": B_az / abs(geom["K_s"]), "tiff_W": tiff_idx["W"], "tiff_H": tiff_idx["H"],
        "tiff_dtype": tiff_idx["dtype"], "R_center_m": geom["R"], "V_perp_ms": geom["V_perp_mag"],
        "K_s_hzs": geom["K_s"], "psi_sat_deg": geom["psi_sat_deg"], "o_r": orient["o_r"], "o_a": orient["o_a"],
        "orbit_max_pos_err_m": orbit.max_pos_err, "orbit_max_vel_err_ms": orbit.max_vel_err,
    }


@dataclass
class IceyeScene:
    """One opened scene. Build it with open_iceye_slc; every height_m=None means params["h_sea_m"]."""

    scene_id: str
    properties: dict
    params: dict
    orbit: OrbitPoly
    _tiff: dict = field(repr=False)

    @property
    def shape(self) -> tuple[int, int]:
        """(H, W) of the raw TIFF grid."""
        return self._tiff["H"], self._tiff["W"]

    def _height(self, height_m):
        return self.params["h_sea_m"] if height_m is None else height_m

    def read_chip(self, window: Sequence[int], linearise: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Return (complex64 chip, nodata mask) for window = (row0, row1, col0, col1), half-open.

        Missing tiles are NaN and True in the mask. With linearise=True, a product with
        amplitude_mapping.function == "power" is linearised AND rescaled to median amplitude 100,
        so the amplitude is not calibrated (and differs from chip to chip).
        """
        r0, r1, c0, c1 = window
        H, W = self.shape
        if not (0 <= r0 < r1 <= H and 0 <= c0 < c1 <= W):
            raise ValueError(f"Window {(r0, r1, c0, c1)} is empty or not inside the {H} x {W} image")
        chip, nodata = read_window(self._tiff, r0, r1, c0, c1)
        if linearise:
            chip, _ = _linearise(chip, self.properties)
        return chip, nodata

    def multilook_intensity(self, range_looks: int = 24, azimuth_looks: int = 24) -> np.ndarray:
        """Return the float64 multilooked intensity of the whole scene, NaN where any pixel is missing.

        Incomplete cells at the far edges are dropped. A "power" amplitude mapping is undone without
        the median-100 rescaling of read_chip.
        """
        lr, la = int(range_looks), int(azimuth_looks)
        if min(lr, la) <= 0:
            raise ValueError("Looks must be positive")
        idx, props = self._tiff, self.properties
        H, W = idx["H"] // lr, idx["W"] // la
        if not H or not W:
            raise ValueError("Scene smaller than one multilook cell")
        out = np.full((H, W), np.nan, dtype=np.float64)
        available = tile_available(idx)
        mapping = props.get("iceye:amplitude_mapping") or {}
        params = mapping.get("parameters") or {}
        exponent = float(params.get("exponent", 1.0) or 1.0)
        scale = float(params.get("scale", 1.0) or 1.0)
        step_r, step_c = max(1, 1536 // lr), max(1, 1536 // la)  # cells per read block
        for row in range(0, H, step_r):
            for col in range(0, W, step_c):
                end_r, end_c = min(row + step_r, H), min(col + step_c, W)
                rr, re, cc, ce = row * lr, end_r * lr, col * la, end_c * la
                if not available[rr // idx["th"]:(re-1) // idx["th"] + 1,
                                 cc // idx["tw"]:(ce-1) // idx["tw"] + 1].any():
                    continue
                amplitude = read_amplitude_block(idx, rr, re, cc, ce)
                if mapping.get("function") == "power":
                    amplitude = (amplitude / scale) ** (1.0 / exponent)
                cells = (amplitude ** 2).reshape(end_r - row, lr, end_c - col, la)
                out[row:end_r, col:end_c] = cells.mean(axis=(1, 3))
        return out

    def image_to_ground(self, row: float, col: float, height_m: float | None = None) -> tuple[float, float]:
        """Return (lat_deg, lon_deg) of one image point at the given ellipsoidal height."""
        return rpc_image_to_ground(self.properties["iceye:rpc"], row, col, self._height(height_m))

    def ground_to_image(self, lat_deg: float | np.ndarray, lon_deg: float | np.ndarray,
                        height_m: float | None = None) -> tuple[float | np.ndarray, float | np.ndarray]:
        """Return (row, col) for scalars or NumPy arrays of ground points."""
        return rpc_ground_to_image(self.properties["iceye:rpc"], lat_deg, lon_deg, self._height(height_m))

    def footprint(self) -> list[tuple[float, float]]:
        """Return the (lat, lon) of the corners (0,0), (0,W-1), (H-1,W-1), (H-1,0) at h_sea."""
        H, W = self.shape
        return [self.image_to_ground(r, c) for r, c in ((0, 0), (0, W - 1), (H - 1, W - 1), (H - 1, 0))]

    def radar_params(self, lat_deg: float, lon_deg: float, height_m: float | None = None) -> dict:
        """Return radar, satellite-state and target values as keyword arguments for aetos_sar_refocus.RadarParams.

        The satellite state is taken at offset 0, i.e. properties["datetime"], the centre of the aperture
        of a spotlight image. For stripmap this is right only near the scene centre.

        T_ap and the other sampling values are the scene values in params. sigma_conj is not included:
        the reader cannot determine it.
        """
        S, S_dot, S_ddot = self.orbit.eval(0.0)
        p = self.params
        return {
            "d_tau": p["dtau_s"], "d_eta": p["deta_s"], "f_c": p["f_c_hz"], "B_r": p["B_r_hz"], "T_ap": p["T_ap_s"],
            "satellite_position_ecef": S, "satellite_velocity_ecef": S_dot, "satellite_acceleration_ecef": S_ddot,
            "target_lat_deg": lat_deg, "target_lon_deg": lon_deg, "target_height_m": self._height(height_m),
            "o_r": p["o_r"], "o_a": p["o_a"],
        }


def open_iceye_slc(tif_path: str | PathLike, json_path: str | PathLike) -> IceyeScene:
    """Open a local ICEYE SLC GeoTIFF and its STAC-like JSON. Pixels are read later, on demand."""
    try:
        with open(json_path, encoding="utf-8") as stream:
            stac = json.load(stream)
    except ValueError as error:  # JSONDecodeError and UnicodeDecodeError
        raise ValueError(f"{json_path} is not a JSON file; the arguments are (tif_path, json_path)") from error
    props = (stac.get("properties") if isinstance(stac, dict) else None) or {}
    idx = open_local_slc(tif_path)
    _validate_nested(props)
    _validate_props(props, idx)
    scene_id = str(stac.get("id") or Path(tif_path).stem)
    orbit = OrbitPoly.from_iceye_states(props["iceye:orbit_states"], props["datetime"])
    return IceyeScene(scene_id, props, _scene_params(scene_id, props, idx, orbit), orbit, idx)
