"""Public API: refocus one image chip and measure one velocity component."""
import numpy as np
from .schemas import RadarParams, RefocusConfig, RefocusResult
from ._geometry import compute_target_geometry, geodetic_to_ecef
from ._spectral import deramp_to_spectrum, estimate_doppler_centroid_and_skew, sea_background_mask
from .solvers import estimate_vaz_refocus, segment_windows_kaiser


def _validate_chip(chip, bbox_rc):
    arr = np.asarray(chip)
    if not np.iscomplexobj(arr):
        raise ValueError("chip must have a complex dtype")
    if arr.ndim != 2:
        raise ValueError("chip must be a 2-D array")
    if not np.all(np.isfinite(arr.real)) or not np.all(np.isfinite(arr.imag)):
        raise ValueError("chip must contain only finite complex values")
    if not arr.any():
        raise ValueError("chip has no valid (finite, non-zero) pixels")
    if len(bbox_rc) != 4:
        raise ValueError("bbox_rc must be (row0, row1, col0, col1)")
    r0, r1, c0, c1 = [int(x) for x in bbox_rc]
    if r0 < 0 or c0 < 0 or r1 > arr.shape[0] or c1 > arr.shape[1] or r0 >= r1 or c0 >= c1:
        raise ValueError("bbox_rc must lie inside the chip")
    return arr, (r0, r1, c0, c1)


def refocus_chip(chip, radar: RadarParams, bbox_rc, config: RefocusConfig | None = None) -> RefocusResult:
    """Measure v_curv (m/s) of the ship inside bbox_rc and return the refocused image.

    v_curv is positive when the ship moves in the satellite's flight direction. See the README for the
    exact definition, the sign convention and how to read the result.

    Five entropy searches are run on the same chip: a 6 s azimuth window (the main result), the full
    aperture, and three shorter segments that show how stable the result is.

    chip axis 0 is slant range and axis 1 is azimuth. bbox_rc is in the normalised frame, i.e. after
    the o_r/o_a flips are applied to chip; it is not flipped here. roi and c_refocused use that frame too.

    Raises ValueError for a chip that is not complex, 2-D, finite and non-zero, or a box outside the chip.
    """
    cfg = RefocusConfig() if config is None else config
    arr, bbox = _validate_chip(chip, bbox_rc)
    c_norm = np.asarray(arr, dtype=np.complex64)
    if int(radar.o_r) == -1:
        c_norm = c_norm[::-1, :]
    if int(radar.o_a) == -1:
        c_norm = c_norm[:, ::-1]
    if int(radar.sigma_conj) == -1:
        c_norm = np.conj(c_norm)
    c_norm = np.ascontiguousarray(c_norm, dtype=np.complex64)

    if radar.f_dc0 is None:
        bg = sea_background_mask(c_norm)
        f_dc0 = float(estimate_doppler_centroid_and_skew(c_norm, radar.d_tau, radar.d_eta, radar.B_r, mask=bg)["f_dc0_hz"])
    else:
        f_dc0 = float(radar.f_dc0)
    a_deramp = float(cfg.a_skew_deramp if radar.a_skew_deramp is None else radar.a_skew_deramp)
    S_chip = deramp_to_spectrum(c_norm, radar.d_tau, radar.d_eta, f_dc0, a_deramp)
    P_det = geodetic_to_ecef(radar.target_lat_deg, radar.target_lon_deg, radar.target_height_m)
    geom = compute_target_geometry(radar.satellite_position_ecef, radar.satellite_velocity_ecef,
                                   radar.satellite_acceleration_ecef, P_det, radar.f_c)
    args = (S_chip, radar.d_tau, radar.d_eta, radar.f_c, f_dc0, a_deramp,
            geom["K_s"], geom["V_perp_mag"], geom["V_eff2"], geom["R"], bbox)
    ref6 = estimate_vaz_refocus(*args, T_win=float(cfg.T_win_primary_s), v_min=float(cfg.v_min),
                                v_max=float(cfg.v_max), v_step=float(cfg.v_step), v_span=float(cfg.v_span_6s),
                                kaiser_beta=float(cfg.kaiser_beta), return_image=True)
    v6 = float(ref6["v_az"])
    ref_full = estimate_vaz_refocus(*args, T_win=float(radar.T_ap),
                                    v_min=max(float(cfg.v_min), v6 - 3.0),
                                    v_max=min(float(cfg.v_max), v6 + 3.0), v_step=0.1,
                                    v_span=float(cfg.v_span_full), kaiser_beta=float(cfg.kaiser_beta),
                                    return_image=False)
    f_eta = np.fft.fftfreq(c_norm.shape[1], float(radar.d_eta))
    seg_wins, seg_dur = segment_windows_kaiser(f_eta, geom["K_s"], radar.T_ap, n_seg=3,
                                               seg_dur=float(cfg.seg_dur_s), beta=float(cfg.kaiser_beta))
    seg_vals = []
    for _, W_seg in seg_wins:
        rs = estimate_vaz_refocus(*args, T_win=seg_dur,
                                  v_min=max(float(cfg.v_min), v6 - 5.0),
                                  v_max=min(float(cfg.v_max), v6 + 5.0), v_step=0.2,
                                  v_span=5.0, W_eta_override=W_seg, return_image=False)
        seg_vals.append(float(rs["v_az"]))
    return RefocusResult(v_az=v6, v_coarse=float(ref6["v_coarse"]), clear=bool(ref6["clear"]),
                         clear_info=ref6["clear_info"], v_full=float(ref_full["v_az"]),
                         seg_vals=seg_vals, seg_spread=float(max(seg_vals) - min(seg_vals)),
                         H_best=float(ref6["H_best"]), roi=tuple(ref6["roi"]), geometry=geom,
                         c_refocused=ref6["c_refocused"], v_curv=v6)
