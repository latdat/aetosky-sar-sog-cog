"""Phase refocusing and minimum-Shannon-entropy velocity search."""
import numpy as np
from scipy.optimize import minimize_scalar

from ._spectral import spectrum_to_image


def phi_comp_grid(f_tau, f_eta, f_c, K_s, K_m, c1_cubic=0.0, c2_quartic=0.0):
    """Phase compensation from curvature K_s to K_m, with optional orbit cubic/quartic terms."""
    factor = (1.0 / abs(float(K_s))) - (1.0 / abs(float(K_m)))
    poly_eta = (f_eta[None, :] ** 2) * (
        1.0 + float(c1_cubic) * f_eta[None, :] + float(c2_quartic) * (f_eta[None, :] ** 2)
    )
    return (np.pi * poly_eta / (1.0 + f_tau[:, None] / float(f_c))) * factor

def doppler_window_kaiser(f_eta, K_s, T_win, beta=2.5):
    """Apply symmetric Kaiser(beta) window over |f_eta| <= |K_s| * T_win / 2; returns shifted 1D weights."""
    f_half = 0.5 * abs(float(K_s)) * float(T_win)
    f_sh = np.fft.fftshift(f_eta)
    mask = np.abs(f_sh) <= f_half
    w_sh = np.zeros_like(f_sh, dtype=np.float64)
    n_in = int(np.sum(mask))
    if n_in > 0:
        w_sh[mask] = np.kaiser(n_in, float(beta))
    return np.fft.ifftshift(w_sh)


def segment_windows_kaiser(f_eta, K_s, T_ap, n_seg=3, seg_dur=5.6, beta=2.5):
    """Construct n_seg non-overlapping spectral sub-band Kaiser windows (early, middle, late); used for seg_spread."""
    # Center times eta_offset inside [-T_ap/2, +T_ap/2], with total span covering 3 * seg_dur or scaled down
    span = min(float(T_ap), float(n_seg) * float(seg_dur))
    actual_dur = span / float(n_seg)
    centers_t = np.linspace(-0.5 * span + 0.5 * actual_dur, 0.5 * span - 0.5 * actual_dur, n_seg)
    f_sh = np.fft.fftshift(f_eta)
    windows = []
    for tc in centers_t:
        fc = float(K_s) * tc  # K_s < 0: early (tc < 0) -> fc > 0
        half_bw = 0.5 * abs(float(K_s)) * actual_dur
        mask = (f_sh >= fc - half_bw) & (f_sh <= fc + half_bw)
        w_sh = np.zeros_like(f_sh, dtype=np.float64)
        n_in = int(np.sum(mask))
        if n_in > 0:
            w_sh[mask] = np.kaiser(n_in, float(beta))
        windows.append((float(tc), np.fft.ifftshift(w_sh)))
    return windows, actual_dur


def shannon_entropy(intensity):
    """Normalized image intensity Shannon entropy using natural log."""
    I = np.asarray(intensity, dtype=np.float64)
    C = float(np.sum(I))
    if C <= 0.0:
        return float("inf")
    p = I / C
    p_nz = p[p > 0.0]
    return float(-np.sum(p_nz * np.log(p_nz)))


def compute_fixed_roi(bbox_rc, chip_shape, V_perp, V_eff2, d_eta, T_win, v_span, extra_cols=100):
    """Expand initial detection bbox along azimuth by migration margin m + extra_cols."""
    r0, r1, c0, c1 = [int(x) for x in bbox_rc]
    N_r, N_a = chip_shape
    m = int(np.ceil(float(V_perp) * float(v_span) * float(T_win) / (float(V_eff2) * float(d_eta))))
    pad_a = m + int(extra_cols)
    rr0 = max(0, r0)
    rr1 = min(N_r, r1)
    cc0 = max(0, c0 - pad_a)
    cc1 = min(N_a, c1 + pad_a)
    return rr0, rr1, cc0, cc1


def refocus_chip_at_v(S, d_tau, d_eta, f_c, f_dc0, a_skew, K_s, V_perp, R, v_az, W_eta, c1_cubic=0.0, c2_quartic=0.0):
    """Apply the phase compensation with azimuth window W_eta and return complex image c_v.

    Diagnostic helper to look at one trial velocity; refocus_chip does not call it.
    """
    N_r, N_a = S.shape
    f_tau = np.fft.fftfreq(N_r, float(d_tau))
    f_eta = np.fft.fftfreq(N_a, float(d_eta))
    lam = 299792458.0 / float(f_c)
    K_m = float(K_s) + 4.0 * float(V_perp) * float(v_az) / (lam * float(R))
    phi = phi_comp_grid(f_tau, f_eta, f_c, K_s, K_m, c1_cubic=c1_cubic, c2_quartic=c2_quartic)
    S_v = S * W_eta[None, :] * np.exp(1j * phi)
    return spectrum_to_image(S_v, d_tau, d_eta, f_dc0, a_skew)


def _downsample_range_x4(S, d_tau, roi_rc):
    """Crop central 1/4 of shifted range spectrum for 4x faster coarse grid entropy scan."""
    N_r, N_a = S.shape
    factor = 4 if N_r >= 64 else 1
    if factor == 1:
        return S, float(d_tau), roi_rc
    N_sub = N_r // factor
    S_sh = np.fft.fftshift(S, axes=0)
    mid = N_r // 2
    s0 = mid - N_sub // 2
    s1 = s0 + N_sub
    S_sub = np.fft.ifftshift(S_sh[s0:s1, :], axes=0)
    r0, r1, c0, c1 = roi_rc
    rr0 = max(0, r0 // factor)
    rr1 = min(N_sub, max(rr0 + 1, (r1 + factor - 1) // factor))
    return S_sub, float(d_tau) * factor, (rr0, rr1, c0, c1)


def is_clear_entropy_minimum(v_grid, H_grid, v_best, H_best=None):
    """Check 3 conditions for a clear global Shannon entropy minimum.

    Margins are measured cleanly on H_grid against its own minimum H_grid_min so that
    different pixel counts between a coarse downsampled grid and fine full-res minimization
    never produce an artificial -ln(4) offset.
    """
    v = np.asarray(v_grid, dtype=np.float64)
    H = np.asarray(H_grid, dtype=np.float64)
    span_H = float(np.max(H) - np.min(H))
    if span_H <= 0.0:
        return False, {"reason": "flat_curve"}

    # 1) Unique global minimum on grid (within max(0.25, dv_grid) of refined v_best)
    idx_min = int(np.argmin(H))
    dv_step = float(np.min(np.diff(v))) if len(v) > 1 else 0.25
    unique_global = abs(float(v[idx_min]) - float(v_best)) <= max(0.25, 1.1 * dv_step)
    H_ref = float(H[idx_min])

    # 2) Margin at v_best +/- 0.5 >= 1% (H_max - H_min)
    H_left = float(np.interp(v_best - 0.5, v, H)) if (v_best - 0.5) >= v[0] else float(H[0])
    H_right = float(np.interp(v_best + 0.5, v, H)) if (v_best + 0.5) <= v[-1] else float(H[-1])
    margin_05 = min(H_left - H_ref, H_right - H_ref)
    cond_margin = margin_05 >= 0.01 * span_H

    # 3) Second local minimum at least 20% (H_max - H_min) higher than H_grid_min
    local_mins = []
    for k in range(1, len(H) - 1):
        if H[k] < H[k - 1] and H[k] <= H[k + 1]:
            if abs(v[k] - v_best) > 0.5:
                local_mins.append(float(H[k]))
    second_min_gap = (min(local_mins) - H_ref) if local_mins else span_H
    cond_second = second_min_gap >= 0.20 * span_H

    clear = bool(unique_global and cond_margin and cond_second)
    return clear, {
        "unique_global": unique_global,
        "margin_05_frac": float(margin_05 / span_H),
        "second_min_gap_frac": float(second_min_gap / span_H),
        "H_span": span_H,
    }


def estimate_vaz_refocus(
    S,
    d_tau,
    d_eta,
    f_c,
    f_dc0,
    a_skew,
    K_s,
    V_perp,
    V_eff2,
    R,
    bbox_rc,
    T_win=6.0,
    v_min=-15.0,
    v_max=15.0,
    v_step=0.1,
    v_span=15.0,
    W_eta_override=None,
    invK_offset=0.0,
    return_image=True,
    c1_cubic=0.0,
    c2_quartic=0.0,
    kaiser_beta=2.5,
):
    """Low-level search: find the velocity that minimises image entropy, for one spectrum and one window.

    Most callers want refocus_chip, which prepares all of these inputs.

    S: complex 2-D spectrum from deramping, axis 0 = range frequency, axis 1 = Doppler frequency, FFT order.
    d_tau, d_eta: range and azimuth sample intervals, s. f_c: carrier frequency, Hz.
    f_dc0 (Hz), a_skew (dimensionless): Doppler centroid and slope that were removed when S was made.
    K_s: azimuth frequency rate of a stationary target, Hz/s (negative).
    V_perp: satellite speed perpendicular to the line of sight, m/s. V_eff2: R * d2R/dt2, m^2/s^2. R: range, m.
    bbox_rc: (row0, row1, col0, col1) of the ship in the normalised chip, half-open.
    T_win: azimuth window, s. v_min, v_max, v_step, v_span: search range, step and ROI margin speed, m/s.
    W_eta_override: azimuth weights in FFT order, used instead of the T_win window.
    kaiser_beta: shape of the T_win window. invK_offset, c1_cubic, c2_quartic: optional phase terms, normally 0.

    Returns a dict: v_az and v_coarse (m/s), H_best (nats), v_grid, H_grid, clear, clear_info, roi, T_win,
    c_refocused (complex image, or None if return_image is False).
    """
    N_r, N_a = S.shape
    f_tau_full = np.fft.fftfreq(N_r, float(d_tau))
    f_eta_full = np.fft.fftfreq(N_a, float(d_eta))
    lam = 299792458.0 / float(f_c)

    if W_eta_override is None:
        W_eta = doppler_window_kaiser(f_eta_full, K_s, T_win, beta=kaiser_beta)
    else:
        W_eta = np.asarray(W_eta_override, dtype=np.float64)

    roi = compute_fixed_roi(bbox_rc, (N_r, N_a), V_perp, V_eff2, d_eta, T_win, v_span=v_span)
    r0, r1, c0, c1 = roi

    # Coarse scan on 4x range-downsampled spectrum (azimuth keeps the full grid)
    S_c, dtau_c, roi_c = _downsample_range_x4(S, d_tau, roi)
    cr0, cr1, cc0, cc1 = roi_c
    f_tau_c = np.fft.fftfreq(S_c.shape[0], dtau_c)

    # Entropy is evaluated on the image from spectrum_to_image: restoring a_skew*f_tau shifts range slightly
    S_c_w = S_c * W_eta[None, :]
    S_full_w = S * W_eta[None, :]

    poly_eta_full = (f_eta_full[None, :] ** 2) * (
        1.0 + float(c1_cubic) * f_eta_full[None, :] + float(c2_quartic) * (f_eta_full[None, :] ** 2)
    )

    def eval_entropy_from_weighted(S_w, ft_vec, roi_box, dt_val, v_val):
        K_m = float(K_s) + 4.0 * float(V_perp) * float(v_val) / (lam * float(R))
        invK_s_eff = 1.0 / abs(float(K_s)) + float(invK_offset)
        factor = invK_s_eff - (1.0 / abs(K_m))
        phi = (np.pi * poly_eta_full / (1.0 + ft_vec[:, None] / float(f_c))) * factor
        S_v = S_w * np.exp(1j * phi)
        c_v = spectrum_to_image(S_v, dt_val, d_eta, f_dc0, a_skew)
        patch = c_v[roi_box[0] : roi_box[1], roi_box[2] : roi_box[3]]
        return shannon_entropy(np.abs(patch) ** 2)

    v_grid = np.round(np.arange(float(v_min), float(v_max) + 0.5 * float(v_step), float(v_step)), 4)
    H_grid = np.array([eval_entropy_from_weighted(S_c_w, f_tau_c, roi_c, dtau_c, vv) for vv in v_grid], dtype=np.float64)
    v_coarse = float(v_grid[int(np.argmin(H_grid))])

    # Fine refinement around v_coarse +/- 0.15 m/s on full resolution chip
    lo = max(float(v_min), v_coarse - 0.15)
    hi = min(float(v_max), v_coarse + 0.15)
    res = minimize_scalar(
        lambda vv: eval_entropy_from_weighted(S_full_w, f_tau_full, roi, d_tau, vv),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 0.002},
    )
    v_best = float(res.x)
    H_best = float(res.fun)
    clear, clear_info = is_clear_entropy_minimum(v_grid, H_grid, v_best, H_best)

    c_best = None
    if return_image:
        K_m_best = float(K_s) + 4.0 * float(V_perp) * v_best / (lam * float(R))
        invK_s_eff = 1.0 / abs(float(K_s)) + float(invK_offset)
        phi_best = (np.pi * poly_eta_full / (1.0 + f_tau_full[:, None] / float(f_c))) * (
            invK_s_eff - (1.0 / abs(K_m_best))
        )
        c_best = spectrum_to_image(S_full_w * np.exp(1j * phi_best), d_tau, d_eta, f_dc0, a_skew)

    return {
        "v_az": v_best,
        "v_coarse": v_coarse,
        "H_best": H_best,
        "v_grid": v_grid,
        "H_grid": H_grid,
        "clear": clear,
        "clear_info": clear_info,
        "roi": roi,
        "T_win": float(T_win),
        "c_refocused": c_best,
    }
