"""Doppler-centroid estimation, deramping, and the transforms between image and 2-D spectrum.

f_tau is range frequency (axis 0), f_eta is azimuth (Doppler) frequency (axis 1), both in Hz.
"""
import numpy as np
from scipy.ndimage import uniform_filter, uniform_filter1d


def estimate_accc_freq(c, d_eta, mask=None):
    """Estimate baseband Doppler centroid [Hz] from the phase of the average
    cross-correlation coefficient (ACCC) between neighbouring azimuth samples."""
    arr = np.asarray(c, dtype=np.complex64)
    prod = arr[:, 1:] * np.conj(arr[:, :-1])
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        valid = m[:, 1:] & m[:, :-1] & np.isfinite(prod)
        val = prod[valid].sum(dtype=np.complex128)
    else:
        valid = np.isfinite(prod)
        val = prod[valid].sum(dtype=np.complex128)
    return float(np.angle(val) / (2.0 * np.pi * float(d_eta)))


def sea_background_mask(c, land_mask_pix=None, amp_mult=10.0, box_mult=2.5):
    """Build sea background mask excluding land, bright points (> amp_mult*med), and smeared target halos."""
    pwr = np.abs(c) ** 2
    fin = np.isfinite(pwr) & (pwr > 0)
    if land_mask_pix is not None:
        fin = fin & (~np.asarray(land_mask_pix, dtype=bool))
    if not np.any(fin):
        raise ValueError("chip has no valid (finite, non-zero) pixels")
    med = max(float(np.median(pwr[fin])), 1e-30)
    mask = fin & (pwr <= float(amp_mult) * med)
    if box_mult is not None and c.shape[0] >= 16 and c.shape[1] >= 64:
        loc = uniform_filter(np.where(fin, pwr, med), size=(15, 61), mode="nearest")
        mask = mask & (loc <= float(box_mult) * med)
    return mask


def select_clean_azimuth_span(bg_mask, min_col_frac=0.80):
    """Find largest contiguous azimuth span where fraction of clean sea pixels per column >= min_col_frac."""
    col_frac = np.mean(bg_mask, axis=0)
    good = col_frac >= float(min_col_frac)
    if not np.any(good):
        return 0, bg_mask.shape[1]
    best_len = 0
    best_span = (0, bg_mask.shape[1])
    cur_start = None
    for i, g in enumerate(good):
        if g and cur_start is None:
            cur_start = i
        elif not g and cur_start is not None:
            if i - cur_start > best_len:
                best_len = i - cur_start
                best_span = (cur_start, i)
            cur_start = None
    if cur_start is not None and len(good) - cur_start > best_len:
        best_span = (cur_start, len(good))
    return best_span


def _boxcar_band_center(S_band, d_eta):
    """Estimate Doppler center [Hz] of an occupied spectral boxcar unwrapped around its noise gap."""
    N_a = S_band.shape[1]
    pa = np.fft.fftshift(np.mean(np.abs(S_band) ** 2, axis=0))
    fe = np.fft.fftshift(np.fft.fftfreq(N_a, float(d_eta)))
    win = max(5, min(31, N_a // 64))
    if win % 2 == 0:
        win += 1
    pa_s = uniform_filter1d(pa, size=win, mode="wrap")
    gap_idx = int(np.argmin(pa_s))
    # Roll so noise gap sits at array boundary 0/-1 (spectrum centered inside array)
    roll_shift = -gap_idx
    pa_r = np.roll(pa_s, roll_shift)
    # Unwrap frequencies relative to rolled coordinates around PRF/2 away from gap
    prf = 1.0 / float(d_eta)
    f_gap = float(fe[gap_idx])
    f_center_approx = ((f_gap + 0.5 * prf) + 0.5 * prf) % prf - 0.5 * prf
    fe_r = f_center_approx + np.linspace(-0.5 * prf, 0.5 * prf, N_a, endpoint=False)
    nf = float(np.percentile(pa_r, 3))
    occ = pa_r >= 5.0 * max(nf, 1e-30)
    if np.sum(occ) < 4:
        return 0.0
    return 0.5 * (float(np.min(fe_r[occ])) + float(np.max(fe_r[occ])))


def estimate_doppler_centroid_and_skew(c, d_tau, d_eta, B_r, mask=None, n_subbands=8):
    """Estimate baseband f_dc0 and range-frequency skew a = df_dc/df_tau across n_subbands of occupied B_r."""
    bg = sea_background_mask(c) if mask is None else np.asarray(mask, dtype=bool)
    c0, c1 = select_clean_azimuth_span(bg, min_col_frac=0.75)
    if (c1 - c0) >= 512 and (c1 - c0) < c.shape[1]:
        c_work = c[:, c0:c1]
        bg_work = bg[:, c0:c1]
    else:
        c_work = c
        bg_work = bg

    N_r, N_a = c_work.shape
    f_tau = np.fft.fftfreq(N_r, float(d_tau))
    C_r = np.fft.fft(c_work.astype(np.complex64), axis=0)

    edges = np.linspace(-0.5 * float(B_r), 0.5 * float(B_r), n_subbands + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    accc_freqs = []
    boxcar_freqs = []
    inner_mask = bg_work.copy()
    if N_r > 32:
        inner_mask[:8, :] = False
        inner_mask[-8:, :] = False

    for i in range(n_subbands):
        band_sel = (f_tau >= edges[i]) & (f_tau < edges[i + 1])
        C_band = C_r * band_sel[:, None]
        c_band = np.fft.ifft(C_band, axis=0)
        accc_freqs.append(estimate_accc_freq(c_band, d_eta, mask=inner_mask))
        S_band = np.fft.fft(C_r[band_sel, :], axis=1)
        boxcar_freqs.append(_boxcar_band_center(S_band, d_eta))

    accc_freqs = np.asarray(accc_freqs, dtype=np.float64)
    boxcar_freqs = np.asarray(boxcar_freqs, dtype=np.float64)
    a_accc, f_dc0_accc_fit = np.polyfit(centers, accc_freqs, 1)
    a_box, f_dc0_box_fit = np.polyfit(centers, boxcar_freqs, 1)

    f_dc0_accc = estimate_accc_freq(c_work, d_eta, mask=bg_work)
    f_dc0_box = _boxcar_band_center(np.fft.fft2(c_work), d_eta)
    S0 = deramp_to_spectrum(c_work, d_tau, d_eta, f_dc0_accc, 0.0)
    rho_0 = measure_spectral_occupancy(S0)["rho_hat"]
    use_box = rho_0 >= 0.65 and abs(a_box) > 0
    a_skew_meas = float(a_box if use_box else a_accc)
    f_dc0_meas = float(f_dc0_box if use_box else f_dc0_accc)

    # Some spotlight products have a skewed (parallelogram) 2-D spectral support that is not a Doppler-centroid
    # slope. If removing the slope narrows the occupied Doppler fraction by more than 0.03, remove only f_dc0.
    Sa = deramp_to_spectrum(c_work, d_tau, d_eta, f_dc0_accc, a_skew_meas)
    rho_a = measure_spectral_occupancy(Sa)["rho_hat"]
    stolt_parallelogram = (rho_0 - rho_a) > 0.03
    a_skew_deramp = 0.0 if stolt_parallelogram else a_skew_meas
    f_dc0_deramp = float(f_dc0_accc) if stolt_parallelogram else f_dc0_meas

    return {
        "f_dc0_hz": f_dc0_deramp,
        "f_dc0_accc_hz": float(f_dc0_accc),
        "f_dc0_box_hz": float(f_dc0_box),
        "a_skew": a_skew_meas,
        "a_skew_deramp": float(a_skew_deramp),
        "stolt_parallelogram": bool(stolt_parallelogram),
        "rho_at_zero_skew": float(rho_0),
        "rho_at_meas_skew": float(rho_a),
        "a_skew_accc": float(a_accc),
        "a_skew_box": float(a_box),
        "subband_centers_hz": centers.tolist(),
        "subband_fdc_accc_hz": accc_freqs.tolist(),
        "subband_fdc_box_hz": boxcar_freqs.tolist(),
    }


def deramp_to_spectrum(c, d_tau, d_eta, f_dc0, a_skew):
    """Remove f_dc(f_tau) = f_dc0 + a_skew*f_tau and transform to the 2-D spectrum S[f_tau, f_eta]."""
    N_r, N_a = c.shape
    f_tau = np.fft.fftfreq(N_r, float(d_tau))[:, None]
    n_idx = np.arange(N_a, dtype=np.float64)[None, :]
    C = np.fft.fft(np.asarray(c, dtype=np.complex64), axis=0)
    phase_shift = np.exp(-1j * 2.0 * np.pi * (float(f_dc0) + float(a_skew) * f_tau) * (n_idx * float(d_eta)))
    C_bb = C * phase_shift
    S = np.fft.fft(C_bb, axis=1)
    return S.astype(np.complex64)


def spectrum_to_image(S_mod, d_tau, d_eta, f_dc0, a_skew):
    """Inverse transform modified baseband spectrum S'[f_tau, f_eta] back to normalized image domain c'."""
    N_r, N_a = S_mod.shape
    f_tau = np.fft.fftfreq(N_r, float(d_tau))[:, None]
    n_idx = np.arange(N_a, dtype=np.float64)[None, :]
    C_bb = np.fft.ifft(np.asarray(S_mod, dtype=np.complex64), axis=1)
    phase_restore = np.exp(+1j * 2.0 * np.pi * (float(f_dc0) + float(a_skew) * f_tau) * (n_idx * float(d_eta)))
    C = C_bb * phase_restore
    c_out = np.fft.ifft(C, axis=0)
    return c_out.astype(np.complex64)


def measure_spectral_occupancy(S):
    """Measure occupied azimuth Doppler fraction rho_hat from smoothed 2D spectrum PSD."""
    N_r, N_a = S.shape
    psd_1d = np.mean(np.abs(S) ** 2, axis=0)
    psd_shifted = np.fft.fftshift(psd_1d)
    win = max(5, min(63, N_a // 128))
    if win % 2 == 0:
        win += 1
    psd_smooth = uniform_filter1d(psd_shifted, size=win, mode="wrap")
    edge = max(4, int(round(0.04 * N_a)))
    noise_samples = np.concatenate([psd_smooth[:edge], psd_smooth[-edge:]])
    noise_floor = min(float(np.median(noise_samples)), float(np.percentile(psd_smooth, 3)))
    if noise_floor <= 0:
        noise_floor = float(np.percentile(psd_smooth, 3))
    hi = psd_smooth[psd_smooth >= 4.0 * max(noise_floor, 1e-30)]
    plateau = float(np.median(hi)) if len(hi) >= 4 else float(np.max(psd_smooth))
    thresh = max(2.0 * noise_floor, noise_floor + 0.15 * max(plateau - noise_floor, 0.0))
    occupied = psd_smooth >= thresh
    rho_hat = float(np.mean(occupied))
    return {
        "rho_hat": rho_hat,
        "noise_floor": noise_floor,
        "plateau_psd": plateau,
        "peak_psd": float(np.max(psd_smooth)),
    }
