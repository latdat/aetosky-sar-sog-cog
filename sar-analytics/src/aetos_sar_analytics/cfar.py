"""Multilooking and cell-averaging CFAR (constant false alarm rate) detection with a Gamma background."""
import numpy as np
from scipy.ndimage import label
from scipy.stats import gamma as gamma_dist


def block_multilook(arr: np.ndarray, lr: int, la: int) -> np.ndarray:
    """Average intensity over blocks of lr rows (range) by la columns (azimuth); complex input is squared first."""
    a = np.asarray(arr)
    if np.iscomplexobj(a):
        pwr = np.abs(a) ** 2
    else:
        pwr = a.astype(np.float64, copy=False)
    H, W = pwr.shape
    lr = max(1, int(lr))
    la = max(1, int(la))
    Hc = (H // lr) * lr
    Wc = (W // la) * la
    if Hc == 0 or Wc == 0:
        raise ValueError(f"Array shape {pwr.shape} smaller than block size ({lr}, {la})")
    trimmed = pwr[:Hc, :Wc]
    return trimmed.reshape(Hc // lr, lr, Wc // la, la).mean(axis=(1, 3))


def estimate_leff(bg_intensity):
    """Estimate equivalent number of looks L_eff = mean^2 / var from homogeneous background pixels."""
    vals = np.asarray(bg_intensity, dtype=np.float64)
    vals = vals[np.isfinite(vals) & (vals > 0)]
    if len(vals) < 16:
        return 1.0
    mu = float(np.mean(vals))
    var = float(np.var(vals))
    if var <= 0.0:
        return 1.0
    return max(1.0, (mu * mu) / var)


def ca_cfar_gamma(I_ml: np.ndarray, guard_half: int = 100, train_width: int = 50, p_fa: float = 1e-6,
                  land_mask_ml: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Mark cells brighter than k times the mean of the surrounding ring.

    k solves P(X > k) = p_fa for X ~ Gamma(L_eff, 1/L_eff); L_eff, the equivalent number of looks, is
    estimated from the image. guard_half and train_width are in cells of I_ml. land_mask_ml is True on land.
    Returns (bool detections, dict with L_eff, k_cfar, bg_median, thresh_map and the guard and ring sizes used).
    """
    I = np.asarray(I_ml, dtype=np.float64)
    H, W = I.shape
    gh_r = min(int(guard_half), max(2, H // 6))
    gh_c = min(int(guard_half), max(2, W // 6))
    tw_r = min(int(train_width), max(2, H // 6))
    tw_c = min(int(train_width), max(2, W // 6))

    valid = np.isfinite(I) & (I > 0)
    if land_mask_ml is not None:
        valid = valid & (~np.asarray(land_mask_ml, dtype=bool))

    med = float(np.median(I[valid])) if np.any(valid) else 1.0
    I_clean = np.where(valid, I, 0.0)
    M_clean = valid.astype(np.float64)

    # Integral images padded by 1
    def box_sum(grid, hr, hc):
        # Sum over [r-hr : r+hr+1, c-hc : c+hc+1] using padded integral image
        pad = np.pad(grid, ((hr + 1, hr), (hc + 1, hc)), mode="constant", constant_values=0.0)
        cs = np.cumsum(np.cumsum(pad, axis=0), axis=1)
        r_hi = 2 * hr + 1
        c_hi = 2 * hc + 1
        return cs[r_hi : r_hi + H, c_hi : c_hi + W] - cs[:H, c_hi : c_hi + W] - cs[r_hi : r_hi + H, :W] + cs[:H, :W]

    outer_r = gh_r + tw_r
    outer_c = gh_c + tw_c
    sum_out = box_sum(I_clean, outer_r, outer_c)
    sum_in = box_sum(I_clean, gh_r, gh_c)
    cnt_out = box_sum(M_clean, outer_r, outer_c)
    cnt_in = box_sum(M_clean, gh_r, gh_c)

    train_cnt = np.maximum(cnt_out - cnt_in, 1.0)
    bg_mean = np.maximum((sum_out - sum_in) / train_cnt, med * 1e-3)
    # Handle boundary cells with zero training count
    no_train = (cnt_out - cnt_in) < 4
    bg_mean = np.where(no_train, med, bg_mean)

    # Global background L_eff on pixels near or below 5x median (outside bright targets)
    bg_samples = I[valid & (I <= 5.0 * med)]
    L_eff = estimate_leff(bg_samples if len(bg_samples) >= 32 else I[valid])
    # Gamma(a=L_eff, scale=1/L_eff) has unit mean: P(X > k) = p_fa
    k_cfar = float(gamma_dist.isf(float(p_fa), a=L_eff, scale=1.0 / L_eff))

    thresh = k_cfar * bg_mean
    det = valid & (I > thresh)
    return det, {
        "L_eff": float(L_eff),
        "k_cfar": k_cfar,
        "guard_half_used": (gh_r, gh_c),
        "train_width_used": (tw_r, tw_c),
        "bg_median": med,
        "thresh_map": thresh,
    }


def find_target_blobs(det_mask: np.ndarray, I_ml: np.ndarray, min_pixels: int = 1) -> list[dict]:
    """Group touching detected cells (8 neighbours) and return one dict per group, brightest first.

    Keys: label, area_px, sum_I, max_I, centroid_rc and bbox_rc (half-open). Positions are in cells of I_ml,
    not in full-resolution pixels.
    """
    lbl, n = label(np.asarray(det_mask, dtype=bool), structure=np.ones((3, 3), dtype=int))
    blobs = []
    for idx in range(1, n + 1):
        ys, xs = np.where(lbl == idx)
        if len(ys) < int(min_pixels):
            continue
        vals = I_ml[ys, xs]
        s_i = float(np.sum(vals))
        w = vals / max(s_i, 1e-30)
        blobs.append(
            {
                "label": idx,
                "area_px": int(len(ys)),
                "sum_I": s_i,
                "max_I": float(np.max(vals)),
                "centroid_rc": (float(np.sum(w * ys)), float(np.sum(w * xs))),
                "bbox_rc": (int(np.min(ys)), int(np.max(ys)) + 1, int(np.min(xs)), int(np.max(xs)) + 1),
            }
        )
    blobs.sort(key=lambda b: b["sum_I"], reverse=True)
    return blobs
