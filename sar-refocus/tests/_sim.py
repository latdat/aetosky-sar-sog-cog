import numpy as np
from aetos_sar_refocus._spectral import spectrum_to_image

# Default K_s, V_perp and R are rounded values of an ICEYE spotlight scene at X band.
def synthetic_chip(v_true, N_r=128, N_a=2048, K_s=-4235.5, V_perp=7339.0, R=743919.0):
    d_tau = 2.0 * 0.083267 / 299792458.0
    d_eta = 1.0 / 82288.472
    f_c = 9.6e9
    f_tau = np.fft.fftfreq(N_r, d_tau)
    f_eta = np.fft.fftfreq(N_a, d_eta)
    otf = ((np.abs(f_tau) <= 300e6)[:, None] & (np.abs(f_eta) <= 0.87 * 0.5 / d_eta)[None, :]).astype(np.float64)
    base = otf * np.exp(-1j * 2.0 * np.pi * (f_tau[:, None] * (64.0 * d_tau) + f_eta[None, :] * (1024.0 * d_eta)))
    lam = 299792458.0 / f_c
    K_m = K_s + 4.0 * V_perp * float(v_true) / (lam * R)
    phi = -(np.pi * (f_eta[None, :] ** 2) / (1.0 + f_tau[:, None] / f_c)) * ((1.0 / abs(K_s)) - (1.0 / abs(K_m)))
    chip = spectrum_to_image(base * np.exp(1j * phi), d_tau, d_eta, 0.0, 0.0)
    return chip, dict(d_tau=d_tau, d_eta=d_eta, f_c=f_c, K_s=K_s, V_perp=V_perp, V_eff2=49.2e6, R=R)
