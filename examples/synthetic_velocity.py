"""First result without any data: simulate one moving ship as a point target and measure its velocity.

    python synthetic_velocity.py --speed 5

Takes about 15 seconds. The point target is ideal and is blurred with the same formula that the package
inverts. This shows that the installation works and how the functions are called, not accuracy on real images.
"""
import argparse

import numpy as np

from aetos_sar_io import compute_target_geometry, enu_basis, geodetic_to_ecef
from aetos_sar_refocus import RadarParams, refocus_chip

C = 299792458.0
F_C, B_R, D_TAU, D_ETA = 9.6e9, 300e6, 5.555e-10, 1.215e-5  # X band, typical spotlight sampling
ROWS, COLS = 128, 2048
LAT, LON = 55.6, 12.7


def simulate(speed, geom):
    """Point target in the image centre, blurred by moving at `speed` m/s in the flight direction."""
    f_tau = np.fft.fftfreq(ROWS, D_TAU)[:, None]
    f_eta = np.fft.fftfreq(COLS, D_ETA)[None, :]
    band = (np.abs(f_tau) <= B_R / 2) & (np.abs(f_eta) <= 0.43 / D_ETA)
    centre = np.exp(-2j * np.pi * (f_tau * ROWS / 2 * D_TAU + f_eta * COLS / 2 * D_ETA))
    k_still = geom["K_s"]
    k_moving = k_still + 4 * geom["V_perp_mag"] * speed / (geom["lam"] * geom["R"])
    blur = -np.pi * f_eta ** 2 / (1 + f_tau / F_C) * (1 / abs(k_still) - 1 / abs(k_moving))
    return np.fft.ifft2(band * centre * np.exp(1j * blur)).astype(np.complex64)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--speed", type=float, default=5.0, help="true velocity in m/s, between -14 and 14")
    speed = parser.parse_args().speed

    # A satellite 560 km up and 450 km to the east, flying north.
    target = geodetic_to_ecef(LAT, LON, 0.0)
    east, north, up = enu_basis(LAT, LON)
    position = target + 560e3 * up + 450e3 * east
    velocity = 7600.0 * north
    acceleration = -3.986004418e14 * position / np.linalg.norm(position) ** 3

    chip = simulate(speed, compute_target_geometry(position, velocity, acceleration, target, F_C))
    radar = RadarParams(d_tau=D_TAU, d_eta=D_ETA, f_c=F_C, B_r=B_R, T_ap=14.0, satellite_position_ecef=position,
                        satellite_velocity_ecef=velocity, satellite_acceleration_ecef=acceleration,
                        target_lat_deg=LAT, target_lon_deg=LON, target_height_m=0.0, f_dc0=0.0, sigma_conj=1)
    result = refocus_chip(chip, radar, (48, 80, 900, 1150))
    sharper = np.abs(result.c_refocused).max() / np.abs(chip).max()
    print(f"true {speed:+.3f} m/s, measured {result.v_curv:+.3f} m/s, clear={result.clear}, "
          f"seg_spread={result.seg_spread:.3f} m/s, peak {sharper:.0f} times higher after refocusing")


if __name__ == "__main__":
    main()
