"""Satellite-target geometry. aetos-sar-refocus has a copy in _geometry.py: change both together."""
import math
import numpy as np

from .wgs84 import ecef_to_geodetic, enu_basis, heading_from_ecef_vel

C0 = 299792458.0


def compute_target_geometry(S, S_dot, S_ddot, P_ecef, f_c):
    """Return the satellite-target geometry as a dict.

    S, S_dot, S_ddot: satellite position (m), velocity (m/s) and acceleration (m/s^2), ECEF arrays of shape (3,).
    P_ecef: target position, ECEF, m. f_c: carrier frequency, Hz.
    The keys and their units are listed under "Keys of `geometry`" in the aetos-sar-refocus README.
    """
    lam = C0 / float(f_c)
    diff = S - P_ecef
    R = float(np.linalg.norm(diff))
    u_hat = diff / R  # target -> satellite
    R_dot_s = float(np.dot(S_dot, u_hat))
    V_perp = S_dot - R_dot_s * u_hat
    V_perp_mag = float(np.linalg.norm(V_perp))
    e_az = V_perp / V_perp_mag
    R_ddot_s = float((np.dot(S_dot, S_dot) - R_dot_s * R_dot_s) / R + np.dot(S_ddot, u_hat))
    V_eff2 = R * R_ddot_s
    K_s = -2.0 * R_ddot_s / lam  # negative Hz/s
    f_D_abs = -2.0 * R_dot_s / lam
    a_pred = f_D_abs / float(f_c)
    psi_sat_deg = heading_from_ecef_vel(S, S_dot)

    lat_deg, lon_deg, h_m = ecef_to_geodetic(P_ecef)
    e_E, e_N, _ = enu_basis(lat_deg, lon_deg)
    # Horizontal unit vector along radar ground range (away from satellite = projection of -u_hat onto ENU)
    g_raw = -float(np.dot(u_hat, e_E)) * e_E - float(np.dot(u_hat, e_N)) * e_N
    g_norm = float(np.linalg.norm(g_raw))
    g_hat = g_raw / g_norm

    e_az_h_raw = float(np.dot(e_az, e_E)) * e_E + float(np.dot(e_az, e_N)) * e_N
    e_az_h_norm = float(np.linalg.norm(e_az_h_raw))
    e_az_horiz = e_az_h_raw / e_az_h_norm
    az_heading_deg = math.degrees(math.atan2(float(np.dot(e_az_horiz, e_E)), float(np.dot(e_az_horiz, e_N)))) % 360.0

    return {
        "lam": lam,
        "R": R,
        "u_hat": u_hat,
        "R_dot_s": R_dot_s,
        "V_perp": V_perp,
        "V_perp_mag": V_perp_mag,
        "S_dot": np.asarray(S_dot, dtype=np.float64),
        "e_curv": np.asarray(S_dot, dtype=np.float64) / V_perp_mag,
        "e_az": e_az,
        "e_az_horiz": e_az_horiz,
        "e_az_horiz_mag": e_az_h_norm,
        "az_heading_deg": az_heading_deg,
        "R_ddot_s": R_ddot_s,
        "V_eff2": V_eff2,
        "K_s": K_s,
        "f_D_abs": f_D_abs,
        "a_pred": a_pred,
        "psi_sat_deg": psi_sat_deg,
        "g_hat": g_hat,
        "e_E": e_E,
        "e_N": e_N,
        "lat_deg": lat_deg,
        "lon_deg": lon_deg,
        "h_m": h_m,
    }
