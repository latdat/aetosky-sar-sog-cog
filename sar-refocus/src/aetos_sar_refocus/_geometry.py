"""WGS84 coordinates and satellite-target geometry.

Copied on purpose from aetos-sar-io (wgs84.py, sar_geometry.py) so that this package has no other Aetos
dependency. Change both copies together.
"""
import math
import numpy as np

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_B = WGS84_A * (1.0 - WGS84_F)
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
WGS84_EP2 = (WGS84_A**2 - WGS84_B**2) / (WGS84_B**2)


def geodetic_to_ecef(lat_deg, lon_deg, h_m=0.0):
    """Convert geodetic (lat deg, lon deg, ellipsoidal height m) to ECEF [X, Y, Z] m."""
    lat = math.radians(float(lat_deg))
    lon = math.radians(float(lon_deg))
    h = float(h_m)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    nu = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    x = (nu + h) * cos_lat * math.cos(lon)
    y = (nu + h) * cos_lat * math.sin(lon)
    z = (nu * (1.0 - WGS84_E2) + h) * sin_lat
    return np.array([x, y, z], dtype=np.float64)


def ecef_to_geodetic(xyz):
    """Convert ECEF [X, Y, Z] (m) to (lat_deg, lon_deg, h_m) using Bowring iteration."""
    x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    if p < 1e-10:
        lat = math.copysign(math.pi / 2.0, z)
        h = abs(z) - WGS84_B
        return math.degrees(lat), math.degrees(lon), h

    theta = math.atan2(z * WGS84_A, p * WGS84_B)
    lat = math.atan2(
        z + WGS84_EP2 * WGS84_B * math.sin(theta) ** 3,
        p - WGS84_E2 * WGS84_A * math.cos(theta) ** 3,
    )
    for _ in range(5):
        sin_lat = math.sin(lat)
        nu = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
        lat_next = math.atan2(z + WGS84_E2 * nu * sin_lat, p)
        if abs(lat_next - lat) < 1e-14:
            lat = lat_next
            break
        lat = lat_next
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    nu = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    if abs(cos_lat) > 1e-10:
        h = p / cos_lat - nu
    else:
        h = abs(z) - nu * (1.0 - WGS84_E2)
    return math.degrees(lat), math.degrees(lon), h


def enu_basis(lat_deg, lon_deg):
    """Return local (e_E, e_N, e_U) unit vectors expressed in ECEF."""
    lat = math.radians(float(lat_deg))
    lon = math.radians(float(lon_deg))
    s_lat, c_lat = math.sin(lat), math.cos(lat)
    s_lon, c_lon = math.sin(lon), math.cos(lon)
    e_E = np.array([-s_lon, c_lon, 0.0], dtype=np.float64)
    e_N = np.array([-s_lat * c_lon, -s_lat * s_lon, c_lat], dtype=np.float64)
    e_U = np.array([c_lat * c_lon, c_lat * s_lon, s_lat], dtype=np.float64)
    return e_E, e_N, e_U


def heading_from_ecef_vel(pos_ecef, vel_ecef):
    """Compute azimuth heading (deg clockwise from true North) of vel_ecef at sub-satellite point."""
    lat_deg, lon_deg, _ = ecef_to_geodetic(pos_ecef)
    e_E, e_N, _ = enu_basis(lat_deg, lon_deg)
    ve = float(np.dot(vel_ecef, e_E))
    vn = float(np.dot(vel_ecef, e_N))
    ang = math.degrees(math.atan2(ve, vn)) % 360.0
    return 0.0 if ang >= 360.0 - 1e-12 else ang

# --- 3D ECEF SAR geometry ---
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
