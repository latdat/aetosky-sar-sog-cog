"""WGS84 coordinates (geodetic <-> ECEF <-> ENU). aetos-sar-refocus has a copy in _geometry.py: change both together."""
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


def ecef_to_enu(xyz, lat0_deg, lon0_deg, h0_m=0.0):
    """Convert ECEF vector(s) to local ENU coordinates relative to (lat0, lon0, h0)."""
    origin = geodetic_to_ecef(lat0_deg, lon0_deg, h0_m)
    e_E, e_N, e_U = enu_basis(lat0_deg, lon0_deg)
    rot = np.stack([e_E, e_N, e_U], axis=0)  # (3, 3)
    arr = np.asarray(xyz, dtype=np.float64)
    diff = arr - origin
    return diff @ rot.T


def enu_to_ecef(enu, lat0_deg, lon0_deg, h0_m=0.0):
    """Convert local ENU vector(s) relative to (lat0, lon0, h0) back to ECEF."""
    origin = geodetic_to_ecef(lat0_deg, lon0_deg, h0_m)
    e_E, e_N, e_U = enu_basis(lat0_deg, lon0_deg)
    rot = np.stack([e_E, e_N, e_U], axis=0)
    arr = np.asarray(enu, dtype=np.float64)
    return origin + arr @ rot


def heading_from_ecef_vel(pos_ecef, vel_ecef):
    """Compute azimuth heading (deg clockwise from true North) of vel_ecef at sub-satellite point."""
    lat_deg, lon_deg, _ = ecef_to_geodetic(pos_ecef)
    e_E, e_N, _ = enu_basis(lat_deg, lon_deg)
    ve = float(np.dot(vel_ecef, e_E))
    vn = float(np.dot(vel_ecef, e_N))
    ang = math.degrees(math.atan2(ve, vn)) % 360.0
    return 0.0 if ang >= 360.0 - 1e-12 else ang
