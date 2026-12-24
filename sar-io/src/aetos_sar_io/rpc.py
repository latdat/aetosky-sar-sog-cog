"""Forward and inverse projection with rational polynomial coefficients (RPC)."""
import numpy as np


def rpc_ground_to_image(rpc, lat, lon, h):
    """Return (row, col) in the raw TIFF grid for lat, lon (degrees) and ellipsoidal height h (m).

    rpc: dict with line/samp/lat/long/height offsets and scales and four lists of 20 coefficients.
    lat and lon may be scalars or NumPy arrays.
    """
    def poly(c, P, L, H):
        t = [1, L, P, H, L * P, L * H, P * H, L * L, P * P, H * H, P * L * H, L * L * L, L * P * P, L * H * H,
             L * L * P, P * P * P, P * H * H, L * L * H, P * P * H, H * H * H]
        return sum(a * b for a, b in zip(c, t))
    P = (lat - rpc["lat_off"]) / rpc["lat_scale"]
    L = (lon - rpc["long_off"]) / rpc["long_scale"]
    H = (h - rpc["height_off"]) / rpc["height_scale"]
    line = poly(rpc["line_num_coeff"], P, L, H) / poly(rpc["line_den_coeff"], P, L, H) * rpc["line_scale"] + rpc["line_off"]
    samp = poly(rpc["samp_num_coeff"], P, L, H) / poly(rpc["samp_den_coeff"], P, L, H) * rpc["samp_scale"] + rpc["samp_off"]
    return line, samp


def rpc_image_to_ground(rpc, line, samp, h_m=0.0, tol_px=1e-6, max_iter=25):
    """Return (lat_deg, lon_deg) of image point (row=line, col=samp) at ellipsoidal height h_m, by Newton iteration.

    Raises RuntimeError if the iteration does not converge to 1e-3 px.
    """
    lat = float(rpc["lat_off"])
    lon = float(rpc["long_off"])
    target = np.array([float(line), float(samp)], dtype=np.float64)
    eps = 1e-6

    for _ in range(max_iter):
        l0, s0 = rpc_ground_to_image(rpc, lat, lon, h_m)
        res = np.array([l0, s0], dtype=np.float64) - target
        if np.max(np.abs(res)) <= tol_px:
            return lat, lon

        l_lat, s_lat = rpc_ground_to_image(rpc, lat + eps, lon, h_m)
        l_lon, s_lon = rpc_ground_to_image(rpc, lat, lon + eps, h_m)
        jac = np.array(
            [
                [(l_lat - l0) / eps, (l_lon - l0) / eps],
                [(s_lat - s0) / eps, (s_lon - s0) / eps],
            ],
            dtype=np.float64,
        )
        delta = np.linalg.solve(jac, -res)
        # Damping if initial guess far from center (> 0.2 deg step)
        step_norm = max(abs(delta[0]), abs(delta[1]))
        scale = min(1.0, 0.2 / step_norm) if step_norm > 0 else 1.0
        lat += scale * float(delta[0])
        lon += scale * float(delta[1])

    l0, s0 = rpc_ground_to_image(rpc, lat, lon, h_m)
    err = max(abs(l0 - target[0]), abs(s0 - target[1]))
    if err > 1e-3:
        raise RuntimeError(f"RPC inverse failed to converge for ({line}, {samp}): residual {err:.4e} px")
    return lat, lon
