"""5th-degree ECEF orbit polynomial with zero-Doppler solver."""
from datetime import datetime, timezone
import numpy as np


def parse_utc(ts_str):
    """Parse ISO-8601 UTC timestamp string to timezone-aware UTC datetime."""
    s = str(ts_str).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class OrbitExtrapolationError(ValueError):
    """Raised when querying orbit polynomial outside +/- 0.5 s of state vector span."""


class _OrbitBase:
    """Shared time parsing, span checks, and Newton zero-Doppler solver for ECEF orbit models."""

    MAX_EXTRAP_S = 0.5

    def to_offset_seconds(self, t):
        """Convert ISO string, datetime, or float seconds relative to epoch_dt to float seconds."""
        if isinstance(t, (int, float, np.floating)):
            return float(t)
        if isinstance(t, datetime):
            return (t.astimezone(timezone.utc) - self.epoch_dt).total_seconds()
        if isinstance(t, str):
            return (parse_utc(t) - self.epoch_dt).total_seconds()
        return np.asarray(t, dtype=np.float64)

    def in_bounds(self, t_offset_s, margin=MAX_EXTRAP_S):
        """Check whether scalar time offset (s) lies within [t_min - margin, t_max + margin]."""
        val = float(t_offset_s)
        return (self.t_min - margin) <= val <= (self.t_max + margin)

    def zero_doppler_time(self, P_ecef, t_init_s=0.0):
        """Return the offset (s) at which the target is exactly abeam, which is not the aperture centre under squint. Raises OrbitExtrapolationError if outside span."""
        tau = float(t_init_s)
        for _ in range(15):
            S, S_dot, S_ddot = self.eval(tau, allow_extrap=False)
            diff = S - P_ecef
            f = float(np.dot(S_dot, diff))
            df = float(np.dot(S_ddot, diff) + np.dot(S_dot, S_dot))
            step = f / df
            tau_next = tau - step
            if not self.in_bounds(tau_next):
                raise OrbitExtrapolationError(
                    f"Zero-Doppler time {tau_next:.4f}s falls outside orbit state bounds [{self.t_min:.4f}, {self.t_max:.4f}]"
                )
            tau = tau_next
            if abs(step) < 1e-8:
                break
        return tau


class OrbitPoly(_OrbitBase):
    """5th-degree ECEF orbit polynomial. Time 0 is epoch_dt; eval(t) returns position, velocity, acceleration (m, s)."""

    def __init__(self, epoch_dt, t_s, pos_coefs, vel_coefs, acc_coefs, max_pos_err, max_vel_err):
        self.epoch_dt = epoch_dt
        self.t_min = float(np.min(t_s))
        self.t_max = float(np.max(t_s))
        self.pos_coefs = pos_coefs
        self.vel_coefs = vel_coefs
        self.acc_coefs = acc_coefs
        self.max_pos_err = float(max_pos_err)
        self.max_vel_err = float(max_vel_err)

    @classmethod
    def from_iceye_states(cls, states, epoch_iso, max_pos_tol=0.01, max_vel_tol=0.01):
        """Fit degree-5 polynomials to ICEYE orbit_states and validate pos/vel residuals."""
        if not states or len(states) < 6:
            raise ValueError(f"Need >= 6 orbit states, got {len(states) if states else 0}")
        epoch_dt = parse_utc(epoch_iso)
        parsed = sorted(states, key=lambda s: parse_utc(s["time"]))
        t_s = np.array([(parse_utc(s["time"]) - epoch_dt).total_seconds() for s in parsed], dtype=np.float64)
        pos = np.array([s["position"] for s in parsed], dtype=np.float64)
        vel = np.array([s["velocity"] for s in parsed], dtype=np.float64)

        pos_coefs = [np.polyfit(t_s, pos[:, k], 5) for k in range(3)]
        vel_coefs = [np.polyder(c, 1) for c in pos_coefs]
        acc_coefs = [np.polyder(c, 2) for c in pos_coefs]

        max_pos_err = max(float(np.max(np.abs(np.polyval(pos_coefs[k], t_s) - pos[:, k]))) for k in range(3))
        max_vel_err = max(float(np.max(np.abs(np.polyval(vel_coefs[k], t_s) - vel[:, k]))) for k in range(3))
        if max_pos_err > max_pos_tol or max_vel_err > max_vel_tol:
            raise ValueError(
                f"Orbit fit residual exceeded tolerance: pos={max_pos_err:.5f} m (tol {max_pos_tol}), "
                f"vel={max_vel_err:.5f} m/s (tol {max_vel_tol})"
            )
        return cls(epoch_dt, t_s, pos_coefs, vel_coefs, acc_coefs, max_pos_err, max_vel_err)

    def eval(self, t, allow_extrap=False):
        """Evaluate (S, S_dot, S_ddot) at scalar time t (seconds from epoch_dt or ISO string)."""
        tau = self.to_offset_seconds(t)
        if not allow_extrap and not self.in_bounds(tau):
            raise OrbitExtrapolationError(
                f"Time {tau:.4f}s outside orbit state bounds [{self.t_min:.4f}, {self.t_max:.4f}] +/- {self.MAX_EXTRAP_S}s"
            )
        S = np.array([np.polyval(self.pos_coefs[k], tau) for k in range(3)], dtype=np.float64)
        S_dot = np.array([np.polyval(self.vel_coefs[k], tau) for k in range(3)], dtype=np.float64)
        S_ddot = np.array([np.polyval(self.acc_coefs[k], tau) for k in range(3)], dtype=np.float64)
        return S, S_dot, S_ddot

    def eval_positions(self, t_arr):
        """Vectorized ECEF positions (N, 3) at 1D float offsets t_arr (seconds)."""
        tau = np.asarray(t_arr, dtype=np.float64)
        return np.column_stack([np.polyval(self.pos_coefs[k], tau) for k in range(3)])
