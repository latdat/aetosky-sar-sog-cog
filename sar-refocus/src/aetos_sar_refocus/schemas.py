"""Input and output schemas of refocus_chip. Units are SI; vectors are Earth-centred, Earth-fixed (ECEF)."""
from dataclasses import dataclass
from typing import Any
import numpy as np

@dataclass
class RadarParams:
    """Sampling, radar, satellite state and target position.

    The satellite state is taken at the centre of the synthetic aperture, not at the zero-Doppler time.
    a_skew and rho_nom are metadata only: refocus_chip does not read them.
    """
    d_tau: float                      # range sample interval, two-way time, s (2 * range spacing / c)
    d_eta: float                      # azimuth sample interval, s
    f_c: float                        # carrier frequency, Hz
    B_r: float                        # range (pulse) bandwidth, Hz
    T_ap: float                       # full synthetic aperture time, s
    satellite_position_ecef: Any      # m
    satellite_velocity_ecef: Any      # m/s
    satellite_acceleration_ecef: Any  # m/s^2
    target_lat_deg: float
    target_lon_deg: float
    target_height_m: float            # above the WGS84 ellipsoid
    f_dc0: float | None = None        # Doppler centroid of the normalised chip, Hz; None = estimate it
    a_skew: float | None = None       # slope of the Doppler centroid against range frequency; not read
    a_skew_deramp: float | None = None  # slope to remove; None = RefocusConfig.a_skew_deramp
    o_r: int = 1                      # +1: rows grow away from the satellite, -1: towards it
    o_a: int = 1                      # +1: columns grow in the flight direction, -1: against it
    sigma_conj: int = 1               # -1 if the product stores the complex conjugate; the wrong sign flips v_curv
    rho_nom: float | None = None      # nominal fraction of the azimuth band that is occupied; not read

    def __post_init__(self):
        self.satellite_position_ecef = np.asarray(self.satellite_position_ecef, dtype=np.float64)
        self.satellite_velocity_ecef = np.asarray(self.satellite_velocity_ecef, dtype=np.float64)
        self.satellite_acceleration_ecef = np.asarray(self.satellite_acceleration_ecef, dtype=np.float64)
        for name in ("satellite_position_ecef", "satellite_velocity_ecef", "satellite_acceleration_ecef"):
            value = getattr(self, name)
            if value.shape != (3,):
                raise ValueError(f"{name} must have shape (3,)")
        for name in ("o_r", "o_a", "sigma_conj"):
            if getattr(self, name) not in (-1, 1):
                raise ValueError(f"{name} must be 1 or -1")
        for name in ("d_tau", "d_eta", "f_c", "B_r", "T_ap"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")

@dataclass
class RefocusConfig:
    """Default search settings. The reference results in the README were made with these values."""
    T_win_primary_s: float = 6.0   # azimuth window of the main run, s
    v_min: float = -15.0           # search range, m/s
    v_max: float = 15.0
    v_step: float = 0.1            # grid step of the main run, m/s
    v_span_6s: float = 15.0        # speed used to size the ROI margin of the main run, m/s
    v_span_full: float = 3.0       # the same for the full-aperture run, m/s
    seg_dur_s: float = 5.6         # length of each of the three segments, s
    kaiser_beta: float = 2.5       # Kaiser window shape, all five runs
    a_skew_deramp: float = 0.0     # used when RadarParams.a_skew_deramp is None

@dataclass
class RefocusResult:
    """Results of the five runs. Velocities are m/s; roi and c_refocused are in the normalised chip."""
    v_az: float                    # same value as v_curv, not the v_az of the README formula
    v_coarse: float                # best grid value of the main run
    clear: bool                    # True if the entropy curve of the main run has one distinct minimum
    clear_info: dict[str, Any]
    v_full: float                  # v_curv from the full aperture
    seg_vals: list[float]          # v_curv from the three segments
    seg_spread: float              # max(seg_vals) - min(seg_vals)
    H_best: float                  # Shannon entropy at the minimum, nats; depends on the ROI size
    roi: tuple[int, int, int, int]  # region of interest where the entropy is measured
    geometry: dict[str, Any]       # see the README
    c_refocused: np.ndarray | None  # complex image refocused at v_curv
    v_curv: float | None = None    # the main result, m/s
