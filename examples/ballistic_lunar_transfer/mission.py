"""
mission.py

Constants, models, and design choices shared by every fidelity level of the ballistic lunar transfer example.

All models use the same SI constants (ASSET's DE440-consistent values), so differences between levels reflect
dynamics, not bookkeeping. The Earth-Moon CR3BP and the BCR4BP share mu, lstar, and tstar; the Sun-Earth CR3BP of the
patched model has the Sun and the Earth only (the Moon lives in the Earth-Moon leg), so the parking orbit is about the
Earth alone in every model.

The Sun angle theta (from the Earth-Moon x-axis, as in the BCR4BP) relates the two CR3BP frames: the Sun-Earth x-axis
points from the Sun to the Earth, so at arrival (time 0) it is at theta + pi in the Earth-Moon frame.

Functions
---------
arrivalSpeed  : Moon-relative speed at the lunar arrival periapsis for a Moon-relative C3
departure     : departure (TLI) quantities from the Earth-relative inertial state at the departure perigee
emToSunEarth  : Earth-Moon CR3BP states to the Sun-Earth CR3BP frame, for a Sun angle at arrival
sunEarthToEm  : Sun-Earth CR3BP states to the Earth-Moon CR3BP frame, for a Sun angle at arrival
"""

from pathlib import Path

import asset_asrl.Astro.Constants as c
import numpy as np

from astro_tools import frames
from astro_tools import two_body as tb
from astro_tools.models.bcr4bp import BCR4BP
from astro_tools.models.cr3bp import CR3BP

# ---------------------------------------------------------------- constants (SI: m, s)
MU_EARTH, MU_MOON, MU_SUN = c.MuEarth, c.MuMoon, c.MuSun
R_EARTH, R_MOON = c.RadiusEarth, c.RadiusMoon
LD, AU, DAY = c.LD, c.AU, c.day

# ---------------------------------------------------------------- models
EM = CR3BP.from_gm(MU_EARTH, MU_MOON, LD)  # Earth-Moon CR3BP (Earth is P1)
SE = CR3BP.from_gm(MU_SUN, MU_EARTH, AU)  # Sun-Earth CR3BP (Earth is P2)
UNITS_EM = (EM.mu, EM.lstar, EM.tstar)
UNITS_SE = (SE.mu, SE.lstar, SE.tstar)
BCR = BCR4BP(MU_EARTH, MU_MOON, MU_SUN, LD, AU, 0.0, 1.0)  # state [x, y, z, vx, vy, vz, Sun angle, t]
DAY_EM = DAY / EM.tstar  # one day in Earth-Moon time units

# ---------------------------------------------------------------- mission requirements
H_LEO = 185.0e3  # circular parking orbit altitude (m)
H_LLO = 100.0e3  # lunar arrival periapsis altitude = target circular lunar orbit altitude (m)
R_LEO = R_EARTH + H_LEO
R_LLO = R_MOON + H_LLO
V_LEO = np.sqrt(MU_EARTH / R_LEO)
INC_LEO_KSC = np.radians(28.5)  # parking orbit inclination of a due-east launch from Kennedy Space Center

# ---------------------------------------------------------------- design choices
C3_BLT = 0.0  # Moon-relative C3 at the lunar periapsis (m^2/s^2): a parabolic arrival
PROGRADE_ARRIVAL = False  # retrograde lunar arrival (the sense with solutions at C3 = 0)
TOF_MIN_BLT, TOF_MAX_BLT = 40.0, 160.0  # BLT window (days); a direct transfer takes < 10 d
R_PERIGEE_SEARCH = 0.3 * LD  # only perigees inside this radius count as the departure
R_PATCH = 2.0 * LD  # patched model: switch from the Earth-Moon to the Sun-Earth CR3BP at this distance from Earth
V_INF_DIRECT = np.array([0.83, 0.85, 0.90, 1.00, 1.10, 1.20, 1.35]) * 1.0e3  # direct transfer arrival v-infinity sweep
V_INF_MIN_BRACKET = (800.0, 820.0)  # the direct family ends (its two branches merge) between these v-infinity (m/s)
TOF_MAX_DIRECT = 10.0  # days
ARRIVAL_AFTER_UTC = "2027-07-01T00:00:00"  # ephemeris: first arrival after this date with the BCR4BP Sun angle

# ---------------------------------------------------------------- paths
EXAMPLE_DIR = Path(__file__).parent
OUTPUT_DIR = EXAMPLE_DIR.parent / "output" / "ballistic_lunar_transfer"
KERNEL_DIR = EXAMPLE_DIR.parent / "data" / "kernels"


def arrivalSpeed(c3):
    """Moon-relative inertial speed (m/s) at the lunar arrival periapsis for a Moon-relative C3 (m^2/s^2)."""
    return np.sqrt(c3 + 2.0 * MU_MOON / R_LLO)


def departure(r, v):
    """
    Departure (TLI) quantities from the Earth-relative inertial state at the departure perigee

    Parameters
    ----------
    r, v : np.ndarray
        Earth-relative inertial position (m) and velocity (m/s)

    Returns
    -------
    dep : dict
        "alt" (m), "speed" (m/s), "dv_tli" (m/s, tangential burn from the circular parking orbit), "c3" (m^2/s^2,
        Earth-relative), and "h" (angular momentum vector)
    """
    speed = np.linalg.norm(v)
    return {
        "alt": np.linalg.norm(r) - R_EARTH,
        "speed": speed,
        "dv_tli": speed - V_LEO,
        "c3": 2.0 * tb.specificEnergy(np.r_[r, v], MU_EARTH),
        "h": np.cross(r, v),
    }


def emToSunEarth(states, theta):
    """Earth-Moon CR3BP states (time since arrival last, nd) to the Sun-Earth CR3BP frame, Earth the common origin."""
    states = np.atleast_2d(states)
    x, t = frames.cr3bpToCr3bp(states[:, 0:6], states[:, -1], UNITS_EM, UNITS_SE, "P1", "P2", theta0=theta + np.pi)
    return np.column_stack([x, t])


def sunEarthToEm(states, theta):
    """Sun-Earth CR3BP states (time since arrival last, nd) to the Earth-Moon CR3BP frame, Earth the common origin."""
    states = np.atleast_2d(states)
    x, t = frames.cr3bpToCr3bp(states[:, 0:6], states[:, -1], UNITS_SE, UNITS_EM, "P2", "P1", theta0=-(theta + np.pi))
    return np.column_stack([x, t])
