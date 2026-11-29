"""
mission.py

Constants and mission requirements shared by every fidelity level of the lunar free return example.

All models use the same SI constants (ASSET's DE440-consistent values) so that differences in delta-V between
levels reflect dynamics, not bookkeeping.

Functions
---------
flightOutcome : lunar closest approach, impacts, and entry flight path angle of an uncorrected flight
"""

from pathlib import Path

import asset_asrl.Astro.Constants as c
import numpy as np

# ---------------------------------------------------------------- constants (SI: m, s)
MU_EARTH = c.MuEarth
MU_MOON = c.MuMoon
MU_SUN = c.MuSun
R_EARTH = c.RadiusEarth
R_MOON = c.RadiusMoon
LD = c.LD  # mean Earth-Moon distance, also the CR3BP length unit
DAY = c.day

# CR3BP / patched conic Earth-Moon system (circular Moon orbit at LD)
MU_CR3BP = MU_MOON / (MU_EARTH + MU_MOON)
N_MOON = np.sqrt((MU_EARTH + MU_MOON) / LD**3)  # Moon mean motion (rad/s)
TSTAR_CR3BP = 1.0 / N_MOON
VSTAR_CR3BP = LD * N_MOON

# ---------------------------------------------------------------- mission requirements
H_LEO = 185.0e3  # circular parking orbit altitude (m), Apollo-like 100 nmi
H_PERILUNE = 250.0e3  # lunar flyby periapsis altitude (m)
H_ENTRY = 121.92e3  # Earth entry interface altitude (m), 400,000 ft
FPA_ENTRY = np.radians(-6.5)  # inertial flight path angle at entry interface (rad), mid-corridor
INC_LEO_KSC = np.radians(28.5)  # parking orbit inclination for a due-east launch from Kennedy Space Center

R_LEO = R_EARTH + H_LEO
R_PERILUNE = R_MOON + H_PERILUNE
R_ENTRY = R_EARTH + H_ENTRY
V_LEO = np.sqrt(MU_EARTH / R_LEO)  # parking orbit circular speed

# Epoch of the ephemeris solution: TLI is fixed at this UTC epoch (converted to TDB in the ephemeris stage)
TLI_EPOCH_UTC = "2027-09-11T00:00:00"

# ---------------------------------------------------------------- paths
EXAMPLE_DIR = Path(__file__).parent
OUTPUT_DIR = EXAMPLE_DIR.parent / "output" / "lunar_free_return"
KERNEL_DIR = EXAMPLE_DIR.parent / "data" / "kernels"


def flightOutcome(t, r_earth, v_earth, r_moon_rel):
    """
    Outcome of an uncorrected flight: lunar closest approach, impacts, and the entry-interface flight path angle

    Parameters
    ----------
    t : np.ndarray
        Times (s), shape (n,)
    r_earth, v_earth : np.ndarray
        Earth-relative inertial position (m) and velocity (m/s), shape (n, 3)
    r_moon_rel : np.ndarray
        Moon-relative position (m), shape (n, 3)

    Returns
    -------
    outcome : dict
        "n" (number of points before any impact), "impact" ("Moon", "Earth", or None), "perilune_alt" (m, closest lunar
        approach before any impact), "entry_fpa" (rad at the first entry-interface crossing after the lunar closest
        approach, or None), "return_perigee_alt" (m, minimum geocentric altitude after the closest approach)
    """
    d_moon = np.linalg.norm(r_moon_rel, axis=1)
    d_earth = np.linalg.norm(r_earth, axis=1)
    n = len(t)
    impact = None
    hit_moon = np.nonzero(d_moon < R_MOON)[0]
    if hit_moon.size:
        n, impact = int(hit_moon[0]) + 1, "Moon"
    i_cpa = int(np.argmin(d_moon[:n]))
    hit_earth = np.nonzero(d_earth[i_cpa:n] < R_EARTH)[0]
    if hit_earth.size:
        n, impact = i_cpa + int(hit_earth[0]) + 1, "Earth"
    entry_fpa = None
    cross = np.nonzero((d_earth[i_cpa : n - 1] >= R_ENTRY) & (d_earth[i_cpa + 1 : n] < R_ENTRY))[0]
    if cross.size:
        k = i_cpa + int(cross[0]) + 1
        entry_fpa = np.arcsin(np.dot(r_earth[k], v_earth[k]) / (d_earth[k] * np.linalg.norm(v_earth[k])))
    return {
        "n": n,
        "impact": impact,
        "perilune_alt": d_moon[:n].min() - R_MOON,
        "entry_fpa": entry_fpa,
        "return_perigee_alt": d_earth[i_cpa:n].min() - R_EARTH,
    }
