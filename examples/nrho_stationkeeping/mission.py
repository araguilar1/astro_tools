"""
mission.py

Constants, models, and design choices of the NRHO station-keeping example.

The 9:2 L2 southern NRHO (Gateway's orbit) completes 9 revolutions every 2 synodic months, which keeps it phased with
the Sun (it was chosen to avoid long Earth eclipses). The orbit maintenance policy and error models follow the Gateway
x-axis crossing control (XACC) study of Davis, Khoury, Howell, and Sweeney, "Phase Control and Eclipse Avoidance in
Near Rectilinear Halo Orbits" (2020, NASA NTRS 20200000733): one maneuver at every apolune that targets the
Earth-Moon rotating x-velocity at the perilune 6.5 revolutions downstream, waived below 3 cm/s, with the error levels
below (all 3-sigma, applied as zero-mean Gaussian per axis with sigma = value / 3). Their mean annual cost is
0.9 m/s (1.0 m/s when the perilune passage time is also controlled). Their truth model also has lunar gravity
harmonics and solar radiation pressure (with 3-sigma errors of 30% in area and 15% in reflectivity), which this
example omits: here the truth model is the baseline's own model, so the cost comes from the navigation, execution, and
desaturation errors alone.

Functions
---------
sigmas : 1-sigma error levels of a station-keeping scenario
"""

from pathlib import Path

import asset_asrl.Astro.Constants as c
import numpy as np

from astro_tools.models.cr3bp import CR3BP

# ---------------------------------------------------------------- constants (SI: m, s)
MU_EARTH, MU_MOON = c.MuEarth, c.MuMoon
R_MOON, LD, DAY = c.RadiusMoon, c.LD, c.day
EM = CR3BP.from_gm(MU_EARTH, MU_MOON, LD)  # Earth-Moon CR3BP (Earth is P1)
VSTAR_EM = EM.lstar / EM.tstar  # Earth-Moon CR3BP velocity unit (m/s)
SYNODIC_MONTH = 29.530589 * DAY

# ---------------------------------------------------------------- orbit
PERIOD_92 = 2.0 * SYNODIC_MONTH / 9.0  # 9:2 synodic resonance (s)
# 9:2 L2 southern NRHO apolune guess, Zimovan-Spreen (2021) dissertation pp. 245-246 (as in solve_nrho_cr3bp.py)
APOLUNE_GUESS_92 = np.array([1.02134, 0.0, -0.18162, 0.0, -0.10176, 0.0, 0.0])
# published values for comparison: CR3BP 9:2 (Zimovan-Spreen) and the 15-year Gateway baseline NRHO (Davis et al. 2020:
# perilune radius 3,195 to 3,557 km, mean 3,366 km; apolune radius 70,000 to 72,000 km)
SPREEN_JACOBI, SPREEN_PERIOD_DAYS = 3.04719, 6.5556
GATEWAY_RP_KM = (3195.0, 3557.0)
GATEWAY_RA_KM = (70000.0, 72000.0)

# ---------------------------------------------------------------- ephemeris baseline
EPOCH_UTC = "2027-01-01T00:00:00"  # the baseline starts at an apolune at this epoch
BODIES = ("EARTH", "SUN")  # Moon-centered J2000 model, Earth and Sun point masses (DE440)
N_REV_BASELINE = 70  # covers a year of station keeping plus the targeting horizon
NODES_PER_REV = 3  # patch points at apolune and a third of a period either side (none at the sensitive perilune)
TABLE_POINTS_PER_DAY = 60  # ephemeris table density of the perturbing bodies

# ---------------------------------------------------------------- orbit maintenance (Davis et al. 2020)
N_REV_SK = 56  # maneuver opportunities (apolunes 1 to 56, about one year)
TARGET_REVS = 6  # target the perilune 6.5 revolutions after the apolune maneuver (fewer if the targeter fails)
VX_TOL = 0.45  # targeting tolerance on the perilune rotating x-velocity (m/s)
DV_MIN = 0.03  # maneuvers smaller than this are waived (m/s)
NAV_R_3S, NAV_V_3S = 1.0e3, 0.01  # navigation error at each maneuver: position (m), velocity (m/s)
EXEC_PROP_3S, EXEC_FIXED_3S, EXEC_POINT_3S = 0.015, 1.42e-3, np.radians(1.0)  # execution: fraction, m/s, rad
DESAT_3S = 0.01  # translational delta-V of each momentum wheel desaturation (m/s)
DESAT_PERILUNE_HOURS = (-1.0, 0.0, 1.0)  # three desaturations around each perilune, plus one before each maneuver
N_TRIALS = 100
RNG_SEED = 2027
PUBLISHED_ANNUAL_DV = 0.9  # Davis et al. 2020, mean annual cost of the same policy and errors (m/s)

# scenario name -> error sources switched on
SCENARIOS = {
    "no errors": (),
    "navigation + execution": ("navigation", "execution"),
    "navigation + execution + desaturations": ("navigation", "execution", "desaturation"),
}
HEADLINE = "navigation + execution + desaturations"

# ---------------------------------------------------------------- paths
EXAMPLE_DIR = Path(__file__).parent
OUTPUT_DIR = EXAMPLE_DIR.parent / "output" / "nrho_stationkeeping"
KERNEL_DIR = EXAMPLE_DIR.parent / "data" / "kernels"


def sigmas(scenario):
    """1-sigma error levels (SI) of a scenario: nav_r, nav_v, exec_prop, exec_fixed, exec_point, desat."""
    on = SCENARIOS[scenario]
    nav = "navigation" in on
    exe = "execution" in on
    return {
        "nav_r": NAV_R_3S / 3.0 if nav else 0.0,
        "nav_v": NAV_V_3S / 3.0 if nav else 0.0,
        "exec_prop": EXEC_PROP_3S / 3.0 if exe else 0.0,
        "exec_fixed": EXEC_FIXED_3S / 3.0 if exe else 0.0,
        "exec_point": EXEC_POINT_3S / 3.0 if exe else 0.0,
        "desat": DESAT_3S / 3.0 if "desaturation" in on else 0.0,
    }
