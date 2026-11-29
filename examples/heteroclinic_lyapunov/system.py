"""
system.py

Earth-Moon CR3BP constants and the design choices of the L1 -> L2 Lyapunov heteroclinic connection example.

Units: the CR3BP is non-dimensional (length LSTAR_KM, time TSTAR_S). Results are reported in km, m/s, and days.
"""

from pathlib import Path

from astro_tools.astro import CelestialObject, characteristicQuantities, jacobi, lagrangePoints
from astro_tools.models.cr3bp import CR3BP

# ---------------------------------------------------------------- Earth-Moon CR3BP
_EARTH, _MOON = CelestialObject("Earth"), CelestialObject("Moon")
_CQ = characteristicQuantities(_EARTH, _MOON)
MU = _CQ["mu"]
LSTAR_KM = float(_CQ["lstar"])  # Earth-Moon distance (km)
TSTAR_S = float(_CQ["tstar"])  # time unit (s), 1 / mean motion
VSTAR_MS = LSTAR_KM / TSTAR_S * 1.0e3  # velocity unit (m/s)
DAY = 86400.0 / TSTAR_S  # one day in non-dimensional time
R_MOON_KM = float(_MOON.equatorial_radius())

ODE = CR3BP(MU, LSTAR_KM, TSTAR_S)
X_L1, X_L2 = lagrangePoints(MU)[0:2, 0]
X_MOON = 1.0 - MU
C_L1 = jacobi([X_L1, 0, 0, 0, 0, 0], MU)
C_L2 = jacobi([X_L2, 0, 0, 0, 0, 0], MU)

# ---------------------------------------------------------------- design choices
JACOBI = 3.14  # energy of both orbits; both necks are open below C_L2 = 3.1722
STEP_OFF_KM = 50.0  # manifold step-off distance from each orbit
N_PHASES = 400  # step-off points per orbit for the section cuts
T_MAX = 8.0  # propagation limit to the section (non-dimensional, ~35 d)
SECTION_X = X_MOON  # Poincare section x = 1 - mu (through the Moon), lower half y < 0
SWEEP_JACOBI = (3.17, 3.16, 3.15, 3.14, 3.13, 3.12)  # energy sweep of the first section cuts
STEP_STUDY_KM = (50.0, 20.0, 10.0, 5.0, 2.0, 1.0)  # step-off distances for the convergence study
FAMILY_JACOBI_MIN = 3.10  # Lyapunov families are drawn down to this energy

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "output" / "heteroclinic_lyapunov"
