"""
system.py

Constants and design choices of the halo families and bifurcations example.

The Earth-Moon CR3BP uses the units of the bundled periodic orbit table (astro.periodicOrbitDf, D. Grebow's Earth-Moon
families), so its orbits can be checked against the table directly: mu = 0.0121505856, lstar = 385,692.5 km,
tstar = 4.3644 d. These are also the units of E. Zimovan-Spreen's NRHO data (solve_nrho_cr3bp.py), so the published
9:2 and 4:1 NRHOs are located on the computed L2 halo family by their non-dimensional periods.
"""

from pathlib import Path

import numpy as np

from astro_tools.astro import lagrangePoints, periodicOrbitDf
from astro_tools.models.cr3bp import CR3BP

# ---------------------------------------------------------------- system (the bundled table's units)
TABLE = periodicOrbitDf()
MU = float(TABLE["mu"].iloc[0])
LSTAR_KM = float(TABLE["lStar_km"].iloc[0])
TSTAR_DAYS = float(TABLE["tStar_days"].iloc[0])
EM = CR3BP(MU, LSTAR_KM * 1.0e3, TSTAR_DAYS * 86400.0)
X_L1, X_L2 = lagrangePoints(MU)[0][0], lagrangePoints(MU)[1][0]
MOON = np.array([1.0 - MU, 0.0, 0.0])
R_MOON_KM = 1737.4

# ---------------------------------------------------------------- continuation
PLANAR = {"free": (0, 4), "targets": (1, 3)}  # Lyapunov orbits: x0, vy0 (and T / 2) free; y = vx = 0 at T / 2
SPATIAL = {"free": (0, 2, 4), "targets": (1, 3, 5)}  # halo orbits: x0, z0, vy0 (and T / 2) free; y = vx = vz = 0
AMPLITUDE0 = 1.0e-3  # first (linear) Lyapunov orbit's offset from the Lagrange point
JACOBI_STOP_LYAPUNOV = 2.88  # past both out-of-plane bifurcations and the table's Lyapunov members
STEP_MAX = 5.0e-3  # largest pseudo-arclength step (smooth stability curves)
STEP_OFF_Z = -5.0e-3  # z0 of the first halo orbit after the branch switch (negative: the southern branch)
RP_STOP_KM = 1800.0  # stop a halo family when its closest lunar approach falls below this radius (lunar radius 1737 km)
BROUCKE_KS = (1, 2, 3, 4)  # bifurcation types searched along the halo families

# published NRHOs (Zimovan-Spreen dissertation, same units): non-dimensional period and Jacobi constant
NRHOS = {"9:2 NRHO": (1.50206, 3.04719), "4:1 NRHO": (1.68981, 3.03476)}

# ---------------------------------------------------------------- paths
EXAMPLE_DIR = Path(__file__).parent
OUTPUT_DIR = EXAMPLE_DIR.parent / "output" / "halo_families"
