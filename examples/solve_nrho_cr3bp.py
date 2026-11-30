"""
solve_nrho_cr3bp.py

Solve and save the 9:2 and 4:1 L2 southern NRHOs in the Earth-Moon CR3BP

Initial conditions from pages 245-246 of Dr. Emily Spreen's PhD dissertation:
TRAJECTORY DESIGN AND TARGETING FOR APPLICATIONS TO THE EXPLORATION PROGRAM IN CISLUNAR SPACE

Each orbit is solved as the half orbit from apolune to perilune, with perpendicular crossings of the x-z plane at both
ends (y = vx = vz = 0) and the apolune x fixed to the published value, so the solution is unique (an NRHO family is
one-parameter: without fixing x, or the period, the solve has a free direction). The full orbit is the high-accuracy
integration of the solved apolune state over two half periods, and the closure error after one period checks that it
is periodic.

The published Jacobi constant and non-dimensional period are compared directly. The published periods in days use the
dissertation's own time unit, which differs from this script's (from astro.characteristicQuantities) by about 0.5%, so
the periods in days differ by that much even though the orbits agree.
"""

from pathlib import Path

import numpy as np
from prettytable import PrettyTable

from astro_tools.astro import CelestialObject, characteristicQuantities, jacobi
from astro_tools.cr3bp_utils.solve_periodic_orbit import solvePeriodic
from astro_tools.cr3bp_utils.stm import monodromyStability
from astro_tools.models.cr3bp import CR3BP
from astro_tools.utils.asset import highAccuracyIntegrator
from astro_tools.utils.pickle_io import writeDataToPkl

SYNODIC_MONTH_DAYS = 29.530589

########### Define CR3BP ODE ###########
earth = CelestialObject("Earth")
moon = CelestialObject("Moon")
characteristic_quantities = characteristicQuantities(earth, moon)
mu, lstar, tstar = (
    characteristic_quantities["mu"],
    characteristic_quantities["lstar"],
    characteristic_quantities["tstar"],
)

ode = CR3BP(mu, lstar, tstar)
day = 86400.0 / tstar  # one day in non-dimensional time

########### Published orbits (Spreen dissertation) ###########
# apolune x, z, vy (non-dimensional), period (non-dimensional and days), Jacobi constant, synodic resonance
ORBITS = {
    "9:2 L2 Southern NRHO": {
        "x0": 1.02134,
        "z0": -0.18162,
        "vy0": -0.10176,
        "period": 1.50206,
        "period_days": 6.5556,
        "jacobi": 3.04719,
        "revs_per_synodic_month": 9.0 / 2.0,
        "file": "traj_92_L2s_NRHO_CR3BP.pkl",
    },
    "4:1 L2 Southern NRHO": {
        "x0": 1.03545,
        "z0": -0.19003,
        "vy0": -0.13071,
        "period": 1.68981,
        "period_days": 7.375,
        "jacobi": 3.03476,
        "revs_per_synodic_month": 4.0,
        "file": "traj_41_L2s_NRHO_CR3BP.pkl",
    },
}


def solveNrho(pub, tries=3):
    """
    Solve the half orbit from apolune (x fixed to the published value) to the perpendicular crossing at perilune

    PSIOPT is multithreaded and, rarely, an identical solve fails to converge, so a failed solve is retried.

    Returns
    -------
    apolune : np.ndarray
        Apolune state [x, y, z, vx, vy, vz, t] (t = 0)
    period : float
        Non-dimensional period (twice the solved half period)
    flag : asset_asrl.Solvers.ConvergenceFlags
        Convergence flag of the last solve
    """
    guess = np.array([pub["x0"], 0.0, pub["z0"], 0.0, pub["vy0"], 0.0, 0.0])
    for _ in range(tries):
        half, flag = solvePeriodic(
            guess,
            0.5 * pub["period"],
            ode,
            print_level=3,
            fix_init=[0, 1, 3, 5, 6],  # x = published, y = vx = vz = 0, t = 0
            init_values=[pub["x0"], 0.0, 0.0, 0.0, 0.0],
            fix_end=[1, 3, 5],  # perpendicular crossing at perilune
        )
        if str(flag).endswith("CONVERGED"):
            break
    return np.array(half[0]), 2.0 * half[-1][-1], flag


########### Solve, Validate, and Save Each Orbit ###########
integrator = highAccuracyIntegrator(ode)
output_dir = Path(__file__).parent / "data" / "Orbits"
output_dir.mkdir(parents=True, exist_ok=True)

table = PrettyTable()
table.field_names = [
    "Orbit",
    "Closure",
    "JC",
    "JC (Spreen)",
    "Period [nd]",
    "Period [nd] (Spreen)",
    "Period [d]",
    "Period [d] (Spreen)",
    "Revs / synodic month",
    "Stability index",
]
for name, pub in ORBITS.items():
    apolune, period, flag = solveNrho(pub)
    end, monodromy = integrator.integrate_stm(apolune, period)
    closure = np.max(np.abs(np.asarray(end)[0:6] - apolune[0:6]))
    stability = monodromyStability(np.asarray(monodromy)[0:6, 0:6], period)
    period_days = period / day
    if not str(flag).endswith("CONVERGED"):
        print(f"WARNING: {name} did not converge ({flag})")
    table.add_row([
        name.replace(" L2 Southern NRHO", ""),
        f"{closure:.1e}",
        f"{jacobi(apolune, ode.mu):.6f}",
        f"{pub['jacobi']:.5f}",
        f"{period:.6f}",
        f"{pub['period']:.5f}",
        f"{period_days:.4f}",
        f"{pub['period_days']:.4f}",
        f"{SYNODIC_MONTH_DAYS / period_days:.3f} ({pub['revs_per_synodic_month']:g})",
        f"{stability['stability_index']:.4f}",
    ])  # fmt: skip

    # full orbit (one period, apolune to apolune) from the high-accuracy integrator
    traj = [np.asarray(x) for x in integrator.integrate_dense(apolune, period, 1000)]
    writeDataToPkl(traj, output_dir / pub["file"])

print("L2 southern NRHOs (closure: largest state error after one period, non-dimensional; Spreen: dissertation values)")
print(table)
print(
    f"Time unit: {tstar / 86400.0:.5f} d here; the dissertation's periods imply "
    f"{ORBITS['9:2 L2 Southern NRHO']['period_days'] / ORBITS['9:2 L2 Southern NRHO']['period']:.5f} d, so compare "
    "the non-dimensional periods."
)
