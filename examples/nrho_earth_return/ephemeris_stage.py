"""
ephemeris_stage.py

Stage 3: Earth-centered J2000 ephemeris model (EphemerisNBody: DE440 Earth with the Moon, Sun, and planets as point
masses, with consistent direct and indirect terms).

Both routes to this model are taken:

1. Coordinate transformation: the EPPR solution is mapped exactly into Earth-centered J2000 states (EPPR.to_inertial,
   the inverse of the EPPR frame) and its two burns are flown uncorrected. With the same bodies in both models the
   physics is the same, so the misses at the perilune and the entry interface measure only the integration and table
   differences between the two models (meters to a kilometer).
2. Optimization in this frame: the same two-impulse problem (transfer.py) is solved here from the transformed
   solution, with the departure point the transformed NRHO state: a feasibility solve, then the least total delta-V.

The solution is then verified by integration at 1e-13 from its perilune state, backward to the departure and forward
to the entry interface.

Functions
---------
buildModel   : the Earth-centered J2000 model over the transfer window
transform    : EPPR solution as J2000 states (exact)
flyBurns     : the transformed burns flown uncorrected: perilune and entry interface misses
solve        : feasibility then least-delta-V solve in the J2000 model
verify       : integration check of a J2000 solution
"""

import numpy as np
from mission import BODIES, FPA_ENTRY, H_ENTRY, LD, MU_EARTH, R_EARTH, TABLE_MARGIN_DAYS
from transfer import solveTransfer, summarize

from astro_tools import two_body as tb
from astro_tools.models.ephemeris import EphemerisNBody
from astro_tools.utils.asset import highAccuracyIntegrator


def buildModel(jd_dep, tof_days):
    """Earth-centered J2000 EphemerisNBody (Moon plus BODIES) covering the transfer with TABLE_MARGIN_DAYS margin."""
    before, after = TABLE_MARGIN_DAYS
    return EphemerisNBody.from_spice(
        "EARTH", MU_EARTH, LD, jd_dep - before, jd_dep + tof_days + after, bodies=("MOON",) + BODIES
    )


def transform(ep, eppr, nb):
    """EPPR solution phases and departure state as Earth-centered J2000 states of the model nb (exact mapping)."""

    def conv(traj):
        r, v, jd = ep.to_inertial(np.atleast_2d(traj), "P1")
        return np.column_stack([r / nb.lstar, v / nb.vstar, nb.nd_time(jd)])

    return conv(eppr["traj1"]), conv(eppr["traj2"]), conv(eppr["x_nrho"])[0]


def flyBurns(nb, traj1, traj2):
    """
    Fly the departure and flyby burns of a solution uncorrected (each from its own burn)

    Returns
    -------
    miss : dict
        "perilune" (m, position miss of the departure arc at the perilune epoch), "entry" (m, position miss of the
        flyby arc at the entry epoch)
    """
    integ = highAccuracyIntegrator(nb, step=1.0e-5)
    x_p = np.asarray(integ.integrate(traj1[0], traj1[-1][6]))
    x_e = np.asarray(integ.integrate(traj2[0], traj2[-1][6]))
    return {
        "perilune": float(np.linalg.norm(x_p[0:3] - traj1[-1][0:3]) * nb.lstar),
        "entry": float(np.linalg.norm(x_e[0:3] - traj2[-1][0:3]) * nb.lstar),
    }


def solve(nb, guess1, guess2, x_nrho, verbose=False):
    """
    Solve the two-impulse return in the J2000 model from a (nearly feasible) guess: feasibility, then least delta-V

    Returns
    -------
    res : dict
        "traj1", "traj2", "x_nrho", "converged", "verification", plus the summarize fields
    """
    moon, earth = nb.physical_state_function("MOON"), nb.physical_state_function()
    t1, t2, ok1 = solveTransfer(nb, guess1, guess2, x_nrho, moon, earth, mode="solve", verbose=verbose)
    t1, t2, ok2 = solveTransfer(nb, t1, t2, x_nrho, moon, earth, mode="optimize", verbose=verbose)
    return {
        "traj1": t1,
        "traj2": t2,
        "x_nrho": x_nrho,
        "converged": ok1 and ok2,
        "verification": verify(nb, t1, t2),
        **summarize(nb, t1, t2, x_nrho, moon, earth),
    }


def verify(nb, traj1, traj2):
    """
    Integrate a J2000 solution at 1e-13 from its perilune state (before and after the flyby burn) backward to the
    departure and forward to the entry interface, and check the boundary conditions

    Returns
    -------
    check : dict
        "departure" (m, position error at the departure epoch), "h_entry_err" (m), "fpa_entry_err" (deg)
    """
    integ = highAccuracyIntegrator(nb, step=1.0e-5)
    x_dep = np.asarray(integ.integrate(np.asarray(traj1[-1]), traj1[0][6]))
    x_ei = np.asarray(integ.integrate(np.asarray(traj2[0]), traj2[-1][6]))
    r_ei, v_ei = x_ei[0:3] * nb.lstar, x_ei[3:6] * nb.vstar
    return {
        "departure": float(np.linalg.norm(x_dep[0:3] - traj1[0][0:3]) * nb.lstar),
        "h_entry_err": float(np.linalg.norm(r_ei) - R_EARTH - H_ENTRY),
        "fpa_entry_err": float(np.degrees(tb.flightPathAngle(np.r_[r_ei, v_ei]) - FPA_ENTRY)),
    }
