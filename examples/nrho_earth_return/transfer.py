"""
transfer.py

The two-impulse NRHO to Earth return as one optimal control problem, written once for any model.

Two phases: departure to perilune, and perilune to entry interface. Boundary conditions:

- Departure: position and epoch fixed at the NRHO state (the velocity jump from the NRHO velocity is the departure
  burn).
- Perilune: phase 1 ends at a periapsis about the Moon (radial velocity zero) with an altitude inside H_PERILUNE;
  position and epoch are continuous into phase 2 and the velocity jump is the flyby burn.
- Entry interface: altitude H_ENTRY and inertial flight path angle FPA_ENTRY.

The objective is the total delta-V. Each model supplies its physical states relative to the Moon and the Earth as
ASSET functions of the phase state (CR3BP, EPPR, and EphemerisNBody all have physical_state_function) and, for the
EPPR, the physical impulse per unit jump of the frame velocity (EPPR.impulse_scale_function); the boundary conditions
are the package's model-agnostic builders composed with those functions.

Functions
---------
solveTransfer : PSIOPT solve (feasibility, optimization, or both) of the two-phase problem
summarize     : delta-V, perilune and entry quantities, and epochs of a solution
"""

import asset_asrl as ast
import numpy as np
from mission import DAY, FPA_ENTRY, H_PERILUNE, MU_MOON, N_THREADS, R_EARTH, R_ENTRY, R_MOON

from astro_tools import two_body as tb
from astro_tools.cr3bp_utils.constraints import apseCon, flightPathAngleCon, radiusCon

vf = ast.VectorFunctions
oc = ast.OptimalControl
Args = vf.Arguments


def _scale(scale, t):
    """Impulse scale at model time t (1 when the model has none)."""
    return 1.0 if scale is None else float(np.asarray(scale.compute(np.array([t]))).ravel()[0])


def solveTransfer(ode, guess1, guess2, x_nrho, moon, earth, scale=None, mode="optimize", nsegs=200, verbose=False):
    """
    Solve the two-impulse return in a model

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        Model (state [r, v, t])
    guess1, guess2 : array_like
        Phase guesses (departure to perilune, perilune to entry), model units
    x_nrho : array_like
        Departure state on the NRHO before the burn (7)
    moon, earth : asset_asrl.VectorFunctions.VectorFunction
        Physical state relative to the Moon and the Earth as functions of the phase state (7 -> 6)
    scale : asset_asrl.VectorFunctions.ScalarFunction, optional
        Physical impulse per unit velocity jump as a function of [t] (EPPR); default 1
    mode : str
        "solve" (nearest feasible point), "optimize" (least delta-V from a feasible guess), or "solve_optimize"
    nsegs : int
        Initial collocation segments per phase (adaptive mesh)
    verbose : bool
        Print PSIOPT output

    Returns
    -------
    traj1, traj2 : np.ndarray
        Solved phases
    converged : bool
    """
    x_nrho = np.asarray(x_nrho, dtype=float)
    lstar, tstar = ode.lstar, ode.tstar
    day = DAY / tstar
    r_lo, r_hi = (R_MOON + H_PERILUNE[0]) / lstar, (R_MOON + H_PERILUNE[1]) / lstar
    ph1 = ode.phase("LGL5", list(guess1), nsegs)
    ph2 = ode.phase("LGL5", list(guess2), nsegs)
    for ph in (ph1, ph2):
        ph.setAdaptiveMesh(True)
        ph.setMeshTol(1.0e-9)
        ph.setMaxMeshIters(8)

    ph1.addBoundaryValue("Front", [0, 1, 2, 6], list(x_nrho[[0, 1, 2, 6]]))
    ph1.addStateObjective("Front", (Args(3) - x_nrho[3:6]).norm() * _scale(scale, x_nrho[6]), [3, 4, 5])
    r_moon = radiusCon(0.0).eval(moon.head3())
    ph1.addInequalCon("Back", vf.stack([r_moon - r_hi, r_lo - r_moon]), range(0, 7))
    ph1.addEqualCon("Back", apseCon().eval(moon), range(0, 7))
    ph2.addEqualCon("Back", radiusCon(R_ENTRY / lstar).eval(earth.head3()), range(0, 7))
    ph2.addEqualCon("Back", flightPathAngleCon(FPA_ENTRY).eval(earth), range(0, 7))
    # keep the epochs near the guess (an unbounded step can jump to another family)
    t1, t2 = guess1[-1][6], guess2[-1][6]
    ph1.addLUVarBound("Back", 6, t1 - 3.0 * day, t1 + 3.0 * day, 1.0)
    ph2.addLUVarBound("Back", 6, t2 - 4.0 * day, t2 + 4.0 * day, 1.0)

    ocp = oc.OptimalControlProblem()
    ocp.addPhase(ph1)
    ocp.addPhase(ph2)
    X8 = Args(8)
    ocp.addLinkEqualCon(X8.head(4) - X8.tail(4), ph1, "Back", [0, 1, 2, 6], ph2, "Front", [0, 1, 2, 6])
    L = Args(7)  # [v before, t, v after]
    dv_flyby = (L.segment3(4) - L.head3()).norm()
    if scale is not None:
        dv_flyby = dv_flyby * scale.eval(L[3])
    ocp.addLinkObjective(dv_flyby, ph1, "Back", [3, 4, 5, 6], ph2, "Front", [3, 4, 5])

    ocp.setAdaptiveMesh(True)
    ocp.optimizer.set_EContol(1.0e-10)
    ocp.optimizer.set_KKTtol(1.0e-8)
    ocp.optimizer.set_MaxIters(1000)
    ocp.optimizer.PrintLevel = 1 if verbose else 3
    ocp.PrintMeshInfo = False
    ocp.Threads = N_THREADS
    ocp.optimizer.QPThreads = N_THREADS
    flag = {"solve": ocp.solve, "optimize": ocp.optimize, "solve_optimize": ocp.solve_optimize}[mode]()
    return np.array(ph1.returnTraj()), np.array(ph2.returnTraj()), flag == ast.Solvers.ConvergenceFlags.CONVERGED


def summarize(ode, traj1, traj2, x_nrho, moon, earth, scale=None):
    """
    Delta-V, perilune and entry quantities, and flight times of a solution (or a guess)

    Returns
    -------
    s : dict
        "dv_dep", "dv_flyby", "total" (m/s), "h_perilune" (m), "h_entry" (m), "fpa_entry" (rad), "v_entry" (m/s),
        "tof_perilune", "tof_entry" (days from departure), "v_inf_moon" (m/s, excess speed leaving the Moon)
    """
    lstar = ode.lstar
    vstar = lstar / ode.tstar
    x_nrho = np.asarray(x_nrho, dtype=float)
    dv_dep = np.linalg.norm(traj1[0][3:6] - x_nrho[3:6]) * _scale(scale, x_nrho[6]) * vstar
    dv_flyby = np.linalg.norm(traj2[0][3:6] - traj1[-1][3:6]) * _scale(scale, traj1[-1][6]) * vstar
    pm = np.asarray(moon.compute(np.asarray(traj2[0], dtype=float)))  # just after the flyby burn
    pe = np.asarray(earth.compute(np.asarray(traj2[-1], dtype=float)))
    pm_si = np.r_[pm[0:3] * lstar, pm[3:6] * vstar]
    pe_si = np.r_[pe[0:3] * lstar, pe[3:6] * vstar]
    return {
        "dv_dep": float(dv_dep),
        "dv_flyby": float(dv_flyby),
        "total": float(dv_dep + dv_flyby),
        "h_perilune": float(np.linalg.norm(pm_si[0:3]) - R_MOON),
        "h_entry": float(np.linalg.norm(pe_si[0:3]) - R_EARTH),
        "fpa_entry": float(tb.flightPathAngle(pe_si)),
        "v_entry": float(np.linalg.norm(pe_si[3:6])),
        "tof_perilune": float((traj1[-1][6] - x_nrho[6]) * ode.tstar / DAY),
        "tof_entry": float((traj2[-1][6] - x_nrho[6]) * ode.tstar / DAY),
        "v_inf_moon": float(tb.vInfinityMagnitude(pm_si, MU_MOON)),
    }
