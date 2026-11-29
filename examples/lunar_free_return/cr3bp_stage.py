"""
cr3bp_stage.py

Stage 2: planar CR3BP lunar free return, solved with ASSET multi-phase collocation and seeded by the patched conic.

Phase 1 runs from the TLI point to perilune, phase 2 from perilune to the entry interface; they are linked in state
and time at perilune. Boundary conditions (non-dimensional, barycentric rotating frame):

- TLI (phase 1 front): t = 0, z = vz = 0 (planar, so the problem is square), |r - r_E| = r_LEO, (r - r_E) . v = 0
  (horizontal departure, i.e. a tangential burn from the circular parking orbit).
- Perilune (phase 1 back): |r - r_M| = r_perilune, (r - r_M) . v = 0.
- Entry interface (phase 2 back): |r - r_E| = r_EI and inertial flight path angle = FPA_ENTRY, using the inertial
  velocity relative to Earth, v + z_hat x (r - r_E).

Unknowns (x, y, vx, vy at TLI and the two phase durations) match the six constraints, so the planar solution is
isolated. TLI delta-V is |v_inertial| - V_LEO at the front.
"""

import asset_asrl as ast
import numpy as np
from mission import (
    FPA_ENTRY,
    LD,
    MU_CR3BP,
    MU_MOON,
    R_ENTRY,
    R_LEO,
    R_MOON,
    R_PERILUNE,
    TSTAR_CR3BP,
    V_LEO,
    VSTAR_CR3BP,
    flightOutcome,
)

from astro_tools import frames
from astro_tools import two_body as tb
from astro_tools.models.cr3bp import CR3BP

vf = ast.VectorFunctions
Args = vf.Arguments

R_E = np.array([-MU_CR3BP, 0.0, 0.0])
R_M = np.array([1.0 - MU_CR3BP, 0.0, 0.0])


def inertialVelocity(s, v):
    """Inertial velocity relative to Earth from a rotating-frame offset s = r - r_E and rotating velocity v (ASSET)."""
    return v + vf.stack([-1.0 * s[1], s[0], 0.0 * s[0]])


def radiusCon(center, radius):
    """|r - center| - radius, input [x, y, z]."""
    return (Args(3) - center).norm() - radius


def apseCon(center):
    """(r - center) . v, input [x, y, z, vx, vy, vz]. Zero at periapsis/apoapsis relative to center."""
    X = Args(6)
    return (X.head3() - center).dot(X.tail3())


def entryFpaCon(fpa):
    """(s . v_in) - sin(fpa) |s| |v_in| with s = r - r_E and v_in the inertial velocity, input [x..vz]."""
    X = Args(6)
    s = X.head3() - R_E
    v_in = inertialVelocity(s, X.tail3())
    return s.dot(v_in) - np.sin(fpa) * s.norm() * v_in.norm()


def tliDeltaV(state_nd):
    """TLI delta-V (m/s) of a non-dimensional rotating state at the TLI point (tangential burn from LEO)."""
    s = state_nd[0:3] - R_E
    v_in = state_nd[3:6] + np.cross([0.0, 0.0, 1.0], s)
    return np.linalg.norm(v_in) * VSTAR_CR3BP - V_LEO


def patchedConicToRotating(legs, theta_m0):
    """Convert patched-conic geocentric inertial samples (SI) to non-dimensional rotating [x..vz, t] arrays."""
    out = {}
    for name in ("outbound", "flyby", "return"):
        arr = legs[name]
        nd = np.column_stack([arr[:, 0:3] / LD, arr[:, 3:6] / VSTAR_CR3BP])
        t_nd = arr[:, 6] / TSTAR_CR3BP
        rot = frames.cr3bpInertialToRotating(nd, t_nd, MU_CR3BP, center="P1", theta0=theta_m0)
        out[name] = np.column_stack([rot, t_nd])
    return out


def buildGuess(pc_sol, pc_legs):
    """Split the patched conic (in the rotating frame) at perilune into the two phase guesses."""
    rot = patchedConicToRotating(pc_legs, pc_sol["theta_m0"])
    t_peri = pc_sol["t_peri"] / TSTAR_CR3BP
    fly = rot["flyby"]
    phase1 = np.vstack([rot["outbound"], fly[fly[:, 6] <= t_peri]])
    phase2 = np.vstack([fly[fly[:, 6] >= t_peri], rot["return"]])
    # Legs share their patch-point times; ASSET's interpolation table needs strictly increasing time
    phase1 = phase1[np.unique(phase1[:, 6], return_index=True)[1]]
    phase2 = phase2[np.unique(phase2[:, 6], return_index=True)[1]]
    return [list(phase1), list(phase2)], rot


def solve(pc_sol, pc_legs, nsegs=150, verbose=True):
    """
    Solve the planar CR3BP free return

    Parameters
    ----------
    pc_sol : dict
        Converged patched-conic solution (patched_conic.solve)
    pc_legs : dict
        Sampled patched-conic trajectory (patched_conic.sample)
    nsegs : int
        Initial collocation segments per phase (the adaptive mesh refines from there)
    verbose : bool
        Print solver output and a summary

    Returns
    -------
    result : dict
        "ode", "phase1", "phase2" (lists of 7-vectors, non-dimensional), "dv_tli" (m/s), "guess" (rotating patched
        conic legs), "t_peri", "t_ei" (s), and the converged flag
    """
    ode = CR3BP(MU_CR3BP, LD, TSTAR_CR3BP)
    (g1, g2), rot = buildGuess(pc_sol, pc_legs)

    phases = []
    for guess in (g1, g2):
        ph = ode.phase("LGL7", guess, nsegs)
        ph.setAdaptiveMesh(True)
        ph.setMeshTol(1.0e-9)  # ~0.4 m; the collocation error floor here is a few 1e-10
        ph.setMaxMeshIters(8)
        phases.append(ph)
    ph1, ph2 = phases

    ph1.addBoundaryValue("Front", [2, 5, 6], [0.0, 0.0, 0.0])
    ph1.addEqualCon("Front", radiusCon(R_E, R_LEO / LD), [0, 1, 2])
    ph1.addEqualCon("Front", apseCon(R_E), range(0, 6))
    ph1.addEqualCon("Back", radiusCon(R_M, R_PERILUNE / LD), [0, 1, 2])
    ph1.addEqualCon("Back", apseCon(R_M), range(0, 6))
    ph2.addEqualCon("Back", radiusCon(R_E, R_ENTRY / LD), [0, 1, 2])
    ph2.addEqualCon("Back", entryFpaCon(FPA_ENTRY), range(0, 6))

    ocp = ast.OptimalControl.OptimalControlProblem()
    ocp.addPhase(ph1)
    ocp.addPhase(ph2)
    ocp.addForwardLinkEqualCon(ph1, ph2, range(0, 7))
    ocp.setAdaptiveMesh(True)
    ocp.optimizer.set_EContol(1.0e-11)
    ocp.optimizer.set_MaxIters(300)
    ocp.optimizer.PrintLevel = 1 if verbose else 3
    ocp.PrintMeshInfo = verbose

    flag = ocp.solve()
    traj1, traj2 = ph1.returnTraj(), ph2.returnTraj()
    converged = flag == ast.Solvers.ConvergenceFlags.CONVERGED

    result = {
        **summarize(traj1, traj2),
        "verification": verify(ode, traj1, traj2),
        "ode": ode,
        "phase1": traj1,
        "phase2": traj2,
        "dv_tli": tliDeltaV(np.array(traj1[0])),
        "t_peri": traj1[-1][6] * TSTAR_CR3BP,
        "t_ei": traj2[-1][6] * TSTAR_CR3BP,
        "guess": rot,
        "converged": converged,
    }
    if verbose:
        v = result["verification"]
        print(
            f"[CR3BP] verification (integrated from perilune): TLI alt err {v['tli_alt_err']:.3f} m, "
            f"TLI FPA {v['tli_fpa_deg']:.2e} deg, EI alt err {v['ei_alt_err']:.3f} m, "
            f"EI FPA err {v['ei_fpa_err_deg']:.2e} deg"
        )
        print(
            f"[CR3BP] converged = {converged}, dV_TLI = {result['dv_tli']:.2f} m/s, "
            f"TOF to perilune = {result['t_peri'] / 86400:.4f} d, TOF to EI = {result['t_ei'] / 86400:.4f} d"
        )
    return result


def earthRelativeInertial(state_nd):
    """Earth-relative inertial position (m) and velocity (m/s) of a non-dimensional rotating state."""
    s = np.asarray(state_nd[0:3]) - R_E
    v_in = np.asarray(state_nd[3:6]) + np.cross([0.0, 0.0, 1.0], s)
    return s * LD, v_in * VSTAR_CR3BP


def verify(ode, traj1, traj2):
    """
    Independently verify a converged solution by integrating from the perilune state

    Integrating outward from perilune, backward to TLI and forward to the entry interface, checks the collocated
    solution without the sensitivity amplification of shooting from TLI (a mm/s TLI error grows to hundreds of km at
    the Moon, which is real physics and the reason midcourse corrections exist).

    Returns
    -------
    errors : dict
        Altitude and flight path angle errors at TLI and entry interface
    """
    integ = ode.integrator("DOPRI87", 1.0e-5)
    integ.setAbsTol(1.0e-13)
    integ.setRelTol(1.0e-13)
    x_peri = np.array(traj1[-1])
    x_tli = np.array(integ.integrate(x_peri, traj1[0][6]))
    x_ei = np.array(integ.integrate(x_peri, traj2[-1][6]))
    r_tli, v_tli = earthRelativeInertial(x_tli)
    r_ei, v_ei = earthRelativeInertial(x_ei)
    fpa = lambda r, v: np.degrees(np.arcsin(np.dot(r, v) / (np.linalg.norm(r) * np.linalg.norm(v))))  # noqa: E731
    return {
        "tli_alt_err": np.linalg.norm(r_tli) - R_LEO,
        "tli_fpa_deg": fpa(r_tli, v_tli),
        "ei_alt_err": np.linalg.norm(r_ei) - R_ENTRY,
        "ei_fpa_err_deg": fpa(r_ei, v_ei) - np.degrees(FPA_ENTRY),
        "x_tli_integrated": x_tli,
    }


def flyUncorrected(ode, x0_nd, duration_s, n=40000):
    """
    Propagate a rotating-frame TLI state in the CR3BP with no corrections, stopping at any impact

    Returns
    -------
    miss : dict
        "traj" (dense, non-dimensional, truncated at impact) plus the fields of mission.flightOutcome
    """
    integ = ode.integrator("DOPRI87", 1.0e-5)
    integ.setAbsTol(1.0e-13)
    integ.setRelTol(1.0e-13)
    traj = np.array(integ.integrate_dense(np.asarray(x0_nd), x0_nd[6] + duration_s / TSTAR_CR3BP, n))
    s = traj[:, 0:3] - R_E
    v_in = traj[:, 3:6] + np.column_stack([-s[:, 1], s[:, 0], np.zeros(len(s))])
    out = flightOutcome(traj[:, 6] * TSTAR_CR3BP, s * LD, v_in * VSTAR_CR3BP, (traj[:, 0:3] - R_M) * LD)
    out["traj"] = traj[: out["n"]]
    return out


def summarize(traj1, traj2):
    """Flyby and entry quantities of a CR3BP solution in SI units (Moon-relative quantities use inertial velocity)."""
    xp = np.array(traj1[-1])
    s_m = xp[0:3] - R_M
    rel = np.r_[s_m * LD, (xp[3:6] + np.cross([0.0, 0.0, 1.0], s_m)) * VSTAR_CR3BP]
    r_ei, v_ei = earthRelativeInertial(np.array(traj2[-1]))
    return {
        "perilune_alt": np.linalg.norm(rel[0:3]) - R_MOON,
        "perilune_speed": np.linalg.norm(rel[3:6]),
        "v_inf": tb.vInfinityMagnitude(rel, MU_MOON),
        "moon_distance": LD,
        "fpa_ei": tb.flightPathAngle(np.r_[r_ei, v_ei]),
        "entry_speed": np.linalg.norm(v_ei),
    }
