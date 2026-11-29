"""
ephemeris_stage.py

Stages 3 and 4: Earth-centered J2000 ephemeris model (astro_tools EphemerisNBody: DE440 Earth, Moon, and Sun point
masses with consistent direct and indirect terms, optionally Earth J2), seeded by the CR3BP solution mapped through the
instantaneous Earth-Moon rotating frame.

The TLI epoch is fixed (TLI_EPOCH_UTC); perilune and entry epochs are free. Boundary conditions mirror the CR3BP stage:

- TLI: t = t_TLI, |r| = r_LEO, r . v = 0 (tangential burn from a circular parking orbit), and optionally the parking
  orbit inclination about Earth's true pole at the TLI epoch (IAU_EARTH from the PCK).
- Perilune: |r - r_Moon(t)| = r_perilune and (r - r_Moon(t)) . (v - v_Moon(t)) = 0.
- Entry interface: |r| = r_EI and flight path angle = FPA_ENTRY.

Without the inclination constraint there are two free parameters (the orientation of the transfer plane about the
Earth-Moon line). Minimizing TLI delta-V over both drives the solution to strongly out-of-plane geometries with a
retrograde parking orbit, which saves ~10 m/s of TLI but costs ~0.8 km/s at launch, so stage 3 instead solves for the
feasible solution nearest the CR3BP seed (an apples-to-apples dynamics comparison). Stage 4 fixes the parking orbit
inclination for a launch from Kennedy Space Center and minimizes TLI delta-V over the one remaining parameter.
"""

import asset_asrl as ast
import asset_asrl.Astro.Constants as c
import numpy as np
import spiceypy as sp
from asset_asrl.Astro.AstroFrames import NBodyFrame
from mission import (
    DAY,
    FPA_ENTRY,
    LD,
    MU_CR3BP,
    MU_EARTH,
    MU_MOON,
    R_EARTH,
    R_ENTRY,
    R_LEO,
    R_MOON,
    R_PERILUNE,
    TSTAR_CR3BP,
    V_LEO,
    flightOutcome,
)

from astro_tools import frames
from astro_tools import two_body as tb
from astro_tools.models.ephemeris import EphemerisNBody
from astro_tools.utils.spice import getEphemerisState, jdToEt

vf = ast.VectorFunctions
oc = ast.OptimalControl
Args = vf.Arguments

J2_EARTH = c.J2Earth


class EphemerisModel:
    """
    Earth-centered J2000 N-body model (Earth plus perturbing bodies) over a window around the TLI epoch

    Parameters
    ----------
    jd_tli : float
        TLI epoch (TDB Julian date)
    bodies : tuple of str
        Perturbing bodies (SPICE names); the Moon must be included
    j2 : bool
        Include Earth J2 (oriented by the IAU_EARTH pole)
    days_before, days_after : float
        Time window of the ephemeris tables relative to TLI (margin keeps the optimizer away from the table edges)
    """

    def __init__(self, jd_tli, bodies=("MOON", "SUN"), j2=False, days_before=2.0, days_after=10.0):
        self.jd_tli = jd_tli
        self.bodies = tuple(bodies)
        self.j2 = j2
        self.frame = NBodyFrame("EARTH", MU_EARTH, LD, jd_tli - days_before, jd_tli + days_after, 4000, "J2000")
        self.frame.AddSpiceBodies(list(self.bodies), N=6000)
        if j2:
            self.frame.Add_P1_J2Effect()
        self.ode = EphemerisNBody(self.frame, j2=j2)
        self.moon_func = oc.InterpFunction_6(self.frame.GetSpiceBodyTable("MOON", 6000)).vf()
        self.lstar, self.tstar, self.vstar = self.frame.lstar, self.frame.tstar, self.frame.vstar
        self.t_tli = self.frame.JD_to_NDTime(jd_tli)
        self.pole = np.array(sp.pxform("IAU_EARTH", "J2000", float(jdToEt(jd_tli))))[:, 2]

    def jd(self, t_nd):
        """TDB Julian date of a non-dimensional model time."""
        return self.frame.NDTime_to_JD(t_nd)

    def moonState(self, t_nd):
        """Dimensional geocentric J2000 Moon state (m, m/s) at a non-dimensional model time."""
        return getEphemerisState("MOON", self.jd(t_nd))

    def toSI(self, x):
        """Dimensional position (m), velocity (m/s), and seconds since TLI of a non-dimensional 7-vector."""
        x = np.asarray(x)
        return x[0:3] * self.lstar, x[3:6] * self.vstar, (x[6] - self.t_tli) * self.tstar


def cr3bpToGuess(model, cr3bp_phases):
    """
    Map CR3BP phases (non-dimensional rotating, t = 0 at TLI) into the ephemeris model

    Each point is placed with the actual Moon state at its epoch (pulsating instantaneous frame), so the geometry
    relative to the Moon is preserved; the CR3BP time is mapped to physical time with the CR3BP time unit.
    """
    guess = []
    for traj in cr3bp_phases:
        pts = []
        for x in traj:
            t_si = x[6] * TSTAR_CR3BP
            jd = model.jd_tli + t_si / DAY
            xm = getEphemerisState("MOON", jd)
            inertial = frames.cr3bpToEphemeris(x, MU_CR3BP, xm[0:3], xm[3:6])
            pts.append(
                np.r_[inertial[0:3] / model.lstar, inertial[3:6] / model.vstar, model.t_tli + t_si / model.tstar]
            )
        guess.append(pts)
    return guess


def solve(model, guess, inclination=None, minimize_dv=False, nsegs=150, verbose=True):
    """
    Solve the ephemeris free return

    Parameters
    ----------
    model : EphemerisModel
        Ephemeris model
    guess : list of two lists of 7-vectors
        Phase guesses (TLI to perilune, perilune to entry) in model units
    inclination : float, optional
        Parking orbit inclination about Earth's true pole (rad); free if None
    minimize_dv : bool
        Minimize TLI delta-V over the remaining freedom; otherwise find the feasible solution nearest the guess
    nsegs : int
        Initial collocation segments per phase
    verbose : bool
        Print solver output and a summary

    Returns
    -------
    result : dict
        Phases, delta-V, epochs, verification, and summary quantities
    """
    ode, moon = model.ode, model.moon_func
    r_leo, r_p, r_ei = R_LEO / model.lstar, R_PERILUNE / model.lstar, R_ENTRY / model.lstar

    X6 = Args(6)
    radius = Args(3).norm()
    apse = X6.head3().dot(X6.tail3())
    fpa = X6.head3().dot(X6.tail3()) - np.sin(FPA_ENTRY) * X6.head3().norm() * X6.tail3().norm()
    X7 = Args(7)
    m = moon.eval(X7[6])
    rel_r, rel_v = X7.head3() - m.head3(), X7.segment3(3) - m.tail3()

    phases = []
    for g in guess:
        ph = ode.phase("LGL7", g, nsegs)
        ph.setAdaptiveMesh(True)
        ph.setMeshTol(1.0e-9)
        ph.setMaxMeshIters(8)
        phases.append(ph)
    ph1, ph2 = phases

    ph1.addBoundaryValue("Front", [6], [model.t_tli])
    ph1.addEqualCon("Front", radius - r_leo, [0, 1, 2])
    ph1.addEqualCon("Front", apse, range(0, 6))
    if inclination is not None:
        h = vf.cross(X6.head3(), X6.tail3())
        ph1.addEqualCon("Front", h.dot(model.pole) / h.norm() - np.cos(inclination), range(0, 6))
    ph1.addEqualCon("Back", rel_r.norm() - r_p, range(0, 7))
    ph1.addEqualCon("Back", rel_r.dot(rel_v), range(0, 7))
    ph2.addEqualCon("Back", radius - r_ei, [0, 1, 2])
    ph2.addEqualCon("Back", fpa, range(0, 6))
    if minimize_dv:
        # TLI delta-V = |v| - v_circ, with v_circ the local circular speed (J2-consistent when J2 is on)
        v_circ = V_LEO / model.vstar
        if model.j2:
            sin_lat = X6.head3().dot(model.pole) / X6.head3().norm()
            k = 1.5 * J2_EARTH * (R_EARTH / R_LEO) ** 2
            v_circ = (1.0 - k * (3.0 * sin_lat * sin_lat - 1.0)).sqrt() * (V_LEO / model.vstar)
        ph1.addStateObjective("Front", X6.tail3().norm() - v_circ, range(0, 6))

    ocp = oc.OptimalControlProblem()
    ocp.addPhase(ph1)
    ocp.addPhase(ph2)
    ocp.addForwardLinkEqualCon(ph1, ph2, range(0, 7))
    ocp.setAdaptiveMesh(True)
    ocp.optimizer.set_EContol(1.0e-11)
    ocp.optimizer.set_KKTtol(1.0e-9)
    ocp.optimizer.set_MaxIters(500)
    ocp.optimizer.PrintLevel = 1 if verbose else 3
    ocp.PrintMeshInfo = False

    flag = ocp.solve_optimize() if minimize_dv else ocp.solve()
    traj1, traj2 = ph1.returnTraj(), ph2.returnTraj()
    result = summarize(model, traj1, traj2)
    result["converged"] = flag == ast.Solvers.ConvergenceFlags.CONVERGED
    if verbose:
        v = result["verification"]
        print(
            f"[ephemeris {'+'.join(('EARTH',) + model.bodies)}{' + J2' if model.j2 else ''}] "
            f"converged = {result['converged']}, "
            f"dV_TLI = {result['dv_tli']:.2f} m/s, TOF to perilune = {result['t_peri'] / DAY:.4f} d, "
            f"TOF to EI = {result['t_ei'] / DAY:.4f} d, LEO inclination = {np.degrees(result['inc_leo']):.3f} deg"
        )
        print(
            f"[ephemeris] verification (integrated from perilune): TLI alt err {v['tli_alt_err']:.3f} m, "
            f"TLI FPA {v['tli_fpa_deg']:.2e} deg, EI alt err {v['ei_alt_err']:.3f} m, "
            f"EI FPA err {v['ei_fpa_err_deg']:.2e} deg"
        )
    return result


def summarize(model, traj1, traj2):
    """Delta-V, epochs, flyby and entry quantities, and an integration-based verification of a solution."""
    r0, v0, _ = model.toSI(traj1[0])
    rp, vp, t_peri = model.toSI(traj1[-1])
    rei, vei, t_ei = model.toSI(traj2[-1])
    xm = model.moonState(traj1[-1][6])
    rel = np.r_[rp - xm[0:3], vp - xm[3:6]]
    h0 = np.cross(r0, v0)
    h_ei = np.cross(rei, vei)
    # Parking orbit speed at the TLI point. With J2 the circular orbit is not Keplerian: balance the local radial
    # gravity, g_r = mu / r^2 [1 - 1.5 J2 (R/r)^2 (3 sin^2(lat) - 1)], so v_circ = sqrt(r g_r).
    lat = np.arcsin(np.dot(r0, model.pole) / np.linalg.norm(r0))
    v_circ = V_LEO
    if model.j2:
        v_circ = V_LEO * np.sqrt(1.0 - 1.5 * J2_EARTH * (R_EARTH / R_LEO) ** 2 * (3.0 * np.sin(lat) ** 2 - 1.0))
    return {
        "model": model,
        "phase1": traj1,
        "phase2": traj2,
        "dv_tli": np.linalg.norm(v0) - v_circ,
        "dv_tli_kepler_ref": np.linalg.norm(v0) - V_LEO,
        "v_circ": v_circ,
        "tli_latitude": lat,
        "t_peri": t_peri,
        "t_ei": t_ei,
        "jd_peri": model.jd(traj1[-1][6]),
        "jd_ei": model.jd(traj2[-1][6]),
        "perilune_alt": np.linalg.norm(rel[0:3]) - R_MOON,
        "perilune_speed": np.linalg.norm(rel[3:6]),
        "v_inf": tb.vInfinityMagnitude(rel, MU_MOON),
        "moon_distance": np.linalg.norm(xm[0:3]),
        "moon_declination": np.arcsin(np.dot(xm[0:3], model.pole) / np.linalg.norm(xm[0:3])),
        "inc_leo": np.arccos(np.dot(h0, model.pole) / np.linalg.norm(h0)),
        "inc_return": np.arccos(np.dot(h_ei, model.pole) / np.linalg.norm(h_ei)),
        "fpa_ei": tb.flightPathAngle(np.r_[rei, vei]),
        "entry_speed": np.linalg.norm(vei),
        "verification": verify(model, traj1, traj2),
    }


def verify(model, traj1, traj2):
    """Integrate from the perilune state backward to TLI and forward to entry and check the boundary conditions."""
    integ = model.ode.integrator("DOPRI87", 1.0e-5)
    integ.setAbsTol(1.0e-13)
    integ.setRelTol(1.0e-13)
    x_peri = np.array(traj1[-1])
    x_tli = np.array(integ.integrate(x_peri, traj1[0][6]))
    x_ei = np.array(integ.integrate(x_peri, traj2[-1][6]))
    r0, v0, _ = model.toSI(x_tli)
    rei, vei, _ = model.toSI(x_ei)
    return {
        "tli_alt_err": np.linalg.norm(r0) - R_LEO,
        "tli_fpa_deg": np.degrees(tb.flightPathAngle(np.r_[r0, v0])),
        "ei_alt_err": np.linalg.norm(rei) - R_ENTRY,
        "ei_fpa_err_deg": np.degrees(tb.flightPathAngle(np.r_[rei, vei]) - FPA_ENTRY),
    }


def flyUncorrected(model, x0_nd, duration_s, n=40000):
    """
    Propagate a TLI state with no corrections, stopping at any impact

    Parameters
    ----------
    model : EphemerisModel
        Ephemeris model
    x0_nd : array_like
        Non-dimensional TLI state (7-vector)
    duration_s : float
        Propagation time (s)
    n : int
        Number of dense output points

    Returns
    -------
    miss : dict
        "traj" (dense, model units, truncated at impact) plus the fields of mission.flightOutcome
    """
    integ = model.ode.integrator("DOPRI87", 1.0e-5)
    integ.setAbsTol(1.0e-13)
    integ.setRelTol(1.0e-13)
    traj = np.array(integ.integrate_dense(np.asarray(x0_nd), x0_nd[6] + duration_s / model.tstar, n))
    moon = np.array([np.array(model.moon_func.compute(np.array([t])))[0:3] for t in traj[:, 6]])
    out = flightOutcome(
        (traj[:, 6] - model.t_tli) * model.tstar,
        traj[:, 0:3] * model.lstar,
        traj[:, 3:6] * model.vstar,
        (traj[:, 0:3] - moon) * model.lstar,
    )
    out["traj"] = traj[: out["n"]]
    return out


def toRotating(model, traj):
    """Express an ephemeris trajectory (model units) in the instantaneous Earth-Moon rotating frame (CR3BP units)."""
    out = []
    for x in traj:
        r, v, _ = model.toSI(x)
        xm = model.moonState(x[6])
        out.append(frames.ephemerisToCr3bp(np.r_[r, v], MU_CR3BP, xm[0:3], xm[3:6]))
    return np.array(out)


def cr3bpTliToEphemeris(model, x_tli_rot):
    """
    Build the physically identical TLI state of a CR3BP solution in the ephemeris model

    Keeps the Earth-relative inertial position and velocity of the CR3BP TLI state (fixed length unit, no pulsation)
    and only rotates them into the instantaneous Earth-Moon axes at the TLI epoch. Flying this state uncorrected
    shows how the CR3BP design misses in the real system.
    """
    s = np.asarray(x_tli_rot[0:3]) - np.array([-MU_CR3BP, 0.0, 0.0])
    v_in = np.asarray(x_tli_rot[3:6]) + np.cross([0.0, 0.0, 1.0], s)
    xm = getEphemerisState("MOON", model.jd_tli)
    C = frames.instantaneousRotatingFrame(xm[0:3], xm[3:6])[0]
    r = C @ (s * LD)
    v = C @ (v_in * LD / TSTAR_CR3BP)
    return np.r_[r / model.lstar, v / model.vstar, model.t_tli]
