"""
ephemeris_stage.py

Stages 3 and 4: Earth-centered J2000 ephemeris model (astro_tools EphemerisNBody: DE440 Earth, Moon, and Sun point
masses with consistent direct and indirect terms, optionally Earth J2), seeded by the CR3BP solution mapped through the
instantaneous Earth-Moon rotating frame (EphemerisNBody.from_cr3bp). The boundary conditions are the package's
model-agnostic constraint builders (cr3bp_utils.constraints).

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
from astro_tools.cr3bp_utils.constraints import (
    apseCon,
    bodyApseCon,
    bodyRadiusCon,
    flightPathAngleCon,
    inclinationCon,
    radiusCon,
)
from astro_tools.models.ephemeris import EphemerisNBody
from astro_tools.utils.asset import highAccuracyIntegrator
from astro_tools.utils.spice import bodyPole, getEphemerisState

oc = ast.OptimalControl
Args = ast.VectorFunctions.Arguments

J2_EARTH = c.J2Earth


class EphemerisModel:
    """
    Earth-centered J2000 EphemerisNBody (Earth plus perturbing bodies) over a window around the TLI epoch, plus the
    mission's TLI epoch, its model time, and Earth's true pole at TLI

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
        self.ode = EphemerisNBody.from_spice(
            "EARTH", MU_EARTH, LD, jd_tli - days_before, jd_tli + days_after, bodies=self.bodies, j2=j2
        )
        self.moon_func = self.ode.body_state_function("MOON")
        self.lstar, self.tstar, self.vstar = self.ode.lstar, self.ode.tstar, self.ode.vstar
        self.t_tli = self.ode.nd_time(jd_tli)
        self.pole = bodyPole("EARTH", jd_tli)

    def toSI(self, x):
        """Dimensional position (m), velocity (m/s), and seconds since TLI of a non-dimensional 7-vector."""
        r, v, _ = self.ode.to_si(x)
        return r, v, (x[6] - self.t_tli) * self.tstar


def cr3bpToGuess(model, cr3bp_phases):
    """Map CR3BP phases (non-dimensional rotating, t = 0 at TLI) into the ephemeris model (one guess per phase)."""
    return [list(model.ode.from_cr3bp(np.array(traj), MU_CR3BP, TSTAR_CR3BP, model.jd_tli)) for traj in cr3bp_phases]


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

    phases = []
    for g in guess:
        ph = ode.phase("LGL7", g, nsegs)
        ph.setAdaptiveMesh(True)
        ph.setMeshTol(1.0e-9)
        ph.setMaxMeshIters(8)
        phases.append(ph)
    ph1, ph2 = phases

    ph1.addBoundaryValue("Front", [6], [model.t_tli])
    ph1.addEqualCon("Front", radiusCon(r_leo), [0, 1, 2])
    ph1.addEqualCon("Front", apseCon(), range(0, 6))
    if inclination is not None:
        ph1.addEqualCon("Front", inclinationCon(model.pole, inclination), range(0, 6))
    ph1.addEqualCon("Back", bodyRadiusCon(moon, r_p), range(0, 7))
    ph1.addEqualCon("Back", bodyApseCon(moon), range(0, 7))
    ph2.addEqualCon("Back", radiusCon(r_ei), [0, 1, 2])
    ph2.addEqualCon("Back", flightPathAngleCon(FPA_ENTRY), range(0, 6))
    if minimize_dv:
        # TLI delta-V = |v| - v_circ, with v_circ the local circular speed (J2-consistent when J2 is on; the ASSET form
        # of two_body.circularVelocityJ2)
        X6 = Args(6)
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
    xm = model.ode.body_state("MOON", traj1[-1][6])
    rel = np.r_[rp - xm[0:3], vp - xm[3:6]]
    h0 = np.cross(r0, v0)
    h_ei = np.cross(rei, vei)
    # Parking orbit speed at the TLI point (with J2 the circular orbit is not Keplerian)
    lat = np.arcsin(np.dot(r0, model.pole) / np.linalg.norm(r0))
    v_circ = tb.circularVelocityJ2(MU_EARTH, R_LEO, J2_EARTH, R_EARTH, np.sin(lat)) if model.j2 else V_LEO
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
        "jd_peri": model.ode.jd(traj1[-1][6]),
        "jd_ei": model.ode.jd(traj2[-1][6]),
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
    integ = highAccuracyIntegrator(model.ode, step=1.0e-5)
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
    integ = highAccuracyIntegrator(model.ode, step=1.0e-5)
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


def cr3bpTliToEphemeris(model, x_tli_rot):
    """
    Build the physically identical TLI state of a CR3BP solution in the ephemeris model

    Keeps the Earth-relative inertial position and velocity of the CR3BP TLI state (fixed length unit, no pulsation)
    and only rotates them into the instantaneous Earth-Moon axes at the TLI epoch. Flying this state uncorrected
    shows how the CR3BP design misses in the real system.
    """
    x_in = frames.cr3bpRotatingToInertial(np.asarray(x_tli_rot, dtype=float), 0.0, MU_CR3BP, center="P1")
    xm = getEphemerisState("MOON", model.jd_tli)
    C = frames.instantaneousRotatingFrame(xm[0:3], xm[3:6])[0]
    r = C @ (x_in[0:3] * LD)
    v = C @ (x_in[3:6] * LD / TSTAR_CR3BP)
    return np.r_[r / model.lstar, v / model.vstar, model.t_tli]
