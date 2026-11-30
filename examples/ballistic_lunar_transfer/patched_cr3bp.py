"""
patched_cr3bp.py

Stage 1: planar patched three-body model. Near the Moon the spacecraft follows the Earth-Moon CR3BP (no Sun); beyond
R_PATCH from the Earth it follows the Sun-Earth CR3BP (no Moon). Both frames share the Earth as origin and rotate in
the same plane, so the switch is an exact change of frame (frames.cr3bpToCr3bp) with no delta-V.

The design phase is the Sun angle theta at arrival (from the Earth-Moon x-axis, as in the BCR4BP), so the Sun-Earth
x-axis (Sun to Earth) is at theta + pi in the Earth-Moon frame at arrival. Shooting backward from the lunar periapsis:
Earth-Moon CR3BP to the patch radius, then Sun-Earth CR3BP to the departure perigee. A full (theta, alpha) scan maps
where the transfers are; this cheap model finds the family and the design that seeds the BCR4BP stage.

Functions
---------
patchState     : Earth-Moon CR3BP backward leg from the lunar arrival to the patch radius
shooter        : the patched-model Shooter (Sun-Earth leg; its start state comes from patchState)
scanMap        : departure perigee over a (theta, alpha) grid, with every bracket refined
trajectory     : both legs of a solution, in the Earth-Moon and the Sun-Earth frames
verify         : re-integrate at a tighter tolerance; Jacobi constant drift of each leg
departureInBcr4bp : the patched departure state as a BCR4BP state (to fly it uncorrected)
"""

import numpy as np
from mission import (
    AU,
    BCR,
    DAY,
    DAY_EM,
    EM,
    LD,
    PROGRADE_ARRIVAL,
    R_LLO,
    R_MOON,
    R_PATCH,
    SE,
    arrivalSpeed,
    emToSunEarth,
    sunEarthToEm,
)
from shooting import Shooter, arcChecks, brackets, solveAll

from astro_tools import frames
from astro_tools.astro import jacobi
from astro_tools.cr3bp_utils.propagation import propagateToEvent, radiusEvent
from astro_tools.utils.asset import highAccuracyIntegrator

DAY_SE = DAY / SE.tstar
Z_HAT = np.array([0.0, 0.0, 1.0])
INTEG_EM = highAccuracyIntegrator(EM, tol=1.0e-12)
INTEG_SE = highAccuracyIntegrator(SE, tol=1.0e-12)
PATCH_EVENT = radiusEvent(R_PATCH / LD, EM.P1, 7)
MOON_IMPACT = radiusEvent(R_MOON / LD, EM.P2, 7)


def arrivalState(alpha, c3):
    """Earth-Moon CR3BP state at the lunar arrival periapsis (time 0)."""
    x = frames.apsisState(R_LLO / LD, alpha, arrivalSpeed(c3) / EM.vstar, PROGRADE_ARRIVAL, center=EM.P2, rotating=True)
    return np.r_[x, 0.0]


def patchState(alphas, c3, t_max_days=60.0):
    """
    Earth-Moon CR3BP backward leg from the lunar arrival to the first outward crossing of the patch radius

    Returns
    -------
    patches : list of np.ndarray or None
        Earth-Moon state at the patch for each arrival angle (None if it is not reached within t_max_days)
    """
    return propagateToEvent(
        EM, INTEG_EM, [arrivalState(a, c3) for a in alphas], -t_max_days * DAY_EM, PATCH_EVENT, direction=1,
        stop_events=[MOON_IMPACT], stop_at_first=True,
    )  # fmt: skip


def earthInertial(x):
    """Earth-relative inertial position (m) and velocity (m/s), in the rotating axes, of a Sun-Earth state."""
    xi = frames.cr3bpRotatingToInertial(np.asarray(x)[0:6], 0.0, SE.mu, center="P2")
    return xi[0:3] * AU, xi[3:6] * SE.vstar, Z_HAT


def shooter(c3, tof_range):
    """
    Patched-model Shooter for a Moon-relative arrival C3 (m^2/s^2) and a flight time window (days)

    Its start state is the patch state in the Sun-Earth frame, so the shooting runs in the Sun-Earth CR3BP. Patch
    states are cached by arrival angle, since a scan reuses them for every Sun angle.
    """
    cache = {}

    def makeState(alpha, theta):
        if alpha not in cache:
            cache[alpha] = patchState([alpha], c3)[0]
        if cache[alpha] is None:
            raise ValueError("the Earth-Moon leg does not reach the patch")
        return emToSunEarth(cache[alpha], theta)[0]

    sh = Shooter("Patched CR3BPs", SE, INTEG_SE, SE.P2, None, AU, DAY_SE, makeState, lambda theta: 0.0, earthInertial,
                 tof_range)  # fmt: skip
    sh.cache, sh.c3 = cache, c3
    return sh


def scanMap(sh, thetas, alphas):
    """
    Departure perigee over a (theta, alpha) grid, with every bracket refined

    Returns
    -------
    result : dict
        "theta", "alpha", "rp" (m) and "tof" (days) grids (theta rows), and "solutions" (every refined transfer)
    """
    for a, p in zip(alphas, patchState(alphas, sh.c3), strict=True):  # fill the patch cache in one batch
        sh.cache[a] = p
    rp, tof, sols = [], [], []
    for th in thetas:
        scan = sh.perigees(alphas, th)
        rp.append(scan["rp"])
        tof.append(scan["tof"])
        sols += solveAll(sh, th, brackets(scan, sh.tof_range))
    return {"theta": np.asarray(thetas), "alpha": np.asarray(alphas), "rp": np.array(rp), "tof": np.array(tof),
            "solutions": sols}  # fmt: skip


def trajectory(sol, n=1500, integ_em=INTEG_EM, integ_se=INTEG_SE):
    """
    Both legs of a solution in time order (departure perigee first), time since arrival in the last column

    Returns
    -------
    legs : dict
        "se_leg" (Sun-Earth frame), "em_leg" (Earth-Moon frame), and the whole transfer in each frame, "em" and "se"
    """
    theta = sol["phase"]
    arrival = arrivalState(sol["alpha"], sol["c3_arrival"])
    em_leg = np.array(integ_em.integrate_dense(arrival, sol["patch_em"][-1], n))[::-1]
    se_leg = np.array(integ_se.integrate_dense(sol["patch_se"], sol["perigee"][-1], n))[::-1]
    return {
        "se_leg": se_leg,
        "em_leg": em_leg,
        "em": np.vstack([sunEarthToEm(se_leg, theta), em_leg[1:]]),
        "se": np.vstack([se_leg, emToSunEarth(em_leg[1:], theta)]),
    }


def complete(sh, sol):
    """Add the patch states (both frames) and the arrival C3 ("c3_arrival") to a patched solution."""
    patch = patchState([sol["alpha"]], sh.c3)[0]
    return {**sol, "c3_arrival": sh.c3, "patch_em": patch, "patch_se": emToSunEarth(patch, sol["phase"])[0]}


def verify(sol):
    """Re-integrate both legs at 1e-13: departure perigee altitude change, and the Jacobi drift of each leg."""
    tight_em, tight_se = highAccuracyIntegrator(EM, tol=1.0e-13), highAccuracyIntegrator(SE, tol=1.0e-13)
    legs = trajectory(sol, integ_em=tight_em, integ_se=tight_se)
    r, _, _ = earthInertial(legs["se_leg"][0])
    em, se = legs["em_leg"], legs["se_leg"]
    d_e = np.linalg.norm(legs["em"][:, 0:3] - EM.P1, axis=1) * LD
    d_m = np.linalg.norm(legs["em"][:, 0:3] - EM.P2, axis=1) * LD
    return {
        "perigee_alt_change": np.linalg.norm(r) - np.linalg.norm(sol["r_dep"]),
        "jacobi_em": jacobi(em[-1, 0:6], EM.mu),
        "jacobi_drift_em": jacobi(em[0, 0:6], EM.mu) - jacobi(em[-1, 0:6], EM.mu),
        "jacobi_drift_se": jacobi(se[0, 0:6], SE.mu) - jacobi(se[-1, 0:6], SE.mu),
        **arcChecks(d_e, d_m, legs["em"][:, -1], DAY_EM),
    }


def departureInBcr4bp(sol):
    """Return the patched departure perigee state as a BCR4BP state [x, y, z, vx, vy, vz, theta, t since arrival]."""
    x = sunEarthToEm(sol["perigee"], sol["phase"])[0]
    return np.r_[x[0:6], sol["phase"] + BCR.thetadot * x[6], x[6]]
