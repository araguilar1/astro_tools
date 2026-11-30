"""
ephemeris_stage.py

Stages 3 and 4: Earth-centered J2000 ephemeris model (astro_tools EphemerisNBody: DE440 Earth, Moon, and Sun point
masses). Earth J2 is left out: it matters only in the hours after departure, and leaving it out keeps the Keplerian
circular speed as the TLI reference (see the J2 pitfall in CLAUDE.md).

The arrival epoch takes the place of the Sun angle: it is the epoch at which the real Sun's angle in the instantaneous
Earth-Moon frame (spice.synodicAngle) equals the BCR4BP design's. The lunar arrival periapsis is built in the
instantaneous Earth-Moon axes at that epoch with the same alpha, C3, and sense, so the phase of this model is
(arrival epoch, tilt), where the tilt rotates the arrival velocity out of the Earth-Moon plane. Stage 3 keeps the tilt
at zero.

Stage 4 sets the parking orbit inclination for a due-east launch from Kennedy Space Center. Near the ~1.3 million km
apogee the speed is only ~0.2 km/s, so the Sun's out-of-plane tidal pull rotates the orbit plane about the line of
apsides by tens of degrees: the departure plane is set by the solar geometry of the date, not by the arrival. With a
parabolic arrival the arrival tilt is only a weak lever (~0.1 deg of parking orbit inclination per degree), so stage 4
first picks the arrival month (the same Sun angle recurs every synodic month, with the season changing the geometry)
whose natural parking orbit inclination is closest to the target, then trims it exactly with the tilt.

Functions
---------
arrivalEpoch     : first epoch after a date at which the Sun's synodic angle equals a design value
model            : the ephemeris ODE over the transfer window
shooter          : the ephemeris Shooter, phase (arrival epoch, tilt)
solveNear        : re-solve a BCR4BP design at its arrival epoch (stepped if needed)
leoInclination   : parking orbit inclination of a solution about the Earth's true pole at departure
launchMonths     : stage 4, the design re-solved for each of the next arrival months with the design Sun angle
solveInclination : stage 4, the tilt (and alpha) for a target parking orbit inclination
trajectory       : dense trajectory from the departure perigee to the lunar arrival
verify           : re-integrate at a tighter tolerance, and check impacts along the arc
flyUncorrected   : propagate a departure state forward with no corrections (closest lunar approach)
"""

import numpy as np
import shooting
from mission import (
    BCR,
    DAY,
    EM,
    LD,
    MU_EARTH,
    PROGRADE_ARRIVAL,
    R_LLO,
    R_MOON,
    TOF_MAX_BLT,
    arrivalSpeed,
)
from scipy.optimize import brentq
from shooting import Shooter, arcChecks

from astro_tools import frames
from astro_tools.models.ephemeris import EphemerisNBody
from astro_tools.utils.asset import highAccuracyIntegrator
from astro_tools.utils.spice import bodyPole, epochOfSynodicAngle, synodicAngle

SYNODIC_MONTH = 29.530589  # days
SUN_ANGLE_RATE = -2.0 * np.pi / SYNODIC_MONTH  # mean rate of the Sun's angle in the Earth-Moon frame (rad/day)


def arrivalEpoch(theta, after_jd):
    """First TDB Julian date after after_jd at which the Sun's angle in the instantaneous Earth-Moon frame is theta."""
    lag = (synodicAngle("SUN", after_jd) - theta) % (2.0 * np.pi) / -SUN_ANGLE_RATE
    jd = epochOfSynodicAngle("SUN", theta, after_jd + lag)
    return jd if jd >= after_jd else epochOfSynodicAngle("SUN", theta, jd + SYNODIC_MONTH)


def model(jd_arrival, margin=12.0):
    """Earth-centered DE440 Earth + Moon + Sun model whose tables cover the transfer window around an arrival epoch."""
    return EphemerisNBody.from_spice(
        "EARTH", MU_EARTH, LD, jd_arrival - TOF_MAX_BLT - margin, jd_arrival + margin, bodies=("MOON", "SUN")
    )


def shooter(ode, c3, tof_range, name="Ephemeris", tol=1.0e-12):
    """Ephemeris Shooter for a Moon-relative arrival C3 (m^2/s^2) and flight time window (days); phase (jd, tilt)."""
    speed = arrivalSpeed(c3)

    def makeState(alpha, phase):
        jd, tilt = phase
        t = ode.nd_time(jd)
        xm = ode.body_state("MOON", t)
        C = frames.instantaneousRotatingFrame(xm[0:3], xm[3:6])[0]
        rel = frames.apsisState(R_LLO, alpha, speed, PROGRADE_ARRIVAL, tilt=tilt)
        return np.r_[(xm[0:3] + C @ rel[0:3]) / ode.lstar, (xm[3:6] + C @ rel[3:6]) / ode.vstar, t]

    def earthInertial(x):
        r, v, _ = ode.to_si(x)
        xm = ode.body_state("MOON", x[-1])
        normal = np.cross(xm[0:3], xm[3:6])
        return r, v, normal / np.linalg.norm(normal)

    return Shooter(
        name, ode, highAccuracyIntegrator(ode, tol=tol), np.zeros(3), None, ode.lstar, DAY / ode.tstar, makeState,
        lambda phase: ode.nd_time(phase[0]), earthInertial, tof_range,
    )  # fmt: skip


def solveNear(sh, jd_arrival, alpha, tof=None, half_width=np.radians(30.0)):
    """
    Re-solve a BCR4BP design at its arrival epoch (stepped by up to 4 days if needed), nearest its alpha and TOF

    Only a window of alpha around the seed is scanned (0.25 deg steps): ephemeris propagations are the costly ones.
    """
    alphas = alpha + np.linspace(-half_width, half_width, int(round(2.0 * np.degrees(half_width) / 0.25)) + 1)
    phases = [(jd_arrival + d, 0.0) for d in (0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0)]
    return shooting.solveNear(sh, phases, alpha, tof, alphas=alphas)


def leoInclination(sh, sol):
    """Parking orbit inclination (rad) of a solution, about the Earth's true pole at the departure epoch."""
    pole = bodyPole("EARTH", sh.ode.jd(sol["perigee"][-1]))
    return np.arccos(np.dot(sol["h"], pole) / np.linalg.norm(sol["h"]))


def launchMonths(theta, alpha, tof, after_jd, c3, tof_range, n_months=12):
    """
    Stage 4: the design re-solved at each of the next n_months arrival epochs with the design Sun angle

    Returns
    -------
    months : list of dict
        "jd" (arrival epoch), "shooter", "sol" (see solveNear), and "inc_leo" (natural parking orbit inclination, rad)
        for each month with a solution
    """
    months = []
    for k in range(n_months):
        jd = arrivalEpoch(theta, after_jd + k * SYNODIC_MONTH)
        sh = shooter(model(jd), c3, tof_range)
        try:
            sol = solveNear(sh, jd, alpha, tof)
        except RuntimeError:
            continue
        months.append({"jd": jd, "shooter": sh, "sol": sol, "inc_leo": leoInclination(sh, sol)})
    return months


def solveInclination(sh, sol, inc_target, step=np.radians(5.0), max_steps=17):
    """
    Stage 4: the arrival tilt (and alpha) for a target parking orbit inclination, at the stage 3 arrival epoch

    Nested one-dimensional solves (a finite-difference Jacobian of a two-month chaotic map is unreliable): for each
    tilt, alpha is re-solved near the previous solution, so the parking orbit inclination is a function of the tilt
    alone. The tilt is stepped from zero, in the direction that approaches the target, until the inclination brackets
    it, and brentq finishes.

    Returns
    -------
    sol : dict
        The solution (see Shooter.solve) with "tilt" and "inc_leo", and "sweep" (tilt, inclination) of the steps
    """
    jd = sol["phase"][0]
    cache = {0.0: {**sol, "inc_leo": leoInclination(sh, sol)}}

    def atTilt(tilt, near):
        if tilt not in cache:
            alphas = near["alpha"] + np.radians(np.linspace(-4.0, 4.0, 81))
            s = shooting.solveNear(sh, [(jd, tilt)], near["alpha"], near["tof"], alphas=alphas)
            cache[tilt] = {**s, "inc_leo": leoInclination(sh, s)}
        return cache[tilt]

    f0 = cache[0.0]["inc_leo"] - inc_target
    trial = atTilt(step, cache[0.0])
    direction = 1.0 if abs(trial["inc_leo"] - inc_target) < abs(f0) else -1.0
    prev_tilt, prev = 0.0, cache[0.0]
    for k in range(1, max_steps + 1):
        tilt = direction * k * step
        cur = atTilt(tilt, prev)
        if (cur["inc_leo"] - inc_target) * (prev["inc_leo"] - inc_target) <= 0.0:
            lo, hi = sorted((prev_tilt, tilt))
            seeds = {lo: cache[lo], hi: cache[hi]}
            tilt_sol = brentq(
                lambda b: atTilt(b, seeds[min(seeds, key=lambda s: abs(s - b))])["inc_leo"] - inc_target,
                lo, hi, xtol=1.0e-10,
            )  # fmt: skip
            sweep = sorted((t, s["inc_leo"]) for t, s in cache.items())
            return {**cache[tilt_sol], "tilt": tilt_sol, "sweep": sweep}
        prev_tilt, prev = tilt, cur
    raise RuntimeError("the target parking orbit inclination is not reachable by tilting the arrival orbit")


def trajectory(sh, sol, n=3000):
    """Dense trajectory (model states) from the departure perigee to the lunar arrival, in time order."""
    return np.array(sh.integrator.integrate_dense(sol["arrival"], sol["perigee"][-1], n))[::-1]


def verify(sh, sol):
    """Re-integrate from arrival at 1e-13 to the solved perigee time, and check impacts along the arc."""
    tight = highAccuracyIntegrator(sh.ode, tol=1.0e-13)
    r, _, _ = sh.ode.to_si(np.array(tight.integrate(sol["arrival"], sol["perigee"][-1])))
    traj = trajectory(sh, sol)
    r_all, _, _ = sh.ode.to_si(traj)
    moon = sh.ode.body_state("MOON", traj[:, -1])[:, 0:3]
    return {
        "perigee_alt_change": np.linalg.norm(r) - np.linalg.norm(sol["r_dep"]),
        **arcChecks(np.linalg.norm(r_all, axis=1), np.linalg.norm(r_all - moon, axis=1), traj[:, -1], sh.day),
    }


def bcr4bpDeparture(ode, sol_bcr, jd_arrival):
    """Return the BCR4BP departure in the ephemeris model: the same Earth-relative burn, in the real Earth-Moon axes."""
    x = sol_bcr["perigee"]
    return ode.from_cr3bp(np.r_[x[0:6], x[7]], BCR.mu, EM.tstar, jd_arrival, lstar=LD)[0]


def flyUncorrected(ode, x0, duration_days, n=20000):
    """Propagate an ephemeris state forward with no corrections; dense trajectory and closest lunar approach (m)."""
    integ = highAccuracyIntegrator(ode, tol=1.0e-12)
    traj = np.array(integ.integrate_dense(np.asarray(x0), x0[-1] + duration_days * DAY / ode.tstar, n))
    r, _, _ = ode.to_si(traj)
    d_m = np.linalg.norm(r - ode.body_state("MOON", traj[:, -1])[:, 0:3], axis=1)
    i = int(np.argmin(d_m))
    return {"traj": traj, "closest_moon_alt": d_m[i] - R_MOON, "t_closest": (traj[i, -1] - x0[-1]) * ode.tstar / DAY}
