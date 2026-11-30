"""
bcr4bp_stage.py

Stage 2: planar bicircular restricted four-body problem (astro_tools BCR4BP): the Earth and Moon on circles about
their barycenter and the Sun on a coplanar circle about it, in the Earth-Moon rotating frame.

The state is [x, y, z, vx, vy, vz, theta, t], with theta the Sun angle from the Earth-Moon x-axis. Time 0 is the lunar
arrival and the design phase is the Sun angle at arrival. Unlike the patched model, the Sun and the Moon act on the
spacecraft everywhere, so the transfer is re-solved here, at the patched design's Sun angle, rather than corrected.

Functions
---------
shooter        : the BCR4BP Shooter for a Moon-relative arrival C3 and a flight time window
solveNear      : re-solve at a seed's Sun angle (stepping it if needed), nearest to the seed's arrival angle
trajectory     : dense trajectory from the departure perigee to the lunar arrival
verify         : re-integrate at a tighter tolerance, and check impacts along the arc
toSunEarth     : BCR4BP states in the Earth-centered Sun-Earth rotating frame (the classic view of a BLT)
flyUncorrected : propagate a departure state forward with no corrections (closest lunar approach)
"""

import numpy as np
import shooting
from mission import BCR, DAY_EM, EM, LD, PROGRADE_ARRIVAL, R_LLO, R_MOON, SE, arrivalSpeed, emToSunEarth
from shooting import Shooter, arcChecks

from astro_tools import frames
from astro_tools.utils.asset import highAccuracyIntegrator

V_EM = EM.vstar
Z_HAT = np.array([0.0, 0.0, 1.0])


def earthInertial(x):
    """Earth-relative inertial position (m) and velocity (m/s), in the rotating axes, of a BCR4BP state."""
    xi = frames.cr3bpRotatingToInertial(np.asarray(x)[0:6], 0.0, BCR.mu, center="P1")
    return xi[0:3] * LD, xi[3:6] * V_EM, Z_HAT


def shooter(c3, tof_range, tol=1.0e-12):
    """BCR4BP Shooter for a Moon-relative arrival C3 (m^2/s^2) and a flight time window (days)."""
    speed = arrivalSpeed(c3) / V_EM

    def makeState(alpha, theta):
        x = frames.apsisState(R_LLO / LD, alpha, speed, PROGRADE_ARRIVAL, center=BCR.P2EM, rotating=True)
        return np.r_[x, theta, 0.0]

    return Shooter(
        "BCR4BP", BCR, highAccuracyIntegrator(BCR, tol=tol), BCR.P1EM, BCR.P2EM, LD, DAY_EM, makeState,
        lambda theta: 0.0, earthInertial, tof_range,
    )  # fmt: skip


def solveNear(sh, theta, alpha, tof=None):
    """Re-solve at a seed's Sun angle (stepped by up to 8 deg if needed), nearest to the seed's alpha and TOF."""
    steps = [theta + d for d in np.radians([0, 1, -1, 2, -2, 4, -4, 8, -8])]
    return shooting.solveNear(sh, steps, alpha, tof)


def trajectory(sh, sol, n=3000):
    """Dense trajectory (model states) from the departure perigee to the lunar arrival, in time order."""
    return np.array(sh.integrator.integrate_dense(sol["arrival"], sol["perigee"][-1], n))[::-1]


def verify(sh, sol):
    """Re-integrate from arrival at 1e-13 to the solved perigee time, and check impacts along the arc."""
    tight = highAccuracyIntegrator(BCR, tol=1.0e-13)
    x = np.array(tight.integrate(sol["arrival"], sol["perigee"][-1]))
    r, _, _ = earthInertial(x)
    traj = trajectory(sh, sol)
    d_e = np.linalg.norm(traj[:, 0:3] - BCR.P1EM, axis=1) * LD
    d_m = np.linalg.norm(traj[:, 0:3] - BCR.P2EM, axis=1) * LD
    return {
        "perigee_alt_change": np.linalg.norm(r) - np.linalg.norm(sol["r_dep"]),
        **arcChecks(d_e, d_m, traj[:, -1], DAY_EM),
    }


def toSunEarth(traj, theta_arrival):
    """
    BCR4BP states (time since arrival in the last column) in the Earth-centered Sun-Earth rotating frame (nd, SE units)

    The BCR4BP and the Earth-Moon CR3BP share their frame, so this is mission.emToSunEarth shifted to the Earth.
    """
    return emToSunEarth(traj, theta_arrival)[:, 0:6] - np.r_[SE.P2, 0.0, 0.0, 0.0]


def flyUncorrected(x0, duration_days, n=20000):
    """Propagate a BCR4BP state forward with no corrections; dense trajectory and closest lunar approach (m)."""
    integ = highAccuracyIntegrator(BCR, tol=1.0e-12)
    traj = np.array(integ.integrate_dense(np.asarray(x0), x0[-1] + duration_days * DAY_EM, n))
    d_m = np.linalg.norm(traj[:, 0:3] - BCR.P2EM, axis=1) * LD
    return {"traj": traj, "closest_moon_alt": d_m.min() - R_MOON, "t_closest": traj[np.argmin(d_m), -1] / DAY_EM}
