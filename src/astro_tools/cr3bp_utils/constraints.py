"""
constraints.py

Common Inequality/Equality Constraints to be used with ASSET's PSIOPT optimizer

The boundary condition builders (radiusCon through inclinationCon) are model-agnostic: they work in the CR3BP (pass the
primary's position as center, and rotating=True for inertial flight path angles) and in inertial models such as
models.ephemeris.EphemerisNBody (center at the origin, moving bodies through ode.body_state_function).

Functions
---------
posConTable        : Position Equality Constraint using LGLInterpTable
posConFixed        : Position Equality Constraint using Fixed State
rendConTable       : Rendezvous Equality Constraint using LGLInterpTable
p2DistCon          : P2 distance Inequality Constraint
p1DistCon          : P1 distance Inequality Constraint
radiusCon          : distance from a fixed point minus a radius, input [x, y, z]
apseCon            : radial velocity relative to a fixed point (zero at an apsis), input [x, y, z, vx, vy, vz]
flightPathAngleCon : flight path angle relative to a fixed point (inertial or CR3BP rotating), input [x..vz]
bodyRadiusCon      : distance from a moving body minus a radius, input [x, y, z, vx, vy, vz, t]
bodyApseCon        : radial velocity relative to a moving body (zero at an apsis), input [x..vz, t]
inclinationCon     : orbit inclination about a pole vector, input [x..vz]
"""

import asset_asrl.OptimalControl as oc
import asset_asrl.VectorFunctions as vf
import numpy as np
from asset_asrl.VectorFunctions import Arguments as Args


def posConTable(table):
    """
    Equality Constraint that enforces position of phase must lie on Interpolation Table

    Parameters
    ----------
    table : asset_asrl.OptimalControl.LGLInterpTable
        LGLInterpTable of State Vectors, e.g. depature orbit, target orbit, or any ASSET phase

    Returns
    -------
    con : asset_asrl.VectorFunction
        Equality Constraint
    """

    Rt = Args(4)
    R = Rt.head(3)
    t = Rt[3]

    func = oc.InterpFunction(table, range(0, 3)).vf()

    con = R - func(t)

    return con


def posConFixed(target):
    """
    Equality Constraint that enforces position of phase must be equal to a fixed state

    Parameters
    ----------
    target : np.array or list
        Fixed State position must be equal to

    Returns
    -------
    con : asset_asrl.VectorFunction
        Equality Constraint
    """

    R = Args(3)

    con = R - target

    return con


def rendConTable(table):
    """
    Equality Constraint that enforces position and velocity of phase must lie on Interpolation Table

    Parameters
    ----------
    table : asset_asrl.OptimalControl.LGLInterpTable
        LGLInterpTable of State Vectors, e.g. depature orbit, target orbit, or any ASSET phase

    Returns
    -------
    con : asset_asrl.VectorFunction
        Equality Constraint
    """
    Xt = Args(7)
    X = Xt.head(6)
    t = Xt[6]

    func = oc.InterpFunction(table, range(0, 6))

    con = X - func(t)

    return con


def p2DistCon(ode, nd_dist):
    """
    Inequality Constraint that enforces state must maintain certain distance from P2

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        General ASSET CR3BP ODE
    nd_dist : float
        Non-Dimensional keep out distance

    Returns
    -------
    con : assset_asrl.VectorFunction
        Inequlity Constraint
    """
    p2_loc = np.array([1 - ode.mu, 0.0, 0.0])
    R = Args(3)

    con = nd_dist - (R - p2_loc).norm()

    return con


def p1DistCon(ode, nd_dist):
    """
    Inequality Constraint that enforces state must maintain certain distance from P1

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        General ASSET CR3BP ODE
    nd_dist : float
        Non-Dimensional keep out distance

    Returns
    -------
    con : assset_asrl.VectorFunction
        Inequlity Constraint
    """
    p1_loc = np.array([-ode.mu, 0.0, 0.0])
    R = Args(3)

    con = nd_dist - (R - p1_loc).norm()

    return con


def radiusCon(radius, center=None):
    """
    Distance from a fixed point minus a radius (an equality constraint puts the state on a sphere)

    Parameters
    ----------
    radius : float
        Sphere radius (model units)
    center : array_like, optional
        Sphere center (default the origin), e.g. ode.P1 for a CR3BP primary

    Returns
    -------
    con : asset_asrl.VectorFunctions.ScalarFunction
        |r - center| - radius, input [x, y, z]
    """
    R = Args(3)
    return (R if center is None else R - np.asarray(center, dtype=float)).norm() - radius


def apseCon(center=None):
    """
    Radial velocity relative to a fixed point, zero at a periapsis or apoapsis (a horizontal velocity)

    In the CR3BP rotating frame the inertial and rotating radial velocities relative to a primary are equal, so this
    is also the inertial apsis condition.

    Parameters
    ----------
    center : array_like, optional
        Reference point (default the origin)

    Returns
    -------
    con : asset_asrl.VectorFunctions.ScalarFunction
        (r - center) . v, input [x, y, z, vx, vy, vz]
    """
    X = Args(6)
    s = X.head3() if center is None else X.head3() - np.asarray(center, dtype=float)
    return s.dot(X.tail3())


def flightPathAngleCon(fpa, center=None, rotating=False):
    """
    Flight path angle relative to a fixed point

    Written as s . v - sin(fpa) |s| |v|, with s = r - center, which stays smooth for any angle.

    Parameters
    ----------
    fpa : float
        Target flight path angle (rad), positive away from the center
    center : array_like, optional
        Reference point (default the origin)
    rotating : bool
        The state is in a non-dimensional CR3BP rotating frame: use the inertial velocity relative to the center,
        v + z_hat x s, instead of v

    Returns
    -------
    con : asset_asrl.VectorFunctions.ScalarFunction
        Zero at the target flight path angle, input [x, y, z, vx, vy, vz]
    """
    X = Args(6)
    s = X.head3() if center is None else X.head3() - np.asarray(center, dtype=float)
    v = X.tail3() + vf.stack([-1.0 * s[1], s[0], 0.0 * s[0]]) if rotating else X.tail3()
    return s.dot(v) - np.sin(fpa) * s.norm() * v.norm()


def bodyRadiusCon(body_func, radius):
    """
    Distance from a moving body minus a radius

    Parameters
    ----------
    body_func : asset_asrl.VectorFunctions.VectorFunction
        Body state [r, v] as a function of time [t], e.g. EphemerisNBody.body_state_function("MOON")
    radius : float
        Sphere radius (model units)

    Returns
    -------
    con : asset_asrl.VectorFunctions.ScalarFunction
        |r - r_body(t)| - radius, input [x, y, z, vx, vy, vz, t]
    """
    X = Args(7)
    return (X.head3() - body_func.eval(X[6]).head3()).norm() - radius


def bodyApseCon(body_func):
    """
    Radial velocity relative to a moving body, zero at a periapsis or apoapsis about it

    Parameters
    ----------
    body_func : asset_asrl.VectorFunctions.VectorFunction
        Body state [r, v] as a function of time [t], e.g. EphemerisNBody.body_state_function("MOON")

    Returns
    -------
    con : asset_asrl.VectorFunctions.ScalarFunction
        (r - r_body(t)) . (v - v_body(t)), input [x, y, z, vx, vy, vz, t]
    """
    X = Args(7)
    m = body_func.eval(X[6])
    return (X.head3() - m.head3()).dot(X.segment3(3) - m.tail3())


def inclinationCon(pole, inclination):
    """
    Orbit inclination about a pole vector, relative to the origin

    Parameters
    ----------
    pole : array_like
        Unit pole vector, e.g. utils.spice.bodyPole("EARTH", jd) for the true equator of date
    inclination : float
        Target inclination (rad)

    Returns
    -------
    con : asset_asrl.VectorFunctions.ScalarFunction
        h_hat . pole - cos(inclination), input [x, y, z, vx, vy, vz]
    """
    X = Args(6)
    h = vf.cross(X.head3(), X.tail3())
    return h.dot(np.asarray(pole, dtype=float)) / h.norm() - np.cos(inclination)
