"""
two_body.py

Two-body (Keplerian) orbital mechanics utilities. Pure numpy, no ASSET dependency.

All functions are unit-agnostic: use consistent units for position, velocity, time, and gravitational parameter mu.
States are 6-vectors [x, y, z, vx, vy, vz] relative to the central body.

Functions
---------
circularVelocity         : circular orbit speed at radius r
circularVelocityJ2       : local circular speed with the central body's J2 term
escapeVelocity           : escape speed at radius r
specificEnergy           : specific orbital energy of a state
semiMajorAxis            : semi-major axis of a state (negative for hyperbolas)
eccentricityVector       : eccentricity vector of a state
periapsisRadius          : periapsis radius of a state
apoapsisRadius           : apoapsis radius of a state (inf for open orbits)
flightPathAngle          : flight path angle (angle of velocity above local horizontal)
trueAnomaly              : true anomaly of a state
timeSincePeriapsis       : signed time since periapsis passage (elliptic and hyperbolic)
timeFromPeriapsis        : signed time since periapsis at a true anomaly, from e and a
trueAnomalyAtRadius      : true anomaly at which a conic reaches a radius
timeToRadius             : time of flight until a state next reaches a radius (outbound or inbound)
orbitalPeriod            : period of an elliptic orbit
stumpffC                 : Stumpff function C(z)
stumpffS                 : Stumpff function S(z)
keplerPropagate          : propagate a state with the universal-variable Kepler solution
vInfinityMagnitude       : hyperbolic excess speed of a state
vInfinityVectors         : incoming and outgoing hyperbolic excess velocity vectors of a state
hyperbolicTurnAngle      : flyby turn angle from v-infinity and periapsis radius
periapsisFromTurnAngle   : flyby periapsis radius that produces a given turn angle
bPlane                   : B-plane targeting parameters (B.T, B.R) of a hyperbolic approach
sphereOfInfluence        : Laplace sphere of influence radius
hohmannTransfer          : Hohmann transfer delta-Vs and time of flight between circular orbits
insertionDeltaV          : periapsis burn from an approach of given C3 into an orbit with the same periapsis
"""

import numpy as np


def circularVelocity(mu, r):
    """
    Circular orbit speed

    Parameters
    ----------
    mu : float
        Gravitational parameter
    r : float
        Orbit radius

    Returns
    -------
    v : float
        Circular speed sqrt(mu / r)
    """
    return np.sqrt(mu / r)


def circularVelocityJ2(mu, r, j2, r_body, sin_lat):
    """
    Local circular speed with the central body's J2 term

    With J2 a "circular" orbit is not Keplerian. The speed that balances the local radial gravity,
    g_r = mu / r^2 [1 - 1.5 J2 (R / r)^2 (3 sin^2(lat) - 1)], is v = sqrt(r g_r). Measure departure delta-V from a
    parking orbit against this speed, not sqrt(mu / r).

    Parameters
    ----------
    mu : float
        Gravitational parameter
    r : float
        Orbit radius
    j2 : float
        Central body J2 coefficient
    r_body : float
        Central body reference (equatorial) radius
    sin_lat : float
        Sine of the latitude of the point (relative to the body's equator)

    Returns
    -------
    v : float
        Local circular speed
    """
    return np.sqrt(mu / r * (1.0 - 1.5 * j2 * (r_body / r) ** 2 * (3.0 * sin_lat**2 - 1.0)))


def escapeVelocity(mu, r):
    """
    Escape speed

    Parameters
    ----------
    mu : float
        Gravitational parameter
    r : float
        Radius

    Returns
    -------
    v : float
        Escape speed sqrt(2 mu / r)
    """
    return np.sqrt(2.0 * mu / r)


def specificEnergy(state, mu):
    """
    Specific orbital energy

    Parameters
    ----------
    state : array_like
        6-vector [r, v]
    mu : float
        Gravitational parameter

    Returns
    -------
    energy : float
        v^2 / 2 - mu / r
    """
    state = np.asarray(state, dtype=float)
    return 0.5 * np.dot(state[3:6], state[3:6]) - mu / np.linalg.norm(state[0:3])


def semiMajorAxis(state, mu):
    """
    Semi-major axis

    Parameters
    ----------
    state : array_like
        6-vector [r, v]
    mu : float
        Gravitational parameter

    Returns
    -------
    a : float
        Semi-major axis, -mu / (2 energy). Negative for hyperbolic orbits.
    """
    return -mu / (2.0 * specificEnergy(state, mu))


def eccentricityVector(state, mu):
    """
    Eccentricity vector

    Parameters
    ----------
    state : array_like
        6-vector [r, v]
    mu : float
        Gravitational parameter

    Returns
    -------
    e_vec : np.ndarray
        Eccentricity vector, pointing at periapsis
    """
    state = np.asarray(state, dtype=float)
    r, v = state[0:3], state[3:6]
    rn = np.linalg.norm(r)
    return ((np.dot(v, v) - mu / rn) * r - np.dot(r, v) * v) / mu


def periapsisRadius(state, mu):
    """
    Periapsis radius

    Parameters
    ----------
    state : array_like
        6-vector [r, v]
    mu : float
        Gravitational parameter

    Returns
    -------
    rp : float
        Periapsis radius h^2 / (mu (1 + e))
    """
    state = np.asarray(state, dtype=float)
    h = np.linalg.norm(np.cross(state[0:3], state[3:6]))
    e = np.linalg.norm(eccentricityVector(state, mu))
    return h**2 / (mu * (1.0 + e))


def apoapsisRadius(state, mu):
    """
    Apoapsis radius

    Parameters
    ----------
    state : array_like
        6-vector [r, v]
    mu : float
        Gravitational parameter

    Returns
    -------
    ra : float
        Apoapsis radius h^2 / (mu (1 - e)), or inf for parabolic and hyperbolic orbits
    """
    state = np.asarray(state, dtype=float)
    h = np.linalg.norm(np.cross(state[0:3], state[3:6]))
    e = np.linalg.norm(eccentricityVector(state, mu))
    return np.inf if e >= 1.0 else h**2 / (mu * (1.0 - e))


def flightPathAngle(state):
    """
    Flight path angle (angle of the velocity above the local horizontal)

    Parameters
    ----------
    state : array_like
        6-vector [r, v]

    Returns
    -------
    gamma : float
        Flight path angle in radians, positive when moving away from the central body
    """
    state = np.asarray(state, dtype=float)
    r, v = state[0:3], state[3:6]
    return np.arcsin(np.dot(r, v) / (np.linalg.norm(r) * np.linalg.norm(v)))


def trueAnomaly(state, mu):
    """
    Compute the true anomaly

    Parameters
    ----------
    state : array_like
        6-vector [r, v]
    mu : float
        Gravitational parameter

    Returns
    -------
    nu : float
        True anomaly in radians in (-pi, pi], negative when approaching periapsis
    """
    state = np.asarray(state, dtype=float)
    r, v = state[0:3], state[3:6]
    e_vec = eccentricityVector(state, mu)
    e = np.linalg.norm(e_vec)
    rn = np.linalg.norm(r)
    if e < 1e-12:
        raise ValueError("True anomaly is undefined for a circular orbit")
    nu = np.arccos(np.clip(np.dot(e_vec, r) / (e * rn), -1.0, 1.0))
    return nu if np.dot(r, v) >= 0.0 else -nu


def timeSincePeriapsis(state, mu):
    """
    Signed time since periapsis passage

    Parameters
    ----------
    state : array_like
        6-vector [r, v]
    mu : float
        Gravitational parameter

    Returns
    -------
    t : float
        Time since periapsis. Negative before periapsis. For elliptic orbits it is in (-P/2, P/2].
    """
    e = np.linalg.norm(eccentricityVector(state, mu))
    return timeFromPeriapsis(trueAnomaly(state, mu), e, semiMajorAxis(state, mu), mu)


def timeFromPeriapsis(nu, e, a, mu):
    """
    Signed time since periapsis at a true anomaly

    Parameters
    ----------
    nu : float
        True anomaly (rad), in (-pi, pi] for elliptic orbits
    e : float
        Eccentricity (elliptic or hyperbolic, not parabolic)
    a : float
        Semi-major axis (negative for hyperbolas)
    mu : float
        Gravitational parameter

    Returns
    -------
    t : float
        Time since periapsis, negative before periapsis
    """
    if e < 1.0:
        E = 2.0 * np.arctan(np.sqrt((1.0 - e) / (1.0 + e)) * np.tan(nu / 2.0))
        return (E - e * np.sin(E)) / np.sqrt(mu / a**3)
    if e > 1.0:
        F = 2.0 * np.arctanh(np.sqrt((e - 1.0) / (e + 1.0)) * np.tan(nu / 2.0))
        return (e * np.sinh(F) - F) / np.sqrt(mu / (-a) ** 3)
    raise ValueError("Parabolic orbits are not supported")


def trueAnomalyAtRadius(radius, e, p):
    """
    Return the true anomaly at which a conic reaches a radius

    Parameters
    ----------
    radius : float
        Target radius
    e : float
        Eccentricity (non-zero)
    p : float
        Semi-latus rectum h^2 / mu

    Returns
    -------
    nu : float
        True anomaly in [0, pi] on the outbound branch (the inbound branch is -nu), or NaN if the conic never reaches
        the radius
    """
    cos_nu = (p / radius - 1.0) / e
    return np.arccos(cos_nu) if abs(cos_nu) <= 1.0 else np.nan


def timeToRadius(state, radius, mu, outbound=True):
    """
    Time of flight until a state next reaches a radius

    Parameters
    ----------
    state : array_like
        6-vector [r, v] (not on a circular orbit)
    radius : float
        Target radius
    mu : float
        Gravitational parameter
    outbound : bool
        Crossing moving away from the central body (True) or toward it (False)

    Returns
    -------
    dt : float
        Time of flight in [0, period), or NaN if the radius is never reached on that branch in the future (outside
        [periapsis, apoapsis], or behind on an open orbit)
    """
    state = np.asarray(state, dtype=float)
    h = np.linalg.norm(np.cross(state[0:3], state[3:6]))
    e = np.linalg.norm(eccentricityVector(state, mu))
    a = semiMajorAxis(state, mu)
    nu = trueAnomalyAtRadius(radius, e, h**2 / mu)
    if np.isnan(nu):
        return np.nan
    dt = timeFromPeriapsis(nu if outbound else -nu, e, a, mu) - timeSincePeriapsis(state, mu)
    if dt < 0.0:
        dt = dt + orbitalPeriod(state, mu) if e < 1.0 else np.nan
    return dt


def orbitalPeriod(state, mu):
    """
    Orbital period of an elliptic orbit

    Parameters
    ----------
    state : array_like
        6-vector [r, v]
    mu : float
        Gravitational parameter

    Returns
    -------
    period : float
        2 pi sqrt(a^3 / mu), or inf for open orbits
    """
    a = semiMajorAxis(state, mu)
    return np.inf if a <= 0.0 else 2.0 * np.pi * np.sqrt(a**3 / mu)


def stumpffC(z):
    """
    Stumpff function C(z)

    Parameters
    ----------
    z : float
        Argument alpha * chi^2

    Returns
    -------
    c : float
        C(z)
    """
    if z > 1e-6:
        return (1.0 - np.cos(np.sqrt(z))) / z
    if z < -1e-6:
        return (np.cosh(np.sqrt(-z)) - 1.0) / (-z)
    return 1.0 / 2.0 - z / 24.0 + z**2 / 720.0


def stumpffS(z):
    """
    Stumpff function S(z)

    Parameters
    ----------
    z : float
        Argument alpha * chi^2

    Returns
    -------
    s : float
        S(z)
    """
    if z > 1e-6:
        sz = np.sqrt(z)
        return (sz - np.sin(sz)) / sz**3
    if z < -1e-6:
        sz = np.sqrt(-z)
        return (np.sinh(sz) - sz) / sz**3
    return 1.0 / 6.0 - z / 120.0 + z**2 / 5040.0


def keplerPropagate(state, dt, mu, tol=1e-12, max_iter=100):
    """
    Propagate a two-body state with the universal-variable formulation (valid for all conic types)

    Use this instead of asset_asrl.Astro.propagate_cartesian: in asset_asrl 0.5.1 and 0.5.2 that function returns
    incorrect states for hyperbolas, and intermittently for highly eccentric ellipses such as translunar transfers
    (errors of km to 1e8 km at isolated times of flight, checked against numerical integration).

    Parameters
    ----------
    state : array_like
        6-vector [r, v] at the initial time
    dt : float
        Time of flight (may be negative)
    mu : float
        Gravitational parameter
    tol : float
        Convergence tolerance on the universal anomaly residual, relative to sqrt(mu) * |dt|
    max_iter : int
        Maximum Newton iterations

    Returns
    -------
    state_f : np.ndarray
        6-vector [r, v] after dt
    """
    state = np.asarray(state, dtype=float)
    if dt == 0.0:
        return state[0:6].copy()

    r0, v0 = state[0:3], state[3:6]
    r0n = np.linalg.norm(r0)
    v0n2 = np.dot(v0, v0)
    rdotv = np.dot(r0, v0)
    sqmu = np.sqrt(mu)
    alpha = 2.0 / r0n - v0n2 / mu  # 1/a

    # Initial guess (Vallado, Algorithm 8)
    if alpha > 1e-9:
        chi = sqmu * dt * alpha
    elif alpha < -1e-9:
        a = 1.0 / alpha
        arg = (-2.0 * mu * alpha * dt) / (rdotv + np.sign(dt) * np.sqrt(-mu * a) * (1.0 - r0n * alpha))
        chi = np.sign(dt) * np.sqrt(-a) * np.log(arg) if arg > 0.0 else sqmu * dt / r0n
    else:
        chi = sqmu * dt / r0n

    def kepler(chi):
        z = alpha * chi**2
        C, S = stumpffC(z), stumpffS(z)
        r = chi**2 * C + rdotv / sqmu * chi * (1.0 - z * S) + r0n * (1.0 - z * C)
        F = rdotv / sqmu * chi**2 * C + (1.0 - r0n * alpha) * chi**3 * S + r0n * chi - sqmu * dt
        return F, r

    # F(chi) is monotonically increasing (dF/dchi = r > 0) and F(0) = -sqrt(mu) dt, so bracket the root on the side
    # of zero given by the sign of dt, then use Newton steps that fall back to bisection when they leave the bracket.
    # Plain Newton can diverge for highly eccentric orbits (e.g. translunar ellipses) and long times of flight.
    scale = max(sqmu * abs(dt), 1e-300)
    with np.errstate(over="ignore", invalid="ignore"):
        if dt > 0.0:
            lo, hi = 0.0, max(chi, sqmu * dt / r0n, 1e-12)
            while kepler(hi)[0] < 0.0:
                lo, hi = hi, 2.0 * hi
        else:
            lo, hi = min(chi, sqmu * dt / r0n, -1e-12), 0.0
            while kepler(lo)[0] > 0.0:
                lo, hi = 2.0 * lo, lo
        if not lo < chi < hi:
            chi = 0.5 * (lo + hi)

        for _ in range(max_iter):
            F, r = kepler(chi)
            if abs(F) < tol * scale:
                break
            if F < 0.0:
                lo = chi
            else:
                hi = chi
            chi_newton = chi - F / r
            chi = chi_newton if lo < chi_newton < hi else 0.5 * (lo + hi)
        else:
            raise RuntimeError("keplerPropagate: universal anomaly iteration did not converge")

    z = alpha * chi**2
    C, S = stumpffC(z), stumpffS(z)
    f = 1.0 - chi**2 / r0n * C
    g = dt - chi**3 / sqmu * S
    rf = f * r0 + g * v0
    rfn = np.linalg.norm(rf)
    fdot = sqmu / (rfn * r0n) * chi * (z * S - 1.0)
    gdot = 1.0 - chi**2 / rfn * C
    vf = fdot * r0 + gdot * v0

    return np.concatenate([rf, vf])


def vInfinityMagnitude(state, mu):
    """
    Hyperbolic excess speed

    Parameters
    ----------
    state : array_like
        6-vector [r, v] relative to the flyby body
    mu : float
        Gravitational parameter of the flyby body

    Returns
    -------
    v_inf : float
        sqrt(v^2 - 2 mu / r). Raises ValueError if the orbit is not hyperbolic.
    """
    energy = specificEnergy(state, mu)
    if energy <= 0.0:
        raise ValueError("State is not hyperbolic relative to this body (energy <= 0)")
    return np.sqrt(2.0 * energy)


def vInfinityVectors(state, mu):
    """
    Incoming and outgoing hyperbolic excess velocity vectors

    Uses v_inf = (mu / h) sqrt(e^2 - 1) / e * (+/- e_hat + sqrt(e^2 - 1) q_hat), with q_hat = h_hat x e_hat,
    which is the conic velocity evaluated at the asymptotic true anomalies -/+ arccos(-1 / e).

    Parameters
    ----------
    state : array_like
        6-vector [r, v] relative to the flyby body (any point on the hyperbola)
    mu : float
        Gravitational parameter of the flyby body

    Returns
    -------
    v_inf_in, v_inf_out : tuple of np.ndarray
        Incoming (approach asymptote) and outgoing (departure asymptote) excess velocity vectors
    """
    state = np.asarray(state, dtype=float)
    h_vec = np.cross(state[0:3], state[3:6])
    h = np.linalg.norm(h_vec)
    e_vec = eccentricityVector(state, mu)
    e = np.linalg.norm(e_vec)
    if e <= 1.0:
        raise ValueError("State is not hyperbolic relative to this body (e <= 1)")
    e_hat = e_vec / e
    q_hat = np.cross(h_vec / h, e_hat)
    k = mu / h * np.sqrt(e**2 - 1.0) / e
    v_inf_in = k * (e_hat + np.sqrt(e**2 - 1.0) * q_hat)
    v_inf_out = k * (-e_hat + np.sqrt(e**2 - 1.0) * q_hat)
    return v_inf_in, v_inf_out


def hyperbolicTurnAngle(v_inf, rp, mu):
    """
    Flyby turn angle (angle between incoming and outgoing v-infinity vectors)

    Parameters
    ----------
    v_inf : float
        Hyperbolic excess speed
    rp : float
        Periapsis radius
    mu : float
        Gravitational parameter of the flyby body

    Returns
    -------
    delta : float
        Turn angle in radians, 2 arcsin(1 / e) with e = 1 + rp v_inf^2 / mu
    """
    return 2.0 * np.arcsin(1.0 / (1.0 + rp * v_inf**2 / mu))


def periapsisFromTurnAngle(v_inf, delta, mu):
    """
    Flyby periapsis radius that produces a given turn angle

    Parameters
    ----------
    v_inf : float
        Hyperbolic excess speed
    delta : float
        Turn angle in radians, in (0, pi)
    mu : float
        Gravitational parameter of the flyby body

    Returns
    -------
    rp : float
        Periapsis radius mu / v_inf^2 (1 / sin(delta / 2) - 1)
    """
    return mu / v_inf**2 * (1.0 / np.sin(delta / 2.0) - 1.0)


def bPlane(state, mu, ref_axis=(0.0, 0.0, 1.0)):
    """
    B-plane targeting parameters of a hyperbolic approach

    S_hat is along the incoming v-infinity, T_hat = S_hat x ref_axis (normalized), R_hat = S_hat x T_hat, and the
    B vector is S_hat x h / v_inf (from the body center to the incoming asymptote, |B| = h / v_inf).

    Parameters
    ----------
    state : array_like
        6-vector [r, v] relative to the flyby body
    mu : float
        Gravitational parameter of the flyby body
    ref_axis : array_like
        Reference direction used to define T_hat (default +z, e.g. the body's pole or the ecliptic normal)

    Returns
    -------
    bp : dict
        Keys: "B" (vector), "BdotT", "BdotR", "Bmag", "theta" (angle of B from T toward R, rad),
        "S_hat", "T_hat", "R_hat", "v_inf"
    """
    state = np.asarray(state, dtype=float)
    v_inf_in, _ = vInfinityVectors(state, mu)
    v_inf = np.linalg.norm(v_inf_in)
    S_hat = v_inf_in / v_inf
    T_hat = np.cross(S_hat, np.asarray(ref_axis, dtype=float))
    T_hat /= np.linalg.norm(T_hat)
    R_hat = np.cross(S_hat, T_hat)
    h_vec = np.cross(state[0:3], state[3:6])
    B = np.cross(S_hat, h_vec) / v_inf
    BdotT, BdotR = np.dot(B, T_hat), np.dot(B, R_hat)
    return {
        "B": B,
        "BdotT": BdotT,
        "BdotR": BdotR,
        "Bmag": np.linalg.norm(B),
        "theta": np.arctan2(BdotR, BdotT),
        "S_hat": S_hat,
        "T_hat": T_hat,
        "R_hat": R_hat,
        "v_inf": v_inf,
    }


def sphereOfInfluence(a, mu_small, mu_large):
    """
    Laplace sphere of influence radius

    Parameters
    ----------
    a : float
        Distance between the two bodies (semi-major axis of the smaller body's orbit)
    mu_small : float
        Gravitational parameter of the smaller body
    mu_large : float
        Gravitational parameter of the larger body

    Returns
    -------
    r_soi : float
        a (mu_small / mu_large)^(2/5)
    """
    return a * (mu_small / mu_large) ** 0.4


def hohmannTransfer(r1, r2, mu):
    """
    Hohmann transfer between coplanar circular orbits

    Parameters
    ----------
    r1 : float
        Initial circular orbit radius
    r2 : float
        Final circular orbit radius
    mu : float
        Gravitational parameter

    Returns
    -------
    dv1, dv2, tof : tuple of float
        Departure delta-V, arrival delta-V (both magnitudes), and transfer time (half the transfer ellipse period)
    """
    a_t = 0.5 * (r1 + r2)
    dv1 = abs(np.sqrt(mu * (2.0 / r1 - 1.0 / a_t)) - np.sqrt(mu / r1))
    dv2 = abs(np.sqrt(mu / r2) - np.sqrt(mu * (2.0 / r2 - 1.0 / a_t)))
    tof = np.pi * np.sqrt(a_t**3 / mu)
    return dv1, dv2, tof


def insertionDeltaV(c3, rp, mu, ecc=0.0):
    """
    Delta-V of a tangential burn at periapsis from an approach orbit into a captured orbit with the same periapsis

    Parameters
    ----------
    c3 : float
        Approach orbit's C3 = 2 x specific energy = v_inf^2 (negative for an already-bound approach)
    rp : float
        Periapsis radius
    mu : float
        Gravitational parameter
    ecc : float
        Eccentricity of the final orbit (0 for circular)

    Returns
    -------
    dv : float
        sqrt(c3 + 2 mu / rp) - sqrt(mu (1 + ecc) / rp)
    """
    return np.sqrt(c3 + 2.0 * mu / rp) - np.sqrt(mu * (1.0 + ecc) / rp)
