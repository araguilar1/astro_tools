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
lambert                  : Lambert's problem (Izzo 2015), zero or multiple revolutions, low- or high-energy branch
lambertGrid              : vectorized zero-revolution Lambert solver for many problems at once (porkchop grids)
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


# Lambert's problem: D. Izzo, "Revisiting Lambert's problem", Celestial Mechanics and Dynamical Astronomy 121 (2015),
# following the reference implementation in ESA's pykep/kep3 (lambert_problem.cpp). Nondimensional time of flight
# T = sqrt(2 mu / s^3) tof, with s the semi-perimeter of the triangle (r1, r2, chord c), and lambda^2 = 1 - c / s.
# The unknown x satisfies x^2 = 1 - a_min / a (a_min = s / 2): x in (-1, 1) for ellipses (x = 0 is the minimum-energy
# ellipse), x = 1 parabolic, x > 1 hyperbolic. For zero revolutions T(x) decreases monotonically; for N >= 1 it has a
# single minimum T_min(N) at x_min, with a left branch (x < x_min) and a right branch (x > x_min).

_LAMBERT_X_TOL = 1e-12
_LAMBERT_MAX_ITER = 30


def _lambertGeometry(r1, r2, prograde):
    """Return the Izzo geometry (norms, semi-perimeter, lambda, radial and tangential unit vectors) of (n, 3) arrays."""
    r1n = np.linalg.norm(r1, axis=-1)
    r2n = np.linalg.norm(r2, axis=-1)
    c = np.linalg.norm(r2 - r1, axis=-1)
    s = 0.5 * (r1n + r2n + c)
    ir1 = r1 / r1n[:, None]
    ir2 = r2 / r2n[:, None]
    ih = np.cross(ir1, ir2)
    ih = ih / np.linalg.norm(ih, axis=-1)[:, None]
    lam = np.sqrt(np.clip(1.0 - c / s, 0.0, 1.0))
    it1 = np.cross(ih, ir1)
    it2 = np.cross(ih, ir2)
    it1 = it1 / np.linalg.norm(it1, axis=-1)[:, None]
    it2 = it2 / np.linalg.norm(it2, axis=-1)[:, None]
    # The short way (lambda > 0) has angular momentum along ih. Flip to the long way when that is not the requested
    # direction relative to +z: h_z > 0 for prograde, h_z < 0 for retrograde.
    sign = np.where(ih[:, 2] < 0.0, -1.0, 1.0)
    if not prograde:
        sign = -sign
    return r1n, r2n, c, s, sign * lam, ir1, ir2, sign[:, None] * it1, sign[:, None] * it2


def _hypergeometricF(z, tol=1e-11):
    """Return the hypergeometric function 2F1(3, 1, 5/2, z) by its series (|z| small near the parabola)."""
    total = np.ones_like(z)
    term = np.ones_like(z)
    for j in range(200):
        term = term * (3.0 + j) * (1.0 + j) / (2.5 + j) * z / (j + 1.0)
        total = total + term
        if not np.any(np.abs(term) > tol):
            break
    return total


def _lambertTof(x, lam, n):
    """Return the nondimensional time of flight T(x) for arrays x, lambda, and revolution counts n."""
    x, lam, n = (np.asarray(arr, dtype=float) for arr in np.broadcast_arrays(x, lam, n))
    tof = np.empty_like(x)
    dist = np.abs(x - 1.0)
    lagrange = (dist < 0.2) & (dist > 0.01)
    battin = dist <= 0.01
    lancaster = ~(lagrange | battin)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        if np.any(lagrange):
            xl, ll, nl = x[lagrange], lam[lagrange], n[lagrange]
            a = 1.0 / (1.0 - xl * xl)
            sgn = np.where(ll < 0.0, -1.0, 1.0)
            ell = a > 0.0
            res = np.empty_like(xl)
            ae, xe = a[ell], xl[ell]
            alfa = 2.0 * np.arccos(xe)
            beta = sgn[ell] * 2.0 * np.arcsin(np.sqrt(ll[ell] ** 2 / ae))
            res[ell] = ae * np.sqrt(ae) * ((alfa - np.sin(alfa)) - (beta - np.sin(beta)) + 2.0 * np.pi * nl[ell]) / 2.0
            ah, xh = a[~ell], xl[~ell]
            alfa = 2.0 * np.arccosh(xh)
            beta = sgn[~ell] * 2.0 * np.arcsinh(np.sqrt(-(ll[~ell] ** 2) / ah))
            res[~ell] = -ah * np.sqrt(-ah) * ((beta - np.sinh(beta)) - (alfa - np.sinh(alfa))) / 2.0
            tof[lagrange] = res
        if np.any(battin):
            xb, lb, nb = x[battin], lam[battin], n[battin]
            e_b = xb * xb - 1.0
            z = np.sqrt(1.0 + lb * lb * e_b)
            eta = z - lb * xb
            q = 4.0 / 3.0 * _hypergeometricF(0.5 * (1.0 - lb - xb * eta))
            tof[battin] = (eta**3 * q + 4.0 * lb * eta) / 2.0 + nb * np.pi / np.abs(e_b) ** 1.5
        if np.any(lancaster):
            xc, lc, nc = x[lancaster], lam[lancaster], n[lancaster]
            e_c = xc * xc - 1.0
            y = np.sqrt(np.abs(e_c))
            z = np.sqrt(1.0 + lc * lc * e_c)
            g = xc * z - lc * e_c
            d = np.where(
                e_c < 0.0,
                nc * np.pi + np.arccos(np.clip(g, -1.0, 1.0)),
                np.log(y * (z - lc * xc) + g),
            )
            tof[lancaster] = (xc - lc * z - d / y) / e_c
    return tof


def _lambertTofDerivatives(x, tof, lam):
    """Return dT/dx, d2T/dx2, d3T/dx3 at x, given T(x) (Izzo 2015, eq. 22)."""
    l2 = lam * lam
    l3 = l2 * lam
    umx2 = 1.0 - x * x
    y = np.sqrt(1.0 - l2 * umx2)
    dt = (3.0 * tof * x - 2.0 + 2.0 * l3 * x / y) / umx2
    ddt = (3.0 * tof + 5.0 * x * dt + 2.0 * (1.0 - l2) * l3 / y**3) / umx2
    dddt = (7.0 * x * ddt + 8.0 * dt - 6.0 * (1.0 - l2) * l2 * l3 * x / y**5) / umx2
    return dt, ddt, dddt


def _lambertHouseholder(t_target, x0, lam, n, tol=_LAMBERT_X_TOL, max_iter=_LAMBERT_MAX_ITER):
    """Solve T(x) = t_target by Householder iterations, vectorized; return x and a converged mask."""
    x = np.array(x0, dtype=float)
    lam = np.broadcast_to(lam, x.shape)
    n = np.broadcast_to(n, x.shape)
    t_target = np.broadcast_to(t_target, x.shape)
    active = np.flatnonzero(np.isfinite(x))
    converged = np.zeros(x.shape, dtype=bool)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        for _ in range(max_iter):
            if active.size == 0:
                break
            xa, la = x[active], lam[active]
            tof = _lambertTof(xa, la, n[active])
            dt, ddt, dddt = _lambertTofDerivatives(xa, tof, la)
            delta = tof - t_target[active]
            dt2 = dt * dt
            x_new = xa - delta * (dt2 - delta * ddt / 2.0) / (dt * (dt2 - delta * ddt) + dddt * delta * delta / 6.0)
            err = np.abs(x_new - xa)
            x[active] = x_new
            done = err <= tol
            converged[active[done]] = True
            active = active[~done & np.isfinite(x_new)]
    converged &= np.isfinite(x)
    # Guard against convergence onto a spurious point: the time of flight must match
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        residual = np.abs(_lambertTof(x, lam, n) - t_target)
    converged &= residual <= 1e-8 * np.maximum(t_target, 1.0)
    return x, converged


def _lambertGuessZeroRev(t, lam):
    """Return Izzo's initial guess for the zero-revolution x (eq. 30)."""
    lam2 = lam * lam
    t00 = np.arccos(lam) + lam * np.sqrt(1.0 - lam2)
    t1 = 2.0 / 3.0 * (1.0 - lam2 * lam)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        x_long = -(t - t00) / (t - t00 + 4.0)
        x_short = t1 * (t1 - t) / (0.4 * (1.0 - lam2 * lam2 * lam) * t) + 1.0
        x_mid = (t / t00) ** (np.log(2.0) / np.log(t1 / t00)) - 1.0
    return np.where(t >= t00, x_long, np.where(t <= t1, x_short, x_mid))


def _lambertMinimumTof(lam, revs):
    """Return x_min and T_min of the revs-revolution time-of-flight curve, by Halley iterations from x = 0."""
    lam = np.atleast_1d(lam)
    x = np.zeros_like(lam)
    tof = _lambertTof(x, lam, revs)
    for _ in range(30):
        dt, ddt, dddt = _lambertTofDerivatives(x, tof, lam)
        x_new = x - dt * ddt / (ddt * ddt - dt * dddt / 2.0) if np.all(dt != 0.0) else x
        done = np.all(np.abs(x_new - x) < 1e-13)
        x = x_new
        tof = _lambertTof(x, lam, revs)
        if done:
            break
    return x, tof


def _lambertVelocities(x, mu, r1n, r2n, c, s, lam, ir1, ir2, it1, it2):
    """Return the terminal velocities (n, 3) from the solved x (Izzo 2015, Algorithm 1)."""
    gamma = np.sqrt(mu * s / 2.0)
    rho = (r1n - r2n) / c
    sigma = np.sqrt(np.clip(1.0 - rho * rho, 0.0, None))
    lam2 = lam * lam
    y = np.sqrt(1.0 - lam2 + lam2 * x * x)
    vr1 = gamma * ((lam * y - x) - rho * (lam * y + x)) / r1n
    vr2 = -gamma * ((lam * y - x) + rho * (lam * y + x)) / r2n
    vt = gamma * sigma * (y + lam * x)
    v1 = vr1[:, None] * ir1 + (vt / r1n)[:, None] * it1
    v2 = vr2[:, None] * ir2 + (vt / r2n)[:, None] * it2
    return v1, v2


def lambert(r1, r2, tof, mu, prograde=True, revs=0, low_path=True):
    """
    Solve Lambert's problem with Izzo's algorithm (zero or multiple complete revolutions)

    D. Izzo, "Revisiting Lambert's problem", Celest. Mech. Dyn. Astr. 121 (2015) 1-15, following ESA's pykep reference
    implementation: Householder iterations on x (with x^2 = 1 - a_min / a) for the nondimensional time of flight
    T = sqrt(2 mu / s^3) tof, using Battin's series near the parabola, Lagrange's closed form near it, and Lancaster's
    expression elsewhere. Elliptic, parabolic, and hyperbolic transfers are all handled.

    The transfer plane is the plane of r1 and r2, so a transfer of exactly 180 deg (r1 and r2 anti-parallel) is
    singular and raises ValueError; near-180 deg transfers work, but the plane (and the out-of-plane velocity) is then
    ill-conditioned.

    Parameters
    ----------
    r1 : array_like
        Initial position (3,)
    r2 : array_like
        Final position (3,)
    tof : float
        Time of flight (> 0)
    mu : float
        Gravitational parameter
    prograde : bool
        True for a transfer with angular momentum along +z of the frame (h_z > 0), False for h_z < 0 (retrograde). The
        transfer angle is in (0, 180) deg or (180, 360) deg accordingly, as in Izzo/pykep. When r1 x r2 has no z
        component, the short way is taken as prograde.
    revs : int
        Number of complete revolutions (0, 1, 2, ...)
    low_path : bool
        For revs >= 1 there are two solutions with the same time of flight. True (default) returns the low-energy
        solution: smaller semi-major axis and smaller departure speed, Izzo's left branch (x < x_min). False returns the
        high-energy solution: larger semi-major axis, the right branch (x > x_min). (This is the opposite of the
        poliastro/lamberthub `low_path` flag, which selects the larger x.) Ignored for revs = 0.

    Returns
    -------
    v1, v2 : tuple of np.ndarray
        Velocities (3,) at r1 and at r2

    Raises
    ------
    ValueError
        If tof or mu is not positive, r1 and r2 are collinear (the transfer plane is undefined), or no solution with
        revs revolutions exists (tof below that branch's minimum time of flight)
    RuntimeError
        If the iterations do not converge
    """
    r1 = np.asarray(r1, dtype=float).reshape(1, 3)
    r2 = np.asarray(r2, dtype=float).reshape(1, 3)
    revs = int(revs)
    if not tof > 0.0:
        raise ValueError("lambert: the time of flight must be positive")
    if not mu > 0.0:
        raise ValueError("lambert: the gravitational parameter must be positive")
    if revs < 0:
        raise ValueError("lambert: revs must be a non-negative integer")
    with np.errstate(invalid="ignore", divide="ignore"):
        geometry = _lambertGeometry(r1, r2, prograde)
    r1n, r2n, c, s, lam = geometry[:5]
    if not (np.all(np.isfinite(geometry[-1])) and c[0] > 0.0):
        raise ValueError("lambert: r1 and r2 are collinear (0 or 180 deg transfer), so the transfer plane is undefined")
    t = np.sqrt(2.0 * mu / s**3) * tof

    if revs == 0:
        x0 = _lambertGuessZeroRev(t, lam)
        x, ok = _lambertHouseholder(t, x0, lam, 0)
    else:
        x_min, t_min = _lambertMinimumTof(lam, revs)
        if t[0] < t_min[0]:
            tof_min = t_min[0] / np.sqrt(2.0 * mu / s[0] ** 3)
            raise ValueError(
                f"lambert: no {revs}-revolution solution, the time of flight {tof:.6g} is below {tof_min:.6g}"
            )
        # Izzo's initial guesses (eq. 31): left branch (low energy) and right branch (high energy)
        if low_path:
            tmp = ((revs * np.pi + np.pi) / (8.0 * t)) ** (2.0 / 3.0)
        else:
            tmp = (8.0 * t / (revs * np.pi)) ** (2.0 / 3.0)
        x, ok = _lambertHouseholder(t, (tmp - 1.0) / (tmp + 1.0), lam, revs)
        on_branch = x[0] < x_min[0] if low_path else x[0] > x_min[0]
        if not (ok[0] and on_branch):
            x, ok = _lambertBisect(t, lam, revs, x_min, right=not low_path)
    if not ok[0]:
        raise RuntimeError("lambert: the iterations did not converge")
    v1, v2 = _lambertVelocities(x, mu, *geometry)
    return v1[0], v2[0]


def _lambertBisect(t, lam, revs, x_min, right):
    """Fallback for a multi-revolution branch: bisect T(x) = t on (x_min, 1) (right) or (-1, x_min) (left)."""
    lo, hi = (x_min.copy(), np.ones_like(x_min)) if right else (-np.ones_like(x_min), x_min.copy())
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        above = _lambertTof(mid, lam, revs) > t
        # T increases away from x_min on both branches
        if right:
            hi = np.where(above, mid, hi)
            lo = np.where(above, lo, mid)
        else:
            lo = np.where(above, mid, lo)
            hi = np.where(above, hi, mid)
        if np.all(hi - lo < 1e-15):
            break
    x = 0.5 * (lo + hi)
    ok = np.abs(_lambertTof(x, lam, revs) - t) <= 1e-8 * np.maximum(t, 1.0)
    return x, ok


def lambertGrid(r1, r2, tof, mu, prograde=True):
    """
    Solve many zero-revolution Lambert problems at once (vectorized Izzo algorithm, e.g. for porkchop plots)

    Same algorithm and conventions as `lambert` with revs = 0, with the Householder iterations vectorized over the
    problems. Problems that fail (non-positive time of flight, collinear r1 and r2, no convergence) give NaN.

    Parameters
    ----------
    r1 : array_like
        Initial positions (n, 3), or (3,) shared by all problems
    r2 : array_like
        Final positions (n, 3), or (3,) shared by all problems
    tof : array_like
        Times of flight (n,), or a scalar shared by all problems
    mu : float
        Gravitational parameter
    prograde : bool
        True for transfers with angular momentum along +z (h_z > 0), False for h_z < 0

    Returns
    -------
    v1, v2 : tuple of np.ndarray
        Velocities (n, 3) at r1 and at r2, NaN where the problem has no solution or did not converge
    """
    r1 = np.atleast_2d(np.asarray(r1, dtype=float))
    r2 = np.atleast_2d(np.asarray(r2, dtype=float))
    tof = np.atleast_1d(np.asarray(tof, dtype=float))
    n = max(r1.shape[0], r2.shape[0], tof.shape[0])
    r1 = np.broadcast_to(r1, (n, 3))
    r2 = np.broadcast_to(r2, (n, 3))
    tof = np.broadcast_to(tof, (n,))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        geometry = _lambertGeometry(r1, r2, prograde)
        s, lam = geometry[3], geometry[4]
        t = np.sqrt(2.0 * mu / s**3) * tof
        x0 = _lambertGuessZeroRev(t, lam)
        x0 = np.where((tof > 0.0) & (geometry[2] > 0.0) & np.isfinite(geometry[-1][:, 0]), x0, np.nan)
        x, ok = _lambertHouseholder(t, x0, lam, 0)
        v1, v2 = _lambertVelocities(x, mu, *geometry)
    v1[~ok] = np.nan
    v2[~ok] = np.nan
    return v1, v2
