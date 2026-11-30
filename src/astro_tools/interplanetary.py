"""
interplanetary.py

Interplanetary trajectory design building blocks. Pure numpy, no ASSET or SPICE dependency.

Units are SI (m, m/s, s, m^3/s^2) and epochs are TDB Julian dates. Heliocentric states are in the equatorial J2000
frame (the axes of SPICE's "J2000"/ICRF), so they compare directly with DE440 states from SPICE.

Constants
---------
AU                     : astronomical unit (IAU 2012), m
MU_SUN                 : Sun gravitational parameter (DE440, gm_de440.tpc), m^3/s^2
OBLIQUITY_J2000        : obliquity of the ecliptic at J2000 (84381.448 arcsec), rad
ECLIPTIC_POLE          : J2000 ecliptic pole in equatorial J2000 axes (unit vector)
PLANET_ELEMENTS        : JPL approximate Keplerian elements and rates (Standish, Table 1, 1800 AD - 2050 AD)
TABLE1_JD_RANGE        : TDB Julian date range over which Table 1 was fit

Functions
---------
approximatePlanetState : heliocentric planet state from JPL's approximate Keplerian elements (Table 1)
porkchopGrid           : departure/arrival grid of zero-revolution Lambert transfers (C3, v-infinity)
poweredFlyby           : periapsis radius and delta-V of a powered gravity assist joining two v-infinity vectors
"""

import numpy as np

from .two_body import lambertGrid

AU = 149597870700.0
MU_SUN = 1.3271244004127942e20
OBLIQUITY_J2000 = np.deg2rad(84381.448 / 3600.0)
ECLIPTIC_POLE = np.array([0.0, -np.sin(OBLIQUITY_J2000), np.cos(OBLIQUITY_J2000)])
J2000_JD = 2451545.0
DAY_S = 86400.0
JULIAN_CENTURY_DAYS = 36525.0

# E. M. Standish, "Keplerian Elements for Approximate Positions of the Major Planets", JPL Solar System Dynamics,
# https://ssd.jpl.nasa.gov/planets/approx_pos.html, Table 1 (mean ecliptic and equinox of J2000, valid 1800 AD - 2050
# AD). Per planet: (a [au], e [-], I [deg], L [deg], long. perihelion [deg], long. ascending node [deg]) at J2000 and
# their rates per Julian century. "EARTH" is the table's EM Bary (Earth-Moon barycenter).
PLANET_ELEMENTS = {
    "MERCURY": (
        (0.38709927, 0.20563593, 7.00497902, 252.25032350, 77.45779628, 48.33076593),
        (0.00000037, 0.00001906, -0.00594749, 149472.67411175, 0.16047689, -0.12534081),
    ),
    "VENUS": (
        (0.72333566, 0.00677672, 3.39467605, 181.97909950, 131.60246718, 76.67984255),
        (0.00000390, -0.00004107, -0.00078890, 58517.81538729, 0.00268329, -0.27769418),
    ),
    "EARTH": (
        (1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0),
        (0.00000562, -0.00004392, -0.01294668, 35999.37244981, 0.32327364, 0.0),
    ),
    "MARS": (
        (1.52371034, 0.09339410, 1.84969142, -4.55343205, -23.94362959, 49.55953891),
        (0.00001847, 0.00007882, -0.00813131, 19140.30268499, 0.44441088, -0.29257343),
    ),
    "JUPITER": (
        (5.20288700, 0.04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909),
        (-0.00011607, -0.00013253, -0.00183714, 3034.74612775, 0.21252668, 0.20469106),
    ),
    "SATURN": (
        (9.53667594, 0.05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448),
        (-0.00125060, -0.00050991, 0.00193609, 1222.49362201, -0.41897216, -0.28867794),
    ),
    "URANUS": (
        (19.18916464, 0.04725744, 0.77263783, 313.23810451, 170.95427630, 74.01692503),
        (-0.00196176, -0.00004397, -0.00242939, 428.48202785, 0.40805281, 0.04240589),
    ),
    "NEPTUNE": (
        (30.06992276, 0.00859048, 1.77004347, -55.12002969, 44.96476227, 131.78422574),
        (0.00026291, 0.00005105, 0.00035372, 218.45945325, -0.32241464, -0.00508664),
    ),
}

TABLE1_JD_RANGE = (2378496.5, 2470172.5)  # 1800-01-01 to 2051-01-01

_PLANET_ALIASES = {
    "EM BARY": "EARTH",
    "EMB": "EARTH",
    "EARTH-MOON BARYCENTER": "EARTH",
    "EARTH MOON BARYCENTER": "EARTH",
}


def _planetKey(planet):
    """Return the PLANET_ELEMENTS key for a case-insensitive planet name or "<PLANET> BARYCENTER" alias."""
    name = " ".join(str(planet).upper().split())
    name = _PLANET_ALIASES.get(name, name)
    if name.endswith(" BARYCENTER"):
        name = name[: -len(" BARYCENTER")]
    if name not in PLANET_ELEMENTS:
        raise ValueError(f"Unknown planet {planet!r}; expected one of {', '.join(PLANET_ELEMENTS)}")
    return name


def _solveKeplerElliptic(mean_anomaly, ecc, tol=1e-14, max_iter=50):
    """Solve M = E - e sin E for E (radians, vectorized) by Newton iterations from E0 = M + e sin M."""
    ecc_anomaly = mean_anomaly + ecc * np.sin(mean_anomaly)
    for _ in range(max_iter):
        delta = (mean_anomaly - (ecc_anomaly - ecc * np.sin(ecc_anomaly))) / (1.0 - ecc * np.cos(ecc_anomaly))
        ecc_anomaly = ecc_anomaly + delta
        if np.all(np.abs(delta) <= tol):
            break
    return ecc_anomaly


def approximatePlanetState(planet, jd, mu_sun=None):
    """
    Heliocentric state of a planet from JPL's approximate Keplerian elements (Standish, Table 1)

    Follows the algorithm of https://ssd.jpl.nasa.gov/planets/approx_pos.html with the elements and rates of Table 1
    (fit to 1800 AD - 2050 AD, `TABLE1_JD_RANGE`; the elements are not valid outside it). Elements a, e, I, L, varpi,
    Omega are evaluated at T = (jd - 2451545) / 36525 centuries; omega = varpi - Omega and M = L - varpi (wrapped to
    [-pi, pi]; Table 1 has no b, c, s, f terms); Kepler's equation is solved by Newton iterations; the perifocal
    position is rotated by R_z(-Omega) R_x(-I) R_z(-omega) to the J2000 ecliptic, then by the obliquity
    (84381.448 arcsec) to the equatorial J2000 frame.

    The page gives nominal errors in heliocentric longitude, latitude, and distance of 15", 1", 1000 km (Mercury),
    20", 1", 4000 km (Venus), 20", 8", 6000 km (EM barycenter), 40", 2", 25000 km (Mars), 400", 10", 600000 km
    (Jupiter), 600", 25", 1.5e6 km (Saturn), 50", 2", 1e6 km (Uranus), and 10", 1", 2e5 km (Neptune). Use it for
    preliminary design (porkchop plots, flyby sequences), then re-solve with an ephemeris.

    Velocity is the time derivative of the conic position with the slowly varying elements held fixed: dE/dt =
    n / (1 - e cos E). By default n is the table's mean-longitude rate dL/dt, which is consistent with the fitted
    positions (it includes the planet's own mass and the fit's slow apsidal motion); the Keplerian sqrt(mu_sun / a^3)
    omits the planet's mass (5e-4 relative for Jupiter, about 6 m/s).

    Parameters
    ----------
    planet : str
        MERCURY, VENUS, EARTH, MARS, JUPITER, SATURN, URANUS, or NEPTUNE (case-insensitive). EARTH is the table's
        Earth-Moon barycenter (aliases "EARTH BARYCENTER", "EM BARY", "EMB"); "<PLANET> BARYCENTER" names are accepted
        for every planet (the table's orbits are of the planetary system barycenters).
    jd : float or array_like
        TDB Julian date(s)
    mu_sun : float, optional
        If given, the mean motion for the velocity is the Keplerian sqrt(mu_sun / a^3) instead of dL/dt (positions are
        unchanged). Use it only when the velocity must lie on a Keplerian conic about a Sun of that mu.

    Returns
    -------
    state : np.ndarray
        Heliocentric equatorial J2000 state [m, m/s], shape (6,) for a scalar jd or (n, 6) for an array
    """
    elements, rates = PLANET_ELEMENTS[_planetKey(planet)]
    jd = np.asarray(jd, dtype=float)
    scalar = jd.ndim == 0
    t = (np.atleast_1d(jd) - J2000_JD) / JULIAN_CENTURY_DAYS

    a = (elements[0] + rates[0] * t) * AU
    ecc = elements[1] + rates[1] * t
    inc = np.deg2rad(elements[2] + rates[2] * t)
    mean_long = elements[3] + rates[3] * t
    long_peri = elements[4] + rates[4] * t
    long_node = elements[5] + rates[5] * t
    argp = np.deg2rad(long_peri - long_node)
    node = np.deg2rad(long_node)
    mean_anomaly = np.deg2rad((mean_long - long_peri + 180.0) % 360.0 - 180.0)

    ecc_anomaly = _solveKeplerElliptic(mean_anomaly, ecc)
    n = np.deg2rad(rates[3]) / (JULIAN_CENTURY_DAYS * DAY_S) if mu_sun is None else np.sqrt(mu_sun / a**3)
    cos_e, sin_e = np.cos(ecc_anomaly), np.sin(ecc_anomaly)
    sqrt_1me2 = np.sqrt(1.0 - ecc**2)
    e_dot = n / (1.0 - ecc * cos_e)
    xp = a * (cos_e - ecc)
    yp = a * sqrt_1me2 * sin_e
    vxp = -a * sin_e * e_dot
    vyp = a * sqrt_1me2 * cos_e * e_dot

    # Perifocal to J2000 ecliptic (first two columns of R_z(-Omega) R_x(-I) R_z(-omega))
    cw, sw = np.cos(argp), np.sin(argp)
    co, so = np.cos(node), np.sin(node)
    ci, si = np.cos(inc), np.sin(inc)
    p_hat = np.stack([cw * co - sw * so * ci, cw * so + sw * co * ci, sw * si], axis=-1)
    q_hat = np.stack([-sw * co - cw * so * ci, -sw * so + cw * co * ci, cw * si], axis=-1)
    r_ecl = xp[:, None] * p_hat + yp[:, None] * q_hat
    v_ecl = vxp[:, None] * p_hat + vyp[:, None] * q_hat

    # J2000 ecliptic to equatorial J2000 (rotation about x by the obliquity)
    ce, se = np.cos(OBLIQUITY_J2000), np.sin(OBLIQUITY_J2000)
    rot = np.array([[1.0, 0.0, 0.0], [0.0, ce, -se], [0.0, se, ce]])
    state = np.concatenate([r_ecl @ rot.T, v_ecl @ rot.T], axis=-1)
    return state[0] if scalar else state


def porkchopGrid(dep_state, arr_state, jd_dep, jd_arr, mu=MU_SUN, prograde=True, tof_min_days=1.0, pole=None):
    """
    Zero-revolution Lambert transfers over a grid of departure and arrival epochs (porkchop plot data)

    Each grid point solves Lambert's problem (`two_body.lambertGrid`, Izzo's algorithm vectorized over the grid)
    between the departure body's position at jd_dep[i] and the arrival body's position at jd_arr[j]. The hyperbolic
    excess velocities are the transfer velocities minus the bodies' velocities.

    Parameters
    ----------
    dep_state : callable
        Departure body state, jd_array (n,) -> heliocentric states (n, 6) [m, m/s], e.g.
        ``lambda jd: approximatePlanetState("EARTH", jd)`` or an ephemeris lookup
    arr_state : callable
        Arrival body state, same signature
    jd_dep : array_like
        Departure TDB Julian dates (n_d,)
    jd_arr : array_like
        Arrival TDB Julian dates (n_a,)
    mu : float
        Central body gravitational parameter (default MU_SUN), m^3/s^2
    prograde : bool
        Transfers with angular momentum along `pole` (True) or against it (False)
    tof_min_days : float
        Grid points with a time of flight at or below this (days) are not solved (NaN)
    pole : array_like, optional
        Direction (3,) in the states' frame that defines prograde. Default: the J2000 ecliptic pole in equatorial
        J2000 axes, ECLIPTIC_POLE, so prograde means prograde about the ecliptic even on the steep near-180 deg ridge
        (the equatorial +z would pick the ecliptic-retrograde transfer there). Pass (0, 0, 1) for the frame's +z.

    Returns
    -------
    grid : dict
        "jd_dep" (n_d,), "jd_arr" (n_a,), "tof_days" (n_d, n_a), "v_inf_dep" (n_d, n_a, 3) and "v_inf_arr"
        (n_d, n_a, 3) [m/s], "c3" (n_d, n_a) [m^2/s^2] = |v_inf_dep|^2, "v_inf_dep_mag" and "v_inf_arr_mag" (n_d, n_a)
        [m/s]. Arrays are NaN where the time of flight is too short or Lambert fails.
    """
    jd_dep = np.atleast_1d(np.asarray(jd_dep, dtype=float))
    jd_arr = np.atleast_1d(np.asarray(jd_arr, dtype=float))
    x_dep = np.atleast_2d(dep_state(jd_dep))
    x_arr = np.atleast_2d(arr_state(jd_arr))
    n_d, n_a = jd_dep.size, jd_arr.size

    tof_days = jd_arr[None, :] - jd_dep[:, None]
    valid = tof_days > tof_min_days
    i_dep, i_arr = np.nonzero(valid)

    # Rotate so that the pole is +z (lambertGrid's prograde direction), solve, and rotate the velocities back
    z_hat = np.asarray(ECLIPTIC_POLE if pole is None else pole, dtype=float)
    z_hat = z_hat / np.linalg.norm(z_hat)
    x_hat = np.cross([0.0, 1.0, 0.0] if abs(z_hat[1]) < 0.9 else [1.0, 0.0, 0.0], z_hat)
    x_hat = x_hat / np.linalg.norm(x_hat)
    rot = np.stack([x_hat, np.cross(z_hat, x_hat), z_hat])  # rows: new axes in the states' frame

    v_inf_dep = np.full((n_d, n_a, 3), np.nan)
    v_inf_arr = np.full((n_d, n_a, 3), np.nan)
    if i_dep.size:
        r1 = x_dep[i_dep, :3] @ rot.T
        r2 = x_arr[i_arr, :3] @ rot.T
        v1, v2 = lambertGrid(r1, r2, tof_days[valid] * DAY_S, mu, prograde=prograde)
        v1, v2 = v1 @ rot, v2 @ rot
        v_inf_dep[valid] = v1 - x_dep[i_dep, 3:6]
        v_inf_arr[valid] = v2 - x_arr[i_arr, 3:6]

    v_inf_dep_mag = np.linalg.norm(v_inf_dep, axis=-1)
    return {
        "jd_dep": jd_dep,
        "jd_arr": jd_arr,
        "tof_days": np.where(valid, tof_days, np.nan),
        "v_inf_dep": v_inf_dep,
        "v_inf_arr": v_inf_arr,
        "c3": v_inf_dep_mag**2,
        "v_inf_dep_mag": v_inf_dep_mag,
        "v_inf_arr_mag": np.linalg.norm(v_inf_arr, axis=-1),
    }


def _flybyTurn(rp, v_in, v_out, mu):
    """Return the asymptote turn asin(1 / e_in) + asin(1 / e_out) of a flyby with periapsis radius rp."""
    return np.arcsin(1.0 / (1.0 + rp * v_in**2 / mu)) + np.arcsin(1.0 / (1.0 + rp * v_out**2 / mu))


def _periapsisDeltaV(rp, v_in, v_out, mu):
    """Return the tangential periapsis impulse |v_p,out - v_p,in| joining the two hyperbolas at rp."""
    with np.errstate(divide="ignore"):
        two_mu_rp = 2.0 * mu / rp
    return np.abs(np.sqrt(v_out**2 + two_mu_rp) - np.sqrt(v_in**2 + two_mu_rp))


def poweredFlyby(v_inf_in, v_inf_out, mu, r_min=None):
    """
    Powered gravity assist with a single tangential impulse at periapsis

    The incoming hyperbola (|v_inf_in|) and the outgoing one (|v_inf_out|) share the periapsis radius rp and plane;
    each turns the asymptote by asin(1 / e) with e = 1 + rp v_inf^2 / mu, so rp solves

        asin(1 / e_in) + asin(1 / e_out) = delta,

    with delta the angle between v_inf_in and v_inf_out. The left side falls monotonically from pi (rp -> 0) to 0
    (rp -> inf), so there is one root for 0 < delta < pi. It lies between the ballistic periapsis radii of a flyby at
    max(|v_inf|) and at min(|v_inf|), and is found by Newton iterations in log(rp) safeguarded by bisection on that
    bracket (relative accuracy ~1e-15).
    The impulse is dv = |sqrt(v_out^2 + 2 mu / rp) - sqrt(v_in^2 + 2 mu / rp)| (the ballistic case gives dv = 0).

    Parameters
    ----------
    v_inf_in : array_like
        Incoming hyperbolic excess velocity (3,) or (n, 3), relative to the flyby body
    v_inf_out : array_like
        Outgoing hyperbolic excess velocity (3,) or (n, 3)
    mu : float
        Gravitational parameter of the flyby body
    r_min : float, optional
        Minimum allowed periapsis radius (body radius plus minimum altitude)

    Returns
    -------
    flyby : dict
        "rp": periapsis radius (inf for delta = 0, NaN for delta = pi or a zero v-infinity); "dv": periapsis impulse
        magnitude (|v_out - v_in| for delta = 0); "turn": delta (rad); "v_inf_in", "v_inf_out": the magnitudes;
        "feasible": False where rp < r_min or there is no solution. With r_min also "turn_max": the largest turn
        reachable at rp = r_min, and "dv_r_min": the impulse with rp clamped to r_min. Where infeasible, a flyby at
        r_min turns the asymptote by only turn_max < delta, so it does not connect the two v-infinity vectors; the
        shortfall (turn - turn_max) must come from elsewhere (e.g. a deep-space maneuver). Values are scalars for (3,)
        inputs and arrays (n,) otherwise.
    """
    v_in_vec = np.asarray(v_inf_in, dtype=float)
    v_out_vec = np.asarray(v_inf_out, dtype=float)
    scalar = v_in_vec.ndim == 1 and v_out_vec.ndim == 1
    v_in_vec, v_out_vec = np.broadcast_arrays(np.atleast_2d(v_in_vec), np.atleast_2d(v_out_vec))

    v_in = np.linalg.norm(v_in_vec, axis=-1)
    v_out = np.linalg.norm(v_out_vec, axis=-1)
    turn = np.arctan2(np.linalg.norm(np.cross(v_in_vec, v_out_vec), axis=-1), np.sum(v_in_vec * v_out_vec, axis=-1))
    solvable = (turn > 0.0) & (turn < np.pi) & (v_in > 0.0) & (v_out > 0.0)

    rp = np.where(turn == 0.0, np.inf, np.nan)
    if np.any(solvable):
        vi, vo, tn = v_in[solvable], v_out[solvable], turn[solvable]
        k = 1.0 / np.sin(tn / 2.0) - 1.0
        # Bracket: the turn with both speeds at max(v) is below the true turn, with both at min(v) above it
        lo = np.log(mu * k / np.maximum(vi, vo) ** 2)
        hi = np.log(mu * k / np.minimum(vi, vo) ** 2)
        # Newton in log(rp), kept inside the bracket (a step leaving it falls back to bisection)
        x = 0.5 * (lo + hi)
        for _ in range(100):
            rp_x = np.exp(x)
            f = _flybyTurn(rp_x, vi, vo, mu) - tn
            lo = np.where(f > 0.0, x, lo)  # too much turn: the root is at a larger rp
            hi = np.where(f > 0.0, hi, x)
            e_in, e_out = 1.0 + rp_x * vi**2 / mu, 1.0 + rp_x * vo**2 / mu
            fp = -((e_in - 1.0) / (e_in * np.sqrt(e_in**2 - 1.0)) + (e_out - 1.0) / (e_out * np.sqrt(e_out**2 - 1.0)))
            x_new = x - f / fp
            x_new = np.where((x_new > lo) & (x_new < hi), x_new, 0.5 * (lo + hi))
            done = np.abs(x_new - x) <= 1e-15 * np.maximum(1.0, np.abs(x))
            x = x_new
            if np.all(done):
                break
        rp[solvable] = np.exp(x)

    dv = np.where(turn == 0.0, np.abs(v_out - v_in), _periapsisDeltaV(rp, v_in, v_out, mu))
    feasible = solvable.copy()
    result = {"rp": rp, "dv": dv, "turn": turn, "v_inf_in": v_in, "v_inf_out": v_out}
    if r_min is not None:
        feasible &= rp >= r_min
        result["turn_max"] = _flybyTurn(r_min, v_in, v_out, mu)
        result["dv_r_min"] = _periapsisDeltaV(r_min, v_in, v_out, mu)
    feasible |= (turn == 0.0) & (v_in > 0.0) & (v_out > 0.0)
    result["feasible"] = feasible
    if scalar:
        result = {key: (bool(val[0]) if val.dtype == bool else float(val[0])) for key, val in result.items()}
    return result
