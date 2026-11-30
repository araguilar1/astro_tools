"""
patched_conic.py

Stages 1 and 2: patched-conic MEGA design. Heliocentric Lambert legs between the planets' positions at the four
encounter epochs, zero-radius (point) flybys, and impulsive maneuvers: the departure burn from the circular parking
orbit, a tangential burn at each flyby periapsis (a powered flyby: interplanetary.poweredFlyby finds the periapsis
radius whose incoming and outgoing hyperbolas together turn the v-infinity by the angle between the legs'
asymptotes), and JOI into the capture orbit. Stage 1 places the planets with JPL's approximate Keplerian elements (no
ephemeris file), stage 2 with DE440 (through spiceypy or ANISE); the optimization is the same.

The design variables are the launch epoch and the three leg flight times. The Mars-to-Earth leg is tried with zero and
one heliocentric revolution (both branches), keeping the cheapest. A global search (differential evolution on the
total delta-V, with flybys below their minimum radius penalized) is polished with SLSQP, where the minimum flyby radii
are explicit constraints.

Classes
-------
MgaProblem : delta-V budget of an encounter-epoch vector for a given planet ephemeris

Functions
---------
optimize : global search plus local polish of a MgaProblem
"""

import numpy as np
from mission import DAY, R_PARK, SEQUENCE, gm
from scipy.optimize import differential_evolution, minimize

from astro_tools import two_body as tb
from astro_tools.interplanetary import OBLIQUITY_J2000, poweredFlyby
from astro_tools.two_body import lambert, lambertGrid

MU_SUN = gm("SUN")
_C, _S = np.cos(OBLIQUITY_J2000), np.sin(OBLIQUITY_J2000)
ECLIPTIC = np.array([[1.0, 0.0, 0.0], [0.0, _C, _S], [0.0, -_S, _C]])  # equatorial J2000 -> ecliptic J2000
PENALTY = 1000.0  # m/s added per infeasible flyby in the global search, on top of the missing turn


class MgaProblem:
    """
    Patched-conic MEGA delta-V for encounter epochs, given heliocentric planet states

    Parameters
    ----------
    planet_state : callable
        planet_state(name, jd) -> heliocentric state (m, m/s) of a body of SEQUENCE at a TDB Julian date
    r_joi : float
        JOI periapsis radius (m)
    e_joi : float
        Capture orbit eccentricity
    r_min : dict
        Minimum flyby periapsis radius (m) by body name
    mars_earth_revs : sequence of (int, bool)
        (heliocentric revolutions, low_path) options tried on the Mars-Earth leg
    """

    def __init__(self, planet_state, r_joi, e_joi, r_min, mars_earth_revs=((0, True), (1, True), (1, False))):
        self.planet_state = planet_state
        self.r_joi, self.e_joi, self.r_min = r_joi, e_joi, r_min
        self.mars_earth_revs = mars_earth_revs
        self.mu = [gm(b) for b in SEQUENCE]

    @staticmethod
    def epochs(x):
        """Encounter TDB Julian dates of a design vector [launch jd, tof1, tof2, tof3 (days)]."""
        return x[0] + np.r_[0.0, np.cumsum(x[1:4])]

    def _leg(self, r1, r2, tof, revs=0, low_path=True):
        """Lambert leg, prograde about the ecliptic pole (solved in ecliptic axes; the states are equatorial J2000)."""
        try:
            v1, v2 = lambert(ECLIPTIC @ r1, ECLIPTIC @ r2, tof, MU_SUN, prograde=True, revs=revs, low_path=low_path)
        except (ValueError, RuntimeError):
            return None
        return {"v1": ECLIPTIC.T @ v1, "v2": ECLIPTIC.T @ v2, "revs": revs, "low_path": low_path}

    def _flyby(self, k, v_in, v_out):
        """Powered flyby at node k, and the search penalty when its periapsis falls below the minimum radius."""
        r_min, mu = self.r_min[SEQUENCE[k]], self.mu[k]
        fb = poweredFlyby(v_in, v_out, mu, r_min=r_min)
        if fb["feasible"]:
            return fb, 0.0
        # the hyperbolas at r_min turn the asymptote less than needed: penalize the missing turn as a velocity change
        short = max(fb["turn"] - fb["turn_max"], 0.0)
        return fb, PENALTY + 2.0 * fb["v_inf_out"] * np.sin(short / 2.0)

    def evaluate(self, x, penalize=True):
        """
        Delta-V budget and encounter geometry of a design vector

        Parameters
        ----------
        x : array_like
            [launch TDB Julian date, Earth-Mars, Mars-Earth, Earth-Jupiter flight times (days)]
        penalize : bool
            Add the penalty of flybys whose periapsis falls below the minimum radius to "cost" (global search)

        Returns
        -------
        out : dict
            "valid", "x", "jd" (4 epochs), "states" (planet states), "legs" (Lambert solutions), "v_inf_dep",
            "v_inf_in" (Mars, Earth, Jupiter), "v_inf_out" (Mars, Earth), "c3" (m^2/s^2), "flybys" (poweredFlyby
            results), "dv" (departure, mars, earth, joi, total; m/s), and "cost" (total, plus any penalty)
        """
        x = np.asarray(x, dtype=float)
        jd = self.epochs(x)
        if np.any(x[1:] <= 0.0):
            return {"valid": False, "cost": 1.0e9}
        states = [np.asarray(self.planet_state(b, t), dtype=float) for b, t in zip(SEQUENCE, jd, strict=True)]
        tof = np.diff(jd) * DAY
        first = self._leg(states[0][0:3], states[1][0:3], tof[0])
        last = self._leg(states[2][0:3], states[3][0:3], tof[2])
        if first is None or last is None:
            return {"valid": False, "cost": 1.0e9}
        v_inf_dep = first["v1"] - states[0][3:6]
        c3 = float(v_inf_dep @ v_inf_dep)
        dv_dep = np.sqrt(c3 + 2.0 * self.mu[0] / R_PARK) - np.sqrt(self.mu[0] / R_PARK)
        v_inf_jup = last["v2"] - states[3][3:6]
        dv_joi = tb.insertionDeltaV(float(v_inf_jup @ v_inf_jup), self.r_joi, self.mu[3], ecc=self.e_joi)
        best = None
        for revs, low in self.mars_earth_revs:  # keep the cheapest Mars-Earth option
            mid = self._leg(states[1][0:3], states[2][0:3], tof[1], revs, low)
            if mid is None:
                continue
            v_in = [first["v2"] - states[1][3:6], mid["v2"] - states[2][3:6], v_inf_jup]
            v_out = [mid["v1"] - states[1][3:6], last["v1"] - states[2][3:6]]
            (fb_m, pen_m), (fb_e, pen_e) = self._flyby(1, v_in[0], v_out[0]), self._flyby(2, v_in[1], v_out[1])
            total = dv_dep + abs(fb_m["dv"]) + abs(fb_e["dv"]) + dv_joi
            cost = total + ((pen_m + pen_e) if penalize else 0.0)
            if best is None or cost < best["cost"]:
                best = {
                    "valid": True,
                    "x": x,
                    "jd": jd,
                    "states": states,
                    "legs": [first, mid, last],
                    "v_inf_dep": v_inf_dep,
                    "v_inf_in": v_in,
                    "v_inf_out": v_out,
                    "c3": c3,
                    "flybys": [fb_m, fb_e],
                    "dv_signed": [np.sign(fb["v_inf_out"] - fb["v_inf_in"]) * fb["dv"] for fb in (fb_m, fb_e)],
                    "dv": {
                        "departure": dv_dep,
                        "mars": fb_m["dv"],
                        "earth": fb_e["dv"],
                        "joi": dv_joi,
                        "total": total,
                    },  # fmt: skip
                    "cost": cost,
                }
        return best if best is not None else {"valid": False, "cost": 1.0e9}

    def costMany(self, X):
        """
        Total delta-V plus infeasibility penalties of many design vectors at once (zero-revolution legs)

        The vectorized objective of the global search: lambertGrid and poweredFlyby on whole populations.

        Parameters
        ----------
        X : array_like, shape (4, n)
            Design vectors as columns (scipy's vectorized differential evolution layout)

        Returns
        -------
        cost : np.ndarray, shape (n,)
        """
        X = np.asarray(X, dtype=float)
        jd = X[0] + np.vstack([np.zeros(X.shape[1]), np.cumsum(X[1:4], axis=0)])
        states = [np.atleast_2d(self.planet_state(b, jd[k])) for k, b in enumerate(SEQUENCE)]
        v1, v2 = [], []
        for k in range(3):
            a, b = lambertGrid((ECLIPTIC @ states[k][:, 0:3].T).T, (ECLIPTIC @ states[k + 1][:, 0:3].T).T,
                               (jd[k + 1] - jd[k]) * DAY, MU_SUN)  # fmt: skip
            v1.append(a @ ECLIPTIC)
            v2.append(b @ ECLIPTIC)
        c3 = np.sum((v1[0] - states[0][:, 3:6]) ** 2, axis=1)
        cost = np.sqrt(c3 + 2.0 * self.mu[0] / R_PARK) - np.sqrt(self.mu[0] / R_PARK)
        for k in (1, 2):
            v_in, v_out = v2[k - 1] - states[k][:, 3:6], v1[k] - states[k][:, 3:6]
            fb = poweredFlyby(v_in, v_out, self.mu[k], r_min=self.r_min[SEQUENCE[k]])
            short = np.maximum(fb["turn"] - fb["turn_max"], 0.0)
            penalty = np.where(fb["feasible"], 0.0, PENALTY + 2.0 * fb["v_inf_out"] * np.sin(short / 2.0))
            cost = cost + np.abs(fb["dv"]) + penalty
        v_jup = np.sum((v2[2] - states[3][:, 3:6]) ** 2, axis=1)
        cost = cost + tb.insertionDeltaV(v_jup, self.r_joi, self.mu[3], ecc=self.e_joi)
        return np.where(np.isfinite(cost) & np.all(X[1:4] > 0.0, axis=0), cost, 1.0e9)

    def flybyMargins(self, x):
        """Flyby periapsis radius minus the minimum radius (m), Mars then Earth (large negative if undefined)."""
        out = self.evaluate(x, penalize=False)
        if not out.get("valid"):
            return np.array([-1.0e9, -1.0e9])
        return np.array([fb["rp"] - self.r_min[SEQUENCE[k]] for k, fb in zip((1, 2), out["flybys"], strict=True)])


def optimize(problem, bounds, x0=None, arrival_jd=None, seed=1, maxiter=300, popsize=40, verbose=False):
    """
    Minimum total delta-V design: differential evolution (unless x0 is given) polished by SLSQP

    The polish splits each flyby burn into nonnegative parts p - m (two extra variables per flyby, held equal to the
    signed burn by an equality constraint) and minimizes departure + JOI + sum(p + m): |dv| has a kink at zero,
    exactly where a ballistic optimum sits, and the split keeps the problem smooth and exact. The launch variable is
    measured from the lower bound, so all the epoch variables are of order 100 days. The polish raises RuntimeError
    if SLSQP fails (its exit 8, no descent direction within the finite-difference precision, counts as converged
    when every constraint holds).

    Parameters
    ----------
    problem : MgaProblem
    bounds : sequence of (float, float)
        Bounds of [launch jd, tof1, tof2, tof3]
    x0 : array_like, optional
        Start of the local polish (skips the global search), e.g. the previous stage's design
    arrival_jd : float, optional
        Hold the Jupiter arrival at this TDB Julian date (an equality constraint of the polish)
    seed : int
        Seed of the global search
    maxiter, popsize : int
        Differential evolution settings
    verbose : bool
        Print progress

    Returns
    -------
    design : dict
        MgaProblem.evaluate of the result, plus "global" (the global search's result, or None) and "polish"
    """
    glob = None
    if x0 is None:
        glob = differential_evolution(problem.costMany, bounds, seed=seed, maxiter=maxiter, popsize=popsize,
                                      tol=1.0e-12, polish=False, disp=verbose, vectorized=True,
                                      updating="deferred")  # fmt: skip
        x0 = glob.x
    shift = np.array([bounds[0][0], 0.0, 0.0, 0.0])
    cache = {}

    def evaluate(y):  # y = [4 shifted epoch variables, p_mars, m_mars, p_earth, m_earth] (km/s)
        key = y[0:4].tobytes()
        if key not in cache:
            cache.clear()
            cache[key] = problem.evaluate(y[0:4] + shift, penalize=False)
        return cache[key]

    def cost(y):
        out = evaluate(y)
        if not out.get("valid"):
            return 1.0e6
        return (out["dv"]["departure"] + out["dv"]["joi"]) / 1000.0 + np.sum(y[4:])

    def split(y):  # signed burn = p - m
        out = evaluate(y)
        if not out.get("valid"):
            return np.full(2, 1.0e3)
        return np.array([out["dv_signed"][k] / 1000.0 - (y[4 + 2 * k] - y[5 + 2 * k]) for k in (0, 1)])

    constraints = [
        {"type": "ineq", "fun": lambda y: problem.flybyMargins(y[0:4] + shift) / 1.0e6},
        {"type": "eq", "fun": split},
    ]
    if arrival_jd is not None:
        constraints.append({"type": "eq", "fun": lambda y: np.array([np.sum(y[0:4] + shift) - arrival_jd])})
    x0 = np.asarray(x0, dtype=float)
    burns = problem.evaluate(x0, penalize=False).get("dv_signed", (0.0, 0.0))
    y0 = np.r_[x0 - shift, [v for b in burns for v in (max(b, 0.0) / 1000.0, max(-b, 0.0) / 1000.0)]]
    res = minimize(
        cost,
        y0,
        method="SLSQP",
        bounds=[(lo - s, hi - s) for (lo, hi), s in zip(bounds, shift, strict=True)] + [(0.0, None)] * 4,
        constraints=constraints,
        options={"ftol": 1.0e-9, "maxiter": 300, "eps": 1.0e-6},  # ftol in km/s: 1 micrometer per second
    )
    # SLSQP's exit 8 (no descent direction within the finite-difference precision) at a feasible point is a converged
    # polish in practice
    violation = max(
        float(np.max(-np.minimum(c["fun"](res.x), 0.0)))
        if c["type"] == "ineq"
        else float(np.max(np.abs(c["fun"](res.x))))
        for c in constraints
    )
    if not (res.success or (res.status == 8 and violation < 1.0e-6)):
        raise RuntimeError(f"patched-conic polish did not converge: {res.message} ({res.nit} iterations, "
                           f"constraint violation {violation:.1e})")  # fmt: skip
    design = problem.evaluate(res.x[0:4] + shift, penalize=False)
    design["global"] = glob
    design["polish"] = res
    return design
