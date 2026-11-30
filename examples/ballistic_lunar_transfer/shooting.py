"""
shooting.py

Backward shooting from the lunar arrival periapsis to the departure perigee, shared by every model of the example.

A transfer is fixed by its arrival: the periapsis angle alpha (from the Earth-Moon line, in the Earth-Moon rotating
axes), the Moon-relative C3 and orbit sense, and a model-specific phase (the Sun angle at arrival in the planar models,
the arrival epoch in the ephemeris model). Propagated backward, the first perigee inside R_PERIGEE_SEARCH is the
departure, and alpha is solved so that it is the parking orbit radius (astro_tools solveApsisRadius). Brackets come
from a scan of alpha (one batch propagation with propagateToApsis).

Classes
-------
Shooter : one model's shooting setup (ODE, integrator, Earth position, units, arrival state builder)

Functions
---------
brackets  : alpha brackets of the parking orbit radius on one branch, with a prograde departure
arcChecks : apogee and lowest Earth and lunar altitudes along an arc
solveAll  : refine brackets into exact transfers, dropping brackets that straddle a jump between perigees
solveNear : re-solve a seed in a model, the transfer nearest the seed's arrival angle and flight time
"""

import numpy as np
from mission import R_EARTH, R_LEO, R_MOON, R_PERIGEE_SEARCH, departure

from astro_tools.cr3bp_utils.propagation import propagateToApsis, radiusEvent, solveApsisRadius


class Shooter:
    """
    One model's backward shooting setup

    Parameters
    ----------
    name : str
        Model name (for tables and figures)
    ode, integrator
        ASSET ODE (no controls) and its integrator
    earth : np.ndarray
        Earth position in model coordinates (fixed in the rotating models, the origin in the ephemeris model)
    moon : np.ndarray or None
        Moon position for the lunar impact stop event (None in the ephemeris model, where the Moon moves; arcs are
        checked for impacts afterwards)
    length, day : float
        Length unit (m) and one day in model time units
    make_state : callable
        make_state(alpha, phase) -> model state at the start of the backward shooting (time last); it raises
        ValueError if there is none (e.g. a patched model's first leg that never reaches the patch)
    arrival_time : callable
        arrival_time(phase) -> model time of the lunar arrival
    earth_inertial : callable
        earth_inertial(state) -> Earth-relative inertial position (m) and velocity (m/s), and the unit normal of the
        reference plane used to call a departure prograde
    tof_range : tuple of float
        Accepted flight times (days)
    """

    def __init__(self, name, ode, integrator, earth, moon, length, day, make_state, arrival_time, earth_inertial,
                 tof_range):  # fmt: skip
        self.name, self.ode, self.integrator = name, ode, integrator
        self.earth = np.asarray(earth, dtype=float)
        self.length, self.day = length, day
        self.make_state, self.arrival_time, self.earth_inertial = make_state, arrival_time, earth_inertial
        self.tof_range = tof_range
        n = ode.vf().IRows()
        self.stop_events = [radiusEvent(0.5 * R_EARTH / length, self.earth, n)]
        if moon is not None:
            self.stop_events.append(radiusEvent(R_MOON / length, moon, n))
        self.t_max = -tof_range[1] * day
        self.r_max = R_PERIGEE_SEARCH / length
        self.r_leo = R_LEO / length

    def perigees(self, alphas, phase):
        """
        Departure perigees of a set of arrival angles at one phase (one batch propagation)

        Returns
        -------
        scan : dict
            "alpha", "rp" (m, NaN where no perigee), "tof" (days), and "prograde" (bool) arrays
        """
        starts = []
        for a in alphas:
            try:
                starts.append(self.make_state(a, phase))
            except ValueError:  # e.g. the patched model's first leg never reaches the patch
                starts.append(None)
        ok = [i for i, s in enumerate(starts) if s is not None]
        hits = [None] * len(alphas)
        if ok:
            found = propagateToApsis(
                self.ode, self.integrator, [starts[i] for i in ok], self.t_max, self.earth, r_max=self.r_max,
                stop_events=self.stop_events,
            )  # fmt: skip
            for i, x in zip(ok, found, strict=True):
                hits[i] = x
        t_arr = self.arrival_time(phase)
        rp, tof, pro = (np.full(len(alphas), np.nan) for _ in range(3))
        for i, x in enumerate(hits):
            if x is not None:
                r, v, normal = self.earth_inertial(x)
                rp[i], tof[i], pro[i] = np.linalg.norm(r), (t_arr - x[-1]) / self.day, np.dot(np.cross(r, v), normal)
        return {"alpha": np.asarray(alphas, dtype=float), "rp": rp, "tof": tof, "prograde": pro > 0.0}

    def solve(self, phase, a_lo, a_hi):
        """
        Exact transfer between two bracketing arrival angles

        Returns
        -------
        sol : dict
            "model", "alpha", "phase", "arrival" (model state), "perigee" (model state), "tof" (days), and the
            departure quantities of mission.departure
        """
        alpha, x = solveApsisRadius(
            self.ode, self.integrator, lambda a: self.make_state(a, phase), a_lo, a_hi, self.r_leo, self.t_max,
            self.earth, r_max=self.r_max, stop_events=self.stop_events,
        )  # fmt: skip
        r, v, _ = self.earth_inertial(x)
        return {
            "model": self.name,
            "alpha": alpha,
            "phase": phase,
            "arrival": self.make_state(alpha, phase),
            "perigee": x,
            "tof": (self.arrival_time(phase) - x[-1]) / self.day,
            "r_dep": r,
            "v_dep": v,
            **departure(r, v),
        }


def brackets(scan, tof_range, max_tof_jump=3.0, periodic=True):
    """
    Alpha brackets of the parking orbit radius on one branch, with a prograde departure

    Neighbouring scan points bracket a solution if both have a perigee, their perigee radii straddle R_LEO, their
    flight times are in tof_range and differ by less than max_tof_jump days (same branch), and both departures are
    prograde.

    Returns
    -------
    found : list of tuple
        (alpha_lo, alpha_hi, tof) per bracket
    """
    a, rp, tof, pro = scan["alpha"], scan["rp"], scan["tof"], scan["prograde"]
    n = len(a)
    found = []
    for i in range(n if periodic else n - 1):
        j = (i + 1) % n
        if not (np.isfinite(rp[i]) and np.isfinite(rp[j]) and pro[i] and pro[j]):
            continue
        in_window = tof_range[0] <= tof[i] <= tof_range[1] and tof_range[0] <= tof[j] <= tof_range[1]
        if in_window and abs(tof[i] - tof[j]) < max_tof_jump and (rp[i] - R_LEO) * (rp[j] - R_LEO) < 0.0:
            a_hi = a[j] + (2.0 * np.pi if j == 0 and periodic else 0.0)
            found.append((a[i], a_hi, 0.5 * (tof[i] + tof[j])))
    return found


def arcChecks(d_earth, d_moon, t, day):
    """
    Apogee, lowest Earth altitude, and lowest lunar altitude more than a day before arrival along an arc

    Parameters
    ----------
    d_earth, d_moon : np.ndarray
        Distances from the Earth and the Moon (m) along the arc, in time order (arrival last)
    t : np.ndarray
        Model times of the points
    day : float
        One day in model time units

    Returns
    -------
    checks : dict
        "apogee", "min_earth_alt", and "min_moon_alt" (m)
    """
    before = t < t[-1] - day
    return {
        "apogee": d_earth.max(),
        "min_earth_alt": d_earth.min() - R_EARTH,
        "min_moon_alt": d_moon[before].min() - R_MOON,
    }


def solveAll(shooter, phase, found):
    """Refine brackets at one phase into exact transfers, dropping brackets that straddle a jump between perigees."""
    sols = []
    for a_lo, a_hi, _ in found:
        try:
            sols.append(shooter.solve(phase, a_lo, a_hi))
        except (ValueError, RuntimeError):
            continue
    return sols


def solveNear(shooter, phases, alpha, tof=None, alphas=None):
    """
    Re-solve a seed in this model: the transfer nearest the seed's arrival angle (and flight time)

    At each phase in turn (the seed's phase first, then nearby ones), alpha is scanned and every bracket refined; the
    first phase with any solution gives the result. Each level of the fidelity ladder is solved this way, from the
    previous level's design, because the transfer is too sensitive to correct a lower-fidelity solution directly.

    Parameters
    ----------
    shooter : Shooter
        Model setup
    phases : sequence
        Phases to try, in order
    alpha : float
        Seed arrival angle (rad)
    tof : float, optional
        Seed flight time (days); 20 days of difference weigh like 1 rad of alpha
    alphas : np.ndarray, optional
        Scan grid (default 0.5 deg over the full circle)

    Returns
    -------
    best : dict
        The nearest solution (see Shooter.solve) with "candidates" (every solution at that phase)
    """
    alphas = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False) if alphas is None else alphas
    periodic = np.isclose((alphas[-1] - alphas[0]) + (alphas[1] - alphas[0]), 2.0 * np.pi)
    for phase in phases:
        sols = solveAll(shooter, phase, brackets(shooter.perigees(alphas, phase), shooter.tof_range, periodic=periodic))
        if sols:

            def distance(s):
                d_alpha = abs((s["alpha"] - alpha + np.pi) % (2.0 * np.pi) - np.pi)
                return d_alpha + (0.0 if tof is None else abs(s["tof"] - tof) / 20.0)

            return {**min(sols, key=distance), "candidates": sols}
    raise RuntimeError(f"{shooter.name}: no transfer near the seed")
