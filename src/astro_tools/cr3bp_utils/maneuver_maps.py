"""
maneuver_maps.py

Impulsive maneuver fans and periapsis maps: the grid search behind multi-burn transfer designs, for any ODE without
controls (state [r, v, t], time last)

A design level takes a set of states, applies impulsive burns of several magnitudes in evenly spread directions
(burnFan, directions from utils.general.generateEvenSphericalPoints), propagates every burned state to its first
periapsis about a point, and keeps the arcs whose periapsis falls inside a radius window (periapsisMap). The kept
periapsis states seed the next level, so a chain of levels is a tree whose leaves carry the delta-V of their whole
branch (ManeuverMap.branch_dv). An impulse changes the velocity by the same vector in a rotating frame and in the
inertial frame, so the burn directions can be drawn in the rotating axes of the model.

A level can be screened before any integration with a cheap test of the burned states (periapsisMap's screen), e.g.
flybyPerigeeEstimate, the patched-conic perigee about P1 after a hyperbolic departure from P2: only the burns it
passes are integrated, which lets a level try millions of burns.

osculatingTrueAnomaly and trueAnomalyNodes discretize a periodic orbit by the true anomaly of its osculating conic
about a primary (e.g. departure points of an NRHO).

Functions
---------
osculatingTrueAnomaly : true anomaly of CR3BP rotating states on their osculating conic about a primary
trueAnomalyNodes      : states of a periodic CR3BP orbit at given osculating true anomalies
burnFan               : impulsive burns of several magnitudes in evenly spread directions from a state
flybyPerigeeEstimate  : patched-conic perigee about P1 of CR3BP states leaving P2 (inf if not hyperbolic)
periapsisMap          : burn fans propagated to their first periapsis about a point, culled to a radius window

Classes
-------
ManeuverMap : one level of a maneuver tree (parents, burns, periapsis states, radii, flight times, kept mask)
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .. import frames
from .. import two_body as tb
from ..utils.general import generateEvenSphericalPoints
from .propagation import propagateToApsis


def osculatingTrueAnomaly(states, mu, center="P2"):
    """
    Compute the true anomaly of CR3BP rotating states on their osculating two-body conic about a primary

    Each state is expressed relative to the primary with its inertial velocity (frames.cr3bpRotatingToInertial at
    time 0, i.e. in the rotating axes), and the true anomaly follows from the primary's own gravitational parameter
    (mu for P2, 1 - mu for P1, in CR3BP units).

    Parameters
    ----------
    states : array_like
        Rotating states, shape (6+,) or (n, 6+)
    mu : float
        CR3BP mass ratio
    center : str
        "P2" (default) or "P1"

    Returns
    -------
    nu : float or np.ndarray
        True anomaly (rad) in (-pi, pi], negative when approaching periapsis
    """
    x = np.atleast_2d(np.asarray(states, dtype=float))
    gm = mu if center == "P2" else 1.0 - mu
    rel = np.atleast_2d(frames.cr3bpRotatingToInertial(x[:, 0:6], np.zeros(len(x)), mu, center=center))
    nu = np.array([tb.trueAnomaly(s, gm) for s in rel])
    return nu if np.ndim(states) > 1 else float(nu[0])


def trueAnomalyNodes(integrator, state0, period, anomalies, mu, center="P2", n_samples=4000):
    """
    States of a periodic CR3BP orbit at given osculating true anomalies about a primary

    The orbit is sampled densely over one period from state0, the samples bracket each anomaly, and each crossing time
    is solved with brentq on the re-integrated state. An orbit whose osculating anomaly increases monotonically (e.g.
    an NRHO about the Moon) has one node per anomaly. Equal anomaly steps are far from equal time steps on an
    eccentric orbit: an NRHO sweeps most of its anomaly within hours of perilune.

    Parameters
    ----------
    integrator : ASSET integrator
        Integrator of the CR3BP (see utils.asset.highAccuracyIntegrator)
    state0 : array_like
        State on the orbit, [r, v, t] (7)
    period : float
        Orbit period
    anomalies : array_like
        True anomalies (rad); any value, compared modulo 2 pi
    mu : float
        CR3BP mass ratio
    center : str
        Primary of the osculating conic, "P2" or "P1"
    n_samples : int
        Number of samples over the period used to bracket the crossings

    Returns
    -------
    nodes : list of dict
        One per crossing within [0, period) after state0, in the order of anomalies (then time): "anomaly" (rad, as
        given), "state" (7), "time" (time since state0)
    """
    state0 = np.asarray(state0, dtype=float)
    t0 = state0[6]
    dense = np.array(integrator.integrate_dense(state0, t0 + period, n_samples))
    nus = osculatingTrueAnomaly(dense, mu, center)

    def wrapped(nu, target):
        return np.angle(np.exp(1j * (nu - target)))

    nodes = []
    for target in np.atleast_1d(anomalies):
        g = wrapped(nus, target)

        def f(t, target=target):
            return wrapped(osculatingTrueAnomaly(np.asarray(integrator.integrate(state0, t)), mu, center), target)

        times = []
        for i in range(len(dense) - 1):
            if g[i] == 0.0:
                times.append(dense[i, 6])
            elif g[i] * g[i + 1] < 0.0 and abs(g[i] - g[i + 1]) < np.pi:  # a crossing, not the wrap at target + pi
                times.append(brentq(f, dense[i, 6], dense[i + 1, 6], xtol=1.0e-14, rtol=1.0e-14))
        for t in sorted(times):
            if t - t0 < period * (1.0 - 1.0e-9):  # a node at t0 is not repeated one period later
                state = state0.copy() if t == t0 else np.array(integrator.integrate(state0, t))
                nodes.append({"anomaly": float(target), "state": state, "time": t - t0})
    return nodes


def burnFan(state, magnitudes, directions):
    """
    Impulsive burns of several magnitudes in given directions from one state

    Parameters
    ----------
    state : array_like
        State [r, v, ..., t]
    magnitudes : array_like
        Burn magnitudes in model velocity units
    directions : array_like or int
        Unit burn directions, shape (k, 3), or a number of evenly spread directions
        (utils.general.generateEvenSphericalPoints)

    Returns
    -------
    burned : np.ndarray, shape (len(magnitudes) * k, n)
        Burned states, ordered by magnitude, then direction
    dv : np.ndarray, shape (len(burned), 3)
        Burn vectors
    """
    if np.isscalar(directions):
        directions = np.column_stack(generateEvenSphericalPoints(int(directions)))
    dv = (np.asarray(magnitudes, dtype=float)[:, None, None] * np.asarray(directions)[None, :, :]).reshape(-1, 3)
    burned = np.repeat(np.asarray(state, dtype=float)[None, :], len(dv), axis=0)
    burned[:, 3:6] += dv
    return burned, dv


def flybyPerigeeEstimate(states, mu):
    """
    Patched-conic perigee about P1 of CR3BP states leaving P2 on a hyperbola

    The state's P2-relative conic gives its outgoing excess velocity (two-body, P2's mu); added to P2's own velocity
    about P1 (unit speed along +y in the rotating axes at time 0) at P2's position, it gives a P1-centered conic whose
    periapsis radius is the estimate. It ignores the rotation of the frame during the departure from P2 (about a day
    near the Moon) and P1's gravity there, so it is a screen, not a prediction: for Earth-Moon flybys it is typically
    within a few thousand km of the integrated perigee of returns to the Earth.

    Parameters
    ----------
    states : array_like
        CR3BP rotating states near P2, shape (6+,) or (n, 6+)
    mu : float
        CR3BP mass ratio

    Returns
    -------
    rp : np.ndarray
        Estimated periapsis radius about P1 (non-dimensional), inf for states not hyperbolic about P2
    """
    x = np.atleast_2d(np.asarray(states, dtype=float))
    rel = np.atleast_2d(frames.cr3bpRotatingToInertial(x[:, 0:6], np.zeros(len(x)), mu, center="P2"))
    r, v = rel[:, 0:3], rel[:, 3:6]
    rn = np.linalg.norm(r, axis=1)
    energy = 0.5 * np.sum(v * v, axis=1) - mu / rn
    out = np.full(len(x), np.inf)
    hyp = energy > 0.0
    if not np.any(hyp):
        return out
    r, v, rn = r[hyp], v[hyp], rn[hyp]
    h = np.cross(r, v)
    e_vec = np.cross(v, h) / mu - r / rn[:, None]
    e = np.linalg.norm(e_vec, axis=1)
    e_hat = e_vec / e[:, None]
    q_hat = np.cross(h / np.linalg.norm(h, axis=1)[:, None], e_hat)
    # outgoing asymptote at true anomaly arccos(-1/e)
    s_hat = (-1.0 / e)[:, None] * e_hat + (np.sqrt(e**2 - 1.0) / e)[:, None] * q_hat
    v_g = np.array([0.0, 1.0, 0.0]) + np.sqrt(2.0 * energy[hyp])[:, None] * s_hat
    h_g = np.linalg.norm(np.cross(np.array([1.0, 0.0, 0.0]), v_g), axis=1)
    gm = 1.0 - mu
    energy_g = 0.5 * np.sum(v_g * v_g, axis=1) - gm
    e_g = np.sqrt(np.maximum(0.0, 1.0 + 2.0 * energy_g * h_g**2 / gm**2))
    out[hyp] = h_g**2 / gm / (1.0 + e_g)
    return out


@dataclass
class ManeuverMap:
    """
    One level of a maneuver tree: burns from the parent states and the first periapses they reach

    Only burns that passed the level's screen are stored (n_burns counts all of them).

    Attributes
    ----------
    parent : np.ndarray of int, shape (n,)
        Index of each arc's source state (into the states the level was built from)
    dv : np.ndarray, shape (n, 3)
        Burn vectors (model units)
    start : np.ndarray, shape (n, 7)
        Burned states
    periapsis : np.ndarray, shape (n, 7)
        First periapsis state of each arc within the approach radius (nan if none before t_max or a stop event)
    radius : np.ndarray, shape (n,)
        Periapsis distance from the center (nan if none)
    tof : np.ndarray, shape (n,)
        Time from the burn to the periapsis (nan if none)
    kept : np.ndarray of bool, shape (n,)
        Periapsis inside the radius window
    center : np.ndarray, shape (3,)
        Point the periapses are measured from
    window : tuple of float
        Kept radius window (r_min, r_max)
    n_burns : int
        Number of burns tried, including those the screen rejected
    """

    parent: np.ndarray
    dv: np.ndarray
    start: np.ndarray
    periapsis: np.ndarray
    radius: np.ndarray
    tof: np.ndarray
    kept: np.ndarray
    center: np.ndarray
    window: tuple
    n_burns: int

    @property
    def dv_mag(self):
        """Burn magnitudes (model units)."""
        return np.linalg.norm(self.dv, axis=1)

    def kept_indices(self):
        """Return the indices of the arcs whose periapsis is inside the window."""
        return np.nonzero(self.kept)[0]

    def kept_states(self):
        """Periapsis states of the kept arcs, in kept order (the seeds of the next level), shape (k, 7)."""
        return self.periapsis[self.kept]

    def branch_dv(self, parent_dv=None):
        """
        Delta-V of each arc's whole branch: its own burn plus the branch delta-V of its parent

        Parameters
        ----------
        parent_dv : array_like, optional
            Branch delta-V of each source state (e.g. the previous level's branch_dv()[kept]); omitted for the
            first level

        Returns
        -------
        total : np.ndarray, shape (n,)
        """
        return self.dv_mag if parent_dv is None else self.dv_mag + np.asarray(parent_dv)[self.parent]


def periapsisMap(
    ode,
    integrator,
    states,
    magnitudes,
    n_directions,
    t_max,
    center,
    window,
    approach_radius=np.inf,
    screen=None,
    stop_events=(),
    nthreads=6,
):
    """
    Burn fans from states, propagated to their first periapsis about a point, culled to a radius window

    Each source state gets burns of every magnitude in n_directions evenly spread directions. The burned states that
    pass the screen are propagated for up to t_max to their first periapsis about the center within approach_radius
    (accurate: re-integrated to the event and Newton-polished, see propagation.propagateToApsis), and an arc is kept
    when that periapsis lies inside the window. The first close approach decides: an arc whose first periapsis is
    outside the window is culled even if a later one would fall inside it (a later one comes after revolutions about
    the center, whose sensitivity no higher-fidelity correction survives).

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        ODE without controls (state [r, v, t])
    integrator : ASSET integrator
        Integrator of the ODE
    states : array_like
        Source states, shape (m, 7)
    magnitudes : array_like
        Burn magnitudes (model units)
    n_directions : int
        Burn directions per magnitude
    t_max : float
        Propagation time limit after the burn (model units)
    center : array_like
        Point the periapses are measured from (e.g. ode.P2 for perilunes in the Earth-Moon CR3BP)
    window : tuple of float
        Kept periapsis radius window (r_min, r_max), model units
    approach_radius : float
        Only periapses closer than this count (e.g. to skip the local minimum of the Earth distance during a lunar
        flyby when mapping perigees, or distant perilunes); default every periapsis counts
    screen : callable, optional
        screen(burned_states) -> bool mask of the burns to integrate (e.g. a patched-conic test); default all
    stop_events : sequence of asset_asrl.VectorFunctions.ScalarFunction
        Events that end a propagation (impact, escape)
    nthreads : int
        Number of threads

    Returns
    -------
    level : ManeuverMap
    """
    states = np.atleast_2d(np.asarray(states, dtype=float))
    directions = np.column_stack(generateEvenSphericalPoints(n_directions))
    starts, dvs, parents = [], [], []
    n_burns = 0
    for i, state in enumerate(states):  # one source state at a time: a level can try millions of burns
        burned, dv = burnFan(state, magnitudes, directions)
        n_burns += len(burned)
        keep = np.ones(len(burned), dtype=bool) if screen is None else np.asarray(screen(burned), dtype=bool)
        starts.append(burned[keep])
        dvs.append(dv[keep])
        parents.append(np.full(int(keep.sum()), i))
    start = np.concatenate(starts) if starts else np.empty((0, states.shape[1]))
    dv = np.concatenate(dvs) if dvs else np.empty((0, 3))
    parent = np.concatenate(parents) if parents else np.empty(0, dtype=int)

    c = np.asarray(center, dtype=float)
    periapsis = np.full_like(start, np.nan)
    if len(start):
        hits = propagateToApsis(
            ode, integrator, list(start), t_max, c, r_max=approach_radius, stop_events=stop_events, nthreads=nthreads
        )
        for k, x in enumerate(hits):
            if x is not None:
                periapsis[k] = x
    radius = np.linalg.norm(periapsis[:, 0:3] - c, axis=1)
    lo, hi = window
    with np.errstate(invalid="ignore"):
        kept = (radius > lo) & (radius < hi)
    return ManeuverMap(
        parent=parent,
        dv=dv,
        start=start,
        periapsis=periapsis,
        radius=radius,
        tof=periapsis[:, 6] - start[:, 6],
        kept=kept,
        center=c,
        window=(lo, hi),
        n_burns=n_burns,
    )
