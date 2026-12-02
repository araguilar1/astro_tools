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

The states a level starts from can be any set, e.g. points of a periodic orbit at osculating true anomalies
(propagation.trueAnomalyNodes).

Functions
---------
burnFan               : impulsive burns of several magnitudes in evenly spread directions from a state
flybyPerigeeEstimate  : patched-conic perigee about P1 of CR3BP states leaving P2 (inf if not hyperbolic)
periapsisMap          : burn fans propagated to their first periapsis about a point, culled to a radius window

Classes
-------
ManeuverMap : one level of a maneuver tree (parents, burns, periapsis states, radii, flight times, kept mask)
"""

from dataclasses import dataclass

import numpy as np

from .. import frames
from ..utils.general import generateEvenSphericalPoints
from .propagation import propagateToApsis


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
