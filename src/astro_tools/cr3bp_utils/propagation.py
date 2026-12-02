"""
propagation.py

Accurate event states of ASSET integrations, for many initial states in parallel

ASSET integrator event states are interpolated: positions are accurate to ~1e-12, but velocities are not (Jacobi
constant errors up to ~1e-6). The propagators here re-integrate to each event time and polish it with Newton steps.
propagateToEvent works for any event function and any ODE without controls: the state is [x..., t] with time last, the
event's rate is grad f . [xdot, 1] from the event's Jacobian and ode.vf(), and every model in models/ qualifies (CR3BP,
BCR4BP with its Sun angle state, EphemerisNBody, ...).

Functions
---------
planeEvent       : ASSET event for a position coordinate reaching a value (a hyperplane section)
apsisEvent       : ASSET event for the radial velocity relative to a fixed point (zero at an apsis)
radiusEvent      : ASSET event for the distance from a fixed point reaching a radius
propagateToPlane : accurate first crossings of a hyperplane (the polish uses the velocity, so no ODE is needed)
propagateToEvent : accurate state at the first accepted occurrence of any event
propagateToApsis : accurate state at the first periapsis (or apoapsis) about a point within a radius
solveApsisRadius : one-parameter shooting: the parameter value whose first apsis is at a target radius (brentq)
trueAnomalyNodes : states of a periodic CR3BP orbit at given osculating true anomalies about a primary
"""

import numpy as np
from asset_asrl.VectorFunctions import Arguments as Args
from scipy.optimize import brentq

from ..utils.general import computeOsculatingElements


def planeEvent(index, value):
    """
    ASSET event for a position coordinate reaching a value

    Parameters
    ----------
    index : int
        Position index (0 = x, 1 = y, 2 = z)
    value : float
        Plane location (non-dimensional)

    Returns
    -------
    event : asset_asrl.VectorFunctions.ScalarFunction
        state[index] - value
    """
    return Args(7)[index] - value


def propagateToPlane(integrator, states, t_max, index, value, stop_events=(), nthreads=8):
    """
    First crossings of the plane state[index] = value, accurate to the integrator tolerance

    ASSET event states are interpolated: their positions are accurate, but their velocities are not (Jacobi constant
    errors up to ~1e-6). Each crossing is therefore re-integrated to the event time and polished with two Newton
    steps on the crossing time.

    Parameters
    ----------
    integrator : ASSET integrator
        Integrator of the ODE (see utils.asset.highAccuracyIntegrator)
    states : list of np.ndarray, shape (7,)
        Initial states (time in the last element)
    t_max : float
        Signed propagation time limit (negative to propagate backward)
    index : int
        Position index of the plane (0 = x, 1 = y, 2 = z)
    value : float
        Plane location
    stop_events : sequence of asset_asrl.VectorFunctions.ScalarFunction, optional
        Other events that end a propagation without a crossing (e.g. escape through the other neck)
    nthreads : int
        Number of threads

    Returns
    -------
    crossings : list of np.ndarray or None
        Crossing state for each initial state, or None if a stop event or t_max came first
    """
    events = [(planeEvent(index, value), 0, 1)] + [(e, 0, 1) for e in stop_events]
    states = [np.asarray(s, dtype=float) for s in states]
    tfs = np.array([s[6] + t_max for s in states])
    results = integrator.integrate_dense_parallel(states, tfs, events, nthreads)

    first = []
    for s, (_, locs) in zip(states, results, strict=True):
        times = [abs(np.array(loc[0])[6] - s[6]) if len(loc) else np.inf for loc in locs]
        first.append(float(np.array(locs[0][0])[6]) if len(locs[0]) and np.argmin(times) == 0 else None)

    hit = [i for i, t in enumerate(first) if t is not None]
    crossings = [None] * len(states)
    if not hit:
        return crossings
    ics = [states[i] for i in hit]
    t_cross = np.array([first[i] for i in hit])
    for _ in range(2):
        xs = np.array(integrator.integrate_parallel(ics, t_cross, nthreads))
        t_cross = t_cross - (xs[:, index] - value) / xs[:, index + 3]
    xs = integrator.integrate_parallel(ics, t_cross, nthreads)
    for i, x in zip(hit, xs, strict=True):
        crossings[i] = np.array(x)
    return crossings


def apsisEvent(center=None, n=7):
    """
    ASSET event for the radial velocity relative to a fixed point, zero at a periapsis or apoapsis about it

    In a rotating frame the radial velocity relative to a point on the rotation axis's plane equals the inertial one,
    so this is also the inertial apsis condition about a primary of the CR3BP or BCR4BP.

    Parameters
    ----------
    center : array_like, optional
        Reference point (default the origin), e.g. ode.P1 for the Earth in the Earth-Moon CR3BP
    n : int
        State size including time (7 for [r, v, t], 8 for the BCR4BP's [r, v, theta, t])

    Returns
    -------
    event : asset_asrl.VectorFunctions.ScalarFunction
        (r - center) . v, increasing through zero at a periapsis (in forward time)
    """
    X = Args(n)
    s = X.head3() if center is None else X.head3() - np.asarray(center, dtype=float)
    return s.dot(X.segment3(3))


def radiusEvent(radius, center=None, n=7):
    """
    ASSET event for the distance from a fixed point reaching a radius

    Parameters
    ----------
    radius : float
        Sphere radius
    center : array_like, optional
        Sphere center (default the origin)
    n : int
        State size including time

    Returns
    -------
    event : asset_asrl.VectorFunctions.ScalarFunction
        |r - center| - radius, increasing through zero when leaving the sphere (in forward time)
    """
    X = Args(n)
    s = X.head3() if center is None else X.head3() - np.asarray(center, dtype=float)
    return s.norm() - radius


def propagateToEvent(
    ode,
    integrator,
    states,
    t_max,
    event,
    direction=0,
    accept=None,
    stop_events=(),
    stop_at_first=False,
    nthreads=8,
    polish=3,
):
    """
    Accurate state at the first accepted occurrence of an event, for many initial states

    All occurrences of the event are located during the integration (it does not stop at the first), the first one
    whose interpolated state passes accept is chosen, and its time is polished with Newton steps on the re-integrated
    state (one re-integration to the event time, then steps of the small time correction). An occurrence at the
    initial time (e.g. starting exactly at an apsis) is skipped. The interpolated event time is already close, so each
    Newton step is clamped to 1e-6 max(1, |t_max|) (a degenerate event rate, e.g. an
    apsis deep inside a primary, would otherwise send the re-integration far away). The ODE must have no controls:
    states are [x..., t] with time last.

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        ODE of the integrator, used for the event rate (ode.vf())
    integrator : ASSET integrator
        Integrator of the ODE (see utils.asset.highAccuracyIntegrator)
    states : list of np.ndarray
        Initial states, time last
    t_max : float or array_like
        Signed propagation time limit (negative to propagate backward), one for all states or one per state
    event : asset_asrl.VectorFunctions.ScalarFunction
        Event function of the full state (e.g. apsisEvent, radiusEvent, planeEvent)
    direction : int
        0 for every zero crossing, +1 or -1 for crossings where the event increases or decreases along the
        integration direction (so in backward integration +1 means decreasing in time)
    accept : callable, optional
        accept(state) -> bool on the interpolated event state, e.g. a radius limit; default accepts every occurrence
    stop_events : sequence of asset_asrl.VectorFunctions.ScalarFunction, optional
        Events that end a propagation (e.g. an impact or an escape), so later occurrences are not found
    stop_at_first : bool
        End each propagation at the first occurrence instead of integrating to t_max (much faster when only the first
        one is wanted; accept must then be None)
    nthreads : int
        Number of threads
    polish : int
        Number of Newton steps on the event time

    Returns
    -------
    hits : list of np.ndarray or None
        Event state for each initial state, or None if no accepted occurrence came before a stop event or t_max
    """
    if stop_at_first and accept is not None:
        raise ValueError("propagateToEvent: stop_at_first needs accept=None")
    events = [(event, direction, 1 if stop_at_first else 0)] + [(e, 0, 1) for e in stop_events]
    states = [np.asarray(s, dtype=float) for s in states]
    if not states:
        return []
    t_max = np.broadcast_to(np.asarray(t_max, dtype=float), (len(states),))
    tfs = np.array([s[-1] + dt for s, dt in zip(states, t_max, strict=True)])
    results = integrator.integrate_parallel(states, tfs, events, nthreads)  # final states and event locations only

    t_scale = max(1.0, float(np.max(np.abs(t_max))))
    t_hit = [None] * len(states)
    t_skip = 1.0e-10 * t_scale
    redo = []
    for k, (_, locs) in enumerate(results):
        for loc in locs[0]:
            x = np.asarray(loc, dtype=float)
            if abs(x[-1] - states[k][-1]) <= t_skip:
                if stop_at_first:  # the propagation stopped at an occurrence at the initial time
                    redo.append(k)
                continue
            if accept is None or accept(x):
                t_hit[k] = float(x[-1])
                break
    if redo:  # restart those a tiny step later, past the occurrence at the initial time
        nudge = 1.0e3 * t_skip * np.sign(t_max[redo])
        later = integrator.integrate_parallel(
            [states[k] for k in redo], [states[k][-1] + d for k, d in zip(redo, nudge, strict=True)], nthreads
        )
        again = propagateToEvent(
            ode,
            integrator,
            [np.asarray(x) for x in later],
            t_max[redo] - nudge,
            event,
            direction,
            None,
            stop_events,
            True,
            nthreads,
            0,
        )
        for k, x in zip(redo, again, strict=True):
            t_hit[k] = None if x is None else float(x[-1])

    hit = [k for k, t in enumerate(t_hit) if t is not None]
    out = [None] * len(states)
    if not hit:
        return out
    # re-integrate once from the initial states to the event times, then take the Newton steps from there (each
    # step integrates only the small time correction)
    vf = ode.vf()
    t = np.array([t_hit[k] for k in hit])
    xs = [np.asarray(x) for x in integrator.integrate_parallel([states[k] for k in hit], t, nthreads)]
    dt_max = 1.0e-6 * t_scale
    for _ in range(polish):
        t_new = np.empty(len(xs))
        for i, x in enumerate(xs):
            rate = np.dot(np.asarray(event.jacobian(x)).ravel(), np.r_[np.asarray(vf.compute(x)).ravel(), 1.0])
            step = float(np.asarray(event.compute(x)).ravel()[0]) / rate if rate != 0.0 else 0.0
            t_new[i] = x[-1] - np.clip(step, -dt_max, dt_max)
        xs = [np.asarray(x) for x in integrator.integrate_parallel(xs, t_new, nthreads)]
    for k, x in zip(hit, xs, strict=True):
        out[k] = np.array(x)
    return out


def propagateToApsis(
    ode, integrator, states, t_max, center=None, periapsis=True, r_max=np.inf, stop_events=(), nthreads=8
):
    """
    Accurate state at the first periapsis (or apoapsis) about a fixed point within a radius, for many initial states

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        ODE of the integrator (no controls)
    integrator : ASSET integrator
        Integrator of the ODE
    states : list of np.ndarray
        Initial states, time last
    t_max : float
        Signed propagation time limit (negative to propagate backward)
    center : array_like, optional
        Reference point (default the origin), e.g. the Earth's position in a rotating frame
    periapsis : bool
        Find periapses (True) or apoapses (False)
    r_max : float
        Only apses closer than this to the center count (e.g. to skip distant periapses on the way)
    stop_events, nthreads
        See propagateToEvent

    Returns
    -------
    apses : list of np.ndarray or None
        Apsis state for each initial state, or None

    Notes
    -----
    Every propagation ends at its apsis. For a periapsis within a finite r_max this takes two passes: to the first
    inward crossing of r_max (skipped for a state already inside), then to the next periapsis, which is the first
    periapsis inside r_max. An apoapsis within a finite r_max is found by recording every apsis to t_max instead.
    """
    states = [np.asarray(s, dtype=float) for s in states]
    n = len(states[0])
    c = np.zeros(3) if center is None else np.asarray(center, dtype=float)
    apse = apsisEvent(c, n)
    direction = (1 if periapsis else -1) * (1 if t_max > 0 else -1)
    kw = {"stop_events": stop_events, "nthreads": nthreads}
    if not np.isfinite(r_max):
        return propagateToEvent(ode, integrator, states, t_max, apse, direction, stop_at_first=True, **kw)
    if not periapsis:
        accept = lambda x: np.linalg.norm(x[0:3] - c) < r_max  # noqa: E731
        return propagateToEvent(ode, integrator, states, t_max, apse, direction, accept=accept, **kw)

    # pass 1: first inward crossing of r_max (the radius event decreases along the integration direction)
    starts = [s if np.linalg.norm(s[0:3] - c) < r_max else None for s in states]
    outside = [k for k, s in enumerate(starts) if s is None]
    if outside:
        entries = propagateToEvent(
            ode, integrator, [states[k] for k in outside], t_max, radiusEvent(r_max, c, n), -1, stop_at_first=True, **kw
        )
        for k, e in zip(outside, entries, strict=True):
            starts[k] = e
    # pass 2: the next periapsis, within the remaining time
    idx = [k for k, s in enumerate(starts) if s is not None]
    out = [None] * len(states)
    if idx:
        remaining = [states[k][-1] + t_max - starts[k][-1] for k in idx]
        apses = propagateToEvent(
            ode, integrator, [starts[k] for k in idx], remaining, apse, direction, stop_at_first=True, **kw
        )
        for k, a in zip(idx, apses, strict=True):
            out[k] = a
    return out


def solveApsisRadius(
    ode,
    integrator,
    make_state,
    p_lo,
    p_hi,
    radius,
    t_max,
    center=None,
    periapsis=True,
    r_max=np.inf,
    stop_events=(),
    xtol=1.0e-13,
    rtol=1.0e-10,
):
    """
    One-parameter shooting: the parameter value whose first apsis (see propagateToApsis) is at a target radius

    Typical uses: the arrival angle of a backward-propagated lunar arrival whose departure perigee is a parking orbit,
    or the burn size that puts a periapsis at a target altitude. The apsis radius as a function of the parameter can
    jump where a different apsis becomes the first one within r_max; a bracket that straddles such a jump converges
    onto the jump, not a root. Those are rejected by two checks: the radius residual, and the apsis time at the
    solution, which must lie between the apsis times at the bracket ends (with a 10 % margin of their difference).

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        ODE of the integrator (no controls)
    integrator : ASSET integrator
        Integrator of the ODE
    make_state : callable
        make_state(p) -> initial state (time last). It may do its own work, e.g. propagate an earlier leg in another
        model and return the patch state.
    p_lo, p_hi : float
        Bracket of the parameter, with the apsis radius minus the target of opposite signs at the ends
    radius : float
        Target apsis radius
    t_max, center, periapsis, r_max, stop_events
        See propagateToApsis
    xtol, rtol : float
        brentq tolerances on the parameter

    Returns
    -------
    p : float
        Parameter value
    apsis : np.ndarray
        Apsis state of make_state(p)

    Raises
    ------
    ValueError
        If an end of the bracket has no apsis, or the ends do not bracket the target radius
    RuntimeError
        If the solution fails the radius or apsis-time check (a jump between apses, not a root)
    """
    c = np.zeros(3) if center is None else np.asarray(center, dtype=float)

    def apsis(p):
        hit = propagateToApsis(ode, integrator, [make_state(p)], t_max, c, periapsis, r_max, stop_events, nthreads=1)[0]
        if hit is None:
            raise ValueError(f"solveApsisRadius: no apsis for parameter {p!r}")
        return hit

    ends = [apsis(p_lo), apsis(p_hi)]
    f_ends = [np.linalg.norm(x[0:3] - c) - radius for x in ends]
    if f_ends[0] * f_ends[1] > 0.0:
        raise ValueError("solveApsisRadius: the parameter bracket does not bracket the target radius")
    p = brentq(lambda q: np.linalg.norm(apsis(q)[0:3] - c) - radius, p_lo, p_hi, xtol=xtol, rtol=rtol)
    x = apsis(p)
    t_ends = sorted(e[-1] for e in ends)
    margin = 0.1 * (t_ends[1] - t_ends[0]) + 1.0e-9 * max(1.0, abs(t_max))
    residual = abs(np.linalg.norm(x[0:3] - c) - radius)
    if residual > 1.0e-6 * radius or not t_ends[0] - margin <= x[-1] <= t_ends[1] + margin:
        raise RuntimeError(f"solveApsisRadius: converged onto a jump between apses (radius residual {residual:.2e})")
    return p, x


def trueAnomalyNodes(ode, integrator, state0, period, anomalies, gm, center="P2", n_samples=4000):
    """
    States of a periodic CR3BP orbit at given osculating true anomalies about a primary

    The true anomaly is that of utils.general.computeOsculatingElements. The orbit is sampled densely over one period
    from state0, the samples bracket each anomaly, and each crossing time is solved with brentq on the re-integrated
    state. An orbit whose osculating anomaly increases monotonically (e.g. an NRHO about the Moon) has one node per
    anomaly. Equal anomaly steps are far from equal time steps on an eccentric orbit: an NRHO sweeps most of its
    anomaly within hours of perilune.

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        CR3BP ODE (P1, P2, lstar, vstar)
    integrator : ASSET integrator
        Integrator of the ODE (see utils.asset.highAccuracyIntegrator)
    state0 : array_like
        State on the orbit, [r, v, t] (7)
    period : float
        Orbit period
    anomalies : array_like
        True anomalies (rad); any value, compared modulo 2 pi
    gm : float
        Gravitational parameter of the center, in the dimensional units of ode.lstar and ode.vstar
    center : str
        Center of the osculating conic ("P2", "P1", ...; see computeOsculatingElements)
    n_samples : int
        Number of samples over the period used to bracket the crossings

    Returns
    -------
    nodes : list of dict
        One per crossing over one period, in the order of anomalies (then time): "anomaly" (rad, as given), "state"
        (7), "time" (time since state0, in [-1e-6 period, period); a node at state0 may sit a hair before it)
    """
    state0 = np.asarray(state0, dtype=float)
    t0 = state0[6]
    tol = 1.0e-6 * period  # crossings closer than this are one node

    def anomaly(x):
        x = np.asarray(x, dtype=float)
        elems = computeOsculatingElements(x, ode, gm, center)
        if np.isfinite(elems[5]):
            return elems[5]
        # ASSET takes the anomaly from an arccos: NaN when round-off puts its argument past +-1 at an exact apsis
        a, e = elems[0], elems[1]
        r = np.linalg.norm(x[0:3] - np.asarray(getattr(ode, center))) * ode.lstar
        return 0.0 if abs(r - a * (1.0 - e)) <= abs(r - a * (1.0 + e)) else np.pi

    def wrapped(nu, target):
        return np.angle(np.exp(1j * (nu - target)))

    dense = np.array(integrator.integrate_dense(state0, t0 + period, n_samples))
    nus = np.array([anomaly(x) for x in dense])
    nodes = []
    for target in np.atleast_1d(anomalies):
        g = wrapped(nus, target)

        def f(t, target=target):
            return wrapped(anomaly(integrator.integrate(state0, t)), target)

        times = []
        for i in range(len(dense) - 1):
            if g[i] == 0.0:
                times.append(dense[i, 6])
            elif g[i] * g[i + 1] < 0.0 and abs(g[i] - g[i + 1]) < np.pi:  # a crossing, not the wrap at target + pi
                times.append(brentq(f, dense[i, 6], dense[i + 1, 6], xtol=1.0e-14, rtol=1.0e-14))
        # fold the crossings into one period, a crossing just before t0 + period being the node at t0 (the anomaly
        # from an arccos is good to ~1e-8 rad at an apsis, so a node at a state0 on an apsis can land on either side)
        rel = sorted(((t - t0 + tol) % period) - tol for t in times)
        for k, dt in enumerate(rel):
            if k and dt - rel[k - 1] < tol:
                continue
            state = state0.copy() if dt == 0.0 else np.array(integrator.integrate(state0, t0 + dt))
            nodes.append({"anomaly": float(target), "state": state, "time": dt})
    return nodes
