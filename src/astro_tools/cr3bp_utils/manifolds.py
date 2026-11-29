"""
manifolds.py

Compute CR3BP Periodic Orbit Manifolds

Functions
---------
getManifoldsDrDv                 : returns manifolds computed by perturbing position and velocity along eigenvector
getManifoldsDr                   : returns manifolds computed by perturbing position along eigenvector
getManifoldInitialConditionsDrDv : returns manifold initial conditions computed by
                                   perturbing position and velocity along eigenvector
getManifoldInitialConditionsDr   : returns manifold initial conditions computed by perturbing position along eigenvector
planeEvent                       : ASSET event for a position coordinate reaching a value (a hyperplane section)
propagateToPlane                 : accurate first crossings of a hyperplane for many initial states (parallel)

Classes
-------
ManifoldBranch : one branch of a periodic orbit's stable or unstable manifold, parameterized by orbit phase
"""

import numpy as np
from asset_asrl.VectorFunctions import Arguments as Args

from ..astro import jacobi
from ..utils.asset import highAccuracyIntegrator
from ..utils.general import M_TO_KM
from .stm import computeStableUnstableEigenvectors, computeStmParallel


def getManifoldsDrDv(
    ode, orbit_in: list, dx: float, dt: float, events: list = [], nman: int = 50, stable: bool = True, ncores: int = 8
):
    """
    Compute Periodic Orbit Manifolds by perturbing both position and velocity of the states along the orbit

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        Generic ASSET ODE
    orbit_in : list of array
        Periodic Orbit
    dx : float
        Step size off manifolds
    dt : float
        Manifold propagation time
    events : list
        List of ASSET integrator event conditions
    nman : int
        Number of manifolds to compute
    stable : bool
        Compute stable manifolds (True) or Unstable Manifolds (False)
    ncores : int
        Number of cores to use in parallel integration (default 8)

    Returns
    -------
    manifolds : list
        Periodic Orbit Manifolds

    """
    integrator = ode.integrator("DOPRI87", 1e-4)
    integrator.setAbsTol(1.0e-13)

    period = orbit_in[-1][6]
    orbit = integrator.integrate_dense(orbit_in[0], period, nman)

    tfs = [o[6] + period for o in orbit]
    stms = computeStmParallel(ode, orbit, tfs, ncores)

    ics = []  # initial conditions of perturbed points

    manifolds = []

    for i, stm in enumerate(stms):
        stable_vec, unstable_vec = computeStableUnstableEigenvectors(stm)

        vec = stable_vec if stable else unstable_vec

        x_plus = np.copy(orbit[i])
        x_plus[-1] = 0.0
        x_plus[:6] += vec[:6] / np.linalg.norm(vec[:3]) * dx

        x_minus = np.copy(orbit[i])
        x_minus[-1] = 0.0
        x_minus[:6] -= vec[:6] / np.linalg.norm(vec[:3]) * dx

        ics.append(x_plus)
        ics.append(x_minus)

    if stable:
        dt = -dt

    ts = [ic[6] + dt for ic in ics]

    if events:
        results = integrator.integrate_dense_parallel(ics, ts, events, ncores)
        for result in results:
            traj, event_locs = result
            if len(event_locs[0]) > 0:
                traj.pop()
                traj.append(event_locs[0][1])

            manifolds.append(traj)

    else:
        manifolds = integrator.integrate_dense_parallel(ics, ts, ncores)

    return manifolds


def getManifoldsDr(
    ode, orbit_in: list, dx: float, dt: float, events: list = [], nman: int = 50, stable: bool = True, ncores: int = 8
):
    """
    Compute Periodic Orbit Manifolds by only perturbing the position of the states along the orbit

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        Generic ASSET ODE
    orbit_in : list of array
        Periodic Orbit
    dx : float
        Step size off manifolds
    dt : float
        Manifold propagation time
    events : list
        List of ASSET integrator event conditions
    nman : int
        Number of manifolds to compute
    stable : bool
        Compute stable manifolds (True) or Unstable Manifolds (False)
    ncores : int
        Number of cores to use in parallel integration (default 8)

    Returns
    -------
    manifolds : list
        Periodic Orbit Manifolds

    """
    integrator = ode.integrator("DOPRI87", 1e-4)
    integrator.setAbsTol(1.0e-13)

    period = orbit_in[-1][6]
    orbit = integrator.integrate_dense(orbit_in[0], period, nman)

    tfs = [o[6] + period for o in orbit]
    stms = computeStmParallel(ode, orbit, tfs, ncores)

    ics = []  # initial conditions of perturbed points

    manifolds = []

    for i, stm in enumerate(stms):
        stable_vec, unstable_vec = computeStableUnstableEigenvectors(stm)

        vec = stable_vec if stable else unstable_vec

        x_plus = np.copy(orbit[i])
        x_plus[-1] = 0.0
        x_plus[:3] += vec[:3] / np.linalg.norm(vec[:3]) * dx

        x_minus = np.copy(orbit[i])
        x_minus[-1] = 0.0
        x_minus[:3] -= vec[:3] / np.linalg.norm(vec[:3]) * dx

        ics.append(x_plus)
        ics.append(x_minus)

    if stable:
        dt = -dt

    ts = [ic[6] + dt for ic in ics]

    if events:
        results = integrator.integrate_dense_parallel(ics, ts, events, ncores)
        for result in results:
            traj, event_locs = result
            if len(event_locs[0]) > 0:
                traj.pop()
                traj.append(event_locs[0][1])

            manifolds.append(traj)

    else:
        manifolds = integrator.integrate_dense_parallel(ics, ts, ncores)

    return manifolds


def getManifoldInitialConditionsDrDv(
    ode, orbit_in: list, dx: float, dt: float, nman: int = 50, stable: bool = True, ncores: int = 8
):
    """
    Compute Periodic Orbit Manifolds Initial Conditions only by perturbing both position and velocity of the states
    along the orbit.

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        Generic ASSET ODE
    orbit_in : list of array
        Periodic Orbit
    dx : float
        Step size off manifolds
    dt : float
        Manifold propagation time
    nman : int
        Number of manifolds to compute
    stable : bool
        Compute stable manifolds (True) or Unstable Manifolds (False)
    ncores : int
        Number of cores to use in parallel integration (default 8)

    Returns
    -------
    ics, ts : tuple of list
        Periodic Orbit Manifolds Initial Conditions and Final Integration Times

    """
    print(f"Perturbation Magnitude: {dx * ode.lstar * M_TO_KM} km | {dx * ode.vstar} m/s")

    integrator = ode.integrator("DOPRI87", 1e-4)
    integrator.setAbsTol(1.0e-13)

    period = orbit_in[-1][6]
    orbit = integrator.integrate_dense(orbit_in[0], period, nman)

    tfs = [o[6] + period for o in orbit]
    stms = computeStmParallel(ode, orbit, tfs, ncores)

    ics = []  # initial conditions of perturbed points

    for i, stm in enumerate(stms):
        stable_vec, unstable_vec = computeStableUnstableEigenvectors(stm)

        vec = stable_vec if stable else unstable_vec

        x_plus = np.copy(orbit[i])
        x_plus[-1] = 0.0
        x_plus[:6] += vec[:6] / np.linalg.norm(vec[:3]) * dx

        x_minus = np.copy(orbit[i])
        x_minus[-1] = 0.0
        x_minus[:6] -= vec[:6] / np.linalg.norm(vec[:3]) * dx

        ics.append(x_plus)
        ics.append(x_minus)

    if stable:
        dt = -dt

    ts = [ic[6] + dt for ic in ics]

    return ics, ts


def getManifoldInitialConditionsDr(
    ode, orbit_in: list, dx: float, dt: float, nman: int = 50, stable: bool = True, ncores: int = 8
):
    """
    Compute Periodic Orbit Manifolds Initial Conditions only by only perturbing position of the states along the orbit

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        Generic ASSET ODE
    orbit_in : list of array
        Periodic Orbit
    dx : float
        Step size off manifolds
    dt : float
        Manifold propagation time
    nman : int
        Number of manifolds to compute
    stable : bool
        Compute stable manifolds (True) or Unstable Manifolds (False)
    ncores : int
        Number of cores to use in parallel integration (default 8)

    Returns
    -------
    ics, ts : tuple of list
        Periodic Orbit Manifolds Initial Conditions and Final Integration Times
    """
    print(f"Perturbation Magnitude: {dx * ode.lstar * M_TO_KM} km")

    integrator = ode.integrator("DOPRI87", 1e-4)
    integrator.setAbsTol(1.0e-13)

    period = orbit_in[-1][6]
    orbit = integrator.integrate_dense(orbit_in[0], period, nman)

    tfs = [o[6] + period for o in orbit]
    stms = computeStmParallel(ode, orbit, tfs, ncores)

    ics = []  # initial conditions of perturbed points

    for i, stm in enumerate(stms):
        stable_vec, unstable_vec = computeStableUnstableEigenvectors(stm)

        vec = stable_vec if stable else unstable_vec

        x_plus = np.copy(orbit[i])
        x_plus[-1] = 0.0
        x_plus[:3] += vec[:3] / np.linalg.norm(vec[:3]) * dx

        x_minus = np.copy(orbit[i])
        x_minus[-1] = 0.0
        x_minus[:3] -= vec[:3] / np.linalg.norm(vec[:3]) * dx

        ics.append(x_plus)
        ics.append(x_minus)

    if stable:
        dt = -dt

    ts = [ic[6] + dt for ic in ics]

    return ics, ts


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


class ManifoldBranch:
    """
    One branch of the stable or unstable manifold of a periodic orbit, parameterized by orbit phase

    The monodromy eigenvector at the initial state is mapped to phase tau with the STM, Phi(tau) v, instead of
    re-solving the eigenproblem at every point. That keeps the sign, and so the branch, consistent around the orbit.
    The step-off is a displacement of length step in position along that direction (velocity scaled with it). With
    jacobi_level set, the step-off speed is then rescaled onto that energy surface (the eigen-direction is tangent
    to the surface, so the correction is second order in step).

    Attributes
    ----------
    eigenvalue : float
        Monodromy eigenvalue of the branch (|lambda| > 1 unstable, < 1 stable)
    eigenvector : np.ndarray, shape (6,)
        Monodromy eigenvector at phase 0
    exponent : float
        Characteristic exponent ln|lambda| / period (e-folding rate per non-dimensional time)
    """

    def __init__(self, ode, state0, period, stable, step, sign=1, jacobi_level=None, integrator=None):
        """
        Parameters
        ----------
        ode : asset_asrl.OptimalControl.ODEBase
            ASSET CR3BP ODE
        state0 : np.ndarray, shape (7,)
            State on the periodic orbit at phase 0
        period : float
            Orbit period
        stable : bool
            Stable branch (propagated backward in time) or unstable branch (forward)
        step : float
            Step-off distance in position (non-dimensional)
        sign : int
            +1 or -1: which side of the orbit (the two half-branches)
        jacobi_level : float, optional
            Put every step-off state exactly on this Jacobi constant (normally the orbit's own)
        integrator : ASSET integrator, optional
            Default utils.asset.highAccuracyIntegrator(ode)
        """
        self.ode = ode
        self.mu = ode.mu
        self.state0 = np.array(state0, dtype=float)
        self.state0[6] = 0.0
        self.period = period
        self.stable = stable
        self.step = step
        self.sign = sign
        self.jacobi_level = jacobi_level
        self.integrator = integrator or highAccuracyIntegrator(ode)

        _, jac = self.integrator.integrate_stm(self.state0, period)
        eig_val, eig_vec = np.linalg.eig(np.array(jac)[0:6, 0:6])
        k = np.argmin(np.abs(eig_val)) if stable else np.argmax(np.abs(eig_val))
        self.eigenvalue = float(np.real(eig_val[k]))
        self.eigenvector = np.real(eig_vec[:, k])
        self.exponent = np.log(abs(self.eigenvalue)) / period

    def direction(self):
        """Return the time direction of propagation away from the orbit (+1 unstable, -1 stable)."""
        return -1.0 if self.stable else 1.0

    def orbit_state(self, tau):
        """Return the periodic orbit state at phase tau and the STM from phase 0."""
        tau = tau % self.period
        if tau == 0.0:
            return self.state0.copy(), np.eye(6)
        x, jac = self.integrator.integrate_stm(self.state0, tau)
        return np.array(x), np.array(jac)[0:6, 0:6]

    def step_off(self, tau):
        """
        Step-off state at orbit phase tau

        Parameters
        ----------
        tau : float
            Orbit phase (time since state0)

        Returns
        -------
        state : np.ndarray, shape (7,)
            Displaced state, with time set to 0
        """
        x, stm = self.orbit_state(tau)
        vec = stm @ self.eigenvector
        vec /= np.linalg.norm(vec[0:3])
        state = x.copy()
        state[0:6] += self.sign * self.step * vec
        state[6] = 0.0
        if self.jacobi_level is not None:
            two_u = jacobi(np.concatenate([state[0:3], np.zeros(3)]), self.mu)  # 2U at the step-off position
            state[3:6] *= np.sqrt(max(two_u - self.jacobi_level, 0.0)) / np.linalg.norm(state[3:6])
        return state

    def propagate(self, tau, duration, n=400):
        """
        Dense manifold trajectory from the step-off at phase tau (backward in time for a stable branch)

        Parameters
        ----------
        tau : float
            Orbit phase
        duration : float
            Propagation time (positive; the branch sets the direction)
        n : int
            Number of output intervals

        Returns
        -------
        traj : np.ndarray, shape (n + 1, 7)
            Manifold trajectory
        """
        return np.array(self.integrator.integrate_dense(self.step_off(tau), self.direction() * duration, n))

    def to_plane(self, taus, index, value, t_max, stop_events=(), nthreads=8):
        """
        First crossing of the plane state[index] = value for each phase

        Parameters
        ----------
        taus : float or array_like
            Orbit phases
        index : int
            Position index of the plane (0 = x, 1 = y, 2 = z)
        value : float
            Plane location
        t_max : float
            Propagation time limit (positive; the branch sets the direction)
        stop_events : sequence, optional
            Events that end a propagation without a crossing
        nthreads : int
            Number of threads

        Returns
        -------
        crossings : np.ndarray, shape (n, 7)
            Crossing states, with NaN rows where the plane was not reached first
        """
        states = [self.step_off(t) for t in np.atleast_1d(taus)]
        out = propagateToPlane(self.integrator, states, self.direction() * t_max, index, value, stop_events, nthreads)
        return np.array([np.full(7, np.nan) if c is None else c for c in out])

    def section_cut(self, n, index, value, t_max, stop_events=(), nthreads=8):
        """
        First cut of the branch with the plane state[index] = value, from n evenly spaced orbit phases

        Parameters
        ----------
        n : int
            Number of step-off phases in [0, period)
        index, value, t_max, stop_events, nthreads
            See to_plane

        Returns
        -------
        cut : dict
            "tau" (step-off phases, shape (n,)) and "states" (crossing states, shape (n, 7), NaN rows where the
            plane was not reached first). This is the input format of connections.findConnections.
        """
        taus = np.linspace(0.0, self.period, n, endpoint=False)
        return {"tau": taus, "states": self.to_plane(taus, index, value, t_max, stop_events, nthreads)}
