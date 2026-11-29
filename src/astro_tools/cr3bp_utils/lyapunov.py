"""
lyapunov.py

Planar Lyapunov orbits about the collinear Lagrange points, solved with ASSET integrators

The orbits are symmetric about the x-axis, so each is fixed by one perpendicular x-axis crossing: the state
[x0, 0, 0, 0, vy0, 0] and the half-period. States are ASSET 7-vectors [x, y, z, vx, vy, vz, t].

Functions
---------
highAccuracyIntegrator : DOPRI87 integrator with tight tolerances for periodic orbit and manifold work
lyapunovLinearGuess    : initial state and half-period from the linearized in-plane oscillation at a collinear point
correctLyapunov        : single-shooting corrector (x0 held fixed) for a perpendicular x-axis crossing
lyapunovFamily         : natural parameter continuation in x0, from a small orbit down to a Jacobi constant
lyapunovAtJacobi       : the family member with a prescribed Jacobi constant
"""

import numpy as np

from ..astro import cr3bpOde, jacobi, lagrangePointEigendecomp
from .events import xAxisCrossEvent


def highAccuracyIntegrator(ode, tol=1.0e-13):
    """
    DOPRI87 integrator with tight tolerances

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        ASSET CR3BP ODE
    tol : float
        Absolute and relative tolerance (default 1e-13)

    Returns
    -------
    integrator : ASSET integrator
        Integrator with the event tolerance set below the step tolerance
    """
    integrator = ode.integrator("DOPRI87", 1.0e-4)
    integrator.setAbsTol(tol)
    integrator.setRelTol(tol)
    integrator.EventTol = 1.0e-14
    integrator.MaxEventIters = 50
    return integrator


def lyapunovLinearGuess(mu, x_lpoint, amplitude):
    """
    Return an initial guess for a small planar Lyapunov orbit from the linearized dynamics at a collinear point

    Parameters
    ----------
    mu : float
        CR3BP mass ratio
    x_lpoint : float
        x coordinate of the collinear Lagrange point (non-dimensional)
    amplitude : float
        Signed x offset of the x-axis crossing from the Lagrange point (non-dimensional)

    Returns
    -------
    state0 : np.ndarray, shape (7,)
        [x0, 0, 0, 0, vy0, 0, 0] on the linear in-plane center mode
    t_half : float
        Half of the linear period, pi / omega
    """
    eig_val, eig_vec = lagrangePointEigendecomp(np.array([x_lpoint, 0.0, 0.0]), mu)
    # in-plane center mode: imaginary eigenvalue whose eigenvector moves x (the out-of-plane mode only moves z)
    k = max(range(6), key=lambda i: np.imag(eig_val[i]) * (abs(eig_vec[0, i]) > 1.0e-8))
    omega = np.imag(eig_val[k])
    vec = eig_vec[:, k] / eig_vec[0, k]  # x real, y and vx imaginary, vy real: a perpendicular x-axis crossing
    state0 = np.zeros(7)
    state0[0] = x_lpoint + amplitude
    state0[4] = np.real(vec[4]) * amplitude
    return state0, np.pi / omega


def correctLyapunov(ode, state0, t_half, tol=1.0e-11, max_iter=30, integrator=None):
    """
    Correct vy0 (x0 held fixed) so the next x-axis crossing is perpendicular (vx = 0)

    Each iteration integrates to the next y = 0 crossing with an event, then re-integrates the state and STM to the
    crossing time (ASSET event states are interpolated and not accurate enough for the update).

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        ASSET CR3BP ODE
    state0 : np.ndarray, shape (7,)
        Initial guess [x0, 0, 0, 0, vy0, 0, 0]
    t_half : float
        Guess of the time to the next x-axis crossing
    tol : float
        Convergence tolerance on |vx| at the crossing
    max_iter : int
        Maximum number of iterations
    integrator : ASSET integrator, optional
        Integrator to use (default highAccuracyIntegrator(ode))

    Returns
    -------
    state0 : np.ndarray, shape (7,)
        Corrected initial state
    t_half : float
        Half-period

    Raises
    ------
    RuntimeError
        If no x-axis crossing is found or the corrector does not converge
    """
    integrator = integrator or highAccuracyIntegrator(ode)
    state0 = np.array(state0, dtype=float)
    state0[6] = 0.0
    events = [(xAxisCrossEvent(), 0, 1)]
    for _ in range(max_iter):
        # leave the axis first, so the event does not fire at t = 0
        start = np.array(integrator.integrate(state0, 0.2 * t_half))
        _, event_locs = integrator.integrate_dense(start, 3.0 * t_half, events)
        if len(event_locs[0]) == 0:
            raise RuntimeError(f"Lyapunov corrector: no x-axis crossing from x0 = {state0[0]:.8f}")
        t_half = float(np.array(event_locs[0][0])[6])
        xf, jac = integrator.integrate_stm(state0, t_half)
        xf = np.array(xf)
        if abs(xf[3]) < tol:
            return state0, t_half
        phi = np.array(jac)[0:6, 0:6]
        acc = cr3bpOde(xf[0:6], 0.0, ode.mu)
        # dvx_f = (Phi_34 - Phi_14 * ax / vy) dvy0, with the crossing time shift that keeps y_f = 0
        state0[4] -= xf[3] / (phi[3, 4] - phi[1, 4] * acc[3] / acc[1])
    raise RuntimeError(f"Lyapunov corrector did not converge in {max_iter} iterations (x0 = {state0[0]:.8f})")


def _member(ode, state0, t_half):
    """Family member record."""
    return {"state0": state0, "period": 2.0 * t_half, "jacobi": jacobi(state0[0:6], ode.mu)}


def lyapunovFamily(ode, x_lpoint, jacobi_stop, side=None, amplitude0=1.0e-3, step=2.0e-3, max_members=500):
    """
    Planar Lyapunov family by natural parameter continuation in the fixed x-axis crossing x0

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        ASSET CR3BP ODE
    x_lpoint : float
        x coordinate of the collinear Lagrange point (non-dimensional)
    jacobi_stop : float
        Stop after the first member with a Jacobi constant below this value
    side : int, optional
        +1 or -1: which x-axis crossing is held fixed and stepped. The default is the crossing away from P2, which
        stays well-behaved as the orbits grow toward P2
    amplitude0 : float
        x offset of the first (linear) orbit from the Lagrange point
    step : float
        Continuation step in x0
    max_members : int
        Safety limit on the number of members

    Returns
    -------
    family : list of dict
        Members with keys "state0" (7-vector), "period", and "jacobi", in order of decreasing Jacobi constant
    """
    if side is None:
        side = -1 if x_lpoint < 1.0 - ode.mu else 1
    integrator = highAccuracyIntegrator(ode)
    guess, t_half = lyapunovLinearGuess(ode.mu, x_lpoint, side * amplitude0)
    state0, t_half = correctLyapunov(ode, guess, t_half, integrator=integrator)
    family = [_member(ode, state0, t_half)]
    while family[-1]["jacobi"] > jacobi_stop and len(family) < max_members:
        prev = family[-1]["state0"]
        guess = prev.copy()
        guess[0] += side * step
        if len(family) == 1:  # linear scaling of vy0 with amplitude
            guess[4] = prev[4] * (guess[0] - x_lpoint) / (prev[0] - x_lpoint)
        else:  # secant predictor
            older = family[-2]["state0"]
            guess[4] = prev[4] + (prev[4] - older[4]) * (guess[0] - prev[0]) / (prev[0] - older[0])
        state0, t_half = correctLyapunov(ode, guess, t_half, integrator=integrator)
        family.append(_member(ode, state0, t_half))
    return family


def lyapunovAtJacobi(ode, x_lpoint, jacobi_target, side=None, tol=1.0e-12, max_iter=30, **family_kwargs):
    """
    Planar Lyapunov orbit with a prescribed Jacobi constant

    Continues the family until it brackets the target, then runs a secant iteration on x0.

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        ASSET CR3BP ODE
    x_lpoint : float
        x coordinate of the collinear Lagrange point (non-dimensional)
    jacobi_target : float
        Jacobi constant of the orbit (must be below the Lagrange point's)
    side : int, optional
        Fixed x-axis crossing, see lyapunovFamily
    tol : float
        Tolerance on the Jacobi constant
    max_iter : int
        Maximum number of secant iterations
    **family_kwargs
        Passed to lyapunovFamily (amplitude0, step, max_members)

    Returns
    -------
    orbit : dict
        "state0" (7-vector), "period", "jacobi", and "family" (the continuation members, see lyapunovFamily)
    """
    family = lyapunovFamily(ode, x_lpoint, jacobi_target, side=side, **family_kwargs)
    if family[-1]["jacobi"] > jacobi_target:
        raise RuntimeError("Lyapunov family did not reach the target Jacobi constant")
    if len(family) < 2:
        raise RuntimeError("Target Jacobi constant is above the first family member; reduce amplitude0")
    integrator = highAccuracyIntegrator(ode)
    a, b = family[-2], family[-1]
    for _ in range(max_iter):
        xa, xb = a["state0"][0], b["state0"][0]
        guess = b["state0"].copy()
        guess[0] = xa + (jacobi_target - a["jacobi"]) * (xb - xa) / (b["jacobi"] - a["jacobi"])
        guess[4] = a["state0"][4] + (b["state0"][4] - a["state0"][4]) * (guess[0] - xa) / (xb - xa)
        state0, t_half = correctLyapunov(ode, guess, 0.5 * b["period"], integrator=integrator)
        a, b = b, _member(ode, state0, t_half)
        if abs(b["jacobi"] - jacobi_target) < tol:
            return {**b, "family": family}
    raise RuntimeError(f"lyapunovAtJacobi did not converge (|dC| = {abs(b['jacobi'] - jacobi_target):.2e})")
