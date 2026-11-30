"""
stationkeeping.py

Building blocks of impulsive station-keeping (orbit maintenance) simulations, independent of the model and of the
targeting policy

A station-keeping Monte Carlo runs many trials in lockstep: at each maneuver opportunity every trial's estimated state
is targeted at once, so the propagations of all trials share one parallel integration. The targeting policy (what is
targeted, where, and how far downstream) is supplied as a residual function of the maneuvers; minimumNormManeuvers
solves it for every trial with a Jacobian shared by all trials (computed once per opportunity about a reference state
with finiteDifferenceJacobian), which works because the trials stay close to the reference. gatesExecutionError
perturbs the commanded maneuvers with the standard execution error model.

Functions
---------
finiteDifferenceJacobian : Jacobian of a vectorized maneuver residual by central differences
minimumNormManeuvers     : minimum-norm impulsive maneuvers that meet targets within tolerances, for many states
gatesExecutionError      : executed maneuvers under the Gates model (magnitude and pointing errors)
"""

import numpy as np


def finiteDifferenceJacobian(residual, n_dv=3, step=1.0e-6):
    """
    Jacobian of a vectorized maneuver residual by central differences about zero

    Parameters
    ----------
    residual : callable
        residual(dv) -> array (k, q) for maneuvers dv of shape (k, n_dv), all applied to the same state (e.g. a
        reference state); all 2 n_dv perturbed maneuvers are passed in one call, so they can share one parallel
        propagation
    n_dv : int
        Number of maneuver components
    step : float
        Difference step (in the units of dv)

    Returns
    -------
    jacobian : np.ndarray, shape (q, n_dv)
    """
    dv = np.vstack([step * np.eye(n_dv), -step * np.eye(n_dv)])
    r = np.atleast_2d(np.asarray(residual(dv), dtype=float))
    return ((r[:n_dv] - r[n_dv:]) / (2.0 * step)).T


def minimumNormManeuvers(residual, n_states, jacobian, tol, max_iter=8, n_dv=3):
    """
    Minimum-norm impulsive maneuvers that bring residuals within tolerances, for many states at once

    The iteration starts from no maneuver, so a state whose residual is already within tolerance gets none (the usual
    "target within a tolerance" logic of orbit maintenance, which skips needless burns). Each update is the minimum-norm
    step of a chord method with a fixed Jacobian; with a Jacobian shared by all states every update lies in its row
    space, so each converged maneuver is the minimum-norm one for that Jacobian.

    Parameters
    ----------
    residual : callable
        residual(indices, dv) -> array (len(indices), q): the target errors of the states with those indices after the
        maneuvers dv (shape (len(indices), n_dv)); called once per iteration with all unconverged states, so their
        propagations can share one parallel integration. A non-finite residual (e.g. the target event was not
        found) stops that state at its previous maneuver, unconverged, with a nan residual.
    n_states : int
        Number of states
    jacobian : array_like
        Shape (q, n_dv) shared by all states, or (n_states, q, n_dv)
    tol : float or array_like
        Tolerance on the absolute value of each residual component
    max_iter : int
        Maximum number of updates
    n_dv : int
        Number of maneuver components

    Returns
    -------
    result : dict
        "dv" (n_states, n_dv), "residual" (n_states, q) at the returned maneuvers, "converged" (n_states,) bool, and
        "iterations" (n_states,) updates taken
    """
    jac = np.asarray(jacobian, dtype=float)
    pinv = np.linalg.pinv(jac) if jac.ndim == 2 else np.array([np.linalg.pinv(j) for j in jac])
    dv = np.zeros((n_states, n_dv))
    dv_prev = dv.copy()
    res = None
    converged = np.zeros(n_states, dtype=bool)
    iterations = np.zeros(n_states, dtype=int)
    active = np.arange(n_states)
    for it in range(max_iter + 1):
        r = np.atleast_2d(np.asarray(residual(active, dv[active]), dtype=float))
        if res is None:
            res = np.zeros((n_states, r.shape[1]))
        bad = ~np.all(np.isfinite(r), axis=1)  # the residual failed (e.g. the target event was not found)
        if np.any(bad):  # stop those at their last maneuver (or none), unconverged
            dv[active[bad]] = dv_prev[active[bad]]
            res[active[bad]] = np.nan
            r = r[~bad]
            active = active[~bad]
        res[active] = r
        done = np.all(np.abs(r) <= tol, axis=1)
        converged[active[done]] = True
        active = active[~done]
        if active.size == 0 or it == max_iter:
            break
        dv_prev = dv.copy()
        if pinv.ndim == 2:
            dv[active] -= res[active] @ pinv.T
        else:
            dv[active] -= np.einsum("kij,kj->ki", pinv[active], res[active])
        iterations[active] += 1
    return {"dv": dv, "residual": res, "converged": converged, "iterations": iterations}


def gatesExecutionError(dv, rng, sigma_proportional, sigma_fixed=0.0, sigma_pointing=0.0):
    """
    Perturb maneuvers with the Gates execution error model: proportional and fixed magnitude errors, pointing error

    The magnitude error is Gaussian with standard deviation sqrt((sigma_proportional |dv|)^2 + sigma_fixed^2) along
    the burn; the pointing error tilts the burn by a Gaussian angle (standard deviation sigma_pointing, per axis)
    about two axes normal to it. Zero maneuvers (waived burns) stay zero.

    Parameters
    ----------
    dv : array_like, shape (k, 3) or (3,)
        Commanded maneuvers
    rng : numpy.random.Generator
        Random number generator
    sigma_proportional : float
        1-sigma magnitude error as a fraction of the magnitude
    sigma_fixed : float
        1-sigma fixed magnitude error (units of dv)
    sigma_pointing : float
        1-sigma pointing error per axis (rad)

    Returns
    -------
    executed : np.ndarray
        Executed maneuvers, the shape of dv
    """
    dv = np.asarray(dv, dtype=float)
    was_1d = dv.ndim == 1
    dv = np.atleast_2d(dv)
    mag = np.linalg.norm(dv, axis=1)
    out = np.zeros_like(dv)
    for k in np.nonzero(mag > 0.0)[0]:
        u = dv[k] / mag[k]
        e1 = np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        a1, a2 = rng.normal(0.0, sigma_pointing, 2)
        d = u + a1 * e1 + a2 * e2
        d /= np.linalg.norm(d)
        m = mag[k] + rng.normal(0.0, np.hypot(sigma_proportional * mag[k], sigma_fixed))
        out[k] = m * d
    return out[0] if was_1d else out
