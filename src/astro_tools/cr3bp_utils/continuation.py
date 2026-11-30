"""
continuation.py

Families of symmetric periodic orbits by pseudo-arclength continuation, with bifurcation location and branch switching

A symmetric periodic orbit is fixed by half of it: from a state on a plane of symmetry at t = 0 to the next
perpendicular crossing of that plane at t = T / 2. The free variables X are chosen components of the initial state plus
the half period, and the targets are chosen components of the state at T / 2. For the CR3BP:

- planar Lyapunov orbits: free (x0, vy0), targets (y, vx), starting on the x-axis with z = vz = 0
- halo orbits (x-z plane symmetry): free (x0, z0, vy0), targets (y, vx, vz)

With one more free variable than targets the solutions form a curve, followed here by pseudo-arclength continuation
(secant predictor, Newton corrector on the targets plus the arclength condition). Partials come from the integrator's
STM, so any ASSET ODE without controls whose symmetry matches the chosen variables works (time is the last state).
Each member carries its monodromy matrix and Broucke stability (stm.brouckeStability), so stability changes along a
family are found as sign changes of a test function between consecutive members and located with refineFamily.

Functions
---------
correctSymmetric : minimum-norm Newton correction of a symmetric periodic orbit (half-period shooting)
familyMember     : member record of a corrected orbit (period, Jacobi constant, monodromy, Broucke stability)
familyTangent    : unit tangent of a family at a member (null vector of the shooting Jacobian)
continueFamily   : pseudo-arclength continuation of a family from one member
refineFamily     : member between two consecutive members where a test function is zero (e.g. a bifurcation)
"""

import numpy as np
from scipy.optimize import brentq

from ..astro import jacobi
from ..utils.asset import highAccuracyIntegrator
from .stm import brouckeStability


def _variables(state0, t_half, free):
    """Variable vector X = [state0[free], t_half]."""
    return np.r_[np.asarray(state0, dtype=float)[list(free)], t_half]


def _state(x, template, free):
    """Return the initial state (time 0) and half period of a variable vector."""
    state0 = np.array(template, dtype=float)
    state0[list(free)] = x[:-1]
    state0[-1] = 0.0
    return state0, float(x[-1])


def _shoot(integrator, x, template, free, targets):
    """Targets at T / 2 and their Jacobian with respect to X; also the end state and the half-period STM."""
    state0, t_half = _state(x, template, free)
    xf, jac = integrator.integrate_stm(state0, t_half)
    xf, jac = np.asarray(xf, dtype=float), np.asarray(jac, dtype=float)
    targets = list(targets)
    F = xf[targets]
    DF = np.column_stack([jac[np.ix_(targets, list(free))], jac[targets, -1]])  # last column: d/d(final time)
    return F, DF, xf, jac


def correctSymmetric(ode, state0, t_half, free=(0, 2, 4), targets=(1, 3, 5), tol=1.0e-11, max_iter=30, integrator=None):
    """
    Correct a symmetric periodic orbit with minimum-norm Newton steps (half-period single shooting)

    With more free variables than targets (e.g. a halo orbit with x0, z0, vy0, and the half period free), the
    minimum-norm steps converge to the family member nearest the guess, e.g. to check a tabulated orbit.

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        ASSET ODE (no controls, time last)
    state0 : array_like
        Initial state guess on the plane of symmetry (time last; it is set to 0)
    t_half : float
        Half-period guess
    free : sequence of int
        Free components of the initial state (the half period is always free)
    targets : sequence of int
        Components that must vanish at T / 2
    tol : float
        Convergence tolerance on the largest target
    max_iter : int
        Maximum number of iterations
    integrator : ASSET integrator, optional
        Default utils.asset.highAccuracyIntegrator(ode)

    Returns
    -------
    state0 : np.ndarray
        Corrected initial state
    t_half : float
        Corrected half period

    Raises
    ------
    RuntimeError
        If the corrector does not converge
    """
    integrator = integrator or highAccuracyIntegrator(ode)
    template = np.array(state0, dtype=float)
    x = _variables(template, t_half, free)
    for _ in range(max_iter):
        F, DF, _, _ = _shoot(integrator, x, template, free, targets)
        if np.max(np.abs(F)) < tol:
            return _state(x, template, free)
        x = x - np.linalg.lstsq(DF, F, rcond=None)[0]
    raise RuntimeError(
        f"correctSymmetric did not converge in {max_iter} iterations (largest target {np.max(np.abs(F)):.2e})"
    )


def familyMember(ode, state0, t_half, free, integrator=None):
    """
    Member record of a corrected symmetric periodic orbit

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        ASSET CR3BP-like ODE (mu is used for the Jacobi constant)
    state0 : array_like
        Corrected initial state (time last, 0)
    t_half : float
        Half period
    free : sequence of int
        Free components (defines the record's variable vector X)
    integrator : ASSET integrator, optional
        Default utils.asset.highAccuracyIntegrator(ode)

    Returns
    -------
    member : dict
        "X" (variable vector), "state0", "t_half", "period", "jacobi", "half_state" (state at T / 2), "half_stm" (6 x 6
        STM over the half period), "monodromy" (6 x 6), and the brouckeStability keys "alpha", "beta", "s", "nu"
    """
    integrator = integrator or highAccuracyIntegrator(ode)
    state0 = np.array(state0, dtype=float)
    state0[-1] = 0.0
    half, half_jac = integrator.integrate_stm(state0, t_half)
    _, mono = integrator.integrate_stm(state0, 2.0 * t_half)
    monodromy = np.asarray(mono, dtype=float)[0:6, 0:6]
    return {
        "X": _variables(state0, t_half, free),
        "state0": state0,
        "t_half": t_half,
        "period": 2.0 * t_half,
        "jacobi": jacobi(state0[0:6], ode.mu),
        "half_state": np.asarray(half, dtype=float),
        "half_stm": np.asarray(half_jac, dtype=float)[0:6, 0:6],
        "monodromy": monodromy,
        **brouckeStability(monodromy),
    }


def familyTangent(ode, member, direction, free=(0, 2, 4), targets=(1, 3, 5), integrator=None):
    """
    Return the unit tangent of a family at a member: the shooting Jacobian's null vector, oriented along a direction

    Use it to start continueFamily away from bifurcations (at a bifurcation the null space is two-dimensional; start
    the new branch with the chord to its first corrected member instead).

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        ASSET CR3BP-like ODE
    member : dict
        familyMember record
    direction : array_like
        Vector in X = [state0[free], t_half] that the tangent must point along (positive dot product), e.g.
        [1, 0, 0] to grow x0
    free, targets : sequence of int
        See correctSymmetric
    integrator : ASSET integrator, optional
        Default utils.asset.highAccuracyIntegrator(ode)

    Returns
    -------
    tangent : np.ndarray
    """
    integrator = integrator or highAccuracyIntegrator(ode)
    _, DF, _, _ = _shoot(integrator, member["X"], member["state0"], free, targets)
    tangent = np.linalg.svd(DF)[2][-1]
    return tangent if np.dot(tangent, direction) >= 0.0 else -tangent


def _arclengthStep(integrator, x0, tangent, ds, template, free, targets, tol, max_iter):
    """
    Newton correction of the predictor x0 + ds tangent with the arclength condition; (x, iterations) or None

    A correction that ends farther from the predictor than the step itself is rejected: it has left the family (e.g.
    for the trivial solution T / 2 = 0, where the targets equal the initial values, which are zero by construction).
    """
    predictor = x0 + ds * tangent
    x = predictor.copy()
    for it in range(max_iter):
        F, DF, _, _ = _shoot(integrator, x, template, free, targets)
        G = np.r_[F, np.dot(x - x0, tangent) - ds]
        if not np.all(np.isfinite(G)) or x[-1] <= 0.0:
            return None
        if np.max(np.abs(G)) < tol:
            return (x, it) if np.linalg.norm(x - predictor) <= abs(ds) else None
        x = x - np.linalg.lstsq(np.vstack([DF, tangent]), G, rcond=None)[0]
    return None


def continueFamily(
    ode,
    member,
    tangent,
    free=(0, 2, 4),
    targets=(1, 3, 5),
    step=1.0e-3,
    step_min=1.0e-6,
    step_max=2.0e-2,
    max_members=500,
    stop=None,
    tol=1.0e-11,
    max_iter=12,
    integrator=None,
):
    """
    Pseudo-arclength continuation of a family of symmetric periodic orbits

    The predictor follows the given tangent for the first step and the secant of the last two members afterwards
    (robust near bifurcations, where the null space of the shooting Jacobian is nearly two-dimensional). The step
    grows by 1.5 after a fast convergence and halves after a failure.

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        ASSET CR3BP-like ODE
    member : dict
        First member (familyMember with the same free components)
    tangent : array_like
        Initial direction in X = [state0[free], t_half] (its sign picks the direction along the family), e.g. the
        null vector of the shooting Jacobian, or the branch direction at a bifurcation
    free, targets : sequence of int
        See correctSymmetric
    step, step_min, step_max : float
        Initial, smallest, and largest arclength step in X
    max_members : int
        Maximum family size (including the first member)
    stop : callable, optional
        stop(member) -> bool, checked on each new member, which is kept (e.g. a Jacobi constant or perilune limit)
    tol, max_iter : float, int
        Newton tolerance and iteration limit of each step
    integrator : ASSET integrator, optional
        Default utils.asset.highAccuracyIntegrator(ode)

    Returns
    -------
    family : list of dict
        Members (familyMember records) in continuation order
    """
    integrator = integrator or highAccuracyIntegrator(ode)
    template = member["state0"]
    family = [member]
    t = np.asarray(tangent, dtype=float) / np.linalg.norm(tangent)
    ds = step
    while len(family) < max_members:
        result = _arclengthStep(integrator, family[-1]["X"], t, ds, template, free, targets, tol, max_iter)
        if result is None:
            ds *= 0.5
            if ds < step_min:
                break
            continue
        x, iterations = result
        state0, t_half = _state(x, template, free)
        new = familyMember(ode, state0, t_half, free, integrator)
        family.append(new)
        t = (x - family[-2]["X"]) / np.linalg.norm(x - family[-2]["X"])
        if iterations <= 3:
            ds = min(1.5 * ds, step_max)
        if stop is not None and stop(new):
            break
    return family


def refineFamily(ode, member_a, member_b, g, free=(0, 2, 4), targets=(1, 3, 5), xtol=1.0e-12, integrator=None):
    """
    Member between two consecutive family members where a test function is zero

    The members between a and b are parameterized by the arclength along the secant from a to b, each corrected with
    the arclength condition, and brentq finds the zero of g, e.g. a Broucke test function (a bifurcation or a fold),
    a stability index minus 1, or the period minus a target (a resonant member).

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        ASSET CR3BP-like ODE
    member_a, member_b : dict
        Consecutive members (familyMember records) with g of opposite signs
    g : callable
        g(member) -> float
    free, targets : sequence of int
        See correctSymmetric
    xtol : float
        Tolerance on the arclength
    integrator : ASSET integrator, optional
        Default utils.asset.highAccuracyIntegrator(ode)

    Returns
    -------
    member : dict
        The member where g = 0 (familyMember record, plus "g")
    """
    integrator = integrator or highAccuracyIntegrator(ode)
    template = member_a["state0"]
    chord = member_b["X"] - member_a["X"]
    length = np.linalg.norm(chord)
    t = chord / length
    cache = {}

    def at(ds):
        if ds not in cache:
            if ds == 0.0:
                cache[ds] = member_a
            else:
                result = _arclengthStep(integrator, member_a["X"], t, ds, template, free, targets, 1.0e-12, 20)
                if result is None:
                    raise RuntimeError(f"refineFamily: correction failed at arclength {ds:.3e}")
                cache[ds] = familyMember(ode, *_state(result[0], template, free), free, integrator)
        return cache[ds]

    ds = brentq(lambda s: g(at(s)), 0.0, length, xtol=xtol)
    member = at(ds)
    return {**member, "g": g(member)}
