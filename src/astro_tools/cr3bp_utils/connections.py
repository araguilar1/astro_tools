"""
connections.py

Heteroclinic and homoclinic connections between periodic orbits from intersecting manifolds on a Poincare section

Functions
---------
polylineIntersections : intersections of two (closed) polylines, e.g. manifold cuts on a 2-D Poincare section
refineConnection      : Newton refinement of an intersection over the step-off phases of the two manifold branches
findConnections       : all intersections of two manifold cuts, each Newton-refined (polylineIntersections +
                        refineConnection)
connectionTrajectory  : full connection from the step-off of one branch to the step-on of the other

The typical sequence is ManifoldBranch.section_cut for both branches, findConnections, then connectionTrajectory for
each refined connection. frames.mirrorTrajectory gives the symmetric connection in the opposite direction.
"""

import numpy as np


def polylineIntersections(curve_a, curve_b, closed=True):
    """
    All intersections of two polylines in the plane

    Segments with a NaN endpoint (manifold points that did not reach the section) are skipped.

    Parameters
    ----------
    curve_a : np.ndarray, shape (n, 2)
        First polyline
    curve_b : np.ndarray, shape (m, 2)
        Second polyline
    closed : bool
        Treat both polylines as closed curves (last point joined to the first)

    Returns
    -------
    hits : list of dict
        One per intersection: "i", "j" (segment start indices), "s", "t" (fractions along segments i and j), and
        "point" (the intersection)
    """
    a0 = np.asarray(curve_a, dtype=float)
    b0 = np.asarray(curve_b, dtype=float)
    a1 = np.roll(a0, -1, axis=0) if closed else a0[1:]
    b1 = np.roll(b0, -1, axis=0) if closed else b0[1:]
    a0, b0 = a0[: len(a1)], b0[: len(b1)]

    r = (a1 - a0)[:, None, :]  # (n, 1, 2)
    q = (b1 - b0)[None, :, :]  # (1, m, 2)
    w = b0[None, :, :] - a0[:, None, :]  # (n, m, 2)
    den = r[..., 0] * q[..., 1] - r[..., 1] * q[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (w[..., 0] * q[..., 1] - w[..., 1] * q[..., 0]) / den
        t = (w[..., 0] * r[..., 1] - w[..., 1] * r[..., 0]) / den
    mask = (s >= 0.0) & (s < 1.0) & (t >= 0.0) & (t < 1.0) & np.isfinite(s) & np.isfinite(t)

    hits = []
    for i, j in zip(*np.nonzero(mask), strict=True):
        point = a0[i] + s[i, j] * (a1[i] - a0[i])
        hits.append({"i": int(i), "j": int(j), "s": float(s[i, j]), "t": float(t[i, j]), "point": point})
    return hits


def refineConnection(
    branch_a, branch_b, tau_a, tau_b, index, value, coords=(1, 4), t_max=10.0, tol=1.0e-9, max_iter=15, h=1.0e-7
):
    """
    Newton refinement of a manifold intersection on a section

    Solves for the step-off phases (tau_a, tau_b) at which both branches cross the plane state[index] = value with
    equal section coordinates. On a common Jacobi constant (ManifoldBranch jacobi_level), a planar connection matched
    in (y, vy) on x = const is then also matched in vx up to its sign, so the patch is continuous in the full state.

    Parameters
    ----------
    branch_a, branch_b : astro_tools.cr3bp_utils.manifolds.ManifoldBranch
        The two branches (usually an unstable branch and a stable branch)
    tau_a, tau_b : float
        Initial guesses of the step-off phases
    index : int
        Position index of the section plane
    value : float
        Section plane location
    coords : tuple of int
        State indices to match on the section (len(coords) must be 2)
    t_max : float
        Propagation time limit to the section
    tol : float
        Convergence tolerance on the coordinate mismatch (the integrator noise floor is ~1e-10)
    max_iter : int
        Maximum number of Newton iterations
    h : float
        Finite difference step in phase

    Returns
    -------
    result : dict
        "tau_a", "tau_b", "state_a", "state_b" (section states), "residuals" (mismatch norm per iteration),
        and "converged"
    """
    coords = list(coords)

    def cross(branch, tau):
        x = branch.to_plane([tau, tau + h], index, value, t_max, nthreads=2)
        if np.isnan(x).any():
            raise RuntimeError("refineConnection: a branch stopped reaching the section")
        return x[0], (x[1, coords] - x[0, coords]) / h

    taus = np.array([tau_a, tau_b], dtype=float)
    residuals = []
    for _ in range(max_iter):
        xa, da = cross(branch_a, taus[0])
        xb, db = cross(branch_b, taus[1])
        F = xa[coords] - xb[coords]
        residuals.append(float(np.linalg.norm(F)))
        if residuals[-1] < tol:
            break
        taus -= np.linalg.solve(np.column_stack([da, -db]), F)
    return {
        "tau_a": taus[0] % branch_a.period,
        "tau_b": taus[1] % branch_b.period,
        "state_a": xa,
        "state_b": xb,
        "residuals": residuals,
        "converged": residuals[-1] < tol,
    }


def _cutPhase(taus, i, s, period):
    """Step-off phase a fraction s along cut segment i (the segment after the last point closes the curve)."""
    nxt = taus[i + 1] if i + 1 < len(taus) else taus[0] + period
    return taus[i] + s * (nxt - taus[i])


def findConnections(branch_a, cut_a, branch_b, cut_b, index, value, coords=(1, 4), t_max=10.0, **refine_kwargs):
    """
    All intersections of two closed manifold cuts on a section, each Newton-refined to a connection

    Parameters
    ----------
    branch_a, branch_b : astro_tools.cr3bp_utils.manifolds.ManifoldBranch
        The two branches (usually an unstable branch and a stable branch on a common Jacobi constant)
    cut_a, cut_b : dict
        Section cuts of each branch, "tau" (step-off phases in increasing order over one period) and "states"
        (section states, NaN rows skipped), as returned by ManifoldBranch.section_cut. Points can be filtered (set
        to NaN) before the call, e.g. crossings inside a primary.
    index : int
        Position index of the section plane
    value : float
        Section plane location
    coords : tuple of int
        Two state indices that define the section's 2-D map, e.g. (1, 4) for (y, vy) on x = const
    t_max : float
        Propagation time limit to the section
    **refine_kwargs
        Passed to refineConnection (tol, max_iter, h)

    Returns
    -------
    connections : list of dict
        One per intersection: the refineConnection result plus "hit" (see polylineIntersections) and "guess_tau"
        (the step-off phases interpolated from the grid)
    """
    coords = list(coords)
    hits = polylineIntersections(cut_a["states"][:, coords], cut_b["states"][:, coords])
    connections = []
    for hit in hits:
        tau_a = _cutPhase(cut_a["tau"], hit["i"], hit["s"], branch_a.period)
        tau_b = _cutPhase(cut_b["tau"], hit["j"], hit["t"], branch_b.period)
        ref = refineConnection(branch_a, branch_b, tau_a, tau_b, index, value, coords, t_max, **refine_kwargs)
        connections.append({"hit": hit, "guess_tau": (tau_a, tau_b), **ref})
    return connections


def connectionTrajectory(branch_a, branch_b, conn, n=1500):
    """
    Full connection from the step-off of branch_a to the step-on of branch_b, time measured from the step-off

    Branch a is integrated forward from its step-off to the section and branch b backward from its step-on to the
    section (then reversed), so each half is an independent propagation of its own manifold.

    Parameters
    ----------
    branch_a, branch_b : astro_tools.cr3bp_utils.manifolds.ManifoldBranch
        Unstable branch (departure) and stable branch (arrival)
    conn : dict
        Refined connection with "tau_a", "tau_b", "state_a", and "state_b" (see refineConnection)
    n : int
        Output intervals per half

    Returns
    -------
    traj : np.ndarray, shape (2 n + 1, 7)
        States with time since the step-off of branch_a
    """
    leg_a = np.array(branch_a.integrator.integrate_dense(branch_a.step_off(conn["tau_a"]), conn["state_a"][6], n))
    leg_b = np.array(branch_b.integrator.integrate_dense(branch_b.step_off(conn["tau_b"]), conn["state_b"][6], n))
    leg_b = leg_b[::-1]
    leg_b[:, 6] += conn["state_a"][6] - conn["state_b"][6]
    return np.vstack([leg_a, leg_b[1:]])
