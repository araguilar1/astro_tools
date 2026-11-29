"""
connections.py

Heteroclinic and homoclinic connections between periodic orbits from intersecting manifolds on a Poincare section

Functions
---------
polylineIntersections : intersections of two (closed) polylines, e.g. manifold cuts on a 2-D Poincare section
refineConnection      : Newton refinement of an intersection over the step-off phases of the two manifold branches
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
