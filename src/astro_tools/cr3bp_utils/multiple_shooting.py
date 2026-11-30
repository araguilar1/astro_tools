"""
multiple_shooting.py

Multiple shooting for any ASSET ODE without controls (state [x..., t], time last), e.g. to carry a CR3BP periodic orbit
into an ephemeris model over many revolutions

A trajectory is represented by a chain of patch points (nodes). Segment i is the integration of node i from its epoch
to the epoch of node i + 1, and the chain is continuous when every segment ends on the next node. The corrector frees
every node state and epoch (except those held fixed, by default the first epoch, which anchors a non-autonomous model
in time) and drives the segment end mismatches (the defects) to zero with minimum-norm Newton updates, the usual way to
build a long-horizon baseline of a quasi-periodic orbit in an ephemeris model. The partials come from the integrator's
STM: ASSET's integrate_stm returns d(x_f)/d(x_0, t_0, t_f), so the epoch partials need no extra work and any ODE in
models/ qualifies (CR3BP, BCR4BP with its Sun angle state, EphemerisNBody, ...).

Functions
---------
periodicOrbitNodes : patch points along many revolutions of a periodic orbit (a seed for multipleShooting)
shootingDefects    : segment end mismatches of a chain of nodes
multipleShooting   : correct a chain of nodes to a continuous trajectory (minimum-norm Newton updates)
shootingTrajectory : dense trajectory through a chain of nodes
"""

import numpy as np


def periodicOrbitNodes(integrator, state0, period, n_rev, nodes_per_rev, phase=0.0):
    """
    Patch points along many revolutions of a periodic orbit, evenly spaced in time, with continuous times

    The usual seed of a multi-revolution correction in a higher-fidelity model (e.g. a CR3BP orbit mapped into an
    ephemeris model with EphemerisNBody.from_cr3bp). Keep the nodes away from fast, sensitive arcs such as the perilune
    of an NRHO (choose nodes_per_rev and phase accordingly): the mapping into the other model shifts the timing, so a
    node there starts with a large defect and can keep the correction from converging.

    Parameters
    ----------
    integrator : ASSET integrator
        Integrator of the periodic orbit's ODE
    state0 : array_like
        State on the orbit, time last
    period : float
        Orbit period
    n_rev : int
        Number of revolutions
    nodes_per_rev : int
        Nodes per revolution
    phase : float
        Time of the first node after state0, as a fraction of the period

    Returns
    -------
    nodes : np.ndarray, shape (n_rev nodes_per_rev + 1, n)
        Node states, time last (the last node closes revolution n_rev)
    """
    state0 = np.asarray(state0, dtype=float)
    t0 = state0[-1]
    offsets = (phase + np.arange(nodes_per_rev) / nodes_per_rev) * period
    one_rev = [state0[:-1] if dt == 0.0 else np.asarray(integrator.integrate(state0, t0 + dt))[:-1] for dt in offsets]
    k = np.arange(n_rev * nodes_per_rev + 1)
    return np.array([np.r_[one_rev[i % nodes_per_rev], t0 + offsets[0] + i * period / nodes_per_rev] for i in k])


def shootingDefects(integrator, nodes, nthreads=8):
    """
    Segment end mismatches of a chain of nodes

    Parameters
    ----------
    integrator : ASSET integrator
        Integrator of the ODE (see utils.asset.highAccuracyIntegrator)
    nodes : array_like, shape (N, n)
        Node states, time last
    nthreads : int
        Number of threads

    Returns
    -------
    defects : np.ndarray, shape (N - 1, n - 1)
        End state of segment i minus node i + 1 (time excluded)
    """
    nodes = np.asarray(nodes, dtype=float)
    ends = integrator.integrate_parallel(list(nodes[:-1]), list(nodes[1:, -1]), nthreads)
    return np.asarray(ends)[:, :-1] - nodes[1:, :-1]


def multipleShooting(
    integrator, nodes, fixed=((0, -1),), tol=1.0e-10, max_iter=20, scale=None, line_search=6, nthreads=8, verbose=False
):
    """
    Correct a chain of nodes to a continuous trajectory with minimum-norm Newton updates

    The free variables are every node state and epoch except the fixed ones; the constraints are the (N - 1) (n - 1)
    defects. With more free variables than constraints, each update is the minimum-norm one, so the result stays near
    the initial chain (e.g. a CR3BP orbit mapped into an ephemeris model).

    Parameters
    ----------
    integrator : ASSET integrator
        Integrator of the ODE (see utils.asset.highAccuracyIntegrator); its STM gives the partials
    nodes : array_like, shape (N, n)
        Initial node states, time last
    fixed : sequence of (int, int)
        (node, component) pairs held fixed, component -1 for the epoch (default: the first epoch)
    tol : float
        Convergence tolerance on the largest defect (non-dimensional)
    max_iter : int
        Maximum number of Newton iterations
    scale : array_like, optional
        Scale of each state component (length n), e.g. to weigh positions, velocities, and epochs in the minimum norm;
        default 1
    line_search : int
        Maximum number of halvings of an update that does not reduce the largest defect (0 for plain Newton; the
        last halved update is taken regardless)
    nthreads : int
        Number of threads
    verbose : bool
        Print the largest defect at each iteration

    Returns
    -------
    result : dict
        "nodes" (corrected, shape (N, n)), "converged", "iterations", and "history" (largest defect before each
        update and after the last one)
    """
    nodes = np.array(nodes, dtype=float)
    n_nodes, n = nodes.shape
    m = n - 1  # constrained components per segment (time excluded)
    s = np.ones(n) if scale is None else np.asarray(scale, dtype=float)
    free = np.ones((n_nodes, n), dtype=bool)
    for k, j in fixed:
        free[k, j] = False
    free = free.ravel()
    scales = np.tile(s, n_nodes)[free]

    history = []
    for it in range(max_iter + 1):
        results = integrator.integrate_stm_parallel(list(nodes[:-1]), list(nodes[1:, -1]), nthreads)
        ends = np.array([np.asarray(xf, dtype=float) for xf, _ in results])
        defects = (ends[:, :-1] - nodes[1:, :-1]).ravel()
        err = float(np.max(np.abs(defects)))
        history.append(err)
        if verbose:
            print(f"[multipleShooting] iteration {it}: largest defect {err:.3e}")
        if err < tol or it == max_iter:
            break
        jac = np.zeros(((n_nodes - 1) * m, n_nodes * n))
        for i, (_, stm) in enumerate(results):
            stm = np.asarray(stm, dtype=float)  # d(x_f)/d(x_0 with t_0, t_f), shape (n, n + 1)
            rows = slice(i * m, (i + 1) * m)
            jac[rows, i * n : (i + 1) * n] = stm[0:m, 0:n]
            jac[rows, (i + 1) * n : (i + 1) * n + m] = -np.eye(m)
            jac[rows, (i + 1) * n + m] = stm[0:m, n]
        step = np.linalg.lstsq(jac[:, free] * scales, -defects, rcond=None)[0] * scales
        update = np.zeros(n_nodes * n)
        update[free] = step
        update = update.reshape(n_nodes, n)
        # backtracking: halve the update until the largest defect decreases (far from the solution a full Newton step
        # on a sensitive trajectory can be much worse than its start)
        for _ in range(line_search):
            trial = nodes + update
            if float(np.max(np.abs(shootingDefects(integrator, trial, nthreads)))) < err:
                break
            update = 0.5 * update
        nodes = nodes + update
    return {"nodes": nodes, "converged": history[-1] < tol, "iterations": len(history) - 1, "history": history}


def shootingTrajectory(integrator, nodes, n_per_segment=200):
    """
    Dense trajectory through a chain of nodes (each segment integrated from its node)

    Parameters
    ----------
    integrator : ASSET integrator
        Integrator of the ODE
    nodes : array_like, shape (N, n)
        Node states, time last
    n_per_segment : int
        Number of output points per segment

    Returns
    -------
    traj : np.ndarray, shape (about (N - 1) n_per_segment, n)
        States along the chain, each node appearing once
    """
    nodes = np.asarray(nodes, dtype=float)
    pieces = [np.asarray(integrator.integrate_dense(a, b[-1], n_per_segment)) for a, b in zip(nodes[:-1], nodes[1:])]
    return np.vstack([p[:-1] for p in pieces] + [pieces[-1][-1:]])
