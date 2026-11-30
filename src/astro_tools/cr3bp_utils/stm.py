"""
stm.py

Tools to handle CR3BP STM

Functions
---------
computeStm                        : Compute STM
computeStmParallel                : Compute Multiple STMs in Parallel
computeCauchyGreenTensor          : Compute CGT
computeStabilityIndex             : Compute Stability Index
computeStableUnstableEigenvectors : Compute Stable/Unstable Eigenvectors
monodromyStability                : Eigenvalues, stability index, and characteristic exponent of a monodromy matrix
brouckeStability                  : Broucke stability parameters (alpha, beta), pair indices, and stability indices
brouckeTest                       : Broucke test function of a period-k bifurcation (zero on its boundary line)
brouckeLine                       : beta along the boundary line of a period-k bifurcation in the Broucke diagram
brouckeParabola                   : beta along the complex-quadruplet boundary of the Broucke diagram

Broucke stability (Broucke 1969): the monodromy matrix of a periodic orbit of a 3-degree-of-freedom Hamiltonian system
(such as the CR3BP) has a trivial pair of unit eigenvalues and two reciprocal pairs, lambda_i and 1 / lambda_i, with
s_i = lambda_i + 1 / lambda_i. The nontrivial characteristic polynomial factors as (l^2 - s_1 l + 1)(l^2 - s_2 l + 1)
= l^4 + alpha l^3 + beta l^2 + alpha l + 1, so alpha = -(s_1 + s_2) and beta = 2 + s_1 s_2, and from the traces of M
and M^2 (which include the trivial pair): alpha = 2 - tr(M) and beta = (alpha^2 + 2 - tr(M^2)) / 2. Traces avoid
eigenvalue sorting, which fails near a bifurcation, where four eigenvalues sit near 1. A pair has eigenvalue
exp(2 pi i / k), a candidate period-k bifurcation, when s = c_k = 2 cos(2 pi / k): on the line beta = 2 - c_k alpha -
c_k^2 (k = 1 tangent, lambda = 1; k = 2 period doubling, lambda = -1; k = 3 tripling; k = 4 quadrupling). Above the
parabola beta = alpha^2 / 4 + 2 the pairs form a complex quadruplet. Both pairs are on the unit circle (linearly
stable) inside the triangle bounded by the k = 1 and k = 2 lines and the parabola.

"""

import numpy as np


def computeStm(ode, x0, tf):
    """
    Compute State Transition Matrix

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        Generic ASSET ODE
    x0 : list or np.array
        Initial State (must include initial time)
    tf : float
        Final integration time

    Returns
    -------
    stm : np.array
        State Transition Matrix

    """
    integrator = ode.integrator("DOPRI87", 1e-4)

    _, jac = integrator.integrate_stm(x0, tf)

    stm = jac[0:6, 0:6]

    return stm


def computeStmParallel(ode, x0s, tfs, nthreads: int = 8):
    """
    Compute Multiple State Transition Matrices in Parallel

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        Generic ASSET ODE
    x0s : list of list or np.array
        Initial States (must include initial time)
    tfs : list of float
        Final integration times
    nthreads : int
        Number of threads to use in parallel inegration

    Returns
    -------
    stms : np.array
        State Transition Matrix

    """
    integrator = ode.integrator("DOPRI87", 1e-4)

    results = integrator.integrate_stm_parallel(x0s, tfs, nthreads)

    stms = []

    for _, jac in results:
        stm = jac[0:6, 0:6]
        stms.append(stm)

    return stms


def computeStmSvd(stm):
    """
    Compute STM Singular Value Decomposition

    Parameters
    ----------
    stm : np.array
        State Transition Matrix

    Returns
    -------
    u,s,v : tuple
        Singular Value Decomposition Matrices

    """

    u, s, v = np.linalg.svd(stm)

    return u, s, v


def computeCauchyGreenTensor(stm):
    """
    Compute the Cauchy Green Strain Tensor from a State Transition Matrix

    Parameters
    ----------
    stm : np.array
        State Transition Matrix

    Returns
    -------
    cgt : np.array
        Cauchy Green Strain Tensor

    """

    cgt = stm.T @ stm

    return cgt


def computeStabilityIndex(stm):
    """
    Compute a Periodic Orbit Stability Index

    Parameters
    ----------
    stm : np.array
        State Transition Matrix (Note: Must be the Monodromy matrix)

    Returns
    -------
    stab_idx : float
        Stability Index

    """

    eig_val, _ = np.linalg.eig(stm)

    stab_idx = (1.0 / 2.0) * (np.max(np.abs(eig_val)) + 1.0 / np.max(np.abs(eig_val)))

    return stab_idx


def computeStableUnstableEigenvectors(stm):
    """
    Compute the stable and unstable eigenvectors of a STM

    Parameters
    ----------
    stm : np.array
        State Transition Matrix

    Returns
    -------
    stable_vec, unstable_vec : tuple
        Stable and Unstable Eigenvectors

    """

    eig_val, eig_vec = np.linalg.eig(stm)

    eig_vec = eig_vec.T

    idxs = list(range(0, 6))

    idxs.sort(key=lambda x: np.abs(eig_val[x]))

    stable_vec = np.real(eig_vec[idxs[0]])
    unstable_vec = np.real(eig_vec[idxs[-1]])

    return stable_vec, unstable_vec


def monodromyStability(monodromy, period=None):
    """
    Stability summary of a periodic orbit from its monodromy matrix

    Parameters
    ----------
    monodromy : np.ndarray, shape (6, 6)
        State transition matrix over one period
    period : float, optional
        Orbit period, for the characteristic exponent and e-folding time

    Returns
    -------
    stability : dict
        "eigenvalues" (complex, shape (6,)), "lambda_max" and "lambda_min" (largest and smallest magnitudes; their
        product is 1 up to integration error, a useful accuracy check), "stability_index" 0.5 (lambda_max +
        1 / lambda_max), and with a period, "exponent" ln(lambda_max) / period (e-folding rate of the unstable
        manifold) and "efold_time" 1 / exponent
    """
    eig = np.linalg.eigvals(np.asarray(monodromy, dtype=float)[0:6, 0:6])
    lam = float(np.max(np.abs(eig)))
    out = {
        "eigenvalues": eig,
        "lambda_max": lam,
        "lambda_min": float(np.min(np.abs(eig))),
        "stability_index": 0.5 * (lam + 1.0 / lam),
    }
    if period is not None:
        out["exponent"] = np.log(lam) / period
        out["efold_time"] = period / np.log(lam)
    return out


def _brouckeC(k):
    """S value of a period-k bifurcation: 2 cos(2 pi / k)."""
    return 2.0 * np.cos(2.0 * np.pi / k)


def brouckeStability(monodromy):
    """
    Broucke stability parameters, pair indices, and stability indices of a periodic orbit's monodromy matrix

    Parameters
    ----------
    monodromy : array_like, shape (6, 6) or larger
        State transition matrix over one period (the 6 x 6 state block is used)

    Returns
    -------
    stability : dict
        "alpha", "beta" (Broucke parameters, from traces), "s" (the two pair indices lambda + 1 / lambda, largest
        magnitude first; complex for a complex quadruplet), and "nu" (the stability index of each pair,
        0.5 (|lambda| + 1 / |lambda|) with |lambda| >= 1: |s| / 2 for a real unstable pair, 1 for a pair on the unit
        circle, the convention of tabulated families such as astro.periodicOrbitDf's Stability_Index)
    """
    m = np.asarray(monodromy, dtype=float)[0:6, 0:6]
    alpha = 2.0 - np.trace(m)
    beta = 0.5 * (alpha * alpha + 2.0 - np.trace(m @ m))
    # s^2 + alpha s + (beta - 2) = 0, solved without cancellation (one root can be ~1e3 times the other)
    disc = complex(alpha * alpha - 4.0 * (beta - 2.0))
    root = np.sqrt(disc)
    q = -0.5 * (alpha + (root if alpha.real >= 0.0 else -root))
    s1 = q
    s2 = (beta - 2.0) / q if q != 0.0 else -alpha - q
    s = sorted([s1, s2], key=abs, reverse=True)
    s = [complex(v).real if abs(complex(v).imag) < 1.0e-12 * max(1.0, abs(v)) else complex(v) for v in s]
    nu = []
    for v in s:
        lam = np.roots([1.0, -v, 1.0])
        big = float(np.max(np.abs(lam)))
        nu.append(0.5 * (big + 1.0 / big))
    return {"alpha": float(alpha), "beta": float(beta), "s": s, "nu": nu}


def brouckeTest(alpha, beta, k):
    """
    Broucke test function of a period-k bifurcation, (s_1 - c_k)(s_2 - c_k) = beta - (2 - c_k alpha - c_k^2)

    It changes sign where a pair of multipliers passes through exp(2 pi i / k) along a family: k = 1 (lambda = 1:
    tangent bifurcation, or a fold of the family in energy), k = 2 (lambda = -1: period doubling), k = 3, 4, ...

    Parameters
    ----------
    alpha, beta : float or array_like
        Broucke parameters
    k : int
        Bifurcation period

    Returns
    -------
    g : float or np.ndarray
    """
    c = _brouckeC(k)
    return np.asarray(beta) - (2.0 - c * np.asarray(alpha) - c * c)


def brouckeLine(alpha, k):
    """Beta along the Broucke boundary line of a period-k bifurcation, beta = 2 - c_k alpha - c_k^2."""
    c = _brouckeC(k)
    return 2.0 - c * np.asarray(alpha, dtype=float) - c * c


def brouckeParabola(alpha):
    """Beta along the Broucke complex-quadruplet boundary, beta = alpha^2 / 4 + 2."""
    alpha = np.asarray(alpha, dtype=float)
    return 0.25 * alpha * alpha + 2.0
