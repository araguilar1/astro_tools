"""
design.py

Design steps of the L1 -> L2 Lyapunov heteroclinic connection in the Earth-Moon CR3BP, called in order by run.py.

Functions
---------
solveOrbits          : L1 and L2 Lyapunov orbits at one Jacobi constant, with their families and stability
interiorBranches     : the L1 unstable and L2 stable manifold branches that flow through the lunar region
sectionCuts          : first cuts of both branches with the section x = 1 - mu, y < 0
findConnections      : intersections of the two cuts, Newton-refined to zero-delta-V heteroclinic connections
connectionTrajectory : full connection, L1 step-off -> section -> L2 step-on
mirror               : mirror image of a trajectory under the CR3BP symmetry (an L1 -> L2 connection becomes L2 -> L1)
verifyAsymptotics    : integrate the patch state far backward and forward; distance to each orbit vs time
stepOffStudy         : re-solve with smaller step-off distances (patch point convergence, time of flight growth)
energySweep          : first section cuts over a range of Jacobi constants
"""

import numpy as np
from scipy.spatial import cKDTree
from system import (
    DAY,
    LSTAR_KM,
    N_PHASES,
    ODE,
    R_MOON_KM,
    SECTION_X,
    STEP_OFF_KM,
    T_MAX,
    VSTAR_MS,
    X_L1,
    X_L2,
    X_MOON,
)

from astro_tools.cr3bp_utils.connections import polylineIntersections, refineConnection
from astro_tools.cr3bp_utils.lyapunov import highAccuracyIntegrator, lyapunovAtJacobi, lyapunovFamily
from astro_tools.cr3bp_utils.manifolds import ManifoldBranch, planeEvent

INTEGRATOR = highAccuracyIntegrator(ODE)
# a branch that leaves through the wrong neck is stopped well beyond it (it never reaches the lunar section first)
STOP_EVENTS = (planeEvent(0, X_L1 - 0.08), planeEvent(0, X_L2 + 0.08))


def orbitSummary(orbit, x_lpoint):
    """Dense orbit, monodromy eigenvalues, and size of a Lyapunov orbit."""
    dense = np.array(INTEGRATOR.integrate_dense(orbit["state0"], orbit["period"], 2000))
    _, jac = INTEGRATOR.integrate_stm(orbit["state0"], orbit["period"])
    eig = np.linalg.eigvals(np.array(jac)[0:6, 0:6])
    lam = float(np.max(np.abs(eig)))
    return {
        **orbit,
        "dense": dense,
        "lambda_max": lam,
        "lambda_min": float(np.min(np.abs(eig))),
        "stability_index": 0.5 * (lam + 1.0 / lam),
        "efold_days": orbit["period"] / np.log(lam) / DAY,
        "x_extent_km": (dense[:, 0].min() * LSTAR_KM, dense[:, 0].max() * LSTAR_KM),
        "y_amplitude_km": np.abs(dense[:, 1]).max() * LSTAR_KM,
        "x_lpoint": x_lpoint,
    }


def solveOrbits(jacobi_level, family_jacobi_min=None):
    """
    L1 and L2 planar Lyapunov orbits with the same Jacobi constant

    Parameters
    ----------
    jacobi_level : float
        Jacobi constant of both orbits
    family_jacobi_min : float, optional
        Also continue each family down to this Jacobi constant (for plotting)

    Returns
    -------
    orbits : dict
        "L1" and "L2" orbit summaries (state0, period, jacobi, dense, eigenvalues, size), each with "family" when
        family_jacobi_min is given
    """
    orbits = {}
    for name, x_l in (("L1", X_L1), ("L2", X_L2)):
        orbit = lyapunovAtJacobi(ODE, x_l, jacobi_level)
        orbits[name] = orbitSummary(orbit, x_l)
        if family_jacobi_min is not None:
            orbits[name]["family"] = lyapunovFamily(ODE, x_l, family_jacobi_min)
    return orbits


def interiorBranches(orbits, jacobi_level, step_km=STEP_OFF_KM):
    """
    Manifold branches that connect through the lunar region: W^u(L1) toward the Moon and W^s(L2) from the Moon

    The half-branch (sign) is chosen by propagating both from a few phases and keeping the one that reaches the lunar
    section (y < 0) first most often. Mapping the eigenvector with the STM keeps that choice valid at every phase.

    Returns
    -------
    branches : dict
        "unstable" (L1) and "stable" (L2) ManifoldBranch objects
    """
    step = step_km / LSTAR_KM
    branches = {}
    for key, name, stable in (("unstable", "L1", False), ("stable", "L2", True)):
        orbit = orbits[name]
        best, best_hits = None, 0
        for sign in (1, -1):
            branch = ManifoldBranch(ODE, orbit["state0"], orbit["period"], stable, step, sign, jacobi_level, INTEGRATOR)
            taus = np.linspace(0.0, orbit["period"], 8, endpoint=False)
            x = branch.to_plane(taus, 0, SECTION_X, T_MAX, STOP_EVENTS)
            hits = int(np.sum(np.isfinite(x[:, 0]) & (x[:, 1] < 0.0)))
            if hits > best_hits:
                best, best_hits = branch, hits
        if best is None:
            raise RuntimeError(f"No {name} {key} branch reaches the lunar section")
        branches[key] = best
    return branches


def sectionCuts(branches, n=N_PHASES):
    """
    First cuts of both branches with the section x = 1 - mu, y < 0

    Returns
    -------
    cuts : dict
        For "unstable" and "stable": "tau" (step-off phases) and "states" (section states, NaN where the branch did
        not reach the lower half of the section first or crosses it inside the Moon)
    """
    cuts = {}
    for key, branch in branches.items():
        taus = np.linspace(0.0, branch.period, n, endpoint=False)
        states = branch.to_plane(taus, 0, SECTION_X, T_MAX, STOP_EVENTS)
        bad = (states[:, 1] > 0.0) | (np.abs(states[:, 1]) * LSTAR_KM < R_MOON_KM)
        states[bad] = np.nan
        cuts[key] = {"tau": taus, "states": states}
    return cuts


def patchMismatch(state_a, state_b):
    """Position (km) and velocity (m/s) differences of two section states."""
    return (
        np.linalg.norm(state_a[0:3] - state_b[0:3]) * LSTAR_KM,
        np.linalg.norm(state_a[3:6] - state_b[3:6]) * VSTAR_MS,
    )


def findConnections(branches, cuts):
    """
    Intersections of the two section cuts, refined to heteroclinic connections

    Returns
    -------
    connections : list of dict
        Sorted by distance from the Moon at the section (closest first) and labeled "A", "B", ... Each has the
        grid guess (phases, interpolated section point, and the mismatch of the two states actually propagated
        from the guessed phases) and the refined solution (phases, section states, Newton residuals, mismatch,
        times of flight, and minimum lunar altitude)
    """
    bu, bs = branches["unstable"], branches["stable"]
    cu, cs = cuts["unstable"], cuts["stable"]
    hits = polylineIntersections(cu["states"][:, [1, 4]], cs["states"][:, [1, 4]])
    connections = []
    for hit in hits:
        tau_u = cu["tau"][hit["i"]] + hit["s"] * bu.period / len(cu["tau"])
        tau_s = cs["tau"][hit["j"]] + hit["t"] * bs.period / len(cs["tau"])
        guess_u = bu.to_plane([tau_u], 0, SECTION_X, T_MAX)[0]
        guess_s = bs.to_plane([tau_s], 0, SECTION_X, T_MAX)[0]
        ref = refineConnection(bu, bs, tau_u, tau_s, 0, SECTION_X, coords=(1, 4), t_max=T_MAX)
        conn = {
            "hit": hit,
            "guess_tau": (tau_u, tau_s),
            "guess_mismatch": patchMismatch(guess_u, guess_s),
            **ref,
            "mismatch": patchMismatch(ref["state_a"], ref["state_b"]),
            "tof_u": ref["state_a"][6] / DAY,  # L1 step-off -> section
            "tof_s": -ref["state_b"][6] / DAY,  # section -> L2 step-on
        }
        conn["tof"] = conn["tof_u"] + conn["tof_s"]
        conn["traj"] = connectionTrajectory(branches, conn)
        r_moon = np.linalg.norm(conn["traj"][:, 0:3] - np.array([X_MOON, 0.0, 0.0]), axis=1) * LSTAR_KM
        conn["min_lunar_alt_km"] = r_moon.min() - R_MOON_KM
        connections.append(conn)
    connections.sort(key=lambda c: abs(c["state_a"][1]))
    for label, conn in zip("ABCDEFGH", connections, strict=False):
        conn["label"] = label
    return connections


def connectionTrajectory(branches, conn, n=1500):
    """
    Full connection from the L1 step-off to the L2 step-on, time measured from the L1 step-off

    The unstable leg is integrated forward from its step-off to the section, and the stable leg backward from its
    step-on to the section (then reversed), so each half is an independent propagation of its own manifold.

    Returns
    -------
    traj : np.ndarray, shape (2 n + 1, 7)
        States with time since the L1 step-off
    """
    bu, bs = branches["unstable"], branches["stable"]
    leg_u = np.array(INTEGRATOR.integrate_dense(bu.step_off(conn["tau_a"]), conn["state_a"][6], n))
    leg_s = np.array(INTEGRATOR.integrate_dense(bs.step_off(conn["tau_b"]), conn["state_b"][6], n))[::-1]
    leg_s[:, 6] += conn["state_a"][6] - conn["state_b"][6]
    return np.vstack([leg_u, leg_s[1:]])


def mirror(traj):
    """Mirror image under the CR3BP symmetry (x, y, z, vx, vy, vz, t) -> (x, -y, z, -vx, vy, -vz, -t)."""
    traj = np.asarray(traj, dtype=float)
    out = traj[::-1].copy()
    out[:, [1, 3, 5]] *= -1.0
    out[:, 6] = traj[-1, 6] - out[:, 6]  # reversed time, starting from 0
    return out


def distanceToOrbit(points, orbit_dense):
    """
    Phase-space distance from each state to a densely sampled closed orbit (non-dimensional, point-to-segment)

    Position and velocity both count: a position-only distance drops to zero wherever the trajectory merely crosses
    the orbit's path in the plane with a different velocity.
    """
    orb = orbit_dense[:-1, 0:6]
    pts = np.asarray(points)[:, 0:6]
    nxt = np.roll(orb, -1, axis=0)
    _, idx = cKDTree(orb).query(pts)
    best = np.full(len(pts), np.inf)
    for k in (idx, (idx - 1) % len(orb)):  # the two segments that share the nearest vertex
        a, b = orb[k], nxt[k]
        ab = b - a
        s = np.clip(np.einsum("ij,ij->i", pts - a, ab) / np.einsum("ij,ij->i", ab, ab), 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(pts - (a + s[:, None] * ab), axis=1))
    return best


def verifyAsymptotics(conn, orbits, branches, extra_periods=2.5, n=6000):
    """
    Integrate the patch state backward past the L1 step-off and forward past the L2 step-on

    On a heteroclinic connection the distance to the L1 orbit shrinks backward in time, and the distance to the L2
    orbit shrinks forward in time, on average at the rate set by each orbit's monodromy eigenvalue (the distance
    also oscillates within a revolution), until integration error, amplified by the same instability, peels the
    trajectory off.

    Returns
    -------
    verification : dict
        "backward" (to the L1 orbit) and "forward" (to the L2 orbit): time since the patch (days), phase-space
        distance "dist" (non-dimensional, see distanceToOrbit), the e-folding rate ln(lambda) / T (1/day), the
        step-off time, and the closest approach and its time
    """
    patch = conn["state_a"].copy()
    patch[6] = 0.0
    out = {}
    for key, name, branch, duration in (
        ("backward", "L1", branches["unstable"], conn["state_a"][6] + extra_periods * orbits["L1"]["period"]),
        ("forward", "L2", branches["stable"], -conn["state_b"][6] + extra_periods * orbits["L2"]["period"]),
    ):
        sign = -1.0 if key == "backward" else 1.0
        traj = np.array(INTEGRATOR.integrate_dense(patch, sign * duration, n))
        dist = distanceToOrbit(traj, orbits[name]["dense"])
        t_days = traj[:, 6] / DAY
        rate = abs(branch.exponent) * DAY  # e-folding rate per day
        t_step = -conn["tof_u"] if key == "backward" else conn["tof_s"]
        i_min = int(np.argmin(np.where(np.abs(t_days) >= abs(t_step), dist, np.inf)))
        out[key] = {
            "t_days": t_days,
            "dist": dist,
            "traj": traj,
            "rate": rate,
            "t_step": t_step,
            "min_dist": dist[i_min],
            "t_min": t_days[i_min],
        }
    return out


def stepOffStudy(orbits, jacobi_level, steps_km):
    """
    Re-solve the connections with different step-off distances

    The patch point of a true heteroclinic connection does not depend on the step-off distance d, while the time of
    flight between the step-off points grows like (1 / nu_u + 1 / nu_s) ln(1 / d), with nu the e-folding rates of
    the two orbits.

    Returns
    -------
    study : list of dict
        For each step-off distance: "step_km" and "connections" (see findConnections, without trajectories)
    """
    study = []
    for step in steps_km:
        branches = interiorBranches(orbits, jacobi_level, step)
        study.append({"step_km": step, "connections": findConnections(branches, sectionCuts(branches))})
    return study


def energySweep(jacobi_levels, n=200):
    """
    First section cuts of the interior branches over a range of Jacobi constants

    Returns
    -------
    sweep : list of dict
        For each Jacobi constant: "jacobi", "cuts", and "n_intersections" of the two cuts
    """
    sweep = []
    for c in jacobi_levels:
        orbits = solveOrbits(c)
        branches = interiorBranches(orbits, c)
        cuts = sectionCuts(branches, n)
        hits = polylineIntersections(cuts["unstable"]["states"][:, [1, 4]], cuts["stable"]["states"][:, [1, 4]])
        sweep.append({"jacobi": c, "cuts": cuts, "n_intersections": len(hits)})
    return sweep
