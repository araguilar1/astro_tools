"""
design.py

Design steps of the L1 -> L2 Lyapunov heteroclinic connection in the Earth-Moon CR3BP, called in order by run.py.

Functions
---------
solveOrbits       : L1 and L2 Lyapunov orbits at one Jacobi constant, with their families and stability
interiorBranches  : the L1 unstable and L2 stable manifold branches that flow through the lunar region
sectionCuts       : first cuts of both branches with the section x = 1 - mu, y < 0
solveConnections  : intersections of the two cuts, Newton-refined to zero-delta-V heteroclinic connections
verifyAsymptotics : integrate the patch state far backward and forward; distance to each orbit vs time
stepOffStudy      : re-solve with smaller step-off distances (patch point convergence, time of flight growth)
energySweep       : first section cuts over a range of Jacobi constants

The generic machinery is in the package: lyapunov (orbits and families), stm.monodromyStability, ManifoldBranch
(step-off, section cuts), connections (findConnections, connectionTrajectory), and utils.general.distanceToPolyline.
"""

import numpy as np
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

from astro_tools.cr3bp_utils.connections import connectionTrajectory, findConnections, polylineIntersections
from astro_tools.cr3bp_utils.lyapunov import lyapunovAtJacobi, lyapunovFamily
from astro_tools.cr3bp_utils.manifolds import ManifoldBranch
from astro_tools.cr3bp_utils.propagation import planeEvent
from astro_tools.cr3bp_utils.stm import monodromyStability
from astro_tools.utils.asset import highAccuracyIntegrator
from astro_tools.utils.general import distanceToPolyline

INTEGRATOR = highAccuracyIntegrator(ODE)
# a branch that leaves through the wrong neck is stopped well beyond it (it never reaches the lunar section first)
STOP_EVENTS = (planeEvent(0, X_L1 - 0.08), planeEvent(0, X_L2 + 0.08))


def orbitSummary(orbit, x_lpoint):
    """Dense orbit, monodromy eigenvalues, and size of a Lyapunov orbit."""
    dense = np.array(INTEGRATOR.integrate_dense(orbit["state0"], orbit["period"], 2000))
    _, jac = INTEGRATOR.integrate_stm(orbit["state0"], orbit["period"])
    stability = monodromyStability(np.array(jac), orbit["period"])
    return {
        **orbit,
        **stability,
        "dense": dense,
        "efold_days": stability["efold_time"] / DAY,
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
        cut = branch.section_cut(n, 0, SECTION_X, T_MAX, STOP_EVENTS)
        states = cut["states"]
        bad = (states[:, 1] > 0.0) | (np.abs(states[:, 1]) * LSTAR_KM < R_MOON_KM)
        states[bad] = np.nan
        cuts[key] = cut
    return cuts


def patchMismatch(state_a, state_b):
    """Position (km) and velocity (m/s) differences of two section states."""
    return (
        np.linalg.norm(state_a[0:3] - state_b[0:3]) * LSTAR_KM,
        np.linalg.norm(state_a[3:6] - state_b[3:6]) * VSTAR_MS,
    )


def solveConnections(branches, cuts):
    """
    Intersections of the two section cuts, refined to heteroclinic connections (package findConnections)

    Returns
    -------
    connections : list of dict
        Sorted by distance from the Moon at the section (closest first) and labeled "A", "B", ... Each has the
        grid guess (phases, and the mismatch of the two states actually propagated from the guessed phases), the
        refined solution (phases, section states, Newton residuals, mismatch), times of flight, the full trajectory,
        and the minimum lunar altitude
    """
    bu, bs = branches["unstable"], branches["stable"]
    connections = findConnections(bu, cuts["unstable"], bs, cuts["stable"], 0, SECTION_X, coords=(1, 4), t_max=T_MAX)
    for conn in connections:
        guess_u = bu.to_plane([conn["guess_tau"][0]], 0, SECTION_X, T_MAX)[0]
        guess_s = bs.to_plane([conn["guess_tau"][1]], 0, SECTION_X, T_MAX)[0]
        conn["guess_mismatch"] = patchMismatch(guess_u, guess_s)
        conn["mismatch"] = patchMismatch(conn["state_a"], conn["state_b"])
        conn["tof_u"] = conn["state_a"][6] / DAY  # L1 step-off -> section
        conn["tof_s"] = -conn["state_b"][6] / DAY  # section -> L2 step-on
        conn["tof"] = conn["tof_u"] + conn["tof_s"]
        conn["traj"] = connectionTrajectory(bu, bs, conn)
        r_moon = np.linalg.norm(conn["traj"][:, 0:3] - np.array([X_MOON, 0.0, 0.0]), axis=1) * LSTAR_KM
        conn["min_lunar_alt_km"] = r_moon.min() - R_MOON_KM
    connections.sort(key=lambda c: abs(c["state_a"][1]))
    for label, conn in zip("ABCDEFGH", connections, strict=False):
        conn["label"] = label
    return connections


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
        distance "dist" (non-dimensional, see utils.general.distanceToPolyline), the e-folding rate ln(lambda) / T
        (1/day), the step-off time, and the closest approach and its time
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
        dist = distanceToPolyline(traj[:, 0:6], orbits[name]["dense"][:-1, 0:6])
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
        For each step-off distance: "step_km" and "connections" (see solveConnections)
    """
    study = []
    for step in steps_km:
        branches = interiorBranches(orbits, jacobi_level, step)
        study.append({"step_km": step, "connections": solveConnections(branches, sectionCuts(branches))})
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
