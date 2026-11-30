"""
families.py

The L1 and L2 Lyapunov and southern halo families, their bifurcations, and checks against the bundled table.

1. Lyapunov families: pseudo-arclength continuation of the planar orbits (continueFamily with the planar variables),
   from the linear orbit at the Lagrange point (lyapunov.lyapunovLinearGuess, correctLyapunov).
2. Out-of-plane bifurcations: over the half period, the out-of-plane block of the STM [[dz/dz0, dz/dvz0], [dvz/dz0,
   dvz/dvz0]] = [[a, b], [c, d]] of a planar orbit gives the full-period trace of the out-of-plane pair as
   2 (ad + bc) = 2 (1 + 2 bc), so the pair passes through lambda = 1 exactly where b c = 0. c = 0 is the x-z
   symmetric branch (halo: z0 free, vz = 0 at T / 2) and b = 0 the x-axis symmetric branch (axial: vz0 free). Each is
   located with refineFamily; the Broucke tangent test vanishes at both.
3. Halo families: a branch switch at the halo bifurcation (z0 stepped off the plane, the nearest orbit found by
   minimum-norm correction) and pseudo-arclength continuation with the spatial variables until the orbits pass close
   to the Moon, through the NRHO region of the L2 family.
4. Stability changes along the halo families: sign changes of the Broucke test functions (stm.brouckeTest), located
   with refineFamily. A lambda = 1 crossing where the Jacobi constant has an extremum is a fold of the family; the
   others are bifurcations.

Functions
---------
lyapunovFamily        : planar Lyapunov family of a collinear point
outOfPlaneBifurcations: halo and axial bifurcations along a Lyapunov family
haloFamily            : southern halo family from its bifurcation on the Lyapunov family
closestApproach       : closest lunar approach of a member (km)
stabilityChanges      : Broucke crossings along a family, located and classified
membersAtPeriod       : members with a given period (e.g. a synodic resonance)
tableCheck            : each tabulated member corrected to the computed family and compared
"""

import numpy as np
from system import (
    AMPLITUDE0,
    EM,
    JACOBI_STOP_LYAPUNOV,
    LSTAR_KM,
    MOON,
    PLANAR,
    R_MOON_KM,
    RP_STOP_KM,
    SPATIAL,
    STEP_MAX,
    STEP_OFF_Z,
    TABLE,
)

from astro_tools.cr3bp_utils.continuation import (
    continueFamily,
    correctSymmetric,
    familyMember,
    familyTangent,
    refineFamily,
)
from astro_tools.cr3bp_utils.lyapunov import correctLyapunov, lyapunovLinearGuess
from astro_tools.cr3bp_utils.propagation import radiusEvent
from astro_tools.cr3bp_utils.stm import brouckeTest, monodromyStability
from astro_tools.utils.asset import highAccuracyIntegrator

INTEGRATOR = highAccuracyIntegrator(EM)
IMPACT = [(radiusEvent(R_MOON_KM / LSTAR_KM, center=MOON), 0, 1)]
BROUCKE_NAMES = {1: "lambda = 1", 2: "period doubling", 3: "period tripling", 4: "period quadrupling"}


def lyapunovFamily(x_lpoint, side):
    """
    Planar Lyapunov family of a collinear point, by pseudo-arclength continuation

    Parameters
    ----------
    x_lpoint : float
        x of the Lagrange point
    side : int
        -1 or +1: the fixed x-axis crossing is on this side of the point (away from the Moon)

    Returns
    -------
    family : list of dict
        Members (continuation.familyMember records), from the linear orbit down to JACOBI_STOP_LYAPUNOV
    """
    guess, t_half = lyapunovLinearGuess(EM.mu, x_lpoint, side * AMPLITUDE0)
    state0, t_half = correctLyapunov(EM, guess, t_half, integrator=INTEGRATOR)
    first = familyMember(EM, state0, t_half, PLANAR["free"], INTEGRATOR)
    tangent = familyTangent(EM, first, [side, 0.0, 0.0], **PLANAR, integrator=INTEGRATOR)  # x0 away from the point
    return continueFamily(
        EM, first, tangent, **PLANAR, step=1.0e-3, step_max=STEP_MAX, max_members=2000,
        stop=lambda m: m["jacobi"] < JACOBI_STOP_LYAPUNOV, integrator=INTEGRATOR,
    )  # fmt: skip


def outOfPlaneBifurcations(family):
    """
    Halo (c = dvz/dz0 = 0) and axial (b = dz/dvz0 = 0) bifurcations along a Lyapunov family

    Returns
    -------
    bifurcations : list of dict
        "kind" ("halo" or "axial"), "member" (located member), and "g1" (Broucke tangent test there, ~0)
    """
    tests = {"halo": lambda m: m["half_stm"][5, 2], "axial": lambda m: m["half_stm"][2, 5]}
    found = []
    for kind, g in tests.items():
        values = np.array([g(m) for m in family])
        for i in np.nonzero(np.sign(values[:-1]) != np.sign(values[1:]))[0]:
            member = refineFamily(EM, family[i], family[i + 1], g, **PLANAR, integrator=INTEGRATOR)
            found.append({"kind": kind, "member": member, "g1": float(brouckeTest(member["alpha"], member["beta"], 1))})
    return sorted(found, key=lambda b: -b["member"]["jacobi"])


def closestApproach(member, impact=True):
    """Closest lunar approach (km) along one period of a member (by default the integration stops at an impact)."""
    traj, _ = INTEGRATOR.integrate_dense(member["state0"], member["period"], 800, IMPACT if impact else [])
    traj = np.asarray(traj)
    return float(np.min(np.linalg.norm(traj[:, 0:3] - MOON, axis=1))) * LSTAR_KM


def haloFamily(bifurcation):
    """
    Southern halo family from its bifurcation on a Lyapunov family

    Parameters
    ----------
    bifurcation : dict
        Located halo bifurcation member on the Lyapunov family

    Returns
    -------
    family : list of dict
        Members with the spatial variables, from the bifurcation (z0 = 0) to a closest lunar approach below RP_STOP_KM
    """
    at_bifurcation = familyMember(EM, bifurcation["state0"], bifurcation["t_half"], SPATIAL["free"], INTEGRATOR)
    guess = bifurcation["state0"].copy()
    guess[2] = STEP_OFF_Z
    state0, t_half = correctSymmetric(EM, guess, bifurcation["t_half"], **SPATIAL, integrator=INTEGRATOR)
    first = familyMember(EM, state0, t_half, SPATIAL["free"], INTEGRATOR)
    if first["state0"][2] >= 0.0:
        raise RuntimeError("branch switch did not land on the southern halo branch")
    family = continueFamily(
        EM, first, first["X"] - at_bifurcation["X"], **SPATIAL, step=abs(STEP_OFF_Z), step_max=STEP_MAX,
        max_members=3000, stop=lambda m: closestApproach(m) < RP_STOP_KM, integrator=INTEGRATOR,
    )  # fmt: skip
    return [at_bifurcation] + family


def stabilityChanges(family, ks, variables=SPATIAL):
    """
    Broucke crossings along a family, located and classified

    Parameters
    ----------
    family : list of dict
        Members in continuation order
    ks : sequence of int
        Bifurcation types (Broucke line k)
    variables : dict
        The family's free components and targets (system.PLANAR or SPATIAL)

    Returns
    -------
    changes : list of dict
        "k", "name", "fold" (True for a lambda = 1 crossing at an extremum of the Jacobi constant), "member", and
        "index" (the family member before it), in continuation order
    """
    changes = []
    for k in ks:
        values = np.array([float(brouckeTest(m["alpha"], m["beta"], k)) for m in family])
        for i in np.nonzero(np.sign(values[:-1]) != np.sign(values[1:]))[0]:
            g = lambda m, k=k: float(brouckeTest(m["alpha"], m["beta"], k))  # noqa: E731
            member = refineFamily(EM, family[i], family[i + 1], g, **variables, integrator=INTEGRATOR)
            c = member["jacobi"]
            fold = k == 1 and (c - family[i]["jacobi"]) * (c - family[i + 1]["jacobi"]) > 0.0
            changes.append({"k": k, "name": BROUCKE_NAMES[k], "fold": fold, "member": member, "index": int(i)})
    return sorted(changes, key=lambda c: c["index"])


def membersAtPeriod(family, period):
    """Members of a family with the given period (one per crossing of the period along the family)."""
    values = np.array([m["period"] - period for m in family])
    return [
        refineFamily(EM, family[i], family[i + 1], lambda m: m["period"] - period, **SPATIAL, integrator=INTEGRATOR)
        for i in np.nonzero(np.sign(values[:-1]) != np.sign(values[1:]))[0]
    ]


def tableCheck(point, family_name, modifier=None):
    """
    Correct each tabulated member of a family to the nearest computed orbit and compare

    The table gives x0 and z0 to 4 decimals, so its states are corrected with minimum-norm steps (every variable free)
    to the nearest periodic orbit, which is compared with the tabulated Jacobi constant, period, and stability index.

    Parameters
    ----------
    point : str
        "L1" or "L2"
    family_name : str
        "Lyapunov" or "Halo"
    modifier : str, optional
        e.g. "South" for the southern halos

    Returns
    -------
    rows : list of dict
        Per tabulated member: "x0", "z0", "dstate" (largest change of x0, z0, vy0), "djacobi", "dperiod",
        "nu_table", "nu", "nu_eig" (stability index from the eigenvalues, monodromyStability), and "rp" (closest
        lunar approach, km; below the lunar radius for an orbit that passes through the Moon's point mass)
    """
    sel = (TABLE["LagrangePoint"] == point) & (TABLE["Family"] == family_name)
    sel &= TABLE["Modifier"].isna() if modifier is None else TABLE["Modifier"] == modifier
    variables = PLANAR if family_name == "Lyapunov" else SPATIAL
    rows = []
    for _, r in TABLE[sel].iterrows():
        state = np.array([r.x0, r.y0, r.z0, r.xDot0, r.yDot0, r.zDot0, 0.0])
        state0, t_half = correctSymmetric(EM, state, 0.5 * r["T"], **variables, integrator=INTEGRATOR)
        m = familyMember(EM, state0, t_half, variables["free"], INTEGRATOR)
        rows.append({
            "x0": r.x0, "z0": r.z0, "dstate": float(np.max(np.abs(state0[[0, 2, 4]] - state[[0, 2, 4]]))),
            "djacobi": m["jacobi"] - r.JacobiValue, "dperiod": m["period"] - r["T"], "nu_table": r.Stability_Index,
            "nu": max(m["nu"]), "nu_eig": monodromyStability(m["monodromy"])["stability_index"],
            "rp": closestApproach(m, impact=False),
        })  # fmt: skip
    return rows


def brouckeEigenCheck(family):
    """
    Largest relative difference between the unstable pair index from traces (Broucke) and from eigenvalues

    Only members with an unstable pair (|s| > 2.5) are compared, where lambda + 1 / lambda of the largest eigenvalue
    is unambiguous (the trivial pair has s = 2).
    """
    worst = 0.0
    for m in family:
        s = abs(m["s"][0])
        if s > 2.5:
            s_eig = max(abs(e + 1.0 / e) for e in np.linalg.eigvals(m["monodromy"]))
            worst = max(worst, abs(s_eig - s) / s)
    return worst
