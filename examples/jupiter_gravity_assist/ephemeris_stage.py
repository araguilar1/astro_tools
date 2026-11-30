"""
ephemeris_stage.py

Stage 3: Sun-centered DE440 ephemeris model (astro_tools EphemerisNBody built from the flavor's ephemeris source: the
Sun as central body, every planet as a point mass with consistent direct and indirect terms, the Moon apart from the
Earth, the Mars and outer-planet systems at their barycenters). The flybys now have their real radii and the planets
pull on the spacecraft all along the legs.

The trajectory is a chain of periapses (cr3bp_utils.gravity_assist): the parking orbit perigee after the departure
burn, the Mars and Earth flyby periapses with a tangential burn each, and the Jupiter periapsis before JOI. Each leg is
integrated outward from both periapses to its middle epoch, where the two must meet. The DE440 patched-conic design
seeds every node from its v-infinity vectors: flyby periapses in the plane of both asymptotes at the patched-conic
periapsis radius, the departure hyperbola in the plane nearest the Earth's equator, and the Jupiter approach in the
plane nearest Jupiter's equator. correctFlybyChain makes the chain continuous (the feasible trajectory nearest the
seed), then optimizeFlybyChain minimizes the total delta-V with the epochs and flyby geometry free.

Functions
---------
nbodyModel : Sun-centered DE440 EphemerisNBody over the mission window, from an ephemeris source
seedNodes  : periapsis nodes from a patched-conic design
solve      : continuous chain near the seed, then the minimum total delta-V chain
summarize  : burns, flyby altitudes, epochs, and v-infinity of a chain
verify     : re-integrate every half leg at 1e-13 and measure the leg mismatches and closest approaches
"""

import numpy as np
from asset_asrl.Solvers import ConvergenceFlags
from mission import (
    AU,
    CAPTURE_PERIOD_DAYS,
    DAY,
    NBODY_BODIES,
    R_EARTH,
    R_JOI,
    R_JUPITER,
    R_MARS,
    R_MIN,
    R_PARK,
    SEQUENCE,
    gm,
)

from astro_tools.cr3bp_utils.gravity_assist import (
    FlybyChain,
    arrivalPeriapsis,
    asymptotePlanePin,
    departurePeriapsis,
    periapsisFromAsymptotes,
    solveFlybyChain,
)
from astro_tools.models.ephemeris import EphemerisNBody
from astro_tools.utils.asset import highAccuracyIntegrator

RADII = {"EARTH": R_EARTH, "MARS BARYCENTER": R_MARS, "JUPITER BARYCENTER": R_JUPITER}
# Jupiter's north pole in J2000 (IAU WGCCRE 2015, pck00011: RA 268.056595 deg, Dec 64.495303 deg at J2000)
_RA, _DEC = np.radians(268.056595), np.radians(64.495303)
JUPITER_POLE = np.array([np.cos(_DEC) * np.cos(_RA), np.cos(_DEC) * np.sin(_RA), np.sin(_DEC)])
EARTH_POLE = np.array([0.0, 0.0, 1.0])  # J2000 z: the Earth's mean pole at J2000
TABLE_POINTS_PER_DAY = 4.0
MARGIN_DAYS = 40.0
INTEGRATOR_TOL = 1.0e-12  # solve tolerance of the integrator (verified at 1e-13)
CHAIN_TOL = 1.0e-6  # PSIOPT constraint tolerance (1000 km and km/s units): 1 m and 1 mm/s
THREADS = 6  # PSIOPT and parallel integration threads
EPOCH_STEP_DAYS = 2.5  # trust region on the epochs of each PSIOPT optimization (re-centered until inactive)


def captureEccentricity():
    """Eccentricity of the capture orbit (periapsis R_JOI, period CAPTURE_PERIOD_DAYS)."""
    a = (gm("JUPITER BARYCENTER") * (CAPTURE_PERIOD_DAYS * DAY / (2.0 * np.pi)) ** 2) ** (1.0 / 3.0)
    return 1.0 - R_JOI / a


def nbodyModel(source, jd_start, jd_end):
    """
    Sun-centered DE440 point-mass model over a window, its bodies tabulated from an ephemeris source

    Parameters
    ----------
    source : SpiceEphemeris or AniseEphemeris
        Ephemeris source of the flavor
    jd_start, jd_end : float
        Mission window (TDB Julian dates); MARGIN_DAYS are added on both sides

    Returns
    -------
    ode : EphemerisNBody
    """
    jd0, jd1 = jd_start - MARGIN_DAYS, jd_end + MARGIN_DAYS
    n = int((jd1 - jd0) * TABLE_POINTS_PER_DAY)
    return EphemerisNBody.from_ephemeris(source, "SUN", gm("SUN"), AU, jd0, jd1, NBODY_BODIES,
                                         [gm(b) for b in NBODY_BODIES], n_bodies=n)  # fmt: skip


def seedNodes(design):
    """
    Periapsis nodes (FlybyChain format) from a patched-conic design

    Parameters
    ----------
    design : dict
        patched_conic.MgaProblem.evaluate result (DE440 stage)

    Returns
    -------
    nodes : list of dict
    """
    jd = design["jd"]
    r0, v0 = departurePeriapsis(design["v_inf_dep"], R_PARK, gm(SEQUENCE[0]), pole=EARTH_POLE)
    nodes = [{"jd": jd[0], "r": r0, "v": v0}]
    for k in (1, 2):
        fb = design["flybys"][k - 1]
        r, v_in, dv = periapsisFromAsymptotes(design["v_inf_in"][k - 1], design["v_inf_out"][k - 1], fb["rp"],
                                              gm(SEQUENCE[k]))  # fmt: skip
        nodes.append({"jd": jd[k], "r": r, "v": v_in, "dv": dv})
    r3, v3 = arrivalPeriapsis(design["v_inf_in"][2], R_JOI, gm(SEQUENCE[3]), pole=JUPITER_POLE)
    nodes.append({"jd": jd[3], "r": r3, "v": v3})
    return nodes


def solve(source, design, fixed_epochs=(), verbose=False):
    """
    Carry a patched-conic design into the ephemeris model: continuous chain near the seed, then minimum delta-V

    Both steps are ASSET PSIOPT runs on the chain's OptimizationProblem (cr3bp_utils.gravity_assist.solveFlybyChain):
    a feasibility solve from the seed, then the delta-V optimization.

    Parameters
    ----------
    source : SpiceEphemeris or AniseEphemeris
        Ephemeris source of the flavor
    design : dict
        DE440 patched-conic design (patched_conic.MgaProblem.evaluate)
    fixed_epochs : sequence of int
        Nodes whose epochs keep the design's values (e.g. 3 to hold the Jupiter arrival)
    verbose : bool
        Print PSIOPT output

    Returns
    -------
    result : dict
        "ode", "chain", "seed" (nodes), "feasible" (nodes after the feasibility solve), "nodes" (optimal nodes), "z",
        "flags" (PSIOPT convergence flags)
    """
    ode = nbodyModel(source, design["jd"][0], design["jd"][-1])
    chain = FlybyChain(ode, SEQUENCE, tol=INTEGRATOR_TOL, nthreads=THREADS)
    seed = seedNodes(design)
    # pin the departure and capture planes about their asymptotes where the seed put them (nearest the Earth's and
    # Jupiter's equators): rotating either barely changes the delta-V, and left free they stall the optimizer
    pins = [(0, asymptotePlanePin(seed[0]["r"], seed[0]["v"], gm(SEQUENCE[0]), outgoing=True)),
            (3, asymptotePlanePin(seed[3]["r"], seed[3]["v"], gm(SEQUENCE[3]), outgoing=False))]  # fmt: skip
    out = solveFlybyChain(chain, seed, R_PARK, R_JOI, [R_MIN[SEQUENCE[k]] for k in chain.flybys],
                          fixed_epochs=fixed_epochs, pins=pins, tol=CHAIN_TOL, epoch_step=EPOCH_STEP_DAYS,
                          verbose=verbose)  # fmt: skip
    if not out["converged"]:
        flags = {k: str(f) for k, f in out["flags"].items() if f != ConvergenceFlags.CONVERGED}
        raise RuntimeError(f"PSIOPT did not converge ({out['optimizations']} optimizations): {flags}")
    return {"ode": ode, "chain": chain, "seed": seed, **out}


def summarize(chain, nodes):
    """
    Burns, flyby altitudes, epochs, and v-infinity of a chain

    Parameters
    ----------
    chain : FlybyChain
    nodes : list of dict
        Chain nodes

    Returns
    -------
    out : dict
        "jd" (4), "altitude" (m, per node), "v_inf" (m/s, per node: from the periapsis speed), "c3" (m^2/s^2),
        "dv" (departure, mars, earth, joi, total; m/s), "dla" (deg, declination of the departure asymptote),
        "inclination" (deg, parking orbit to the J2000 equator)
    """
    mu = [gm(b) for b in SEQUENCE]
    speed = [np.linalg.norm(nd["v"]) for nd in nodes]
    radius = [np.linalg.norm(nd["r"]) for nd in nodes]
    v_inf = [np.sqrt(max(s**2 - 2.0 * m / r, 0.0)) for s, m, r in zip(speed, mu, radius, strict=True)]
    dv_dep = speed[0] - np.sqrt(mu[0] / R_PARK)
    dv_joi = speed[3] - np.sqrt(mu[3] * (1.0 + captureEccentricity()) / R_JOI)
    h = np.cross(nodes[0]["r"], nodes[0]["v"])
    # departure asymptote: the periapsis velocity rotated forward by asin(1 / e) about h
    e = 1.0 + R_PARK * v_inf[0] ** 2 / mu[0]
    u = nodes[0]["v"] / speed[0]
    k = h / np.linalg.norm(h)
    ang = np.arcsin(1.0 / e)
    s = u * np.cos(ang) + np.cross(k, u) * np.sin(ang)
    dv = {"departure": dv_dep, "mars": nodes[1]["dv"], "earth": nodes[2]["dv"], "joi": dv_joi}
    dv["total"] = dv_dep + abs(dv["mars"]) + abs(dv["earth"]) + dv_joi
    return {
        "jd": np.array([nd["jd"] for nd in nodes]),
        "altitude": np.array([r - RADII[b] for r, b in zip(radius, SEQUENCE, strict=True)]),
        "radius": np.array(radius),
        "v_inf": np.array(v_inf),
        "c3": v_inf[0] ** 2,
        "dv": dv,
        "dla": np.degrees(np.arcsin(s[2])),
        "inclination": np.degrees(np.arccos(k[2])),
    }


def verify(chain, z, n_per_arc=1000, window_days=30.0):
    """
    Re-integrate every arc at 1e-13 and measure the arc mismatches and the closest approach of each encounter

    Parameters
    ----------
    chain : FlybyChain
    z : np.ndarray
        Scaled chain variables
    n_per_arc : int
        Points per arc for the closest approach search
    window_days : float
        Half width of each encounter's search window around its periapsis epoch

    Returns
    -------
    out : dict
        "defect_pos" (m) and "defect_vel" (m/s), the largest arc mismatch at 1e-13; "closest" (m, per node: the
        smallest altitude above that node's body within the window, which should equal the periapsis altitude);
        "arcs" (the 1e-13 dense arcs)
    """
    tight = highAccuracyIntegrator(chain.ode, tol=1.0e-13)
    d = chain.defects(z, integrator=tight)
    arcs = chain.trajectory(z, n_per_arc, integrator=tight)
    traj = np.vstack(arcs)
    ode = chain.ode
    jd = ode.jd(traj[:, 6])
    closest = []
    for nd in chain.unpack(z):
        near = traj[np.abs(jd - nd["jd"]) <= window_days]
        rel = near[:, 0:3] * ode.lstar - ode.body_state(nd["body"], near[:, 6])[:, 0:3]
        closest.append(float(np.min(np.linalg.norm(rel, axis=1))) - RADII[nd["body"]])
    return {
        "defect_pos": float(np.max(np.abs(d[:, 0:3]))) * 1.0e6,
        "defect_vel": float(np.max(np.abs(d[:, 3:6]))) * 1.0e3,
        "closest": np.array(closest),
        "arcs": arcs,
    }
