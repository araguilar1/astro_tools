"""
cr3bp_search.py

Stage 1: the 9:2 NRHO and the two-level maneuver tree in the Earth-Moon CR3BP.

1. Solve the NRHO (half orbit between perpendicular x-z crossings, half period fixed to the 9:2 synodic resonance)
   and discretize it at 30 deg steps of the osculating true anomaly about the Moon (trueAnomalyNodes).
2. Level 1 (perilune map): from each node, burns of every departure magnitude in evenly spread directions, each
   propagated to its first perilune (within PERILUNE_APPROACH); arcs whose perilune altitude is outside H_PERILUNE
   are culled.
3. Level 2 (perigee map): from each kept perilune, burns of every flyby magnitude in evenly spread directions,
   screened by their patched-conic perigee estimate (flybyPerigeeEstimate) and propagated to their first perigee
   (within PERIGEE_APPROACH); arcs with a perigee altitude above H_PERIGEE_MAX are culled. The survivors "get home".
4. If nothing gets home, retry with the next settings of SEARCHES.
5. The lowest total delta-V that gets home is the design (ties, the same branch with nearby flyby directions, go to
   the lowest perigee). Its second leg is then re-solved from the same perilune state to the entry interface
   (altitude and flight path angle) with the least flyby delta-V (polish), the initial guess of the EPPR stage.

Functions
---------
solveNrho         : the CR3BP 9:2 NRHO, its stability, perilune, and dense orbit
departureNodes    : NRHO states at the osculating true anomalies of ANOMALIES_DEG
passageSense      : Moon-relative inertial velocity direction along the Moon's motion (+1 prograde, -1 retrograde)
search            : one two-level maneuver tree for one entry of SEARCHES
runSearches       : the searches in order until one gets home
selectCandidate   : the lowest-delta-V branch that gets home, its states and dense arcs
polish            : second leg re-solved to the entry interface with the least flyby delta-V
"""

import asset_asrl as ast
import numpy as np
from mission import (
    ANOMALIES_DEG,
    APOLUNE_GUESS_92,
    DAY,
    DAY_ND,
    EM,
    FPA_ENTRY,
    H_PERIGEE_MAX,
    H_PERILUNE,
    LD,
    MU_MOON,
    N_THREADS,
    P1,
    P2,
    PERIGEE_APPROACH,
    PERILUNE_APPROACH,
    PERIOD_92,
    R_EARTH,
    R_ENTRY,
    R_MOON,
    SCREEN_PERIGEE,
    SEARCHES,
    VSTAR,
)

from astro_tools import frames
from astro_tools.astro import jacobi
from astro_tools.cr3bp_utils.constraints import flightPathAngleCon, radiusCon
from astro_tools.cr3bp_utils.maneuver_maps import flybyPerigeeEstimate, periapsisMap
from astro_tools.cr3bp_utils.propagation import radiusEvent, trueAnomalyNodes
from astro_tools.cr3bp_utils.solve_periodic_orbit import solvePeriodic
from astro_tools.cr3bp_utils.stm import monodromyStability
from astro_tools.utils.asset import highAccuracyIntegrator

Args = ast.VectorFunctions.Arguments

INTEG = highAccuracyIntegrator(EM)
MOON_STOPS = [radiusEvent(R_MOON / LD, P2), radiusEvent(3.0, P2)]  # lunar impact, or 3 LD from the Moon
EARTH_STOPS = [radiusEvent(100.0e3 / LD, P1), radiusEvent(3.0, P1)]  # deep Earth impact (integration guard), escape


def solveNrho():
    """
    Solve the 9:2 L2 southern NRHO in the Earth-Moon CR3BP

    Returns
    -------
    orbit : dict
        "apolune" (7-vector at t = 0), "period" (nd), "jacobi", "rp", "ra" (m, from the Moon), "stability"
        (monodromyStability), "closure" (largest state error after one period, nd), "converged", "traj" (one period)
    """
    half = 0.5 * PERIOD_92 / EM.tstar
    for _ in range(4):  # PSIOPT is multithreaded and, rarely, an identical solve fails to converge: retry
        traj, flag = solvePeriodic(APOLUNE_GUESS_92, half, EM, print_level=3, fix_init=[1, 3, 5, 6], period=half)
        if str(flag).endswith("CONVERGED"):
            break
    apolune = np.array(traj[0])
    perilune = np.array(INTEG.integrate(apolune, half))
    end, monodromy = INTEG.integrate_stm(apolune, 2.0 * half)
    return {
        "apolune": apolune,
        "period": 2.0 * half,
        "jacobi": jacobi(apolune, EM.mu),
        "rp": np.linalg.norm(perilune[0:3] - P2) * LD,
        "ra": np.linalg.norm(apolune[0:3] - P2) * LD,
        "stability": monodromyStability(np.asarray(monodromy)[0:6, 0:6], 2.0 * half * EM.tstar / DAY),
        "closure": float(np.max(np.abs(np.asarray(end)[0:6] - apolune[0:6]))),
        "converged": str(flag).endswith("CONVERGED"),
        "traj": np.array(INTEG.integrate_dense(apolune, 2.0 * half, 2000)),
    }


def departureNodes(orbit):
    """NRHO states at the osculating true anomalies ANOMALIES_DEG (list of dicts: anomaly, state, time, hours from
    perilune, distance from the Moon in m).
    """
    nodes = trueAnomalyNodes(EM, INTEG, orbit["apolune"], orbit["period"], np.radians(ANOMALIES_DEG), MU_MOON)
    half = 0.5 * orbit["period"]
    for n in nodes:
        n["hours_from_perilune"] = (n["time"] - half) * EM.tstar / 3600.0
        n["distance"] = np.linalg.norm(n["state"][0:3] - P2) * LD
    return nodes


def passageSense(states):
    """Moon-relative inertial velocity along the Moon's orbital motion (+y), normalized: near +1 for a pass with the
    Moon's motion (like the NRHO's perilune), near -1 for a retrograde pass.
    """
    x = np.atleast_2d(states)[:, 0:6]
    rel = np.atleast_2d(frames.cr3bpRotatingToInertial(x, np.zeros(len(x)), EM.mu, center="P2"))
    return rel[:, 4] / np.linalg.norm(rel[:, 3:6], axis=1)


def search(nodes, settings):
    """
    One two-level maneuver tree

    Parameters
    ----------
    nodes : list of dict
        Departure points (departureNodes)
    settings : dict
        One entry of SEARCHES

    Returns
    -------
    result : dict
        "settings", "perilune" and "perigee" (ManeuverMap levels), "branch_dv" (m/s, total delta-V of each level-2
        arc), "home" (bool, level-2 arcs that get home), "sense" (passage sense of each level-1 perilune)
    """
    window_moon = ((R_MOON + H_PERILUNE[0]) / LD, (R_MOON + H_PERILUNE[1]) / LD)
    perilune = periapsisMap(
        EM,
        INTEG,
        [n["state"] for n in nodes],
        settings["dv_departure"] / VSTAR,
        settings["n_dir_departure"],
        settings["days_to_perilune"] * DAY_ND,
        P2,
        window_moon,
        approach_radius=PERILUNE_APPROACH / LD,
        stop_events=MOON_STOPS,
        nthreads=N_THREADS,
    )
    seeds = perilune.kept_states()

    def screen(burned):
        return flybyPerigeeEstimate(burned, EM.mu) < SCREEN_PERIGEE / LD

    perigee = periapsisMap(
        EM,
        INTEG,
        seeds,
        settings["dv_flyby"] / VSTAR,
        settings["n_dir_flyby"],
        settings["days_to_perigee"] * DAY_ND,
        P1,
        (0.0, (R_EARTH + H_PERIGEE_MAX) / LD),
        approach_radius=PERIGEE_APPROACH / LD,
        screen=screen,
        stop_events=EARTH_STOPS,
        nthreads=N_THREADS,
    )
    branch = perigee.branch_dv(perilune.branch_dv()[perilune.kept]) * VSTAR
    sense = np.full(len(perilune.radius), np.nan)
    ok = np.isfinite(perilune.radius)
    if ok.any():
        sense[ok] = passageSense(perilune.periapsis[ok])
    return {
        "settings": settings,
        "perilune": perilune,
        "perigee": perigee,
        "branch_dv": branch,
        "home": perigee.kept.copy(),
        "sense": sense,
    }


def runSearches(nodes, verbose=True):
    """Run the SEARCHES in order until one gets home; returns the list of results (the last one is used)."""
    results = []
    for settings in SEARCHES:
        res = search(nodes, settings)
        results.append(res)
        if verbose:
            pl, pg = res["perilune"], res["perigee"]
            print(
                f"[{settings['name']}] {pl.n_burns:,} departure burns -> {int(np.isfinite(pl.radius).sum()):,} first "
                f"perilunes, {int(pl.kept.sum()):,} at {H_PERILUNE[0] / 1e3:.0f}-{H_PERILUNE[1] / 1e3:.0f} km; "
                f"{pg.n_burns:,} flyby burns -> {len(pg.radius):,} pass the screen -> "
                f"{int(np.isfinite(pg.radius).sum()):,} perigees -> {int(res['home'].sum()):,} home"
            )
        if res["home"].any():
            break
    return results


def selectCandidate(res):
    """
    Select the lowest-delta-V branch that gets home (ties to the lowest perigee), with its states and dense arcs

    Returns
    -------
    cand : dict
        "i1", "i2" (level indices), "node" (index into the departure nodes), "x_nrho" (departure state before the
        burn), "x_dep" (after), "x_peri" (perilune before the flyby burn), "x_flyby" (after), "x_perigee", "dv_dep",
        "dv_flyby", "total" (m/s), "h_perilune", "h_perigee" (m), "arc1", "arc2" (dense)
    """
    pl, pg = res["perilune"], res["perigee"]
    home = np.nonzero(res["home"])[0]
    total = np.round(res["branch_dv"][home], 6)
    i2 = int(home[np.lexsort((pg.radius[home], total))[0]])
    i1 = int(pl.kept_indices()[pg.parent[i2]])
    x_dep, x_peri = pl.start[i1], pl.periapsis[i1]
    x_flyby, x_perigee = pg.start[i2], pg.periapsis[i2]
    x_nrho = x_dep.copy()
    x_nrho[3:6] -= pl.dv[i1]
    return {
        "i1": i1,
        "i2": i2,
        "node": int(pl.parent[i1]),
        "x_nrho": x_nrho,
        "x_dep": x_dep,
        "x_peri": x_peri,
        "x_flyby": x_flyby,
        "x_perigee": x_perigee,
        "dv_dep": float(np.linalg.norm(pl.dv[i1]) * VSTAR),
        "dv_flyby": float(np.linalg.norm(pg.dv[i2]) * VSTAR),
        "total": float(res["branch_dv"][i2]),
        "h_perilune": float(pl.radius[i1] * LD - R_MOON),
        "h_perigee": float(pg.radius[i2] * LD - R_EARTH),
        "arc1": np.array(INTEG.integrate_dense(x_dep, x_peri[6], 800)),
        "arc2": np.array(INTEG.integrate_dense(x_flyby, x_perigee[6], 800)),
    }


def polish(cand, nsegs=200):
    """
    Re-solve the second leg from the candidate's perilune state to the entry interface with the least flyby delta-V

    The first leg (departure burn and perilune state) is kept: only the flyby burn and the entry epoch change, so the
    design stays the one the maps found. The perigee of a kept arc can be up to H_PERIGEE_MAX above the Earth; this
    brings it down to the entry interface altitude and flight path angle.

    Returns
    -------
    pol : dict
        "arc1", "arc2" (arc2 ends at entry interface), "x_nrho", "dv_dep", "dv_flyby", "total" (m/s), "converged"
    """
    x_peri = cand["x_peri"]
    earth = EM.physical_state_function("P1")
    ph = EM.phase("LGL5", list(cand["arc2"]), nsegs)
    ph.setAdaptiveMesh(True)
    ph.setMeshTol(1.0e-9)
    ph.setMaxMeshIters(8)
    ph.addBoundaryValue("Front", [0, 1, 2, 6], list(x_peri[[0, 1, 2, 6]]))
    ph.addStateObjective("Front", (Args(3) - x_peri[3:6]).norm(), [3, 4, 5])
    ph.addEqualCon("Back", radiusCon(R_ENTRY / LD).eval(earth.head3()), range(0, 7))
    ph.addEqualCon("Back", flightPathAngleCon(FPA_ENTRY).eval(earth), range(0, 7))
    t_end = cand["arc2"][-1][6]
    ph.addLUVarBound("Back", 6, t_end - 3.0 * DAY_ND, t_end + 3.0 * DAY_ND, 1.0)
    ph.optimizer.set_EContol(1.0e-10)
    ph.optimizer.set_KKTtol(1.0e-8)
    ph.optimizer.PrintLevel = 3
    ph.PrintMeshInfo = False
    flag = ph.solve_optimize()
    arc2 = np.array(ph.returnTraj())
    dv_flyby = float(np.linalg.norm(arc2[0][3:6] - x_peri[3:6]) * VSTAR)
    return {
        "arc1": cand["arc1"],
        "arc2": arc2,
        "x_nrho": cand["x_nrho"],
        "dv_dep": cand["dv_dep"],
        "dv_flyby": dv_flyby,
        "total": cand["dv_dep"] + dv_flyby,
        "converged": flag == ast.Solvers.ConvergenceFlags.CONVERGED,
    }
