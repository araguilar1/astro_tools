"""
baseline.py

The 9:2 NRHO in the CR3BP and its long-horizon ephemeris baseline.

1. CR3BP: the half orbit from apolune to perilune, with perpendicular x-z plane crossings at both ends and the half
   period fixed to the 9:2 synodic resonance (solvePeriodic), and its monodromy stability.
2. Ephemeris: a Moon-centered J2000 model with the Earth and Sun (EphemerisNBody), seeded with the CR3BP orbit
   repeated N_REV_BASELINE times and mapped through the instantaneous Earth-Moon frame (from_cr3bp with the Moon as
   the central body), then made continuous by multiple shooting (multipleShooting) with the first epoch fixed.
   Patch points sit at apolune and a third of a period either side: the CR3BP time maps to physical time at a fixed
   rate, so the seed reaches perilune hours early or late, and a patch point at perilune (moving at ~1.6 km/s) would
   start with a defect of tens of thousands of km.

The baseline's apolunes and perilunes form the station-keeping reference: maneuvers at the apolunes, targets (the
Earth-Moon rotating x-velocity) at the perilunes.

Functions
---------
solveCr3bp       : the CR3BP 9:2 NRHO, its apses, Jacobi constant, and stability
ephemerisModel   : the Moon-centered ephemeris model over the baseline window
seedNodes        : CR3BP patch points over many revolutions, mapped into the ephemeris model
correctBaseline  : multiple shooting of the seed
apses            : the baseline's apolune and perilune states (the station-keeping reference)
rotatingVx       : Earth-Moon rotating x-velocity (m/s) of model states
verify           : continuity of the corrected baseline re-integrated at 1e-12, and the ephemeris table error
uncontrolled     : deviation from the baseline at each perilune of an uncontrolled flight
"""

import numpy as np
from mission import (
    APOLUNE_GUESS_92,
    BODIES,
    DAY,
    EM,
    LD,
    MU_MOON,
    N_REV_BASELINE,
    NODES_PER_REV,
    PERIOD_92,
    R_MOON,
    TABLE_POINTS_PER_DAY,
    VSTAR_EM,
)

from astro_tools.astro import jacobi
from astro_tools.cr3bp_utils.multiple_shooting import (
    multipleShooting,
    periodicOrbitNodes,
    shootingDefects,
    shootingTrajectory,
)
from astro_tools.cr3bp_utils.propagation import propagateToApsis, radiusEvent
from astro_tools.cr3bp_utils.solve_periodic_orbit import solvePeriodic
from astro_tools.cr3bp_utils.stm import monodromyStability
from astro_tools.models.ephemeris import EphemerisNBody
from astro_tools.utils.asset import highAccuracyIntegrator
from astro_tools.utils.spice import getEphemerisState

MOON_CR3BP = np.array([1.0 - EM.mu, 0.0, 0.0])


def solveCr3bp():
    """
    Solve the 9:2 L2 southern NRHO in the Earth-Moon CR3BP

    Returns
    -------
    orbit : dict
        "apolune" (7-vector at t = 0), "perilune" (at half period), "period" (nd), "jacobi", "rp", "ra" (m, from the
        Moon), "stability" (monodromyStability), "closure" (largest state error after one period, nd), "converged",
        and "traj" (one period, dense)
    """
    half = 0.5 * PERIOD_92 / EM.tstar
    for _ in range(3):  # PSIOPT is multithreaded and, rarely, an identical solve fails to converge: retry
        traj, flag = solvePeriodic(APOLUNE_GUESS_92, half, EM, print_level=3, fix_init=[1, 3, 5, 6], period=half)
        if str(flag).endswith("CONVERGED"):
            break
    apolune = np.array(traj[0])
    integ = highAccuracyIntegrator(EM)
    perilune = np.array(integ.integrate(apolune, half))
    end, monodromy = integ.integrate_stm(apolune, 2.0 * half)
    return {
        "apolune": apolune,
        "perilune": perilune,
        "period": 2.0 * half,
        "jacobi": jacobi(apolune, EM.mu),
        "rp": np.linalg.norm(perilune[0:3] - MOON_CR3BP) * LD,
        "ra": np.linalg.norm(apolune[0:3] - MOON_CR3BP) * LD,
        "stability": monodromyStability(np.asarray(monodromy)[0:6, 0:6], 2.0 * half * EM.tstar / DAY),
        "closure": float(np.max(np.abs(np.asarray(end)[0:6] - apolune[0:6]))),
        "converged": str(flag).endswith("CONVERGED"),
        "traj": np.array(integ.integrate_dense(apolune, 2.0 * half, 2000)),
    }


def ephemerisModel(jd0):
    """Moon-centered J2000 EphemerisNBody (Earth and Sun point masses) covering the baseline with 10 days of margin."""
    days = N_REV_BASELINE * PERIOD_92 / DAY
    n = int(TABLE_POINTS_PER_DAY * (days + 20.0))
    return EphemerisNBody.from_spice("MOON", MU_MOON, LD, jd0 - 10.0, jd0 + days + 10.0, bodies=BODIES, n_bodies=n)


def seedNodes(ode, orbit, jd0):
    """NODES_PER_REV patch points per revolution of the CR3BP orbit (apolune at jd0), mapped into the model."""
    integ = highAccuracyIntegrator(EM)
    cr3bp = periodicOrbitNodes(integ, orbit["apolune"], orbit["period"], N_REV_BASELINE, NODES_PER_REV)
    return ode.from_cr3bp(cr3bp, EM.mu, EM.tstar, jd0, primary="EARTH", secondary="MOON")


def correctBaseline(ode, seed):
    """Multiple shooting of the seed (first epoch fixed), with the 1e-13 integrator the station keeping also uses."""
    return multipleShooting(highAccuracyIntegrator(ode, step=1.0e-6), seed, tol=1.0e-11, max_iter=20)


def apses(ode, nodes):
    """
    Find the baseline's apolunes and perilunes from the patch points (apolune j after node 3j - 1, perilune j after
    node 3j + 1, for NODES_PER_REV = 3)

    Returns
    -------
    reference : dict
        "apolune" (n_rev - 1, 7) for revolutions 1 to n_rev - 1, "perilune" (n_rev, 7) for revolutions 0 to n_rev - 1,
        "vx" (n_rev,) perilune rotating x-velocity (m/s), "rp", "ra" (m), and "period" (n_rev - 1,) apolune to
        apolune times (s)
    """
    integ = highAccuracyIntegrator(ode, step=1.0e-6)
    span = PERIOD_92 / ode.tstar
    n_rev = (len(nodes) - 1) // NODES_PER_REV
    apo = propagateToApsis(ode, integ, [nodes[3 * j - 1] for j in range(1, n_rev)], span, periapsis=False)
    peri = propagateToApsis(ode, integ, [nodes[3 * j + 1] for j in range(n_rev)], span, periapsis=True)
    apo, peri = np.array(apo), np.array(peri)
    return {
        "apolune": apo,
        "perilune": peri,
        "vx": rotatingVx(ode, peri),
        "rp": np.linalg.norm(peri[:, 0:3], axis=1) * ode.lstar,
        "ra": np.linalg.norm(apo[:, 0:3], axis=1) * ode.lstar,
        "period": np.diff(apo[:, 6]) * ode.tstar,
    }


def rotatingVx(ode, states):
    """Earth-Moon rotating (pulsating frame) x-velocity in m/s of Moon-centered model states, shape (n, 7)."""
    return ode.to_cr3bp(states, EM.mu, secondary="MOON", primary="EARTH")[:, 3] * VSTAR_EM


def verify(ode, nodes):
    """
    Continuity of the corrected baseline re-integrated at 1e-12 and the error of the model's ephemeris tables

    The baseline is corrected at 1e-13, so the defects at 1e-12 measure how much it depends on the integration.

    Returns
    -------
    check : dict
        "pos" (m) and "vel" (m/s) largest defects at 1e-12, "table" (m) largest table error of each perturbing body
        against SPICE over the baseline, and "min_alt" (m) lowest altitude above the Moon along the baseline
    """
    defects = shootingDefects(highAccuracyIntegrator(ode, tol=1.0e-12, step=1.0e-6), nodes)
    t = np.linspace(nodes[0][6], nodes[-1][6], 3000)
    table = {}
    for body in BODIES:
        f = ode.body_state_function(body)
        tab = np.array([np.asarray(f.compute(np.array([ti]))).ravel()[0:3] for ti in t]) * ode.lstar
        spice = np.atleast_2d(getEphemerisState(body, ode.jd(t), "MOON", ode.Frame.SpiceFrame))[:, 0:3]
        table[body] = float(np.max(np.linalg.norm(tab - spice, axis=1)))
    dense = shootingTrajectory(highAccuracyIntegrator(ode, step=1.0e-6), nodes, 120)
    return {
        "pos": float(np.max(np.abs(defects[:, 0:3]))) * ode.lstar,
        "vel": float(np.max(np.abs(defects[:, 3:6]))) * ode.vstar,
        "table": table,
        "min_alt": float(np.min(np.linalg.norm(dense[:, 0:3], axis=1))) * ode.lstar - R_MOON,
        "dense": dense,
    }


def uncontrolled(ode, start, reference):
    """
    Deviation from the baseline at each later reference perilune epoch of flights with no maneuvers

    Parameters
    ----------
    ode : EphemerisNBody
        Model
    start : array_like, shape (k, 7)
        Initial states (same epoch)
    reference : dict
        Output of apses

    Returns
    -------
    deviation : np.ndarray, shape (k, n)
        Position deviation (m) at the n reference perilunes after the start epoch (nan after an impact or escape)
    """
    integ = highAccuracyIntegrator(ode, step=1.0e-6)
    peri = reference["perilune"]
    later = peri[peri[:, 6] > start[0][6]]
    stops = [(radiusEvent(R_MOON / ode.lstar), 0, 1), (radiusEvent(2.0), 0, 1)]  # impact, or 2 LD from the Moon
    out = np.full((len(start), len(later)), np.nan)
    for i, x0 in enumerate(start):
        results = integ.integrate_parallel([np.asarray(x0)] * len(later), list(later[:, 6]), stops, 8)
        xs = np.array([np.asarray(x) for x, _ in results])
        ok = np.isclose(xs[:, 6], later[:, 6], rtol=0.0, atol=1.0e-9)  # stopped early: impact or escape
        out[i, ok] = np.linalg.norm(xs[ok, 0:3] - later[ok, 0:3], axis=1) * ode.lstar
    return out
