"""
orbit_maintenance.py

Monte Carlo simulation of x-axis crossing control (XACC) orbit maintenance along the ephemeris baseline.

At each baseline apolune epoch, for every trial at once:

1. A momentum wheel desaturation perturbs the true state.
2. The navigation estimate is the true state plus a navigation error.
3. A maneuver is targeted from the estimate (minimumNormManeuvers): the minimum-norm delta-V that brings the Earth-Moon
   rotating x-velocity at the perilune TARGET_REVS + 0.5 revolutions downstream within VX_TOL of the baseline's
   value. The search starts with no maneuver, so a trial already within tolerance gets none. The Jacobian is
   computed once per apolune about the baseline state (finiteDifferenceJacobian) and shared by all trials. A trial
   whose targeter fails is retried with a shorter horizon.
4. Maneuvers below DV_MIN are waived; the rest are executed with execution errors (gatesExecutionError).
5. The true state is propagated through the next perilune (three desaturations around it, at fixed offsets from the
   baseline perilune epoch) to the next apolune epoch, recording the perilune passage time and position.

The truth model is the baseline's own model, so with no errors the spacecraft stays on the baseline and every
maneuver is waived (a consistency check of the whole chain).

Functions
---------
simulate : run one scenario of the Monte Carlo
"""

import numpy as np
from baseline import rotatingVx
from mission import DAY, DESAT_PERILUNE_HOURS, DV_MIN, N_REV_SK, TARGET_REVS, VX_TOL, sigmas

from astro_tools.cr3bp_utils.propagation import propagateToApsis
from astro_tools.cr3bp_utils.stationkeeping import (
    finiteDifferenceJacobian,
    gatesExecutionError,
    minimumNormManeuvers,
)
from astro_tools.utils.asset import highAccuracyIntegrator

SEARCH_DAYS = 1.5  # the target perilune is searched from this long before the baseline perilune epoch
FD_STEP = 1.0e-3  # finite difference step of the targeting Jacobian (m/s)


class Targeter:
    """
    Perilune rotating x-velocity of states after a maneuver, for many states in one parallel propagation

    Parameters
    ----------
    ode : EphemerisNBody
        Model
    reference : dict
        Output of baseline.apses
    """

    def __init__(self, ode, reference):
        self.ode = ode
        self.ref = reference
        self.integ = highAccuracyIntegrator(ode, step=1.0e-6)

    def perilunes(self, states, target):
        """States at the first perilune after SEARCH_DAYS before baseline perilune target (one per state)."""
        t_search = self.ref["perilune"][target, 6] - SEARCH_DAYS * DAY / self.ode.tstar
        near = self.integ.integrate_parallel([np.asarray(s) for s in states], [t_search] * len(states), 8)
        span = 2.0 * SEARCH_DAYS * DAY / self.ode.tstar
        return propagateToApsis(self.ode, self.integ, [np.asarray(x) for x in near], span, periapsis=True)

    def residual(self, states, dv, target):
        """Vx error (m/s) at baseline perilune target of each state after a maneuver dv (m/s); nan if not found."""
        start = np.array(states, dtype=float)
        start[:, 3:6] += np.asarray(dv) / self.ode.vstar
        hits = self.perilunes(start, target)
        out = np.full((len(start), 1), np.nan)
        found = [k for k, h in enumerate(hits) if h is not None]
        if found:
            out[found, 0] = rotatingVx(self.ode, np.array([hits[k] for k in found])) - self.ref["vx"][target]
        return out


def _randomVectors(rng, n, sigma):
    """N random 3-vectors with independent per-axis Gaussian components (zero if sigma is 0)."""
    return rng.normal(0.0, sigma, (n, 3)) if sigma > 0.0 else np.zeros((n, 3))


def simulate(ode, reference, scenario, n_trials, rng, verbose=True):
    """
    Run one station-keeping scenario

    Parameters
    ----------
    ode : EphemerisNBody
        Model (truth and targeting)
    reference : dict
        Output of baseline.apses
    scenario : str
        Key of mission.SCENARIOS
    n_trials : int
        Number of Monte Carlo trials
    rng : numpy.random.Generator
        Random number generator
    verbose : bool
        Print progress every 8 maneuver opportunities

    Returns
    -------
    result : dict
        Per trial and opportunity arrays (n_trials, N_REV_SK): "dv_cmd" (m/s, targeted magnitude), "dv" (m/s,
        executed magnitude, 0 if waived), "executed" (bool), "horizon" (revolutions targeted), "converged"; per
        trial and perilune: "tp_drift" (h, true minus baseline perilune passage time) and "dr_peri" (m, position
        deviation at perilune); "initial" (n_trials, 7) true states at the first apolune; "t" (days from the first
        opportunity to each opportunity), "duration_days", "annual" (m/s per year per trial), and "sigmas"
    """
    sig = sigmas(scenario)
    tg = Targeter(ode, reference)
    apo, peri = reference["apolune"], reference["perilune"]
    vstar, tstar = ode.vstar, ode.tstar
    shape = (n_trials, N_REV_SK)
    out = {k: np.zeros(shape) for k in ("dv_cmd", "dv", "horizon", "tp_drift", "dr_peri")}
    out["executed"] = np.zeros(shape, dtype=bool)
    out["converged"] = np.zeros(shape, dtype=bool)

    # apolune j (index j - 1 in reference["apolune"]) is followed by perilune j
    truth = np.tile(apo[0], (n_trials, 1))
    truth[:, 0:3] += _randomVectors(rng, n_trials, sig["nav_r"]) / ode.lstar  # initial orbit determination error
    truth[:, 3:6] += _randomVectors(rng, n_trials, sig["nav_v"]) / vstar
    out["initial"] = truth.copy()
    for k in range(N_REV_SK):
        j = k + 1  # revolution number of this apolune
        truth[:, 3:6] += _randomVectors(rng, n_trials, sig["desat"]) / vstar
        est = truth.copy()
        est[:, 0:3] += _randomVectors(rng, n_trials, sig["nav_r"]) / ode.lstar
        est[:, 3:6] += _randomVectors(rng, n_trials, sig["nav_v"]) / vstar

        dv = np.zeros((n_trials, 3))
        todo = np.arange(n_trials)
        for horizon in range(TARGET_REVS, -1, -1):
            target = j + horizon
            base = apo[j - 1]
            jac = finiteDifferenceJacobian(lambda d, t=target, b=base: tg.residual([b] * len(d), d, t), 3, FD_STEP)
            res = minimumNormManeuvers(lambda i, d, t=target: tg.residual(est[todo[i]], d, t), len(todo), jac, VX_TOL)
            dv[todo] = res["dv"]
            out["horizon"][todo, k] = horizon + 0.5
            out["converged"][todo[res["converged"]], k] = True
            todo = todo[~res["converged"]]
            if todo.size == 0:
                break
        dv[todo] = 0.0  # no horizon converged: skip this opportunity

        mag = np.linalg.norm(dv, axis=1)
        burn = mag >= DV_MIN
        executed = np.zeros_like(dv)
        executed[burn] = gatesExecutionError(dv[burn], rng, sig["exec_prop"], sig["exec_fixed"], sig["exec_point"])
        truth[:, 3:6] += executed / vstar
        out["dv_cmd"][:, k] = mag
        out["dv"][:, k] = np.linalg.norm(executed, axis=1)
        out["executed"][:, k] = burn

        # through perilune j: record its passage, then desaturations around the baseline perilune epoch
        hit = np.array(propagateToApsis(ode, tg.integ, list(truth), 1.5 * (peri[j, 6] - apo[j - 1, 6]), periapsis=True))
        out["tp_drift"][:, k] = (hit[:, 6] - peri[j, 6]) * tstar / 3600.0
        out["dr_peri"][:, k] = np.linalg.norm(hit[:, 0:3] - peri[j, 0:3], axis=1) * ode.lstar
        for hours in DESAT_PERILUNE_HOURS:
            t_d = peri[j, 6] + hours * 3600.0 / tstar
            truth = np.array(tg.integ.integrate_parallel(list(truth), [t_d] * n_trials, 8))
            truth[:, 3:6] += _randomVectors(rng, n_trials, sig["desat"]) / vstar
        if k + 1 < N_REV_SK:
            truth = np.array(tg.integ.integrate_parallel(list(truth), [apo[j, 6]] * n_trials, 8))
        if verbose and (k % 8 == 7 or k == N_REV_SK - 1):
            print(
                f"[{scenario}] opportunity {k + 1}/{N_REV_SK}: mean cumulative delta-V "
                f"{np.mean(np.sum(out['dv'][:, : k + 1], axis=1)) * 100:.1f} cm/s, burns executed "
                f"{np.mean(np.sum(out['executed'][:, : k + 1], axis=1)):.1f}, max |perilune time drift| "
                f"{np.max(np.abs(out['tp_drift'][:, k])):.2f} h"
            )
    duration = (apo[N_REV_SK, 6] - apo[0, 6]) * tstar / DAY  # apolune 1 to apolune N_REV_SK + 1
    out["t"] = (apo[0:N_REV_SK, 6] - apo[0, 6]) * tstar / DAY
    out["annual"] = np.sum(out["dv"], axis=1) * 365.25 / duration
    out["duration_days"] = duration
    out["sigmas"] = sig
    return out
