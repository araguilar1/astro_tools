"""
eppr_stage.py

Stage 2: the ephemeris pulsating-rotating (EPPR) model.

The EPPR frame is the instantaneous, pulsating Earth-Moon rotating frame of DE440 (the Earth and the Moon stay at
[-mu, 0, 0] and [1 - mu, 0, 0]), with the Sun and planets as perturbing bodies, so the polished CR3BP solution is an
initial guess as it stands: only its time is shifted to the departure epoch (DEPARTURE_UTC). The departure point is
the CR3BP NRHO state placed in the EPPR frame at that epoch (not a corrected ephemeris NRHO: nrho_stationkeeping
builds one), held fixed. The two-impulse problem (transfer.py) is solved directly for the least total delta-V
(solve_optimize): the CR3BP guess already meets every boundary condition but the entry altitude, which the frame's
pulsation moves by a few hundred km.

Functions
---------
buildModel : the EPPR model over the transfer window
solve      : seed with the polished CR3BP solution and solve the two-impulse return
"""

from mission import BODIES, DAY, EM, LD, MU_EARTH, MU_MOON, TABLE_MARGIN_DAYS
from transfer import solveTransfer, summarize

from astro_tools.models.eppr import EPPR


def buildModel(jd_dep, tof_days):
    """EPPR (Earth-Moon frame from DE440, BODIES perturbing) covering the transfer with TABLE_MARGIN_DAYS of margin."""
    before, after = TABLE_MARGIN_DAYS
    return EPPR.from_spice("EARTH", MU_EARTH, "MOON", MU_MOON, LD, jd_dep - before, jd_dep + tof_days + after, BODIES)


def solve(pol, jd_dep, verbose=False):
    """
    Seed the EPPR with the polished CR3BP solution (time shifted so the departure is at jd_dep) and solve

    Returns
    -------
    res : dict
        "ode", "traj1", "traj2", "x_nrho" (model units), "guess" (summary of the seed), "converged", plus the
        summarize fields of the solution
    """
    t0 = pol["x_nrho"][6]
    tof = (pol["arc2"][-1][6] - t0) * EM.tstar / DAY
    ep = buildModel(jd_dep, tof)

    def seed(traj):
        x = traj.copy()
        x[..., 6] -= t0
        return ep.from_cr3bp(x, jd_dep, tstar=EM.tstar)

    g1, g2, x_nrho = seed(pol["arc1"]), seed(pol["arc2"]), seed(pol["x_nrho"])
    moon, earth, scale = ep.physical_state_function("P2"), ep.physical_state_function("P1"), ep.impulse_scale_function()
    guess = summarize(ep, g1, g2, x_nrho, moon, earth, scale)
    t1, t2, ok = solveTransfer(ep, g1, g2, x_nrho, moon, earth, scale, mode="solve_optimize", verbose=verbose)
    return {
        "ode": ep,
        "traj1": t1,
        "traj2": t2,
        "x_nrho": x_nrho,
        "guess": guess,
        "converged": ok,
        **summarize(ep, t1, t2, x_nrho, moon, earth, scale),
    }
