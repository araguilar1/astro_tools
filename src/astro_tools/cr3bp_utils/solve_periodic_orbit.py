"""
solve_periodic_orbit.py

Solve a Periodic Orbit

Functions
---------
solvePeriodic : Solve Periodic Orbit (feasible solution)

"""

import numpy as np


def solvePeriodic(
    ig: np.array,
    tf: float,
    ode,
    print_level=0,
    fix_init=[0, 1, 2, 3, 6],
    fix_end=[1, 3, 5],
    period=None,
    init_values=None,
) -> list:
    """
    Solve a Periodic Orbit in the CR3BP assuming a perpendicular x-axis crossing

    Parameters
    ----------
    ig : np.array
        Initial Guess
    tf : float
        Time of Flight initial guess
    ode : asset_asrl.OptimalControl.ODEBase
        Generic ASSET ODE
    print_level : int
        phase optimizer print level (0=full, >2=None)
    fix_init : list
        Index of variables to fix at start of orbit, e.g., 0 = fix X position (to zero, or to init_values)
    fix_end : list
        Index of variables to fix to zero at the end of the orbit
    period : float, optional
        Fix the final time to this value (with the initial time fixed at 0 by including 6 in fix_init, it is the
        period), e.g. to pick the member of a family in a given resonance; free by default
    init_values : list, optional
        Values of the fix_init variables, in the same order (default all zero), e.g. to pick the member of a family
        with a given initial x

    Returns
    -------
    traj : list
        Solved Periodic Orbit
    """
    # define integrator
    integrator = ode.integrator("DOPRI87", 1e-4)

    # integrate initial guess
    steps = 10000
    traj_guess = integrator.integrate_dense(ig, tf, steps)

    # create phase
    phase = ode.phase("LGL5")
    phase.Threads = 8

    nseg = 500

    phase.setTraj(traj_guess, nseg)
    values = [0.0] * len(fix_init) if init_values is None else list(init_values)
    if len(values) != len(fix_init):
        raise ValueError("solvePeriodic: init_values needs one value per fix_init index")
    for idx, value in zip(fix_init, values, strict=True):
        phase.addBoundaryValue("Front", [idx], [float(value)])

    for idx in fix_end:
        phase.addBoundaryValue("Back", [idx], [0.0])
    if period is not None:
        phase.addBoundaryValue("Back", [6], [period])

    # solve
    tol = 1e-12
    phase.optimizer.set_EContol(tol)
    phase.optimizer.PrintLevel = print_level
    phase.optimize()

    # return solution
    traj = phase.returnTraj()
    cflag = phase.optimizer.get_ConvergenceFlag()

    return traj, cflag
