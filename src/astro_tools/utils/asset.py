"""
asset.py

Utilities built to easily interact with the ASSET Python Package

Functions
---------
highAccuracyIntegrator : DOPRI87 integrator of any ASSET ODE with tight tolerances
runJetJobConvergedOnly : run a jet job and only return converged solutions
runJetJobAllSolutions  : run a jet job and return all solutions regardless of convergence status
"""

import asset_asrl as ast

vf = ast.VectorFunctions
oc = ast.OptimalControl
solvers = ast.Solvers
Args = vf.Arguments
cflags = solvers.ConvergenceFlags
tmodes = oc.TranscriptionModes


def highAccuracyIntegrator(ode, tol=1.0e-13, step=1.0e-4):
    """
    DOPRI87 integrator with tight tolerances, for periodic orbit, manifold, and verification work

    Parameters
    ----------
    ode : asset_asrl.OptimalControl.ODEBase
        Any ASSET ODE
    tol : float
        Absolute and relative tolerance (default 1e-13)
    step : float
        Initial step size (non-dimensional, default 1e-4)

    Returns
    -------
    integrator : ASSET integrator
        Integrator with the event tolerance set below the step tolerance
    """
    integrator = ode.integrator("DOPRI87", step)
    integrator.setAbsTol(tol)
    integrator.setRelTol(tol)
    integrator.EventTol = 1.0e-14
    integrator.MaxEventIters = 50
    return integrator


def runJetJobConvergedOnly(ocps: list, ncores: int, printOutput: bool = True) -> list:
    """
    Run a Jet job and return converged solutions

    Parameters
    ----------
    ocps : list
        list of ASSET oc.OptimalControlProblem
    ncores : int
        number of CPU cores to utilize
    printOutput : bool
        print Jet output

    Returns
    -------
    converged_ocps : list
        ocps that successfully converged
    """
    ocps = solvers.Jet.map(ocps, ncores, printOutput)

    converged_ocps = []
    for ocp in ocps:
        if ocp.optimizer.get_ConvergenceFlag() == cflags.CONVERGED:
            converged_ocps.append(ocp)

    return converged_ocps


def runJetJobAllSolutions(ocps: list, ncores: int, printOutput: bool = True) -> list:
    """
    Run a Jet job and return all solutions regardless of convergence status

    Parameters
    ----------
    ocps : list
        list of ASSET oc.OptimalControlProblem
    ncores : int
        number of CPU cores to utilize
    printOutput : bool
        print Jet output

    Returns
    -------
    ocps : list
        list of ASSET oc.OptimalControlProblem
    """
    ocps = solvers.Jet.map(ocps, ncores, printOutput)

    return ocps
