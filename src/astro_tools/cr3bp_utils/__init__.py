"""
cr3bp_utils

Functions that take an ASSET ode object and return ASSET building blocks or run computations.

Modules
-------
events               : integrator events (axis crossings, apses, P1/P2 distance)
constraints          : position and distance constraints, and model-agnostic boundary conditions (radius, apsis,
                       flight path angle, distance to a moving body, inclination)
objectives           : delta-v, mass, power, and momentum objectives
control_laws         : low-thrust control laws
stm                  : state transition matrix computation and analysis (monodromy stability, Broucke stability)
lyapunov             : planar Lyapunov orbits (linear guess, corrector, family continuation, energy targeting)
continuation         : families of symmetric periodic orbits (pseudo-arclength continuation, bifurcation location,
                       branch switching)
manifolds            : stable/unstable manifolds of periodic orbits, ManifoldBranch
propagation          : accurate event states for any ODE (plane crossings, apses, radius crossings), and states
                       of a periodic orbit at osculating true anomalies
multiple_shooting    : multiple shooting corrector for any ODE (e.g. a periodic orbit carried into an ephemeris
                       model over many revolutions)
stationkeeping       : station-keeping building blocks (minimum-norm targeted maneuvers for many states at once,
                       finite difference Jacobian, Gates execution errors)
gravity_assist       : multiple shooting through a gravity-assist sequence in an ephemeris model (periapsis nodes,
                       powered flybys, PSIOPT solve and delta-V optimization, seeds from patched conics)
maneuver_maps        : impulsive burn fans and periapsis maps (maneuver trees with a pre-integration screen),
                       patched-conic flyby perigee estimate
connections          : heteroclinic/homoclinic connections from intersecting manifold cuts on a section, and the
                       full connection trajectories
ftle                 : finite-time Lyapunov exponents
solve_periodic_orbit : periodic orbit solver (solvePeriodic, optionally at a fixed period)
"""
