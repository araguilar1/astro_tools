# Copilot Instructions

## Overview

Astrodynamics library for the Circular Restricted Three-Body Problem (CR3BP) and related orbital mechanics models. Author: Abram Aguilar.

## Project structure

The code is an installable package, `astro_tools`, in a src layout:

```text
pyproject.toml              # Package metadata, dependencies, setuptools config
ruff.toml                   # Ruff lint and format configuration

src/astro_tools/
  __init__.py               # __version__ only (must not import submodules)
  astro.py                  # scipy-only core: CelestialObject class, CR3BP ODEs, Lagrange points, Jacobi constant,
                            # differential correctors (solveLyapunov, solveHalo), continuation methods
  two_body.py               # numpy-only Keplerian tools (keplerPropagate, lambert, lambertGrid, timeToRadius,
                            # circularVelocityJ2, insertionDeltaV, vInfinityVectors, bPlane, flyby geometry)
  interplanetary.py         # numpy-only approximatePlanetState (JPL elements), porkchopGrid, poweredFlyby
  frames.py                 # numpy-only CR3BP rotating <-> inertial and CR3BP <-> ephemeris frame transformations,
                            # cr3bpToCr3bp (patched three-body), apsisState, mirrorTrajectory
  models/                   # ASSET ODE models
    cr3bp.py                # CR3BP ODE (CR3BPFrame, CR3BP classes; CR3BP.from_gm)
    bcr4bp.py               # Bicircular Restricted 4-Body Problem (Sun perturbation)
    cr3bp_lt.py             # CR3BP with low-thrust (mass + control variables)
    cr3bp_st.py             # CR3BP with Sundman Transform (regularization near P2)
    eppr_st.py              # Ephemeris Pulsating Rotating frame with Sundman Transform
    eppr.py                 # EPPR in the time domain (state [r, v, t]): CR3BP seeding, physical states and
                            # impulses, exact mapping to body-centered inertial states
    lvlh_cr3bp.py           # Local Vertical Local Horizontal frame for RPO
    ephemeris.py            # DE440 N-body ODE (EphemerisNBody) with consistent indirect terms; from_spice,
                            # from_ephemeris (spiceypy or ANISE source, TabulatedFrame),
                            # unit/epoch conversions, body states, CR3BP <-> ephemeris trajectory mapping
                            # (model centered on either primary), rotating_axes_positions
  cr3bp_utils/              # ASSET building blocks and computations
    stm.py                  # State Transition Matrix computation (serial & parallel), monodromyStability,
                            # brouckeStability, brouckeTest, brouckeLine, brouckeParabola
    lyapunov.py             # Planar Lyapunov orbits: linear guess, corrector, continuation, Jacobi targeting
    continuation.py         # Symmetric periodic orbit families: correctSymmetric, familyMember, familyTangent,
                            # continueFamily (pseudo-arclength), refineFamily (bifurcations, folds, resonances)
    manifolds.py            # Stable/unstable manifolds along periodic orbits (ManifoldBranch)
    propagation.py          # Accurate event states for any ODE: plane crossings, apses, radius crossings,
                            # solveApsisRadius (one-parameter shooting to an apsis radius)
    multiple_shooting.py    # multipleShooting (minimum-norm Newton, free epochs, any ODE), periodicOrbitNodes,
                            # shootingDefects, shootingTrajectory
    stationkeeping.py       # minimumNormManeuvers (many states at once, shared Jacobian), finiteDifferenceJacobian,
                            # gatesExecutionError
    gravity_assist.py       # FlybyChain (periapsis-to-periapsis multiple shooting in an ephemeris model, ASSET
                            # VectorFunction defects), solveFlybyChain (PSIOPT, epoch trust region), seeds, plane pins
    maneuver_maps.py        # Maneuver trees: burnFan, periapsisMap (first periapsis, radius window, screen hook),
                            # ManeuverMap, trueAnomalyNodes, osculatingTrueAnomaly, flybyPerigeeEstimate
    connections.py          # Heteroclinic connections: cut intersections + Newton refinement (findConnections),
                            # connectionTrajectory
    events.py               # ASSET integrator event functions (axis crossings, distance triggers)
    solve_periodic_orbit.py # Generic periodic orbit solver using ASSET phase optimization (optional fixed period)
    constraints.py          # ASSET constraints (position matching, keep-out zones, and model-agnostic radius,
                            # apsis, flight path angle, moving-body, and inclination boundary conditions)
    objectives.py           # ASSET objective functions (delta-V minimization, low-thrust optimal)
    control_laws.py         # VNB-frame thrust direction control laws
    ftle.py                 # Finite-Time Lyapunov Exponent computation
  utils/
    general.py              # Unit conversions, constants (EARTH_MOON_CR3BP_*), KDTree proximity search,
                            # distanceToPolyline,
                            # osculating elements, JPL 3-Body API client (Jpl3BodyData)
    plotting.py             # Plotly trajectory/Poincare plotting, savers, the shared figure style, brouckeDiagram,
                            # porkchopContours, writeLinkedHtml (click a map point to show its trajectory)
    pickle_io.py            # Pickle serialization (writeDataToPkl / readDataFromPkl)
    asset.py                # highAccuracyIntegrator (DOPRI87, any ODE), Jet parallel job wrappers
    spice.py                # SPICE kernel download/loading (never on import), TDB Julian dates, ephemeris states,
                            # bodyPole, synodicAngle, epochOfSynodicAngle
    report.py               # printStage, tableToMarkdown (shared by the example drivers)
    ephemerides.py          # SpiceEphemeris, AniseEphemeris (same interface), naifId, readGmKernel
  data/
    periodicLagrangeOrbits.csv  # Package data, read via importlib.resources

examples/
  solve_nrho_cr3bp.py      # NRHO solver example
  lunar_free_return/        # Free return: patched conics -> CR3BP -> DE440 ephemeris (run.py driver)
  heteroclinic_lyapunov/    # L1 -> L2 Lyapunov heteroclinic connection, Earth-Moon CR3BP (run.py driver)
  ballistic_lunar_transfer/ # Low-energy transfer to the Moon using the Sun: patched CR3BPs -> BCR4BP -> DE440
  nrho_stationkeeping/      # 9:2 NRHO: CR3BP -> DE440 baseline by multiple shooting -> orbit maintenance Monte Carlo
  halo_families/            # L1/L2 Lyapunov -> halo bifurcations -> NRHOs; stability index and Broucke diagram
  jupiter_gravity_assist/   # Earth-Mars-Earth-Jupiter: patched conics -> DE440 full ephemeris; spiceypy and ANISE
  nrho_earth_return/        # 9:2 NRHO -> Earth: CR3BP maneuver maps -> EPPR -> J2000 ephemeris (two impulses)
  data/Orbits/              # Pickle output from the NRHO example
  data/kernels/             # SPICE kernels downloaded on demand (gitignored)
```

## Dependencies

Python: numpy, scipy, pandas, plotly, requests, spiceypy, asset_asrl. The example scripts also use prettytable, and the ANISE flavor of `jupiter_gravity_assist` uses anise (the `anise` extra).

`pyproject.toml` uses setuptools with `packages.find` under `src/`, so new subpackages with an `__init__.py` are picked up automatically. Non-Python files must be listed in `[tool.setuptools.package-data]`. The version is single-sourced from `astro_tools.__version__`. prettytable is in the `examples` extra and ruff is in the `dev` extra.

The `asset_asrl` package is required by everything in `models/` and `cr3bp_utils/`, by `utils/asset.py`, and by `utils/general.py`. The core `astro_tools.astro` (scipy) and `two_body`, `frames` (numpy) do NOT depend on ASSET.

## Running code

Install into any conda or virtual environment from the repository root:

```bash
pip install -e ".[examples,dev]"
```

There is no test suite or CI/CD. Lint and format with ruff (configured in `ruff.toml`: line length 120, rule sets `A, D, F, E, I, SIM`, numpy docstring convention):

```bash
ruff check .
ruff format .
```

Examples import the installed package, so they run from any directory. The NRHO example writes to `examples/data/Orbits/`:

```bash
python examples/solve_nrho_cr3bp.py
python examples/lunar_free_return/run.py   # downloads ~33 MB of NAIF kernels on the first run
python examples/heteroclinic_lyapunov/run.py
python examples/ballistic_lunar_transfer/run.py   # ~2.5 min
python examples/nrho_stationkeeping/run.py   # ~5 min
python examples/halo_families/run.py   # ~20 s
python examples/jupiter_gravity_assist/run.py   # 3.5-5.5 min, spiceypy and ANISE flavors (pip install -e ".[anise]")
python examples/nrho_earth_return/run.py   # ~80 s; NRHO -> Earth: CR3BP maneuver maps -> EPPR -> J2000
```

Examples are built on the package: an example keeps only its mission-specific design (constants, problem assembly, studies, figures), and anything reusable goes into the package and is imported. Check the package before writing a helper in an example.

ASSET pitfalls: `asset_asrl.Astro.propagate_cartesian` is wrong for hyperbolas and highly eccentric ellipses, so use `two_body.keplerPropagate` instead. ASSET's `NBody` model leaves fictitious accelerations from bodies it does not include, so use `models.ephemeris.EphemerisNBody` instead. ASSET integrator event states are interpolated: positions are accurate but velocities are not (Jacobi constant errors up to ~1e-6), so re-integrate to the event time (the `cr3bp_utils.propagation` functions do this). When only event states are needed, use `integrate_parallel` with events rather than `integrate_dense_parallel`, which stores every step. With Earth J2, measure departure delta-V from `two_body.circularVelocityJ2`, not the Keplerian circular speed.

Import with absolute package paths (e.g., `from astro_tools.models.cr3bp import CR3BP`). Inside the package, relative imports are fine (e.g., `cr3bp_utils/manifolds.py` uses `from ..utils.general import M_TO_KM`). Do not modify `sys.path` in examples. Read package data with `importlib.resources.files("astro_tools")`.

## Naming conventions

- Classes: `UpperCamelCase` (CelestialObject, CR3BPFrame, Jpl3BodyData)
- Class methods: `lower_case_with_underscores` (equatorial_radius, orbit_semi_major_axis)
- Standalone functions: `camelCase` (characteristicQuantities, lagrangePoints, solveHalo)
- Module-level constants: `UPPER_SNAKE_CASE` (EARTH_MOON_CR3BP_MU, M_TO_KM)
- Modules and packages: lowercase `snake_case` (models/cr3bp_st.py); class names keep their existing casing (CR3BP_ST)
- Plotting: all plotting uses Plotly (`plotly.graph_objects`, `plotly.subplots.make_subplots`); never matplotlib. Save figures with `utils.plotting.savePlotlyFig` (HTML; PNG/SVG need the optional `kaleido` package)
- ASSET alias convention at top of files: `vf = ast.VectorFunctions`, `oc = ast.OptimalControl`, `Args = vf.Arguments`

## Key domain concepts

All dynamics use **non-dimensional** coordinates. The CR3BP state vector is `[x, y, z, vx, vy, vz]` (6 elements). ASSET-format states append time as element 7: `[x, y, z, vx, vy, vz, t]`.

- **mu (mass ratio)**: mu = m2 / (m1 + m2), always between 0 and 0.5
- **lstar**: characteristic length (distance between primaries, km)
- **tstar**: characteristic time (seconds), derived as sqrt(lstar^3 / (G * m_star))
- **vstar**: characteristic velocity = lstar / tstar
- **P1**: primary body at [-mu, 0, 0]; **P2**: secondary body at [1-mu, 0, 0]
- **L1-L5**: Lagrange equilibrium points computed by each Frame class
- **STM**: 6x6 State Transition Matrix; when appended to state gives a 42-element vector
- **Jacobi constant**: energy-like integral of motion; computed by `jacobi()` in `astro_tools.astro`
- **Sundman Transform (ST)**: time regularization that scales integration variable by distance to P2

## Docstring style

NumPy-style docstrings with Parameters/Returns sections. Each file starts with a module-level docstring listing all functions and classes, and each subpackage `__init__.py` lists its modules. Follow this pattern when adding new code.

## Common patterns

**Creating a CR3BP system:**

```python
from astro_tools.astro import CelestialObject, characteristicQuantities
from astro_tools.models.cr3bp import CR3BP

earth = CelestialObject("Earth")
moon = CelestialObject("Moon")
cq = characteristicQuantities(earth, moon)
ode = CR3BP(cq["mu"], cq["lstar"], cq["tstar"])
```

**ASSET ODE class pattern** (`models/` subpackage): each model defines a Frame class with equations of motion, then an ODE class that inherits from both `ODEBase` and the Frame class. The `__init__` calls `oc.ODEArguments(n_states, n_controls)`, builds a VectorFunction, and passes it to `ODEBase.__init__`.

**Differential correction**: `solveLyapunov` and `solveHalo` in `astro_tools.astro` use scipy's `solve_ivp` with STM propagation. The ASSET-based `solvePeriodic` in `astro_tools.cr3bp_utils.solve_periodic_orbit` uses ASSET's phase optimization.
