# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Python astrodynamics library for the Circular Restricted Three-Body Problem (CR3BP) and its extensions (BCR4BP, low-thrust, Sundman-transformed, ephemeris, LVLH). Most of it is built on the ASSET optimal control library (`asset_asrl`).

It is an installable package, `astro_tools`, in a src layout. The Julia port (`Astro.jl`) and the Dash GUI have been removed. `.github/copilot-instructions.md` holds parallel guidance for Copilot, so keep it consistent with this file when conventions change.

## Commands

There are no tests and no CI. Linting and formatting use ruff, configured in `ruff.toml`: line length 120, rule sets `A, D, F, E, I, SIM`, and the numpy docstring convention.

```bash
pip install -e ".[examples,dev]"       # editable install, plus prettytable and ruff
ruff check .            # lint
ruff check . --fix      # lint with autofix
ruff format .           # format
python examples/solve_nrho_cr3bp.py   # works from any CWD; writes to examples/data/Orbits/
python examples/lunar_free_return/run.py   # ~40 s; downloads NAIF kernels on first run; writes examples/output/lunar_free_return/
python examples/heteroclinic_lyapunov/run.py   # writes examples/output/heteroclinic_lyapunov/
```

The NRHO example validates the solved NRHOs by printing the computed Jacobi constant and period next to published values. Use it as the end-to-end smoke test for `models/cr3bp.py` and `solvePeriodic`.

The lunar free return example (`examples/lunar_free_return/`: `mission.py` constants, one module per fidelity level, `plots.py`, `run.py` driver) exercises `two_body`, `frames`, `models/ephemeris.py` (`EphemerisNBody.from_spice`, `from_cr3bp`), the boundary-condition builders in `cr3bp_utils/constraints.py`, and `utils/spice.py`. It prints a verification table (each solution integrated outward from perilune). Altitude and flight path angle errors should be at the mm and 1e-8 deg level. The modules import each other as top-level names (`import mission`), which works because Python puts the script's directory on `sys.path`.

The heteroclinic example (`examples/heteroclinic_lyapunov/`: `system.py` constants and design choices, `design.py` steps, `plots.py`, `run.py` driver) exercises `cr3bp_utils/lyapunov.py`, `stm.monodromyStability`, `ManifoldBranch`, and `cr3bp_utils/connections.py` (`findConnections`, `connectionTrajectory`). At C = 3.14 it should find two L1 -> L2 connections (A and B) with refined patch mismatches of a few 1e-6 km and ~1e-7 m/s (the Newton noise floor, so the last digit can change with round-off), total times of flight near 25.5-25.7 d, and a step-off study whose patch point moves by only centimeters between 50 km and 1 km.

## Packaging

- All code lives in `src/astro_tools/`. Top-level modules: `astro`, `two_body`, `frames`. Subpackages: `models/` (ASSET ODEs), `cr3bp_utils/` (ASSET building blocks), `utils/` (`general`, `plotting`, `pickle_io`, `asset`, `spice`), and `data/` (package data).
- `pyproject.toml` uses setuptools with `packages.find` under `src/`, so new subpackages are picked up automatically if they have an `__init__.py`. Non-Python files must be listed in `[tool.setuptools.package-data]`. Read package data with `importlib.resources.files("astro_tools")`, not paths relative to the repo.
- The version is single-sourced from `astro_tools.__version__` (`dynamic = ["version"]`).
- prettytable (`examples` extra) and ruff (`dev` extra) are optional dependencies.
- Import with absolute package paths (`from astro_tools.models.cr3bp import CR3BP`). Inside the package, relative imports are fine (`cr3bp_utils/manifolds.py` uses `from ..utils.general import M_TO_KM`). Examples import the installed package and must not modify `sys.path`.
- `astro_tools/__init__.py` holds only `__version__` and must not import submodules, so `import astro_tools` and `astro_tools.astro` work without loading ASSET.

## Architecture

There are two parallel stacks:

1. **`astro_tools.astro` (scipy only, no ASSET).** It defines `CelestialObject` (body data), `characteristicQuantities(P1, P2)` (returns a dict with `mu`, `lstar`, `tstar`, ...), the scipy-format ODEs `cr3bpOde` and `cr3bpOdeStm` (6-state, and 42-state with the flattened STM), `jacobi`, `lagrangePoints`, dim/non-dim conversion, and the differential correctors and continuation routines (`solveLyapunov`, `solveHalo`, `*Continuation`). The correctors integrate with `solve_ivp` and stop on an x-axis crossing event.
2. **ASSET stack (`models/` + `cr3bp_utils/`).** Each file in `models/` defines a Frame class (holds `mu`, `lstar`, `tstar`, `vstar`, computes `P1`/`P2`/`L1`–`L5`) and an ODE class that inherits from `ODEBase` and the Frame. Its `__init__` builds a VectorFunction from `oc.ODEArguments(n_states, n_controls)` and passes it to `ODEBase.__init__`. `cr3bp_utils/` holds functions that take an ASSET `ode` object and return ASSET building blocks (events, constraints, objectives, control laws) or run computations (`solvePeriodic` via phase optimization, `computeStm`/`computeStmParallel`, manifolds and FTLE built on the STM helpers, `monodromyStability`). `constraints.py` also has model-agnostic boundary conditions that work in the CR3BP and in `EphemerisNBody`: `radiusCon`, `apseCon`, `flightPathAngleCon` (`rotating=True` for the CR3BP inertial angle), `bodyRadiusCon`/`bodyApseCon` (moving bodies, via `EphemerisNBody.body_state_function`), and `inclinationCon`. `lyapunov.py` solves planar Lyapunov orbits (event-based single shooting, family continuation, `lyapunovAtJacobi`). `manifolds.py` also has `ManifoldBranch` (one manifold branch parameterized by orbit phase; the eigenvector is mapped with the STM so the branch side stays consistent; `section_cut` gives a cut from evenly spaced phases) and `propagateToPlane` (accurate parallel plane crossings). `connections.py` intersects manifold cuts (`polylineIntersections`), Newton-refines them (`refineConnection`, or both at once with `findConnections`), and builds the full trajectory (`connectionTrajectory`).

`two_body.py` (numpy only) holds Keplerian tools: universal-variable `keplerPropagate`, elements, radius crossings (`trueAnomalyAtRadius`, `timeToRadius`), `circularVelocityJ2`, `vInfinityVectors`, flyby turn angle, `bPlane`, `sphereOfInfluence`, and `hohmannTransfer`. `frames.py` (numpy only, vectorized) transforms CR3BP rotating states to the idealized inertial frame, and to and from a dimensional ephemeris frame through the instantaneous, pulsating Earth-Moon frame (`cr3bpToEphemeris`, `ephemerisToCr3bp`), and mirrors trajectories under the CR3BP symmetry (`mirrorTrajectory`). With `times = 0`, `cr3bpRotatingToInertial` gives a state's primary-relative position and inertial velocity in the rotating axes. `models/ephemeris.py` (`EphemerisNBody`) is a central-body-centered N-body ODE built on ASSET's `NBodyFrame` tables. `EphemerisNBody.from_spice` builds frame and ODE in one call (SI units), and the ODE converts units and epochs (`jd`, `nd_time`, `to_si`), gives body states (`body_state` from SPICE, `body_state_function` as an ASSET function of time for constraints), and maps whole trajectories from and to the CR3BP (`from_cr3bp` seeds ephemeris corrections, `to_cr3bp`; both need a model centered on the CR3BP's P1).

`utils/general.py` imports ASSET (constants, `cartesian_to_classic_true`) and holds unit constants (`EARTH_MOON_CR3BP_*`, `M_TO_KM`), KDTree proximity search, `distanceToPolyline` (point-to-curve distance in any dimension, e.g. phase-space distance to a periodic orbit), and the JPL three-body periodic orbit API client (`queryJpl3BodyApi`, `Jpl3BodyData`). `utils/plotting.py` holds the shared Plotly helpers. `utils/pickle_io.py` is pickle I/O. `utils/asset.py` has `highAccuracyIntegrator` (DOPRI87 at 1e-13 for any ASSET ODE; use it in new code. Older functions such as `stm.computeStm`, `manifolds.getManifolds*`, and `ftle` configure their own integrators with other tolerances, so switching them changes their numerics) and wraps ASSET Jet jobs. `utils/spice.py` downloads and loads NAIF kernels (never on import), converts epochs, and gives body poles (`bodyPole`). Epochs are TDB Julian dates, consistent with ASSET's `NBodyFrame`.

### ASSET pitfalls (verified)

- `asset_asrl.Astro.propagate_cartesian` (0.5.1 and 0.5.2) is wrong for hyperbolas and intermittently wrong for highly eccentric ellipses such as translunar transfers. Use `two_body.keplerPropagate`.
- ASSET's `AstroModels.NBody` adds the central body's full ephemeris acceleration as the indirect term. Any body without a matching direct term then acts as a fictitious uniform acceleration: Earth + Moon alone diverges, and Earth + Moon + Sun is off by ~6-14 km over 3-6 days. Use `models.ephemeris.EphemerisNBody`, which pairs each direct term with its own indirect term.
- With Earth J2 on, a "circular" parking orbit is not Keplerian. Measure departure delta-V from the local J2 circular speed (`two_body.circularVelocityJ2`), not `sqrt(mu / r)`.
- ASSET integrator event states (`integrate_dense(..., events)`) are interpolated. Positions are accurate to ~1e-12, but velocities are not (Jacobi constant errors up to ~1e-6). Re-integrate to the event time before using the state; `cr3bp_utils.manifolds.propagateToPlane` does this.

### State conventions

- Everything is non-dimensional. P1 is at `[-mu, 0, 0]` and P2 at `[1-mu, 0, 0]`.
- scipy stack: the state is `[x, y, z, vx, vy, vz]`, or 42 elements with the 6×6 STM appended.
- ASSET stack: the state is `[x, y, z, vx, vy, vz, t]`, with time at index 6. Trajectories are lists of these vectors, so `traj[-1][-1]` is the final time. `solvePeriodic`'s `fix_init`/`fix_end` index into this 7-vector, so index 6 is time.
- Sundman-transformed models (`CR3BP_ST`, `EPPR_ST`) change the independent variable. Many `cr3bp_utils/events.py` functions take an `st_flag` to account for this.

## Conventions

- Examples are built on the package. An example keeps only what is specific to its mission or design (constants, design choices, problem assembly, studies, and figures). Anything reusable (dynamics, frame and unit conversions, constraints, orbit and manifold tools, plotting helpers) goes into the package, and the example imports it. Before writing a helper in an example, check whether the package already has it.
- Classes use `UpperCamelCase`. Standalone functions use `camelCase` (`solveHalo`, `computeStmParallel`). Class methods use `snake_case`. Module constants use `UPPER_SNAKE_CASE`. ASSET-derived frame methods keep ASSET's own naming (e.g. `CalcPoints`).
- ASSET aliases at the top of a module: `import asset_asrl as ast`, then `vf = ast.VectorFunctions`, `oc = ast.OptimalControl`, `Args = vf.Arguments`. Some modules import the submodules directly instead.
- Each module starts with a docstring listing its classes and functions, and each subpackage `__init__.py` lists its modules. Update those lists when adding or removing something. Function docstrings use the NumPy style.
- Module and package names are lowercase `snake_case` (`models/cr3bp_st.py`). Class names keep their existing casing (`CR3BP_ST`).
- All plotting is done in Plotly (`plotly.graph_objects`, `plotly.subplots.make_subplots`), in the package and the examples. Never use matplotlib, which is not a dependency. Plot functions return a `go.Figure` or draw into one passed in. Save with `utils.plotting.savePlotlyFig`, or `saveHtmlAndPng` (HTML always, plus PNG when the optional `kaleido` package is installed). Reuse helpers from `utils/plotting.py`: the examples share its figure style (`PALETTE`, `styleFigure`, `drawBody`, `labelPoint`, `lineTrace`, `lagrangePointMarker`, `withAlpha`, `equalAxes`, ...). `astro.plotZvc` draws into a subplot and takes `origin`/`scale` for primary-centered dimensional axes. Keep one categorical color per entity across a set of figures.
