# Astro Tools

Astrodynamics library for the Circular Restricted Three-Body Problem (CR3BP) and related orbital mechanics models.

**Author:** Abram Aguilar

## Overview

The **Circular Restricted Three-Body Problem (CR3BP)** is a classical problem in celestial mechanics that models the motion of a massless particle (spacecraft) under the gravitational influence of two primary bodies (e.g., Earth and Moon). This formulation assumes the two primaries orbit their common barycenter in circular orbits, and the spacecraft's mass is negligible such that it doesn't affect the primaries' motion.

Astro Tools provides a comprehensive suite of numerical methods and models for:
- **Cislunar space trajectory design** (Earth-Moon system dynamics)
- **Orbital mechanics research** (periodic orbits, manifolds, stability analysis)
- **Optimal control problems** (low-thrust trajectory optimization)
- **Multi-body dynamics** (CR3BP extensions including solar perturbations)

The library is written in Python and integrates with the ASSET optimal control library.

## Key Features

- **CR3BP Dynamics and Lagrange Points**: Compute equations of motion in the rotating reference frame, find L1-L5 equilibrium points, and analyze their stability properties

- **Multiple Orbital Mechanics Models**:
  - **BCR4BP** (Bicircular Restricted 4-Body Problem): Includes solar perturbations on cislunar dynamics
  - **CR3BP_LT** (Low-Thrust CR3BP): Extended state with mass and control variables for electric propulsion
  - **CR3BP_ST** (Sundman Transform): Time regularization for trajectories near the secondary body
  - **EPPR_ST** (Ephemeris Pulsating Rotating with Sundman Transform): High-fidelity ephemeris-based dynamics
  - **LVLH_CR3BP** (Local Vertical Local Horizontal): Rendezvous and proximity operations frame

- **Periodic Orbit Solving and Differential Correction**: Algorithms to find and refine periodic orbits (Lyapunov, Halo, NRHO families) using State Transition Matrix-based corrections

- **State Transition Matrix (STM) Computation**: Serial and parallel computation of linearized dynamics for sensitivity analysis and targeting

- **Stable/Unstable Manifold Analysis**: Compute invariant manifolds along periodic orbits for designing low-energy transfers and understanding transport dynamics

- **Optimal Control Integration**: Seamless integration with the ASSET (Astrodynamics Software and Science Enabling Toolkit) library for trajectory optimization problems

- **Finite-Time Lyapunov Exponent (FTLE) Analysis**: Identify Lagrangian Coherent Structures (LCS) that govern transport in phase space

- **3D Trajectory Visualization**: Plotly-based interactive 3D plotting for visualizing orbits, manifolds, and phase space structures

- **Poincaré Section Plotting**: Generate Poincaré maps to analyze orbit families and bifurcations

- **Continuation Methods**: Trace families of periodic orbits as system parameters vary

## Quick Start

### Creating a CR3BP System

```python
from astro_tools.astro import CelestialObject, characteristicQuantities
from astro_tools.models.cr3bp import CR3BP

# Define the two primary bodies
earth = CelestialObject("Earth")
moon = CelestialObject("Moon")

# Compute characteristic quantities (mu, lstar, tstar, vstar)
cq = characteristicQuantities(earth, moon)

# Create the CR3BP equations of motion
ode = CR3BP(cq["mu"], cq["lstar"], cq["tstar"])
```

### Computing Lagrange Points

```python
from astro_tools.astro import lagrangePoints

# Compute all five Lagrange points (L1-L5)
L_points = lagrangePoints(ode.mu)  # Returns positions in rotating frame

print(f"L1 position: {L_points[0]}")
print(f"L2 position: {L_points[1]}")
```

For a complete working example, see `examples/solve_nrho_cr3bp.py`, which solves the 9:2 and 4:1 L2 Southern Near Rectilinear Halo Orbits.

## Project Structure

```
pyproject.toml              # Package metadata, dependencies, setuptools config
ruff.toml                   # Ruff lint and format configuration

src/astro_tools/
  __init__.py               # __version__ (does not import submodules)
  astro.py                  # scipy-only core: CelestialObject, CR3BP ODEs, Lagrange points, Jacobi constant,
                            #   differential correctors (solveLyapunov, solveHalo), continuation methods
  two_body.py               # numpy-only Keplerian tools: universal-variable propagation, Lambert (Izzo,
                            #   multi-revolution, and a vectorized grid version), radius crossings, J2 circular
                            #   speed, v-infinity vectors, flyby turn angle, B-plane, sphere of influence,
                            #   Hohmann transfer, orbit insertion delta-V
  interplanetary.py         # numpy-only interplanetary tools: JPL approximate planetary ephemeris, porkchop
                            #   grids, powered flybys
  frames.py                 # numpy-only CR3BP rotating <-> inertial, and CR3BP <-> ephemeris (instantaneous
                            #   Earth-Moon frame) transformations, CR3BP <-> CR3BP (patched three-body),
                            #   apsis states, CR3BP mirror symmetry

  models/                   # ASSET ODE models
    cr3bp.py                # CR3BP ODE (CR3BPFrame, CR3BP classes; CR3BP.from_gm)
    bcr4bp.py               # Bicircular Restricted 4-Body Problem (Sun perturbation)
    cr3bp_lt.py             # CR3BP with low-thrust (mass + control variables)
    cr3bp_st.py             # CR3BP with Sundman Transform (regularization near P2)
    eppr_st.py              # Ephemeris Pulsating Rotating frame with Sundman Transform
    eppr.py                 # Ephemeris Pulsating Rotating model in the time domain: CR3BP seeding, physical
                            #   states and impulses, exact mapping to body-centered inertial states
    lvlh_cr3bp.py           # Local Vertical Local Horizontal frame for RPO
    ephemeris.py            # DE440 N-body ODE (EphemerisNBody) with consistent indirect terms, built from SPICE
                            #   or from any ephemeris source (spiceypy or ANISE); unit/epoch conversions,
                            #   CR3BP <-> ephemeris trajectory mapping (Earth- or Moon-centered), rotating views

  cr3bp_utils/              # ASSET building blocks and computations
    stm.py                  # State Transition Matrix computation (serial & parallel), monodromy stability,
                            #   Broucke stability (alpha, beta, bifurcation tests and boundary lines)
    lyapunov.py             # Planar Lyapunov orbits: linear guess, corrector, continuation, Jacobi targeting
    continuation.py         # Families of symmetric periodic orbits: pseudo-arclength continuation, bifurcation
                            #   location, branch switching (Lyapunov, halo, ... in any ODE)
    manifolds.py            # Stable/unstable manifolds along periodic orbits (ManifoldBranch)
    propagation.py          # Accurate event states for any ODE (plane crossings, apses, radius crossings),
                            #   one-parameter shooting to an apsis radius, osculating true anomaly nodes
    multiple_shooting.py    # Multiple shooting corrector for any ODE (minimum-norm Newton, free epochs), seeded
                            #   with patch points along many revolutions of a periodic orbit
    stationkeeping.py       # Station-keeping building blocks: minimum-norm targeted maneuvers for many states,
                            #   finite difference Jacobian, Gates execution errors
    gravity_assist.py       # Multiple shooting through a gravity-assist sequence in an ephemeris model:
                            #   periapsis nodes, powered flybys, PSIOPT solve and delta-V optimization with a
                            #   trust region on the epochs, seeds from patched conics
    maneuver_maps.py        # Maneuver trees: burn fans, periapsis maps (first periapsis in a radius window,
                            #   screen hook), flyby perigee estimate
    connections.py          # Heteroclinic connections: manifold cut intersections + Newton refinement,
                            #   full connection trajectories
    events.py               # ASSET integrator event functions (axis crossings, distance triggers)
    solve_periodic_orbit.py # Generic periodic orbit solver using ASSET phase optimization (optional fixed period)
    constraints.py          # ASSET equality/inequality constraints (position matching, keep-out zones) and
                            #   model-agnostic boundary conditions (radius, apsis, flight path angle,
                            #   distance to a moving body, inclination)
    objectives.py           # ASSET objective functions (delta-V minimization, low-thrust optimal)
    control_laws.py         # VNB-frame thrust direction control laws
    ftle.py                 # Finite-Time Lyapunov Exponent computation

  utils/
    general.py              # Unit conversions, constants (EARTH_MOON_CR3BP_*), KDTree proximity search,
                            #   point-to-curve distance (distanceToPolyline),
                            #   osculating elements, JPL 3-Body API client (Jpl3BodyData)
    plotting.py             # Plotly trajectory/Poincare plotting, savers, the shared figure style, the
                            #   Broucke stability diagram background, porkchop contours, and linked map HTML
                            #   (click a map point to show its trajectory)
    pickle_io.py            # Pickle serialization (writeDataToPkl / readDataFromPkl)
    asset.py                # High-accuracy DOPRI87 integrator for any ODE, Jet parallel job wrappers
    spice.py                # SPICE kernel download/loading, TDB Julian dates, ephemeris states, body poles,
                            #   synodic angles (e.g. the Sun in the Earth-Moon frame)
    report.py               # Console stage banners and Markdown tables for scripts and examples
    ephemerides.py          # Interchangeable ephemeris sources (spiceypy or ANISE), NAIF IDs, GM kernel parsing

  data/
    periodicLagrangeOrbits.csv  # Packaged periodic orbit table (read by astro.periodicOrbitDf)

examples/
  solve_nrho_cr3bp.py      # NRHO solver example
  lunar_free_return/        # Lunar free return: patched conics -> CR3BP -> DE440 ephemeris (run.py)
  heteroclinic_lyapunov/    # L1 -> L2 Lyapunov heteroclinic connection in the Earth-Moon CR3BP (run.py)
  ballistic_lunar_transfer/ # Ballistic lunar transfer: patched CR3BPs -> BCR4BP -> DE440 ephemeris (run.py)
  nrho_stationkeeping/      # 9:2 NRHO in DE440 by multiple shooting, plus a year of orbit maintenance (run.py)
  halo_families/            # L1/L2 Lyapunov -> halo bifurcations -> NRHOs, Broucke stability diagram (run.py)
  jupiter_gravity_assist/   # Earth-Mars-Earth-Jupiter: patched conics -> DE440 full ephemeris, spiceypy and ANISE
  nrho_earth_return/        # 9:2 NRHO -> Earth: CR3BP maneuver maps -> EPPR -> J2000 ephemeris (run.py)
  data/Orbits/              # Pickle output from the NRHO example
  data/kernels/             # SPICE kernels, downloaded on first use (gitignored)
  output/                   # Example figures (gitignored)
```

Import paths mirror this layout, for example `from astro_tools.cr3bp_utils.stm import computeStm` or
`from astro_tools.utils.general import EARTH_MOON_CR3BP_DAY`.

## Installation and Dependencies

### Installing

Install the package into any conda or virtual environment with pip. Activate the environment, then run from the
repository root:

```bash
pip install -e .                    # editable install: source edits take effect without reinstalling
pip install -e ".[examples,dev]"    # also install prettytable (examples) and ruff (dev)
pip install -e ".[anise]"           # also install ANISE (the second ephemeris flavor of jupiter_gravity_assist)
```

Drop `-e` for a regular (non-editable) install. Once installed, `import astro_tools` works from any directory.

### Python Dependencies

pip installs these automatically from `pyproject.toml`:

- **Core scientific computing:** numpy, scipy, pandas, plotly, requests, spiceypy (SPICE ephemerides)
- **Optimal control (required for `models/`, `cr3bp_utils/`, `utils/general.py`, `utils/asset.py`):** asset_asrl
- **Optional extras:** `examples` (prettytable), `dev` (ruff), `anise` (ANISE ephemeris source)

**Note:** The module `astro_tools.astro` does NOT depend on ASSET and uses scipy directly for integration and
root-finding.

### Linting and Formatting

Code is linted and formatted with [ruff](https://docs.astral.sh/ruff/), configured in `ruff.toml`:

```bash
ruff check .
ruff format .
```

## Key Technical Concepts

### Non-dimensional Coordinates

All dynamics in this library use **non-dimensional coordinates** to improve numerical stability and enable dimensionless analysis across different three-body systems.

**State Vector Formats:**
- Standard CR3BP: `[x, y, z, vx, vy, vz]` (6 elements)
- ASSET format: `[x, y, z, vx, vy, vz, t]` (7 elements, with time appended)
- STM-augmented: `[x, y, z, vx, vy, vz, φ₁₁, φ₁₂, ..., φ₆₆]` (42 elements)

### Mass Ratio (μ)

The **mass ratio** μ defines the three-body system:

```
μ = m₂ / (m₁ + m₂)
```

where:
- m₁ = mass of the primary body (larger mass)
- m₂ = mass of the secondary body (smaller mass)

For the Earth-Moon system: μ ≈ 0.01215

### Characteristic Quantities

Characteristic quantities provide the scaling factors between dimensional and non-dimensional coordinates:

- **lstar** (characteristic length): Distance between the two primaries, measured in kilometers. For Earth-Moon, lstar = 384,400 km.

- **tstar** (characteristic time): Computed as:
  ```
  tstar = √(lstar³ / (G · mstar))
  ```
  where G is the gravitational constant and mstar = m₁ + m₂. Measured in seconds.

- **vstar** (characteristic velocity):
  ```
  vstar = lstar / tstar
  ```
  Measured in km/s.

These allow conversion between systems:
- **Non-dimensional → Dimensional**: multiply by characteristic quantity
- **Dimensional → Non-dimensional**: divide by characteristic quantity

### Primaries and Reference Frame

The CR3BP uses a **rotating reference frame** centered at the barycenter of the two primary bodies:

- **P1** (primary body): Located at `[-μ, 0, 0]`
- **P2** (secondary body): Located at `[1-μ, 0, 0]`

**Frame properties:**
- Origin at the system barycenter
- x-axis connects P1 and P2 (through both primaries)
- z-axis is perpendicular to the orbital plane (angular momentum direction)
- y-axis completes the right-handed coordinate system
- Frame rotates with angular velocity ω = 1 (non-dimensional)

### Lagrange Points (L1-L5)

The **Lagrange points** (also called libration points) are five equilibrium positions in the rotating frame where the gravitational forces of the two primaries and the centrifugal force balance exactly.

**Collinear Points (L1, L2, L3):**
- **L1**: Between P1 and P2, approximately 326,000 km from Earth (for Earth-Moon system)
- **L2**: Beyond P2, approximately 449,000 km from Earth
- **L3**: Beyond P1, on the opposite side from P2
- All collinear points are **unstable** (saddle × center × center dynamics)

**Triangular Points (L4, L5):**
- **L4**: Forms an equilateral triangle with P1 and P2 (leading the secondary body by 60°)
- **L5**: Forms an equilateral triangle with P1 and P2 (trailing the secondary body by 60°)
- These points are **stable** for sufficiently small mass ratios (μ < μcrit ≈ 0.0385)
- For Earth-Moon (μ ≈ 0.01215), L4 and L5 are linearly stable

**Applications:**
- Gateway lunar outpost is planned for a Near Rectilinear Halo Orbit (NRHO) around L2
- James Webb Space Telescope orbits L2 of the Sun-Earth system
- Trojan asteroids reside near L4 and L5 of the Sun-Jupiter system

### State Transition Matrix (STM)

The **State Transition Matrix** Φ(t, t₀) is a 6×6 matrix that describes how small perturbations in initial conditions evolve over time in the linearized dynamics:

```
δx(t) = Φ(t, t₀) · δx(t₀)
```

where δx is a small perturbation in the state vector.

**Properties:**
- Computed by integrating the variational equations alongside the trajectory
- Initial condition: Φ(t₀, t₀) = I₆ (6×6 identity matrix)
- When appended to the state vector, creates a 42-element augmented state: `[x, y, z, vx, vy, vz, φ₁₁, φ₁₂, ..., φ₆₆]`

**Applications:**
- **Differential correction**: Computing Newton-Raphson updates to find periodic orbits
- **Targeting**: Designing maneuvers to reach specific target states
- **Stability analysis**: Eigenvalues of Φ(T, 0) determine orbit stability
- **Manifold computation**: Eigenvectors define stable/unstable directions

### Jacobi Constant

The **Jacobi constant** C is an energy-like integral of motion in the CR3BP. It remains constant along any trajectory and is defined as:

```
C = -2(v² - U(x, y, z))
```

where:
- v² = vx² + vy² + vz² (velocity magnitude squared)
- U is the effective potential (pseudopotential):
  ```
  U = (x² + y²)/2 + (1-μ)/r₁ + μ/r₂ + μ(1-μ)/2
  ```
- r₁ = distance to P1
- r₂ = distance to P2

**Physical interpretation:**
- Lower C → higher energy (spacecraft can access more regions)
- Higher C → lower energy (more restricted motion)
- Zero-velocity curves define **forbidden regions** where motion is not possible
- Periodic orbits have constant C values

**Applications:**
- Quick check for numerical integration accuracy (C should remain constant)
- Classifying orbit families
- Understanding reachable regions of space

### Differential Correction

**Differential correction** is an iterative Newton-Raphson algorithm used to find periodic orbits with high precision. The method leverages the State Transition Matrix to compute how changes in initial conditions affect the periodicity constraints.

**Basic algorithm for symmetric periodic orbits:**
1. Start with an initial guess x₀ that is approximately periodic
2. Propagate x₀ with STM for half-period T/2 to reach x(T/2)
3. For symmetric orbits crossing x-z plane, enforce: y(T/2) = 0, vx(T/2) = 0, vz(T/2) = 0
4. Use STM to compute corrections: Δx₀ = -[∂f/∂x₀]⁻¹ · f(x₀)
5. Update: x₀ ← x₀ + Δx₀
6. Repeat until convergence (|f(x₀)| < tolerance)

**Implementations in this library:**
- `solveLyapunov(x0, T, mu)` in `src/astro_tools/astro.py`: Scipy-based solver for planar Lyapunov orbits
- `solveHalo(x0, T, mu)` in `src/astro_tools/astro.py`: Scipy-based solver for 3D Halo orbits
- `solvePeriodic(x0, T, ode, fix_init)` in `src/astro_tools/cr3bp_utils/solve_periodic_orbit.py`: ASSET-based general periodic orbit solver with flexible constraints

**Advantages:**
- Extremely fast convergence (quadratic near solution)
- Can refine approximate solutions to machine precision
- Enables tracing orbit families via continuation

### Sundman Transform (ST)

The **Sundman Transform** is a time regularization technique that addresses numerical difficulties when integrating trajectories that pass close to a primary body (especially P2).

**Concept:**
Replace physical time t with a fictitious time τ defined by:
```
dτ = dt / r
```
where r is the distance to P2.

**Effect:**
- Near P2 (small r): Physical time advances slowly relative to fictitious time
- Far from P2 (large r): Physical time advances quickly relative to fictitious time
- This "stretches out" the integration near close approaches, improving numerical stability

**Trade-offs:**
- **Advantage**: Prevents step size issues and improves accuracy near P2
- **Disadvantage**: Equations become more complex; additional state variable needed
- **Use case**: Essential for low-altitude lunar orbits or trajectories with close lunar flybys

**Implementation:** See `src/astro_tools/models/cr3bp_st.py` for the CR3BP formulation with Sundman Transform.

### Manifolds

**Invariant manifolds** are sets of trajectories that asymptotically approach (stable manifold) or depart from (unstable manifold) a periodic orbit.

**Mathematical definition:**
- **Stable manifold** Wˢ: All trajectories that approach the periodic orbit as t → +∞
- **Unstable manifold** Wᵘ: All trajectories that approach the periodic orbit as t → -∞

**Computation:**
1. Compute the **monodromy matrix** M = Φ(T, 0) for one complete orbit period T
2. Find eigenvalues λ and eigenvectors v of M
3. For unstable manifolds: Use eigenvectors corresponding to |λ| > 1
4. For stable manifolds: Use eigenvectors corresponding to |λ| < 1
5. Perturb initial conditions along eigenvector directions: x₀ ± ε·v
6. Propagate forward (unstable) or backward (stable) in time

**Applications:**
- **Low-energy transfers**: Design trajectories that "ride" manifolds between periodic orbits
- **Interplanetary transport**: Manifolds of L1/L2 orbits create "tubes" connecting Earth and Moon
- **Mission design**: Gateway station transfers, ballistic lunar transfers, asteroid tour missions
- **Chaos and transport**: Understanding how trajectories move between different regions of phase space

**Implementation:** See `src/astro_tools/cr3bp_utils/manifolds.py` for manifold computation along periodic orbits.

### Finite-Time Lyapunov Exponent (FTLE)

The **Finite-Time Lyapunov Exponent** measures the maximum rate of separation of initially nearby trajectories over a finite time interval T.

**Definition:**
```
FTLE(x₀, T) = (1/|T|) · ln(σmax(Φ(T, 0)))
```
where σmax is the largest singular value of the flow map Φ.

**Interpretation:**
- **High FTLE** (ridges in FTLE field): Indicates strong stretching → identifies Lagrangian Coherent Structures (LCS)
- **Low FTLE**: Indicates weak stretching → more predictable motion
- **LCS**: Act as "transport barriers" that organize phase space into distinct dynamical regions

**Applications:**
- **Mission planning**: Identify regions with sensitive dynamics that require precise navigation
- **Trajectory design**: Exploit or avoid transport barriers depending on mission objectives
- **Space situational awareness**: Predict long-term evolution of debris or natural objects
- **Scientific discovery**: Reveal hidden structure in complex dynamical systems

**Computation:**
1. Create a grid of initial conditions in phase space
2. For each initial condition, propagate forward (or backward) for time T with STM
3. Extract the flow map Φ(T, 0) and compute largest singular value
4. Apply FTLE formula
5. Visualize as a scalar field (color map or contour plot)

**Implementation:** See `src/astro_tools/cr3bp_utils/ftle.py` for FTLE computation utilities.

## Code Organization and Conventions

### Python Naming Conventions

- **Classes**: `UpperCamelCase`
  - Examples: `CelestialObject`, `CR3BPFrame`, `Jpl3BodyData`

- **Class methods**: `lower_case_with_underscores`
  - Examples: `equatorial_radius()`, `orbit_semi_major_axis()`

- **Standalone functions**: `camelCase`
  - Examples: `characteristicQuantities()`, `lagrangePoints()`, `solveHalo()`

- **Module-level constants**: `UPPER_SNAKE_CASE`
  - Examples: `EARTH_MOON_CR3BP_MU`, `M_TO_KM`, `EARTH_MOON_CR3BP_DAY`

- **ASSET alias convention** (top of files in `models/` and `cr3bp_utils/`):
  ```python
  import asset_asrl as ast

  vf = ast.VectorFunctions
  oc = ast.OptimalControl
  Args = vf.Arguments
  ```

### Docstring Style

- **NumPy-style docstrings** with `Parameters` and `Returns` sections
- Each file begins with a **module-level docstring** listing all functions and classes
- Follow this pattern when adding new code

**Example:**
```python
def solveHalo(ndx, t, mu=0.0121, direction=-1, max_iter=50):
    """
    Solve for a halo orbit using a differential corrector.

    Parameters
    ----------
    ndx : np.ndarray, shape (42,)
        Initial guess: non-dimensional state [x, y, z, vx, vy, vz] followed by the
        flattened 6x6 identity STM.
    t : float
        Initial guess for the half-period (time to the next x-z plane crossing).
    mu : float, optional
        CR3BP mass ratio (default is 0.0121).
    direction : int, optional
        Direction of the x-z plane crossing event passed to solve_ivp (default is -1).
    max_iter : int, optional
        Maximum number of corrector iterations (default is 50).

    Returns
    -------
    traj : np.ndarray, shape (42, n)
        States and STMs along one full period of the corrected orbit.
    period : float
        Period of the corrected orbit.

    Raises
    ------
    RuntimeError
        If the crossing event fires at the initial state (direction has the same sign as the initial y-velocity),
        or the corrector diverges (non-finite constraint norm) or does not converge within max_iter iterations.
    """
```

## Usage Examples

This library includes working example scripts that demonstrate key capabilities:

### Solving Near Rectilinear Halo Orbits (NRHOs)

`examples/solve_nrho_cr3bp.py` solves two Earth-Moon NRHOs (9:2 and 4:1 L2 Southern) using ASSET-based periodic orbit solver. Initial conditions are taken from Dr. Emily Zimovan-Spreen's PhD dissertation. The script:
1. Defines the Earth-Moon CR3BP system
2. Solves each orbit as the half orbit from apolune to perilune, with perpendicular x-z plane crossings at both ends
   and the apolune x fixed to the published value (a unique solution: an NRHO family is one-parameter)
3. Integrates the full orbit at high accuracy and checks that it closes after one period (~1e-10 or better)
4. Validates results against the published Jacobi constant and non-dimensional period (the periods in days differ by
   ~0.5% because the dissertation uses a different time unit)
5. Saves one period of each orbit to pickle files

### Lunar Free Return: From Patched Conics to Ephemeris

`examples/lunar_free_return/run.py` designs an Apollo-style circumlunar free return the way a trajectory designer
would, each fidelity level seeding the next. It departs a 185 km circular parking orbit with one impulsive tangential
TLI burn, flies behind the Moon at 250 km altitude, and returns to the entry interface (121.92 km) at a -6.5 deg flight
path angle with no further maneuvers.

1. **Patched conics** (`patched_conic.py`): planar Earth two-body + lunar sphere of influence, solved over the SOI
   arrival angle and TLI speed. It targets the prograde, near-symmetric figure-8 (the retrograde-return root also
   satisfies the entry angle but costs more).
2. **CR3BP** (`cr3bp_stage.py`): two-phase ASSET collocation (TLI to perilune, perilune to entry) with adaptive mesh.
3. **Ephemeris** (`ephemeris_stage.py`): DE440 Earth-centered J2000 model (`models.ephemeris.EphemerisNBody`), seeded by
   mapping the CR3BP solution through the instantaneous Earth-Moon frame, adding one effect at a time: Earth + Moon,
   + Sun, + Earth J2.
4. **Operational design**: + 28.5 deg parking orbit inclination (due-east launch from KSC), minimizing TLI delta-V.

Every converged solution is verified by integrating outward from perilune. The script also flies each lower-fidelity
TLI state uncorrected in the next model to show why the corrections are needed. It writes four figures and a
`summary.md` comparison table to `examples/output/lunar_free_return/` (interactive Plotly HTML, plus PNG if
`kaleido` is installed), and downloads ~33 MB of NAIF kernels
(`naif0012.tls`, `de440s.bsp`, `pck00011.tpc`) to `examples/data/kernels/` on the first run.

### Heteroclinic Connection Between L1 and L2 Lyapunov Orbits

`examples/heteroclinic_lyapunov/run.py` builds a zero-delta-V heteroclinic connection in the Earth-Moon CR3BP: a
trajectory that leaves an L1 planar Lyapunov orbit along its unstable manifold and arrives at an L2 Lyapunov orbit of
the same energy along its stable manifold, passing below the Moon.

1. **Lyapunov orbits** (`cr3bp_utils.lyapunov`): both families are continued from the linearized solution, and the
   members at C = 3.14 are found by secant iteration (both necks of the lunar region are open below C(L2) = 3.172).
2. **Manifolds** (`cr3bp_utils.manifolds.ManifoldBranch`): 50 km step-offs along the monodromy eigenvectors, mapped
   around each orbit with the STM and rescaled onto the energy surface, propagated to the section x = 1 - mu, y < 0.
3. **Poincare section**: on a common energy, a planar state on the section is fixed by (y, vy), so the intersections
   of the two closed manifold cuts are connections. Among the energies sampled (3.17 to 3.12), the first cuts start
   to intersect between C = 3.16 and 3.15.
4. **Refinement** (`cr3bp_utils.connections`): Newton iteration on the two step-off phases takes the patch from the
   grid-interpolated guess (~0.2 km, ~3 cm/s mismatch) to ~1e-6 km and ~1e-7 m/s. The mirror image under the CR3BP
   symmetry is the L2 -> L1 return, closing a heteroclinic cycle.
5. **Verification**: the patch state, integrated both ways, approaches each orbit at its monodromy e-folding rate,
   and a step-off study (50 km to 1 km) shows the patch point is independent of the step-off distance while the time
   of flight grows like ln(1/d) at the predicted rate.

It runs in well under a minute (plus PNG export time) and writes six figures and a `summary.md` to
`examples/output/heteroclinic_lyapunov/`.

### Ballistic Lunar Transfer: Using the Sun to Reach the Moon

`examples/ballistic_lunar_transfer/run.py` designs a low-energy transfer to the Moon. One tangential burn from a
185 km parking orbit sends the spacecraft about 1.37 million km out, where the Sun's tidal pull raises the perigee to
the Moon's distance over about three months. It arrives at a 100 km lunar periapsis with C3 = 0 relative to the Moon,
so lunar orbit insertion into a 100 km circular orbit costs 677 m/s instead of 817 m/s for the minimum-energy direct
transfer. That is about 82 m/s less in total (the TLI costs ~59 m/s more), for ~85 days of flight instead of ~5.

Every level solves the same problem by backward shooting from the lunar arrival (`shooting.py`): the arrival angle is
solved so that the first perigee is the parking orbit (`cr3bp_utils.propagation.solveApsisRadius`). The transfer is
too sensitive to correct a lower-fidelity design, so each level re-solves it from the previous level's design.

1. **Patched CR3BPs** (`patched_cr3bp.py`): the Earth-Moon CR3BP near the Moon and the Sun-Earth CR3BP beyond two lunar
   distances, switched by an exact change of frame (`frames.cr3bpToCr3bp`). A full scan over the Sun angle and the
   arrival angle maps the transfer families.
2. **BCR4BP** (`bcr4bp_stage.py`): the Sun, Earth, and Moon act everywhere (`models.bcr4bp.BCR4BP`).
3. **Ephemeris** (`ephemeris_stage.py`): DE440 Earth + Moon + Sun (`models.ephemeris.EphemerisNBody`), at the arrival
   epoch whose real Sun angle matches the BCR4BP design (`utils.spice.epochOfSynodicAngle`).
4. **Operational design**: a 28.5 deg parking orbit (due-east launch from KSC). The solar tide rotates the orbit plane
   by tens of degrees near apogee, so the natural parking orbit inclination is set by the season. The arrival month
   is chosen from the next year's, and the lunar arrival orbit is tilted to trim it exactly.

Apollo-style direct transfers to the same lunar orbit are solved the same way for comparison: a sweep of arrival
v-infinity down to the end of the direct family (bisected, at ~817 m/s), which is the minimum-energy direct transfer. Every solution is re-integrated at a tighter tolerance and checked for impacts, and each lower-fidelity
departure is flown uncorrected in the next model. It runs in about 2.5 minutes and writes four figures and a `summary.md`
to `examples/output/ballistic_lunar_transfer/`. It uses the NAIF kernels of the free return example.

### NRHO Station Keeping: Gateway's Orbit in the Ephemeris Model

`examples/nrho_stationkeeping/run.py` carries the 9:2 L2 southern NRHO (Gateway's orbit) from the CR3BP into the DE440
ephemeris model and keeps a spacecraft on it for a year.

1. **CR3BP** (`baseline.py`): the half orbit from apolune to perilune, with its period fixed to 2/9 of a synodic month
   (`solvePeriodic(..., period=...)`), and its monodromy stability (largest eigenvalue ~2.2 per revolution).
2. **Ephemeris baseline**: the CR3BP orbit repeated 70 times and mapped into a Moon-centered J2000 model with the Earth
   and Sun (`EphemerisNBody.from_cr3bp` with the Moon as the central body), then made continuous by multiple shooting
   (`cr3bp_utils.multiple_shooting.multipleShooting`, 211 patch points with free epochs, about 4 s). Its perilune
   radius (3,230 to 3,546 km, mean 3,364 km) and apolune radius (70,000 to 72,000 km) match the published Gateway
   baseline, and its mean period is the 9:2 resonance.
3. **Orbit maintenance** (`orbit_maintenance.py`): a 100-trial Monte Carlo of x-axis crossing control, mirroring the
   Gateway study of Davis et al. (2020): one maneuver at each apolune targets the Earth-Moon rotating x-velocity at the
   perilune 6.5 revolutions downstream, and maneuvers under 3 cm/s are waived. The trials run in lockstep: each
   revolution, every trial's maneuver is targeted at once (`cr3bp_utils.stationkeeping.minimumNormManeuvers` with a
   shared Jacobian) and executed with Gates-model errors (`gatesExecutionError`).

With navigation (1 km, 1 cm/s), execution, and momentum desaturation errors (3-sigma, the published levels), the mean
annual cost is about 0.92 m/s (0.65 to 1.22 m/s), against 0.9 m/s published for the same policy and errors (their truth
model also has lunar gravity harmonics and SRP mismodeling). The same initial errors without maintenance leave the
orbit within 5 to 13 revolutions. It runs in about 5 minutes and writes three figures and a `summary.md` to
`examples/output/nrho_stationkeeping/`. It uses the NAIF kernels of the free return example.

### Halo Families and Bifurcations, with a Broucke Stability Diagram

`examples/halo_families/run.py` builds the Earth-Moon L1 and L2 halo families from their Lyapunov families, in the
units of the bundled orbit table (`astro.periodicOrbitDf`) so every result can be checked against it.

1. **Lyapunov families**: pseudo-arclength continuation of the planar orbits
   (`cr3bp_utils.continuation.continueFamily`), seeded by `lyapunov.lyapunovLinearGuess` and `correctLyapunov`.
2. **Out-of-plane bifurcations**: the halo and axial bifurcations, where the out-of-plane multipliers pass through 1,
   located with `refineFamily` (C = 3.17435 and 3.02139 at L1, 3.15212 and 3.01377 at L2, all within 5e-5 of the
   table).
3. **Halo families**: a branch switch onto the southern halo family at each halo bifurcation, continued through the
   NRHO region until the orbits graze the Moon. The 9:2 and 4:1 NRHOs are located on the L2 family by their
   published periods and match the published Jacobi constants to the last digit (3.04719 and 3.03476).
4. **Stability**: stability indices against the Jacobi constant, and the Broucke stability diagram
   (`stm.brouckeStability`, `utils.plotting.brouckeDiagram`), with every crossing of a bifurcation line located and
   classified along all four families (folds of the family, period doubling such as the L2 butterfly bifurcation at
   C = 3.05802, and period-tripling and quadrupling candidates).

Every tabulated member of these families is corrected to the nearest computed orbit and agrees with the table to its
4-decimal precision. It runs in under 20 seconds and writes three figures and a `summary.md` to
`examples/output/halo_families/`.

### Earth to Jupiter with Gravity Assists, from Patched Conics to the Ephemeris Model

`examples/jupiter_gravity_assist/run.py` designs an Earth-Mars-Earth-Jupiter (MEGA) transfer, the sequence Europa
Clipper flies, with all maneuvers impulsive: departure from a 185 km parking orbit, a tangential burn at each flyby
periapsis, and Jupiter orbit insertion (JOI) at 11.27 R_J into a 203-day orbit. It runs in two flavors that differ only
in the software that evaluates the DE440 ephemeris: spiceypy and ANISE (`utils.ephemerides`). Both read the same kernel
with the same constants, and their results agree to about 1e-3 mm/s.

1. **Patched conics, analytic ephemeris** (JPL's approximate planetary elements, no ephemeris file): a global search
   over launch dates in 2024-2025 and the three flight times (`two_body.lambertGrid`, `interplanetary.poweredFlyby`)
   finds launch 2024-10-20, Mars 2025-03-05, Earth 2026-12-03, ballistic flybys, and 6,229 m/s in total.
2. **Patched conics, DE440**: the design is polished with the real planet states, and also solved with the arrival
   held at Clipper's (11 Apr 2030), which moves it close to Clipper's flown trajectory: launch 2024-10-18 (Clipper:
   14 Oct), Mars 2025-03-01 (Clipper: 1 Mar). Porkchop plots of the Earth-Mars leg, of the Earth-Jupiter leg after
   the Earth flyby, and of a direct transfer (C3 88.6 km^2/s^2, 1.73 km/s more in total) frame the design.
3. **Full ephemeris model** (Sun-centered, every planet a point mass, `EphemerisNBody.from_ephemeris`): ASSET
   multiple shooting between the periapses with patch points along each leg (`cr3bp_utils.gravity_assist`), solved and
   optimized by PSIOPT. The minimum is 6,222 m/s with ballistic flybys at 1,272 km (Mars) and 2,720 km (Earth); with
   Clipper's arrival date the Earth flyby is at 3,323 km, inside Clipper's planned 3,140-3,450 km. Every arc is
   re-integrated at 1e-13 to check continuity (under 0.5 m).

It runs in 3.5 to 5.5 minutes for both flavors (PSIOPT's multithreaded iterations vary from run to run) and writes
porkchops, the trajectory in 2D and 3D, the encounters, a delta-V comparison, and a `summary.md` to
`examples/output/jupiter_gravity_assist/` (one folder per flavor). The ANISE flavor needs `pip install -e ".[anise]"`;
`--ephemeris spice` runs the spiceypy flavor alone.

### NRHO to Earth Return, from Maneuver Maps to the Ephemeris Model

`examples/nrho_earth_return/run.py` designs a return from the 9:2 L2 southern NRHO to the Earth's entry interface
(121.92 km altitude, -6.5 deg flight path angle) with two impulsive burns: an NRHO departure burn and a powered lunar
flyby.

1. **CR3BP maneuver maps**: the NRHO is discretized at 30 deg steps of osculating true anomaly. From each point,
   departure burns in evenly spread directions at several magnitudes are propagated to their first perilune (the
   perilune map, culled to 100-500 km altitude); from each kept perilune, flyby burns are propagated to their first
   perigee (the perigee map, culled to 5,000 km altitude). The first settings (5-20 m/s, 3-day arcs) find no return:
   the NRHO's perilune passes prograde over the Moon's north pole, and a flyby cannot turn that motion back toward the
   Earth. A return needs a retrograde pass on the Moon's leading side, so the search is retuned (up to 400 and 600 m/s,
   8-day arcs, a patched-conic screen before integrating) and finds 7,739 returns. The cheapest, 320 + 150 m/s, is
   re-solved to the entry interface (479 m/s; 463 m/s with both burns optimized, which moves the perilune to
   100 km).
2. **EPPR model** (the DE440 Earth-Moon frame, pulsating and rotating, with the Sun and planets): the CR3BP design is
   the initial guess as it stands and is optimized from a fixed NRHO departure point on 1 Jan 2027 to the real entry
   interface: 311.0 + 144.4 = 455.4 m/s, 5.35 days to entry (about 7.5 m/s less than the same optimization in the
   CR3BP, at this epoch).
3. **Earth-centered J2000 ephemeris**: the EPPR solution is transformed exactly and flown uncorrected (0.6 m perilune
   and 0.7 km entry interface misses), then re-optimized in this frame (same 455.4 m/s) and verified by integration.

The perilune and perigee maps are interactive HTML: click an outlined point to see its trajectory. It runs in about 80 seconds
and writes the maps, the NRHO departure points, the transfer in all three models, and a `summary.md` to
`examples/output/nrho_earth_return/`. It uses the NAIF kernels of the free return example.

### Running Examples

```bash
pip install -e ".[examples]"
python examples/solve_nrho_cr3bp.py
python examples/lunar_free_return/run.py
python examples/heteroclinic_lyapunov/run.py
python examples/ballistic_lunar_transfer/run.py
python examples/nrho_stationkeeping/run.py
python examples/halo_families/run.py
python examples/jupiter_gravity_assist/run.py   # both flavors; --ephemeris spice|anise for one
python examples/nrho_earth_return/run.py
```

Examples import the installed `astro_tools` package, so they can be run from any directory. The NRHO example writes
its output to `examples/data/Orbits/`, next to the script.

### Data

- **`src/astro_tools/data/periodicLagrangeOrbits.csv`**: Tabulated periodic orbit families with initial conditions and
  properties. It ships with the package; load it with `astro_tools.astro.periodicOrbitDf()`.
- **`examples/data/Orbits/*.pkl`**: Saved trajectory data from the example scripts.

## Additional Documentation

Guidance for AI coding agents lives in **`.claude/CLAUDE.md`** (Claude Code) and **`.github/copilot-instructions.md`** (GitHub Copilot). These cover the repository's architecture, state-vector conventions, and lint commands. For per-module function and class listings, see the module-level docstring at the top of each file.

## Disclaimer

**Note:** Some code in this repository may be AI-generated. This repository serves as an educational resource for learning how to work with coding agents for astrodynamics research and development.

**Original Author:** Abram Aguilar

**Purpose:** This repository is intended for learning, research, and educational purposes. Users should validate results independently for production applications or mission-critical systems.
