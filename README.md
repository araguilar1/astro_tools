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
  two_body.py               # numpy-only Keplerian tools: universal-variable propagation, radius crossings,
                            #   J2 circular speed, v-infinity vectors, flyby turn angle, B-plane, sphere of
                            #   influence, Hohmann transfer
  frames.py                 # numpy-only CR3BP rotating <-> inertial, and CR3BP <-> ephemeris (instantaneous
                            #   Earth-Moon frame) transformations, CR3BP mirror symmetry

  models/                   # ASSET ODE models
    cr3bp.py                # CR3BP ODE (CR3BPFrame, CR3BP classes)
    bcr4bp.py               # Bicircular Restricted 4-Body Problem (Sun perturbation)
    cr3bp_lt.py             # CR3BP with low-thrust (mass + control variables)
    cr3bp_st.py             # CR3BP with Sundman Transform (regularization near P2)
    eppr_st.py              # Ephemeris Pulsating Rotating frame with Sundman Transform
    lvlh_cr3bp.py           # Local Vertical Local Horizontal frame for RPO
    ephemeris.py            # DE440 N-body ODE (EphemerisNBody) with consistent indirect terms, built from SPICE;
                            #   unit/epoch conversions and CR3BP <-> ephemeris trajectory mapping

  cr3bp_utils/              # ASSET building blocks and computations
    stm.py                  # State Transition Matrix computation (serial & parallel), monodromy stability
    lyapunov.py             # Planar Lyapunov orbits: linear guess, corrector, continuation, Jacobi targeting
    manifolds.py            # Stable/unstable manifolds along periodic orbits (ManifoldBranch, plane crossings)
    connections.py          # Heteroclinic connections: manifold cut intersections + Newton refinement,
                            #   full connection trajectories
    events.py               # ASSET integrator event functions (axis crossings, distance triggers)
    solve_periodic_orbit.py # Generic periodic orbit solver using ASSET phase optimization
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
    plotting.py             # Plotly trajectory/Poincare plotting, savers, and the shared figure style
    pickle_io.py            # Pickle serialization (writeDataToPkl / readDataFromPkl)
    asset.py                # High-accuracy DOPRI87 integrator for any ODE, Jet parallel job wrappers
    spice.py                # SPICE kernel download/loading, TDB Julian dates, ephemeris states, body poles

  data/
    periodicLagrangeOrbits.csv  # Packaged periodic orbit table (read by astro.periodicOrbitDf)

examples/
  solve_nrho_cr3bp.py      # NRHO solver example
  lunar_free_return/        # Lunar free return: patched conics -> CR3BP -> DE440 ephemeris (run.py)
  heteroclinic_lyapunov/    # L1 -> L2 Lyapunov heteroclinic connection in the Earth-Moon CR3BP (run.py)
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
```

Drop `-e` for a regular (non-editable) install. Once installed, `import astro_tools` works from any directory.

### Python Dependencies

pip installs these automatically from `pyproject.toml`:

- **Core scientific computing:** numpy, scipy, pandas, plotly, requests, spiceypy (SPICE ephemerides)
- **Optimal control (required for `models/`, `cr3bp_utils/`, `utils/general.py`, `utils/asset.py`):** asset_asrl
- **Optional extras:** `examples` (prettytable), `dev` (ruff)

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
2. Sets up initial guesses from literature
3. Applies differential correction with ASSET optimizer
4. Validates results against published Jacobi constant and period values
5. Saves converged trajectories to pickle files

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

### Running Examples

```bash
pip install -e ".[examples]"
python examples/solve_nrho_cr3bp.py
python examples/lunar_free_return/run.py
python examples/heteroclinic_lyapunov/run.py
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
