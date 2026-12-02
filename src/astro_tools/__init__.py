"""
astro_tools

Astrodynamics tools for the CR3BP and its extensions, for use in trajectory design.

Submodules are not imported here, so ``import astro_tools`` stays light and does not require ASSET.
Import what you need from the submodules directly.

Modules and Subpackages
-----------------------
astro       : scipy-only CR3BP toolkit (bodies, ODEs, Jacobi constant, Lagrange points, differential correctors)
two_body    : numpy-only Keplerian tools (universal-variable propagation, Lambert, v-infinity, flybys, B-plane)
frames      : numpy-only CR3BP rotating <-> inertial and ephemeris (instantaneous Earth-Moon) frame transformations
interplanetary : numpy-only interplanetary tools (approximate planetary ephemeris, porkchop grids, powered flybys)
models      : ASSET ODE models (CR3BP, CR3BP_ST, CR3BP_LT, BCR4BP, EPPR, EPPR_ST, LVLH_CR3BP, EphemerisNBody)
cr3bp_utils : ASSET building blocks (events, constraints, objectives, control laws, STM, manifolds, FTLE,
              periodic orbit solver, continuation, shooting, gravity-assist chains, maneuver maps)
utils       : general utilities, constants, plotting, pickle I/O, SPICE and ANISE ephemerides, ASSET job helpers
data        : packaged data files (periodicLagrangeOrbits.csv)

Examples
--------
>>> from astro_tools.astro import CelestialObject, characteristicQuantities
>>> from astro_tools.models.cr3bp import CR3BP
"""

__version__ = "0.1.0"
