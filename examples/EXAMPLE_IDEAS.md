# Future Example Ideas

Candidate examples that build on what the package already has. Each one would also add reusable tools to the package.
Tools marked "exists" were moved into the package from the current examples.
Existing examples for reference: `solve_nrho_cr3bp.py`, `lunar_free_return/`, `heteroclinic_lyapunov/`,
`ballistic_lunar_transfer/`, `nrho_stationkeeping/`, `halo_families/`, `jupiter_gravity_assist/`, and
`nrho_earth_return/` (CR3BP maneuver maps -> EPPR -> J2000; it added `cr3bp_utils/maneuver_maps.py`,
`models/eppr.py`, `physical_state_function`, and `plotting.writeLinkedHtml`, which the NRHO ideas below can reuse).

## Top three

### 1. NRHO in the ephemeris model, with station-keeping (done: `nrho_stationkeeping/`)

Take the 9:2 NRHO from `solve_nrho_cr3bp.py` into the DE440 ephemeris model:

- Correct it with multiple shooting over many revolutions (70: a year of station keeping plus the targeting horizon).
- Run a station-keeping simulation with navigation, execution, and desaturation errors and x-axis-crossing control.
- Report a yearly ΔV budget and compare it with published Gateway numbers (about 1 m/s per year: 0.9 m/s in Davis
  et al. 2020, NASA NTRS 20200000733).

Why: it's the most mission-relevant of these, and it connects the NRHO and ephemeris work that already exists.

New package tools (all exist now): `cr3bp_utils/multiple_shooting.py` (`multipleShooting`, `periodicOrbitNodes`,
`shootingDefects`, `shootingTrajectory`), `cr3bp_utils/stationkeeping.py` (`minimumNormManeuvers`, `finiteDifferenceJacobian`,
`gatesExecutionError`), Moon-centered `EphemerisNBody.from_cr3bp` and `to_cr3bp`, `solvePeriodic(period=...)`, and
`utils/report.py`.

### 2. Low-energy transfer to the Moon using the Sun (done: `ballistic_lunar_transfer/`)

A ballistic lunar transfer through the Sun-Earth L1/L2 regions: leave LEO, coast about 100 days out to roughly
1.5 million km, and arrive at the Moon with a much smaller capture burn.

- Fidelity ladder: patched Sun-Earth and Earth-Moon CR3BP models, then the BCR4BP model (`models/bcr4bp.py`), then
  ephemeris.
- Compare lunar arrival ΔV against Apollo-style direct transfers, with flight time as the trade.

Why: the most interesting dynamics of the set.

New package tools (all exist now): `CR3BP.from_gm` for the Sun-Earth CR3BP, `frames.cr3bpToCr3bp` for patching,
`frames.apsisState`, `cr3bp_utils/propagation.py` (`propagateToEvent`, `propagateToApsis`, `solveApsisRadius`),
`spice.synodicAngle` and `epochOfSynodicAngle` (BCR4BP Sun angle to ephemeris epoch), `two_body.insertionDeltaV`, and
`EphemerisNBody.rotating_axes_positions`.

### 3. Low-thrust spiral from GTO to an NRHO

Use `models/cr3bp_lt.py` and the low-thrust objectives with ASSET's optimal control:

- Solve a minimum-propellant spiral from GTO to an NRHO.
- Trade time of flight against propellant mass.
- Plot the control history.

Why: it exercises the parts of the package that the examples haven't touched yet.

New package tools:

- An Earth-centered spiral initial guess, for example from Edelbaum's approximation.

## Also good

### 4. Halo families and bifurcations (done: `halo_families/`)

- Continue the L1 and L2 Lyapunov families until they branch into halo orbits.
- Follow the halos into the NRHO region.
- Plot stability index against Jacobi constant, and a Broucke stability diagram.
- Check against the bundled orbit table (`astro.periodicOrbitDf`).

Why: a strong regression test for the solvers that builds on `cr3bp_utils/lyapunov.py`.

New package tools (all exist now): `cr3bp_utils/continuation.py` (`correctSymmetric`, `familyMember`,
`familyTangent`, `continueFamily`, `refineFamily`), `stm.brouckeStability`, `brouckeTest`, `brouckeLine`,
`brouckeParabola`, and `utils.plotting.brouckeDiagram`. Natural next steps with them: the axial and vertical families
from the located axial bifurcations, and the L2 butterfly family from its period-doubling bifurcation.

### 5. Lagrangian coherent structures from FTLE maps

Compute FTLE maps of the lunar region at the heteroclinic example's energy with `cr3bp_utils/ftle.py`. The ridges
should line up with the manifold tubes from `heteroclinic_lyapunov/`, which makes an independent check of that example.

### 6. Rendezvous and proximity operations near an NRHO

Use `models/lvlh_cr3bp.py` for an approach to a Gateway-like target:

- Enforce a keep-out sphere.
- Solve a two-impulse or optimal approach.

### 7. Homoclinic orbits and transit trajectories

A small extension of `heteroclinic_lyapunov/`:

- Classify trajectories as transit or non-transit using the manifold tube boundaries.
- Find L1 -> L1 homoclinic orbits.

Together with the heteroclinic cycle, these give the full chain of connections. `connections.findConnections`,
`connectionTrajectory`, and `frames.mirrorTrajectory` already work for homoclinic connections (both branches from
the same orbit).

### 8. Interplanetary transfer with gravity assists (done: `jupiter_gravity_assist/`)

- Earth -> Mars -> Earth -> Jupiter (Europa Clipper's MEGA), all maneuvers impulsive, with porkchop plots.
- Patched conics with an analytic ephemeris, then DE440, then a Sun-centered full ephemeris model.
- Two flavors that differ only in the ephemeris software: spiceypy and ANISE.

New package tools (all exist now): `two_body.lambert` and `lambertGrid` (Izzo, multi-revolution), `interplanetary.py`
(`approximatePlanetState`, `porkchopGrid`, `poweredFlyby`), `utils/ephemerides.py` (`SpiceEphemeris`,
`AniseEphemeris`, `readGmKernel`), `EphemerisNBody.from_ephemeris`, `cr3bp_utils/gravity_assist.py` (`FlybyChain`,
`solveFlybyChain`, seeds and plane pins), and `plotting.porkchopContours`. Natural next steps with them: a VEEGA or
Delta-V-EGA (Juno-style) sequence with a deep space maneuver node, a launch period study, and a Saturn or outer-planet
tour.

## Suggested order

- #1, #2, #4, and #8 are done. Next, #3 reuses the NRHO from #1 as its target orbit.
- For something quick, #7 extends `heteroclinic_lyapunov/`, and `continuation.py` from #4 can supply its orbits.
