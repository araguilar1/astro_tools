"""
mission.py

Constants, design choices, and search settings of the NRHO to Earth return example.

All models use the same SI constants (ASSET's DE440-consistent values), and the CR3BP, EPPR, and Earth-centered
ephemeris models share their units (Earth and Moon gravitational parameters, the mean Earth-Moon distance), so a CR3BP
state is an EPPR state unchanged.

Search settings: the design recipe is a two-level maneuver tree in the CR3BP. Level 1 burns from points of the NRHO
and records the perilunes; level 2 burns at the kept perilunes and records the perigees. SEARCHES lists the settings
in the order they are tried: the recipe as first specified (about 3 day arcs and 5 to 20 m/s burns), then the retuned
settings. The first entry finds no return, and the reason is geometric, not a matter of resolution:

- The NRHO orbits the Moon in a plane nearly perpendicular to the Earth-Moon line, and its perilune passes over the
  north pole moving with the Moon's orbital motion (+y, about 1.7 km/s). After a small departure burn the next
  perilune is the same pass. A flyby turns the velocity by less than 90 degrees from the periapsis velocity, so the
  spacecraft always leaves moving with the Moon (about 3 km/s relative to the Earth at lunar distance), and no burn of
  a few hundred m/s brings it home.
- A return to the Earth needs a geocentric speed of only ~0.15 km/s at lunar distance: an excess speed of ~0.9 km/s
  against the Moon's motion. That flyby has its periapsis on the Moon's leading side, south of the equator, passed
  retrograde.
- Reaching that pass from the NRHO takes a departure burn of a few hundred m/s, which reverses the slow motion near
  apolune (the NRHO's Moon-relative speed there is ~70 m/s) or redirects the inbound leg. The flyby burn then adds
  ~150 m/s. The return from the Moon to the Earth takes 4 to 5 days, longer than a 3 day arc.

Windows: the perilune and perigee windows are altitudes (a 100 to 500 km radius is inside the Moon, 5,000 km inside
the Earth). A perilune only counts as the arc's first close approach (within PERILUNE_APPROACH of the Moon); an arc
whose first perilune is outside the window is culled even if a later one falls inside it, since a later one comes
after revolutions in a lunar orbit, whose sensitivity no higher-fidelity correction survives.
"""

from pathlib import Path

import asset_asrl.Astro.Constants as c
import numpy as np

from astro_tools.models.cr3bp import CR3BP

# ---------------------------------------------------------------- constants (SI: m, s)
MU_EARTH, MU_MOON = c.MuEarth, c.MuMoon
R_EARTH, R_MOON = c.RadiusEarth, c.RadiusMoon
LD, DAY = c.LD, c.day
EM = CR3BP.from_gm(MU_EARTH, MU_MOON, LD)  # Earth-Moon CR3BP (Earth is P1); the EPPR uses the same units
VSTAR = EM.lstar / EM.tstar  # velocity unit (m/s)
DAY_ND = DAY / EM.tstar  # one day in CR3BP time units
P1, P2 = np.array(EM.P1, dtype=float), np.array(EM.P2, dtype=float)
SYNODIC_MONTH = 29.530589 * DAY

# ---------------------------------------------------------------- NRHO (as in nrho_stationkeeping)
PERIOD_92 = 2.0 * SYNODIC_MONTH / 9.0  # 9:2 synodic resonance (s)
# 9:2 L2 southern NRHO apolune guess, Zimovan-Spreen (2021) dissertation pp. 245-246
APOLUNE_GUESS_92 = np.array([1.02134, 0.0, -0.18162, 0.0, -0.10176, 0.0, 0.0])
ANOMALIES_DEG = np.arange(0.0, 360.0, 30.0)  # departure points: osculating true anomaly about the Moon

# ---------------------------------------------------------------- maneuver tree (CR3BP)
H_PERILUNE = (100.0e3, 500.0e3)  # kept perilune altitudes (m)
PERILUNE_APPROACH = 10000.0e3  # a perilune counts within this distance of the Moon's center (m)
H_PERIGEE_MAX = 5000.0e3  # kept perigee altitude (m): the arc "got home"
PERIGEE_APPROACH = 0.5 * LD  # a perigee counts within this distance of the Earth (skips the lunar flyby's minimum)
SCREEN_PERIGEE = 40000.0e3  # flyby burns are integrated only if their patched-conic perigee estimate is below this
N_THREADS = 6

# Settings in the order they are tried (see the module docstring); burn magnitudes in m/s, arc limits in days
SEARCHES = [
    {
        "name": "as specified",
        "dv_departure": np.array([5.0, 10.0, 15.0, 20.0]),
        "n_dir_departure": 100,
        "days_to_perilune": 3.0,
        "dv_flyby": np.array([5.0, 10.0, 15.0, 20.0]),
        "n_dir_flyby": 100,
        "days_to_perigee": 3.0,
    },
    {
        "name": "retuned",
        "dv_departure": np.arange(20.0, 420.0, 20.0),
        "n_dir_departure": 200,
        "days_to_perilune": 8.0,
        "dv_flyby": np.arange(25.0, 625.0, 25.0),
        "n_dir_flyby": 400,
        "days_to_perigee": 8.0,
    },
]

# ---------------------------------------------------------------- Earth entry interface
H_ENTRY = 121.92e3  # entry interface altitude (m), 400,000 ft
FPA_ENTRY = np.radians(-6.5)  # inertial flight path angle at entry interface (rad), mid-corridor
R_ENTRY = R_EARTH + H_ENTRY

# ---------------------------------------------------------------- ephemeris models
DEPARTURE_UTC = "2027-01-01T00:00:00"  # NRHO departure epoch of the EPPR and J2000 solutions
# Perturbing bodies of both models (DE440s names). The EPPR frame's barycenter acceleration comes from the ephemeris,
# so it holds every body's pull on the Earth-Moon barycenter: a body left out acts on the spacecraft as a uniform
# fictitious acceleration (with the Sun alone, an NRHO drifts ~140 km from the J2000 model in 18 days; with these
# bodies, 0.3 km).
BODIES = ("SUN", "MERCURY", "VENUS", "MARS BARYCENTER", "JUPITER BARYCENTER", "SATURN BARYCENTER")
TABLE_MARGIN_DAYS = (3.0, 10.0)  # ephemeris tables extend this far before departure and after entry

# ---------------------------------------------------------------- paths
EXAMPLE_DIR = Path(__file__).parent
OUTPUT_DIR = EXAMPLE_DIR.parent / "output" / "nrho_earth_return"
KERNEL_DIR = EXAMPLE_DIR.parent / "data" / "kernels"
