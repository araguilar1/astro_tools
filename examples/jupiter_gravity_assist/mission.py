"""
mission.py

Constants, design choices, and the ephemeris sources of the Earth-Mars-Earth-Jupiter (MEGA) gravity-assist example.

The sequence is the one Europa Clipper flies (launch 14 Oct 2024, Mars flyby 1 Mar 2025 at 884 km, Earth flyby 3 Dec
2026, Jupiter arrival 11 Apr 2030; NASA/JPL). All maneuvers are impulsive: the departure burn from a circular parking
orbit, a tangential burn at each flyby periapsis (powered flybys; zero for ballistic ones), and Jupiter orbit
insertion (JOI) at periapsis. There are no deep space maneuvers.

Every gravitational parameter comes from NAIF's gm_de440.tpc (the DE440 constants), read as plain text, so the
spiceypy and ANISE flavors share one constant set and differ only in the software that evaluates the ephemeris. The
DE440s kernel holds the Earth itself but only the barycenters of the Mars and Jupiter systems, so those flybys are
modeled about the system barycenters with the system masses (Jupiter's center is within ~200 km of its barycenter).

Functions
---------
ephemerisSource : the spiceypy or ANISE ephemeris source, with its kernels loaded
gm              : gravitational parameters (m^3/s^2) by body name, from gm_de440.tpc
"""

from pathlib import Path

from astro_tools.utils.ephemerides import AniseEphemeris, SpiceEphemeris, naifId, readGmKernel
from astro_tools.utils.spice import NAIF_GENERIC_KERNELS_URL, downloadKernels

ROOT = Path(__file__).resolve().parent
KERNEL_DIR = ROOT.parent / "data" / "kernels"
OUTPUT_DIR = ROOT.parent / "output" / "jupiter_gravity_assist"
KERNELS = {
    "naif0012.tls": f"{NAIF_GENERIC_KERNELS_URL}/lsk/naif0012.tls",  # leap seconds (spiceypy only; ANISE has hifitime)
    "de440s.bsp": f"{NAIF_GENERIC_KERNELS_URL}/spk/planets/de440s.bsp",
    "gm_de440.tpc": f"{NAIF_GENERIC_KERNELS_URL}/pck/gm_de440.tpc",
}

DAY = 86400.0
YEAR = 365.25 * DAY
AU = 149597870700.0  # IAU 2012 (m)

# body radii (m), IAU WGCCRE values as in NAIF's pck00011.tpc (equatorial)
R_EARTH = 6378.1366e3
R_MARS = 3396.19e3
R_JUPITER = 71492.0e3

# sequence (SPICE / ANISE names of the bodies the trajectory meets)
SEQUENCE = ("EARTH", "MARS BARYCENTER", "EARTH", "JUPITER BARYCENTER")
LABELS = ("Earth departure", "Mars flyby", "Earth flyby", "Jupiter arrival")
# perturbing bodies of the full ephemeris model (Sun-centered): every planet, with the Moon apart from the Earth
NBODY_BODIES = ("MERCURY", "VENUS", "EARTH", "MOON", "MARS BARYCENTER", "JUPITER BARYCENTER", "SATURN BARYCENTER",
                "URANUS BARYCENTER", "NEPTUNE BARYCENTER")  # fmt: skip

# design choices (the flyby altitude floors, JOI periapsis, and capture period follow Europa Clipper's design
# constraints and reference trajectory: Cangahuala et al., "Europa Clipper Mission Design, Mission Plan, and
# Navigation", Space Science Reviews 221:22, 2025; Senent et al., "Europa Clipper Mission Design: Interplanetary
# Trajectory Mission Analysis", J. Astronautical Sciences 73:13, 2026)
H_PARK = 185.0e3  # circular parking orbit altitude (m); Clipper was injected directly by its launch vehicle
R_PARK = R_EARTH + H_PARK
H_MIN_MARS = 450.0e3  # minimum flyby altitudes (m)
H_MIN_EARTH = 300.0e3
R_MIN = {"MARS BARYCENTER": R_MARS + H_MIN_MARS, "EARTH": R_EARTH + H_MIN_EARTH}
R_JOI = 11.27 * R_JUPITER  # JOI periapsis radius (m)
CAPTURE_PERIOD_DAYS = 203.0  # capture orbit period after JOI
C3_MAX = 46.72e6  # launch vehicle C3 limit of the Clipper design (m^2/s^2), for reference

# Europa Clipper as flown or planned (UTC; NASA/JPL news releases and Horizons) and published reference numbers
CLIPPER = {
    "launch": "2024-10-14T16:06:00",
    "mars": "2025-03-01T17:57:00",  # 12:57 pm EST, 884 km
    "earth": "2026-12-03T20:14:00",  # 3:14 pm EST, planned 3,140-3,450 km
    "jupiter": "2030-04-11T08:35:00",  # perijove (TDB, open-day reference trajectory)
    "mars_altitude_km": 884.0,
    "earth_altitude_km": (3140.0, 3450.0),
    "joi_dv": 900.0,  # m/s, deterministic, a 6.1 h finite burn
    "cruise_dv": 14.7,  # m/s, deterministic TCMs through Earth approach (open-day design): essentially ballistic
}


def ephemerisSource(flavor):
    """
    Return the ephemeris source of a flavor, with its kernels downloaded (first run) and loaded

    Parameters
    ----------
    flavor : str
        "spice" (spiceypy, the NAIF toolkit: the kernels are furnished into the SPICE kernel pool) or "anise" (ANISE:
        DE440s loaded into an Almanac; the SPICE kernel pool is never used)

    Returns
    -------
    source : SpiceEphemeris or AniseEphemeris
    """
    downloadKernels(KERNEL_DIR, KERNELS)
    if flavor == "spice":
        from astro_tools.utils.spice import furnishKernels

        furnishKernels(KERNEL_DIR, {k: KERNELS[k] for k in ("naif0012.tls", "de440s.bsp")})
        return SpiceEphemeris()
    if flavor == "anise":
        return AniseEphemeris([KERNEL_DIR / "de440s.bsp"])
    raise ValueError(f"unknown flavor {flavor!r} (use 'spice' or 'anise')")


_GM = None


def gm(name):
    """Gravitational parameter (m^3/s^2) of a body or system barycenter from gm_de440.tpc."""
    global _GM
    if _GM is None:
        downloadKernels(KERNEL_DIR, {"gm_de440.tpc": KERNELS["gm_de440.tpc"]})
        _GM = readGmKernel(KERNEL_DIR / "gm_de440.tpc")
    return _GM[naifId(name)]
