"""
ephemerides.py

Interchangeable ephemeris sources: the same queries answered by spiceypy (the NAIF SPICE toolkit) or by ANISE (a
Rust reimplementation of SPICE by Nyx Space, https://github.com/nyx-space/anise, the optional `anise` package).

Both read the same NAIF binary kernels (e.g. DE440s), so their states agree to round-off. A source has the interface
of utils.spice.getEphemerisState plus epoch conversions, so code written against a source (e.g.
models.ephemeris.EphemerisNBody.from_ephemeris) runs unchanged on either toolkit. Epochs are TDB Julian dates, and
states are in m and m/s.

AniseEphemeris never touches the SPICE kernel pool: with it, spiceypy.ktotal("ALL") stays 0.

Classes
-------
SpiceEphemeris : ephemeris source backed by spiceypy (kernels loaded with utils.spice.furnishKernels)
AniseEphemeris : ephemeris source backed by ANISE (kernels loaded into an anise Almanac)

Functions
---------
naifId       : NAIF integer ID of a body name (e.g. "JUPITER BARYCENTER" -> 5), without SPICE
readGmKernel : gravitational parameters from a NAIF text PCK such as gm_de440.tpc (plain text parsing, no SPICE)
"""

import re
from pathlib import Path

import numpy as np

JD_J2000 = 2451545.0
SECONDS_PER_DAY = 86400.0

NAIF_IDS = {
    "SOLAR SYSTEM BARYCENTER": 0,
    "SSB": 0,
    "MERCURY BARYCENTER": 1,
    "VENUS BARYCENTER": 2,
    "EARTH BARYCENTER": 3,
    "EARTH-MOON BARYCENTER": 3,
    "EMB": 3,
    "MARS BARYCENTER": 4,
    "JUPITER BARYCENTER": 5,
    "SATURN BARYCENTER": 6,
    "URANUS BARYCENTER": 7,
    "NEPTUNE BARYCENTER": 8,
    "PLUTO BARYCENTER": 9,
    "SUN": 10,
    "MERCURY": 199,
    "VENUS": 299,
    "MOON": 301,
    "EARTH": 399,
    "MARS": 499,
    "JUPITER": 599,
    "SATURN": 699,
    "URANUS": 799,
    "NEPTUNE": 899,
    "PLUTO": 999,
}

# NAIF IDs of the inertial frames (orientations) supported by AniseEphemeris
NAIF_FRAME_IDS = {"J2000": 1, "ECLIPJ2000": 17}


def naifId(name):
    """
    NAIF integer ID of a body name, without SPICE

    Parameters
    ----------
    name : str or int
        Body name (case-insensitive, e.g. "Jupiter Barycenter") or an integer ID (returned unchanged)

    Returns
    -------
    naif_id : int
    """
    if isinstance(name, (int, np.integer)):
        return int(name)
    key = " ".join(str(name).upper().replace("_", " ").split())
    if key not in NAIF_IDS:
        raise KeyError(f"Unknown body name {name!r}; pass its NAIF ID instead")
    return NAIF_IDS[key]


def readGmKernel(path):
    """
    Gravitational parameters from a NAIF text PCK (e.g. gm_de440.tpc), by plain text parsing (no SPICE)

    Parameters
    ----------
    path : str or pathlib.Path
        Kernel file

    Returns
    -------
    gm : dict
        NAIF ID -> gravitational parameter (m^3/s^2)
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    data = "\n".join(re.findall(r"\\begindata(.*?)(?:\\begintext|\Z)", text, flags=re.S))
    gm = {}
    for body, value in re.findall(r"BODY(-?\d+)_GM\s*=\s*\(\s*([-+0-9.EeDd]+)\s*\)", data):
        gm[int(body)] = float(value.replace("D", "E").replace("d", "e")) * 1.0e9
    return gm


def _jdArray(jd):
    jd = np.asarray(jd, dtype=float)
    return jd, jd.ndim == 0


class SpiceEphemeris:
    """
    Ephemeris source backed by spiceypy

    Load the kernels first (utils.spice.furnishKernels). State queries go through utils.spice.getEphemerisState.
    """

    name = "spiceypy"

    def state(self, target, jd, observer="EARTH", frame="J2000"):
        """
        State of a target relative to an observer at TDB Julian date(s)

        Parameters
        ----------
        target, observer : str
            Body names (SPICE names)
        jd : float or array_like
            TDB Julian date(s)
        frame : str
            Inertial frame (SPICE name)

        Returns
        -------
        state : np.ndarray
            Shape (6,) or (n, 6), m and m/s
        """
        from .spice import getEphemerisState

        return getEphemerisState(target, jd, observer=observer, frame=frame)

    def utc_to_jd(self, utc):
        """TDB Julian date of a UTC calendar string (needs a leap seconds kernel)."""
        from .spice import utcToJd

        return utcToJd(utc)

    def jd_to_utc(self, jd, precision=0):
        """UTC calendar string (ISO) of a TDB Julian date."""
        from .spice import jdToUtc

        return jdToUtc(jd, precision)


class AniseEphemeris:
    """
    Ephemeris source backed by ANISE (the optional `anise` package)

    ANISE reads NAIF binary kernels (SPK/BPC) directly; leap seconds come with hifitime, so no text kernels are
    needed. The kernel pool of SPICE is never used.

    Parameters
    ----------
    kernels : sequence of str or pathlib.Path
        Binary kernels to load (e.g. de440s.bsp)
    """

    name = "ANISE"

    def __init__(self, kernels):
        from anise import Almanac

        kernels = [str(k) for k in kernels]
        self.almanac = Almanac(kernels[0])
        for k in kernels[1:]:
            self.almanac = self.almanac.load(k)

    @staticmethod
    def _frame(body, frame):
        from anise.astro import Frame

        key = frame.upper()
        if key not in NAIF_FRAME_IDS:
            raise KeyError(f"AniseEphemeris supports the frames {sorted(NAIF_FRAME_IDS)}, not {frame!r}")
        return Frame(naifId(body), NAIF_FRAME_IDS[key])

    def state(self, target, jd, observer="EARTH", frame="J2000"):
        """
        State of a target relative to an observer at TDB Julian date(s) (geometric, no aberration correction)

        Parameters
        ----------
        target, observer : str
            Body names (see NAIF_IDS) or NAIF IDs
        jd : float or array_like
            TDB Julian date(s)
        frame : str
            Inertial frame, "J2000" or "ECLIPJ2000"

        Returns
        -------
        state : np.ndarray
            Shape (6,) or (n, 6), m and m/s
        """
        from anise.time import Epoch

        jd, scalar = _jdArray(jd)
        tgt, obs = self._frame(target, frame), self._frame(observer, frame)
        out = np.empty((jd.size, 6))
        for i, et in enumerate(((jd.ravel() - JD_J2000) * SECONDS_PER_DAY).tolist()):
            s = self.almanac.translate(tgt, obs, Epoch.init_from_et_seconds(et), None)
            out[i] = (s.x_km, s.y_km, s.z_km, s.vx_km_s, s.vy_km_s, s.vz_km_s)
        out *= 1000.0
        return out[0] if scalar else out

    def utc_to_jd(self, utc):
        """TDB Julian date of a UTC calendar string (e.g. "2024-10-14T16:06:00"), with hifitime's leap seconds."""
        from anise.time import Epoch

        text = utc.strip()
        if "T" not in text.upper() and " " not in text:  # a date alone means midnight, as in SPICE
            text += "T00:00:00"
        if not text.upper().endswith(("UTC", "Z")):
            text += " UTC"
        return JD_J2000 + Epoch(text).to_et_seconds() / SECONDS_PER_DAY

    def jd_to_utc(self, jd, precision=0):
        """UTC calendar string (ISO, "YYYY-MM-DDTHH:MM:SS[.fff]") of a TDB Julian date."""
        from anise.time import Epoch, TimeScale

        half = 0.5 * 10.0 ** (-precision)  # round by shifting half a unit, then truncate (carries into the minute)
        epoch = Epoch.init_from_et_seconds((float(jd) - JD_J2000) * SECONDS_PER_DAY + half)
        g = epoch.to_time_scale(TimeScale.UTC).to_gregorian()  # (year, month, day, hour, minute, second, ns)
        text = f"{g[0]:04d}-{g[1]:02d}-{g[2]:02d}T{g[3]:02d}:{g[4]:02d}:{g[5]:02d}"
        if precision > 0:
            text += "." + f"{g[6]:09d}"[:precision]
        return text
