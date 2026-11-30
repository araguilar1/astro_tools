"""
spice.py

SPICE kernel management and ephemeris queries (wraps spiceypy).

Kernels are never downloaded on import. Call downloadKernels or furnishKernels(..., download=True) explicitly.
Epochs are TDB Julian dates, consistent with ASSET's NBodyFrame (seconds past J2000 = (JD - 2451545) * 86400).

Functions
---------
downloadKernels   : download the generic NAIF kernels (leap seconds, DE440s planetary ephemeris, PCK) to a directory
furnishKernels    : load (and optionally download) the generic kernels into the SPICE kernel pool
utcToJd           : convert a UTC calendar string to a TDB Julian date
jdToEt            : convert a TDB Julian date to ephemeris time (seconds past J2000 TDB)
jdToUtc           : convert a TDB Julian date to a UTC calendar string
getEphemerisState : state of a target body relative to an observer at one or more TDB Julian dates (m, m/s)
bodyPole          : unit vector of a body's true rotation pole (IAU_<BODY> frame z-axis) at a TDB Julian date
synodicAngle      : angle of a body in the instantaneous P1-P2 rotating frame (e.g. the Sun in the Earth-Moon frame)
epochOfSynodicAngle : epoch near a guess at which a body's synodic angle takes a value
"""

from pathlib import Path

import numpy as np
import requests
import spiceypy as sp

from ..frames import instantaneousRotatingFrame

NAIF_GENERIC_KERNELS_URL = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels"

GENERIC_KERNELS = {
    "naif0012.tls": f"{NAIF_GENERIC_KERNELS_URL}/lsk/naif0012.tls",
    "de440s.bsp": f"{NAIF_GENERIC_KERNELS_URL}/spk/planets/de440s.bsp",
    "pck00011.tpc": f"{NAIF_GENERIC_KERNELS_URL}/pck/pck00011.tpc",
}

JD_J2000 = 2451545.0
SECONDS_PER_DAY = 86400.0


def downloadKernels(kernel_dir, kernels=None, overwrite=False):
    """
    Download generic NAIF kernels to a local directory

    Parameters
    ----------
    kernel_dir : str or pathlib.Path
        Directory to store the kernels in (created if missing)
    kernels : dict, optional
        Mapping of file name to URL (default GENERIC_KERNELS: naif0012.tls, de440s.bsp, pck00011.tpc)
    overwrite : bool
        Re-download files that already exist

    Returns
    -------
    paths : list of pathlib.Path
        Paths of the kernel files
    """
    kernels = GENERIC_KERNELS if kernels is None else kernels
    kernel_dir = Path(kernel_dir)
    kernel_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    for name, url in kernels.items():
        path = kernel_dir / name
        if overwrite or not path.exists():
            print(f"Downloading {url} -> {path}")
            tmp = path.with_suffix(path.suffix + ".part")
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            tmp.replace(path)
        paths.append(path)

    return paths


def furnishKernels(kernel_dir, kernels=None, download=False):
    """
    Load kernels into the SPICE kernel pool

    Parameters
    ----------
    kernel_dir : str or pathlib.Path
        Directory holding the kernels
    kernels : dict, optional
        Mapping of file name to URL (default GENERIC_KERNELS)
    download : bool
        Download any missing kernels first

    Returns
    -------
    paths : list of pathlib.Path
        Paths of the loaded kernel files
    """
    kernels = GENERIC_KERNELS if kernels is None else kernels
    kernel_dir = Path(kernel_dir)

    if download:
        downloadKernels(kernel_dir, kernels)

    paths = [kernel_dir / name for name in kernels]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing SPICE kernels (use download=True): {missing}")

    for path in paths:
        sp.furnsh(str(path))

    return paths


def utcToJd(utc):
    """
    Convert a UTC calendar string to a TDB Julian date (requires a leap second kernel)

    Parameters
    ----------
    utc : str
        UTC calendar string, e.g. "2027-09-15T12:00:00"

    Returns
    -------
    jd : float
        TDB Julian date
    """
    return JD_J2000 + sp.str2et(utc) / SECONDS_PER_DAY


def jdToEt(jd):
    """
    Convert a TDB Julian date to ephemeris time

    Parameters
    ----------
    jd : float or np.ndarray
        TDB Julian date(s)

    Returns
    -------
    et : float or np.ndarray
        Seconds past J2000 TDB
    """
    return (np.asarray(jd) - JD_J2000) * SECONDS_PER_DAY


def jdToUtc(jd, precision=0):
    """
    Convert a TDB Julian date to a UTC calendar string (requires a leap second kernel)

    Parameters
    ----------
    jd : float
        TDB Julian date
    precision : int
        Number of decimal places of seconds

    Returns
    -------
    utc : str
        ISO calendar UTC string
    """
    return sp.et2utc(float(jdToEt(jd)), "ISOC", precision)


def getEphemerisState(target, jd, observer="EARTH", frame="J2000"):
    """
    Geometric state of a target relative to an observer (no aberration corrections)

    Parameters
    ----------
    target : str
        SPICE target name, e.g. "MOON"
    jd : float or array_like
        TDB Julian date(s)
    observer : str
        SPICE observer name (default "EARTH")
    frame : str
        SPICE reference frame (default "J2000")

    Returns
    -------
    state : np.ndarray
        Shape (6,) for a scalar epoch or (n, 6) for an array, in m and m/s
    """
    et = jdToEt(jd)
    if np.ndim(et) == 0:
        return np.array(sp.spkezr(target, float(et), frame, "NONE", observer)[0]) * 1000.0
    return np.array([sp.spkezr(target, float(e), frame, "NONE", observer)[0] for e in et]) * 1000.0


def bodyPole(body, jd, frame="J2000"):
    """
    Return the unit vector along a body's true rotation pole (requires a PCK, e.g. pck00011.tpc)

    Parameters
    ----------
    body : str
        SPICE body name with an IAU body-fixed frame, e.g. "EARTH" (uses IAU_EARTH)
    jd : float
        TDB Julian date
    frame : str
        SPICE reference frame of the result (default "J2000")

    Returns
    -------
    pole : np.ndarray, shape (3,)
        z-axis of IAU_<body> expressed in frame, e.g. to measure orbit inclinations about the true equator
    """
    return np.array(sp.pxform(f"IAU_{body.upper()}", frame, float(jdToEt(jd))))[:, 2]


def synodicAngle(target, jd, p1="EARTH", p2="MOON", observer=None, frame="J2000"):
    """
    Angle of a body in the instantaneous P1-P2 rotating frame (x from P1 to P2, z along P2's orbital momentum)

    This is the ephemeris counterpart of a bicircular model's phase angle, e.g. the Sun angle of models.bcr4bp.BCR4BP
    for target "SUN" in the Earth-Moon frame. The direction is projected onto the P1-P2 orbital plane.

    Parameters
    ----------
    target : str
        SPICE name of the body, e.g. "SUN"
    jd : float or array_like
        TDB Julian date(s)
    p1, p2 : str
        SPICE names of the primaries
    observer : str, optional
        Origin of the direction (default p1; e.g. "EARTH BARYCENTER" for a bicircular model whose fourth body orbits
        the P1-P2 barycenter, a difference of ~0.002 deg for the Sun)
    frame : str
        Inertial SPICE frame

    Returns
    -------
    angle : float or np.ndarray
        Angle(s) in (-pi, pi]
    """
    jd_arr = np.atleast_1d(np.asarray(jd, dtype=float))
    p2_state = np.atleast_2d(getEphemerisState(p2, jd_arr, observer=p1, frame=frame))
    target_pos = np.atleast_2d(getEphemerisState(target, jd_arr, observer=observer or p1, frame=frame))[:, 0:3]
    angles = np.empty(len(jd_arr))
    for i, (xs, rt) in enumerate(zip(p2_state, target_pos, strict=True)):
        d = instantaneousRotatingFrame(xs[0:3], xs[3:6])[0].T @ rt
        angles[i] = np.arctan2(d[1], d[0])
    return angles[0] if np.ndim(jd) == 0 else angles


def epochOfSynodicAngle(target, angle, jd_guess, p1="EARTH", p2="MOON", observer=None, tol=1.0e-9, max_iter=30):
    """
    Epoch near a guess at which a body's synodic angle (see synodicAngle) takes a value

    Newton iteration on the wrapped angle difference, with a finite difference rate. It converges to the solution
    nearest the guess in angle, within about half a synodic period (14.8 d for the Sun in the Earth-Moon frame).

    Parameters
    ----------
    target : str
        SPICE name of the body
    angle : float
        Target angle (rad)
    jd_guess : float
        TDB Julian date guess
    p1, p2, observer : str
        See synodicAngle
    tol : float
        Tolerance on the angle (rad). The default, 1e-9 rad, is ~0.4 ms for the Sun in the Earth-Moon frame, near the
        resolution of a Julian date (~40 us)
    max_iter : int
        Maximum number of iterations

    Returns
    -------
    jd : float
        TDB Julian date
    """

    def residual(jd):
        return (synodicAngle(target, jd, p1, p2, observer) - angle + np.pi) % (2.0 * np.pi) - np.pi

    jd, h = float(jd_guess), 1.0e-3
    for _ in range(max_iter):
        f = residual(jd)
        if abs(f) < tol:
            return jd
        rate = (residual(jd + h) - residual(jd - h)) / (2.0 * h)
        jd -= f / rate
    raise RuntimeError(f"epochOfSynodicAngle did not converge (residual {f:.2e} rad)")
