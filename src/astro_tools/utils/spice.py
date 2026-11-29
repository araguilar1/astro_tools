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
"""

from pathlib import Path

import numpy as np
import requests
import spiceypy as sp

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
