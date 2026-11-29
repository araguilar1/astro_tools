"""
patched_conic.py

Stage 1: planar patched-conic lunar free return (Earth two-body + lunar sphere of influence, Moon on a circular orbit).

Geocentric inertial frame: the outbound conic's perigee (the TLI point) is on +x and motion is prograde (+z angular
momentum). The free variables are the post-TLI perigee speed v0 and the SOI arrival angle lambda1 (Bate, Mueller &
White, Ch. 7): the angle at the Moon between the Moon-to-Earth line and the SOI arrival point. Parameterizing by
lambda1 guarantees the outbound conic reaches the SOI, so every residual evaluation is defined.

Targets: flyby periapsis radius = R_PERILUNE and entry-interface flight path angle = FPA_ENTRY. The entry target is
expressed through the return conic's angular momentum, h_z = r_EI v_EI cos(FPA_EI), which is smooth even when the
return perigee is above the entry interface.

The sign of h_z matters. Along the circumlunar family both h_z = +h_target (prograde return) and h_z = -h_target
(retrograde return) satisfy the entry flight path angle. The prograde root is the near-symmetric figure-8: the CR3BP
mirror symmetry (x, -y, z, -vx, vy, -vz, -t) maps departure onto return with the same angular momentum sign. It also
has the lower TLI delta-V and v-infinity, and a posigrade entry, so it is the one targeted here.
"""

import numpy as np
from mission import (
    FPA_ENTRY,
    LD,
    MU_EARTH,
    MU_MOON,
    N_MOON,
    R_ENTRY,
    R_LEO,
    R_MOON,
    R_PERILUNE,
    V_LEO,
)
from scipy.optimize import fsolve

from astro_tools import two_body as tb

R_SOI = tb.sphereOfInfluence(LD, MU_MOON, MU_EARTH)
V_MOON = N_MOON * LD


def moonState(theta):
    """Geocentric state of the Moon on its circular orbit at argument of latitude theta."""
    return np.array([LD * np.cos(theta), LD * np.sin(theta), 0.0, -V_MOON * np.sin(theta), V_MOON * np.cos(theta), 0.0])


def evaluate(v0, lam1):
    """
    Evaluate one patched-conic free return

    Parameters
    ----------
    v0 : float
        Post-TLI speed at the parking orbit radius (m/s), velocity horizontal
    lam1 : float
        SOI arrival angle (rad). Positive puts the arrival point behind the Moon (Moon leads the spacecraft).

    Returns
    -------
    sol : dict or None
        Trajectory data, or None if the geometry is infeasible (SOI not reached, captured by the Moon, ...)
    """
    x0 = np.array([R_LEO, 0.0, 0.0, 0.0, v0, 0.0])
    energy = 0.5 * v0**2 - MU_EARTH / R_LEO
    h = R_LEO * v0
    r1 = np.sqrt(LD**2 + R_SOI**2 - 2.0 * LD * R_SOI * np.cos(lam1))
    if energy + MU_EARTH / r1 <= 0.0:
        return None  # outbound conic apogee is inside the SOI arrival radius

    # Outbound conic at SOI arrival (ascending branch)
    p = h**2 / MU_EARTH
    e = np.sqrt(1.0 + 2.0 * energy * h**2 / MU_EARTH**2)
    cos_nu1 = (p / r1 - 1.0) / e
    if abs(cos_nu1) > 1.0:
        return None
    nu1 = np.arccos(cos_nu1)
    vr, vt = np.sqrt(MU_EARTH / p) * e * np.sin(nu1), np.sqrt(MU_EARTH / p) * (1.0 + e * np.cos(nu1))
    rhat, that = np.array([np.cos(nu1), np.sin(nu1), 0.0]), np.array([-np.sin(nu1), np.cos(nu1), 0.0])
    x1 = np.concatenate([r1 * rhat, vr * rhat + vt * that])
    t1 = tb.timeSincePeriapsis(x1, MU_EARTH)

    # Moon position at arrival: the arrival point sits at angle gamma from the Earth-Moon line (seen from Earth)
    gamma = np.arctan2(-R_SOI * np.sin(lam1), LD - R_SOI * np.cos(lam1))
    theta_m1 = nu1 - gamma
    theta_m0 = theta_m1 - N_MOON * t1  # Moon argument at TLI (lead angle relative to the TLI point)

    # Selenocentric hyperbola
    rel1 = x1 - moonState(theta_m1)
    if np.dot(rel1[0:3], rel1[3:6]) >= 0.0 or tb.specificEnergy(rel1, MU_MOON) <= 0.0:
        return None  # not approaching, or captured (not a valid flyby in the patched-conic model)
    t_to_peri = -tb.timeSincePeriapsis(rel1, MU_MOON)
    rel_peri = tb.keplerPropagate(rel1, t_to_peri, MU_MOON)
    rel2 = tb.keplerPropagate(rel1, 2.0 * t_to_peri, MU_MOON)  # symmetric SOI exit
    t2 = t1 + 2.0 * t_to_peri
    theta_m2 = theta_m0 + N_MOON * t2
    x2 = rel2 + moonState(theta_m2)

    # Return conic to the entry interface (descending branch)
    energy_ret = tb.specificEnergy(x2, MU_EARTH)
    h_ret_vec = np.cross(x2[0:3], x2[3:6])
    v_ei = np.sqrt(2.0 * (energy_ret + MU_EARTH / R_ENTRY))
    h_target = R_ENTRY * v_ei * np.cos(FPA_ENTRY)

    v_inf_in, v_inf_out = tb.vInfinityVectors(rel1, MU_MOON)
    return {
        "v0": v0,
        "lam1": lam1,
        "dv_tli": v0 - V_LEO,
        "x0": x0,
        "x1": x1,
        "t1": t1,
        "rel1": rel1,
        "rel_peri": rel_peri,
        "rel2": rel2,
        "t_peri": t1 + t_to_peri,
        "t2": t2,
        "x2": x2,
        "theta_m0": theta_m0,
        "rp_moon": np.linalg.norm(rel_peri[0:3]),
        "h_moon_z": np.cross(rel1[0:3], rel1[3:6])[2],
        "far_side": np.dot(rel_peri[0:3], moonState(theta_m0 + N_MOON * (t1 + t_to_peri))[0:3]) > 0.0,
        "v_inf_in": v_inf_in,
        "v_inf_out": v_inf_out,
        "h_ret": np.linalg.norm(h_ret_vec),
        "h_ret_z": h_ret_vec[2],
        "h_target": h_target,
        "energy_ret": energy_ret,
    }


def residuals(z, prograde_return=True):
    """Scaled residuals [perilune radius error / 1000 km, relative entry angular momentum error (signed h_z)]."""
    sol = evaluate(z[0], z[1])
    if sol is None:
        return np.array([1e3, 1e3])
    sign = 1.0 if prograde_return else -1.0
    return np.array([(sol["rp_moon"] - R_PERILUNE) / 1.0e6, sign * sol["h_ret_z"] / sol["h_target"] - 1.0])


def finishReturnLeg(sol):
    """Add the return-leg time of flight and entry-interface state to a converged solution."""
    x2 = sol["x2"]
    e_vec = tb.eccentricityVector(x2, MU_EARTH)
    e = np.linalg.norm(e_vec)
    p = sol["h_ret"] ** 2 / MU_EARTH
    nu_ei = -np.arccos((p / R_ENTRY - 1.0) / e)  # descending branch
    # Time since perigee at the entry interface (same orbit, negative because before perigee)
    if e < 1.0:
        a = p / (1.0 - e**2)
        E = 2.0 * np.arctan(np.sqrt((1.0 - e) / (1.0 + e)) * np.tan(nu_ei / 2.0))
        t_ei = (E - e * np.sin(E)) / np.sqrt(MU_EARTH / a**3)
        period = tb.orbitalPeriod(x2, MU_EARTH)
    else:
        a = p / (e**2 - 1.0)
        F = 2.0 * np.arctanh(np.sqrt((e - 1.0) / (e + 1.0)) * np.tan(nu_ei / 2.0))
        t_ei = (e * np.sinh(F) - F) / np.sqrt(MU_EARTH / a**3)
        period = np.inf
    dt = t_ei - tb.timeSincePeriapsis(x2, MU_EARTH)
    if dt < 0.0:
        dt += period
    x_ei = tb.keplerPropagate(x2, dt, MU_EARTH)
    sol["t_ei"] = sol["t2"] + dt
    sol["x_ei"] = x_ei
    sol["fpa_ei"] = tb.flightPathAngle(x_ei)
    sol["r_ei"] = np.linalg.norm(x_ei[0:3])
    sol["vacuum_perigee"] = tb.periapsisRadius(x2, MU_EARTH)
    # Summary quantities shared with the other fidelity levels
    sol["perilune_alt"] = sol["rp_moon"] - R_MOON
    sol["perilune_speed"] = np.linalg.norm(sol["rel_peri"][3:6])
    sol["v_inf"] = np.linalg.norm(sol["v_inf_in"])
    sol["moon_distance"] = LD
    sol["entry_speed"] = np.linalg.norm(x_ei[3:6])
    return sol


def solve(prograde_return=True, verbose=True):
    """
    Solve the planar patched-conic circumlunar free return

    A grid over (v0, lambda1) brackets the circumlunar family (retrograde flyby, far-side perilune), then fsolve
    converges the two targets.

    Parameters
    ----------
    prograde_return : bool
        Target the prograde (near-symmetric figure-8) return instead of the retrograde return
    verbose : bool
        Print a one-line summary

    Returns
    -------
    sol : dict
        Converged solution (see evaluate and finishReturnLeg)
    """
    best = None
    for v0 in np.linspace(V_LEO + 3.05e3, V_LEO + 3.20e3, 31):
        for lam1 in np.radians(np.linspace(-89.0, 89.0, 179)):
            sol = evaluate(v0, lam1)
            # circumlunar free return: retrograde about the Moon with the perilune on the far side
            if sol is None or sol["h_moon_z"] >= 0.0 or not sol["far_side"]:
                continue
            f = np.linalg.norm(residuals([v0, lam1], prograde_return))
            if best is None or f < best[0]:
                best = (f, v0, lam1)
    if best is None:
        raise RuntimeError("No circumlunar patched-conic candidates found in the search grid")

    z, info, ier, msg = fsolve(residuals, [best[1], best[2]], args=(prograde_return,), full_output=True, xtol=1e-13)
    if ier != 1 or np.linalg.norm(residuals(z, prograde_return)) > 1e-9:
        raise RuntimeError(f"Patched-conic solve failed: {msg}")
    sol = finishReturnLeg(evaluate(*z))
    if verbose:
        print(
            f"[patched conic] dV_TLI = {sol['dv_tli']:.2f} m/s, lambda1 = {np.degrees(sol['lam1']):.3f} deg, "
            f"perilune alt = {(sol['rp_moon'] - R_MOON) / 1e3:.3f} km, "
            f"EI FPA = {np.degrees(sol['fpa_ei']):.4f} deg"
        )
    return sol


def sample(sol, n=600):
    """
    Sample the converged patched-conic trajectory in the geocentric inertial frame

    Returns
    -------
    legs : dict
        "outbound", "flyby", "return": arrays (m, 7) of [x, y, z, vx, vy, vz, t] (SI, t from TLI),
        and "flyby_rel": selenocentric flyby states (m, 7)
    """

    # Cluster samples near Earth (fast dynamics) with a geometric spacing at the ends of the Earth legs
    def grid(t_end, near_start, near_end):
        base = np.linspace(0.0, t_end, n)
        extra = []
        if near_start:
            extra.append(np.geomspace(1.0, min(4 * 3600.0, t_end), n // 3))
        if near_end:
            extra.append(t_end - np.geomspace(1.0, min(4 * 3600.0, t_end), n // 3))
        return np.unique(np.concatenate([base, *extra, [0.0, t_end]]))

    out = [np.r_[tb.keplerPropagate(sol["x0"], t, MU_EARTH), t] for t in grid(sol["t1"], True, False)]
    fly_rel, fly = [], []
    for tau in grid(sol["t2"] - sol["t1"], False, False):
        rel = tb.keplerPropagate(sol["rel1"], tau, MU_MOON)
        t = sol["t1"] + tau
        fly_rel.append(np.r_[rel, t])
        fly.append(np.r_[rel + moonState(sol["theta_m0"] + N_MOON * t), t])
    ret = [
        np.r_[tb.keplerPropagate(sol["x2"], tau, MU_EARTH), sol["t2"] + tau]
        for tau in grid(sol["t_ei"] - sol["t2"], False, True)
    ]
    return {"outbound": np.array(out), "flyby": np.array(fly), "return": np.array(ret), "flyby_rel": np.array(fly_rel)}
