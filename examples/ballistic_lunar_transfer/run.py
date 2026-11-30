"""
run.py

Ballistic lunar transfer (BLT): a low-energy transfer to the Moon that uses the Sun, from patched three-body models to
a full ephemeris trajectory.

Run from anywhere (requires the package installed with the examples extra; downloads ~33 MB of NAIF kernels on the
first run into examples/data/kernels/, shared with the lunar free return example):

    python examples/ballistic_lunar_transfer/run.py

Design: one tangential burn from a 185 km circular parking orbit sends the spacecraft about 1.3 million km out, where
the Sun's tidal pull raises the perigee to the Moon's distance over about three months. It arrives at a 100 km lunar
periapsis with C3 = 0 relative to the Moon (a parabolic arrival), where one burn inserts it into a 100 km circular
lunar orbit. Every level solves the same problem by backward shooting from the lunar arrival (see shooting.py), seeded
by the previous level's design:

1. Patched CR3BPs (planar): Earth-Moon CR3BP near the Moon, Sun-Earth CR3BP beyond 2 lunar distances. A full scan of
   (Sun angle, arrival angle) maps the transfer families; the lowest-TLI transfer is the design.
2. BCR4BP (planar): Sun, Earth, and Moon act everywhere; re-solved at the patched design's Sun angle.
3. Ephemeris (DE440 Earth + Moon + Sun): re-solved at the first arrival after ARRIVAL_AFTER_UTC with the BCR4BP Sun
   angle; the orbit plane leaves the Earth-Moon plane (the Moon's orbit is inclined to the ecliptic).
4. Operational: the arrival month whose natural parking orbit inclination is closest to 28.5 deg (due-east launch from
   Kennedy Space Center) over the next year, trimmed to exactly 28.5 deg by tilting the lunar arrival orbit.

Reference: Apollo-style direct transfers to the same lunar orbit, a sweep of arrival v-infinity in the BCR4BP down to
the end of the direct family (where its two branches merge, bisected), which is the minimum-energy direct transfer,
and that transfer in the ephemeris model at the final arrival epoch. Lunar orbit insertion delta-V against flight time
is the trade.

Outputs (examples/output/ballistic_lunar_transfer/): four interactive Plotly figures (HTML, plus PNG when the optional
kaleido exporter is installed) and summary.md.
"""

import time

import bcr4bp_stage as bcr
import ephemeris_stage as eph
import numpy as np
import patched_cr3bp as patched
import plots
import shooting
from mission import (
    ARRIVAL_AFTER_UTC,
    AU,
    BCR,
    C3_BLT,
    DAY,
    DAY_EM,
    EM,
    H_LEO,
    H_LLO,
    INC_LEO_KSC,
    KERNEL_DIR,
    LD,
    MU_MOON,
    OUTPUT_DIR,
    PROGRADE_ARRIVAL,
    R_LLO,
    R_PATCH,
    SE,
    TOF_MAX_BLT,
    TOF_MAX_DIRECT,
    TOF_MIN_BLT,
    V_INF_DIRECT,
    V_INF_MIN_BRACKET,
)
from prettytable import PrettyTable

from astro_tools import two_body as tb
from astro_tools.utils.report import printStage, tableToMarkdown
from astro_tools.utils.spice import furnishKernels, jdToUtc, utcToJd

BLT_RANGE = (TOF_MIN_BLT, TOF_MAX_BLT)
DIRECT_RANGE = (0.0, TOF_MAX_DIRECT)
LOI_BLT = tb.insertionDeltaV(C3_BLT, R_LLO, MU_MOON)


def describe(tag, sol, extra=""):
    """Print a one-line summary of a solution."""
    print(
        f"[{tag}] TOF {sol['tof']:.2f} d, TLI dV {sol['dv_tli']:.2f} m/s, "
        f"departure C3 {sol['c3'] / 1e6:+.3f} km^2/s^2, alpha {np.degrees(sol['alpha']):.3f} deg{extra}"
    )


def minTli(sols):
    """Return the solution with the smallest TLI delta-V."""
    return min(sols, key=lambda s: s["dv_tli"])


def fastest(sols):
    """Return the fastest solution: for a direct transfer, the Apollo-style branch that arrives before apogee."""
    return min(sols, key=lambda s: s["tof"])


def lunarInclination(tilt):
    """Inclination (rad) of the lunar arrival orbit to the Earth-Moon plane for an arrival tilt (rad)."""
    return np.arccos((1.0 if PROGRADE_ARRIVAL else -1.0) * np.cos(tilt))


def main():
    """Run every fidelity level and the direct transfer reference, print the tables, and write figures and summary."""
    t_start = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    furnishKernels(KERNEL_DIR, download=True)
    print(f"Lunar arrival: C3 = {C3_BLT / 1e6:.2f} km^2/s^2 at {H_LLO / 1e3:.0f} km altitude, retrograde; LOI to a "
          f"{H_LLO / 1e3:.0f} km circular orbit = {LOI_BLT:.1f} m/s")  # fmt: skip

    # -------------------------------------------------------------- Stage 1
    printStage(f"Stage 1: patched CR3BPs (Earth-Moon inside {R_PATCH / LD:.0f} LD, Sun-Earth outside), full scan")
    sh1 = patched.shooter(C3_BLT, BLT_RANGE)
    scan1 = patched.scanMap(sh1, np.radians(np.arange(0.0, 360.0, 2.0)), np.radians(np.arange(0.0, 360.0, 1.0)))
    s1 = patched.complete(sh1, minTli(scan1["solutions"]))
    v1 = patched.verify(s1)
    print(f"{np.isfinite(scan1['rp']).sum()} departure perigees on the grid, {len(scan1['solutions'])} exact transfers")
    describe("patched", s1, f", Sun angle {np.degrees(s1['phase']):.2f} deg, arrival Earth-Moon Jacobi "
             f"{v1['jacobi_em']:.4f}")  # fmt: skip

    # -------------------------------------------------------------- Stage 2
    printStage("Stage 2: BCR4BP, re-solved at the patched design's Sun angle")
    sh2 = bcr.shooter(C3_BLT, BLT_RANGE)
    s2 = bcr.solveNear(sh2, s1["phase"], s1["alpha"], s1["tof"])
    v2 = bcr.verify(sh2, s2)
    describe("BCR4BP", s2, f", Sun angle {np.degrees(s2['phase']):.2f} deg ({len(s2['candidates'])} transfers there)")
    u1 = bcr.flyUncorrected(patched.departureInBcr4bp(s1), s1["tof"] + 10.0)
    print(
        f"[BCR4BP] patched departure flown uncorrected: closest lunar approach {u1['closest_moon_alt'] / 1e3:,.0f} km"
    )

    def directAt(v_inf):
        try:
            d = fastest(bcr.solveNear(bcr.shooter(v_inf**2, DIRECT_RANGE), s2["phase"], 0.0)["candidates"])
        except RuntimeError:
            return None
        loi = tb.insertionDeltaV(v_inf**2, R_LLO, MU_MOON)
        return {**d, "v_inf": v_inf, "loi": loi, "total": d["dv_tli"] + loi}

    # total delta-V falls with v_inf down to the end of the direct family, where its two branches merge: bisect for it
    lo, hi = V_INF_MIN_BRACKET
    min_energy = directAt(hi)
    while hi - lo > 0.5:
        mid = 0.5 * (lo + hi)
        d = directAt(mid)
        lo, hi, min_energy = (lo, mid, d) if d is not None else (mid, hi, min_energy)
    direct = [min_energy] + [d for d in map(directAt, V_INF_DIRECT) if d is not None]
    best_direct = min(direct, key=lambda d: d["total"])
    print(f"[BCR4BP direct] the direct family ends at v_inf {min_energy['v_inf']:.1f} m/s (none below {lo:.1f}); "
          f"minimum-energy direct transfer: {min_energy['tof']:.2f} d, {min_energy['total']:.1f} m/s")  # fmt: skip
    print("[BCR4BP direct] " + ", ".join(f"v_inf {d['v_inf']:.0f}: {d['tof']:.2f} d, {d['total']:.0f} m/s"
                                        for d in direct))  # fmt: skip

    # -------------------------------------------------------------- Stage 3
    after = utcToJd(ARRIVAL_AFTER_UTC)
    jd3 = eph.arrivalEpoch(s2["phase"], after)
    printStage(
        f"Stage 3: DE440 ephemeris, arrival {jdToUtc(jd3)} UTC (Sun angle {np.degrees(s2['phase']) % 360:.2f} deg)"
    )
    sh3 = eph.shooter(eph.model(jd3), C3_BLT, BLT_RANGE)
    s3 = eph.solveNear(sh3, jd3, s2["alpha"], s2["tof"])
    s3["inc_leo"] = eph.leoInclination(sh3, s3)
    v3 = eph.verify(sh3, s3)
    describe("ephemeris", s3, f", arrival {jdToUtc(s3['phase'][0])} UTC, LEO inclination "
             f"{np.degrees(s3['inc_leo']):.2f} deg")  # fmt: skip
    u2 = eph.flyUncorrected(sh3.ode, eph.bcr4bpDeparture(sh3.ode, s2, s3["phase"][0]), s2["tof"] + 10.0)
    print(
        f"[ephemeris] BCR4BP departure flown uncorrected: closest lunar approach {u2['closest_moon_alt'] / 1e3:,.0f} km"
    )

    # -------------------------------------------------------------- Stage 4
    printStage("Stage 4: launch month and arrival tilt for a 28.5 deg parking orbit (due-east launch from KSC)")
    months = eph.launchMonths(s2["phase"], s2["alpha"], s2["tof"], after, C3_BLT, BLT_RANGE)
    s4 = None
    for m in months:  # the earliest month whose inclination the tilt trim reaches
        if abs(m["inc_leo"] - INC_LEO_KSC) > np.radians(5.0):
            continue
        try:
            s4 = eph.solveInclination(m["shooter"], m["sol"], INC_LEO_KSC)
        except RuntimeError:
            continue
        sh4 = m["shooter"]
        break
    if s4 is None:
        raise RuntimeError("no arrival month within a year reaches the KSC parking orbit inclination")
    v4 = eph.verify(sh4, s4)
    t_months = PrettyTable()
    t_months.field_names = ["Arrival (UTC)", "TOF [d]", "TLI dV [m/s]", "Natural LEO inclination [deg]"]
    for m in months:
        t_months.add_row([jdToUtc(m["jd"])[:16], f"{m['sol']['tof']:.2f}", f"{m['sol']['dv_tli']:.2f}",
                          f"{np.degrees(m['inc_leo']):.2f}"])  # fmt: skip
    print(t_months)
    describe("ephemeris + KSC", s4, f", arrival {jdToUtc(s4['phase'][0])} UTC, tilt {np.degrees(s4['tilt']):.2f} deg "
             f"(lunar orbit inclination {np.degrees(lunarInclination(s4['tilt'])):.1f} deg to the Earth-Moon plane), "
             f"LEO inclination {np.degrees(s4['inc_leo']):.4f} deg")  # fmt: skip

    shde = eph.shooter(sh4.ode, best_direct["v_inf"] ** 2, DIRECT_RANGE, name="Ephemeris direct")
    de = fastest(shooting.solveNear(shde, [(s4["phase"][0], 0.0)], 0.0)["candidates"])
    de = {**de, "loi": best_direct["loi"], "total": de["dv_tli"] + best_direct["loi"],
          "inc_leo": eph.leoInclination(shde, de)}  # fmt: skip
    describe("ephemeris direct", de, f", v_inf {best_direct['v_inf']:.0f} m/s")

    # -------------------------------------------------------------- Tables
    rows = [
        ("Patched CR3BPs", s1, v1, LOI_BLT, "planar"),
        ("BCR4BP", s2, v2, LOI_BLT, "planar"),
        ("Ephemeris", s3, v3, LOI_BLT, f"{np.degrees(s3['inc_leo']):.2f}"),
        ("Ephemeris + 28.5 deg LEO (KSC)", s4, v4, LOI_BLT, f"{np.degrees(s4['inc_leo']):.2f}"),
    ]
    table = PrettyTable()
    table.field_names = ["Transfer", "TOF [d]", "TLI dV [m/s]", "Departure C3 [km^2/s^2]", "LOI dV [m/s]",
                         "Total dV [m/s]", "Apogee [10^6 km]", "LEO inc. [deg]"]  # fmt: skip
    for label, s, v, loi, inc in rows:
        table.add_row([f"BLT, {label}", f"{s['tof']:.2f}", f"{s['dv_tli']:.2f}", f"{s['c3'] / 1e6:+.3f}", f"{loi:.1f}",
                       f"{s['dv_tli'] + loi:.1f}", f"{v['apogee'] / 1e9:.3f}", inc])  # fmt: skip
    for label, d, inc in (
        (f"Direct (min. energy), BCR4BP (v_inf {best_direct['v_inf']:.0f} m/s)", best_direct, "planar"),
        (
            f"Direct (min. energy), ephemeris (v_inf {best_direct['v_inf']:.0f} m/s)",
            de,
            f"{np.degrees(de['inc_leo']):.2f}",
        ),
    ):
        table.add_row([label, f"{d['tof']:.2f}", f"{d['dv_tli']:.2f}", f"{d['c3'] / 1e6:+.3f}", f"{d['loi']:.1f}",
                       f"{d['total']:.1f}", "-", inc])  # fmt: skip
    printStage("Summary")
    print(table)
    saving = best_direct["total"] - (s2["dv_tli"] + LOI_BLT)
    trade_note = (
        f"BCR4BP: the BLT needs {s2['dv_tli'] - best_direct['dv_tli']:+.1f} m/s of TLI and "
        f"{LOI_BLT - best_direct['loi']:+.1f} m/s of LOI against the minimum-energy direct transfer (the end of the "
        f"direct family, v_inf {best_direct['v_inf']:.1f} m/s, where its two branches merge), {saving:.0f} m/s less in "
        f"total, for {s2['tof']:.0f} instead of {best_direct['tof']:.1f} days of flight."
    )
    print(trade_note)

    verif = PrettyTable()
    verif.field_names = ["Model", "Perigee alt. change at 1e-13 [m]", "Lowest lunar alt. before the last day [km]",
                         "Jacobi drift (EM leg, SE leg)"]  # fmt: skip
    for label, _, v, _, _ in rows:
        drift = f"{v['jacobi_drift_em']:.1e}, {v['jacobi_drift_se']:.1e}" if "jacobi_drift_em" in v else "-"
        verif.add_row([label, f"{v['perigee_alt_change']:.1e}", f"{v['min_moon_alt'] / 1e3:,.0f}", drift])
    print("Verification: each solution re-integrated from its lunar arrival at 1e-13 to the solved departure time")
    print(verif)

    misses = PrettyTable()
    misses.field_names = ["Departure flown uncorrected", "In model", "Closest lunar approach alt. [km]"]
    misses.add_row(["Patched CR3BPs", "BCR4BP", f"{u1['closest_moon_alt'] / 1e3:,.0f}"])
    misses.add_row(["BCR4BP", "Ephemeris", f"{u2['closest_moon_alt'] / 1e3:,.0f}"])
    print(misses)

    # -------------------------------------------------------------- Figures
    legs1 = patched.trajectory(s1)
    t1_se = plots.daysSince(legs1["se"][:, -1], DAY / SE.tstar)
    traj2 = bcr.trajectory(sh2, s2)
    t2 = plots.daysSince(traj2[:, -1], DAY_EM)
    se2 = bcr.toSunEarth(np.column_stack([traj2[:, 0:6], traj2[:, 7]]), s2["phase"])
    eph_curves = []
    for label, key, sh, s in (("Ephemeris", "ephemeris", sh3, s3), ("Ephemeris + KSC LEO", "ksc", sh4, s4)):
        traj = eph.trajectory(sh, s)
        eph_curves.append({
            "label": label, "key": key, "sh": sh, "traj": traj, "t": plots.daysSince(traj[:, -1], sh.day),
            "se": sh.ode.rotating_axes_positions(traj, "SUN", "EARTH"),
            "moon_rel": sh.ode.rotating_axes_positions(traj, origin="MOON"),
        })  # fmt: skip
    curves = [
        {"label": "Patched CR3BPs", "color": plots.COLORS["patched"], "dash": "dash", "t": t1_se,
         "se": (legs1["se"][:, 0:3] - SE.P2) * AU, "moon_rel": (legs1["em"][:, 0:3] - EM.P2) * LD},
        {"label": "BCR4BP", "color": plots.COLORS["bcr4bp"], "dash": "dashdot", "t": t2, "se": se2[:, 0:3] * AU,
         "moon_rel": (traj2[:, 0:3] - BCR.P2EM) * LD},
    ] + [{"label": c["label"], "color": plots.COLORS[c["key"]], "t": c["t"], "se": c["se"], "moon_rel": c["moon_rel"]}
         for c in eph_curves]  # fmt: skip

    trajd = eph.trajectory(shde, de)
    ranges = [{**c, "r_earth": np.linalg.norm(c["se"], axis=1)} for c in curves] + [
        {"label": "Direct, ephemeris", "color": plots.COLORS["direct"], "t": plots.daysSince(trajd[:, -1], shde.day),
         "r_earth": np.linalg.norm(trajd[:, 0:3], axis=1) * shde.ode.lstar}
    ]  # fmt: skip
    final_traj = eph_curves[-1]["traj"]
    final = {
        "label": "Ephemeris + KSC LEO",
        "color": plots.COLORS["ksc"],
        "r": final_traj[:, 0:3] * sh4.ode.lstar,
        "moon": sh4.ode.body_state("MOON", final_traj[:, -1])[:, 0:3],
    }
    keys = ("patched", "bcr4bp", "ephemeris", "ksc")
    blts = [{"label": label, "color": plots.COLORS[k], "tof": s["tof"], "dv_tli": s["dv_tli"], "loi": LOI_BLT,
             "total": s["dv_tli"] + LOI_BLT} for (label, s, _, _, _), k in zip(rows, keys, strict=True)]  # fmt: skip
    month_rows = [{"date": jdToUtc(m["jd"])[:10], "inc_leo": m["inc_leo"], "jd": m["jd"]} for m in months]
    written = [
        *plots.figureFamilyMap(scan1, scan1["solutions"], [
            ("Patched design (lowest TLI)", s1["phase"], s1["alpha"], plots.COLORS["patched"], "diamond"),
            ("BCR4BP re-solve", s2["phase"], s2["alpha"], plots.COLORS["bcr4bp"], "star"),
        ], OUTPUT_DIR / "fig1_family_map"),
        *plots.figureSunEarth(curves, OUTPUT_DIR / "fig2_sun_earth_frame"),
        *plots.figureEphemeris(final, ranges, OUTPUT_DIR / "fig3_ephemeris"),
        *plots.figureTrade(direct, blts, month_rows, s4["phase"][0], OUTPUT_DIR / "fig4_trades"),
    ]  # fmt: skip
    print("\nFigures: " + ", ".join(f.name for f in written))

    # -------------------------------------------------------------- Markdown summary
    md = [
        "# Ballistic lunar transfer: model comparison",
        "",
        f"Parking orbit {H_LEO / 1e3:.0f} km circular; lunar arrival at a {H_LLO / 1e3:.0f} km periapsis with C3 = "
        f"{C3_BLT / 1e6:.1f} km^2/s^2 (retrograde; Earth-Moon Jacobi constant {v1['jacobi_em']:.4f}), inserted into a "
        f"{H_LLO / 1e3:.0f} km circular orbit (LOI {LOI_BLT:.1f} m/s). Each level is re-solved from the previous "
        "level's design.",
        "",
        tableToMarkdown(table),
        "",
        trade_note,
        "",
        "Arrival months with the design Sun angle (stage 4):",
        "",
        tableToMarkdown(t_months),
        "",
        f"Chosen arrival (the earliest month the arrival tilt can trim to 28.5 deg): {jdToUtc(s4['phase'][0])} UTC, "
        f"arrival velocity tilted {np.degrees(s4['tilt']):.2f} deg out of the Earth-Moon plane (a lunar orbit inclined "
        f"{np.degrees(lunarInclination(s4['tilt'])):.1f} deg to it) for a {np.degrees(s4['inc_leo']):.2f} deg parking "
        "orbit.",
        "",
        "Verification (each solution re-integrated from its lunar arrival at 1e-13):",
        "",
        tableToMarkdown(verif),
        "",
        "Lower-fidelity departures flown uncorrected in the next model:",
        "",
        tableToMarkdown(misses),
        "",
    ]
    (OUTPUT_DIR / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nWrote figures and summary.md to {OUTPUT_DIR} ({time.perf_counter() - t_start:.1f} s total)")


if __name__ == "__main__":
    main()
