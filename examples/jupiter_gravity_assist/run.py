"""
run.py

Earth-Mars-Earth-Jupiter (MEGA) gravity-assist transfer, from patched conics to a full ephemeris model, with all
maneuvers impulsive, in two flavors that differ only in the software that evaluates the DE440 ephemeris: spiceypy (the
NAIF SPICE toolkit) and ANISE (Nyx Space's Rust reimplementation of SPICE). This is the sequence Europa Clipper flies.

1. Patched conics with JPL's approximate planetary elements (no ephemeris file; shared by both flavors). A global
   search over launch dates in 2024-2025 and the three leg flight times finds the minimum total delta-V MEGA, and the
   design is compared with Clipper's dates. Porkchop plots of the legs and of a direct Earth-Jupiter transfer frame it.
2. Patched conics with DE440 (spiceypy or ANISE): the design is polished with the real planet states, and also solved
   with the Jupiter arrival held at Clipper's date (its tour fixed the arrival).
3. Full ephemeris model (Sun-centered, every planet a point mass, the Moon apart from the Earth): the flybys get their
   real radii and the planets pull all along the legs. ASSET multiple shooting between the periapses (PSIOPT): first
   the continuous trajectory nearest the patched-conic seed, then the minimum total delta-V. Verified by re-integrating
   every arc at 1e-13.

The flavors run in sequence (ANISE first, so the check that it never loads a SPICE kernel is meaningful), and their
results are compared at the end. Outputs go to examples/output/jupiter_gravity_assist/ (one folder per flavor).

Usage: python examples/jupiter_gravity_assist/run.py [--ephemeris spice|anise|both]
"""

import argparse
import time

import numpy as np
import patched_conic as pc
import plots
from ephemeris_stage import captureEccentricity, solve, summarize, verify
from mission import (
    CLIPPER,
    DAY,
    LABELS,
    OUTPUT_DIR,
    R_EARTH,
    R_JOI,
    R_JUPITER,
    R_MARS,
    R_MIN,
    R_PARK,
    SEQUENCE,
    ephemerisSource,
    gm,
)
from prettytable import PrettyTable

from astro_tools import two_body as tb
from astro_tools.interplanetary import approximatePlanetState, porkchopGrid
from astro_tools.utils.report import printStage, tableToMarkdown

SEARCH_UTC = ("2024-01-01T00:00:00", "2025-12-31T00:00:00")  # launch window of the global search
TOF_BOUNDS = ((60.0, 400.0), (200.0, 1000.0), (600.0, 2200.0))  # Earth-Mars, Mars-Earth, Earth-Jupiter (days)
SEED = 2
DIRECT_DEPARTURE_UTC = ("2024-05-01", "2024-11-01")  # the 2024 direct Earth-Jupiter opportunity
DIRECT_ARRIVAL_UTC = ("2025-09-01", "2028-09-01")
NOTES = [
    "- All maneuvers are impulsive: departure from a 185 km circular parking orbit, a tangential burn at each flyby "
    "periapsis (zero in every optimum: the flybys are ballistic), and JOI at 11.27 R_J into a 203-day orbit.",
    "- Europa Clipper flew this sequence (launch 14 Oct 2024; Mars 1 Mar 2025 at 884 km; Earth 3 Dec 2026 at a "
    "planned 3,140-3,450 km; JOI 11 Apr 2030). With the arrival held at Clipper's date the patched-conic design "
    "launches on 18 Oct and flies by Mars on 1 Mar at the 450 km altitude floor (an active constraint), and the full "
    "ephemeris design puts the Earth flyby inside Clipper's planned altitudes; with a free arrival the optimum arrives "
    "about two months later for a smaller total.",
    "- Clipper's published deterministic JOI is 900 m/s, as a 6.1 h finite burn after a 200 km Ganymede flyby 15 h "
    "before; the impulsive JOI here, without the Ganymede flyby, is about 1.33-1.39 km/s.",
    "- The Mars and Jupiter flybys are modeled about the system barycenters (DE440s holds no Mars or Jupiter body "
    "centers); Jupiter's center is within ~200 km of its barycenter.",
    "- In the full ephemeris model the departure and capture planes stay where the seed put them (nearest the Earth's "
    "and Jupiter's equators): rotating either about its asymptote barely changes the delta-V. The parking orbit "
    "inclination therefore equals the departure asymptote declination.",
    "- The spiceypy and ANISE flavors read the same kernel (de440s.bsp) with the same constants (gm_de440.tpc); their "
    "body states agree to millimeters, so their designs agree to the optimizer tolerances (the stage 2 epochs differ "
    "by up to minutes because the patched-conic optimum is flat in launch time, while their totals agree to "
    "micrometers per second; the stage 3 results agree to centimeters and 1e-3 mm/s).",
]


def designRow(label, d, utc):
    """Table row of a patched-conic design."""
    alt = [(fb["rp"] - r) / 1.0e3 for fb, r in zip(d["flybys"], (R_MARS, R_EARTH), strict=True)]
    return [
        label,
        *(utc(j)[:10] for j in d["jd"]),
        f"{d['c3'] / 1e6:.2f}",
        f"{alt[0]:,.0f}",
        f"{alt[1]:,.0f}",
        f"{abs(d['dv']['mars']):.1f}",
        f"{abs(d['dv']['earth']):.1f}",
        f"{d['dv']['departure']:,.1f}",
        f"{d['dv']['joi']:,.1f}",
        f"{d['dv']['total']:,.1f}",
    ]


def designTable():
    """Return an empty table of patched-conic designs."""
    return PrettyTable(
        [
            "Design",
            "Launch",
            "Mars flyby",
            "Earth flyby",
            "Jupiter arrival",
            "C3 [km^2/s^2]",
            "Mars alt [km]",
            "Earth alt [km]",
            "Mars dV [m/s]",
            "Earth dV [m/s]",
            "Departure dV [m/s]",
            "JOI [m/s]",
            "Total [m/s]",
        ]
    )


def directTransfer(state, jd_dep, jd_arr):
    """Porkchop of a direct Earth-Jupiter transfer and its minimum total delta-V (departure burn + JOI)."""
    grid = porkchopGrid(
        lambda jd: state("EARTH", jd), lambda jd: state("JUPITER BARYCENTER", jd), jd_dep, jd_arr, gm("SUN")
    )
    mu_e, mu_j = gm("EARTH"), gm("JUPITER BARYCENTER")
    dv_dep = np.sqrt(grid["c3"] + 2.0 * mu_e / R_PARK) - np.sqrt(mu_e / R_PARK)
    dv_joi = tb.insertionDeltaV(grid["v_inf_arr_mag"] ** 2, R_JOI, mu_j, ecc=captureEccentricity())
    total = dv_dep + dv_joi
    i, j = np.unravel_index(np.nanargmin(total), total.shape)
    best = {
        "jd": (jd_dep[i], jd_arr[j]),
        "c3": grid["c3"][i, j],
        "dv": {"departure": dv_dep[i, j], "joi": dv_joi[i, j]},
        "total": total[i, j],
        "tof": grid["tof_days"][i, j],
    }
    return grid, best


def runFlavor(flavor, d1, log):
    """Stages 2 and 3 with one ephemeris flavor."""
    out = {}
    src = ephemerisSource(flavor)
    utc = src.jd_to_utc
    state = lambda b, jd: src.state(b, jd, observer="SUN")  # noqa: E731
    e_cap = captureEccentricity()
    lo, hi = (src.utc_to_jd(u) for u in SEARCH_UTC)
    bounds = [(lo, hi), *TOF_BOUNDS]

    # -------------------------------------------------------------- Stage 2
    printStage(f"Stage 2 [{src.name}]: patched conics, DE440")
    t0 = time.perf_counter()
    p2 = pc.MgaProblem(state, R_JOI, e_cap, R_MIN)
    d2 = pc.optimize(p2, bounds, x0=d1["x"])
    clipper_jd = [src.utc_to_jd(CLIPPER[k]) for k in ("launch", "mars", "earth", "jupiter")]
    x_clip = np.r_[clipper_jd[0], np.diff(clipper_jd)]
    d2_fixed = pc.optimize(p2, bounds, x0=x_clip, arrival_jd=clipper_jd[3])
    d2_clip = p2.evaluate(x_clip, penalize=False)
    out["stage2_time"] = time.perf_counter() - t0
    table = designTable()
    table.add_row(designRow("Minimum total dV", d2, utc))
    table.add_row(designRow("Arrival held at Clipper's", d2_fixed, utc))
    table.add_row(designRow("At Clipper's dates", d2_clip, utc))
    print(table)
    log.append((f"Stage 2 ({src.name})", table))
    jd_d = np.linspace(*(src.utc_to_jd(u) for u in DIRECT_DEPARTURE_UTC), 300)
    jd_a = np.linspace(*(src.utc_to_jd(u) for u in DIRECT_ARRIVAL_UTC), 300)
    direct_grid, direct = directTransfer(state, jd_d, jd_a)
    td = PrettyTable(["Design", "Launch", "Jupiter arrival", "C3 [km^2/s^2]", "Departure dV [m/s]", "JOI [m/s]",
                      "Total [m/s]", "MEGA saves [m/s]"])  # fmt: skip
    td.add_row(["Direct transfer, 2024 opportunity", utc(direct["jd"][0])[:10], utc(direct["jd"][1])[:10],
                f"{direct['c3'] / 1e6:.2f}", f"{direct['dv']['departure']:,.1f}", f"{direct['dv']['joi']:,.1f}",
                f"{direct['total']:,.1f}", f"{direct['total'] - d2['dv']['total']:,.1f}"])  # fmt: skip
    print(td)
    log.append((f"Direct transfer for comparison ({src.name}, patched conics)", td))

    # -------------------------------------------------------------- Stage 3
    printStage(f"Stage 3 [{src.name}]: full ephemeris model (Sun-centered DE440 point masses), ASSET multiple shooting")
    t0 = time.perf_counter()
    r3 = solve(src, d2)
    print(
        f"[ephemeris] minimum total dV chain solved ({r3['optimizations']} trust-region optimizations, "
        f"{time.perf_counter() - t0:.1f} s)",
        flush=True,
    )
    s_feas = summarize(r3["chain"], r3["feasible"])
    s3 = summarize(r3["chain"], r3["nodes"])
    v3 = verify(r3["chain"], r3["z"])
    print(f"[ephemeris] verified ({time.perf_counter() - t0:.1f} s)", flush=True)
    r3c = solve(src, d2_fixed, fixed_epochs=(3,))  # Jupiter arrival held at Clipper's epoch
    print(
        f"[ephemeris] Clipper-arrival chain solved ({r3c['optimizations']} trust-region optimizations, "
        f"{time.perf_counter() - t0:.1f} s)",
        flush=True,
    )
    s3c = summarize(r3c["chain"], r3c["nodes"])
    v3c = verify(r3c["chain"], r3c["z"])
    out["stage3_time"] = time.perf_counter() - t0
    t3 = PrettyTable(
        [
            "Trajectory",
            "Launch",
            "Mars periapsis",
            "Earth periapsis",
            "Jupiter periapsis",
            "C3 [km^2/s^2]",
            "Mars alt [km]",
            "Earth alt [km]",
            "Mars dV [m/s]",
            "Earth dV [m/s]",
            "Departure dV [m/s]",
            "JOI [m/s]",
            "Total [m/s]",
        ]
    )
    for label, s in (("Nearest the seed", s_feas), ("Minimum total dV", s3),
                     ("Arrival held at Clipper's", s3c)):  # fmt: skip
        t3.add_row(
            [
                label,
                *(utc(j)[:16] for j in s["jd"]),
                f"{s['c3'] / 1e6:.2f}",
                f"{s['altitude'][1] / 1e3:,.0f}",
                f"{s['altitude'][2] / 1e3:,.0f}",
                f"{abs(s['dv']['mars']):.2f}",
                f"{abs(s['dv']['earth']):.2f}",
                f"{s['dv']['departure']:,.2f}",
                f"{s['dv']['joi']:,.2f}",
                f"{s['dv']['total']:,.2f}",
            ]
        )
    print(t3)
    print(
        f"[ephemeris] departure asymptote declination {s3['dla']:.2f} deg; parking orbit inclination "
        f"{s3['inclination']:.2f} deg to the J2000 equator"
    )
    print(
        f"[ephemeris] re-integrated at 1e-13: largest leg mismatch {v3['defect_pos']:.2f} m, "
        f"{v3['defect_vel'] * 1e3:.4f} mm/s; closest approach altitudes: "
        + ", ".join(f"{lab} {alt / 1e3:,.1f} km" for lab, alt in zip(LABELS, v3["closest"], strict=True))
    )
    print(f"[ephemeris] arrival held at Clipper's: largest leg mismatch {v3c['defect_pos']:.2f} m; flyby altitudes "
          f"Mars {v3c['closest'][1] / 1e3:,.1f} km, Earth {v3c['closest'][2] / 1e3:,.1f} km (Clipper: Mars "
          f"{CLIPPER['mars_altitude_km']:,.0f} km, Earth {CLIPPER['earth_altitude_km'][0]:,.0f}-"
          f"{CLIPPER['earth_altitude_km'][1]:,.0f} km planned)")  # fmt: skip
    log.append((f"Stage 3 ({src.name})", t3))
    if flavor == "anise":
        import spiceypy

        out["spice_kernels_loaded"] = spiceypy.ktotal("ALL")
        print(f"[ANISE] SPICE kernels loaded in this process so far: {out['spice_kernels_loaded']}")
    out.update(src=src, d2=d2, d2_fixed=d2_fixed, d2_clip=d2_clip, r3=r3, s3=s3, s_feas=s_feas, v3=v3, r3c=r3c,
               s3c=s3c, v3c=v3c, direct=direct, direct_grid=direct_grid, direct_axes=(jd_d, jd_a))  # fmt: skip
    return out


def main():
    """Run every stage of every flavor, compare the flavors, and write the figures and summary."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    parser.add_argument("--ephemeris", choices=("spice", "anise", "both"), default="both")
    flavors = {"both": ("anise", "spice"), "spice": ("spice",), "anise": ("anise",)}[parser.parse_args().ephemeris]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log = []

    # -------------------------------------------------------------- Stage 1
    printStage("Stage 1: patched conics, JPL approximate planetary elements (no ephemeris file)")
    t0 = time.perf_counter()
    first = ephemerisSource(flavors[0])  # epochs and dates only
    lo, hi = (first.utc_to_jd(u) for u in SEARCH_UTC)
    p1 = pc.MgaProblem(lambda b, jd: approximatePlanetState(b, jd), R_JOI, captureEccentricity(), R_MIN)
    d1 = pc.optimize(p1, [(lo, hi), *TOF_BOUNDS], seed=SEED)
    clipper_jd = [first.utc_to_jd(CLIPPER[k]) for k in ("launch", "mars", "earth", "jupiter")]
    d1_clip = p1.evaluate(np.r_[clipper_jd[0], np.diff(clipper_jd)], penalize=False)
    table = designTable()
    table.add_row(designRow("Global minimum (2024-2025 launch)", d1, first.jd_to_utc))
    table.add_row(designRow("At Clipper's dates", d1_clip, first.jd_to_utc))
    print(table)
    print(
        f"[analytic] global search {time.perf_counter() - t0:.1f} s; Clipper: launch 2024-10-14, Mars 2025-03-01 "
        f"({CLIPPER['mars_altitude_km']:.0f} km), Earth 2026-12-03, Jupiter 2030-04-11"
    )
    log.append(("Stage 1 (analytic ephemeris)", table))

    results = {f: runFlavor(f, d1, log) for f in flavors}

    if len(flavors) == 2:
        printStage("Flavor comparison: ANISE vs spiceypy (same kernels, same constants)")
        a, s = results["anise"], results["spice"]
        cmp = PrettyTable(["Quantity", "ANISE", "spiceypy", "Difference"])
        for label, fa, fs, scale, unit in (
            ("Stage 2 launch epoch", a["d2"]["jd"][0], s["d2"]["jd"][0], DAY, "s"),
            ("Stage 2 total dV", a["d2"]["dv"]["total"], s["d2"]["dv"]["total"], 1.0e3, "mm/s"),
            ("Stage 3 launch epoch", a["s3"]["jd"][0], s["s3"]["jd"][0], DAY, "s"),
            ("Stage 3 Jupiter periapsis epoch", a["s3"]["jd"][3], s["s3"]["jd"][3], DAY, "s"),
            ("Stage 3 Earth flyby altitude", a["s3"]["altitude"][2], s["s3"]["altitude"][2], 1.0, "m"),
            ("Stage 3 total dV", a["s3"]["dv"]["total"], s["s3"]["dv"]["total"], 1.0e3, "mm/s"),
        ):
            cmp.add_row([label, f"{fa:.6f}", f"{fs:.6f}", f"{(fa - fs) * scale:.3e} {unit}"])
        print(cmp)
        log.append(("Flavor comparison", cmp))

    # -------------------------------------------------------------- Figures
    for flavor, res in results.items():
        writeFigures(flavor, res, d1)

    # -------------------------------------------------------------- Markdown summary
    lines = ["# Earth-Mars-Earth-Jupiter gravity assist", ""]
    for title, t in log:
        lines += [f"## {title}", "", tableToMarkdown(t), ""]
    lines += ["## Notes", "", *NOTES, ""]
    (OUTPUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSummary: {OUTPUT_DIR / 'summary.md'}")


def writeFigures(flavor, res, d1):
    """All figures of one flavor."""
    src = res["src"]
    folder = OUTPUT_DIR / flavor
    folder.mkdir(parents=True, exist_ok=True)
    state = lambda b, jd: src.state(b, jd, observer="SUN")  # noqa: E731
    iso = lambda jd: np.array([src.jd_to_utc(j)[:10] for j in np.atleast_1d(jd)])  # noqa: E731
    d2, s3 = res["d2"], res["s3"]
    clip = [src.utc_to_jd(CLIPPER[k]) for k in ("launch", "mars", "earth", "jupiter")]

    # porkchops
    jd_l = np.linspace(src.utc_to_jd("2024-08-15"), src.utc_to_jd("2025-01-15"), 200)
    jd_m = np.linspace(src.utc_to_jd("2024-12-15"), src.utc_to_jd("2025-08-01"), 200)
    em = porkchopGrid(lambda jd: state("EARTH", jd), lambda jd: state("MARS BARYCENTER", jd), jd_l, jd_m, gm("SUN"))
    jd_e = np.linspace(src.utc_to_jd("2026-06-01"), src.utc_to_jd("2027-06-01"), 200)
    jd_j = np.linspace(src.utc_to_jd("2029-01-01"), src.utc_to_jd("2031-06-01"), 200)
    ej = porkchopGrid(lambda jd: state("EARTH", jd), lambda jd: state("JUPITER BARYCENTER", jd), jd_e, jd_j, gm("SUN"))
    jd_d, jd_a = res["direct_axes"]
    direct, best = res["direct_grid"], res["direct"]
    em_c3 = np.where(em["c3"] / 1e6 < 60.0, em["c3"] / 1e6, np.nan)  # clip the 180 deg ridge
    ej_v = np.where(ej["v_inf_dep_mag"] / 1e3 < 14.0, ej["v_inf_dep_mag"] / 1e3, np.nan)
    d_c3 = np.where(direct["c3"] / 1e6 < 130.0, direct["c3"] / 1e6, np.nan)
    marks_em = [
        ("Europa Clipper", iso(clip[0])[0], iso(clip[1])[0], plots.COLORS["clipper"], "diamond"),
        ("DE440 patched-conic design", iso(d2["jd"][0])[0], iso(d2["jd"][1])[0], plots.COLORS["de440"], "star"),
        ("Full ephemeris design", iso(s3["jd"][0])[0], iso(s3["jd"][1])[0], plots.COLORS["ephemeris"], "circle"),
    ]
    marks_ej = [
        ("Europa Clipper", iso(clip[2])[0], iso(clip[3])[0], plots.COLORS["clipper"], "diamond"),
        ("DE440 patched-conic design", iso(d2["jd"][2])[0], iso(d2["jd"][3])[0], plots.COLORS["de440"], "star"),
        ("Full ephemeris design", iso(s3["jd"][2])[0], iso(s3["jd"][3])[0], plots.COLORS["ephemeris"], "circle"),
    ]
    marks_d = [
        (
            "Direct transfer, minimum total dV",
            iso(best["jd"][0])[0],
            iso(best["jd"][1])[0],
            plots.COLORS["direct"],
            "square",
        )
    ]
    panels = [
        {
            "title": "Earth to Mars: launch C3 [km²/s²]",
            "x": iso(jd_l),
            "y": iso(jd_m),
            "z": em_c3,
            "levels": (8, 60, 4),
            "name": "launch C3",
            "units": "km²/s²",
            "tof": em["tof_days"],
            "tof_levels": (60, 400, 30),
            "marks": marks_em,
        },
        {
            "title": "Earth flyby to Jupiter: v∞ at Earth [km/s]",
            "x": iso(jd_e),
            "y": iso(jd_j),
            "z": ej_v,
            "levels": (8, 14, 0.5),
            "name": "v∞ leaving Earth",
            "units": "km/s",
            "format": ".1f",
            "tof": ej["tof_days"],
            "tof_levels": (600, 1800, 100),
            "marks": marks_ej,
        },
        {
            "title": "Direct Earth to Jupiter (2024): launch C3 [km²/s²]",
            "x": iso(jd_d),
            "y": iso(jd_a),
            "z": d_c3,
            "levels": (76, 130, 3),
            "name": "launch C3 (direct)",
            "units": "km²/s²",
            "tof": direct["tof_days"],
            "tof_levels": (300, 1600, 100),
            "marks": marks_d,
        },
    ]
    written = list(plots.figurePorkchops(panels, folder / "fig1_porkchops"))

    # trajectories: the patched-conic levels as Lambert arcs, the full ephemeris level from its arcs
    levels = []
    for key, label, d, dash in (
        ("analytic", "Patched conics, analytic ephemeris", d1, "dot"),
        ("de440", "Patched conics, DE440", d2, "dash"),
    ):
        r, t = lambertArcs(d)
        levels.append({"label": label, "color": plots.COLORS[key], "dash": dash, "r": r, "t": t})
    arcs = np.vstack(res["v3"]["arcs"])
    ode = res["r3"]["ode"]
    t_launch = s3["jd"][0]
    levels.append(
        {
            "label": "Full ephemeris model",
            "color": plots.COLORS["ephemeris"],
            "width": 2.5,
            "r": arcs[:, 0:3] * ode.lstar,
            "t": ode.jd(arcs[:, 6]) - t_launch,
        }
    )
    span = np.linspace(s3["jd"][0], s3["jd"][3], 3000)
    jup = np.linspace(s3["jd"][3] - 4333.0, s3["jd"][3], 3000)
    planets = {
        "EARTH": state("EARTH", np.linspace(s3["jd"][0], s3["jd"][0] + 366.0, 800))[:, 0:3],
        "MARS BARYCENTER": state("MARS BARYCENTER", np.linspace(s3["jd"][1] - 700, s3["jd"][1], 1200))[:, 0:3],
        "JUPITER BARYCENTER": state("JUPITER BARYCENTER", jup)[:, 0:3],
    }
    del span
    enc = [
        (f"{lab} {src.jd_to_utc(j)[:10]}", state(b, j)[0:3] + nd["r"], plots.PLANET_COLORS[b])
        for lab, j, b, nd in zip(LABELS, s3["jd"], SEQUENCE, res["r3"]["nodes"], strict=True)
    ]
    written += plots.figureTrajectory(levels, planets, enc, folder / "fig2_trajectory")
    written += plots.figureTrajectory3d(
        arcs[:, 0:3] * ode.lstar, ode.jd(arcs[:, 6]) - t_launch, planets, enc, folder / "fig5_trajectory_3d"
    )

    # encounters
    fl = []
    windows = (
        ("Earth departure", 0, 6.0, 1.0e6, "10³ km", 40.0),
        ("Mars flyby", 1, 12.0, 1.0e6, "10³ km", 40.0),
        ("Earth flyby", 2, 6.0, 1.0e6, "10³ km", 60.0),
        ("Jupiter arrival", 3, 120.0, R_JUPITER, "R_J", 40.0),
    )
    nodes = res["r3"]["nodes"]
    for title, k, hours, scale, units, half in windows:
        mask = np.abs(ode.jd(arcs[:, 6]) - s3["jd"][k]) * 24.0 <= hours
        part = arcs[mask]
        rel = part[:, 0:3] * ode.lstar - ode.body_state(SEQUENCE[k], part[:, 6])[:, 0:3]
        fl.append(
            {
                "title": f"{title}, {src.jd_to_utc(s3['jd'][k])[:16]} UTC",
                "body": SEQUENCE[k],
                "body_label": title.split()[0],
                "r": rel,
                "t": (ode.jd(part[:, 6]) - s3["jd"][k]) * 24.0,
                "rp": nodes[k]["r"],
                "h": np.cross(nodes[k]["r"], nodes[k]["v"]),
                "scale": scale,
                "units": units,
                "half_width": half,
                **({"label": f"periapsis, {np.linalg.norm(nodes[k]['r']) / R_JUPITER:.2f} R_J"} if k == 3 else {}),
            }
        )
    written += plots.figureFlybys(fl[1:], folder / "fig3_encounters")

    rows = [
        {"label": "Patched conics<br>analytic", "dv": d1["dv"]},
        {"label": "Patched conics<br>DE440", "dv": d2["dv"]},
        {"label": "Full ephemeris", "dv": s3["dv"]},
        {"label": "Direct transfer<br>(patched conics)", "dv": best["dv"]},
    ]
    written += plots.figureBudget(rows, CLIPPER["joi_dv"], folder / "fig4_delta_v")
    print(f"\nFigures ({flavor}): " + ", ".join(f.name for f in written))


def lambertArcs(d, n=400):
    """Heliocentric positions (m) and days since launch along a patched-conic design's Lambert legs."""
    rs, ts = [], []
    mu = gm("SUN")
    for k, leg in enumerate(d["legs"]):
        x0 = np.r_[d["states"][k][0:3], leg["v1"]]
        tof = (d["jd"][k + 1] - d["jd"][k]) * DAY
        for dt in np.linspace(0.0, tof, n):
            rs.append(tb.keplerPropagate(x0, dt, mu)[0:3])
            ts.append(d["jd"][k] - d["jd"][0] + dt / DAY)
    return np.array(rs), np.array(ts)


if __name__ == "__main__":
    main()
