"""
run.py

Lunar free return trajectory design, from patched conics to a full ephemeris trajectory.

Run from anywhere (requires the package installed with the examples extra; downloads ~33 MB of NAIF kernels on the
first run into examples/data/kernels/):

    python examples/lunar_free_return/run.py

Design: depart a 185 km circular parking orbit with one impulsive, tangential TLI burn, fly behind the Moon at 250 km
altitude, and return to the Earth entry interface (121.92 km altitude) at a -6.5 deg flight path angle with no further
maneuvers. Each fidelity level seeds the next:

1. Patched conics (planar): Earth two-body + lunar sphere of influence, circular Moon orbit.
2. CR3BP (planar): ASSET multi-phase collocation seeded by the patched conic.
3. Ephemeris (DE440, J2000), adding one effect at a time, each warm-started from the previous solution:
   a. Earth + Moon point masses (the real, eccentric and inclined lunar orbit)
   b. + Sun point mass
   c. + Earth J2
4. Operational design: + parking orbit inclination of 28.5 deg (due-east launch from Kennedy Space Center), with the
   remaining freedom used to minimize TLI delta-V.

Outputs (examples/output/lunar_free_return/): four interactive Plotly figures (HTML, plus PNG when the optional kaleido
exporter is installed) and summary.md.
"""

import time

import cr3bp_stage
import ephemeris_stage
import numpy as np
import patched_conic
import plots
from mission import (
    DAY,
    H_ENTRY,
    H_LEO,
    H_PERILUNE,
    INC_LEO_KSC,
    KERNEL_DIR,
    LD,
    MU_EARTH,
    OUTPUT_DIR,
    R_LEO,
    TLI_EPOCH_UTC,
    V_LEO,
)
from prettytable import PrettyTable

from astro_tools import two_body as tb
from astro_tools.utils.spice import furnishKernels, jdToUtc, utcToJd


def closestLunar(out):
    """Closest lunar approach altitude as text (an impact has no meaningful closest approach)."""
    return "surface impact" if out["impact"] == "Moon" else f"{out['perilune_alt'] / 1e3:,.0f}"


def describeOutcome(out):
    """One-line description of an uncorrected flight."""
    if out["impact"] == "Moon":
        return "impacts the Moon"
    if out["entry_fpa"] is not None:
        return f"reaches entry interface at {np.degrees(out['entry_fpa']):.1f} deg FPA (target -6.5, corridor ~ +/-1)"
    return f"misses Earth, perigee altitude {out['return_perigee_alt'] / 1e3:,.0f} km"


def toMarkdown(table):
    """Render a PrettyTable as a GitHub-flavored Markdown table."""
    lines = ["| " + " | ".join(table.field_names) + " |", "|" + "---|" * len(table.field_names)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.rows]
    return "\n".join(lines)


def stage(name):
    """Print a stage banner."""
    print(f"\n{'=' * 100}\n{name}\n{'=' * 100}")


def main():
    """Run every fidelity level, print the comparison tables, and write the figures and summary."""
    t_start = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    furnishKernels(KERNEL_DIR, download=True)

    dv_h, _, tof_h = tb.hohmannTransfer(R_LEO, LD, MU_EARTH)
    print(
        f"Reference: Hohmann transfer 185 km LEO -> {LD / 1e3:,.0f} km: dV1 = {dv_h:.1f} m/s, TOF = {tof_h / DAY:.2f} d"
    )

    # -------------------------------------------------------------- Stage 1
    stage("Stage 1: patched conics (planar, circular Moon orbit)")
    pc = patched_conic.solve()
    pc_legs = patched_conic.sample(pc)

    # -------------------------------------------------------------- Stage 2
    stage("Stage 2: planar CR3BP (ASSET collocation seeded by the patched conic)")
    cr = cr3bp_stage.solve(pc, pc_legs, verbose=False)
    print(
        f"[CR3BP] converged = {cr['converged']}, dV_TLI = {cr['dv_tli']:.2f} m/s, "
        f"TOF to perilune = {cr['t_peri'] / DAY:.4f} d, TOF to EI = {cr['t_ei'] / DAY:.4f} d"
    )
    v = cr["verification"]
    print(
        f"[CR3BP] verification (integrated from perilune): TLI alt err {v['tli_alt_err']:.2e} m, "
        f"EI alt err {v['ei_alt_err']:.2e} m, EI FPA err {v['ei_fpa_err_deg']:.1e} deg"
    )
    pc_tli_rot = cr["guess"]["outbound"][0]
    pc_uncorrected = cr3bp_stage.flyUncorrected(cr["ode"], pc_tli_rot, 8 * DAY)
    print(f"[CR3BP] patched-conic TLI flown uncorrected: {describeOutcome(pc_uncorrected)}")

    # -------------------------------------------------------------- Stages 3-4
    jd_tli = utcToJd(TLI_EPOCH_UTC)
    variants = [
        ("Ephemeris: Earth + Moon", {"bodies": ("MOON",)}, {}),
        ("Ephemeris: + Sun", {"bodies": ("MOON", "SUN")}, {}),
        ("Ephemeris: + Earth J2", {"bodies": ("MOON", "SUN"), "j2": True}, {}),
        (
            "Ephemeris: + 28.5 deg LEO (KSC), min dV",
            {"bodies": ("MOON", "SUN"), "j2": True},
            {"inclination": INC_LEO_KSC, "minimize_dv": True},
        ),
    ]
    eph = []
    guess = None
    eph_uncorrected = None
    for i, (label, model_kw, solve_kw) in enumerate(variants):
        stage(f"Stage {3 if i < 3 else 4}: {label}")
        model = ephemeris_stage.EphemerisModel(jd_tli, **model_kw)
        if guess is None:
            guess = ephemeris_stage.cr3bpToGuess(model, [cr["phase1"], cr["phase2"]])
        res = ephemeris_stage.solve(model, guess, verbose=True, **solve_kw)
        if not res["converged"]:
            raise RuntimeError(f"{label} did not converge")
        eph.append((label, res))
        guess = [res["phase1"], res["phase2"]]
        if i == 1:
            x0 = ephemeris_stage.cr3bpTliToEphemeris(model, cr["phase1"][0])
            eph_uncorrected = ephemeris_stage.flyUncorrected(model, x0, 8 * DAY)
            eph_uncorrected["model"] = model
            print(
                f"[ephemeris] CR3BP TLI (same burn, rotated into the real Earth-Moon axes) flown uncorrected: "
                f"closest lunar approach {eph_uncorrected['perilune_alt'] / 1e3:,.0f} km alt., "
                f"{describeOutcome(eph_uncorrected)}"
            )

    final = eph[-1][1]
    print(
        f"\nTLI epoch: {jdToUtc(jd_tli)} UTC | perilune: {jdToUtc(final['jd_peri'])} UTC | "
        f"entry interface: {jdToUtc(final['jd_ei'])} UTC"
    )
    print(
        f"Moon at flyby: {final['moon_distance'] / 1e3:,.0f} km from Earth, declination "
        f"{np.degrees(final['moon_declination']):.2f} deg"
    )

    # -------------------------------------------------------------- Summary table
    rows = [
        {"label": "Patched conics", **pc, "inc_leo": np.nan},
        {"label": "CR3BP", **cr, "inc_leo": np.nan},
    ] + [{"label": label, **res} for label, res in eph]
    cr_dv = cr["dv_tli"]
    table = PrettyTable()
    table.field_names = [
        "Model",
        "TLI dV [m/s]",
        "vs CR3BP [m/s]",
        "TOF perilune [d]",
        "TOF entry [d]",
        "Perilune alt [km]",
        "v_inf Moon [m/s]",
        "Perilune speed [m/s]",
        "Earth-Moon dist. [km]",
        "LEO inc. [deg]",
        "Entry FPA [deg]",
        "Entry speed [m/s]",
    ]
    for r in rows:
        table.add_row(
            [
                r["label"],
                f"{r['dv_tli']:.2f}",
                f"{r['dv_tli'] - cr_dv:+.2f}",
                f"{r['t_peri'] / DAY:.3f}",
                f"{r['t_ei'] / DAY:.3f}",
                f"{r['perilune_alt'] / 1e3:.3f}",
                f"{r['v_inf']:.1f}",
                f"{r['perilune_speed']:.1f}",
                f"{r['moon_distance'] / 1e3:,.0f}",
                "planar" if np.isnan(r["inc_leo"]) else f"{np.degrees(r['inc_leo']):.2f}",
                f"{np.degrees(r['fpa_ei']):.4f}",
                f"{r['entry_speed']:.1f}",
            ]
        )
    stage("Summary")
    print(table)
    j2_note = "J2 models: TLI dV is measured from the local J2 circular speed at the TLI point " + ", ".join(
        f"({label}: v_circ = {res['v_circ']:.2f} m/s at {np.degrees(res['tli_latitude']):.2f} deg latitude, "
        f"{res['dv_tli_kepler_ref']:.2f} m/s from the Keplerian {V_LEO:.2f} m/s)"
        for label, res in eph
        if res["model"].j2
    )
    print(j2_note)

    misses = PrettyTable()
    misses.field_names = ["Solution flown uncorrected", "In model", "Closest lunar alt. [km]", "Outcome"]
    misses.add_row(["Patched-conic TLI", "CR3BP", closestLunar(pc_uncorrected), describeOutcome(pc_uncorrected)])
    misses.add_row(
        ["CR3BP TLI", "Ephemeris (Earth+Moon+Sun)", closestLunar(eph_uncorrected), describeOutcome(eph_uncorrected)]
    )
    print(misses)

    verif = PrettyTable()
    verif.field_names = ["Model", "TLI alt. err [m]", "TLI FPA [deg]", "EI alt. err [m]", "EI FPA err [deg]"]
    for label, res in [("CR3BP", cr)] + eph:
        v = res["verification"]
        verif.add_row(
            [
                label,
                f"{v['tli_alt_err']:.1e}",
                f"{v['tli_fpa_deg']:.1e}",
                f"{v['ei_alt_err']:.1e}",
                f"{v['ei_fpa_err_deg']:.1e}",
            ]
        )
    print("Verification: each converged solution integrated outward from its perilune state")
    print(verif)

    # -------------------------------------------------------------- Figures
    pcc = plots.patchedConicCurves(pc, pc_legs)
    curves = [
        {
            "label": "Patched conics",
            "t": pcc["t"],
            "r_earth": np.linalg.norm(pcc["inertial"], axis=1),
            "r_moon": np.linalg.norm(pcc["moon_rot"], axis=1),
        }
    ]
    dense_cr = plots.densifyAsset(cr["ode"], cr["phase1"], cr["phase2"])
    er, t_cr = plots.cr3bpEarthRot(dense_cr)
    curves.append(
        {
            "label": "CR3BP",
            "t": t_cr,
            "r_earth": np.linalg.norm(er, axis=1),
            "r_moon": np.linalg.norm(plots.cr3bpMoonRot(dense_cr), axis=1),
        }
    )
    for label, res in eph:
        dense = plots.densifyAsset(res["model"].ode, res["phase1"], res["phase2"], n=2500)
        rot = plots.ephemerisRot(res["model"], dense[::2])
        curves.append(
            {
                "label": label,
                "t": rot["t"],
                "r_earth": np.linalg.norm(rot["inertial"], axis=1),
                "r_moon": np.linalg.norm(rot["moon_rot"], axis=1),
            }
        )

    written = [
        *plots.figurePatchedConic(pc, pc_legs, OUTPUT_DIR / "fig1_patched_conic"),
        *plots.figureCr3bp(pc, pc_legs, cr, pc_uncorrected, OUTPUT_DIR / "fig2_cr3bp"),
        *plots.figureEphemeris(cr, eph, eph_uncorrected, OUTPUT_DIR / "fig3_ephemeris"),
        *plots.figureComparison(rows, curves, OUTPUT_DIR / "fig4_comparison"),
    ]
    print("Figures: " + ", ".join(f.name for f in written))

    # -------------------------------------------------------------- Markdown summary
    md = [
        "# Lunar free return: model comparison",
        "",
        f"Parking orbit {H_LEO / 1e3:.0f} km circular (V = {V_LEO:.1f} m/s), perilune altitude "
        f"{H_PERILUNE / 1e3:.0f} km, entry interface {H_ENTRY / 1e3:.2f} km at -6.5 deg. "
        f"TLI epoch {jdToUtc(jd_tli)} UTC (ephemeris models).",
        "",
        toMarkdown(table),
        "",
        j2_note,
        "",
        "Lower-fidelity TLI states flown uncorrected in the next model:",
        "",
        toMarkdown(misses),
        "",
        "Verification (each solution integrated outward from its perilune state):",
        "",
        toMarkdown(verif),
        "",
    ]
    (OUTPUT_DIR / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nWrote figures and summary.md to {OUTPUT_DIR} ({time.perf_counter() - t_start:.1f} s total)")


if __name__ == "__main__":
    main()
