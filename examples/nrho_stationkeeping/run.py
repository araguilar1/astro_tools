"""
run.py

Gateway's 9:2 NRHO in the DE440 ephemeris model, with a year of orbit maintenance under navigation, maneuver
execution, and momentum desaturation errors.

Run from anywhere (requires the package installed with the examples extra; downloads ~33 MB of NAIF kernels on the
first run into examples/data/kernels/, shared with the other ephemeris examples):

    python examples/nrho_stationkeeping/run.py

1. CR3BP: the 9:2 L2 southern NRHO, its period fixed to 2/9 of a synodic month, and its stability.
2. Ephemeris baseline: the CR3BP orbit repeated 70 times, mapped into a Moon-centered J2000 model with the Earth and
   Sun (EphemerisNBody.from_cr3bp with the Moon as the central body), and made continuous by multiple shooting
   (multipleShooting), checked by re-integration at 1e-13 and against the published Gateway orbit geometry.
3. Orbit maintenance: a Monte Carlo of x-axis crossing control along the baseline (orbit_maintenance.py), mirroring
   the Gateway study of Davis et al. (2020): a maneuver at each apolune targeting the perilune rotating x-velocity 6.5
   revolutions downstream, waived below 3 cm/s. Scenarios: no errors (a consistency check), navigation + execution
   errors, and with momentum wheel desaturations added (the headline case, comparable with the published 0.9 m/s per
   year). The same initial errors flown without maintenance show how fast the orbit is lost.

Outputs (examples/output/nrho_stationkeeping/): three interactive Plotly figures (HTML, plus PNG when the optional
kaleido exporter is installed) and summary.md.
"""

import time

import baseline as bl
import numpy as np
import orbit_maintenance as om
import plots
from mission import (
    DAY,
    DV_MIN,
    EM,
    EPOCH_UTC,
    GATEWAY_RA_KM,
    GATEWAY_RP_KM,
    HEADLINE,
    KERNEL_DIR,
    N_REV_BASELINE,
    N_REV_SK,
    N_TRIALS,
    NODES_PER_REV,
    OUTPUT_DIR,
    PUBLISHED_ANNUAL_DV,
    RNG_SEED,
    SCENARIOS,
    SPREEN_JACOBI,
    SPREEN_PERIOD_DAYS,
    TARGET_REVS,
    VX_TOL,
)
from prettytable import PrettyTable

from astro_tools.cr3bp_utils.multiple_shooting import shootingDefects
from astro_tools.utils.asset import highAccuracyIntegrator
from astro_tools.utils.report import printStage, tableToMarkdown
from astro_tools.utils.spice import furnishKernels, utcToJd

N_UNCONTROLLED = 5  # headline trials also flown without orbit maintenance


def main():
    """Solve the CR3BP orbit and the ephemeris baseline, run the Monte Carlo, print tables, and write the outputs."""
    t_start = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    furnishKernels(KERNEL_DIR, download=True)

    # -------------------------------------------------------------- 1. CR3BP
    printStage("1. CR3BP: 9:2 L2 southern NRHO")
    orbit = bl.solveCr3bp()
    orbit["period_days"] = orbit["period"] * EM.tstar / DAY
    st = orbit["stability"]
    t_cr3bp = PrettyTable(["", "this example", "Zimovan-Spreen (2021)"])
    t_cr3bp.add_row(["period [d]", f"{orbit['period_days']:.4f} (2/9 synodic month)", f"{SPREEN_PERIOD_DAYS:.4f}"])
    t_cr3bp.add_row(["Jacobi constant", f"{orbit['jacobi']:.5f}", f"{SPREEN_JACOBI:.5f}"])
    t_cr3bp.add_row(["perilune radius [km]", f"{orbit['rp'] / 1e3:.0f}", ""])
    t_cr3bp.add_row(["apolune radius [km]", f"{orbit['ra'] / 1e3:.0f}", ""])
    t_cr3bp.add_row(["stability index", f"{st['stability_index']:.4f}", ""])
    t_cr3bp.add_row(["largest eigenvalue", f"{st['lambda_max']:.4f} (e-folding {st['efold_time']:.1f} d)", ""])
    print(f"converged {orbit['converged']}, closure after one period {orbit['closure']:.1e} (nd)")
    print(t_cr3bp)

    # -------------------------------------------------------------- 2. ephemeris baseline
    printStage(f"2. Ephemeris baseline: {N_REV_BASELINE} revolutions from {EPOCH_UTC} UTC (Moon-centered, Earth + Sun)")
    jd0 = utcToJd(EPOCH_UTC)
    ode = bl.ephemerisModel(jd0)
    seed = bl.seedNodes(ode, orbit, jd0)
    seed_defects = shootingDefects(highAccuracyIntegrator(ode, step=1.0e-6), seed)
    t0 = time.perf_counter()
    ms = bl.correctBaseline(ode, seed)
    t_ms = time.perf_counter() - t0
    nodes = ms["nodes"]
    move = nodes - seed
    print(
        f"seed ({NODES_PER_REV} patch points per revolution, {len(seed)} in all): largest defect "
        f"{np.max(np.abs(seed_defects[:, 0:3])) * ode.lstar / 1e3:.0f} km, "
        f"{np.max(np.abs(seed_defects[:, 3:6])) * ode.vstar:.1f} m/s"
    )
    print(
        f"multiple shooting: converged {ms['converged']} in {ms['iterations']} iterations ({t_ms:.1f} s), largest "
        f"defect by iteration " + ", ".join(f"{h:.1e}" for h in ms["history"])
    )
    print(
        f"patch points moved by up to {np.max(np.abs(move[:, 0:3])) * ode.lstar / 1e3:.0f} km, "
        f"{np.max(np.abs(move[:, 3:6])) * ode.vstar:.1f} m/s, and {np.max(np.abs(move[:, 6])) * ode.tstar / 3600:.2f} h"
    )
    ref = bl.apses(ode, nodes)
    check = bl.verify(ode, nodes)
    t_base = PrettyTable(["", "ephemeris baseline", "CR3BP", "Gateway baseline (Davis et al. 2020)"])
    t_base.add_row([
        "perilune radius [km]", f"{ref['rp'].min() / 1e3:.0f} to {ref['rp'].max() / 1e3:.0f} "
        f"(mean {ref['rp'].mean() / 1e3:.0f})", f"{orbit['rp'] / 1e3:.0f}",
        f"{GATEWAY_RP_KM[0]:.0f} to {GATEWAY_RP_KM[1]:.0f} (mean 3366)",
    ])  # fmt: skip
    t_base.add_row([
        "apolune radius [km]", f"{ref['ra'].min() / 1e3:.0f} to {ref['ra'].max() / 1e3:.0f}",
        f"{orbit['ra'] / 1e3:.0f}", f"{GATEWAY_RA_KM[0]:.0f} to {GATEWAY_RA_KM[1]:.0f}",
    ])  # fmt: skip
    t_base.add_row([
        "period, apolune to apolune [d]", f"{ref['period'].min() / DAY:.3f} to {ref['period'].max() / DAY:.3f} "
        f"(mean {ref['period'].mean() / DAY:.4f})", f"{orbit['period_days']:.4f}", "",
    ])  # fmt: skip
    print(t_base)
    t_check = PrettyTable(["check", "value"])
    t_check.add_row(
        [
            "largest patch point defect, re-integrated at 1e-12 (corrected at 1e-13)",
            f"{check['pos']:.1e} m, {check['vel']:.1e} m/s",
        ]
    )
    for body, err in check["table"].items():
        t_check.add_row([f"{body.title()} ephemeris table vs SPICE (largest)", f"{err:.2f} m"])
    t_check.add_row(["lowest altitude above the Moon", f"{check['min_alt'] / 1e3:.0f} km"])
    print(t_check)

    # -------------------------------------------------------------- 3. orbit maintenance
    results = {}
    for k, scenario in enumerate(SCENARIOS):
        n = 1 if not SCENARIOS[scenario] else N_TRIALS
        printStage(f"3. Orbit maintenance, {N_REV_SK} apolunes: {scenario} ({n} trial{'s' if n > 1 else ''})")
        t0 = time.perf_counter()
        results[scenario] = om.simulate(ode, ref, scenario, n, np.random.default_rng(RNG_SEED + k))
        print(f"({time.perf_counter() - t0:.1f} s)")
    head = results[HEADLINE]
    uncontrolled = bl.uncontrolled(ode, head["initial"][:N_UNCONTROLLED], ref)
    t_unc = (ref["perilune"][1:, 6] - ref["apolune"][0, 6]) * ode.tstar / DAY
    t_unc = t_unc[: uncontrolled.shape[1]]
    lost = [t_unc[np.nonzero(~(dr < 1.0e5))[0][0]] if np.any(~(dr < 1.0e5)) else np.inf for dr in uncontrolled]

    t_sk = PrettyTable([
        "scenario", "trials", "annual delta-V [m/s]: mean (min to max)", "burns per year", "largest burn [cm/s]",
        "largest perilune time drift [h]", "largest deviation at perilune [km]", "horizon reductions",
    ])  # fmt: skip
    for scenario, r in results.items():
        burns = r["executed"].sum(axis=1) * 365.25 / r["duration_days"]
        largest = r["dv"].max() * 100.0
        t_sk.add_row([
            scenario, len(r["annual"]),
            f"{r['annual'].mean():.3f} ({r['annual'].min():.3f} to {r['annual'].max():.3f})",
            f"{burns.mean():.1f}", f"{largest:.1f}", f"{np.max(np.abs(r['tp_drift'])):.2f}",
            f"{r['dr_peri'].max() / 1e3:.1f}", f"{int(np.sum(r['horizon'] < TARGET_REVS + 0.5))}",
        ])  # fmt: skip
    printStage("Orbit maintenance summary")
    print(t_sk)
    ratio = head["annual"].mean() / PUBLISHED_ANNUAL_DV
    note = (
        f"Headline: {head['annual'].mean():.2f} m/s per year on average ({np.percentile(head['annual'], 95):.2f} m/s "
        f"at the 95th percentile), {ratio:.2f} times the {PUBLISHED_ANNUAL_DV} m/s of Davis et al. (2020) for the same "
        "policy and error levels (their truth model adds lunar gravity harmonics and SRP mismodeling; this one is the "
        "baseline's own model)."
    )
    print(note)
    zero = results["no errors"]
    first = np.nonzero(zero["executed"][0])[0]
    floor_note = "No errors: the spacecraft starts exactly on the baseline, and " + (
        f"no maneuver is needed until apolune {first[0] + 1}: the orbit's instability (largest eigenvalue "
        f"{st['lambda_max']:.2f} per revolution in the CR3BP) amplifies the sub-millimeter patch point and "
        f"integration differences to the maneuver threshold, a numerical floor of {zero['annual'][0]:.2f} m/s per "
        "year."
        if first.size
        else "no maneuver is executed all year."
    )
    print(floor_note)
    lost_note = (
        f"Without orbit maintenance, the same initial errors (headline trials 0 to {N_UNCONTROLLED - 1}) leave the "
        "orbit (perilune deviation above 100 km) after "
        + ", ".join(f"{d:.0f}" if np.isfinite(d) else "more than 1 year" for d in lost)
        + " days."
    )
    print(lost_note)

    # -------------------------------------------------------------- figures and summary
    dense = check["dense"]
    rot = ode.rotating_axes_positions(dense, p1="EARTH", p2="MOON")
    figures = {
        "fig1_orbit": plots.figureOrbit(orbit, EM.mu, rot, (dense[:, 6] - nodes[0][6]) * ode.tstar / DAY),
        "fig2_baseline": plots.figureBaseline(orbit, ref),
        "fig3_stationkeeping": plots.figureStationkeeping(results, t_unc, uncontrolled),
    }
    written = plots.saveAll(figures, OUTPUT_DIR)
    print("\nFigures: " + ", ".join(p.name for p in written))

    md = [
        "# NRHO station keeping in the ephemeris model",
        "",
        f"9:2 L2 southern NRHO, CR3BP period fixed to 2/9 of a synodic month ({orbit['period_days']:.4f} d):",
        "",
        tableToMarkdown(t_cr3bp),
        "",
        f"Ephemeris baseline: {N_REV_BASELINE} revolutions from {EPOCH_UTC} UTC, Moon-centered J2000 with DE440 Earth "
        f"and Sun point masses, corrected by multiple shooting ({len(nodes)} patch points, {ms['iterations']} "
        f"iterations, largest defect {ms['history'][-1]:.1e}):",
        "",
        tableToMarkdown(t_base),
        "",
        tableToMarkdown(t_check),
        "",
        f"Orbit maintenance over {N_REV_SK} apolunes ({head['duration_days']:.1f} d): x-axis crossing control, one "
        f"maneuver per apolune targeting the perilune rotating x-velocity {TARGET_REVS + 0.5} revolutions downstream "
        f"within {VX_TOL} m/s, waived below {DV_MIN * 100:.0f} cm/s. Errors (3-sigma): navigation 1 km and 1 cm/s; "
        "execution 1.5% magnitude, 1.42 mm/s fixed, 1 deg pointing; desaturations 1 cm/s, one before each maneuver "
        "and three around each perilune.",
        "",
        tableToMarkdown(t_sk),
        "",
        note,
        "",
        floor_note,
        "",
        lost_note,
        "",
    ]
    (OUTPUT_DIR / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nWrote figures and summary.md to {OUTPUT_DIR} ({time.perf_counter() - t_start:.1f} s total)")


if __name__ == "__main__":
    main()
