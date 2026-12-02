"""
run.py

NRHO to Earth return: from the 9:2 L2 southern NRHO to the Earth's entry interface with two impulsive burns (an NRHO
departure burn and a powered lunar flyby), designed with maneuver maps in the CR3BP and carried into the ephemeris
pulsating-rotating (EPPR) model and the Earth-centered J2000 ephemeris model.

Run from anywhere (requires the package installed with the examples extra; downloads ~33 MB of NAIF kernels on the
first run into examples/data/kernels/, shared with the other ephemeris examples):

    python examples/nrho_earth_return/run.py

Design recipe:

1. CR3BP (cr3bp_search.py): solve the NRHO and discretize it at 30 deg steps of osculating true anomaly. From each
   point, departure burns in evenly spread directions (Fibonacci lattice) at several magnitudes, propagated to their
   first perilune: the perilune map, culled to 100-500 km altitude. From each kept perilune, flyby burns the same way,
   propagated to their first perigee: the perigee map, culled to perigees below 5,000 km altitude. If nothing gets
   home, the search is retuned (mission.SEARCHES): the recipe's first settings (3 day arcs, 5 to 20 m/s) find no
   return, for the geometric reason in mission.py. The lowest-delta-V branch that gets home is the design, and its
   second leg is re-solved to the entry interface.
2. EPPR (eppr_stage.py): the CR3BP design is the initial guess as it stands; the two-impulse problem is optimized
   from a fixed NRHO departure point at a real epoch to the real entry interface (121.92 km, -6.5 deg).
3. J2000 (ephemeris_stage.py): the EPPR solution transformed exactly into Earth-centered J2000 and flown uncorrected
   (same bodies, same physics: the misses are meters to a kilometer), then re-optimized in this frame and verified by
   integration.

Outputs (examples/output/nrho_earth_return/): fig1_nrho_nodes, fig2_perilune_map and fig3_perigee_map (the
interactive design tool: click a map point to see its trajectory), fig4_transfer (HTML, plus PNG for figures 1 and 4
when the optional kaleido exporter is installed), and summary.md.
"""

import time

import cr3bp_search as search
import ephemeris_stage as eph
import eppr_stage as eppr_mod
import numpy as np
import plots
from mission import DEPARTURE_UTC, EM, KERNEL_DIR, OUTPUT_DIR, SEARCHES
from prettytable import PrettyTable
from transfer import solveTransfer, summarize

from astro_tools.utils.report import printStage, tableToMarkdown
from astro_tools.utils.spice import furnishKernels, jdToUtc, utcToJd


def stageRow(table, name, s, extra=""):
    """Add one solution row to the stage table."""
    table.add_row([
        name,
        f"{s['dv_dep']:.2f}",
        f"{s['dv_flyby']:.2f}",
        f"{s['total']:.2f}",
        f"{s['h_perilune'] / 1e3:.1f}",
        f"{s['tof_perilune']:.3f}",
        f"{s['tof_entry']:.3f}",
        f"{s['h_entry'] / 1e3:.2f}",
        f"{np.degrees(s['fpa_entry']):.3f}",
        f"{s['v_entry']:.0f}",
        extra,
    ])  # fmt: skip


def main():
    """Run the three stages, print the tables, and write the figures and summary."""
    t_start = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    furnishKernels(KERNEL_DIR, download=True)
    md = ["# NRHO to Earth return\n"]

    # -------------------------------------------------------------- Stage 1
    printStage("Stage 1: CR3BP, 9:2 NRHO and the maneuver maps")
    orbit = search.solveNrho()
    print(f"9:2 NRHO: Jacobi {orbit['jacobi']:.4f}, perilune {orbit['rp'] / 1e3:,.0f} km, apolune "
          f"{orbit['ra'] / 1e3:,.0f} km, stability index {orbit['stability']['stability_index']:.2f}, closure "
          f"{orbit['closure']:.1e}{'' if orbit['converged'] else ' (NOT CONVERGED)'}")  # fmt: skip
    nodes = search.departureNodes(orbit)
    nt = PrettyTable(["ν [deg]", "hours from perilune", "distance from Moon [km]"])
    for n in nodes:
        nt.add_row(
            [f"{np.degrees(n['anomaly']):.0f}", f"{n['hours_from_perilune']:+.2f}", f"{n['distance'] / 1e3:,.0f}"]
        )
    print("Departure points (osculating true anomaly about the Moon):")
    print(nt)

    t0 = time.perf_counter()
    results = search.runSearches(nodes)
    print(f"maneuver maps: {time.perf_counter() - t0:.0f} s")
    st = PrettyTable(["search", "departure burns [m/s]", "arc 1 [d]", "flyby burns [m/s]", "arc 2 [d]",
                      "kept perilunes (retrograde)", "screened flyby arcs", "home"])  # fmt: skip
    for r in results:
        s, pl = r["settings"], r["perilune"]
        sense = r["sense"][pl.kept]
        st.add_row([
            s["name"],
            f"{s['dv_departure'].min():.0f}-{s['dv_departure'].max():.0f} ({len(s['dv_departure'])})",
            f"{s['days_to_perilune']:.0f}",
            f"{s['dv_flyby'].min():.0f}-{s['dv_flyby'].max():.0f} ({len(s['dv_flyby'])})",
            f"{s['days_to_perigee']:.0f}",
            f"{int(pl.kept.sum()):,} ({int((sense < 0).sum()):,})",
            f"{len(r['perigee'].radius):,} of {r['perigee'].n_burns:,}",
            f"{int(r['home'].sum()):,}",
        ])  # fmt: skip
    print(st)
    res = results[-1]
    if not res["home"].any():
        raise RuntimeError(f"No return found with any of the {len(SEARCHES)} search settings: retune mission.SEARCHES")
    cand = search.selectCandidate(res)
    node = nodes[cand["node"]]
    print(f"Design (lowest delta-V home): depart at ν = {np.degrees(node['anomaly']):.0f} deg "
          f"({node['hours_from_perilune']:+.1f} h from perilune) with {cand['dv_dep']:.0f} m/s, perilune "
          f"{cand['h_perilune'] / 1e3:.0f} km after {(cand['x_peri'][6] - cand['x_dep'][6]) * EM.tstar / 86400:.2f} d, "
          f"flyby burn {cand['dv_flyby']:.0f} m/s, perigee {cand['h_perigee'] / 1e3:,.0f} km altitude: "
          f"{cand['total']:.0f} m/s")  # fmt: skip
    pol = search.polish(cand)
    print(f"Second leg re-solved to entry interface: flyby burn {cand['dv_flyby']:.1f} -> {pol['dv_flyby']:.2f} m/s, "
          f"total {pol['total']:.2f} m/s{'' if pol['converged'] else ' (NOT CONVERGED)'}")  # fmt: skip
    # the same two-burn problem the higher-fidelity stages solve, here in the CR3BP: it separates the gain from freeing
    # the departure burn and perilune from the gain from the model
    moon, earth = EM.physical_state_function("P2"), EM.physical_state_function("P1")
    o1, o2, o_ok = solveTransfer(EM, pol["arc1"], pol["arc2"], pol["x_nrho"], moon, earth, mode="solve_optimize")
    cr_opt = summarize(EM, o1, o2, pol["x_nrho"], moon, earth)
    print(f"Both burns optimized in the CR3BP: {cr_opt['dv_dep']:.2f} + {cr_opt['dv_flyby']:.2f} = "
          f"{cr_opt['total']:.2f} m/s, perilune {cr_opt['h_perilune'] / 1e3:.1f} km"
          f"{'' if o_ok else ' (NOT CONVERGED)'}")  # fmt: skip

    # -------------------------------------------------------------- Stage 2
    printStage(f"Stage 2: EPPR (DE440 Earth-Moon frame, Sun and planets), departure {DEPARTURE_UTC} UTC")
    jd_dep = utcToJd(DEPARTURE_UTC)
    t0 = time.perf_counter()
    ep = eppr_mod.solve(pol, jd_dep)
    print(f"EPPR solve: converged = {ep['converged']}, {time.perf_counter() - t0:.0f} s")
    g = ep["guess"]
    print(f"CR3BP guess in the EPPR: entry altitude {g['h_entry'] / 1e3:.1f} km (target 121.92), perilune "
          f"{g['h_perilune'] / 1e3:.1f} km")  # fmt: skip

    # -------------------------------------------------------------- Stage 3
    printStage("Stage 3: Earth-centered J2000 ephemeris (transformation, then optimization)")
    nb = eph.buildModel(jd_dep, ep["tof_entry"])
    j1, j2, jx = eph.transform(ep["ode"], ep, nb)
    miss = eph.flyBurns(nb, j1, j2)
    print(f"EPPR burns flown uncorrected in J2000: perilune miss {miss['perilune']:.1f} m, entry interface miss "
          f"{miss['entry'] / 1e3:.3f} km")  # fmt: skip
    t0 = time.perf_counter()
    j2000 = eph.solve(nb, j1, j2, jx)
    v = j2000["verification"]
    print(f"J2000 solve: converged = {j2000['converged']}, {time.perf_counter() - t0:.0f} s; verification (integrated "
          f"from perilune at 1e-13): departure {v['departure']:.3f} m, entry altitude {v['h_entry_err']:.3f} m, "
          f"FPA {v['fpa_entry_err']:.1e} deg")  # fmt: skip

    # -------------------------------------------------------------- summary table
    printStage("Summary")
    cols = ["model", "departure Δv [m/s]", "flyby Δv [m/s]", "total [m/s]", "perilune alt [km]", "to perilune [d]",
            "to EI [d]", "EI alt [km]", "EI FPA [deg]", "EI speed [m/s]", "note"]  # fmt: skip
    table = PrettyTable(cols)
    stageRow(table, "CR3BP map", summarize(EM, cand["arc1"], cand["arc2"], cand["x_nrho"], moon, earth),
             "grid point; EI columns at its perigee")  # fmt: skip
    stageRow(table, "CR3BP polished", summarize(EM, pol["arc1"], pol["arc2"], pol["x_nrho"], moon, earth),
             "leg 2 re-solved to EI; the EPPR's guess")  # fmt: skip
    stageRow(table, "CR3BP optimized", cr_opt, "both burns optimized (reference)")
    stageRow(table, "EPPR", ep, "optimized")
    stageRow(table, "J2000", j2000, "optimized")
    print(table)
    jd_ei = nb.jd(j2000["traj2"][-1][6])
    print(f"Departure {jdToUtc(jd_dep)} UTC (TDB JD {jd_dep:.4f}), flyby {jdToUtc(nb.jd(j2000['traj1'][-1][6]))} UTC, "
          f"entry interface {jdToUtc(jd_ei)} UTC")  # fmt: skip

    # -------------------------------------------------------------- figures
    printStage("Figures")
    written = []
    written += plots.nodesFigure(orbit, nodes, OUTPUT_DIR / "fig1_nrho_nodes")
    written.append(plots.periluneMap(orbit, results, OUTPUT_DIR / "fig2_perilune_map"))
    written.append(plots.perigeeMap(orbit, res, OUTPUT_DIR / "fig3_perigee_map"))
    written += plots.transferFigure(orbit, pol, ep, j2000, nb, OUTPUT_DIR / "fig4_transfer")
    for w in written:
        print(f"wrote {w}")

    md += [
        f"9:2 NRHO: Jacobi {orbit['jacobi']:.4f}, perilune {orbit['rp'] / 1e3:,.0f} km, apolune "
        f"{orbit['ra'] / 1e3:,.0f} km.\n",
        "## Maneuver map searches\n",
        tableToMarkdown(st) + "\n",
        "## Design through the fidelity levels\n",
        tableToMarkdown(table) + "\n",
        f"EPPR burns flown uncorrected in J2000: perilune miss {miss['perilune']:.1f} m, entry interface miss "
        f"{miss['entry'] / 1e3:.3f} km.\n",
        f"Departure {jdToUtc(jd_dep)} UTC, entry interface {jdToUtc(jd_ei)} UTC.\n",
    ]  # fmt: skip
    (OUTPUT_DIR / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {OUTPUT_DIR / 'summary.md'}")
    print(f"Total run time {time.perf_counter() - t_start:.0f} s")


if __name__ == "__main__":
    main()
