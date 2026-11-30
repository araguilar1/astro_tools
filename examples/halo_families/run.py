"""
run.py

Halo families and bifurcations in the Earth-Moon CR3BP: from the L1 and L2 Lyapunov families, through their halo
bifurcations, to the southern halo families and the NRHO region, with a Broucke stability diagram.

Run from anywhere (requires the package installed with the examples extra):

    python examples/halo_families/run.py

1. Lyapunov families: pseudo-arclength continuation of the planar L1 and L2 Lyapunov orbits (continuation.py).
2. Out-of-plane bifurcations: the halo and axial bifurcations along each Lyapunov family, located where the
   out-of-plane multipliers pass through 1 (families.outOfPlaneBifurcations).
3. Halo families: a branch switch onto the southern halo family at each halo bifurcation and its continuation into the
   NRHO region, until the orbits pass close to the Moon. The 9:2 and 4:1 NRHOs are located on the L2 family by their
   published periods.
4. Stability: stability indices against the Jacobi constant, and the Broucke stability diagram (stm.brouckeStability)
   with every crossing of a bifurcation line located (stm.brouckeTest, continuation.refineFamily) and classified.
5. Checks: every tabulated member of these families (astro.periodicOrbitDf) is corrected to the nearest computed orbit
   and compared, the bifurcations are compared with the table's, the NRHOs with the published Jacobi constants, and
   the Broucke pair indices (from traces) with the eigenvalues.

Outputs (examples/output/halo_families/): three interactive Plotly figures (HTML, plus PNG when the optional kaleido
exporter is installed) and summary.md.
"""

import time

import families as fm
import plots
from prettytable import PrettyTable
from system import (
    BROUCKE_KS,
    EM,
    LSTAR_KM,
    MU,
    NRHOS,
    OUTPUT_DIR,
    PLANAR,
    RP_STOP_KM,
    SPATIAL,
    TABLE,
    TSTAR_DAYS,
    X_L1,
    X_L2,
)

from astro_tools.utils.plotting import saveHtmlAndPng
from astro_tools.utils.report import printStage, tableToMarkdown

# table bifurcations (rows marked Bifercates_to) for comparison: (family, label) -> Jacobi constant
TABLE_BIFURCATIONS = {
    ("L1 Lyapunov", "halo"): ("L1", "Lyapunov", "L1 -Halos"),
    ("L1 Lyapunov", "axial"): ("L1", "Lyapunov", "L1 - Axials"),
    ("L2 Lyapunov", "halo"): ("L2", "Lyapunov", "L2-Halos"),
    ("L2 Lyapunov", "axial"): ("L2", "Lyapunov", "L2-Axials"),
    ("L2 halo", "period doubling"): ("L2", "Halo", "L2-Butterflies"),
}


def tableBifurcation(point, family, to):
    """Jacobi constant and x0 of a table member marked as a bifurcation to another family (None if absent)."""
    rows = TABLE[(TABLE["LagrangePoint"] == point) & (TABLE["Family"] == family) & (TABLE["Bifercates_to"] == to)]
    return None if rows.empty else (float(rows["JacobiValue"].iloc[0]), float(rows["x0"].iloc[0]))


def main():
    """Continue the families, locate the bifurcations, run the checks, and write the figures and summary."""
    t_start = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Earth-Moon CR3BP in the table's units: mu = {MU}, lstar = {LSTAR_KM} km, tstar = {TSTAR_DAYS} d")

    families, bifurcations, crossings, stability_rows = {}, [], [], []
    for point, x_lpoint, side in (("L1", X_L1, -1), ("L2", X_L2, 1)):
        printStage(f"{point}: Lyapunov family, out-of-plane bifurcations, southern halo family")
        lyap = fm.lyapunovFamily(x_lpoint, side)
        families[f"{point} Lyapunov"] = lyap
        print(f"Lyapunov family: {len(lyap)} members, C from {lyap[0]['jacobi']:.5f} to {lyap[-1]['jacobi']:.5f}")
        for b in fm.outOfPlaneBifurcations(lyap):
            m = b["member"]
            ref = tableBifurcation(*TABLE_BIFURCATIONS[(f"{point} Lyapunov", b["kind"])])
            bifurcations.append({"family": f"{point} Lyapunov", "type": f"{b['kind']} bifurcation", "member": m,
                                 "table": ref, "g1": b["g1"]})  # fmt: skip
            print(f"  {b['kind']} bifurcation: x0 {m['state0'][0]:.6f}, C {m['jacobi']:.6f} (table {ref[0]:.6f}), "
                  f"Broucke tangent test {b['g1']:+.1e}")  # fmt: skip
        halo_bif = next(b["member"] for b in bifurcations if b["family"] == f"{point} Lyapunov" and "halo" in b["type"])
        halo = fm.haloFamily(halo_bif)
        families[f"{point} halo"] = halo
        rp_end = fm.closestApproach(halo[-1])
        end = halo[-1]
        print(f"southern halo family: {len(halo)} members, to x0 {end['state0'][0]:.5f}, z0 {end['state0'][2]:.5f}, "
              f"C {end['jacobi']:.5f} (closest lunar approach {rp_end:.0f} km)")  # fmt: skip
        # Broucke crossings: k = 2-4 on the Lyapunov family (its lambda = 1 crossings are the bifurcations above), all
        # on the halo family
        searches = ((f"{point} Lyapunov", lyap, (2, 3, 4), PLANAR), (f"{point} halo", halo, BROUCKE_KS, SPATIAL))
        for fam_label, fam, ks, variables in searches:
            print(f"Broucke crossings along the {fam_label} family:")
            for c in fm.stabilityChanges(fam, ks, variables):
                m = c["member"]
                kind = "fold (C extremum)" if c["fold"] else ("bifurcation" if c["k"] <= 2 else "candidate bifurcation")
                ref = TABLE_BIFURCATIONS.get((fam_label, c["name"]))
                ref = tableBifurcation(*ref) if ref else None
                if ref and abs(m["jacobi"] - ref[0]) > 1.0e-3:  # only the crossing the table marks
                    ref = None
                crossings.append({"family": fam_label, "type": f"{c['name']} {kind}", "member": m, "table": ref,
                                  "k": c["k"], "fold": c["fold"]})  # fmt: skip
                print(f"  {c['name']} {kind}: x0 {m['state0'][0]:.5f}, z0 {m['state0'][2]:.5f}, C {m['jacobi']:.6f}, "
                      f"period {m['period']:.5f}, closest lunar approach {fm.closestApproach(m):.0f} km"
                      + (f" (table C {ref[0]:.6f})" if ref else ""))  # fmt: skip

        for fam_name, modifier in (("Lyapunov", None), ("Halo", "South")):
            rows = fm.tableCheck(point, fam_name, modifier)
            label = f"{point} {'Lyapunov' if fam_name == 'Lyapunov' else 'halo'}"
            stability_rows.append((label, rows))

    nrhos = {}
    printStage("NRHOs on the L2 southern halo family (published periods, Zimovan-Spreen)")
    t_nrho = PrettyTable(["NRHO", "x0", "z0", "vy0", "C (published)", "stability index", "closest lunar approach [km]"])
    for name, (period, jacobi_pub) in NRHOS.items():
        hits = fm.membersAtPeriod(families["L2 halo"], period)
        m = min(hits, key=lambda h: abs(h["jacobi"] - jacobi_pub))
        nrhos[name] = m
        t_nrho.add_row([name, f"{m['state0'][0]:.6f}", f"{m['state0'][2]:.6f}", f"{m['state0'][4]:.6f}",
                        f"{m['jacobi']:.6f} ({jacobi_pub})", f"{max(m['nu']):.4f}",
                        f"{fm.closestApproach(m):.0f}"])  # fmt: skip
    print(t_nrho)

    printStage("Checks")
    t_bif = PrettyTable(["family", "event", "x0", "C", "table C", "|dC|"])
    for b in bifurcations + [c for c in crossings if c["table"]]:
        m, ref = b["member"], b["table"]
        t_bif.add_row([b["family"], b["type"], f"{m['state0'][0]:.5f}", f"{m['jacobi']:.6f}",
                       f"{ref[0]:.6f} (x0 {ref[1]:.4f})" if ref else "-",
                       f"{abs(m['jacobi'] - ref[0]):.1e}" if ref else "-"])  # fmt: skip
    print(t_bif)
    t_table = PrettyTable(["family", "tabulated members", "largest state change", "largest |dC|", "largest |dT|",
                           "largest relative d(stability index)"])  # fmt: skip
    for label, rows in stability_rows:
        t_table.add_row([
            label, len(rows), f"{max(r['dstate'] for r in rows):.1e}", f"{max(abs(r['djacobi']) for r in rows):.1e}",
            f"{max(abs(r['dperiod']) for r in rows):.1e}",
            f"{max(abs(r['nu'] - r['nu_table']) / r['nu_table'] for r in rows):.1e}",
        ])  # fmt: skip
    print("Tabulated members (x0 and z0 given to 4 decimals) corrected to the nearest computed orbit:")
    print(t_table)
    beyond = []
    for label, rows in stability_rows:
        close = [r for r in rows if r["rp"] < RP_STOP_KM]
        if close:
            beyond.append(
                f"{len(close)} tabulated {label} members lie beyond the family's end (closest lunar approach "
                f"{min(r['rp'] for r in close):.0f} to {max(r['rp'] for r in close):.0f} km, below the "
                f"{RP_STOP_KM:.0f} km stop; under 1737 km they pass through the Moon, a point mass in the CR3BP)."
            )
    for line in beyond:
        print(line)
    eig = max(fm.brouckeEigenCheck(m) for m in families.values())
    print(f"Broucke pair index from traces vs eigenvalues (unstable pairs): largest relative difference {eig:.1e}")

    # -------------------------------------------------------------- figures and summary
    tables = {}
    for point in ("L1", "L2"):
        for fam_name, modifier, label in (("Lyapunov", None, f"{point} Lyapunov"), ("Halo", "South", f"{point} halo")):
            sel = (TABLE["LagrangePoint"] == point) & (TABLE["Family"] == fam_name)
            sel &= TABLE["Modifier"].isna() if modifier is None else TABLE["Modifier"] == modifier
            tables[label] = list(zip(TABLE[sel]["JacobiValue"], TABLE[sel]["Stability_Index"], strict=True))
    marks = [{"label": f"{b['family'].split()[0]} {b['type'].split()[0]}", "member": b["member"]} for b in bifurcations]
    marks += [{"label": "butterfly (period doubling)", "member": c["member"], "position": "bottom left"}
              for c in crossings if c["table"]]  # fmt: skip
    broucke_marks = [{"label": f"{c['family']}: {c['type']}", "member": c["member"]} for c in bifurcations + crossings]
    figures = {
        "fig1_families": plots.figureFamilies(EM, families, nrhos),
        "fig2_stability": plots.figureStability(families, marks, tables, nrhos),
        "fig3_broucke": plots.figureBroucke(families, broucke_marks, nrhos),
    }
    written = []
    for name, fig in figures.items():
        written += saveHtmlAndPng(fig, OUTPUT_DIR / name)
    print("\nFigures: " + ", ".join(p.name for p in written))

    t_cross = PrettyTable(["family", "Broucke crossing", "x0", "z0", "C", "period"])
    for c in crossings:
        m = c["member"]
        t_cross.add_row([c["family"], c["type"], f"{m['state0'][0]:.5f}", f"{m['state0'][2]:.5f}",
                         f"{m['jacobi']:.6f}", f"{m['period']:.5f}"])  # fmt: skip
    md = [
        "# Halo families and bifurcations (Earth-Moon CR3BP)",
        "",
        f"Units of the bundled table: mu = {MU}, lstar = {LSTAR_KM} km, tstar = {TSTAR_DAYS} d. Halo families are "
        f"continued until their closest lunar approach falls below {RP_STOP_KM:.0f} km.",
        "",
        "Bifurcations, compared with the table:",
        "",
        tableToMarkdown(t_bif),
        "",
        "Stability changes along the families (Broucke line crossings: k = 2 to 4 on the Lyapunov families, whose "
        "lambda = 1 crossings are the bifurcations above, and every k on the halo families; a lambda = 1 crossing at "
        "an extremum of the Jacobi constant is a fold of the family, and crossings of the period-3 and period-4 lines "
        "are candidate period-multiplying bifurcations):",
        "",
        tableToMarkdown(t_cross),
        "",
        "NRHOs located on the L2 southern halo family by their published periods:",
        "",
        tableToMarkdown(t_nrho),
        "",
        "Tabulated members corrected to the nearest computed orbit:",
        "",
        tableToMarkdown(t_table),
        "",
        *[x for line in beyond for x in (line, "")],
        f"Broucke pair index from traces vs eigenvalues (unstable pairs): largest relative difference {eig:.1e}.",
        "",
    ]
    (OUTPUT_DIR / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nWrote figures and summary.md to {OUTPUT_DIR} ({time.perf_counter() - t_start:.1f} s total)")


if __name__ == "__main__":
    main()
