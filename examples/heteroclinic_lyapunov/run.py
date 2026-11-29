"""
run.py

Heteroclinic connection between an L1 and an L2 planar Lyapunov orbit in the Earth-Moon CR3BP.

Run from anywhere (requires the package installed with the examples extra):

    python examples/heteroclinic_lyapunov/run.py

A heteroclinic connection is a trajectory that leaves one periodic orbit asymptotically, along its unstable manifold,
and arrives at another asymptotically, along its stable manifold, with no maneuver. Both orbits must share the same
Jacobi constant. Design steps:

1. Lyapunov orbits: continue the L1 and L2 planar Lyapunov families from the linearized solution and target a common
   Jacobi constant (C = 3.14, below C(L2) = 3.172, so the L1 and L2 necks of the Moon region are both open).
2. Manifolds: step off each orbit along the monodromy eigenvectors (mapped around the orbit with the STM) and
   propagate the L1 unstable and L2 stable branches that pass through the Moon region to the Poincare section
   x = 1 - mu, y < 0 (the line through the Moon, below it).
3. Section: on a common energy, a planar state on the section is fixed by (y, vy), so every point common to the two
   closed manifold cuts is a heteroclinic connection. An energy sweep shows where the cuts first intersect.
4. Refinement: Newton iteration on the two step-off phases removes the grid interpolation error, leaving a zero
   delta-V patch to integration precision. The mirror image under the CR3BP symmetry gives the L2 -> L1 return,
   closing a heteroclinic cycle.
5. Verification: the patch state, integrated backward and forward, shadows the L1 and L2 orbits at their monodromy
   e-folding rates, and a step-off distance study shows the patch point is independent of the step-off distance d
   while the time of flight grows like ln(1/d).

Outputs (examples/output/heteroclinic_lyapunov/): six interactive Plotly figures (HTML, plus PNG when the optional
kaleido exporter is installed) and summary.md.
"""

import time

import design
import numpy as np
import plots
from prettytable import PrettyTable
from system import (
    C_L1,
    C_L2,
    DAY,
    FAMILY_JACOBI_MIN,
    JACOBI,
    LSTAR_KM,
    MU,
    OUTPUT_DIR,
    STEP_OFF_KM,
    STEP_STUDY_KM,
    SWEEP_JACOBI,
    TSTAR_S,
    VSTAR_MS,
    X_L1,
    X_L2,
    X_MOON,
)

from astro_tools.frames import mirrorTrajectory


def toMarkdown(table):
    """Render a PrettyTable as a GitHub-flavored Markdown table."""
    lines = ["| " + " | ".join(table.field_names) + " |", "|" + "---|" * len(table.field_names)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.rows]
    return "\n".join(lines)


def stage(name):
    """Print a stage banner."""
    print(f"\n{'=' * 100}\n{name}\n{'=' * 100}")


def main():
    """Design the connections, print the tables, and write the figures and summary."""
    t_start = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"Earth-Moon CR3BP: mu = {MU:.9f}, L* = {LSTAR_KM:,.0f} km, T* = {TSTAR_S / 86400:.4f} d, "
        f"V* = {VSTAR_MS:.2f} m/s"
    )
    print(
        f"L1 {(X_L1 - X_MOON) * LSTAR_KM:,.0f} km and L2 {(X_L2 - X_MOON) * LSTAR_KM:+,.0f} km from the Moon; "
        f"C(L1) = {C_L1:.5f}, C(L2) = {C_L2:.5f}; design C = {JACOBI}"
    )

    # -------------------------------------------------------------- Step 1
    stage(f"Step 1: L1 and L2 Lyapunov orbits at C = {JACOBI}")
    orbits = design.solveOrbits(JACOBI, FAMILY_JACOBI_MIN)
    t_orbits = PrettyTable()
    t_orbits.field_names = [
        "Orbit",
        "Jacobi C",
        "Period [d]",
        "x extent from Moon [km]",
        "y amplitude [km]",
        "lambda_max",
        "lambda_min",
        "Stability index",
        "e-folding time [d]",
    ]
    for name, o in orbits.items():
        x0, x1 = np.array(o["x_extent_km"]) - X_MOON * LSTAR_KM
        t_orbits.add_row(
            [
                f"{name} Lyapunov",
                f"{o['jacobi']:.12f}",
                f"{o['period'] / DAY:.4f}",
                f"{x0:,.0f} to {x1:,.0f}",
                f"{o['y_amplitude_km']:,.0f}",
                f"{o['lambda_max']:.2f}",
                f"{o['lambda_min']:.3e}",
                f"{o['stability_index']:.1f}",
                f"{o['efold_days']:.3f}",
            ]
        )
    print(t_orbits)
    print("lambda_max * lambda_min = 1 checks the monodromy accuracy: ", end="")
    print(", ".join(f"{n}: {o['lambda_max'] * o['lambda_min'] - 1:+.1e}" for n, o in orbits.items()))

    # -------------------------------------------------------------- Step 2
    stage(f"Step 2: interior manifold branches ({STEP_OFF_KM:.0f} km step-off) to the section x = 1 - mu, y < 0")
    branches = design.interiorBranches(orbits, JACOBI)
    cuts = design.sectionCuts(branches)
    for key, name in (("unstable", "W^u(L1)"), ("stable", "W^s(L2)")):
        b, s = branches[key], cuts[key]["states"]
        ok = np.isfinite(s[:, 0])
        print(
            f"{name}: eigenvalue {b.eigenvalue:.6g}, side {b.sign:+d}, {ok.sum()} of {len(s)} step-off points reach "
            f"the section below the Moon (others impact the Moon or cross above it first); "
            f"flight time {np.nanmin(np.abs(s[:, 6])) / DAY:.1f} to {np.nanmax(np.abs(s[:, 6])) / DAY:.1f} d"
        )

    # -------------------------------------------------------------- Step 3
    stage("Step 3: Poincare section intersections, and an energy sweep of the first cuts")
    sweep = design.energySweep(SWEEP_JACOBI)
    t_sweep = PrettyTable()
    t_sweep.field_names = ["Jacobi C", "Intersections of the first cuts"]
    for s in sweep:
        t_sweep.add_row([f"{s['jacobi']:.2f}", s["n_intersections"]])
    print(t_sweep)

    # -------------------------------------------------------------- Step 4
    stage("Step 4: Newton refinement on the two step-off phases")
    connections = design.solveConnections(branches, cuts)
    if len(connections) == 0:
        raise RuntimeError("No heteroclinic connection found at the design energy")
    t_conn = PrettyTable()
    t_conn.field_names = [
        "Connection",
        "y on section [km]",
        "vy on section [m/s]",
        "Grid guess mismatch [km, m/s]",
        "Refined mismatch [km, m/s]",
        "Newton iterations",
        "TOF to section [d]",
        "TOF from section [d]",
        "TOF total [d]",
        "Min. lunar alt. [km]",
    ]
    for c in connections:
        t_conn.add_row(
            [
                c["label"],
                f"{c['state_a'][1] * LSTAR_KM:,.3f}",
                f"{c['state_a'][4] * VSTAR_MS:.4f}",
                f"{c['guess_mismatch'][0]:.2e}, {c['guess_mismatch'][1]:.2e}",
                f"{c['mismatch'][0]:.1e}, {c['mismatch'][1]:.1e}",
                len(c["residuals"]) - 1,
                f"{c['tof_u']:.3f}",
                f"{c['tof_s']:.3f}",
                f"{c['tof']:.3f}",
                f"{c['min_lunar_alt_km']:,.0f}",
            ]
        )
    print(t_conn)
    print(
        "The refined patch is continuous in the full state (both legs are on C exactly, so matching y and vy also "
        "matches vx): no maneuver is needed at the patch."
    )
    mirrored = mirrorTrajectory(connections[0]["traj"])
    print(
        f"Mirror image A' (x, -y, -t): an L2 -> L1 connection above the Moon, same {connections[0]['tof']:.2f} d; "
        "A and A' form a heteroclinic cycle."
    )

    # -------------------------------------------------------------- Step 5
    stage("Step 5: verification")
    verification = {c["label"]: design.verifyAsymptotics(c, orbits, branches) for c in connections}
    t_ver = PrettyTable()
    t_ver.field_names = [
        "Connection",
        "Orbit",
        "e-folding rate ln(lambda)/T [1/d]",
        "Phase-space distance at step point [nd]",
        "Closest approach [nd]",
        "at t since patch [d]",
    ]
    for c in connections:
        for key, name in (("backward", "L1 (backward)"), ("forward", "L2 (forward)")):
            w = verification[c["label"]][key]
            i0 = int(np.argmin(np.abs(w["t_days"] - w["t_step"])))
            t_ver.add_row(
                [
                    c["label"],
                    name,
                    f"{w['rate']:.4f}",
                    f"{w['dist'][i0]:.2e}",
                    f"{w['min_dist']:.1e}",
                    f"{w['t_min']:+.2f}",
                ]
            )
    ver_note = (
        "Patch state integrated backward to the L1 orbit and forward to the L2 orbit (phase-space distance, "
        f"non-dimensional: 1e-6 = {1e-6 * LSTAR_KM * 1e3:.0f} m in position or {1e-6 * VSTAR_MS * 1e3:.2f} mm/s):"
    )
    print(ver_note)
    print(t_ver)

    study = design.stepOffStudy(orbits, JACOBI, STEP_STUDY_KM)
    ref = {c["label"]: c for c in study[-1]["connections"]}
    t_study = PrettyTable()
    t_study.field_names = ["Step-off d [km]"] + [
        f"{lab}: {col}" for lab in ref for col in ("TOF [d]", "patch shift vs d_min [m]", "vy shift [mm/s]")
    ]
    for s in study:
        row = [f"{s['step_km']:g}"]
        for c in s["connections"]:
            r = ref[c["label"]]
            row += [
                f"{c['tof']:.3f}",
                f"{abs(c['state_a'][1] - r['state_a'][1]) * LSTAR_KM * 1e3:.3f}",
                f"{abs(c['state_a'][4] - r['state_a'][4]) * VSTAR_MS * 1e3:.2e}",
            ]
        t_study.add_row(row)
    rate_sum = 1.0 / verification["A"]["backward"]["rate"] + 1.0 / verification["A"]["forward"]["rate"]
    tof_a = [next(c["tof"] for c in s["connections"] if c["label"] == "A") for s in study]
    slope = (tof_a[-1] - tof_a[-2]) / np.log(STEP_STUDY_KM[-2] / STEP_STUDY_KM[-1])
    print("Step-off distance study (the patch point of a true heteroclinic does not depend on d):")
    print(t_study)
    slope_note = (
        f"Time of flight growth per e-fold of 1/d, {STEP_STUDY_KM[-2]:g} -> {STEP_STUDY_KM[-1]:g} km: "
        f"{slope:.3f} d (theory 1/nu_1 + 1/nu_2 = {rate_sum:.3f} d)"
    )
    print(slope_note)

    # -------------------------------------------------------------- Figures
    written = [
        *plots.figureOrbits(orbits, JACOBI, OUTPUT_DIR / "fig1_lyapunov_orbits"),
        *plots.figureManifolds(orbits, branches, cuts, JACOBI, OUTPUT_DIR / "fig2_manifold_tubes"),
        *plots.figureSection(cuts, connections, JACOBI, OUTPUT_DIR / "fig3_poincare_section"),
        *plots.figureSweep(sweep, JACOBI, OUTPUT_DIR / "fig4_energy_sweep"),
        *plots.figureConnections(orbits, connections, mirrored, JACOBI, OUTPUT_DIR / "fig5_connections"),
        *plots.figureVerification(connections, verification, study, orbits, OUTPUT_DIR / "fig6_verification"),
    ]
    print("\nFigures: " + ", ".join(f.name for f in written))

    # -------------------------------------------------------------- Markdown summary
    md = [
        "# L1 -> L2 Lyapunov heteroclinic connection (Earth-Moon CR3BP)",
        "",
        f"mu = {MU:.9f}, C(L1) = {C_L1:.5f}, C(L2) = {C_L2:.5f}, design C = {JACOBI}, step-off {STEP_OFF_KM:.0f} km, "
        "section x = 1 - mu, y < 0.",
        "",
        "## Lyapunov orbits",
        "",
        toMarkdown(t_orbits),
        "",
        "## First-cut intersections vs. energy",
        "",
        toMarkdown(t_sweep),
        "",
        "## Connections",
        "",
        toMarkdown(t_conn),
        "",
        "## Verification",
        "",
        ver_note,
        "",
        toMarkdown(t_ver),
        "",
        toMarkdown(t_study),
        "",
        slope_note,
        "",
    ]
    (OUTPUT_DIR / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nWrote figures and summary.md to {OUTPUT_DIR} ({time.perf_counter() - t_start:.1f} s total)")


if __name__ == "__main__":
    main()
