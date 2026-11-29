"""
plots.py

Figures for the L1 -> L2 Lyapunov heteroclinic connection example (Plotly), written as interactive HTML and, when
the optional kaleido exporter is installed, PNG.

Positions are shown in the Moon-centered Earth-Moon rotating frame in 10^3 km (Earth is off to the left at -384).
Each entity keeps one categorical color in every figure: L1 orbit and its unstable manifold, L2 orbit and its stable
manifold, connection A, connection B, and the mirrored connection. Every figure has a legend, and key points are
labeled directly. Hovering a trajectory shows its position and time.
"""

import numpy as np
import plotly.graph_objects as go
from design import INTEGRATOR
from plotly.subplots import make_subplots
from system import C_L1, C_L2, DAY, LSTAR_KM, MU, R_MOON_KM, STEP_OFF_KM, VSTAR_MS, X_L1, X_L2, X_MOON

from astro_tools.astro import plotZvc
from astro_tools.utils.plotting import (
    MUTED,
    PALETTE,
    TEXT,
    arrow,
    axisIds,
    drawBody,
    equalAxes,
    labelPoint,
    saveHtmlAndPng,
    styleFigure,
)

C_L1_ORBIT, C_L2_ORBIT, C_A, C_B, C_MIRROR = PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[3], PALETTE[4]
FORBIDDEN = "#e4e3df"
KKM = LSTAR_KM / 1.0e3  # non-dimensional length -> 10^3 km
HOVER = "x = %{x:.2f}<br>y = %{y:.2f} [10³ km]<br>t = %{customdata:.2f} d<extra>%{fullData.name}</extra>"
HOVER_NO_TIME = "x = %{x:.2f}<br>y = %{y:.2f} [10³ km]<extra>%{fullData.name}</extra>"


def moonXY(states):
    """Moon-centered rotating-frame x, y (10^3 km) of non-dimensional states."""
    states = np.atleast_2d(states)
    return (states[:, 0] - X_MOON) * KKM, states[:, 1] * KKM


def rgba(hex_color, alpha):
    """Hex color with transparency."""
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def path(fig, row, col, states, name, color, width=2.0, dash="solid", t_days=None, showlegend=True, group=None):
    """Trajectory line in the Moon-centered frame with position (and time) hover."""
    x, y = moonXY(states)
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            customdata=t_days,
            mode="lines",
            name=name,
            legendgroup=group or name,
            showlegend=showlegend,
            line={"color": color, "width": width, "dash": dash},
            hovertemplate=HOVER if t_days is not None else HOVER_NO_TIME,
        ),
        row=row,
        col=col,
    )


def forbiddenRegion(fig, row, col, jacobi_level, name=None):
    """Gray forbidden region at the design energy, from the package's plotZvc, shifted to Moon-centered 10^3 km."""
    name = name or f"Forbidden region at C = {jacobi_level} (zero-velocity curves)"
    zvc = plotZvc(MU, jacobi_level, fill=1, x_range=(0.72, 1.28), y_max=0.3, npoints=450, color=FORBIDDEN, name=name)
    for tr in zvc.data:
        tr.x = (np.asarray(tr.x) - X_MOON) * KKM
        tr.y = np.asarray(tr.y) * KKM
        fig.add_trace(tr, row=row, col=col)


def scene(fig, row, col, jacobi_level, orbits, points=True, legend=True, zvc=True):
    """Draw the common background: forbidden region, Lyapunov orbits, Moon, and the L1 / L2 points."""
    if zvc:
        forbiddenRegion(fig, row, col, jacobi_level)
        if not legend:
            fig.data[-2].showlegend = False
    for name, color in (("L1", C_L1_ORBIT), ("L2", C_L2_ORBIT)):
        o = orbits[name]
        path(
            fig,
            row,
            col,
            o["dense"],
            f"{name} Lyapunov orbit ({o['period'] / DAY:.2f} d)",
            color,
            width=2.6,
            t_days=o["dense"][:, 6] / DAY,
            showlegend=legend,
        )
    drawBody(fig, row, col, (0.0, 0.0), R_MOON_KM / 1.0e3, "Moon", label_pos="above")
    if points:
        for name, x_l in (("L1", X_L1), ("L2", X_L2)):
            fig.add_trace(
                go.Scatter(
                    x=[(x_l - X_MOON) * KKM],
                    y=[0.0],
                    mode="markers+text",
                    text=[name],
                    textposition="bottom center",
                    textfont={"size": 11, "color": TEXT},
                    marker={"symbol": "x-thin", "size": 9, "line": {"width": 2, "color": MUTED}},
                    showlegend=False,
                    hovertemplate=f"{name}<extra></extra>",
                ),
                row=row,
                col=col,
            )


def axesKkm(fig, row, col, xr=(-75, 75), yr=(-58, 58)):
    """Moon-centered axes titles, ranges, and equal scales."""
    fig.update_xaxes(title_text="x, Moon-centered rotating frame [10³ km]", range=list(xr), row=row, col=col)
    fig.update_yaxes(title_text="y [10³ km]", range=list(yr), row=row, col=col)
    equalAxes(fig, row, col)


def sectionLine(fig, row, col, y_min=-58):
    """Draw the Poincare section x = 1 - mu, y < 0 as a dashed segment."""
    fig.add_trace(
        go.Scatter(
            x=[0.0, 0.0],
            y=[-R_MOON_KM / 1.0e3, y_min],
            mode="lines",
            name="Section Σ: x = 1 − μ, y < 0",
            line={"color": MUTED, "width": 1.4, "dash": "dash"},
            hoverinfo="skip",
        ),
        row=row,
        col=col,
    )


# ------------------------------------------------------------------ figures
def figureOrbits(orbits, jacobi_level, out):
    """Step 1: L1 and L2 Lyapunov families and the two orbits at the design Jacobi constant."""
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.6, 0.4],
        horizontal_spacing=0.1,
        subplot_titles=(
            f"Lyapunov families and the design orbits (C = {jacobi_level})",
            "Family period vs. Jacobi constant",
        ),
    )
    forbiddenRegion(fig, 1, 1, jacobi_level)
    for name, color in (("L1", C_L1_ORBIT), ("L2", C_L2_ORBIT)):
        fam = orbits[name]["family"]
        for k, m in enumerate(fam[1::2]):
            dense = np.array(INTEGRATOR.integrate_dense(m["state0"], m["period"], 400))
            path(
                fig,
                1,
                1,
                dense,
                f"{name} family (C {fam[0]['jacobi']:.3f} to {fam[-1]['jacobi']:.3f})",
                rgba(color, 0.45),
                width=1.0,
                showlegend=k == 0,
                group=f"{name} family",
            )
    scene(fig, 1, 1, jacobi_level, orbits, zvc=False)

    for name, color in (("L1", C_L1_ORBIT), ("L2", C_L2_ORBIT)):
        fam = orbits[name]["family"]
        o = orbits[name]
        fig.add_trace(
            go.Scatter(
                x=[m["jacobi"] for m in fam],
                y=[m["period"] / DAY for m in fam],
                mode="lines+markers",
                name=f"{name} family",
                legendgroup=f"{name} family",
                showlegend=False,
                line={"color": color, "width": 2},
                marker={"size": 6, "color": color},
                hovertemplate="C = %{x:.4f}<br>period = %{y:.3f} d<extra>%{fullData.name}</extra>",
            ),
            row=1,
            col=2,
        )
        labelPoint(
            fig,
            1,
            2,
            (o["jacobi"], o["period"] / DAY),
            f"{name}: {o['period'] / DAY:.2f} d",
            color=color,
            symbol="diamond",
            position="middle right" if name == "L1" else "top right",
        )
    for c, text in ((C_L1, "C(L1)"), (C_L2, "C(L2)")):
        fig.add_vline(x=c, line={"color": MUTED, "width": 1, "dash": "dot"}, row=1, col=2)
        xid, _ = axisIds(fig, 1, 2)
        fig.add_annotation(
            x=c, y=1.0, xref=xid, yref="paper", text=text, showarrow=False, yshift=-12, xshift=-22,
            font={"size": 11, "color": MUTED},
        )  # fmt: skip
    fig.add_vline(x=jacobi_level, line={"color": TEXT, "width": 1, "dash": "dash"}, row=1, col=2)

    styleFigure(fig, "Step 1 - Planar Lyapunov orbits at a common energy", 1400, 640)
    axesKkm(fig, 1, 1)
    fig.update_xaxes(title_text="Jacobi constant C (energy increases to the left)", row=1, col=2)
    fig.update_yaxes(title_text="Period [d]", row=1, col=2)
    fig.update_layout(legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.14, "yanchor": "top"})
    fig.update_layout(margin={"b": 120})
    return saveHtmlAndPng(fig, out)


def figureManifolds(orbits, branches, cuts, jacobi_level, out, n_draw=48):
    """Step 2: the interior manifold tubes, each propagated to the lunar section."""
    fig = make_subplots(rows=1, cols=1)
    scene(fig, 1, 1, jacobi_level, orbits)
    sectionLine(fig, 1, 1)
    for key, name, color in (
        ("unstable", "W<sup>u</sup>(L1), interior branch (to Σ)", C_L1_ORBIT),
        ("stable", "W<sup>s</sup>(L2), interior branch (from Σ)", C_L2_ORBIT),
    ):
        br, cut = branches[key], cuts[key]
        ok = np.flatnonzero(np.isfinite(cut["states"][:, 0]))
        for k, i in enumerate(ok[:: max(1, len(ok) // n_draw)]):
            traj = np.array(INTEGRATOR.integrate_dense(br.step_off(cut["tau"][i]), cut["states"][i, 6], 200))
            path(
                fig,
                1,
                1,
                traj,
                name,
                rgba(color, 0.5),
                width=0.9,
                t_days=np.abs(traj[:, 6]) / DAY,
                showlegend=k == 0,
                group=key,
            )
    xid, yid = axisIds(fig, 1, 1)
    fig.add_annotation(
        x=0, y=-56, xref=xid, yref=yid, text="Σ", showarrow=False, xshift=10, font={"size": 13, "color": TEXT}
    )
    styleFigure(
        fig,
        f"Step 2 - Manifold tubes through the lunar region (C = {jacobi_level}, {STEP_OFF_KM:.0f} km step-off)",
        1050,
        760,
    )
    axesKkm(fig, 1, 1)
    fig.update_layout(legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.1, "yanchor": "top"})
    fig.update_layout(height=860, margin={"b": 130})
    return saveHtmlAndPng(fig, out)


def sectionTraces(fig, row, col, cuts, showlegend=True, size=4):
    """Section cuts (y in 10^3 km, vy in m/s) of both branches."""
    for key, name, color in (
        ("unstable", "W<sup>u</sup>(L1) cut", C_L1_ORBIT),
        ("stable", "W<sup>s</sup>(L2) cut", C_L2_ORBIT),
    ):
        s = cuts[key]["states"]
        fig.add_trace(
            go.Scatter(
                x=s[:, 1] * KKM,
                y=s[:, 4] * VSTAR_MS,
                customdata=cuts[key]["tau"] / DAY,
                mode="lines+markers",
                name=name,
                legendgroup=key,
                showlegend=showlegend,
                line={"color": color, "width": 1.2},
                marker={"size": size, "color": color},
                hovertemplate="y = %{x:.3f} [10³ km]<br>v<sub>y</sub> = %{y:.2f} m/s<br>"
                "step-off phase %{customdata:.3f} d<extra>%{fullData.name}</extra>",
            ),
            row=row,
            col=col,
        )


def figureSection(cuts, connections, jacobi_level, out):
    """Step 3: Poincare section x = 1 - mu, y < 0 at the design energy, with the two intersections."""
    fig = make_subplots(rows=1, cols=1)
    sectionTraces(fig, 1, 1, cuts)
    xid, yid = axisIds(fig, 1, 1)
    for conn, color in zip(connections, (C_A, C_B), strict=False):
        s = conn["state_a"]
        xy = (s[1] * KKM, s[4] * VSTAR_MS)
        labelPoint(fig, 1, 1, xy, "", color=color, symbol="diamond")
        fig.add_annotation(
            x=xy[0],
            y=xy[1],
            ax=xy[0] + (-7.0 if conn["label"] == "A" else 9.0),
            ay=xy[1] + (10.0 if conn["label"] == "A" else 14.0),
            xref=xid,
            yref=yid,
            axref=xid,
            ayref=yid,
            text=f"<b>{conn['label']}</b>: y = {xy[0]:.2f} × 10³ km, v<sub>y</sub> = {xy[1]:.2f} m/s",
            showarrow=True,
            arrowhead=0,
            arrowwidth=1,
            arrowcolor=MUTED,
            bgcolor="rgba(255,255,255,0.85)",
            font={"size": 11, "color": TEXT},
        )
    fig.add_annotation(
        x=-24.0,
        y=-170,
        xref=xid,
        yref=yid,
        text="Near y → 0 the trajectories graze or hit the Moon<br>(points inside the Moon are removed)",
        showarrow=False,
        xanchor="center",
        font={"size": 11, "color": MUTED},
    )
    styleFigure(fig, f"Step 3 - Poincaré section Σ (x = 1 − μ, y < 0) at C = {jacobi_level}", 1050, 640)
    fig.update_xaxes(title_text="y on Σ [10³ km]")
    fig.update_yaxes(title_text="v<sub>y</sub> on Σ [m/s]", range=[-220, 220])
    fig.update_layout(legend={"x": 0.01, "y": 0.02, "xanchor": "left", "yanchor": "bottom"})
    return saveHtmlAndPng(fig, out)


def figureSweep(sweep, jacobi_level, out):
    """Energy sweep of the first section cuts: where the tubes start to intersect."""
    n = len(sweep)
    cols = 3
    rows = int(np.ceil(n / cols))
    titles = []
    for s in sweep:
        k = s["n_intersections"]
        tag = " (design)" if np.isclose(s["jacobi"], jacobi_level) else ""
        titles.append(f"C = {s['jacobi']:.2f}{tag}: " + (f"{k} intersections" if k else "no intersection"))
    fig = make_subplots(
        rows=rows, cols=cols, subplot_titles=titles, shared_xaxes=True, shared_yaxes=True, vertical_spacing=0.12
    )
    for k, s in enumerate(sweep):
        sectionTraces(fig, k // cols + 1, k % cols + 1, s["cuts"], showlegend=k == 0, size=3)
    styleFigure(fig, "First cuts of the interior manifold tubes on Σ vs. energy", 1400, 760)
    fig.update_xaxes(range=[-60, 0])
    fig.update_yaxes(range=[-650, 650])
    for c in range(1, cols + 1):
        fig.update_xaxes(title_text="y on Σ [10³ km]", row=rows, col=c)
    for r in range(1, rows + 1):
        fig.update_yaxes(title_text="v<sub>y</sub> [m/s]", row=r, col=1)
    fig.update_layout(legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.1, "yanchor": "top"})
    fig.update_layout(margin={"b": 110})
    return saveHtmlAndPng(fig, out)


def figureConnections(orbits, connections, mirrored, jacobi_level, out):
    """Step 4: the refined connections, and the heteroclinic cycle formed with the mirror image."""
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.08,
        subplot_titles=("L1 → L2 heteroclinic connections", "Heteroclinic cycle: A and its mirror image A′"),
    )
    for col in (1, 2):
        scene(fig, 1, col, jacobi_level, orbits, legend=col == 1)
    sectionLine(fig, 1, 1)
    for conn, color in zip(connections, (C_A, C_B), strict=False):
        tr = conn["traj"]
        path(
            fig,
            1,
            1,
            tr,
            f"Connection {conn['label']} (L1 → L2): {conn['tof']:.1f} d step-off to step-on, "
            f"min. lunar alt. {conn['min_lunar_alt_km']:,.0f} km",
            color,
            width=2.2,
            t_days=tr[:, 6] / DAY,
            group=conn["label"],
        )
        px_, py_ = moonXY(conn["state_a"])
        labelPoint(fig, 1, 1, (px_[0], py_[0]), conn["label"], color=color, symbol="diamond", position="middle left")
    for name, color, idx, label in (("start", C_L1_ORBIT, 0, "L1 step-off"), ("end", C_L2_ORBIT, -1, "L2 step-on")):
        x, y = moonXY(connections[0]["traj"][idx])
        labelPoint(fig, 1, 1, (x[0], y[0]), label, color=color, position="top left" if idx == 0 else "top right")

    a = connections[0]
    t_a = a["traj"][:, 6] / DAY
    path(fig, 1, 2, a["traj"], "Connection A", C_A, width=2.2, t_days=t_a, showlegend=False, group="A")
    path(fig, 1, 2, mirrored, "A′: L2 → L1 (mirror image, above)", C_MIRROR, width=2.2, t_days=mirrored[:, 6] / DAY)
    for tr, color in ((a["traj"], C_A), (mirrored, C_MIRROR)):
        x, y = moonXY(tr)
        i = int(0.55 * len(x))
        arrow(fig, 1, 2, (x[i - 25], y[i - 25]), (x[i], y[i]), color=color)

    styleFigure(fig, f"Step 4 - Refined heteroclinic connections (C = {jacobi_level})", 1500, 700)
    for col in (1, 2):
        axesKkm(fig, 1, col)
    fig.update_layout(legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.14, "yanchor": "top"})
    fig.update_layout(margin={"b": 130})
    return saveHtmlAndPng(fig, out)


def figureVerification(connections, verification, study, orbits, out):
    """Step 5: shadowing of both orbits by the integrated patch state, and the step-off size study."""
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.1,
        subplot_titles=(
            "Patch state integrated backward (to L1) and forward (to L2)",
            "Step-off distance study: patch point fixed, flight time grows like ln(1/d)",
        ),
    )
    rates = f"{verification['A']['backward']['rate']:.3f} and {verification['A']['forward']['rate']:.3f} /d"
    for conn, color in zip(connections, (C_A, C_B), strict=False):
        v = verification[conn["label"]]
        t = np.concatenate([v["backward"]["t_days"][::-1], v["forward"]["t_days"][1:]])
        d = np.concatenate([v["backward"]["dist"][::-1], v["forward"]["dist"][1:]])
        fig.add_trace(
            go.Scatter(
                x=t,
                y=d,
                mode="lines",
                name=f"Connection {conn['label']}: distance to the L1 (t < 0) / L2 (t > 0) orbit",
                line={"color": color, "width": 1.8},
                hovertemplate="t = %{x:.2f} d<br>distance = %{y:.3g}<extra>%{fullData.name}</extra>",
            ),
            row=1,
            col=1,
        )
        for key in ("backward", "forward"):
            w = v[key]
            i0 = int(np.argmin(np.abs(w["t_days"] - w["t_step"])))
            fig.add_trace(
                go.Scatter(
                    x=[w["t_step"]],
                    y=[w["dist"][i0]],
                    mode="markers",
                    marker={"symbol": "circle", "size": 8, "color": color, "line": {"color": "white", "width": 1}},
                    name="Step-off / step-on points",
                    legendgroup="steps",
                    showlegend=conn["label"] == "A" and key == "backward",
                    hovertemplate="step point, t = %{x:.2f} d<extra></extra>",
                ),
                row=1,
                col=1,
            )
            if conn["label"] == "A":
                sgn = -1.0 if key == "backward" else 1.0
                name = "L1" if sgn < 0 else "L2"
                t0 = abs(w["t_step"])
                tt = np.linspace(t0, t0 + 1.6 * orbits[name]["period"] / DAY, 50)
                ref = w["dist"][i0] * np.exp(-w["rate"] * (tt - t0))
                fig.add_trace(
                    go.Scatter(
                        x=sgn * tt,
                        y=ref,
                        mode="lines",
                        name=f"e-folding at ln(λ)/T of each orbit ({rates})",
                        legendgroup="ref",
                        showlegend=key == "backward",
                        line={"color": TEXT, "width": 1.2, "dash": "dash"},
                        hovertemplate=f"{name} rate {w['rate']:.3f} /d<extra></extra>",
                    ),
                    row=1,
                    col=1,
                )
    xid, yid = axisIds(fig, 1, 1)
    closest = min(min(v[k]["min_dist"] for k in v) for v in verification.values())
    scale = f"1e-6 = {1e-6 * LSTAR_KM * 1e3:.0f} m or {1e-6 * VSTAR_MS * 1e3:.2f} mm/s"
    fig.add_annotation(
        x=0.0, y=np.log10(1.0e-8), xref=xid, yref=yid, xanchor="center", showarrow=False,
        text=f"Closest approach ~{closest:.0e} ({scale}): the ~1e-10 patch accuracy grows<br>"
        "like e<sup>νt</sup> on the way in (the same instability), and the trajectory then peels off",
        font={"size": 11, "color": MUTED},
    )  # fmt: skip
    fig.add_vline(x=0.0, line={"color": MUTED, "width": 1, "dash": "dot"}, row=1, col=1)

    steps = np.array([s["step_km"] for s in study])
    for label, color in (("A", C_A), ("B", C_B)):
        tof = np.array([next(c["tof"] for c in s["connections"] if c["label"] == label) for s in study])
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=tof,
                mode="markers+lines",
                name=f"Connection {label}: step-off to step-on time",
                line={"color": color, "width": 1.4},
                marker={"size": 9, "color": color},
                hovertemplate="d = %{x} km<br>time of flight %{y:.2f} d<extra>%{fullData.name}</extra>",
                legendgroup=f"tof{label}",
            ),
            row=1,
            col=2,
        )
    rate_sum = 1.0 / verification["A"]["backward"]["rate"] + 1.0 / verification["A"]["forward"]["rate"]
    a_tof = np.array([next(c["tof"] for c in s["connections"] if c["label"] == "A") for s in study])
    i_ref = int(np.argmin(steps))
    dd = np.geomspace(steps.min(), steps.max(), 50)
    fig.add_trace(
        go.Scatter(
            x=dd,
            y=a_tof[i_ref] - rate_sum * np.log(dd / steps[i_ref]),
            mode="lines",
            name=f"Theory: slope −(1/ν<sub>1</sub> + 1/ν<sub>2</sub>) = −{rate_sum:.2f} d per e-fold of d",
            line={"color": TEXT, "width": 1.2, "dash": "dash"},
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )

    styleFigure(fig, "Step 5 - Verification", 1500, 680)
    fig.update_xaxes(title_text="Time since the patch on Σ [d]", row=1, col=1)
    fig.update_yaxes(
        title_text="Phase-space distance to the Lyapunov orbit [non-dimensional]",
        type="log",
        range=[-9, 0.5],
        exponentformat="power",
        row=1,
        col=1,
    )
    fig.update_xaxes(title_text="Step-off distance d [km]", type="log", tickvals=[1, 2, 5, 10, 20, 50], row=1, col=2)
    fig.update_yaxes(title_text="Time of flight, step-off to step-on [d]", row=1, col=2)
    fig.update_layout(legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.14, "yanchor": "top"})
    fig.update_layout(margin={"b": 140})
    return saveHtmlAndPng(fig, out)
