"""
plots.py

Figures for the halo families and bifurcations example (Plotly), written as interactive HTML and, when the optional
kaleido exporter is installed, PNG.

One categorical color per family in every figure (the package palette, in fixed order): L1 Lyapunov, L2 Lyapunov, L1
southern halo, L2 southern halo, and the NRHOs located on the L2 family. Tabulated members (astro.periodicOrbitDf) are
open markers in their family's color; bifurcations are labeled directly.

Functions
---------
figureFamilies  : the four families in the x-y, x-z, and y-z projections (non-dimensional rotating frame)
figureStability : stability indices against the Jacobi constant, with the tabulated values and the bifurcations
figureBroucke   : the Broucke stability diagram, in the classic window (halo families) and compressed (all families)
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from system import LSTAR_KM, MOON, MU, R_MOON_KM, X_L1, X_L2

from astro_tools.utils.asset import highAccuracyIntegrator
from astro_tools.utils.plotting import (
    BODY,
    PALETTE,
    TEXT,
    brouckeDiagram,
    drawBody,
    equalAxes,
    lagrangePointMarker,
    styleFigure,
    withAlpha,
)

COLORS = {"L1 Lyapunov": PALETTE[0], "L2 Lyapunov": PALETTE[1], "L1 halo": PALETTE[2], "L2 halo": PALETTE[3]}
NRHO_COLOR = PALETTE[4]
LEGEND_BELOW = {"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.14, "yanchor": "top"}
N_DRAWN = 24  # members drawn per family in the geometry figure


def _orbit(integrator, member, n=600):
    """Dense positions of one period of a member."""
    return np.asarray(integrator.integrate_dense(member["state0"], member["period"], n))[:, 0:3]


def figureFamilies(ode, families, nrhos):
    """
    Plot the four families in the x-y, x-z, and y-z projections

    Parameters
    ----------
    ode : CR3BP
        Model
    families : dict
        Family name -> members
    nrhos : dict
        NRHO name -> member (on the L2 halo family)
    """
    integ = highAccuracyIntegrator(ode)
    fig = make_subplots(rows=1, cols=3, subplot_titles=("x-y", "x-z", "y-z"), horizontal_spacing=0.07)
    views = ((0, 1, "x", "y"), (0, 2, "x", "z"), (1, 2, "y", "z"))
    for name, members in families.items():
        picks = np.unique(np.linspace(0, len(members) - 1, N_DRAWN).astype(int))
        for j, i in enumerate(picks):
            r = _orbit(integ, members[i])
            for col, (a, b, _, _) in enumerate(views, start=1):
                fig.add_trace(
                    go.Scatter(
                        x=r[:, a], y=r[:, b], mode="lines", name=name, legendgroup=name,
                        showlegend=col == 1 and j == 0, line={"color": withAlpha(COLORS[name], 0.75), "width": 1},
                        hovertemplate=f"{name}<br>C = {members[i]['jacobi']:.5f}<extra></extra>",
                    ),
                    row=1, col=col,
                )  # fmt: skip
    for k, (name, member) in enumerate(nrhos.items()):
        r = _orbit(integ, member)
        for col, (a, b, _, _) in enumerate(views, start=1):
            fig.add_trace(
                go.Scatter(
                    x=r[:, a], y=r[:, b], mode="lines", name=name, legendgroup=name, showlegend=col == 1,
                    line={"color": NRHO_COLOR, "width": 3, "dash": "solid" if k == 0 else "dash"},
                    hovertemplate=f"{name}<br>C = {member['jacobi']:.5f}<extra></extra>",
                ),
                row=1, col=col,
            )  # fmt: skip
    r_moon = R_MOON_KM / LSTAR_KM
    for col, (a, b, xl, yl) in enumerate(views, start=1):
        drawBody(fig, 1, col, (MOON[a], MOON[b]), r_moon, "Moon", BODY, label_pos="below")
        if b != 2 or a == 0:
            for lx, lname in ((X_L1, "L1"), (X_L2, "L2")):
                if a == 0:
                    lagrangePointMarker(fig, 1, col, (lx, 0.0), lname)
        fig.update_xaxes(title_text=f"{xl} [nd]", row=1, col=col)
        fig.update_yaxes(title_text=f"{yl} [nd]", row=1, col=col)
        equalAxes(fig, 1, col)
    styleFigure(fig, f"Earth-Moon L1 and L2 Lyapunov and southern halo families (μ = {MU:.10f})", 1350, 560)
    fig.update_layout(legend=LEGEND_BELOW, margin={"b": 120})
    return fig


def figureStability(families, bifurcations, tables, nrhos):
    """
    Stability indices against the Jacobi constant

    Parameters
    ----------
    families : dict
        Family name -> members
    bifurcations : list of dict
        "label", "member" (located points to mark)
    tables : dict
        Family name -> list of (jacobi, stability index) tabulated members
    nrhos : dict
        NRHO name -> member
    """
    fig = go.Figure()
    for name, members in families.items():
        c = np.array([m["jacobi"] for m in members])
        nu = np.array([sorted(m["nu"], reverse=True) for m in members])
        for p, (dash, width, label) in enumerate((("solid", 2.5, "larger index"), ("dot", 1.5, "smaller index"))):
            fig.add_trace(
                go.Scatter(
                    x=c, y=nu[:, p], mode="lines", name=f"{name} ({label})", legendgroup=name,
                    line={"color": COLORS[name], "width": width, "dash": dash},
                    hovertemplate=f"{name}<br>C = %{{x:.5f}}<br>ν = %{{y:.4g}}<extra>{label}</extra>",
                )
            )  # fmt: skip
        if name in tables:
            jt, nt = np.array(tables[name]).T
            fig.add_trace(
                go.Scatter(
                    x=jt, y=nt, mode="markers", name=f"{name}: table", legendgroup=name, showlegend=False,
                    marker={"size": 9, "color": "white", "line": {"color": COLORS[name], "width": 1.8}},
                    hovertemplate=f"{name} (table)<br>C = %{{x:.5f}}<br>ν = %{{y:.4g}}<extra></extra>",
                )
            )  # fmt: skip
    fig.add_trace(
        go.Scatter(
            x=[np.nan], y=[np.nan], mode="markers", name="tabulated (Grebow, astro.periodicOrbitDf)",
            marker={"size": 9, "color": "white", "line": {"color": TEXT, "width": 1.8}},
        )
    )  # fmt: skip
    for b in bifurcations:
        m = b["member"]
        fig.add_trace(
            go.Scatter(
                x=[m["jacobi"]], y=[max(m["nu"])], mode="markers+text", text=[b["label"]],
                textposition=b.get("position", "top center"), textfont={"size": 11, "color": TEXT},
                marker={"symbol": "diamond", "size": 11, "color": TEXT, "line": {"color": "white", "width": 1}},
                showlegend=False, hovertemplate=f"{b['label']}<br>C = %{{x:.6f}}<extra></extra>",
            )
        )  # fmt: skip
    for name, m in nrhos.items():
        fig.add_trace(
            go.Scatter(
                x=[m["jacobi"]], y=[max(m["nu"])], mode="markers+text", text=[name], textposition="top center",
                textfont={"size": 11, "color": TEXT}, showlegend=False,
                marker={"symbol": "star", "size": 14, "color": NRHO_COLOR, "line": {"color": "white", "width": 1}},
                hovertemplate=f"{name}<br>C = %{{x:.6f}}<extra></extra>",
            )
        )  # fmt: skip
    fig.update_xaxes(title_text="Jacobi constant", autorange="reversed")
    ticks = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
    fig.update_yaxes(title_text="stability index ν = (|λ| + 1/|λ|) / 2", type="log", tickvals=ticks)
    styleFigure(fig, "Stability of the L1 and L2 Lyapunov and southern halo families", 1250, 720)
    fig.update_layout(legend=LEGEND_BELOW, margin={"b": 170})
    return fig


ASINH_TICKS = np.array([-1000.0, -100.0, -10.0, -2.0, 0.0, 2.0, 10.0, 100.0, 1000.0, 10000.0])


def figureBroucke(families, crossings, nrhos):
    """
    Plot the Broucke stability diagram: the classic window (halo families) and an asinh-compressed view (all)

    Parameters
    ----------
    families : dict
        Family name -> members
    crossings : list of dict
        "label", "member" (located Broucke crossings to mark)
    nrhos : dict
        NRHO name -> member
    """
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.09,
        subplot_titles=("Classic window (the halo families)", "All families (asinh-compressed axes)"),
    )  # fmt: skip
    windows = (((-6.0, 6.0), (-4.0, 14.0), None), ((-3000.0, 20.0), (-3000.0, 20000.0), np.arcsinh))
    for col, (aw, bw, tf) in enumerate(windows, start=1):
        f = (lambda v: v) if tf is None else tf
        brouckeDiagram(fig, 1, col, aw, bw, transform=tf, showlegend=col == 1)
        for name, members in families.items():
            a = np.array([m["alpha"] for m in members])
            b = np.array([m["beta"] for m in members])
            c = np.array([m["jacobi"] for m in members])
            fig.add_trace(
                go.Scatter(
                    x=f(a), y=f(b), customdata=np.column_stack([a, b, c]), mode="lines", name=name, legendgroup=name,
                    showlegend=col == 1, line={"color": COLORS[name], "width": 2.5},
                    hovertemplate=f"{name}<br>α = %{{customdata[0]:.4g}}, β = %{{customdata[1]:.4g}}<br>"
                    "C = %{customdata[2]:.5f}<extra></extra>",
                ),
                row=1, col=col,
            )  # fmt: skip
        for x in crossings:
            m = x["member"]
            fig.add_trace(
                go.Scatter(
                    x=[f(m["alpha"])], y=[f(m["beta"])], mode="markers", showlegend=False,
                    marker={"symbol": "diamond", "size": 9, "color": TEXT, "line": {"color": "white", "width": 1}},
                    hovertemplate=f"{x['label']}<br>C = {m['jacobi']:.6f}<extra></extra>",
                ),
                row=1, col=col,
            )  # fmt: skip
        for j, (name, m) in enumerate(nrhos.items()):
            fig.add_trace(
                go.Scatter(
                    x=[f(m["alpha"])], y=[f(m["beta"])], mode="markers+text" if col == 1 else "markers",
                    text=[name], showlegend=False, textposition="bottom center" if j == 0 else "top right",
                    textfont={"size": 11, "color": TEXT},
                    marker={"symbol": "star", "size": 13, "color": NRHO_COLOR, "line": {"color": "white", "width": 1}},
                    hovertemplate=f"{name}<br>C = {m['jacobi']:.6f}<extra></extra>",
                ),
                row=1, col=col,
            )  # fmt: skip
        if tf is not None:
            ticks = {"tickvals": np.arcsinh(ASINH_TICKS), "ticktext": [f"{v:g}" for v in ASINH_TICKS]}
            fig.update_xaxes(**ticks, row=1, col=col)
            fig.update_yaxes(**ticks, row=1, col=col)
    fig.add_annotation(
        x=0.0, y=1.0, xref="x", yref="y", text="stable", showarrow=False, font={"size": 12, "color": TEXT}
    )  # fmt: skip
    fig.add_annotation(
        x=0.0, y=11.0, xref="x", yref="y", text="complex quadruplet", showarrow=False, font={"size": 12, "color": TEXT}
    )  # fmt: skip
    styleFigure(fig, "Broucke stability diagram (diamonds: located bifurcations and folds)", 1350, 640)
    fig.update_layout(legend=LEGEND_BELOW, margin={"b": 150})
    return fig
