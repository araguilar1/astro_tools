"""
plots.py

Figures for the ballistic lunar transfer example (Plotly), written as interactive HTML and, when the optional kaleido
exporter is installed, PNG.

Each model keeps one categorical color in every figure (the package palette, in fixed order): patched CR3BPs,
BCR4BP, ephemeris, ephemeris with the KSC parking orbit, and the direct transfer. Every figure has a legend, key points
are labeled directly, and hovering a trajectory shows its position and the time since departure.

Functions
---------
figureFamilyMap   : the patched model's (Sun angle, arrival angle) map of the departure perigee, with the solutions
figureSunEarth    : every model in the Earth-centered Sun-Earth rotating frame, and the lunar approach
figureEphemeris   : the final design in J2000 (3D), and the Earth range of every model vs time
figureTrade       : delta-V vs flight time (BLT vs direct), and the natural parking orbit inclination by arrival month
"""

import numpy as np
import plotly.graph_objects as go
from mission import AU, INC_LEO_KSC, LD, R_EARTH, R_MOON, SE, TOF_MAX_BLT, TOF_MIN_BLT
from plotly.subplots import make_subplots

from astro_tools.utils.plotting import (
    BODY,
    EARTH,
    GRID,
    MUTED,
    PALETTE,
    TEXT,
    arrow,
    axisIds,
    circlePoints,
    drawBody,
    equalAxes,
    labelPoint,
    lagrangePointMarker,
    lineTrace,
    saveHtmlAndPng,
    styleFigure,
)

COLORS = {"patched": PALETTE[0], "bcr4bp": PALETTE[1], "ephemeris": PALETTE[2], "ksc": PALETTE[3], "direct": PALETTE[4]}
MKM = 1.0e-9  # m -> 10^6 km
KKM = 1.0e-6  # m -> 10^3 km
HOVER_MKM = {"units": "[10⁶ km]", "xy_digits": 3, "t_units": "d since departure", "t_digits": 1}
HOVER_KKM = {"units": "[10³ km]", "xy_digits": 1, "t_units": "d since departure", "t_digits": 2}
LEGEND_BELOW = {"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.12, "yanchor": "top"}


def figureFamilyMap(scan, sols, designs, path):
    """
    Map the patched model's departure perigee over (Sun angle at arrival, arrival angle), with the solutions

    Parameters
    ----------
    scan : dict
        patched_cr3bp.scanMap result ("theta", "alpha", "rp" (m), "tof" (days))
    sols : list of dict
        Every refined patched solution
    designs : list of tuple
        (label, theta, alpha, color, symbol) of the chosen designs to mark
    path : pathlib.Path
        Output path without extension
    """
    rp, tof = scan["rp"], scan["tof"]
    alt = np.where(np.isfinite(rp) & (tof >= TOF_MIN_BLT) & (tof <= TOF_MAX_BLT), (rp - R_EARTH) / 1.0e3, np.nan)
    z = np.log10(np.clip(alt, 10.0, None))
    fig = make_subplots(rows=1, cols=1)
    ticks = [10, 100, 1000, 10000, 100000]
    fig.add_trace(
        go.Heatmap(
            x=np.degrees(scan["alpha"]),
            y=np.degrees(scan["theta"]),
            z=z,
            customdata=alt,
            colorscale=[[0.0, "#08306b"], [0.5, "#4a8fd0"], [1.0, "#e8f1fb"]],
            zmin=1.0,
            zmax=5.0,
            colorbar={
                "title": {"text": "Departure perigee<br>altitude [km]"},
                "tickvals": np.log10(ticks),
                "ticktext": [f"{t:,}" for t in ticks],
                "len": 0.8,
            },
            hovertemplate="alpha = %{x:.0f}°<br>Sun angle = %{y:.0f}°<br>perigee altitude %{customdata:,.0f} km"
            "<extra></extra>",
            name="perigee map",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[np.degrees(s["alpha"]) % 360 for s in sols],
            y=[np.degrees(s["phase"]) % 360 for s in sols],
            mode="markers",
            name="Exact transfers from a 185 km parking orbit (patched model)",
            marker={"size": 8, "color": "white", "line": {"color": TEXT, "width": 1.2}},
            customdata=np.array([[s["tof"], s["dv_tli"]] for s in sols]),
            hovertemplate="alpha = %{x:.2f}°<br>Sun angle = %{y:.2f}°<br>TOF %{customdata[0]:.1f} d<br>"
            "TLI ΔV %{customdata[1]:.1f} m/s<extra></extra>",
        )
    )
    for label, theta, alpha, color, symbol in designs:
        fig.add_trace(
            go.Scatter(
                x=[np.degrees(alpha) % 360],
                y=[np.degrees(theta) % 360],
                mode="markers",
                name=label,
                marker={"size": 14, "color": color, "symbol": symbol, "line": {"color": "white", "width": 1.5}},
                hovertemplate=f"{label}<br>alpha = %{{x:.2f}}°<br>Sun angle = %{{y:.2f}}°<extra></extra>",
            )
        )
    styleFigure(fig, "Where ballistic lunar transfers are: patched-model map of the departure perigee (C3 = 0)", 1100,
                760)  # fmt: skip
    fig.update_xaxes(title_text="Arrival periapsis angle alpha from the Earth-Moon line [deg]", range=[0, 360],
                     dtick=45)  # fmt: skip
    fig.update_yaxes(title_text="Sun angle at arrival, Earth-Moon frame [deg]", range=[0, 360], dtick=45)
    fig.update_layout(legend=LEGEND_BELOW, margin={"b": 140})
    return saveHtmlAndPng(fig, path)


def figureSunEarth(curves, path):
    """
    Every model in the Earth-centered Sun-Earth rotating frame (left) and the lunar approach (right)

    Parameters
    ----------
    curves : list of dict
        One per model: "label", "color", "dash", "se" (Earth-centered Sun-Earth rotating positions, m), "moon_rel"
        (Moon-centered Earth-Moon rotating positions, m), "t" (days since departure)
    path : pathlib.Path
        Output path without extension
    """
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.6, 0.4],
        horizontal_spacing=0.08,
        subplot_titles=(
            "Sun-Earth rotating frame, Earth-centered (Sun to the left)",
            "Lunar arrival, Moon-centered Earth-Moon rotating frame",
        ),
    )
    x, y = circlePoints((0.0, 0.0), LD * MKM, 300)
    lineTrace(fig, 1, 1, x, y, "Moon's orbit", MUTED, width=1.0, dash="dot")
    for c in curves:
        lineTrace(fig, 1, 1, c["se"][:, 0] * MKM, c["se"][:, 1] * MKM, c["label"], c["color"], t=c["t"],
                  dash=c.get("dash", "solid"), width=1.8, **HOVER_MKM)  # fmt: skip
        last = c["t"] > c["t"][-1] - 3.0
        lineTrace(fig, 1, 2, c["moon_rel"][last, 0] * KKM, c["moon_rel"][last, 1] * KKM, c["label"], c["color"],
                  t=c["t"][last], dash=c.get("dash", "solid"), width=1.8, showlegend=False, **HOVER_KKM)  # fmt: skip
    drawBody(fig, 1, 1, (0.0, 0.0), 0.02, "Earth", color=EARTH, label_pos="below")
    for name in ("L1", "L2"):
        xl = (getattr(SE, name)[0] - SE.P2[0]) * AU * MKM
        lagrangePointMarker(fig, 1, 1, (xl, 0.0), f"Sun-Earth {name}")
    xid, yid = axisIds(fig, 1, 1)
    arrow(fig, 1, 1, (-0.25, 1.75), (-0.95, 1.75), "to the Sun", color=MUTED)
    for qx, qy, q in ((-1.4, 1.4, "II"), (1.4, 1.4, "I"), (-1.4, -1.4, "III"), (1.4, -1.4, "IV")):
        fig.add_annotation(x=qx, y=qy, xref=xid, yref=yid, text=f"quadrant {q}", showarrow=False,
                           font={"size": 11, "color": MUTED})  # fmt: skip
    drawBody(fig, 1, 2, (0.0, 0.0), R_MOON * KKM, "Moon", label_pos="below")
    xid2, yid2 = axisIds(fig, 1, 2)
    fig.add_annotation(x=-38, y=36, xref=xid2, yref=yid2, text="← to Earth", showarrow=False, xanchor="left",
                       font={"size": 11, "color": MUTED})  # fmt: skip
    styleFigure(fig, "Ballistic lunar transfer: the Sun raises the perigee from the parking orbit to the Moon", 1500,
                760)  # fmt: skip
    fig.update_xaxes(title_text="x [10⁶ km]", range=[-2.0, 2.0], row=1, col=1)
    fig.update_yaxes(title_text="y [10⁶ km]", range=[-2.0, 2.0], row=1, col=1)
    equalAxes(fig, 1, 1)
    fig.update_xaxes(title_text="x [10³ km]", range=[-40, 40], row=1, col=2)
    fig.update_yaxes(title_text="y [10³ km]", range=[-40, 40], row=1, col=2)
    equalAxes(fig, 1, 2)
    fig.update_layout(legend=LEGEND_BELOW, margin={"b": 130})
    return saveHtmlAndPng(fig, path)


def figureEphemeris(final, ranges, path):
    """
    Draw the final design in Earth-centered J2000 (left, 3D) and the Earth range of every model (right)

    Parameters
    ----------
    final : dict
        "label", "color", "r" (J2000 positions, m), "moon" (Moon J2000 positions, m), "t" (days since departure)
    ranges : list of dict
        One per model: "label", "color", "dash", "t" (days since departure), "r_earth" (m)
    path : pathlib.Path
        Output path without extension
    """
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.5, 0.5],
        horizontal_spacing=0.08,
        specs=[[{"type": "scene"}, {"type": "xy"}]],
        subplot_titles=(f"{final['label']}, Earth-centered J2000", "Distance from the Earth"),
    )
    hover3d = "X = %{x:.3f}<br>Y = %{y:.3f}<br>Z = %{z:.3f} [10⁶ km]<extra>%{fullData.name}</extra>"
    r, m = final["r"] * MKM, final["moon"] * MKM
    fig.add_trace(
        go.Scatter3d(
            x=m[:, 0],
            y=m[:, 1],
            z=m[:, 2],
            mode="lines",
            name="Moon (DE440)",
            line={"color": MUTED, "width": 2},  # solid: 3D dashes restart on every segment and render broken
            hovertemplate=hover3d,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(go.Scatter3d(x=r[:, 0], y=r[:, 1], z=r[:, 2], mode="lines", name=final["label"], showlegend=False,
                               legendgroup=final["label"], line={"color": final["color"], "width": 4},
                               hovertemplate=hover3d), row=1, col=1)  # fmt: skip
    for xyz, text, color in ((np.zeros(3), "Earth / departure", EARTH), (m[-1], "Moon at arrival", BODY)):
        fig.add_trace(go.Scatter3d(x=[xyz[0]], y=[xyz[1]], z=[xyz[2]], mode="markers+text", text=[text],
                                   textposition="top center", marker={"size": 5, "color": color},
                                   textfont={"size": 11, "color": TEXT}, showlegend=False,
                                   hovertemplate=f"{text}<extra></extra>"), row=1, col=1)  # fmt: skip
    pts = np.vstack([r, m, np.zeros((1, 3))])
    center, half = 0.5 * (pts.max(0) + pts.min(0)), 0.55 * (pts.max(0) - pts.min(0)).max()
    scene_axis = {"backgroundcolor": "white", "gridcolor": GRID, "showbackground": True, "zerolinecolor": GRID}
    fig.update_scenes(
        xaxis={**scene_axis, "title": "X J2000 [10⁶ km]", "range": [center[0] - half, center[0] + half]},
        yaxis={**scene_axis, "title": "Y J2000 [10⁶ km]", "range": [center[1] - half, center[1] + half]},
        zaxis={**scene_axis, "title": "Z J2000 [10⁶ km]", "range": [center[2] - half, center[2] + half]},
        aspectmode="cube",
        camera={"eye": {"x": 1.4, "y": -1.4, "z": 0.9}},
        row=1,
        col=1,
    )
    hover = "t = %{x:.1f} d<br>range = %{y:.3f} 10⁶ km<extra>%{fullData.name}</extra>"
    for c in ranges:
        fig.add_trace(go.Scatter(x=c["t"], y=c["r_earth"] * MKM, mode="lines", name=c["label"], legendgroup=c["label"],
                                 line={"color": c["color"], "width": 1.8, "dash": c.get("dash", "solid")},
                                 hovertemplate=hover), row=1, col=2)  # fmt: skip
    fig.add_hline(y=LD * MKM, line={"color": MUTED, "width": 1, "dash": "dot"}, row=1, col=2,
                  exclude_empty_subplots=False)  # fmt: skip
    xid, yid = axisIds(fig, 1, 2)
    fig.add_annotation(x=1.0, y=LD * MKM, xref=f"{xid} domain", yref=yid, xanchor="right", yshift=10,
                       text="Moon's distance", showarrow=False, font={"size": 11, "color": MUTED})  # fmt: skip
    styleFigure(fig, "DE440 ephemeris design", 1550, 700)
    fig.update_xaxes(title_text="Time since departure [days]", row=1, col=2)
    fig.update_yaxes(title_text="Distance from the Earth's center [10⁶ km]", row=1, col=2)
    fig.update_layout(legend=LEGEND_BELOW, margin={"b": 120})
    return saveHtmlAndPng(fig, path)


def figureTrade(direct, blts, months, chosen_jd, path):
    """
    Delta-V vs flight time, BLT vs direct (left), and the natural parking orbit inclination by arrival month (right)

    Parameters
    ----------
    direct : list of dict
        Direct transfer sweep: "v_inf" (m/s), "tof" (d), "dv_tli", "loi", "total" (m/s)
    blts : list of dict
        BLT designs: "label", "color", "tof", "dv_tli", "loi", "total"
    months : list of dict
        Stage 4 months: "date" (str), "inc_leo" (rad), "jd"
    chosen_jd : float
        Arrival epoch of the chosen month
    path : pathlib.Path
        Output path without extension
    """
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.6, 0.4],
        horizontal_spacing=0.1,
        subplot_titles=(
            "Total ΔV (TLI + lunar orbit insertion) vs flight time",
            "Natural parking orbit inclination by arrival month",
        ),
    )
    tof = [d["tof"] for d in direct]
    fig.add_trace(
        go.Scatter(
            x=tof,
            y=[d["total"] for d in direct],
            mode="lines+markers",
            name="Direct transfers, BCR4BP (arrival v∞ sweep)",
            line={"color": COLORS["direct"], "width": 2},
            marker={"size": 8, "color": COLORS["direct"]},
            customdata=np.array([[d["v_inf"], d["dv_tli"], d["loi"]] for d in direct]),
            hovertemplate="TOF %{x:.2f} d<br>total %{y:.1f} m/s<br>v∞ %{customdata[0]:.0f} m/s<br>"
            "TLI %{customdata[1]:.1f} m/s<br>LOI %{customdata[2]:.1f} m/s<extra></extra>",
        ),
        row=1,
        col=1,
    )
    best = min(direct, key=lambda d: d["total"])
    text = f"minimum-energy direct: {best['total']:.0f} m/s"
    labelPoint(fig, 1, 1, (best["tof"], best["total"]), text, color=COLORS["direct"], position="top center")
    for b in blts:
        fig.add_trace(
            go.Scatter(
                x=[b["tof"]],
                y=[b["total"]],
                mode="markers",
                name=f"BLT, {b['label']}",
                marker={"size": 12, "color": b["color"], "symbol": "diamond", "line": {"color": "white", "width": 1.5}},
                customdata=[[b["dv_tli"], b["loi"]]],
                hovertemplate=f"{b['label']}<br>TOF %{{x:.1f}} d<br>total %{{y:.1f}} m/s<br>"
                "TLI %{customdata[0]:.1f} m/s<br>LOI %{customdata[1]:.1f} m/s<extra></extra>",
            ),
            row=1,
            col=1,
        )
    saving = best["total"] - np.mean([b["total"] for b in blts])
    xid, yid = axisIds(fig, 1, 1)
    fig.add_annotation(x=np.log10(20.0), y=best["total"] - 0.45 * saving, xref=xid, yref=yid, showarrow=False,
                       text=f"BLT: ~{saving:.0f} m/s less ΔV<br>for ~{np.mean([b['tof'] for b in blts]):.0f} days "
                       "of flight", font={"size": 12, "color": TEXT})  # fmt: skip

    dates = [m["date"] for m in months]
    incs = [np.degrees(m["inc_leo"]) for m in months]
    fig.add_trace(
        go.Scatter(x=dates, y=incs, mode="lines+markers", name="Natural parking orbit inclination (ephemeris)",
                   line={"color": COLORS["ephemeris"], "width": 1.8}, marker={"size": 8, "color": COLORS["ephemeris"]},
                   hovertemplate="arrival %{x}<br>inclination %{y:.2f}°<extra></extra>"),
        row=1,
        col=2,
    )  # fmt: skip
    k = int(np.argmin([abs(m["jd"] - chosen_jd) for m in months]))
    labelPoint(fig, 1, 2, (dates[k], incs[k]), "chosen month", color=COLORS["ksc"], symbol="diamond",
               position="bottom center")  # fmt: skip
    fig.add_hline(y=np.degrees(INC_LEO_KSC), line={"color": MUTED, "dash": "dot", "width": 1}, row=1, col=2,
                  exclude_empty_subplots=False)  # fmt: skip
    xid2, yid2 = axisIds(fig, 1, 2)
    fig.add_annotation(x=0.0, y=np.degrees(INC_LEO_KSC), xref=f"{xid2} domain", yref=yid2, xanchor="left", yshift=-12,
                       text="28.5°: due-east launch from KSC", showarrow=False,
                       font={"size": 11, "color": MUTED})  # fmt: skip
    styleFigure(fig, "Trades: flight time for delta-V, and the launch period", 1550, 720)
    fig.update_xaxes(title_text="Time of flight [days] (log scale)", type="log", row=1, col=1)
    fig.update_yaxes(title_text="TLI + LOI ΔV [m/s] (185 km LEO to 100 km circular lunar orbit)", row=1, col=1)
    fig.update_xaxes(title_text="Arrival date (same Sun angle each synodic month)", tickangle=-40, row=1, col=2)
    fig.update_yaxes(title_text="Inclination to the Earth's equator [deg]", row=1, col=2)
    fig.update_layout(legend={**LEGEND_BELOW, "y": -0.24}, margin={"b": 190})
    return saveHtmlAndPng(fig, path)


def daysSince(t, day):
    """Days since the first point of a time column in model units."""
    return (np.asarray(t) - t[0]) / day
