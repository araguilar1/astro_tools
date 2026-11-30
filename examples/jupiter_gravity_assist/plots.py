"""
plots.py

Figures for the Earth-Mars-Earth-Jupiter gravity-assist example (Plotly), written as interactive HTML and, when the
optional kaleido exporter is installed, PNG.

Each fidelity level keeps one categorical color in every figure (the package palette, in fixed order): analytic
patched conics, DE440 patched conics, and the full ephemeris model; Europa Clipper's dates and the direct transfer have
their own. Every figure has a legend, key points are labeled directly, and hovering shows values with units.

Functions
---------
figurePorkchops  : porkchops of the Earth-Mars leg, the Earth-Jupiter leg after the Earth flyby, and a direct transfer
figureTrajectory : the heliocentric trajectory (ecliptic J2000) of every level, with the planets' orbits
figureFlybys     : the Mars and Earth flybys and the Jupiter arrival in the full ephemeris model (body-centered)
figureBudget     : delta-V by maneuver for every level, the direct transfer, and Clipper's published JOI
figureTrajectory3d : the full ephemeris trajectory in 3D (ecliptic J2000), with the planets' orbits and encounters
"""

import numpy as np
import plotly.graph_objects as go
from mission import AU, R_EARTH, R_JUPITER, R_MARS
from plotly.subplots import make_subplots

from astro_tools.interplanetary import OBLIQUITY_J2000
from astro_tools.utils.plotting import (
    BODY,
    EARTH,
    MUTED,
    PALETTE,
    TEXT,
    drawBody,
    equalAxes,
    labelPoint,
    lineTrace,
    porkchopContours,
    saveHtmlAndPng,
    styleFigure,
)

COLORS = {
    "analytic": PALETTE[0],
    "de440": PALETTE[1],
    "ephemeris": PALETTE[2],
    "clipper": PALETTE[3],
    "direct": PALETTE[4],
}
PLANET_COLORS = {"EARTH": EARTH, "MARS BARYCENTER": "#c1440e", "JUPITER BARYCENTER": "#b08d57"}
LEGEND_BELOW = {"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.14, "yanchor": "top"}
_C, _S = np.cos(OBLIQUITY_J2000), np.sin(OBLIQUITY_J2000)
TO_ECLIPTIC = np.array([[1.0, 0.0, 0.0], [0.0, _C, _S], [0.0, -_S, _C]])


def ecliptic(r):
    """Equatorial J2000 positions (n, 3) to ecliptic J2000."""
    return np.asarray(r, dtype=float) @ TO_ECLIPTIC.T


def figurePorkchops(panels, path):
    """
    Porkchop plots: contour lines of a quantity over departure and arrival dates, with time-of-flight lines and markers

    Parameters
    ----------
    panels : list of dict
        One per panel: "title", "x" and "y" (ISO dates of the grid), "z" (n_d, n_a) the plotted quantity, "levels"
        (start, end, step), "name" and "units" of the quantity, "tof" (n_d, n_a) days, "tof_levels", and "marks" (list
        of (label, x date, y date, color, symbol))
    path : pathlib.Path
        Output path without extension

    Returns
    -------
    list of pathlib.Path
    """
    fig = make_subplots(rows=1, cols=len(panels), subplot_titles=[p["title"] for p in panels], horizontal_spacing=0.07)
    seen = set()
    for j, p in enumerate(panels, start=1):
        porkchopContours(
            fig,
            1,
            j,
            p["x"],
            p["y"],
            p["z"],
            p["levels"],
            p["name"],
            hover_units=p["units"],
            label_format=p.get("format", ".0f"),
            showlegend=p["name"] not in seen,
        )
        seen.add(p["name"])
        porkchopContours(
            fig,
            1,
            j,
            p["x"],
            p["y"],
            p["tof"],
            p["tof_levels"],
            "time of flight",
            color=MUTED,
            dash="dot",
            width=1.0,
            hover_units="d",
            showlegend="tof" not in seen,
        )
        seen.add("tof")
        for label, x, y, color, symbol in p["marks"]:
            fig.add_trace(
                go.Scatter(
                    x=[x],
                    y=[y],
                    mode="markers",
                    name=label,
                    legendgroup=label,
                    showlegend=label not in seen,
                    marker={"size": 12, "color": color, "symbol": symbol, "line": {"width": 1.5, "color": "white"}},
                    hovertemplate=f"{label}<br>departure %{{x}}<br>arrival %{{y}}<extra></extra>",
                ),
                row=1,
                col=j,
            )
            seen.add(label)
        fig.update_xaxes(title_text="Departure date", row=1, col=j)
        fig.update_yaxes(title_text="Arrival date", row=1, col=j)
    styleFigure(
        fig, "Porkchop plots (DE440): launch C3 and the v-infinity the Earth flyby must deliver", 520 * len(panels), 640
    )
    fig.update_layout(legend=LEGEND_BELOW, margin={"b": 150})
    return saveHtmlAndPng(fig, path)


def figureTrajectory(levels, planets, encounters, path):
    """
    Draw the heliocentric trajectory of every level in the ecliptic J2000 plane, with the planets' orbits

    Parameters
    ----------
    levels : list of dict
        One per level: "label", "color", "dash", "r" (heliocentric equatorial J2000 positions, m), "t" (days since
        launch)
    planets : dict
        Body name -> heliocentric positions over the mission (m), for the orbit lines
    encounters : list of (label, position (m), color)
        Encounter markers (from the full ephemeris level)
    path : pathlib.Path
        Output path without extension

    Returns
    -------
    list of pathlib.Path
    """
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.62, 0.38],
        horizontal_spacing=0.08,
        subplot_titles=("Heliocentric trajectory, ecliptic J2000", "Distance from the Sun"),
    )
    hover = {"units": "[AU]", "xy_digits": 3, "t_units": "d since launch", "t_digits": 1}
    names = {"EARTH": "Earth", "MARS BARYCENTER": "Mars", "JUPITER BARYCENTER": "Jupiter"}
    for name, r in planets.items():
        e = ecliptic(r) / AU
        lineTrace(
            fig, 1, 1, e[:, 0], e[:, 1], f"{names[name]}'s orbit", PLANET_COLORS[name], width=1.0, dash="dot", **hover
        )
    fig.add_trace(
        go.Scatter(
            x=[0.0],
            y=[0.0],
            mode="markers",
            marker={"size": 12, "color": "#f2b705"},
            name="Sun",
            showlegend=False,
            hovertemplate="Sun<extra></extra>",
        ),
        row=1,
        col=1,
    )
    for lv in levels:
        e = ecliptic(lv["r"]) / AU
        lineTrace(
            fig,
            1,
            1,
            e[:, 0],
            e[:, 1],
            lv["label"],
            lv["color"],
            t=lv["t"],
            width=lv.get("width", 2.0),
            dash=lv.get("dash", "solid"),
            group=lv["label"],
            **hover,
        )
        fig.add_trace(
            go.Scatter(
                x=lv["t"],
                y=np.linalg.norm(lv["r"], axis=1) / AU,
                mode="lines",
                name=lv["label"],
                legendgroup=lv["label"],
                showlegend=False,
                line={"color": lv["color"], "width": lv.get("width", 2.0), "dash": lv.get("dash", "solid")},
                hovertemplate="t = %{x:.1f} d<br>r = %{y:.3f} AU<extra>%{fullData.name}</extra>",
            ),
            row=1,
            col=2,
        )
    for (label, r, color), pos in zip(encounters, ("bottom right", "top left", "top right", "top right"), strict=True):
        e = ecliptic(np.atleast_2d(r))[0] / AU
        labelPoint(fig, 1, 1, e[0:2], label, color=color, position=pos)
    equalAxes(fig, 1, 1)
    styleFigure(fig, "Earth-Mars-Earth-Jupiter gravity-assist trajectory", 1500, 760)
    fig.update_xaxes(title_text="x [AU]", row=1, col=1)
    fig.update_yaxes(title_text="y [AU]", row=1, col=1)
    fig.update_xaxes(title_text="Time since launch [days]", row=1, col=2)
    fig.update_yaxes(title_text="Distance from the Sun [AU]", row=1, col=2)
    fig.update_layout(legend=LEGEND_BELOW, margin={"b": 140})
    return saveHtmlAndPng(fig, path)


def figureFlybys(flybys, path):
    """
    Draw the flybys and the arrival of the full ephemeris trajectory, body-centered, in the plane of each hyperbola

    Parameters
    ----------
    flybys : list of dict
        One per encounter: "title", "body" (name), "r" (body-relative positions, m, time ordered), "t" (hours from
        periapsis), "rp" (periapsis position, m), "h" (orbit normal), "radius" (body radius, m), "scale" (m per plot
        unit), "units" (axis label units), "half_width" (plot half width, plot units)
    path : pathlib.Path
        Output path without extension

    Returns
    -------
    list of pathlib.Path
    """
    fig = make_subplots(rows=1, cols=len(flybys), subplot_titles=[f["title"] for f in flybys], horizontal_spacing=0.06)
    radii = {"EARTH": R_EARTH, "MARS BARYCENTER": R_MARS, "JUPITER BARYCENTER": R_JUPITER}
    for j, f in enumerate(flybys, start=1):
        # in-plane axes: x toward periapsis, y along the periapsis velocity (h x r)
        ex = f["rp"] / np.linalg.norm(f["rp"])
        ez = f["h"] / np.linalg.norm(f["h"])
        ey = np.cross(ez, ex)
        xy = np.column_stack([f["r"] @ ex, f["r"] @ ey]) / f["scale"]
        lineTrace(
            fig,
            1,
            j,
            xy[:, 0],
            xy[:, 1],
            "Full ephemeris trajectory",
            COLORS["ephemeris"],
            t=f["t"],
            showlegend=j == 1,
            group="traj",
            units=f"[{f['units']}]",
            xy_digits=1,
            t_units="h from periapsis",
            t_digits=2,
        )
        drawBody(
            fig,
            1,
            j,
            (0.0, 0.0),
            radii[f["body"]] / f["scale"],
            f["body_label"],
            color=PLANET_COLORS.get(f["body"], BODY),
        )
        alt = (np.linalg.norm(f["rp"]) - radii[f["body"]]) / 1.0e3
        labelPoint(
            fig,
            1,
            j,
            (np.linalg.norm(f["rp"]) / f["scale"], 0.0),
            f.get("label", f"periapsis, {alt:,.0f} km altitude"),
            color=TEXT,
            position="middle right",
        )
        w = f["half_width"]
        fig.update_xaxes(range=[-w, w], title_text=f"toward periapsis [{f['units']}]", row=1, col=j)
        fig.update_yaxes(range=[-w, w], title_text=f"along the periapsis velocity [{f['units']}]", row=1, col=j)
        equalAxes(fig, 1, j)
    styleFigure(fig, "Encounters in the full ephemeris model, in the plane of each hyperbola", 1550, 600)
    fig.update_layout(legend=LEGEND_BELOW, margin={"b": 120})
    return saveHtmlAndPng(fig, path)


def figureBudget(rows, clipper_joi, path):
    """
    Delta-V by maneuver for every level (stacked bars) and the direct transfer, with Clipper's published JOI

    Parameters
    ----------
    rows : list of dict
        One per bar: "label", "dv" (dict with "departure", "mars", "earth", "joi" in m/s; |burns|)
    clipper_joi : float
        Clipper's published deterministic JOI (m/s), drawn as a reference line on the JOI segment's scale
    path : pathlib.Path
        Output path without extension

    Returns
    -------
    list of pathlib.Path
    """
    parts = [
        ("departure", "Departure burn (185 km parking orbit)", PALETTE[0]),
        ("mars", "Mars flyby burn", PALETTE[1]),
        ("earth", "Earth flyby burn", PALETTE[2]),
        ("joi", "Jupiter orbit insertion", PALETTE[3]),
    ]
    fig = go.Figure()
    labels = [r["label"] for r in rows]
    for key, name, color in parts:
        vals = [abs(r["dv"].get(key, 0.0)) for r in rows]
        fig.add_trace(
            go.Bar(
                x=labels,
                y=vals,
                name=name,
                marker={"color": color, "line": {"width": 2, "color": "white"}},
                hovertemplate=f"{name}<br>%{{y:,.1f}} m/s<extra>%{{x}}</extra>",
            )
        )
    totals = [sum(abs(r["dv"].get(k, 0.0)) for k, _, _ in parts) for r in rows]
    for x, t in zip(labels, totals, strict=True):
        fig.add_annotation(x=x, y=t, text=f"{t:,.0f} m/s", showarrow=False, yshift=12, font={"size": 12, "color": TEXT})
    styleFigure(
        fig,
        f"Delta-V by maneuver (impulsive); Clipper's published JOI is {clipper_joi:,.0f} m/s (finite burn, "
        "after a Ganymede flyby)",
        1100,
        620,
    )
    fig.update_layout(barmode="stack", legend=LEGEND_BELOW, margin={"b": 150}, bargap=0.35)
    fig.update_yaxes(title_text="Delta-V [m/s]")
    return saveHtmlAndPng(fig, path)


def figureTrajectory3d(r, t, planets, encounters, path):
    """
    Draw the full ephemeris trajectory in 3D (heliocentric ecliptic J2000), with the planets' orbits and encounters

    The axes keep true proportions, so the trajectory's small excursions from the ecliptic look as small as they are.
    Every line is solid (Plotly restarts a 3D dash pattern on every segment, which breaks densely sampled lines).

    Parameters
    ----------
    r : np.ndarray
        Heliocentric equatorial J2000 positions of the trajectory (m), time ordered
    t : np.ndarray
        Days since launch at each position
    planets : dict
        Body name -> heliocentric positions over the mission (m), for the orbit lines
    encounters : list of (label, position (m), color)
        Encounter markers
    path : pathlib.Path
        Output path without extension

    Returns
    -------
    list of pathlib.Path
    """
    names = {"EARTH": "Earth", "MARS BARYCENTER": "Mars", "JUPITER BARYCENTER": "Jupiter"}
    hover = "x = %{x:.3f}<br>y = %{y:.3f}<br>z = %{z:.4f} [AU]<extra>%{fullData.name}</extra>"
    fig = go.Figure()
    for name, rp in planets.items():
        e = ecliptic(rp) / AU
        fig.add_trace(go.Scatter3d(x=e[:, 0], y=e[:, 1], z=e[:, 2], mode="lines", name=f"{names[name]}'s orbit",
                                   line={"color": PLANET_COLORS[name], "width": 2}, hovertemplate=hover))  # fmt: skip
    e = ecliptic(r) / AU
    fig.add_trace(go.Scatter3d(x=e[:, 0], y=e[:, 1], z=e[:, 2], mode="lines", name="Full ephemeris trajectory",
                               line={"color": COLORS["ephemeris"], "width": 5}, customdata=t,
                               hovertemplate="t = %{customdata:.1f} d since launch<br>" + hover))  # fmt: skip
    fig.add_trace(go.Scatter3d(x=[0.0], y=[0.0], z=[0.0], mode="markers+text", text=["Sun"],
                               textposition="bottom center", marker={"size": 7, "color": "#f2b705"}, showlegend=False,
                               hovertemplate="Sun<extra></extra>"))  # fmt: skip
    places = ("bottom right", "top left", "top right", "top center")  # departure, Mars, Earth flyby, arrival
    for (label, pos, color), place in zip(encounters, places, strict=True):
        p = ecliptic(np.atleast_2d(pos))[0] / AU
        fig.add_trace(go.Scatter3d(x=[p[0]], y=[p[1]], z=[p[2]], mode="markers+text", text=[label],
                                   textposition=place, marker={"size": 5, "color": color},
                                   textfont={"size": 11, "color": TEXT}, showlegend=False,
                                   hovertemplate=f"{label}<extra></extra>"))  # fmt: skip
    # equal scales on all axes (true proportions), framed around the whole trajectory and the planets' orbits
    pts = np.vstack([ecliptic(r), *(ecliptic(v) for v in planets.values())]) / AU
    half = 1.05 * float(np.max(np.abs(pts[:, 0:2])))
    half_z = max(0.3 * half, 1.2 * float(np.max(np.abs(pts[:, 2]))))
    axis = {"backgroundcolor": "white", "gridcolor": "#e6e6e3", "showbackground": True, "zerolinecolor": "#e6e6e3"}
    fig.update_scenes(
        xaxis={**axis, "title": "x [AU]", "range": [-half, half]},
        yaxis={**axis, "title": "y [AU]", "range": [-half, half]},
        zaxis={**axis, "title": "z [AU]", "range": [-half_z, half_z]},
        aspectmode="manual",
        aspectratio={"x": 1.0, "y": 1.0, "z": half_z / half},
        camera={"eye": {"x": 0.58, "y": -0.86, "z": 0.48}},
    )
    styleFigure(fig, "Full ephemeris trajectory, heliocentric ecliptic J2000 (true proportions)", 1200, 800)
    fig.update_layout(legend=LEGEND_BELOW, margin={"b": 90})
    return saveHtmlAndPng(fig, path)
