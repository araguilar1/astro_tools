"""
plotting.py

Plotting Utilities (assumes Plotly)

Functions
---------
makeSphere                  : return coordinates to draw a sphere in 3D
makeCircle                  : return coordinates to draw a circle in 2D
quickPlotTraj               : quickly plot a list of trajectories
addTrajToPlot               : add trajectory data to plot
plotLowThrustControlHistory : plot low-thrust control history
plotPoincareMap             : plot a basic 2-D Poincare Map
savePlotlyFig               : save a plotly figure
saveHtmlAndPng              : save a figure as HTML, plus PNG when kaleido is installed

Shared figure style (used by the examples)
------------------------------------------
PALETTE, TEXT, MUTED, GRID, BODY, EARTH, FONT : categorical palette, ink and surface colors, font
axisIds      : axis reference names of a subplot
equalAxes    : equal data scales on a subplot
styleFigure  : white surface, recessive grid and axes, unframed legend
drawBody     : filled circle at true scale plus a direct label
labelPoint   : marker plus a direct label
lineTrace    : trajectory line with position (and optional time) hover
lagrangePointMarker : x marker plus a direct label for a Lagrange point
withAlpha    : hex color with transparency
circlePoints : points on a circle
arrow        : arrow annotation in data coordinates
brouckeDiagram : Broucke stability diagram background (bifurcation lines, complex-quadruplet parabola, stable region)
porkchopContours : labeled contour lines of a porkchop quantity over departure and arrival dates
writeLinkedHtml  : interactive HTML in which clicking a point of a map trace shows the trace linked to it (e.g. the
                   trajectory of a Poincare map point)
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from ..cr3bp_utils.stm import brouckeLine, brouckeParabola


def makeSphere(x, y, z, r, resolution=20):
    """
    Return the coordinates for plotting a sphere centered at (x,y,z) with radius r

    Parameters
    ----------
    x : float
        sphere center x-coordinate
    y : float
        sphere center y-coordinate
    z : float
        sphere center z-coordinate
    r : float
        sphere radius
    resolution : int
        sphere resolution

    Returns
    -------
    (X,Y,Z) : tuple
        sphere x,y,z coordinates
    """
    u, v = np.mgrid[0 : 2 * np.pi : resolution * 2j, 0 : np.pi : resolution * 1j]
    X = r * np.cos(u) * np.sin(v) + x
    Y = r * np.sin(u) * np.sin(v) + y
    Z = r * np.cos(v) + z
    return (X, Y, Z)


def makeCircle(x, y, r):
    """
    Return coordinates for plotting a circle centered at (x,y) with radius r

    Parameters
    ----------
    x : float
        circle center x-coordinate
    y : float
        circle center y-coordinate
    r : float
        circle radius

    Returns
    -------
    (X,Y) : tuple
        circle x,y coordiantes
    """
    t = np.linspace(0, 2 * np.pi, 1000)
    X = x + r * np.cos(t)
    Y = y + r * np.sin(t)
    return (X, Y)


def quickPlotTraj(
    trajList: list,
    ode=None,
    plot_P1=False,
    plot_P2=True,
    hide_legend=False,
    toScaleP1P2=False,
    p1Rad: float = -1.0,
    p2Rad: float = -1.0,
    plot_lpoints={},
) -> go.Figure:
    """
    Quickly plot a list of trajectories

    Parameters
    ----------
    trajList : list
        trajectory plot list. note: expects a list of np.array
        that ASSET typically returns after integration, solving,
        or optimizing
    ode : asset_asrl.OptimalControl.OdeBase
        ode class to plot celestial bodies or lagrange point locations
    plot_P1 : bool
        flag to indicate whether or not to plot P1
    plot_P2 : bool
        flag to indicate whether or not to plot P2
    hide_legend : bool
        flag to indicate whether or not to
        include the plot legend
    toScaleP1P2 : bool
        flag to plot "to scale" P1 or P2
    p1Rad : float
        P1 radius (non-dim)
    p2Rad : float
        P2 radius (non-dim)
    plot_lpoints : dict
        dict containing Lagrange Points to plot,
        e.g., plot_lpoints={'L2' : True}

    Returns
    -------
    fig : ploty.graph_obects.Figure
        plotly Figure
    """
    fig = go.Figure()

    for i, t in enumerate(trajList):
        t = np.array(t).T
        fig.add_trace(go.Scatter3d(x=t[0], y=t[1], z=t[2], mode="lines", name=f"Traj {i}"))

    if ode is not None and plot_P1:
        try:
            if toScaleP1P2 and p1Rad > 0.0:
                x, y, z = makeSphere(ode.P1[0], 0.0, 0.0, r=p1Rad)
                fig.add_trace(
                    go.Surface(x=x, y=y, z=z, colorscale=[[0, "blue"], [1, "blue"]], showscale=False, name="P1")
                )
            else:
                fig.add_trace(
                    go.Scatter3d(
                        x=[ode.P1[0]], y=[ode.P1[1]], z=[ode.P1[2]], mode="markers", marker=dict(size=10), name="P1"
                    )
                )
        except Exception:
            print("ODE class does not contain P1 location.")

    if ode is not None and plot_P2:
        try:
            if toScaleP1P2 and p2Rad > 0.0:
                x, y, z = makeSphere(ode.P2[0], 0.0, 0.0, r=p2Rad)
                fig.add_trace(
                    go.Surface(x=x, y=y, z=z, colorscale=[[0, "grey"], [1, "grey"]], showscale=False, name="P2")
                )
            else:
                fig.add_trace(
                    go.Scatter3d(
                        x=[ode.P2[0]], y=[ode.P2[1]], z=[ode.P2[2]], mode="markers", marker=dict(size=10), name="P2"
                    )
                )
        except Exception:
            print("ODE class does not contain P2 location or does not have LStar data")

    if ode is not None and any(plot_lpoints.values()):
        try:
            for k, v in plot_lpoints.items():
                if v:
                    lpoint_loc = getattr(ode, k)
                    fig.add_trace(
                        go.Scatter3d(
                            x=[lpoint_loc[0]],
                            y=[lpoint_loc[1]],
                            z=[lpoint_loc[2]],
                            mode="markers",
                            marker=dict(size=7),
                            name=k,
                        )
                    )
        except Exception:
            print("ODE class does not contain Lagrange Point locations.")

    if hide_legend:
        fig.update_layout(showlegend=False)

    fig.update_layout(scene=dict(aspectmode="data"))

    return fig


def addTrajToPlot(trajList: list, fig: go.Figure, width: int = 1, color: str = "blue") -> go.Figure:
    """
    Add trajectory data to plot

    Parameters
    ----------
    traj : list
        list of trajectories to plot
    fig : go.Figure
        fig to add traj data to
    width : int
        trajectory line width
    color : str
        trajectory line color

    Returns
    -------
    fig : go.Figure
        fig to add traj data to
    """

    for i, t in enumerate(trajList):
        t = np.array(t).T
        fig.add_trace(
            go.Scatter3d(x=t[0], y=t[1], z=t[2], mode="lines", line=dict(color=color, width=width), name=f"Traj {i}")
        )

    return fig


def plotLowThrustControlHistory(traj, unorm=False, tuidx=[6, 7, 8, 9]) -> go.Figure:
    """
    Plot low-thrust control history

    Parameters
    ----------
    traj : list of array
        Trajectory control history to plot.
    unorm : bool
        Flag to indicate whether or not to plot the control norm
        (default False).
    tuidx : list
        Time and control variable indexes of state vector, assumes standard
        CR3BP low-thrust problem of ASSET format where time is 0-based index 6
        and control is 7,8,9.

    Returns
    -------
    fig : plotly.graph_objects.Figure
        Figure of plot
    """

    time_idx = tuidx[0]
    ctrl_idx = tuidx[1:]

    fig = go.Figure()

    if unorm:
        u_norm = [np.linalg.norm(t[ctrl_idx]) for t in traj]

    plotter_traj = np.array(traj).T

    if unorm:
        fig.add_trace(
            go.Scattergl(
                x=plotter_traj[time_idx],
                y=u_norm,
                mode="lines",
                line=dict(color="dodgerblue", width=2),
                name=r"$||U||$",
            )
        )
    else:
        fig.add_trace(
            go.Scattergl(
                x=plotter_traj[time_idx],
                y=plotter_traj[ctrl_idx[0]],
                mode="lines",
                line=dict(color="red", width=2),
                name=r"$U_x$",
            )
        )
        fig.add_trace(
            go.Scattergl(
                x=plotter_traj[time_idx],
                y=plotter_traj[ctrl_idx[1]],
                mode="lines",
                line=dict(color="green", width=2),
                name=r"$U_y$",
            )
        )
        fig.add_trace(
            go.Scattergl(
                x=plotter_traj[time_idx],
                y=plotter_traj[ctrl_idx[2]],
                mode="lines",
                line=dict(color="blue", width=2),
                name=r"$U_z$",
            )
        )

    fig.update_layout(
        xaxis=dict(showline=True, mirror=True, linecolor="black", gridcolor="lightgrey"),
        yaxis=dict(showline=True, mirror=True, linecolor="black", gridcolor="lightgrey"),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(0,0,0,0)"),
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="CMU Serif", color="black", size=20),
    )

    return fig


def plotPoincareMap(
    ode,
    crossings: list,
    xIdx: int,
    yIdx: int,
    xRange: list = [],
    yRange: list = [],
    plotTitle="",
    cmapIdx=-1,
    hidelegend=False,
    scale: bool = False,
) -> go.Figure:
    """
    Plot a basic 2-D Poincare Map

    Parameters
    ----------
    ode : ASSET OC.ODEBase
        ODE
    crossings : list of dict
        list containing hyperplane crossing data
    xIdx : int
        index of state variable to plot on x-axis, e.g., 0 = x
    yIdx : int
        index of state variable to plot on y-axis, e.g., 3 = vx
    xRange : list, optional
        x-axis limits of plot
    yRange : list, optional
        y-axis limits of plot
    plotTitle : str, optional
        plot title
    cmapIdx : int, optional
        index of state variable to create color map
    scale : bool, optional
        flag to dimensionalize non-dim values

    Returns
    -------
    fig : go.Figure
        plotly figure of 2-D poincare map
    """

    match xIdx:
        case 0:
            xlabel = "x [nd]"
        case 1:
            xlabel = "y [nd]"
        case 2:
            xlabel = "z [nd]"
        case 3:
            xlabel = "vx [nd]"
        case 4:
            xlabel = "vy [nd]"
        case 5:
            xlabel = "vz [nd]"
        case _:
            raise ValueError("State variable index not valid.")

    match yIdx:
        case 0:
            ylabel = "x [nd]"
        case 1:
            ylabel = "y [nd]"
        case 2:
            ylabel = "z [nd]"
        case 3:
            ylabel = "vx [nd]"
        case 4:
            ylabel = "vy [nd]"
        case 5:
            ylabel = "vz [nd]"
        case _:
            raise ValueError("State variable index not valid.")

    CMAP_ON = False
    if cmapIdx >= 0:
        CMAP_ON = True

        match cmapIdx:
            case 0:
                zlabel = "x [nd]"
            case 1:
                zlabel = "y [nd]"
            case 2:
                zlabel = "z [nd]"
            case 3:
                zlabel = "vx [nd]"
            case 4:
                zlabel = "vy [nd]"
            case 5:
                zlabel = "vz [nd]"
            case _:
                raise ValueError("State variable index not valid.")

    fig = go.Figure()

    if scale:
        xscale = ode.vstar if "v" in xlabel else ode.lstar
        yscale = ode.vstar if "v" in ylabel else ode.lstar
    if scale and CMAP_ON:
        zscale = ode.vstar if "v" in zlabel else ode.lstar

    for crossing_dict in crossings:
        event_x, event_y = [], []
        if CMAP_ON:
            event_z = []

        try:
            data = crossing_dict["data"]
            name = crossing_dict["name"]
            mcolor = crossing_dict["color"]
        except KeyError as e:
            raise e("Crossings dict incorrectly defined.")

        for c in data:
            event_x.append(c[xIdx])
            event_y.append(c[yIdx])
            if CMAP_ON:
                event_z.append(c[cmapIdx])

        if scale:
            event_x *= xscale
            event_y *= yscale
            if CMAP_ON:
                event_z *= zscale

        if CMAP_ON:
            fig.add_trace(
                go.Scattergl(
                    x=event_x,
                    y=event_y,
                    mode="markers",
                    marker=dict(size=3, color=event_z, colorscale=px.colors.sequential.Viridis),
                    name=name,
                )
            )
        else:
            fig.add_trace(
                go.Scattergl(x=event_x, y=event_y, mode="markers", marker=dict(size=3, color=mcolor), name=name)
            )

    fig.update_layout(
        xaxis=dict(showline=True, showgrid=True, mirror=True, linecolor="black", gridcolor="lightgrey", title=xlabel),
        yaxis=dict(
            showline=True,
            showgrid=True,
            mirror=True,
            linecolor="black",
            gridcolor="lightgrey",
            title=ylabel,
            scaleanchor="x",
            scaleratio=1,
        ),
        font=dict(family="CMU Serif", size=15, color="black"),
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(text=plotTitle),
    )

    if xRange:
        fig.update_layout(xaxis=dict(range=[xRange[0], xRange[1]]))

    if yRange:
        fig.update_layout(yaxis=dict(range=[yRange[0], yRange[1]]))

    if hidelegend:
        fig.update_layout(showlegend=False)

    return fig


def savePlotlyFig(fig: go.Figure, path, fmt, scale: float = 1.0) -> None:
    """
    Save a plotly fig

    Parameters
    ----------
    fig : go.Figure
        figure to save
    path : str or Path
        output path
    fmt : str
        output format: 'html' (interactive, plotly.js from CDN), or a static image format such as 'png' or 'svg'
        (static formats need the optional kaleido package)
    scale : float
        resolution multiplier for static image formats (e.g. 2 for sharper PNGs)
    """

    if fmt == "html":
        fig.write_html(path, include_plotlyjs="cdn", auto_open=False)
    else:
        # kaleido is plotly's default image engine; the engine argument was removed in plotly 7
        fig.write_image(path, format=fmt, scale=scale)

    return


def saveHtmlAndPng(fig: go.Figure, path, scale: float = 2.0) -> list:
    """
    Write a figure as interactive HTML (always) and PNG (when the optional kaleido exporter is installed)

    Parameters
    ----------
    fig : go.Figure
        Figure to save
    path : pathlib.Path
        Output path without extension
    scale : float
        PNG resolution multiplier

    Returns
    -------
    written : list of pathlib.Path
        Files written
    """
    path = Path(path)
    written = [path.with_suffix(".html")]
    savePlotlyFig(fig, written[0], "html")
    if importlib.util.find_spec("kaleido") is not None:
        try:
            savePlotlyFig(fig, path.with_suffix(".png"), "png", scale=scale)
            written.append(path.with_suffix(".png"))
        except Exception as err:  # kaleido needs a Chrome install; the HTML output is unaffected
            print(f"PNG export skipped for {path.name}: {err}")
    return written


# ------------------------------------------------------------------ shared figure style
# Categorical palette in fixed order (validated for color vision deficiency and normal-vision separation). Assign
# series in this order and keep an entity's color across figures.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
TEXT, MUTED, GRID, BODY, EARTH = "#0b0b0b", "#52514e", "#e6e6e3", "#9a9893", "#5a8fd6"
FONT = {"family": "Arial, Helvetica, sans-serif", "size": 12, "color": TEXT}


def axisIds(fig: go.Figure, row: int, col: int) -> tuple:
    """Return the Plotly axis reference names (e.g. "x2", "y2") of a cartesian subplot."""
    sp = fig.get_subplot(row, col)
    return sp.xaxis.plotly_name.replace("axis", ""), sp.yaxis.plotly_name.replace("axis", "")


def equalAxes(fig: go.Figure, row: int, col: int) -> None:
    """Use equal data scales on both axes of a subplot."""
    xid, _ = axisIds(fig, row, col)
    fig.update_yaxes(scaleanchor=xid, scaleratio=1, row=row, col=col)


def styleFigure(fig: go.Figure, title: str, width: int, height: int) -> None:
    """Apply the shared look: white surface, recessive grid and axes, legend without a frame."""
    fig.update_layout(
        title={"text": title, "x": 0.5, "font": {"size": 16}},
        template="plotly_white",
        font=FONT,
        width=width,
        height=height,
        margin={"l": 70, "r": 30, "t": 90, "b": 60},
        legend={"bgcolor": "rgba(255,255,255,0.85)", "font": {"size": 11}},
        hoverlabel={"font": {"family": FONT["family"]}},
    )
    axis = {
        "showline": True,
        "linecolor": MUTED,
        "mirror": True,
        "gridcolor": GRID,
        "zeroline": False,
        "ticks": "outside",
        "tickcolor": MUTED,
        "tickfont": {"color": MUTED},
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    fig.update_annotations(font={"family": FONT["family"]})


def drawBody(fig: go.Figure, row: int, col: int, center, radius: float, label: str, color=BODY, label_pos="below"):
    """Draw a filled circle (true scale in data units) plus a direct label ("below", "above", "left", "right")."""
    fig.add_shape(
        type="circle",
        x0=center[0] - radius,
        x1=center[0] + radius,
        y0=center[1] - radius,
        y1=center[1] + radius,
        fillcolor=color,
        line_width=0,
        layer="above",
        row=row,
        col=col,
    )
    if label:
        shifts = {"below": (0, -16), "above": (0, 16), "left": (-34, 0), "right": (34, 0)}
        xs, ys = shifts[label_pos]
        xid, yid = axisIds(fig, row, col)
        fig.add_annotation(
            x=center[0],
            y=center[1],
            xref=xid,
            yref=yid,
            text=label,
            showarrow=False,
            xshift=xs,
            yshift=ys,
            font={"size": 11, "color": TEXT},
        )


def labelPoint(fig: go.Figure, row: int, col: int, xy, text: str, color=TEXT, symbol="circle", position="top right"):
    """Add a marker plus a direct text label."""
    fig.add_trace(
        go.Scatter(
            x=[xy[0]],
            y=[xy[1]],
            mode="markers+text",
            text=[text],
            textposition=position,
            textfont={"size": 11, "color": TEXT},
            marker={"symbol": symbol, "size": 9, "color": color, "line": {"color": "white", "width": 1.2}},
            showlegend=False,
            hovertemplate=f"{text}<br>x = %{{x:.1f}}<br>y = %{{y:.1f}}<extra></extra>",
        ),
        row=row,
        col=col,
    )


def circlePoints(center, radius: float, n: int = 240) -> tuple:
    """Return x, y points on a circle (for outlines that need a legend entry)."""
    th = np.linspace(0.0, 2.0 * np.pi, n)
    return center[0] + radius * np.cos(th), center[1] + radius * np.sin(th)


def arrow(fig: go.Figure, row: int, col: int, tail, head, text: str = "", color=TEXT) -> None:
    """Draw an arrow in data coordinates, optionally labeled at the head."""
    xid, yid = axisIds(fig, row, col)
    fig.add_annotation(
        x=head[0],
        y=head[1],
        ax=tail[0],
        ay=tail[1],
        xref=xid,
        yref=yid,
        axref=xid,
        ayref=yid,
        showarrow=True,
        arrowhead=2,
        arrowsize=1.2,
        arrowwidth=1.4,
        arrowcolor=color,
        text="",
    )
    if text:
        fig.add_annotation(
            x=head[0],
            y=head[1],
            xref=xid,
            yref=yid,
            text=text,
            showarrow=False,
            xshift=12,
            yshift=10,
            font={"size": 11, "color": color},
        )


def lineTrace(
    fig: go.Figure,
    row: int,
    col: int,
    x,
    y,
    name: str,
    color: str,
    t=None,
    width: float = 2.0,
    dash: str = "solid",
    showlegend: bool = True,
    group: str = None,
    units: str = "",
    xy_digits: int = 2,
    t_units: str = "",
    t_digits: int = 2,
) -> None:
    """
    Add a trajectory line whose hover shows its position and, when t is given, its time

    Parameters
    ----------
    fig : go.Figure
        Figure (made with make_subplots when row and col are used)
    row, col : int
        Subplot location
    x, y : array_like
        Plotted coordinates
    name : str
        Legend name (also shown in the hover)
    color : str
        Line color
    t : array_like, optional
        Time of each point, in display units, for the hover
    width, dash : float, str
        Line width and dash style
    showlegend : bool
        Show a legend entry
    group : str, optional
        Legend group (default the name), so repeated traces toggle together
    units : str
        Position units shown after the coordinates, e.g. "[10³ km]"
    xy_digits : int
        Decimal places of the coordinates
    t_units : str
        Time units shown after the time, e.g. "d since TLI"
    t_digits : int
        Decimal places of the time
    """
    hover = f"x = %{{x:.{xy_digits}f}}<br>y = %{{y:.{xy_digits}f}}" + (f" {units}" if units else "")
    if t is not None:
        hover += f"<br>t = %{{customdata:.{t_digits}f}}" + (f" {t_units}" if t_units else "")
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            customdata=None if t is None else np.asarray(t),
            mode="lines",
            name=name,
            legendgroup=group or name,
            showlegend=showlegend,
            line={"color": color, "width": width, "dash": dash},
            hovertemplate=hover + "<extra>%{fullData.name}</extra>",
        ),
        row=row,
        col=col,
    )


def lagrangePointMarker(fig: go.Figure, row: int, col: int, xy, name: str, position: str = "bottom center") -> None:
    """Mark a Lagrange point (or any reference point) with a muted x and a direct label."""
    fig.add_trace(
        go.Scatter(
            x=[xy[0]],
            y=[xy[1]],
            mode="markers+text",
            text=[name],
            textposition=position,
            textfont={"size": 11, "color": TEXT},
            marker={"symbol": "x-thin", "size": 9, "color": MUTED, "line": {"width": 2, "color": MUTED}},
            showlegend=False,
            hovertemplate=f"{name}<extra></extra>",
        ),
        row=row,
        col=col,
    )


def withAlpha(hex_color: str, alpha: float) -> str:
    """Return an "rgba(...)" string of a "#rrggbb" color with transparency alpha."""
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


BROUCKE_LABELS = {1: "λ = 1 (tangent)", 2: "λ = -1 (period doubling)", 3: "period tripling", 4: "period quadrupling"}


def brouckeDiagram(
    fig: go.Figure, row: int, col: int, alpha_range, beta_range, ks=(1, 2, 3, 4), transform=None, showlegend=True
):
    """
    Draw the Broucke stability diagram background into a subplot: the period-k bifurcation lines, the
    complex-quadruplet parabola, and the shaded region where the orbit is linearly stable

    Families are then drawn on top as (alpha, beta) curves from stm.brouckeStability. A family crossing a line has a
    pair of multipliers at exp(2 pi i / k) there (k = 1 is also where the family folds in energy).

    Parameters
    ----------
    fig : go.Figure
        Figure (made with make_subplots)
    row, col : int
        Subplot location
    alpha_range, beta_range : tuple of float
        Window in (alpha, beta); the axes are fixed to it, so families far outside do not rescale the plot
    ks : sequence of int
        Bifurcation lines to draw (1 tangent, 2 period doubling, 3 tripling, 4 quadrupling)
    transform : callable, optional
        Applied to both coordinates before plotting (e.g. np.arcsinh to compress a wide window); the ranges are given
        untransformed, and data drawn on top must use the same transform
    showlegend : bool
        Show the background's legend entries (e.g. only for the first of several diagrams)

    Returns
    -------
    None
    """
    f = (lambda v: v) if transform is None else transform
    # dense near zero too, so the lines stay smooth on a compressed (e.g. asinh) scale
    span = max(abs(alpha_range[0]), abs(alpha_range[1]))
    near = np.geomspace(1.0e-3, span, 2000)
    a = np.unique(np.r_[np.linspace(alpha_range[0], alpha_range[1], 2000), near, -near, 0.0])
    a = a[(a >= alpha_range[0]) & (a <= alpha_range[1])]
    styles = {1: "solid", 2: "longdash", 3: "dash", 4: "dot"}

    def inside(b):
        return np.where((b >= beta_range[0]) & (b <= beta_range[1]), b, np.nan)

    # stable region: both pairs real in (-2, 2), between the k = 1 and k = 2 lines and below the parabola
    a_s = np.linspace(max(-4.0, alpha_range[0]), min(4.0, alpha_range[1]), 400)
    low = np.maximum(brouckeLine(a_s, 1), brouckeLine(a_s, 2))
    high = brouckeParabola(a_s)
    fig.add_trace(
        go.Scatter(
            x=f(np.r_[a_s, a_s[::-1]]), y=f(np.r_[low, high[::-1]]), fill="toself", mode="lines",
            line={"width": 0}, fillcolor=withAlpha(MUTED, 0.14), name="linearly stable", hoverinfo="skip",
            showlegend=showlegend, legendgroup="broucke stable",
        ),
        row=row, col=col,
    )  # fmt: skip
    fig.add_trace(
        go.Scatter(
            x=f(a), y=f(inside(brouckeParabola(a))), mode="lines", name="complex quadruplet boundary",
            line={"color": MUTED, "width": 1.5, "dash": "dashdot"}, hoverinfo="skip", showlegend=showlegend,
            legendgroup="broucke parabola",
        ),
        row=row, col=col,
    )  # fmt: skip
    for k in ks:
        fig.add_trace(
            go.Scatter(
                x=f(a), y=f(inside(brouckeLine(a, k))), mode="lines", name=BROUCKE_LABELS.get(k, f"period {k}"),
                line={"color": TEXT if k <= 2 else MUTED, "width": 1.5 if k <= 2 else 1.2,
                      "dash": styles.get(k, "dot")},
                hoverinfo="skip", showlegend=showlegend, legendgroup=f"broucke {k}",
            ),
            row=row, col=col,
        )  # fmt: skip
    fig.update_xaxes(range=[f(alpha_range[0]), f(alpha_range[1])], title_text="α", row=row, col=col)
    fig.update_yaxes(range=[f(beta_range[0]), f(beta_range[1])], title_text="β", row=row, col=col)


# single-hue sequential ramp (dark for low values, the usual region of interest of a porkchop)
PORKCHOP_RAMP = [[0.0, "#0d3b78"], [1.0, "#8db8ec"]]


def porkchopContours(
    fig: go.Figure,
    row: int,
    col: int,
    x,
    y,
    z,
    levels,
    name: str,
    colorscale=None,
    color: str = None,
    dash: str = "solid",
    width: float = 1.2,
    label_format: str = ".0f",
    hover_units: str = "",
    showlegend: bool = True,
):
    """
    Draw labeled contour lines of a porkchop quantity (e.g. launch C3, arrival v-infinity, or time of flight)

    Parameters
    ----------
    fig : go.Figure
        Figure (made with make_subplots)
    row, col : int
        Subplot location
    x, y : array_like
        Departure and arrival coordinates (e.g. ISO date strings for date axes), lengths n_d and n_a
    z : array_like, shape (n_d, n_a)
        Quantity on the grid (NaN where undefined; clip it beforehand to hide a region such as the 180 deg ridge)
    levels : tuple of float
        (start, end, step) of the contour levels
    name : str
        Legend name
    colorscale : list, optional
        Colorscale of the lines (default PORKCHOP_RAMP); ignored when color is given
    color : str, optional
        One color for every line (e.g. MUTED for time-of-flight lines)
    dash : str
        Line dash
    width : float
        Line width
    label_format : str
        d3 format of the line labels
    hover_units : str
        Units shown in the hover
    showlegend : bool
        Show a legend entry

    Returns
    -------
    None
    """
    scale = [[0.0, color], [1.0, color]] if color is not None else (colorscale or PORKCHOP_RAMP)
    start, end, step = levels
    fig.add_trace(
        go.Contour(
            x=x, y=y, z=np.asarray(z, dtype=float).T, name=name, showlegend=showlegend, showscale=False,
            colorscale=scale, line={"width": width, "dash": dash}, connectgaps=False,
            contours={"coloring": "lines", "start": start, "end": end, "size": step, "showlabels": True,
                      "labelfont": {"size": 10, "color": MUTED if color is None else color},
                      "labelformat": label_format},
            hovertemplate=f"departure %{{x}}<br>arrival %{{y}}<br>{name} %{{z:{label_format}}} {hover_units}"
            "<extra></extra>",
        ),
        row=row, col=col,
    )  # fmt: skip


def writeLinkedHtml(fig: go.Figure, path, links: dict, initial=None) -> Path:
    """
    Write a figure as interactive HTML in which clicking a point of a map trace shows the trace linked to that point

    The linked traces (e.g. the trajectory behind each point of a Poincare or periapsis map) should be added hidden
    (visible=False); a click on a point hides the previously shown one and shows the point's own. Points linked to
    None show nothing. Hover and the legend work as usual.

    Parameters
    ----------
    fig : go.Figure
        Figure holding the map traces and the linked traces
    path : str or Path
        Output path (".html")
    links : dict
        Map trace index -> list with one entry per point of that trace: the index of the linked trace, or None
    initial : int, optional
        Linked trace shown when the page opens

    Returns
    -------
    path : pathlib.Path
    """
    path = Path(path)
    if initial is not None:
        fig.data[initial].visible = True
    table = {int(k): [None if v is None else int(v) for v in vals] for k, vals in links.items()}
    linked = sorted({v for vals in table.values() for v in vals if v is not None})
    script = "\n".join(
        [
            "var gd = document.getElementById('{plot_id}');",
            f"var links = {json.dumps(table)};",
            f"var linked = {json.dumps(linked)};",
            f"var shown = {json.dumps(initial)};",
            "gd.on('plotly_click', function (ev) {",
            "  var p = ev.points[0];",
            "  var row = links[p.curveNumber];",
            "  if (!row) { return; }",
            "  var target = row[p.pointNumber];",
            "  if (target === null || target === undefined || target === shown) { return; }",
            "  var vis = linked.map(function (i) { return i === target; });",
            "  Plotly.restyle(gd, {visible: vis}, linked);",
            "  shown = target;",
            "});",
        ]
    )
    fig.write_html(path, include_plotlyjs="cdn", auto_open=False, post_script=script)
    return path
