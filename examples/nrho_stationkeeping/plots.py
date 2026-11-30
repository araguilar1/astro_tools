"""
plots.py

Figures for the NRHO station-keeping example (Plotly), written as interactive HTML and, when the optional kaleido
exporter is installed, PNG.

One categorical color per entity in every figure (the package palette, in fixed order): the CR3BP orbit, the ephemeris
baseline, the navigation + execution scenario, the headline scenario (with desaturations), and uncontrolled flights.

Functions
---------
figureOrbit           : the CR3BP 9:2 NRHO and the ephemeris baseline in the Moon-centered Earth-Moon rotating frame
figureBaseline        : perilune and apolune radius of every baseline revolution against the published Gateway ranges
figureStationkeeping  : cumulative delta-V, maneuver sizes, perilune passage time drift, and deviation at perilune
"""

import numpy as np
import plotly.graph_objects as go
from mission import (
    DV_MIN,
    GATEWAY_RA_KM,
    GATEWAY_RP_KM,
    HEADLINE,
    LD,
    PUBLISHED_ANNUAL_DV,
    R_MOON,
)
from plotly.subplots import make_subplots

from astro_tools.utils.plotting import (
    BODY,
    MUTED,
    PALETTE,
    TEXT,
    drawBody,
    equalAxes,
    labelPoint,
    lineTrace,
    saveHtmlAndPng,
    styleFigure,
    withAlpha,
)

COLORS = {
    "cr3bp": PALETTE[0],
    "baseline": PALETTE[1],
    "navigation + execution": PALETTE[2],
    HEADLINE: PALETTE[3],
    "uncontrolled": PALETTE[4],
}
KKM = 1.0e-6  # m -> 10^3 km
HOVER_KKM = {"units": "[10³ km]", "xy_digits": 1, "t_units": "d", "t_digits": 2}
LEGEND_BELOW = {"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.14, "yanchor": "top"}
MOON_CR3BP_X = None  # set from the orbit (1 - mu) in figureOrbit


def figureOrbit(orbit, mu, baseline_rot, baseline_t):
    """
    Plot the CR3BP 9:2 NRHO and the ephemeris baseline, Moon-centered, in the Earth-Moon rotating axes (x-z, y-z)

    Parameters
    ----------
    orbit : dict
        Output of baseline.solveCr3bp
    mu : float
        Earth-Moon CR3BP mass ratio
    baseline_rot : np.ndarray, shape (n, 3)
        Baseline positions relative to the Moon in the instantaneous Earth-Moon axes (m)
    baseline_t : np.ndarray, shape (n,)
        Days since the baseline epoch
    """
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("x-z view (Earth to the left)", "y-z view"),
        horizontal_spacing=0.1,
    )
    cr = (orbit["traj"][:, 0:3] - np.array([1.0 - mu, 0.0, 0.0])) * LD
    t_cr = orbit["traj"][:, 6] * orbit["period_days"] / orbit["period"]
    for col, (i, j, xl, yl) in enumerate(((0, 2, "x", "z"), (1, 2, "y", "z")), start=1):
        lineTrace(
            fig, 1, col, baseline_rot[:, i] * KKM, baseline_rot[:, j] * KKM, "ephemeris baseline (70 revolutions)",
            COLORS["baseline"], t=baseline_t, width=1.0, showlegend=col == 1, **HOVER_KKM,
        )  # fmt: skip
        lineTrace(
            fig, 1, col, cr[:, i] * KKM, cr[:, j] * KKM, "CR3BP 9:2 NRHO", COLORS["cr3bp"], t=t_cr, width=2.5,
            showlegend=col == 1, **HOVER_KKM,
        )  # fmt: skip
        drawBody(fig, 1, col, (0.0, 0.0), R_MOON * KKM, "Moon", BODY, label_pos="right")
        fig.update_xaxes(title_text=f"{xl} [10³ km]", row=1, col=col)
        fig.update_yaxes(title_text=f"{yl} [10³ km]", row=1, col=col)
        equalAxes(fig, 1, col)
    ia = int(np.argmin(cr[:, 2]))
    labelPoint(fig, 1, 1, (cr[ia, 0] * KKM, cr[ia, 2] * KKM), "apolune", COLORS["cr3bp"], position="middle right")
    title = "9:2 L2 southern NRHO: CR3BP and the DE440 ephemeris baseline (Moon-centered, Earth-Moon rotating)"
    styleFigure(fig, title, 1200, 640)
    fig.update_layout(legend=LEGEND_BELOW, margin={"b": 120})
    return fig


def figureBaseline(orbit, reference):
    """
    Perilune and apolune radius of each baseline revolution, with the CR3BP values and the published Gateway ranges

    Parameters
    ----------
    orbit : dict
        Output of baseline.solveCr3bp
    reference : dict
        Output of baseline.apses
    """
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Perilune radius", "Apolune radius"), horizontal_spacing=0.1)
    panels = (
        (reference["rp"], orbit["rp"], GATEWAY_RP_KM, 0),
        (reference["ra"], orbit["ra"], GATEWAY_RA_KM, 1),
    )
    for col, (radii, cr3bp, band, first) in enumerate(panels, start=1):
        rev = np.arange(len(radii)) + first
        fig.add_trace(
            go.Scatter(
                x=[rev[0], rev[-1]], y=[cr3bp / 1e3] * 2, mode="lines", name="CR3BP 9:2", legendgroup="cr3bp",
                showlegend=col == 1, line={"color": COLORS["cr3bp"], "width": 2, "dash": "dash"},
                hovertemplate="CR3BP: %{y:.0f} km<extra></extra>",
            ),
            row=1, col=col,
        )  # fmt: skip
        fig.add_trace(
            go.Scatter(
                x=rev, y=radii / 1e3, mode="lines+markers", name="ephemeris baseline", legendgroup="baseline",
                showlegend=col == 1, line={"color": COLORS["baseline"], "width": 2},
                marker={"size": 8, "color": COLORS["baseline"], "line": {"color": "white", "width": 1}},
                hovertemplate="revolution %{x}<br>%{y:.0f} km<extra></extra>",
            ),
            row=1, col=col,
        )  # fmt: skip
        # after the traces: add_hrect skips subplots that have no traces yet
        fig.add_hrect(y0=band[0], y1=band[1], fillcolor=withAlpha(MUTED, 0.12), line_width=0, layer="below",
                      row=1, col=col)  # fmt: skip
        fig.add_annotation(
            x=rev[-1], y=band[1], text="Gateway baseline range (Davis et al. 2020)", showarrow=False, xanchor="right",
            yanchor="bottom", font={"size": 11, "color": MUTED}, row=1, col=col,
        )  # fmt: skip
        fig.update_xaxes(title_text="revolution", row=1, col=col)
        fig.update_yaxes(title_text="radius [km]", row=1, col=col)
    styleFigure(fig, "Ephemeris baseline geometry, revolution by revolution", 1200, 520)
    fig.update_layout(legend=LEGEND_BELOW, margin={"b": 120})
    return fig


def figureStationkeeping(results, uncontrolled_t, uncontrolled_dr):
    """
    Station-keeping Monte Carlo results

    Parameters
    ----------
    results : dict
        Scenario name -> output of orbit_maintenance.simulate
    uncontrolled_t : np.ndarray
        Days since the first maneuver opportunity of each reference perilune of the uncontrolled flights
    uncontrolled_dr : np.ndarray, shape (k, n)
        Position deviation (m) of uncontrolled flights at those perilunes (nan after leaving the orbit)
    """
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Cumulative orbit maintenance delta-V",
            f"Targeted maneuver size (waived below {DV_MIN * 100:.0f} cm/s)",
            "Perilune passage time drift from the baseline",
            "Position deviation from the baseline at perilune",
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.09,
    )
    head = results[HEADLINE]
    t = head["t"]
    days = np.r_[t, head["duration_days"]]

    # (a) cumulative delta-V: every headline trial, the mean of each scenario, and the published annual rate
    for k, dv in enumerate(head["dv"]):
        fig.add_trace(
            go.Scatter(
                x=days, y=np.r_[0.0, np.cumsum(dv)], mode="lines", name="headline trials", legendgroup="trials",
                showlegend=k == 0, line={"color": withAlpha(COLORS[HEADLINE], 0.25), "width": 1},
                hovertemplate="trial " + str(k) + "<br>%{x:.0f} d: %{y:.2f} m/s<extra></extra>",
            ),
            row=1, col=1,
        )  # fmt: skip
    for name, res in results.items():
        if name not in COLORS:
            continue
        mean = np.r_[0.0, np.cumsum(np.mean(res["dv"], axis=0))]
        fig.add_trace(
            go.Scatter(
                x=days, y=mean, mode="lines", name=f"mean: {name}", line={"color": COLORS[name], "width": 3},
                hovertemplate=f"mean, {name}<br>" + "%{x:.0f} d: %{y:.2f} m/s<extra></extra>",
            ),
            row=1, col=1,
        )  # fmt: skip
    fig.add_trace(
        go.Scatter(
            x=[0.0, days[-1]], y=[0.0, PUBLISHED_ANNUAL_DV * days[-1] / 365.25], mode="lines",
            name=f"Davis et al. 2020 mean ({PUBLISHED_ANNUAL_DV} m/s per year)", line={"color": TEXT, "width": 1.5,
                                                                                          "dash": "dash"},
            hovertemplate="published mean rate<extra></extra>",
        ),
        row=1, col=1,
    )  # fmt: skip
    fig.update_xaxes(title_text="days since the first maneuver opportunity", row=1, col=1)
    fig.update_yaxes(title_text="delta-V [m/s]", row=1, col=1)

    # (b) targeted maneuver sizes, executed and waived
    opp = np.tile(np.arange(1, head["dv_cmd"].shape[1] + 1), (head["dv_cmd"].shape[0], 1))
    for executed, label, color in ((True, "executed", COLORS[HEADLINE]), (False, "waived", MUTED)):
        m = head["executed"] == executed
        fig.add_trace(
            go.Scatter(
                x=opp[m], y=head["dv_cmd"][m] * 100.0, mode="markers", name=f"maneuvers {label}",
                marker={"size": 8 if executed else 6, "color": color if executed else "white",
                        "line": {"color": color, "width": 1.2}, "opacity": 0.8},
                hovertemplate="apolune %{x}<br>%{y:.2f} cm/s<extra>" + label + "</extra>",
            ),
            row=1, col=2,
        )  # fmt: skip
    fig.add_hline(y=DV_MIN * 100.0, line={"color": TEXT, "width": 1, "dash": "dot"}, row=1, col=2)
    fig.update_xaxes(title_text="maneuver opportunity (apolune)", row=1, col=2)
    fig.update_yaxes(title_text="targeted delta-V [cm/s]", row=1, col=2)

    # (c) perilune passage time drift
    for k, drift in enumerate(head["tp_drift"]):
        fig.add_trace(
            go.Scatter(
                x=t, y=drift * 60.0, mode="lines", legendgroup="trials", showlegend=False,
                line={"color": withAlpha(COLORS[HEADLINE], 0.35), "width": 1},
                hovertemplate="trial " + str(k) + "<br>%{x:.0f} d: %{y:.1f} min<extra></extra>",
            ),
            row=2, col=1,
        )  # fmt: skip
    fig.update_xaxes(title_text="days since the first maneuver opportunity", row=2, col=1)
    fig.update_yaxes(title_text="perilune time minus baseline [min]", row=2, col=1)

    # (d) deviation at perilune: controlled trials against uncontrolled flights from the same initial errors
    for k, dr in enumerate(head["dr_peri"]):
        fig.add_trace(
            go.Scatter(
                x=t, y=dr / 1e3, mode="lines", legendgroup="trials", showlegend=False,
                line={"color": withAlpha(COLORS[HEADLINE], 0.35), "width": 1},
                hovertemplate="trial " + str(k) + "<br>%{x:.0f} d: %{y:.1f} km<extra></extra>",
            ),
            row=2, col=2,
        )  # fmt: skip
    keep = uncontrolled_t <= days[-1]
    for k, dr in enumerate(uncontrolled_dr):
        fig.add_trace(
            go.Scatter(
                x=uncontrolled_t[keep], y=dr[keep] / 1e3, mode="lines", name="no maintenance (same initial errors)",
                legendgroup="uncontrolled", showlegend=k == 0, line={"color": COLORS["uncontrolled"], "width": 1.5},
                hovertemplate="uncontrolled<br>%{x:.0f} d: %{y:.1f} km<extra></extra>",
            ),
            row=2, col=2,
        )  # fmt: skip
    fig.update_xaxes(title_text="days since the first maneuver opportunity", row=2, col=2)
    fig.update_yaxes(title_text="deviation [km]", type="log", row=2, col=2)

    styleFigure(fig, f"Orbit maintenance Monte Carlo ({len(head['dv'])} trials, one year): {HEADLINE}", 1250, 950)
    fig.update_layout(legend={**LEGEND_BELOW, "y": -0.08}, margin={"b": 150})
    return fig


def saveAll(figures, output_dir):
    """Save each named figure as HTML (and PNG when kaleido is installed); return the written paths."""
    paths = []
    for name, fig in figures.items():
        paths += saveHtmlAndPng(fig, output_dir / name)
    return paths
