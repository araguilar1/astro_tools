"""
plots.py

Figures of the NRHO to Earth return example (Plotly, shared style of utils.plotting).

The two map figures are the design tool: interactive HTML in which a click on a map point shows its trajectory
(utils.plotting.writeLinkedHtml).

Functions
---------
nodesFigure    : the NRHO and its departure points (osculating true anomaly), Moon-centered rotating frame
periluneMap    : level 1, the perilune map (where and how each kept perilune passes), linked to the departure arcs
perigeeMap     : level 2, the perigee map (perigee radius against total delta-V), linked to the full trajectories
transferFigure : the final transfer in the CR3BP, EPPR, and J2000 models
"""

import numpy as np
import plotly.graph_objects as go
from cr3bp_search import INTEG
from mission import DAY, EM, H_PERIGEE_MAX, LD, P1, P2, R_EARTH, R_MOON, VSTAR
from plotly.subplots import make_subplots

from astro_tools.utils.plotting import (
    EARTH,
    MUTED,
    PALETTE,
    TEXT,
    drawBody,
    equalAxes,
    lineTrace,
    saveHtmlAndPng,
    styleFigure,
    withAlpha,
    writeLinkedHtml,
)

KM3 = LD / 1.0e6  # non-dimensional length to 10^3 km
DAYS = EM.tstar / DAY  # CR3BP time unit in days
MODEL_COLORS = {"CR3BP": PALETTE[0], "EPPR": PALETTE[1], "J2000": PALETTE[2]}


def _moonLonLat(states):
    """Longitude (from the Earth-facing direction toward +y) and latitude (deg) of states about the Moon, rotating."""
    s = np.atleast_2d(states)[:, 0:3] - P2
    lon = np.degrees(np.arctan2(s[:, 1], -s[:, 0]))
    lat = np.degrees(np.arcsin(s[:, 2] / np.linalg.norm(s, axis=1)))
    return lon, lat


def nodesFigure(orbit, nodes, path):
    """Plot the NRHO about the Moon (y-z and x-z views, rotating frame) with its departure points."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("y-z (the NRHO's plane)", "x-z (Earth to the left)"),
                        horizontal_spacing=0.1)  # fmt: skip
    tr = (orbit["traj"][:, 0:3] - P2) * KM3
    xs = np.array([(n["state"][0:3] - P2) * KM3 for n in nodes])
    hover = [f"ν = {np.degrees(n['anomaly']):.0f}°<br>{n['hours_from_perilune']:+.1f} h from perilune<br>"
             f"{n['distance'] / 1e3:,.0f} km from the Moon" for n in nodes]  # fmt: skip
    labels = [f"{np.degrees(n['anomaly']):.0f}°" for n in nodes]
    for col, (i, j, lab) in enumerate([(1, 2, ("y", "z")), (0, 2, ("x", "z"))], start=1):
        lineTrace(fig, 1, col, tr[:, i], tr[:, j], "9:2 NRHO", MUTED, showlegend=col == 1, units="[10³ km]")
        drawBody(fig, 1, col, (0.0, 0.0), R_MOON / 1e6, "Moon")
        fig.add_trace(
            go.Scatter(x=xs[:, i], y=xs[:, j], mode="markers+text", text=labels,
                       textposition="middle right", textfont={"size": 10, "color": TEXT}, hovertext=hover,
                       hovertemplate="%{hovertext}<extra></extra>", name="departure points (ν)", showlegend=col == 1,
                       marker={"size": 7, "color": PALETTE[1], "line": {"color": "white", "width": 1}}),
            row=1, col=col,
        )  # fmt: skip
        fig.update_xaxes(title_text=f"{lab[0]} from the Moon [10³ km]", row=1, col=col)
        fig.update_yaxes(title_text=f"{lab[1]} [10³ km]", row=1, col=col)
        equalAxes(fig, 1, col)
    styleFigure(fig, "9:2 NRHO departure points: 30° steps of osculating true anomaly bunch near perilune", 1150, 560)
    return saveHtmlAndPng(fig, path)


def periluneMap(orbit, results, path):
    """
    Level 1: kept perilunes by where (longitude, latitude about the Moon) and how (passage sense) they pass

    Points are colored by the departure delta-V. Outlined points (every retrograde pass, the only kind that can lead
    home) link to their departure arc: a click shows it; filled ones lead to an Earth return at level 2.
    """
    res = results[-1]
    pl, pg = res["perilune"], res["perigee"]
    kept = pl.kept_indices()
    lon, lat = _moonLonLat(pl.periapsis[kept])
    dv = pl.dv_mag[kept] * VSTAR
    sense = res["sense"][kept]
    home_mask = np.zeros(len(kept), dtype=bool)
    home_mask[np.unique(pg.parent[res["home"]])] = True  # positions in kept order whose branches get home
    link_mask = (sense < 0) | home_mask

    fig = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45], horizontal_spacing=0.09,
                        subplot_titles=("Perilune map (100-500 km altitude)",
                                        "Departure arc (click an outlined point)"))  # fmt: skip
    for first in results[:-1]:
        f_kept = first["perilune"].kept_indices()
        if len(f_kept):
            flon, flat = _moonLonLat(first["perilune"].periapsis[f_kept])
            fig.add_trace(go.Scattergl(x=flon, y=flat, mode="markers", name=f"{first['settings']['name']} search",
                                       marker={"size": 5, "color": withAlpha(MUTED, 0.5)},
                                       hovertemplate="lon %{x:.1f}°, lat %{y:.1f}°<extra>%{fullData.name}</extra>"),
                          row=1, col=1)  # fmt: skip
    groups = [
        ("prograde pass", (sense >= 0) & ~home_mask, "circle-open", 6, None),
        ("retrograde pass (click)", (sense < 0) & ~home_mask, "diamond-open", 8, TEXT),
        ("leads home (click)", home_mask, "diamond", 10, TEXT),
    ]
    map_traces = {}
    for name, m, symbol, size, edge in groups:
        if not m.any():
            continue
        idx = np.nonzero(m)[0]
        text = [f"Δv dep {dv[k]:.0f} m/s, alt {(pl.radius[kept[k]] * LD - R_MOON) / 1e3:.0f} km, "
                f"{pl.tof[kept[k]] * DAYS:.2f} d after departure" for k in idx]  # fmt: skip
        fig.add_trace(
            go.Scattergl(x=lon[idx], y=lat[idx], mode="markers", text=text, name=name,
                         marker={"size": size, "symbol": symbol, "color": dv[idx], "colorscale": "Viridis",
                                 "cmin": dv.min(), "cmax": dv.max(), "showscale": name.startswith("prograde"),
                                 "colorbar": {"title": "departure Δv [m/s]", "x": 0.5, "len": 0.8},
                                 "line": {"width": 1.5 if edge else 1, "color": edge}},
                         hovertemplate="lon %{x:.1f}°, lat %{y:.1f}°<br>%{text}<extra>%{fullData.name}</extra>"),
            row=1, col=1,
        )  # fmt: skip
        map_traces[len(fig.data) - 1] = idx

    # right panel: the NRHO, the Moon, and the departure arcs of the linked perilunes (hidden until clicked)
    tr = (orbit["traj"][:, 0:3] - P2) * KM3
    lineTrace(fig, 1, 2, tr[:, 1], tr[:, 2], "9:2 NRHO", MUTED, units="[10³ km]")
    drawBody(fig, 1, 2, (0.0, 0.0), R_MOON / 1e6, "Moon")
    link_idx = np.nonzero(link_mask)[0]
    linked = {}
    for k in link_idx[np.argsort(dv[link_idx])]:
        i1 = kept[k]
        arc = np.array(INTEG.integrate_dense(pl.start[i1], pl.periapsis[i1][6], 300))
        a = (arc[:, 0:3] - P2) * KM3
        color = PALETTE[2] if home_mask[k] else PALETTE[1]
        fig.add_trace(go.Scatter(x=a[:, 1], y=a[:, 2], mode="lines", visible=False, showlegend=False,
                                 line={"color": color, "width": 2},
                                 name=f"Δv dep {dv[k]:.0f} m/s{', leads home' if home_mask[k] else ''}",
                                 hovertemplate="y %{x:.1f}, z %{y:.1f} [10³ km]<extra>%{fullData.name}</extra>"),
                      row=1, col=2)  # fmt: skip
        linked[k] = len(fig.data) - 1
    links = {t: [linked.get(k) for k in idx] for t, idx in map_traces.items()}
    fig.update_xaxes(title_text="longitude about the Moon [deg] (0 = facing Earth, +90 = leading side)", row=1, col=1)
    fig.update_yaxes(title_text="latitude [deg]", row=1, col=1)
    fig.update_xaxes(title_text="y from the Moon [10³ km]", row=1, col=2)
    fig.update_yaxes(title_text="z [10³ km]", row=1, col=2)
    equalAxes(fig, 1, 2)
    styleFigure(fig, "Level 1: perilunes of the departure burns; returns need a retrograde pass on the leading side",
                1300, 620)  # fmt: skip
    home_idx = np.nonzero(home_mask)[0]
    initial = linked[home_idx[np.argmin(dv[home_idx])]] if len(home_idx) else None
    return writeLinkedHtml(fig, path.with_suffix(".html"), links, initial=initial)


def perigeeMap(orbit, res, path, max_links=150):
    """
    Level 2: perigee radius against total delta-V of every integrated flyby burn; arcs that get home are colored by
    their time of flight. The max_links cheapest returns are outlined: a click shows the full trajectory (Earth-Moon
    rotating frame).
    """
    pl, pg = res["perilune"], res["perigee"]
    ok = np.isfinite(pg.radius)
    total = res["branch_dv"]
    rp_km = pg.radius * LD / 1e3
    tof = (pg.periapsis[:, 6] - pl.start[pl.kept_indices()[pg.parent]][:, 6]) * DAYS
    home = res["home"]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.5, 0.5], horizontal_spacing=0.09,
                        subplot_titles=("Perigee map",
                                        f"Trajectory (click an outlined point: {max_links} cheapest)"))  # fmt: skip
    rest = ok & ~home
    fig.add_trace(go.Scattergl(x=total[rest], y=rp_km[rest], mode="markers", name="perigee above 5,000 km altitude",
                               marker={"size": 4, "color": withAlpha(MUTED, 0.45)},
                               hovertemplate="total Δv %{x:.0f} m/s<br>perigee %{y:,.0f} km<extra></extra>"),
                  row=1, col=1)  # fmt: skip
    home_idx = np.nonzero(home)[0]
    order = home_idx[np.lexsort((pg.radius[home_idx], np.round(total[home_idx], 6)))][:max_links]
    others = np.setdiff1d(home_idx, order)
    tmin, tmax = tof[home_idx].min(), tof[home_idx].max()
    groups = [("gets home", others, 5, None), (f"gets home, {len(order)} cheapest (click)", order, 8, TEXT)]
    for name, idx, size, edge in groups:
        fig.add_trace(
            go.Scattergl(x=total[idx], y=rp_km[idx], mode="markers", name=name, customdata=tof[idx],
                         marker={"size": size, "color": tof[idx], "colorscale": "Plasma", "cmin": tmin, "cmax": tmax,
                                 "showscale": edge is None,
                                 "colorbar": {"title": "flight time [d]", "x": 0.47, "len": 0.8},
                                 "line": {"width": 1.5 if edge else 0, "color": edge}},
                         hovertemplate="total Δv %{x:.0f} m/s<br>perigee %{y:,.0f} km<br>%{customdata:.2f} d"
                         "<extra></extra>"),
            row=1, col=1,
        )  # fmt: skip
    map_trace = len(fig.data) - 1
    for r, label in [(R_EARTH / 1e3, "Earth's surface"), ((R_EARTH + H_PERIGEE_MAX) / 1e3, "5,000 km altitude")]:
        fig.add_hline(y=r, line={"color": MUTED, "dash": "dot", "width": 1}, annotation_text=label,
                      annotation_position="top right", annotation_font={"size": 10, "color": MUTED},
                      row=1, col=1)  # fmt: skip

    # right panel: Earth-centered rotating frame
    drawBody(fig, 1, 2, (0.0, 0.0), R_EARTH / 1e6, "Earth", color=EARTH)
    drawBody(fig, 1, 2, ((P2 - P1)[0] * KM3, 0.0), R_MOON / 1e6, "Moon")
    tr = (orbit["traj"][:, 0:3] - P1) * KM3
    lineTrace(fig, 1, 2, tr[:, 0], tr[:, 1], "9:2 NRHO", MUTED, units="[10³ km]")
    linked = {}
    kept = pl.kept_indices()
    for i2 in order:
        i1 = kept[pg.parent[i2]]
        a1 = np.array(INTEG.integrate_dense(pl.start[i1], pl.periapsis[i1][6], 200))
        a2 = np.array(INTEG.integrate_dense(pg.start[i2], pg.periapsis[i2][6], 400))
        a = (np.vstack([a1, a2])[:, 0:3] - P1) * KM3
        fig.add_trace(go.Scatter(x=a[:, 0], y=a[:, 1], mode="lines", visible=False, showlegend=False,
                                 line={"color": PALETTE[0], "width": 2}, name=f"{total[i2]:.0f} m/s",
                                 hovertemplate="x %{x:.1f}, y %{y:.1f} [10³ km]<extra>%{fullData.name}</extra>"),
                      row=1, col=2)  # fmt: skip
        linked[i2] = len(fig.data) - 1
    links = {map_trace: [linked[i] for i in order]}
    fig.update_xaxes(title_text="total Δv (departure + flyby) [m/s]", row=1, col=1)
    fig.update_yaxes(title_text="perigee radius [km]", type="log", row=1, col=1)
    fig.update_xaxes(title_text="x from the Earth [10³ km]", row=1, col=2)
    fig.update_yaxes(title_text="y [10³ km]", row=1, col=2)
    equalAxes(fig, 1, 2)
    styleFigure(fig, "Level 2: perigees of the flyby burns (Earth-Moon rotating frame)", 1300, 620)
    initial = linked[order[0]] if len(order) else None
    return writeLinkedHtml(fig, path.with_suffix(".html"), links, initial=initial)


def transferFigure(orbit, pol, eppr, j2000, nb, path):
    """Plot the final transfer in each model: Earth-Moon rotating view (Earth-centered) and a Moon close-up."""
    ep = eppr["ode"]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45], horizontal_spacing=0.09,
                        subplot_titles=("Earth-Moon rotating frame", "Near the Moon (y-z)"))  # fmt: skip

    def eppr_pos(traj, center):
        c = P1 if center == "P1" else P2
        return np.array([(x[0:3] - c) * ep.scale(x[6])[0] for x in traj]) * ep.lstar / 1e6

    curves = {
        "CR3BP": [((a[:, 0:3] - P1) * KM3, (a[:, 0:3] - P2) * KM3) for a in (pol["arc1"], pol["arc2"])],
        "EPPR": [(eppr_pos(a, "P1"), eppr_pos(a, "P2")) for a in (eppr["traj1"], eppr["traj2"])],
        "J2000": [(nb.rotating_axes_positions(a, "EARTH", "MOON") / 1e6,
                   nb.rotating_axes_positions(a, "EARTH", "MOON", origin="MOON") / 1e6)
                  for a in (j2000["traj1"], j2000["traj2"])],
    }  # fmt: skip
    drawBody(fig, 1, 1, (0.0, 0.0), R_EARTH / 1e6, "Earth", color=EARTH)
    drawBody(fig, 1, 1, ((P2 - P1)[0] * KM3, 0.0), R_MOON / 1e6, "Moon", label_pos="right")
    drawBody(fig, 1, 2, (0.0, 0.0), R_MOON / 1e6, "Moon")
    tr = orbit["traj"][:, 0:3]
    lineTrace(fig, 1, 2, (tr[:, 1] - P2[1]) * KM3, (tr[:, 2] - P2[2]) * KM3, "9:2 NRHO", MUTED, units="[10³ km]")
    for model, legs in curves.items():
        for k, (earth_c, moon_c) in enumerate(legs):
            dash = "solid" if model == "J2000" else ("dash" if model == "EPPR" else "dot")
            lineTrace(fig, 1, 1, earth_c[:, 0], earth_c[:, 1], model, MODEL_COLORS[model], dash=dash,
                      showlegend=k == 0, units="[10³ km]", width=2.0)  # fmt: skip
            lineTrace(fig, 1, 2, moon_c[:, 1], moon_c[:, 2], model, MODEL_COLORS[model], dash=dash, showlegend=False,
                      units="[10³ km]", width=2.0)  # fmt: skip
    m1 = curves["J2000"][0][1]
    for xy, text in [(m1[0], "departure burn"), (m1[-1], "flyby burn")]:
        fig.add_trace(go.Scatter(x=[xy[1]], y=[xy[2]], mode="markers+text", text=[text], textposition="middle right",
                                 marker={"size": 9, "color": TEXT, "symbol": "x"}, showlegend=False,
                                 textfont={"size": 11, "color": TEXT}, hoverinfo="skip"), row=1, col=2)  # fmt: skip
    fig.update_xaxes(title_text="x from the Earth [10³ km]", row=1, col=1)
    fig.update_yaxes(title_text="y [10³ km]", row=1, col=1)
    fig.update_xaxes(title_text="y from the Moon [10³ km]", range=[-30, 30], row=1, col=2)
    fig.update_yaxes(title_text="z [10³ km]", range=[-75, 15], row=1, col=2)
    equalAxes(fig, 1, 1)
    equalAxes(fig, 1, 2)
    title = (f"NRHO to Earth return: {j2000['dv_dep']:.1f} + {j2000['dv_flyby']:.1f} m/s, "
             f"{j2000['tof_entry']:.2f} d to entry interface (J2000)")  # fmt: skip
    styleFigure(fig, title, 1300, 640)
    return saveHtmlAndPng(fig, path)
