"""
plots.py

Figures for the lunar free return example (Plotly). Each figure is written as interactive HTML with the package's
saveHtmlAndPng, and also as PNG when the optional kaleido image exporter is installed.

Each model keeps one categorical color in every figure (fixed palette order, validated for color vision deficiency);
identity is never color-alone: every figure has a legend and key points are labeled directly. Hovering a trajectory
shows its position and the time since TLI.
"""

import numpy as np
import plotly.graph_objects as go
from mission import DAY, LD, MU_CR3BP, N_MOON, R_MOON, TSTAR_CR3BP
from plotly.subplots import make_subplots

from astro_tools import frames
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
    saveHtmlAndPng,
    styleFigure,
)

KM = 1.0e-3
KKM = 1.0e-6  # m -> 10^3 km
HOVER_XY = "x = %{x:.1f}<br>y = %{y:.1f} [10³ km]<br>t = %{customdata:.3f} d since TLI<extra>%{fullData.name}</extra>"
HOVER_XY_NO_TIME = "x = %{x:.1f}<br>y = %{y:.1f}<extra>%{fullData.name}</extra>"


# ------------------------------------------------------------------ trajectory helpers
def densifyAsset(ode, traj1, traj2, n=4000):
    """Integrate a converged two-phase solution outward from perilune for smooth, independently propagated curves."""
    integ = ode.integrator("DOPRI87", 1.0e-5)
    integ.setAbsTol(1.0e-13)
    integ.setRelTol(1.0e-13)
    x_peri = np.array(traj1[-1])
    back = np.array(integ.integrate_dense(x_peri, traj1[0][6], n))[::-1]
    fwd = np.array(integ.integrate_dense(x_peri, traj2[-1][6], n))
    return np.vstack([back, fwd[1:]])


def cr3bpEarthRot(traj_nd):
    """Earth-centered rotating-axes position (m) and time since TLI (s) of CR3BP rotating states."""
    traj_nd = np.asarray(traj_nd)
    return (traj_nd[:, 0:3] - np.array([-MU_CR3BP, 0, 0])) * LD, traj_nd[:, 6] * TSTAR_CR3BP


def cr3bpMoonRot(traj_nd):
    """Moon-centered rotating-axes position (m) of CR3BP rotating states."""
    return (np.asarray(traj_nd)[:, 0:3] - np.array([1.0 - MU_CR3BP, 0, 0])) * LD


def ephemerisRot(model, traj):
    """
    Earth-centered and Moon-centered positions (m) in the instantaneous Earth-Moon rotating axes (no pulsation),
    geocentric J2000 positions (m), Moon J2000 positions (m), and time since TLI (s)
    """
    earth_rot, moon_rot, inertial, moon_pos, t = [], [], [], [], []
    for x in traj:
        r, _, ts = model.toSI(x)
        xm = model.moonState(x[6])
        C = frames.instantaneousRotatingFrame(xm[0:3], xm[3:6])[0]
        earth_rot.append(C.T @ r)
        moon_rot.append(C.T @ (r - xm[0:3]))
        inertial.append(r)
        moon_pos.append(xm[0:3])
        t.append(ts)
    return {
        "earth_rot": np.array(earth_rot),
        "moon_rot": np.array(moon_rot),
        "inertial": np.array(inertial),
        "moon": np.array(moon_pos),
        "t": np.array(t),
    }


def patchedConicCurves(pc, legs):
    """Geocentric inertial positions, Moon-relative distance, Earth-centered rotating positions, and time (SI)."""
    allx = np.vstack([legs["outbound"], legs["flyby"], legs["return"]])
    allx = allx[np.unique(allx[:, 6], return_index=True)[1]]
    theta = pc["theta_m0"] + N_MOON * allx[:, 6]
    moon = LD * np.column_stack([np.cos(theta), np.sin(theta), 0 * theta])
    # rotate each inertial position by -theta (Moon direction becomes +x)
    c, s_ = np.cos(theta), np.sin(theta)
    r = allx[:, 0:3]
    rot = np.column_stack([c * r[:, 0] + s_ * r[:, 1], -s_ * r[:, 0] + c * r[:, 1], r[:, 2]])
    return {
        "inertial": allx[:, 0:3],
        "earth_rot": rot,
        "moon_rot": rot - np.array([LD, 0, 0]),
        "moon": moon,
        "t": allx[:, 6],
    }


# ------------------------------------------------------------------ drawing helpers
def trace(x, y, t_s, name, color, row, col, fig, dash="solid", width=2.0, showlegend=True, group=None):
    """Add a trajectory line with position and time-since-TLI hover."""
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            customdata=None if t_s is None else np.asarray(t_s) / DAY,
            mode="lines",
            name=name,
            legendgroup=group or name,
            showlegend=showlegend,
            line={"color": color, "dash": dash, "width": width},
            hovertemplate=HOVER_XY if t_s is not None else HOVER_XY_NO_TIME,
        ),
        row=row,
        col=col,
    )


# ------------------------------------------------------------------ figures
def figurePatchedConic(pc, legs, path):
    """Stage 1: geocentric inertial view and selenocentric flyby."""
    from patched_conic import R_SOI, moonState

    turn = np.degrees(np.arccos(np.dot(pc["v_inf_in"], pc["v_inf_out"]) / pc["v_inf"] ** 2))
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.08,
        subplot_titles=(
            "Geocentric inertial frame",
            f"Lunar flyby: v∞ = {pc['v_inf']:.0f} m/s, turn angle {turn:.1f}°, retrograde, far side",
        ),
    )
    c = PALETTE[0]
    cur = patchedConicCurves(pc, legs)

    x, y = circlePoints((0, 0), LD * KKM, 400)
    trace(x, y, None, "Moon orbit (circular)", MUTED, 1, 1, fig, dash="dash", width=1.2)
    trace(cur["inertial"][:, 0] * KKM, cur["inertial"][:, 1] * KKM, cur["t"], "Patched-conic free return", c, 1, 1, fig)
    for i, t in enumerate((pc["t1"], pc["t2"])):
        xm = moonState(pc["theta_m0"] + N_MOON * t)
        x, y = circlePoints(xm[0:2] * KKM, R_SOI * KKM)
        trace(x, y, None, "Lunar SOI at entry / exit", MUTED, 1, 1, fig, dash="dot", width=1.0, showlegend=i == 0)
    for t, name, pos in (
        (0.0, "Moon at TLI", "below"),
        (pc["t_peri"], "Moon at<br>perilune", "left"),
        (pc["t_ei"], "Moon at entry", "below"),
    ):
        xm = moonState(pc["theta_m0"] + N_MOON * t)
        drawBody(fig, 1, 1, xm[0:2] * KKM, 6.0, name, label_pos=pos)
    drawBody(fig, 1, 1, (0, 0), 9.0, "Earth", color=EARTH, label_pos="left")
    labelPoint(fig, 1, 1, pc["x0"][0:2] * KKM, "TLI", color=c, position="bottom right")
    labelPoint(fig, 1, 1, pc["x1"][0:2] * KKM, "SOI entry", color=c, position="top right")
    labelPoint(fig, 1, 1, pc["x2"][0:2] * KKM, "SOI exit", color=c, position="bottom right")
    labelPoint(fig, 1, 1, pc["x_ei"][0:2] * KKM, "Entry interface", color=c, symbol="diamond", position="top right")
    xid, yid = axisIds(fig, 1, 1)
    for leg, frac, text, shift in (
        ("outbound", 0.1, f"Outbound, {pc['t_peri'] / DAY:.2f} d to perilune", 12),
        ("return", 0.55, f"Return, {(pc['t_ei'] - pc['t_peri']) / DAY:.2f} d to entry", -14),
    ):
        arr = legs[leg]
        i = int(np.argmin(np.abs(arr[:, 6] - arr[0, 6] - frac * (arr[-1, 6] - arr[0, 6]))))
        fig.add_annotation(
            x=arr[i, 0] * KKM,
            y=arr[i, 1] * KKM,
            xref=xid,
            yref=yid,
            text=text,
            showarrow=False,
            yshift=shift,
            font={"size": 11, "color": TEXT},
        )

    rel = legs["flyby_rel"]
    trace(rel[:, 0] * KKM, rel[:, 1] * KKM, rel[:, 6], "Selenocentric hyperbola", c, 1, 2, fig, dash="solid")
    x, y = circlePoints((0, 0), R_SOI * KKM)
    trace(x, y, None, "SOI boundary", MUTED, 1, 2, fig, dash="dot", width=1.0, showlegend=False)
    xid2, yid2 = axisIds(fig, 1, 2)
    fig.add_annotation(
        x=0,
        y=R_SOI * KKM,
        xref=xid2,
        yref=yid2,
        text="SOI boundary",
        showarrow=False,
        yshift=-12,
        xshift=40,
        font={"size": 11, "color": TEXT},
    )
    drawBody(fig, 1, 2, (0, 0), R_MOON * KKM, "")
    labelPoint(
        fig,
        1,
        2,
        pc["rel_peri"][0:2] * KKM,
        f"Perilune {pc['perilune_alt'] * KM:.0f} km alt.",
        color=c,
        position="middle left",
    )
    scale = 25.0  # 10^3 km per km/s for the v-infinity arrows
    for v, p0, name in ((pc["v_inf_in"], pc["rel1"], "v∞ in"), (pc["v_inf_out"], pc["rel2"], "v∞ out")):
        start = p0[0:2] * KKM
        arrow(fig, 1, 2, start, start + v[0:2] * 1e-3 * scale, name)
    earth_dir = -moonState(pc["theta_m0"] + N_MOON * pc["t_peri"])[0:2]
    earth_dir /= np.linalg.norm(earth_dir)
    arrow(fig, 1, 2, earth_dir * 30, earth_dir * 55, "to Earth", color=MUTED)

    styleFigure(fig, "Stage 1 - Patched conics", 1350, 680)
    equalAxes(fig, 1, 1)
    fig.update_xaxes(title_text="x [10³ km]", row=1, col=1)
    fig.update_yaxes(title_text="y [10³ km]", row=1, col=1)
    fig.update_xaxes(title_text="x (Moon-centered, inertial axes) [10³ km]", range=[-75, 75], row=1, col=2)
    fig.update_yaxes(title_text="y [10³ km]", range=[-75, 75], scaleanchor=xid2, scaleratio=1, row=1, col=2)
    fig.update_layout(
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.12, "yanchor": "top"}, margin={"b": 110}
    )
    return saveHtmlAndPng(fig, path)


def figureCr3bp(pc, legs, cr, pc_uncorrected, path):
    """Stage 2: CR3BP rotating frame, patched-conic guess vs converged solution, plus the uncorrected patched conic."""
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.58, 0.42],
        horizontal_spacing=0.08,
        subplot_titles=("Earth-Moon rotating frame (Earth-centered)", "Lunar flyby (Moon-centered, rotating axes)"),
    )
    pcc = patchedConicCurves(pc, legs)
    dense = densifyAsset(cr["ode"], cr["phase1"], cr["phase2"])
    er, t_cr = cr3bpEarthRot(dense)
    mr = cr3bpMoonRot(dense)
    ur, t_u = cr3bpEarthRot(pc_uncorrected["traj"])

    keep = np.linalg.norm(ur[:, 0:2] - np.array([LD / 2, 0]), axis=1) < 0.9 * LD
    trace(
        np.where(keep, ur[:, 0], np.nan) * KKM,
        np.where(keep, ur[:, 1], np.nan) * KKM,
        t_u,
        "Patched-conic TLI flown uncorrected in CR3BP (ends at impact)",
        MUTED,
        1,
        1,
        fig,
        dash="dot",
        width=1.4,
    )
    trace(
        pcc["earth_rot"][:, 0] * KKM,
        pcc["earth_rot"][:, 1] * KKM,
        pcc["t"],
        "Patched conic (initial guess)",
        PALETTE[0],
        1,
        1,
        fig,
        dash="dash",
        width=1.6,
    )
    trace(er[:, 0] * KKM, er[:, 1] * KKM, t_cr, "CR3BP converged", PALETTE[1], 1, 1, fig)
    drawBody(fig, 1, 1, (0, 0), 9.0, "Earth", color=EARTH, label_pos="left")
    drawBody(fig, 1, 1, (LD * KKM, 0), 6.0, "Moon", label_pos="above")
    ode = cr["ode"]
    for name in ("L1", "L2"):
        p = (np.array(getattr(ode, name))[0] + MU_CR3BP) * LD * KKM
        fig.add_trace(
            go.Scatter(
                x=[p],
                y=[0],
                mode="markers+text",
                text=[name],
                textposition="top center",
                marker={"symbol": "x-thin", "size": 10, "color": MUTED, "line": {"width": 2, "color": MUTED}},
                textfont={"color": MUTED, "size": 11},
                showlegend=False,
                hovertemplate=f"{name}<extra></extra>",
            ),
            row=1,
            col=1,
        )
    labelPoint(fig, 1, 1, er[0, 0:2] * KKM, "TLI", color=PALETTE[1], position="bottom center")
    labelPoint(
        fig, 1, 1, er[-1, 0:2] * KKM, "Entry interface", color=PALETTE[1], symbol="diamond", position="top right"
    )
    if pc_uncorrected["impact"] == "Moon":
        labelPoint(
            fig, 1, 1, ur[-1, 0:2] * KKM, "uncorrected: impacts Moon", color=MUTED, symbol="x", position="bottom left"
        )

    trace(
        pcc["moon_rot"][:, 0] * KKM,
        pcc["moon_rot"][:, 1] * KKM,
        pcc["t"],
        "Patched conic (initial guess)",
        PALETTE[0],
        1,
        2,
        fig,
        dash="dash",
        width=1.6,
        showlegend=False,
    )
    trace(mr[:, 0] * KKM, mr[:, 1] * KKM, t_cr, "CR3BP converged", PALETTE[1], 1, 2, fig, showlegend=False)
    drawBody(fig, 1, 2, (0, 0), R_MOON * KKM, "")
    i_p = int(np.argmin(np.linalg.norm(mr, axis=1)))
    labelPoint(
        fig,
        1,
        2,
        mr[i_p, 0:2] * KKM,
        f"Perilune<br>{cr['perilune_alt'] * KM:.0f} km alt.",
        color=PALETTE[1],
        position="middle right",
    )
    xid2, yid2 = axisIds(fig, 1, 2)
    fig.add_annotation(
        x=-11.5,
        y=10.8,
        xref=xid2,
        yref=yid2,
        text="← to Earth",
        showarrow=False,
        xanchor="left",
        font={"size": 11, "color": MUTED},
    )

    styleFigure(fig, "Stage 2 - CR3BP", 1350, 680)
    equalAxes(fig, 1, 1)
    fig.update_xaxes(title_text="x [10³ km]", row=1, col=1)
    fig.update_yaxes(title_text="y [10³ km]", row=1, col=1)
    fig.update_xaxes(title_text="x [10³ km]", range=[-12, 12], row=1, col=2)
    fig.update_yaxes(title_text="y [10³ km]", range=[-12, 12], scaleanchor=xid2, scaleratio=1, row=1, col=2)
    fig.update_layout(legend={"x": 0.01, "y": 0.99, "xanchor": "left", "yanchor": "top"})
    return saveHtmlAndPng(fig, path)


def figureEphemeris(cr, eph, eph_uncorrected, path):
    """Stages 3-4: J2000 inertial view of the final design and rotating-frame comparison of every model."""
    fig = make_subplots(
        rows=1,
        cols=3,
        column_widths=[0.36, 0.36, 0.28],
        horizontal_spacing=0.06,
        specs=[[{"type": "scene"}, {"type": "xy"}, {"type": "xy"}]],
        subplot_titles=(
            "Stage 4 final design, Earth-centered J2000",
            "Earth-Moon rotating axes (Earth-centered)",
            "Lunar flyby, every model (Moon-centered)",
        ),
    )

    dense_cr = densifyAsset(cr["ode"], cr["phase1"], cr["phase2"])
    er_cr, t_cr = cr3bpEarthRot(dense_cr)
    mr_cr = cr3bpMoonRot(dense_cr)
    trace(er_cr[:, 0] * KKM, er_cr[:, 1] * KKM, t_cr, "CR3BP", PALETTE[1], 1, 2, fig)
    trace(mr_cr[:, 0] * KKM, mr_cr[:, 1] * KKM, t_cr, "CR3BP", PALETTE[1], 1, 3, fig, showlegend=False)

    u = ephemerisRot(eph_uncorrected["model"], eph_uncorrected["traj"][::4])
    keep = np.linalg.norm(u["earth_rot"][:, 0:2] - np.array([LD / 2, 0]), axis=1) < 0.9 * LD
    trace(
        np.where(keep, u["earth_rot"][:, 0], np.nan) * KKM,
        np.where(keep, u["earth_rot"][:, 1], np.nan) * KKM,
        u["t"],
        "CR3BP TLI flown uncorrected (ends at impact)",
        MUTED,
        1,
        2,
        fig,
        dash="dot",
        width=1.4,
    )

    final = None
    for (label, res), color, dash in zip(eph, PALETTE[2:], ["solid", "dash", "dashdot", "solid"], strict=False):
        dense = densifyAsset(res["model"].ode, res["phase1"], res["phase2"], n=2500)
        rot = ephemerisRot(res["model"], dense[::3])
        trace(
            rot["earth_rot"][:, 0] * KKM,
            rot["earth_rot"][:, 1] * KKM,
            rot["t"],
            label,
            color,
            1,
            2,
            fig,
            dash=dash,
            width=1.6,
        )
        trace(
            rot["moon_rot"][:, 0] * KKM,
            rot["moon_rot"][:, 1] * KKM,
            rot["t"],
            label,
            color,
            1,
            3,
            fig,
            dash=dash,
            width=1.6,
            showlegend=False,
        )
        final = (label, res, rot, color)

    label, res, rot, color = final
    r, m = rot["inertial"] * KKM, rot["moon"] * KKM
    hover3d = "X = %{x:.1f}<br>Y = %{y:.1f}<br>Z = %{z:.1f} [10³ km]<extra>%{fullData.name}</extra>"
    fig.add_trace(
        go.Scatter3d(
            x=m[:, 0],
            y=m[:, 1],
            z=m[:, 2],
            mode="lines",
            name="Moon (DE440)",
            line={"color": MUTED, "dash": "dash", "width": 3},
            hovertemplate=hover3d,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter3d(
            x=r[:, 0],
            y=r[:, 1],
            z=r[:, 2],
            mode="lines",
            name=label,
            legendgroup=label,
            showlegend=False,
            line={"color": color, "width": 4},
            hovertemplate=hover3d,
        ),
        row=1,
        col=1,
    )
    i_p = int(np.argmin(np.linalg.norm(rot["moon_rot"], axis=1)))
    # TLI is 6,563 km from Earth's center, indistinguishable at this scale, so one label covers both
    for xyz, text, mcolor, pos in (
        (r[0], "", color, "top center"),
        (np.zeros(3), "Earth / TLI", EARTH, "top right"),
        (m[i_p], "Moon at perilune", BODY, "top center"),
    ):
        fig.add_trace(
            go.Scatter3d(
                x=[xyz[0]],
                y=[xyz[1]],
                z=[xyz[2]],
                mode="markers+text",
                text=[text],
                textposition=pos,
                marker={"size": 5, "color": mcolor},
                textfont={"size": 11, "color": TEXT},
                showlegend=False,
                hovertemplate=f"{text or 'TLI'}<extra></extra>",
            ),
            row=1,
            col=1,
        )
    pts = np.vstack([r, m, np.zeros((1, 3))])
    center, half = 0.5 * (pts.max(0) + pts.min(0)), 0.55 * (pts.max(0) - pts.min(0)).max()
    scene_axis = {"backgroundcolor": "white", "gridcolor": GRID, "showbackground": True, "zerolinecolor": GRID}
    fig.update_scenes(
        xaxis={**scene_axis, "title": "X J2000 [10³ km]", "range": [center[0] - half, center[0] + half]},
        yaxis={**scene_axis, "title": "Y J2000 [10³ km]", "range": [center[1] - half, center[1] + half]},
        zaxis={**scene_axis, "title": "Z J2000 [10³ km]", "range": [center[2] - half, center[2] + half]},
        aspectmode="cube",
        camera={"eye": {"x": 1.5, "y": -1.5, "z": 0.8}},
        row=1,
        col=1,
    )

    drawBody(fig, 1, 2, (0, 0), 9.0, "Earth", color=EARTH, label_pos="below")
    drawBody(fig, 1, 2, (LD * KKM, 0), 6.0, "Moon (CR3BP)", label_pos="below")
    # exclude_empty_subplots=False: plotly 6 otherwise inspects every trace's xaxis and fails on the 3D trace
    fig.add_vline(
        x=res["moon_distance"] * KKM,
        line={"color": GRID, "width": 4},
        layer="below",
        row=1,
        col=2,
        exclude_empty_subplots=False,
    )
    xid, yid = axisIds(fig, 1, 2)
    fig.add_annotation(
        x=res["moon_distance"] * KKM,
        y=-150,
        xref=xid,
        yref=yid,
        xanchor="left",
        showarrow=False,
        text=f"Moon at flyby<br>{res['moon_distance'] * KM:,.0f} km",
        xshift=6,
        font={"size": 11, "color": MUTED},
    )
    drawBody(fig, 1, 3, (0, 0), R_MOON * KKM, "")

    styleFigure(fig, "Stages 3-4 - DE440 ephemeris", 1650, 640)
    equalAxes(fig, 1, 2)
    xid3, _ = axisIds(fig, 1, 3)
    fig.update_xaxes(title_text="x [10³ km]", row=1, col=2)
    fig.update_yaxes(title_text="y [10³ km]", row=1, col=2)
    fig.update_xaxes(title_text="x [10³ km]", range=[-10, 10], row=1, col=3)
    fig.update_yaxes(title_text="y [10³ km]", range=[-10, 10], scaleanchor=xid3, scaleratio=1, row=1, col=3)
    fig.update_layout(
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.12, "yanchor": "top"}, margin={"b": 120}
    )
    return saveHtmlAndPng(fig, path)


def figureComparison(rows, curves, path):
    """
    Delta-V and time-of-flight comparison (dot plots, which show small differences honestly) and range histories

    Parameters
    ----------
    rows : list of dict
        One per model: "label", "dv_tli", "t_peri", "t_ei"
    curves : list of dict
        One per model: "label", "t" (s), "r_earth" (m), "r_moon" (m)
    path : pathlib.Path
        Output path without extension
    """
    fig = make_subplots(
        rows=2,
        cols=2,
        horizontal_spacing=0.28,
        vertical_spacing=0.14,
        subplot_titles=("TLI ΔV by model", "Time of flight by model", "Geocentric range", "Lunar altitude"),
    )
    y = np.arange(len(rows))[::-1]
    labels = [r["label"] for r in rows]

    for yi, r, col in zip(y, rows, PALETTE, strict=False):
        fig.add_trace(
            go.Scatter(
                x=[3140, r["dv_tli"]],
                y=[yi, yi],
                mode="lines",
                line={"color": GRID, "width": 1.5},
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[r["dv_tli"]],
                y=[yi],
                mode="markers+text",
                text=[f"{r['dv_tli']:.2f} m/s"],
                textposition="middle right",
                textfont={"size": 11},
                marker={"size": 13, "color": col, "line": {"color": "white", "width": 1.5}},
                name=r["label"],
                legendgroup=r["label"],
                showlegend=False,
                hovertemplate=f"{r['label']}<br>TLI ΔV = %{{x:.2f}} m/s<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[r["t_peri"] / DAY, r["t_ei"] / DAY],
                y=[yi, yi],
                mode="lines",
                line={"color": GRID, "width": 1.5},
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=2,
        )
        for t, symbol, pos, what in (
            (r["t_peri"], "circle", "top left", "perilune"),
            (r["t_ei"], "diamond", "top right", "entry interface"),
        ):
            fig.add_trace(
                go.Scatter(
                    x=[t / DAY],
                    y=[yi],
                    mode="markers+text",
                    text=[f"{t / DAY:.2f} d"],
                    textposition=pos,
                    textfont={"size": 10},
                    marker={"symbol": symbol, "size": 12, "color": col, "line": {"color": "white", "width": 1.5}},
                    showlegend=False,
                    hovertemplate=f"{r['label']}<br>TLI → {what}: %{{x:.3f}} d<extra></extra>",
                ),
                row=1,
                col=2,
            )
    for symbol, name in (("circle", "TLI → perilune"), ("diamond", "TLI → entry interface")):
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name=name,
                legendgroup="tof",
                marker={"symbol": symbol, "size": 11, "color": MUTED},
            ),
            row=1,
            col=2,
        )

    hover_range = "t = %{x:.3f} d<br>range = %{y:.1f} 10³ km<extra>%{fullData.name}</extra>"
    hover_alt = "t = %{x:.3f} d<br>altitude = %{y:,.0f} km<extra>%{fullData.name}</extra>"
    for cv, col in zip(curves, PALETTE, strict=False):
        fig.add_trace(
            go.Scatter(
                x=cv["t"] / DAY,
                y=cv["r_earth"] * KKM,
                mode="lines",
                name=cv["label"],
                legendgroup=cv["label"],
                line={"color": col, "width": 1.8},
                hovertemplate=hover_range,
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=cv["t"] / DAY,
                y=(cv["r_moon"] - R_MOON) * KM,
                mode="lines",
                name=cv["label"],
                legendgroup=cv["label"],
                showlegend=False,
                line={"color": col, "width": 1.8},
                hovertemplate=hover_alt,
            ),
            row=2,
            col=2,
        )
    fig.add_hline(y=250, line={"color": MUTED, "dash": "dot", "width": 1}, row=2, col=2, exclude_empty_subplots=False)
    xid, yid = axisIds(fig, 2, 2)
    fig.add_annotation(
        x=6.2,
        y=np.log10(250),
        xref=xid,
        yref=yid,
        text="250 km target",
        showarrow=False,
        xanchor="right",
        yshift=10,
        font={"size": 11, "color": MUTED},
    )

    styleFigure(fig, "Model comparison", 1500, 950)
    fig.update_yaxes(tickvals=list(y), ticktext=labels, row=1, col=1)
    fig.update_yaxes(tickvals=list(y), ticktext=labels, row=1, col=2)
    fig.update_xaxes(
        range=[3150, 3175], title_text="TLI ΔV from 185 km circular LEO [m/s] (axis starts at 3150)", row=1, col=1
    )
    fig.update_xaxes(range=[2.5, 6.6], title_text="Time since TLI [days]", row=1, col=2)
    fig.update_xaxes(title_text="Time since TLI [days]", row=2, col=1)
    fig.update_yaxes(title_text="Distance from Earth center [10³ km]", row=2, col=1)
    fig.update_xaxes(title_text="Time since TLI [days]", row=2, col=2)
    fig.update_yaxes(type="log", dtick=1, title_text="Altitude above the Moon [km]", row=2, col=2)
    fig.update_layout(
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.08, "yanchor": "top"},
        margin={"b": 130, "l": 260},
    )
    return saveHtmlAndPng(fig, path)
