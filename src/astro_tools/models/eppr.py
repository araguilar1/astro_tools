"""
eppr.py

Ephemeris pulsating-rotating (EPPR) model in the time domain, on the EPPR_ST_Frame of eppr_st.py.

The EPPR frame is the instantaneous rotating frame of two bodies taken from an ephemeris (x from P1 to P2, z along
their orbital angular momentum, origin at their barycenter), scaled by their instantaneous distance: P1 and P2 stay at
[-mu, 0, 0] and [1 - mu, 0, 0], so CR3BP states carry over unchanged as initial guesses, while the equations of motion
are exact for the bodies in the frame's tables (P1 and P2 from the ephemeris, plus any added perturbing bodies, whose
pull on the barycenter enters through its tabulated acceleration). Unlike EPPR_ST it keeps time as the independent
variable, so the state is [r, v, t] (time last) and every tool in cr3bp_utils.propagation and the phase boundary
builders work unchanged.

Physical quantities need the frame's instantaneous scale R(t) (the P1-P2 distance in length units), its rate, and
its angular velocity W(t): a state's position relative to a body is (r - r_body) R and its velocity is
(v + W x s + s R_dot / R) R in the frame's axes (s = r - r_body), and an impulse dv in frame velocity is a physical
impulse of |dv| R. physical_state_function gives the first as an ASSET function of the phase state, so the
model-agnostic constraint builders of cr3bp_utils.constraints apply to it.

Classes
-------
EPPR : time-domain EPPR ODE (state [r, v, t]) with epoch and unit conversions, CR3BP seeding, physical states and
       impulses, and the mapping of trajectories to body-centered inertial states
"""

import asset_asrl as ast
import numpy as np
from asset_asrl.Astro.Extensions.CR3BPFrame import CR3BPFrame
from asset_asrl.OptimalControl import ODEBase

from ..utils.spice import SECONDS_PER_DAY
from .eppr_st import EPPR_ST_Frame

vf = ast.VectorFunctions
oc = ast.OptimalControl
Args = vf.Arguments


class EPPR(ODEBase, CR3BPFrame):
    """
    Time-domain ephemeris pulsating-rotating ODE, state [r, v, t] (non-dimensional, time from the frame's JD0)

    Parameters
    ----------
    frame : EPPR_ST_Frame
        Frame with any perturbing bodies already added (frame.AddSpiceBodies)
    bodies : str or list of str
        "All" (default) for every body added to the frame, or a subset of their names
    """

    def __init__(self, frame, bodies="All"):
        self.Frame = frame
        CR3BPFrame.__init__(self, frame.P1mu, frame.P2mu, frame.lstar)
        args = oc.ODEArguments(6, 0)
        r, v, t = args.head3(), args.segment3(3), args[6]
        ODEBase.__init__(self, frame.EPPREOMs(r, v, t, ActiveAltBodies=bodies, sundman=False), 6)

    @classmethod
    def from_spice(cls, p1, mu1, p2, mu2, lstar, jd_start, jd_end, bodies=("SUN",), n_frame=6000, n_bodies=6000):
        """
        Build the frame from SPICE ephemerides (kernels must be loaded) and the ODE on it

        Parameters
        ----------
        p1, p2 : str
            SPICE names of the primaries, e.g. "EARTH" and "MOON"
        mu1, mu2 : float
            Their gravitational parameters (m^3/s^2)
        lstar : float
            Length unit (m); the time unit is sqrt(lstar^3 / (mu1 + mu2)), as in CR3BP.from_gm with the same values
        jd_start, jd_end : float
            Time window of the tables (TDB Julian dates); model time 0 is jd_start. Leave margin around the
            trajectory.
        bodies : sequence of str
            Perturbing bodies (SPICE names). Each one's pull on the barycenter is in the frame's tabulated barycenter
            acceleration whether or not it is listed, so a body left out acts on the spacecraft as a uniform
            fictitious acceleration (e.g. Jupiter and Venus, ~1e-7 m/s^2 together, tens of km over a week).
        n_frame, n_bodies : int
            Number of table points of the frame (primaries) and of each perturbing body

        Returns
        -------
        ode : EPPR
        """
        frame = EPPR_ST_Frame(p1, mu1, p2, mu2, lstar, jd_start, jd_end, N=n_frame)
        frame.AddSpiceBodies(list(bodies), N=n_bodies)
        return cls(frame)

    # ------------------------------------------------------------------ epochs and units
    def jd(self, t):
        """TDB Julian date(s) of non-dimensional model time(s)."""
        return self.Frame.JD0 + np.asarray(t) * self.tstar / SECONDS_PER_DAY

    def nd_time(self, jd):
        """Non-dimensional model time(s) of TDB Julian date(s)."""
        return (np.asarray(jd) - self.Frame.JD0) * SECONDS_PER_DAY / self.tstar

    def scale(self, t):
        """Instantaneous P1-P2 distance R(t) and its rate R_dot(t) (model units) at a model time."""
        rdat = self.Frame.RTable.Interpolate(float(t))
        return float(rdat[0]), float(rdat[1])

    def from_cr3bp(self, traj, jd0, tstar=None):
        """
        Seed the model with a CR3BP trajectory: the coordinates carry over unchanged, the time is shifted to jd0

        Parameters
        ----------
        traj : array_like
            CR3BP rotating states [x, y, z, vx, vy, vz, t], shape (n, 7) or (7,)
        jd0 : float
            Epoch (TDB Julian date) of CR3BP time 0
        tstar : float, optional
            CR3BP time unit (s), if it differs from the model's (default: the same units)

        Returns
        -------
        states : np.ndarray
            Model states, same shape as traj
        """
        x = np.array(traj, dtype=float)
        scale = 1.0 if tstar is None else tstar / self.tstar
        x[..., 6] = self.nd_time(jd0) + x[..., 6] * scale
        return x

    # ------------------------------------------------------------------ physical states and impulses
    def physical_state_function(self, center="P1"):
        """
        ASSET function of a model state giving its physical state relative to a primary, in the frame's axes

        Position s R and velocity (v + W x s + s R_dot / R) R with s = r - center, in the model's length and velocity
        units (multiply by lstar and vstar for SI). Its norms and dot products are the inertial ones, so it feeds the
        constraint builders of cr3bp_utils.constraints, e.g. radiusCon(r).eval(f.head3()) or
        flightPathAngleCon(fpa).eval(f).

        Parameters
        ----------
        center : str
            "P1" or "P2"

        Returns
        -------
        func : asset_asrl.VectorFunctions.VectorFunction
            Input [r, v, t] (7), output [s R, (v + W x s + s R_dot / R) R] (6)
        """
        c = np.asarray(self.P1 if center == "P1" else self.P2, dtype=float)
        X = Args(7)
        s = X.head3() - c
        rdat = self.Frame.RFunc.eval(X[6])
        R, Rdot = rdat[0], rdat[1]
        W = self.Frame.WFunc.eval(X[6])
        v = X.segment3(3) + vf.cross(W, s) + s * (Rdot / R)
        return vf.stack([s * R, v * R])

    def physical_state(self, x, center="P1"):
        """Physical state relative to a primary (model units, frame axes) of model states, shape (7,) or (n, 7)."""
        f = self.physical_state_function(center)
        x = np.asarray(x, dtype=float)
        out = np.array([np.asarray(f.compute(xi)) for xi in np.atleast_2d(x)])
        return out if x.ndim > 1 else out[0]

    def impulse_scale_function(self):
        """ASSET function of model time [t] giving R(t), the physical impulse per unit jump of the frame velocity."""
        return self.Frame.RFunc.eval(Args(1)[0])[0]

    def impulse(self, v_before, v_after, t):
        """Physical impulse (m/s, inertial axes of the frame's SPICE frame) of a frame velocity jump at model time t."""
        R, _ = self.scale(t)
        dv = np.asarray(v_after, dtype=float) - np.asarray(v_before, dtype=float)
        return self.Frame.GetDCM(float(t)) @ dv * R * self.vstar

    # ------------------------------------------------------------------ inertial states
    def to_inertial(self, traj, center="P1"):
        """
        Exact inertial states of model states relative to a primary (the inverse of the frame)

        Parameters
        ----------
        traj : array_like
            Model states, shape (n, 7) or (7,)
        center : str
            "P1" or "P2"

        Returns
        -------
        r, v, jd : tuple
            Position (m) and velocity (m/s) relative to the center in the frame's SPICE frame (e.g. J2000), and the
            TDB Julian date, with the leading shape of traj
        """
        x = np.atleast_2d(np.asarray(traj, dtype=float))
        ssb = np.array(self.Frame.EPPR_to_NDInertial(list(x)))  # solar system barycenter, model units
        table = self.Frame.P1Table if center == "P1" else self.Frame.P2Table
        body = np.array([np.asarray(table.Interpolate(float(t)))[0:6] for t in x[:, 6]])
        rel = ssb[:, 0:6] - body
        r, v, jd = rel[:, 0:3] * self.lstar, rel[:, 3:6] * self.vstar, self.jd(x[:, 6])
        if np.ndim(traj) == 1:
            return r[0], v[0], jd[0]
        return r, v, jd
