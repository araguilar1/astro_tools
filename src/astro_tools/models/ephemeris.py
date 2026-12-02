"""
ephemeris.py

Central-body-centered N-body ephemeris ODE in ASSET format with consistent direct and indirect third-body terms.

ASSET's own NBody model adds the central body's inertial acceleration, finite-differenced from its ephemeris, as the
indirect term. That acceleration contains the pull of every body in the ephemeris, so any body without a matching
direct term acts on the spacecraft as an uncompensated fictitious acceleration (e.g. Earth + Moon only leaves the ~6
mm/s^2 solar acceleration of the Earth; Earth + Moon + Sun still leaves ~1e-7 m/s^2 from Venus and Jupiter, tens of km
over a week). This model instead pairs each perturbing body's direct term with its own indirect term:

    a = -mu r / |r|^3 + sum_b mu_b [ (r_b - r) / |r_b - r|^3 - r_b / |r_b|^3 ] (+ central body J2)

which is exact for the chosen set of bodies.

EphemerisNBody.from_spice builds the frame and the ODE in one call from the SPICE kernel pool (ASSET's NBodyFrame).
EphemerisNBody.from_ephemeris builds it from any ephemeris source of utils.ephemerides (spiceypy or ANISE), sampling
the bodies' states into ASSET interpolation tables itself (TabulatedFrame), with explicit gravitational parameters;
every later query of the model (body states, CR3BP mappings, rotating views) then goes through that same source. The
model also converts between model units, SI, and epochs, gives the perturbing bodies' states (as ephemeris queries,
or as ASSET interpolated functions of model time for use in constraints), maps whole trajectories to and from a CR3BP
through the instantaneous rotating frame (to seed ephemeris corrections with CR3BP solutions, in a model centered on
either primary), and expresses positions in the instantaneous axes of any body pair (e.g. the Earth-Moon or Sun-Earth
rotating view of a trajectory). physical_state_function gives states relative to the central body or a perturbing
body as an ASSET function of the phase state (the same method as CR3BP's and EPPR's). The SI helpers assume the
frame was built in SI units (m, m^3/s^2), the units the
ephemeris sources return.

Classes
-------
EphemerisNBody : central-body-centered N-body ODE built on an asset_asrl NBodyFrame or a TabulatedFrame (state
                 [r, v, t], non-dimensional)
TabulatedFrame : the frame data EphemerisNBody needs (central body, units, epoch, body tables), tabulated from any
                 ephemeris source
"""

import asset_asrl as ast
import numpy as np
from asset_asrl.Astro.Extensions.NBodyFrame import NBodyFrame
from asset_asrl.Astro.Extensions.TwoBodyFrame import TwoBodyFrame
from asset_asrl.OptimalControl import ODEBase

from .. import frames
from ..utils.ephemerides import SpiceEphemeris
from ..utils.spice import SECONDS_PER_DAY

vf = ast.VectorFunctions
oc = ast.OptimalControl


class EphemerisNBody(ODEBase, TwoBodyFrame):
    """
    Central-body-centered N-body ODE with direct and indirect third-body terms

    Parameters
    ----------
    frame : asset_asrl.Astro.AstroFrames.NBodyFrame
        Frame with the perturbing bodies already added (frame.AddSpiceBodies) and, if j2 is True, the central body
        pole added (frame.Add_P1_J2Effect). Units are the frame's (lstar, tstar), with time measured from frame.JD0.
    bodies : list of str, optional
        Subset of the frame's bodies to include (default: all bodies added to the frame)
    j2 : bool
        Include the central body's J2 term (oriented by the frame's interpolated pole vector)

    Attributes
    ----------
    source : SpiceEphemeris or AniseEphemeris
        Ephemeris source of every body query (the frame's source, default spiceypy)
    central : str
        SPICE name of the central body
    j2 : bool
        Whether the central body's J2 term is included
    table_points : int
        Default number of table points of body_state_function
    """

    def __init__(self, frame, bodies=None, j2=False):
        TwoBodyFrame.__init__(self, frame.P1mu, frame.lstar)
        self.Frame = frame
        self.source = getattr(frame, "source", None) or SpiceEphemeris()
        self.central = frame.P1name
        self.bodies = list(frame.AltBodyNames if bodies is None else bodies)
        self.j2 = j2
        self.table_points = 6000

        args = oc.ODEArguments(6, 0)
        r = args.XVec().head3()
        v = args.XVec().tail3()
        t = args[6]

        accs = [(-self.mu) * r.normalized_power3()]
        for name in self.bodies:
            r_b = frame.AltBodyLocFuncs[name].eval(t)
            mu_b = frame.AltBodyMuVals[name]
            accs.append((r_b - r).normalized_power3() * mu_b)
            accs.append(r_b.normalized_power3() * (-mu_b))
        if j2:
            if frame.P1_J2 is False:
                raise ValueError("Call frame.Add_P1_J2Effect() before enabling J2")
            pole = frame.P1_PoleFunc.eval(t)
            accs.append(ast.Astro.J2Cartesian(self.mu, frame.P1_J2, frame.P1_Rad)(r, pole))

        ODEBase.__init__(self, vf.stack([v, vf.sum(accs)]), 6)

    @classmethod
    def from_spice(
        cls,
        central,
        mu,
        lstar,
        jd_start,
        jd_end,
        bodies=("MOON", "SUN"),
        j2=False,
        n_central=4000,
        n_bodies=6000,
        spice_frame="J2000",
    ):
        """
        Build the NBodyFrame from SPICE ephemerides (kernels must be loaded) and the ODE on it

        Parameters
        ----------
        central : str
            SPICE name of the central body, e.g. "EARTH" or "MOON"
        mu : float
            Central body gravitational parameter (m^3/s^2)
        lstar : float
            Length unit (m); the time unit is sqrt(lstar^3 / mu)
        jd_start, jd_end : float
            Time window of the ephemeris tables (TDB Julian dates). Model time 0 is jd_start. Leave margin around
            the trajectory so an optimizer does not step off the tables.
        bodies : sequence of str
            Perturbing bodies (SPICE names)
        j2 : bool
            Include the central body's J2 term (pole from its IAU frame, so a PCK must be loaded)
        n_central, n_bodies : int
            Number of table points of the central body and of each perturbing body
        spice_frame : str
            Inertial SPICE frame of the model (default "J2000")

        Returns
        -------
        ode : EphemerisNBody
            The ODE, with the frame in ode.Frame
        """
        frame = NBodyFrame(central, mu, lstar, jd_start, jd_end, n_central, spice_frame)
        frame.AddSpiceBodies(list(bodies), N=n_bodies)
        if j2:
            frame.Add_P1_J2Effect()
        ode = cls(frame, j2=j2)
        ode.table_points = n_bodies
        return ode

    @classmethod
    def from_ephemeris(cls, source, central, mu, lstar, jd_start, jd_end, bodies, mus, n_bodies=6000, frame="J2000"):
        """
        Build the model from any ephemeris source (spiceypy or ANISE, see utils.ephemerides)

        The bodies' positions relative to the central body are sampled from the source at n_bodies evenly spaced epochs
        (including both ends) into ASSET interpolation tables, as NBodyFrame does from SPICE. Gravitational parameters
        are given explicitly, so two sources can share one constant set. No J2.

        Parameters
        ----------
        source : SpiceEphemeris or AniseEphemeris
            Ephemeris source
        central : str
            Name of the central body, e.g. "SUN"
        mu : float
            Central body gravitational parameter (m^3/s^2)
        lstar : float
            Length unit (m); the time unit is sqrt(lstar^3 / mu)
        jd_start, jd_end : float
            Time window of the tables (TDB Julian dates); model time 0 is jd_start
        bodies : sequence of str
            Perturbing bodies
        mus : dict or sequence of float
            Their gravitational parameters (m^3/s^2), by name or in the order of bodies
        n_bodies : int
            Number of table points per body
        frame : str
            Inertial frame (e.g. "J2000")

        Returns
        -------
        ode : EphemerisNBody
            The ODE, with its TabulatedFrame in ode.Frame
        """
        mus = [mus[b] for b in bodies] if isinstance(mus, dict) else list(mus)
        tab = TabulatedFrame(source, central, mu, lstar, jd_start, jd_end, frame)
        for name, mu_b in zip(bodies, mus, strict=True):
            tab.add_body(name, mu_b, n_bodies)
        ode = cls(tab)
        ode.table_points = n_bodies
        return ode

    def jd(self, t):
        """TDB Julian date(s) of non-dimensional model time(s)."""
        return self.Frame.JD0 + np.asarray(t) * self.tstar / SECONDS_PER_DAY

    def nd_time(self, jd):
        """Non-dimensional model time(s) of TDB Julian date(s)."""
        return (np.asarray(jd) - self.Frame.JD0) * SECONDS_PER_DAY / self.tstar

    def to_si(self, x):
        """
        Dimensional position, velocity, and epoch of model states

        Parameters
        ----------
        x : array_like
            Non-dimensional 7-vector [r, v, t], or shape (n, 7)

        Returns
        -------
        r, v, jd : tuple
            Position (m), velocity (m/s), and TDB Julian date, with the leading shape of x
        """
        x = np.asarray(x, dtype=float)
        return x[..., 0:3] * self.lstar, x[..., 3:6] * self.vstar, self.jd(x[..., 6])

    def body_state(self, name, t):
        """
        Ephemeris state of a body relative to the central body at model time(s), in m and m/s (from the model's source)

        Parameters
        ----------
        name : str
            SPICE body name
        t : float or array_like
            Non-dimensional model time(s)

        Returns
        -------
        state : np.ndarray
            Shape (6,) or (n, 6)
        """
        return self.source.state(name, self.jd(t), observer=self.central, frame=self.Frame.SpiceFrame)

    def body_state_function(self, name, n=None):
        """
        ASSET function of model time giving a body's non-dimensional state relative to the central body

        Use it in constraints, e.g. the Moon state at the time of a phase boundary state X (a 7-vector argument):
        ode.body_state_function("MOON").eval(X[6]).

        Parameters
        ----------
        name : str
            SPICE body name
        n : int, optional
            Number of table points (default table_points, the n_bodies the model was built with)

        Returns
        -------
        func : asset_asrl.VectorFunctions.VectorFunction
            Input [t] (1), output [r, v] (6)
        """
        table = self.Frame.GetSpiceBodyTable(name, self.table_points if n is None else n)
        return ast.OptimalControl.InterpFunction_6(table).vf()

    def physical_state_function(self, center=None):
        """
        ASSET function of a model state giving its state relative to the central body or a perturbing body

        The same method as CR3BP.physical_state_function and EPPR.physical_state_function, so a boundary condition
        written with it works in all three models (e.g. radiusCon(r).eval(f.head3())).

        Parameters
        ----------
        center : str, optional
            SPICE name of a perturbing body (default: the central body)

        Returns
        -------
        func : asset_asrl.VectorFunctions.VectorFunction
            Input [r, v, t] (7), output [r - r_body(t), v - v_body(t)] (6), non-dimensional
        """
        X = ast.VectorFunctions.Arguments(7)
        if center is None or center.upper() == self.central.upper():
            return X.head(6)
        return X.head(6) - self.body_state_function(center).eval(X[6])

    def _cr3bp_center(self, primary, secondary):
        """CR3BP center name ("P1" or "P2") of the model's central body; ValueError if it is neither primary."""
        central = self.central.upper()
        if central == primary.upper():
            return "P1"
        if central == secondary.upper():
            return "P2"
        raise ValueError(f"CR3BP mapping needs a model centered on {primary} or {secondary}, not {self.central}")

    def from_cr3bp(self, traj, mu, tstar, jd0, secondary="MOON", lstar=None, primary="EARTH"):
        """
        Map a CR3BP trajectory into the model through the instantaneous (pulsating) rotating frame

        Each state is placed with the actual secondary state at its epoch, so the geometry relative to both primaries
        is preserved (see frames.cr3bpToEphemeris). The CR3BP time is mapped to physical time with tstar. The
        central body must be one of the CR3BP's primaries: e.g. an Earth-centered model for a translunar trajectory,
        or a Moon-centered model for an orbit about the Moon such as an NRHO (the P1-centered state is shifted by the
        actual P2 state).

        With lstar given, the mapping keeps the CR3BP's fixed units instead: each state's position relative to the
        central body and its inertial velocity (lstar and lstar / tstar) are only rotated into the instantaneous
        axes. This keeps the physical state near the central body (e.g. a departure burn from a parking orbit) rather
        than the geometry relative to the other primary, for flying a lower-fidelity design uncorrected in the
        ephemeris model.

        Parameters
        ----------
        traj : array_like
            CR3BP rotating states, shape (n, 7) [x, y, z, vx, vy, vz, t], non-dimensional
        mu : float
            CR3BP mass ratio
        tstar : float
            CR3BP time unit (s)
        jd0 : float
            Epoch (TDB Julian date) of CR3BP time 0
        secondary : str
            SPICE name of the CR3BP's P2
        lstar : float, optional
            CR3BP length unit (m) for the fixed-scale mapping (default: pulsating mapping)
        primary : str
            SPICE name of the CR3BP's P1

        Returns
        -------
        states : np.ndarray, shape (n, 7)
            Non-dimensional model states [r, v, t]
        """
        center = self._cr3bp_center(primary, secondary)
        traj = np.atleast_2d(np.asarray(traj, dtype=float))
        t_si = traj[:, 6] * tstar
        p2 = self.source.state(secondary, jd0 + t_si / SECONDS_PER_DAY, primary, self.Frame.SpiceFrame)
        out = np.empty((len(traj), 7))
        for i, (x, xm) in enumerate(zip(traj, np.atleast_2d(p2), strict=True)):
            if lstar is None:
                inertial = frames.cr3bpToEphemeris(x, mu, xm[0:3], xm[3:6])
                if center == "P2":
                    inertial = inertial - xm
            else:
                rel = frames.cr3bpRotatingToInertial(x[0:6], 0.0, mu, center=center)
                C = frames.instantaneousRotatingFrame(xm[0:3], xm[3:6])[0]
                inertial = np.r_[C @ (rel[0:3] * lstar), C @ (rel[3:6] * lstar / tstar)]
            out[i, 0:3] = inertial[0:3] / self.lstar
            out[i, 3:6] = inertial[3:6] / self.vstar
        # model time of jd0 plus the elapsed time (avoids the round-off of a Julian date round trip)
        out[:, 6] = self.nd_time(jd0) + t_si / self.tstar
        return out

    def to_cr3bp(self, traj, mu, secondary="MOON", primary="EARTH"):
        """
        Express model states in the instantaneous (pulsating) CR3BP rotating frame of two primaries

        Inverse of the pulsating from_cr3bp. The central body must be one of the primaries.

        Parameters
        ----------
        traj : array_like
            Model states, shape (n, 7)
        mu : float
            CR3BP mass ratio
        secondary : str
            SPICE name of the CR3BP's P2
        primary : str
            SPICE name of the CR3BP's P1

        Returns
        -------
        rotating : np.ndarray, shape (n, 6)
            Non-dimensional barycentric CR3BP rotating states
        """
        center = self._cr3bp_center(primary, secondary)
        traj = np.atleast_2d(np.asarray(traj, dtype=float))
        r, v, jd = self.to_si(traj)
        p2 = np.atleast_2d(self.source.state(secondary, jd, primary, self.Frame.SpiceFrame))
        rel = np.column_stack([r, v]) + (p2 if center == "P2" else 0.0)  # states relative to P1
        return np.array([frames.ephemerisToCr3bp(x, mu, xm[0:3], xm[3:6]) for x, xm in zip(rel, p2, strict=True)])

    def rotating_axes_positions(self, traj, p1="EARTH", p2="MOON", origin=None):
        """
        Positions in the instantaneous axes of a body pair, without pulsation (a rotating view of a trajectory)

        The axes are those of frames.instantaneousRotatingFrame: x from p1 to p2, z along p2's orbital angular
        momentum about p1. E.g. p1="EARTH", p2="MOON" for the Earth-Moon rotating view, or p1="SUN", p2="EARTH" for
        the Sun-Earth view (x from the Sun to the Earth).

        Parameters
        ----------
        traj : array_like
            Model states, shape (n, 7)
        p1, p2 : str
            SPICE names of the body pair that defines the axes
        origin : str, optional
            SPICE name of the body the positions are measured from (default the central body)

        Returns
        -------
        positions : np.ndarray, shape (n, 3)
            Dimensional positions (m) in the rotating axes
        """
        traj = np.atleast_2d(np.asarray(traj, dtype=float))
        jd = self.jd(traj[:, -1])
        r = traj[:, 0:3] * self.lstar
        if origin is not None:
            r = r - np.atleast_2d(self.source.state(origin, jd, self.central, self.Frame.SpiceFrame))[:, 0:3]
        pair = np.atleast_2d(self.source.state(p2, jd, p1, self.Frame.SpiceFrame))
        return np.array(
            [frames.instantaneousRotatingFrame(xs[0:3], xs[3:6])[0].T @ ri for xs, ri in zip(pair, r, strict=True)]
        )


class TabulatedFrame(TwoBodyFrame):
    """
    Frame data of EphemerisNBody tabulated from any ephemeris source (spiceypy or ANISE)

    Holds what EphemerisNBody reads from ASSET's NBodyFrame (central body, units, epoch window, and the perturbing
    bodies' position tables and gravitational parameters) without querying the SPICE kernel pool, so the model can
    run on ANISE alone. Usually built through EphemerisNBody.from_ephemeris.

    Parameters
    ----------
    source : SpiceEphemeris or AniseEphemeris
        Ephemeris source
    central : str
        Name of the central body
    mu : float
        Central body gravitational parameter (m^3/s^2)
    lstar : float
        Length unit (m)
    jd_start, jd_end : float
        Time window of the tables (TDB Julian dates); model time 0 is jd_start
    frame : str
        Inertial frame of the source queries (e.g. "J2000")
    """

    def __init__(self, source, central, mu, lstar, jd_start, jd_end, frame="J2000"):
        TwoBodyFrame.__init__(self, mu, lstar)
        self.source = source
        self.P1name = central
        self.JD0 = float(jd_start)
        self.JDF = float(jd_end)
        self.SpiceFrame = frame
        self.P1_J2 = False
        self.AltBodyGTables = {}
        self.AltBodyLocFuncs = {}
        self.AltBodyMuVals = {}
        self.AltBodyNames = []

    def _samples(self, name, n):
        """Non-dimensional states of a body relative to the central body at n evenly spaced epochs, time last."""
        jd = np.linspace(self.JD0, self.JDF, n)
        x = np.atleast_2d(self.source.state(name, jd, observer=self.P1name, frame=self.SpiceFrame))
        t = (jd - self.JD0) * SECONDS_PER_DAY / self.tstar
        return np.column_stack([x[:, 0:3] / self.lstar, x[:, 3:6] / self.vstar, t])

    def add_body(self, name, mu, n=6000):
        """
        Add a perturbing body: tabulate its position relative to the central body

        Parameters
        ----------
        name : str
            Body name
        mu : float
            Gravitational parameter (m^3/s^2)
        n : int
            Number of table points
        """
        data = self._samples(name, n)
        self.AltBodyGTables[name] = ast.OptimalControl.LGLInterpTable(3, list(data[:, [0, 1, 2, 6]]), n)
        self.AltBodyLocFuncs[name] = oc.InterpFunction_3(self.AltBodyGTables[name]).vf()
        self.AltBodyMuVals[name] = mu / self.mustar
        self.AltBodyNames.append(name)

    def GetSpiceBodyTable(self, name, n):
        """
        Interpolation table of a body's non-dimensional state [r, v] relative to the central body

        Named as NBodyFrame's method so EphemerisNBody.body_state_function works on either frame; the states come from
        this frame's source, not necessarily SPICE.
        """
        return ast.OptimalControl.LGLInterpTable(6, list(self._samples(name, n)), n)
