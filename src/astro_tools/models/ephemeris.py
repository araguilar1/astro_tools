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

Classes
-------
EphemerisNBody : P1-centered N-body ODE built on an asset_asrl NBodyFrame (state [r, v, t], non-dimensional)
"""

import asset_asrl as ast
from asset_asrl.Astro.Extensions.TwoBodyFrame import TwoBodyFrame
from asset_asrl.OptimalControl import ODEBase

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
    """

    def __init__(self, frame, bodies=None, j2=False):
        TwoBodyFrame.__init__(self, frame.P1mu, frame.lstar)
        self.Frame = frame
        self.bodies = list(frame.AltBodyNames if bodies is None else bodies)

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
