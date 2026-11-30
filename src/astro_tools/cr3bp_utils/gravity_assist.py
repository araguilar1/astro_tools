"""
gravity_assist.py

Multiple shooting through a gravity-assist sequence in an ephemeris model (an EphemerisNBody, e.g. Sun-centered with
the planets as perturbing bodies), solved and optimized with ASSET's PSIOPT, with impulsive maneuvers at the periapses:
the departure burn from a circular parking orbit, a tangential burn at each flyby periapsis (a powered flyby; zero for
a ballistic one), and the capture burn at arrival.

Each node is a periapsis of the sequence: its epoch and the spacecraft's position and velocity relative to that body.
Between two periapses, interior patch points (heliocentric states at fixed fractions of the leg's duration, denser near
the planets) split the leg into short arcs. The first arc is integrated forward from periapsis k (after its burn), the
last backward from periapsis k + 1 (before its burn), and the ones between forward from patch point to patch point;
each must end on the next point (six defects per arc). Integrating outward from each periapsis keeps the close
approaches, the most sensitive part of a gravity-assist trajectory, exactly on their constraints, and the short arcs
keep the defects nearly linear (a single arc of hundreds of days out of a flyby amplifies a periapsis change by orders
of magnitude, more than an interior-point step can follow). A patched-conic design seeds every periapsis directly from
its v-infinity vectors (periapsisFromAsymptotes, departurePeriapsis, arrivalPeriapsis), and the patch points by
integrating out of the periapses.

The problem is an ASSET OptimizationProblem: each defect is a VectorFunction composed of the ODE's integrator (its
vf(), whose derivatives come from the integrator's STM) and the bodies' interpolated ephemerides at the node epochs
(EphemerisNBody.body_state_function), so PSIOPT gets exact first and second derivatives. solveFlybyChain first makes
the chain continuous (PSIOPT solve: the feasible trajectory nearest the seed), then minimizes the total delta-V
(PSIOPT optimize) with the epochs, the flyby geometry, and the burns free, subject to continuity, periapsis
conditions, departure and arrival radii, and minimum flyby radii.

With the epochs fixed, two directions remain that barely change the delta-V: rotating the departure hyperbola about
its asymptote (|v| at the parking orbit does not depend on the plane) and rotating the arrival hyperbola about its
asymptote (the B-plane angle). Left free they make the reduced Hessian nearly singular and the optimizer's steps run
away from continuity, so the problem pins each of those planes (asymptotePlanePin): a design choice, e.g. the departure
plane nearest the Earth's equator and the capture plane nearest the arrival planet's equator, kept from the seed.

PSIOPT's steps are not bounded, and far from a solution a full step can break continuity by hundreds of thousands of
km; the trial arcs then run through planets and each evaluation takes minutes. solveFlybyChain therefore optimizes
inside boxes on the free epochs (a trust region of epoch_step days, default 2.5, PSIOPT inequality constraints) and
re-centers the boxes at each result until none is active: every iterate stays near a continuous trajectory, and the
final result is the unconstrained optimum.

Periapsis variables are scaled (epochs in model time units, positions in 1000 km, velocities and burns in km/s); patch
points are heliocentric model states. Each flyby burn is split into nonnegative positive and negative parts so the
objective is smooth.

Classes
-------
FlybyChain : node list <-> variables, the ASSET problem, defects for verification, dense trajectory

Functions
---------
periapsisFromAsymptotes : flyby periapsis position, incoming velocity, and tangential burn from the v-infinity vectors
departurePeriapsis      : departure hyperbola periapsis for an outgoing v-infinity, in the plane nearest a pole
arrivalPeriapsis        : arrival hyperbola periapsis for an incoming v-infinity, in the plane nearest a pole
asymptotePlanePin       : normal of the plane-rotation pin of a departure or arrival hyperbola (about its asymptote)
solveFlybyChain         : continuous chain near a seed, then the minimum total delta-V chain (PSIOPT)
"""

import asset_asrl as ast
import numpy as np

from ..utils.asset import highAccuracyIntegrator

vf = ast.VectorFunctions
Args = vf.Arguments

SCALE_R = 1.0e6  # position variables in 1000 km
SCALE_V = 1.0e3  # velocity and burn variables in km/s


def _unit(v):
    return np.asarray(v, dtype=float) / np.linalg.norm(v)


def _rotate(v, axis, angle):
    """Rotate v about a unit axis by angle (Rodrigues)."""
    k = _unit(axis)
    return v * np.cos(angle) + np.cross(k, v) * np.sin(angle) + k * np.dot(k, v) * (1.0 - np.cos(angle))


def _planeNormal(direction, pole):
    """Return the unit normal of the plane containing direction whose normal is nearest the pole."""
    s = _unit(direction)
    h = np.asarray(pole, dtype=float) - np.dot(pole, s) * s
    if np.linalg.norm(h) < 1.0e-12:
        raise ValueError("the v-infinity is parallel to the pole: the plane is undefined")
    return _unit(h)


def periapsisFromAsymptotes(v_inf_in, v_inf_out, rp, mu):
    """
    Flyby periapsis state from the incoming and outgoing v-infinity vectors (a powered flyby with a tangential burn)

    The flyby plane contains both asymptotes. The incoming hyperbola (|v_inf_in|, rp) turns the velocity by
    asin(1 / e_in) between its asymptote and the periapsis, so the periapsis velocity is the incoming asymptote rotated
    by asin(1 / e_in) toward the outgoing one. With the rp of interplanetary.poweredFlyby the outgoing hyperbola then
    leaves along v_inf_out; with any other rp the seed is still a valid periapsis state, and the shooting corrects it.

    Parameters
    ----------
    v_inf_in, v_inf_out : array_like
        Incoming and outgoing v-infinity vectors (m/s)
    rp : float
        Periapsis radius (m)
    mu : float
        Body gravitational parameter (m^3/s^2)

    Returns
    -------
    r, v_in, dv : tuple
        Periapsis position (m) and velocity before the burn (m/s) relative to the body, and the tangential burn (m/s,
        positive along the velocity)
    """
    v_inf_in, v_inf_out = np.asarray(v_inf_in, dtype=float), np.asarray(v_inf_out, dtype=float)
    h = np.cross(v_inf_in, v_inf_out)
    if np.linalg.norm(h) < 1.0e-12 * np.linalg.norm(v_inf_in) * np.linalg.norm(v_inf_out):
        raise ValueError("the asymptotes are parallel: no turn, the flyby plane is undefined")
    h = _unit(h)
    vi, vo = np.linalg.norm(v_inf_in), np.linalg.norm(v_inf_out)
    e_in = 1.0 + rp * vi**2 / mu
    v_hat = _rotate(_unit(v_inf_in), h, np.arcsin(1.0 / e_in))
    r_hat = np.cross(v_hat, h)
    vp_in, vp_out = np.sqrt(vi**2 + 2.0 * mu / rp), np.sqrt(vo**2 + 2.0 * mu / rp)
    return rp * r_hat, vp_in * v_hat, vp_out - vp_in


def departurePeriapsis(v_inf, rp, mu, pole=(0.0, 0.0, 1.0)):
    """
    Periapsis state of the departure hyperbola with outgoing v-infinity v_inf, in the plane nearest a pole

    The planes containing the asymptote form a one-parameter family; this picks the one whose orbit normal is nearest
    the pole (the lowest inclination to the plane normal to pole, e.g. the body's equator), prograde about it.

    Parameters
    ----------
    v_inf : array_like
        Outgoing v-infinity (m/s)
    rp : float
        Periapsis radius (m), e.g. the parking orbit radius
    mu : float
        Body gravitational parameter (m^3/s^2)
    pole : array_like
        Reference pole direction

    Returns
    -------
    r, v : np.ndarray
        Periapsis position (m) and velocity after the burn (m/s) relative to the body
    """
    v_inf = np.asarray(v_inf, dtype=float)
    h = _planeNormal(v_inf, pole)
    vi = np.linalg.norm(v_inf)
    e = 1.0 + rp * vi**2 / mu
    v_hat = _rotate(_unit(v_inf), h, -np.arcsin(1.0 / e))
    return rp * np.cross(v_hat, h), np.sqrt(vi**2 + 2.0 * mu / rp) * v_hat


def arrivalPeriapsis(v_inf, rp, mu, pole=(0.0, 0.0, 1.0)):
    """
    Periapsis state of the arrival hyperbola with incoming v-infinity v_inf, in the plane nearest a pole (prograde)

    Parameters
    ----------
    v_inf : array_like
        Incoming v-infinity (m/s)
    rp : float
        Periapsis radius (m)
    mu : float
        Body gravitational parameter (m^3/s^2)
    pole : array_like
        Reference pole direction

    Returns
    -------
    r, v : np.ndarray
        Periapsis position (m) and velocity before the burn (m/s) relative to the body
    """
    v_inf = np.asarray(v_inf, dtype=float)
    h = _planeNormal(v_inf, pole)
    vi = np.linalg.norm(v_inf)
    e = 1.0 + rp * vi**2 / mu
    v_hat = _rotate(_unit(v_inf), h, np.arcsin(1.0 / e))
    return rp * np.cross(v_hat, h), np.sqrt(vi**2 + 2.0 * mu / rp) * v_hat


def asymptotePlanePin(r, v, mu, outgoing):
    """
    Pin of a hyperbola's plane about its asymptote: the vector e with which (r x v) / |r x v| . e = 0 holds the plane

    The planes through an asymptote form a one-parameter family (rotation about it). With s the asymptote direction and
    h the orbit normal of the given periapsis state, e = s x h lies in the plane and is normal to the asymptote; a
    rotation of the plane about s by an angle a gives h . e = sin(a) to first order, so the constraint pins the plane
    at the given state's orientation (while the asymptote itself stays free to move with the rest of the trajectory).

    Parameters
    ----------
    r, v : array_like
        Periapsis position and velocity relative to the body (consistent units with mu)
    mu : float
        Body gravitational parameter
    outgoing : bool
        True for a departure hyperbola (outgoing asymptote), False for an arrival one (incoming asymptote)

    Returns
    -------
    e : np.ndarray
        Unit vector
    """
    r, v = np.asarray(r, dtype=float), np.asarray(v, dtype=float)
    h = _unit(np.cross(r, v))
    e_mag = 1.0 + np.linalg.norm(r) * (v @ v - 2.0 * mu / np.linalg.norm(r)) / mu
    s = _rotate(_unit(v), h, (1.0 if outgoing else -1.0) * np.arcsin(1.0 / e_mag))
    return _unit(np.cross(s, h))


# default patch point fractions of each leg's duration (denser near both periapses)
LEG_FRACTIONS = (0.005, 0.02, 0.06, 0.15, 0.3, 0.5, 0.7, 0.85, 0.94, 0.98, 0.995)


class FlybyChain:
    """
    Periapsis-to-periapsis multiple shooting chain through a sequence of bodies in an ephemeris model

    A node is a dict: "jd" (TDB Julian date of periapsis), "r" (m) and "v" (m/s) relative to its body, and for the
    flyby nodes (all but the first and last) "dv", the tangential burn (m/s). "v" is the velocity after the burn at
    the first node, before the burn at the last, and before the burn (incoming) at the flybys.

    Variable layout: per node [epoch (model time), r (1000 km), v (km/s)]; per flyby [dv+, dv-] (km/s, both >= 0); per
    leg and patch point the heliocentric model state (6). Patch point epochs are fixed fractions of their leg.

    Parameters
    ----------
    ode : EphemerisNBody
        Model (its central body is the reference of the integration, e.g. the Sun); every body of the sequence must be
        one of its perturbing bodies
    bodies : sequence of str
        Body of each node, e.g. ("EARTH", "MARS BARYCENTER", "EARTH", "JUPITER BARYCENTER")
    fractions : sequence of float
        Patch point fractions of each leg's duration, increasing in (0, 1)
    integrator : ASSET integrator, optional
        Integrator of the ODE (default utils.asset.highAccuracyIntegrator(ode, tol))
    tol : float
        Integrator tolerance when the integrator is not given
    nthreads : int
        Threads of the parallel integrations and of PSIOPT
    """

    def __init__(self, ode, bodies, fractions=LEG_FRACTIONS, integrator=None, tol=1.0e-13, nthreads=8):
        self.ode = ode
        self.bodies = list(bodies)
        self.fractions = np.asarray(fractions, dtype=float)
        if np.any(np.diff(self.fractions) <= 0.0) or self.fractions[0] <= 0.0 or self.fractions[-1] >= 1.0:
            raise ValueError("fractions must increase strictly inside (0, 1)")
        self.integrator = highAccuracyIntegrator(ode, tol=tol) if integrator is None else integrator
        self.nthreads = nthreads
        self.n = len(self.bodies)
        if self.n < 2:
            raise ValueError("a chain needs at least two nodes")
        self.flybys = list(range(1, self.n - 1))
        self.m = self.fractions.size  # patch points per leg
        self._i_patch = 7 * self.n + 2 * len(self.flybys)
        self.n_vars = self._i_patch + 6 * self.m * (self.n - 1)
        self.body_functions = {b: ode.body_state_function(b) for b in dict.fromkeys(self.bodies)}
        self.r_scale = SCALE_R / ode.lstar  # model length units per position variable
        self.v_scale = SCALE_V / ode.vstar  # model velocity units per velocity variable

    # ------------------------------------------------------------------ variables
    def node_indices(self, k):
        """Return the indices of node k's [epoch, r, v] variables."""
        return np.arange(7 * k, 7 * k + 7, dtype=np.int32)

    def burn_indices(self, k):
        """Return the indices of flyby node k's [dv+, dv-] variables."""
        j = 7 * self.n + 2 * self.flybys.index(k)
        return np.array([j, j + 1], dtype=np.int32)

    def patch_indices(self, k, i):
        """Return the indices of patch point i of leg k (heliocentric model state)."""
        j = self._i_patch + 6 * (self.m * k + i)
        return np.arange(j, j + 6, dtype=np.int32)

    def _periapsisIndices(self, k, outgoing):
        idx = [self.node_indices(k)]
        if outgoing and k in self.flybys:
            idx.append(self.burn_indices(k))
        return np.concatenate(idx).astype(np.int32)

    def patch_times(self, z, k):
        """Model times of leg k's patch points."""
        t0, t1 = z[self.node_indices(k)[0]], z[self.node_indices(k + 1)[0]]
        return t0 + self.fractions * (t1 - t0)

    def pack(self, nodes, patches=None):
        """
        Scaled variable vector of a node list

        Parameters
        ----------
        nodes : list of dict
            Periapsis nodes
        patches : np.ndarray, optional
            Patch point states, shape (n - 1, m, 6) (model units); by default seeded by integrating out of the
            periapses (forward from node k for the first half of each leg, backward from node k + 1 for the rest)

        Returns
        -------
        z : np.ndarray
        """
        z = np.zeros(self.n_vars)
        for k, nd in enumerate(nodes):
            i = self.node_indices(k)
            z[i[0]] = self.ode.nd_time(nd["jd"])
            z[i[1:4]] = np.asarray(nd["r"], dtype=float) / SCALE_R
            z[i[4:7]] = np.asarray(nd["v"], dtype=float) / SCALE_V
            if k in self.flybys:
                dv = nd.get("dv", 0.0) / SCALE_V
                z[self.burn_indices(k)] = (max(dv, 0.0), max(-dv, 0.0))
        if patches is None:
            starts, tfs, slots = [], [], []
            for k in range(self.n - 1):
                times = self.patch_times(z, k)
                fwd = self._start(z, k, True)
                bwd = self._start(z, k + 1, False)
                for i, (f, t) in enumerate(zip(self.fractions, times, strict=True)):
                    starts.append(fwd if f <= 0.5 else bwd)
                    tfs.append(t)
                    slots.append((k, i))
            ends = self.integrator.integrate_parallel(starts, tfs, self.nthreads)
            for (k, i), e in zip(slots, ends, strict=True):
                z[self.patch_indices(k, i)] = np.asarray(e, dtype=float)[0:6]
        else:
            for k in range(self.n - 1):
                for i in range(self.m):
                    z[self.patch_indices(k, i)] = patches[k][i]
        return z

    def unpack(self, z):
        """Node list of a scaled variable vector (patch points: patches(z))."""
        nodes = []
        for k in range(self.n):
            i = self.node_indices(k)
            nd = {"body": self.bodies[k], "jd": float(self.ode.jd(z[i[0]])), "r": z[i[1:4]] * SCALE_R,
                  "v": z[i[4:7]] * SCALE_V}  # fmt: skip
            if k in self.flybys:
                p, m = z[self.burn_indices(k)]
                nd["dv"] = (p - m) * SCALE_V
            nodes.append(nd)
        return nodes

    def patches(self, z):
        """Patch point states, shape (n - 1, m, 6), model units."""
        return np.array([[z[self.patch_indices(k, i)] for i in range(self.m)] for k in range(self.n - 1)])

    # ------------------------------------------------------------------ ASSET functions
    def _startFunction(self, k, outgoing):
        """
        Return the VectorFunction of node k's variables ([epoch, r, v], plus [dv+, dv-] for an outgoing arc from a
        flyby) giving the model state (7) an arc starts from
        """
        burn = outgoing and k in self.flybys
        X = Args(9 if burn else 7)
        t, r, v = X[0], X.segment3(1), X.segment3(4)
        if burn:
            v = v + v.normalized() * (X[7] - X[8])
        body = self.body_functions[self.bodies[k]].eval(t)
        return vf.stack([body.head3() + r * self.r_scale, body.tail3() + v * self.v_scale, t])

    def _start(self, z, k, outgoing):
        """Numeric model state an arc starts from at node k."""
        return np.asarray(self._startFunction(k, outgoing).compute(z[self._periapsisIndices(k, outgoing)]), float)

    def _scaled(self, d):
        """Scale a model-unit state difference (VectorFunction) to 1000 km and km/s."""
        return vf.stack([d.head3() / self.r_scale, d.tail3() / self.v_scale])

    def arcs(self):
        """
        Return the chain's arcs, each with its defect VectorFunction and variable indices

        Returns
        -------
        arcs : list of tuple
            (leg, kind, function, indices); kind "out" (periapsis k to the first patch point), "mid" (patch point i to
            i + 1), or "in" (periapsis k + 1 backward to the last patch point). Each defect is the propagated state
            minus the patch point (1000 km, km/s).
        """
        prop = self.integrator.vf()
        f = self.fractions
        out = []
        for k in range(self.n - 1):
            ia, ib = self.node_indices(k), self.node_indices(k + 1)
            # periapsis k -> patch 0: [periapsis vars, t_{k+1}, patch 0]
            pa = self._periapsisIndices(k, True)
            X = Args(pa.size + 7)
            t0, t1 = X[0], X[pa.size]
            tf = t0 + (t1 - t0) * f[0]
            end = prop.eval(vf.stack([self._startFunction(k, True).eval(X.head(pa.size)), tf]))
            fun = self._scaled(end.head(6) - X.tail(6))
            out.append((k, "out", fun, np.r_[pa, ib[0], self.patch_indices(k, 0)].astype(np.int32)))
            # patch i -> patch i + 1: [t_k, t_{k+1}, patch i, patch i + 1]
            for i in range(self.m - 1):
                X = Args(14)
                t0, t1 = X[0], X[1]
                ta, tb = t0 + (t1 - t0) * f[i], t0 + (t1 - t0) * f[i + 1]
                end = prop.eval(vf.stack([X.segment(2, 6), ta, tb]))
                fun = self._scaled(end.head(6) - X.tail(6))
                idx = np.r_[ia[0], ib[0], self.patch_indices(k, i), self.patch_indices(k, i + 1)]
                out.append((k, "mid", fun, idx.astype(np.int32)))
            # periapsis k + 1 -> last patch, backward: [periapsis k + 1 vars, t_k, last patch]
            X = Args(7 + 7)
            t1, t0 = X[0], X[7]
            tf = t0 + (t1 - t0) * f[-1]
            end = prop.eval(vf.stack([self._startFunction(k + 1, False).eval(X.head(7)), tf]))
            fun = self._scaled(end.head(6) - X.tail(6))
            out.append((k, "in", fun, np.r_[ib, ia[0], self.patch_indices(k, self.m - 1)].astype(np.int32)))
        return out

    def problem(self, z0, r_departure, r_arrival, r_min, fixed_epochs=(), pins=(), objective=True, epoch_box=None):
        """
        ASSET OptimizationProblem of the chain

        Parameters
        ----------
        z0 : np.ndarray
            Initial variables (pack)
        r_departure, r_arrival : float
            Periapsis radii of the first and last nodes (m)
        r_min : sequence of float
            Minimum periapsis radius of each flyby (m)
        fixed_epochs : sequence of int
            Nodes whose epochs stay at their initial values
        pins : sequence of (int, array_like)
            (node, e) plane pins: (r x v) / |r x v| . e = 0 at that node (see asymptotePlanePin)
        objective : bool
            Add the delta-V objective: |v| after the departure burn + |v| before the capture burn + the flyby burns
            (the circular and capture speeds are constants, so they do not enter)
        epoch_box : float, optional
            Half width (model time) of a box around each free epoch's value in z0 (a trust region)

        Returns
        -------
        prob : asset_asrl.Solvers.OptimizationProblem
        """
        prob = ast.Solvers.OptimizationProblem()
        prob.setVars(np.asarray(z0, dtype=float))
        prob.setThreads(self.nthreads, self.nthreads)
        for _, _, fun, idx in self.arcs():
            prob.addEqualCon(fun, idx)
        rv = Args(6)
        r, v = rv.head3(), rv.tail3()
        apse = r.normalized().dot(v)  # radial velocity (km/s): zero at periapsis
        last = self.n - 1
        for k in range(self.n):
            i_rv = self.node_indices(k)[1:7]
            prob.addEqualCon(apse, i_rv)
            if k in (0, last):
                target = (r_departure if k == 0 else r_arrival) / SCALE_R
                prob.addEqualCon(r.norm() - target, i_rv)
            else:
                prob.addInequalCon(r_min[self.flybys.index(k)] / SCALE_R - r.norm(), i_rv)
                prob.addInequalCon(Args(2) * -1.0, self.burn_indices(k))  # dv+, dv- >= 0
        for k, e in pins:
            prob.addEqualCon(r.cross(v).normalized().dot(np.asarray(e, dtype=float)), self.node_indices(k)[1:7])
        if epoch_box is not None:
            for k in range(self.n):
                if k in fixed_epochs:
                    continue
                i = np.array([self.node_indices(k)[0]], dtype=np.int32)
                c = float(z0[i[0]])
                prob.addInequalCon(Args(1)[0] - (c + epoch_box), i)
                prob.addInequalCon((c - epoch_box) - Args(1)[0], i)
        for k in fixed_epochs:
            i = self.node_indices(k)[0]
            prob.addEqualCon(Args(1)[0] - float(z0[i]), np.array([i], dtype=np.int32))
        if objective:
            speed = Args(3).norm()
            prob.addObjective(speed, self.node_indices(0)[4:7])
            prob.addObjective(speed, self.node_indices(last)[4:7])
            for k in self.flybys:
                prob.addObjective(Args(2).sum(), self.burn_indices(k))
        return prob

    # ------------------------------------------------------------------ verification and output
    def _numericArcs(self, z):
        """Return (start state, end time, target state or None) of every arc, in time order per leg."""
        items = []
        for k in range(self.n - 1):
            times = self.patch_times(z, k)
            p = [z[self.patch_indices(k, i)] for i in range(self.m)]
            items.append((self._start(z, k, True), times[0], p[0]))
            for i in range(self.m - 1):
                items.append((np.r_[p[i], times[i]], times[i + 1], p[i + 1]))
            items.append((self._start(z, k + 1, False), times[-1], p[-1]))
        return items

    def defects(self, z, integrator=None):
        """
        Arc mismatches (propagated end minus patch point; 1000 km and km/s), by direct integration

        Parameters
        ----------
        z : np.ndarray
            Scaled variables
        integrator : ASSET integrator, optional
            Integrator to use instead of the chain's (e.g. a tighter one for verification)

        Returns
        -------
        d : np.ndarray, shape (n_arcs, 6)
        """
        integ = self.integrator if integrator is None else integrator
        items = self._numericArcs(z)
        ends = integ.integrate_parallel([a for a, _, _ in items], [t for _, t, _ in items], self.nthreads)
        d = np.array([np.asarray(e, dtype=float)[0:6] - tgt for e, (_, _, tgt) in zip(ends, items, strict=True)])
        return np.column_stack([d[:, 0:3] / self.r_scale, d[:, 3:6] / self.v_scale])

    def trajectory(self, z, n_per_arc=400, integrator=None):
        """
        Dense trajectory of every arc (model states [r, v, t] relative to the model's central body), in time order

        Parameters
        ----------
        z : np.ndarray
            Scaled variables
        n_per_arc : int
            Points per arc
        integrator : ASSET integrator, optional
            Integrator to use instead of the chain's

        Returns
        -------
        arcs : list of np.ndarray
            One per arc (the backward arc into each periapsis reversed to run forward in time)
        """
        integ = self.integrator if integrator is None else integrator
        arcs = []
        for j, (x0, tf, _) in enumerate(self._numericArcs(z)):
            a = np.asarray(integ.integrate_dense(x0, tf, n_per_arc))
            arcs.append(a[::-1] if (j + 1) % (self.m + 1) == 0 else a)
        return arcs


def solveFlybyChain(
    chain,
    nodes,
    r_departure,
    r_arrival,
    r_min,
    optimize=True,
    fixed_epochs=(),
    pins=(),
    tol=1.0e-6,
    max_iters=300,
    epoch_step=2.5,
    max_recenters=30,
    verbose=False,
):
    """
    Continuous chain near a seed (PSIOPT solve), then the minimum total delta-V chain (PSIOPT optimize)

    The optimization runs inside a trust region on the free epochs: boxes of +-epoch_step days around the current
    epochs (PSIOPT inequality constraints). When a box is active at a result, the boxes are re-centered there and the
    optimization repeats; it ends when none is active, so the result is the optimum without boxes.

    The objective is the speed after the departure burn plus the speed before the capture burn plus the flyby burns:
    with tangential burns from a circular parking orbit and into a capture orbit of fixed periapsis and eccentricity,
    that is the total delta-V up to constants.

    Parameters
    ----------
    chain : FlybyChain
    nodes : list of dict
        Seed nodes (e.g. from a patched-conic design)
    r_departure, r_arrival : float
        Periapsis radii of the first and last nodes (m)
    r_min : sequence of float
        Minimum periapsis radius of each flyby (m)
    optimize : bool
        Minimize the delta-V after the feasibility solve
    fixed_epochs : sequence of int
        Nodes whose epochs stay at the seed's values
    pins : sequence of (int, array_like)
        Plane pins (see FlybyChain.problem and asymptotePlanePin), e.g. of the departure and arrival hyperbolas
    tol : float
        PSIOPT equality constraint tolerance (scaled units: 1000 km and km/s)
    max_iters : int
        PSIOPT iteration limit
    epoch_step : float or None
        Trust region half width on the epochs (days); None optimizes without boxes in a single call
    max_recenters : int
        Maximum number of re-centered optimizations
    verbose : bool
        Print PSIOPT output

    Returns
    -------
    result : dict
        "seed" (packed seed variables), "z_feasible" and "feasible" (variables and nodes after the solve), "z" and
        "nodes" (final), "flags" (PSIOPT convergence flags: "solve", and "optimize" for the last optimization),
        "optimizations" (number of optimize calls), "converged" (every call converged and no box is active)
    """
    flags = {}
    z_seed = chain.pack(nodes)
    feas_prob = chain.problem(z_seed, r_departure, r_arrival, r_min, fixed_epochs, pins, objective=False)
    _configure(feas_prob, tol, max_iters, verbose)
    flags["solve"] = feas_prob.solve()
    z_feas = np.asarray(feas_prob.returnVars(), dtype=float)
    z = z_feas
    converged = flags["solve"] == ast.Solvers.ConvergenceFlags.CONVERGED
    calls = 0
    if optimize and converged:
        box = None if epoch_step is None else epoch_step * 86400.0 / chain.ode.tstar
        free = [chain.node_indices(k)[0] for k in range(chain.n) if k not in fixed_epochs]
        while True:
            opt_prob = chain.problem(z, r_departure, r_arrival, r_min, fixed_epochs, pins, objective=True,
                                     epoch_box=box)  # fmt: skip
            _configure(opt_prob, tol, max_iters, verbose)
            flags["optimize"] = opt_prob.optimize()
            calls += 1
            z_new = np.asarray(opt_prob.returnVars(), dtype=float)
            ok = flags["optimize"] == ast.Solvers.ConvergenceFlags.CONVERGED
            move = float(np.max(np.abs(z_new[free] - z[free]))) * chain.ode.tstar / 86400.0 if free else 0.0
            active = box is not None and move > 0.99 * epoch_step
            if verbose:
                print(f"[solveFlybyChain] optimization {calls}: {flags['optimize']}, largest epoch move {move:.3f} d"
                      + (", box active: re-centering" if active else ""))  # fmt: skip
            z = z_new
            if not ok or not active or calls > max_recenters:
                converged = ok and not active
                break
    return {"seed": z_seed, "z_feasible": z_feas, "feasible": chain.unpack(z_feas), "nodes": chain.unpack(z), "z": z,
            "flags": flags, "optimizations": calls, "converged": converged}  # fmt: skip


def _configure(prob, tol, max_iters, verbose):
    """Apply the PSIOPT settings of a chain problem."""
    opt = prob.optimizer
    opt.set_EContol(tol)
    opt.set_IContol(tol)
    opt.set_KKTtol(tol)
    opt.set_MaxIters(max_iters)
    opt.PrintLevel = 0 if verbose else 3
