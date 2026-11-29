"""
frames.py

Frame transformations between the CR3BP rotating frame and inertial frames. Pure numpy, no ASSET dependency.

CR3BP states are non-dimensional and barycentric, [x, y, z, vx, vy, vz], with P1 at [-mu, 0, 0] and P2 at [1-mu, 0, 0].

Two frame transformations are provided:

1. Idealized (circular) CR3BP: the rotating frame turns at a constant unit rate about +z of a non-dimensional inertial
   frame, theta = theta0 + t.
2. Ephemeris (instantaneous) rotating frame: x_hat points from P1 to the actual P2 position, z_hat along the P2 orbital
   angular momentum, and the frame pulsates with the actual P1-P2 distance l(t) and rotates at the instantaneous rate
   theta_dot = |r x v| / l^2. Lengths are scaled by l(t) and time by 1 / theta_dot, so a CR3BP state maps to a
   dimensional P1-centered inertial state whose P2-relative geometry is preserved. The precession of z_hat (from
   perturbations of the P2 orbit) is neglected in the velocity transformation, which is exact for Keplerian P2 motion
   and is the standard approximation used to seed ephemeris corrections with CR3BP solutions.

Functions
---------
cr3bpRotatingToInertial    : CR3BP rotating states to the idealized non-dimensional inertial frame
cr3bpInertialToRotating    : idealized non-dimensional inertial states to the CR3BP rotating frame
instantaneousRotatingFrame : rotation matrix, distance, distance rate, and rotation rate from a P2 state relative to P1
cr3bpToEphemeris           : CR3BP rotating state to a dimensional P1-centered inertial state (ephemeris frame)
ephemerisToCr3bp           : dimensional P1-centered inertial state to the CR3BP rotating frame (ephemeris frame)
mirrorTrajectory           : mirror image of a trajectory under the CR3BP symmetry (x, -y, z, -vx, vy, -vz, -t)

With times = 0 (and theta0 = 0), cr3bpRotatingToInertial returns each state's position relative to the chosen primary
and its inertial velocity, both expressed in the rotating axes at that instant.
"""

import numpy as np

Z_HAT = np.array([0.0, 0.0, 1.0])


def _rotZ(vec, theta):
    """Rotate each row of vec (n, 3) about +z by the matching angle theta (n,)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.column_stack([c * vec[:, 0] - s * vec[:, 1], s * vec[:, 0] + c * vec[:, 1], vec[:, 2]])


def _zCross(vec):
    """Row-wise z_hat x vec for vec (n, 3)."""
    return np.column_stack([-vec[:, 1], vec[:, 0], np.zeros(len(vec))])


def _center(mu, center):
    centers = {"barycenter": np.zeros(3), "P1": np.array([-mu, 0.0, 0.0]), "P2": np.array([1.0 - mu, 0.0, 0.0])}
    if center not in centers:
        raise ValueError(f"center must be one of {list(centers)}")
    return centers[center]


def cr3bpRotatingToInertial(states, times, mu, center="P1", theta0=0.0):
    """
    Transform CR3BP rotating states to the idealized non-dimensional inertial frame

    Parameters
    ----------
    states : array_like
        Shape (6,) or (n, 6+) non-dimensional rotating states (extra columns such as time are ignored)
    times : float or array_like
        Non-dimensional time(s) of the states
    mu : float
        CR3BP mass ratio
    center : str
        Origin of the inertial frame: "P1", "P2", or "barycenter"
    theta0 : float
        Angle of the rotating x-axis in the inertial frame at t = 0 (rad)

    Returns
    -------
    inertial : np.ndarray
        Inertial states with the same leading shape as states, 6 columns
    """
    was_1d = np.asarray(states).ndim == 1
    states = np.atleast_2d(np.asarray(states, dtype=float))
    times = np.broadcast_to(np.asarray(times, dtype=float), (states.shape[0],))
    s = states[:, 0:3] - _center(mu, center)
    theta = theta0 + times
    out = np.column_stack([_rotZ(s, theta), _rotZ(states[:, 3:6] + _zCross(s), theta)])
    return out[0] if was_1d else out


def cr3bpInertialToRotating(states, times, mu, center="P1", theta0=0.0):
    """
    Transform idealized non-dimensional inertial states to the CR3BP rotating frame

    Parameters
    ----------
    states : array_like
        Shape (6,) or (n, 6+) non-dimensional inertial states (extra columns are ignored)
    times : float or array_like
        Non-dimensional time(s) of the states
    mu : float
        CR3BP mass ratio
    center : str
        Origin of the inertial frame: "P1", "P2", or "barycenter"
    theta0 : float
        Angle of the rotating x-axis in the inertial frame at t = 0 (rad)

    Returns
    -------
    rotating : np.ndarray
        Barycentric rotating states, 6 columns
    """
    was_1d = np.asarray(states).ndim == 1
    states = np.atleast_2d(np.asarray(states, dtype=float))
    times = np.broadcast_to(np.asarray(times, dtype=float), (states.shape[0],))
    theta = -(theta0 + times)
    s = _rotZ(states[:, 0:3], theta)
    out = np.column_stack([s + _center(mu, center), _rotZ(states[:, 3:6], theta) - _zCross(s)])
    return out[0] if was_1d else out


def instantaneousRotatingFrame(r_p2, v_p2):
    """
    Instantaneous rotating frame defined by the P2 state relative to P1

    Parameters
    ----------
    r_p2 : array_like
        Position of P2 relative to P1 (dimensional, inertial)
    v_p2 : array_like
        Velocity of P2 relative to P1

    Returns
    -------
    C, dist, dist_dot, theta_dot : tuple
        C is the 3x3 matrix whose columns are x_hat, y_hat, z_hat expressed in the inertial frame. dist is the P1-P2
        distance l, dist_dot its rate, and theta_dot the instantaneous rotation rate |r x v| / l^2.
    """
    r_p2 = np.asarray(r_p2, dtype=float)
    v_p2 = np.asarray(v_p2, dtype=float)
    dist = np.linalg.norm(r_p2)
    h = np.cross(r_p2, v_p2)
    x_hat = r_p2 / dist
    z_hat = h / np.linalg.norm(h)
    y_hat = np.cross(z_hat, x_hat)
    C = np.column_stack([x_hat, y_hat, z_hat])
    return C, dist, np.dot(r_p2, v_p2) / dist, np.linalg.norm(h) / dist**2


def cr3bpToEphemeris(state, mu, r_p2, v_p2):
    """
    Map a CR3BP rotating state to a dimensional P1-centered inertial state using the actual P2 state

    Position: r = l C (rho - rho_P1). Velocity: v = l_dot C s + l theta_dot C (z_hat x s + s') with s = rho - rho_P1.

    Parameters
    ----------
    state : array_like
        Non-dimensional barycentric CR3BP rotating state (first 6 entries used)
    mu : float
        CR3BP mass ratio
    r_p2 : array_like
        P2 position relative to P1 at the epoch of the state (dimensional, inertial)
    v_p2 : array_like
        P2 velocity relative to P1 at the epoch of the state

    Returns
    -------
    inertial : np.ndarray
        Dimensional P1-centered inertial state [r, v] in the units of r_p2 and v_p2
    """
    state = np.asarray(state, dtype=float)
    C, dist, dist_dot, theta_dot = instantaneousRotatingFrame(r_p2, v_p2)
    s = state[0:3] - np.array([-mu, 0.0, 0.0])
    r = dist * C @ s
    v = dist_dot * C @ s + dist * theta_dot * C @ (np.cross(Z_HAT, s) + state[3:6])
    return np.concatenate([r, v])


def ephemerisToCr3bp(state, mu, r_p2, v_p2):
    """
    Map a dimensional P1-centered inertial state to the CR3BP rotating frame using the actual P2 state

    Inverse of cr3bpToEphemeris.

    Parameters
    ----------
    state : array_like
        Dimensional P1-centered inertial state [r, v] (first 6 entries used)
    mu : float
        CR3BP mass ratio
    r_p2 : array_like
        P2 position relative to P1 at the epoch of the state
    v_p2 : array_like
        P2 velocity relative to P1 at the epoch of the state

    Returns
    -------
    rotating : np.ndarray
        Non-dimensional barycentric CR3BP rotating state
    """
    state = np.asarray(state, dtype=float)
    C, dist, dist_dot, theta_dot = instantaneousRotatingFrame(r_p2, v_p2)
    s = C.T @ state[0:3] / dist
    s_dot = (C.T @ state[3:6] - dist_dot * s) / (dist * theta_dot) - np.cross(Z_HAT, s)
    return np.concatenate([s + np.array([-mu, 0.0, 0.0]), s_dot])


def mirrorTrajectory(traj):
    """
    Mirror image of a trajectory under the CR3BP symmetry (x, y, z, vx, vy, vz, t) -> (x, -y, z, -vx, vy, -vz, -t)

    The mirror image of a solution flown backward in time is also a solution, e.g. an L1 -> L2 connection below the
    x-axis maps to an L2 -> L1 connection above it.

    Parameters
    ----------
    traj : array_like
        Shape (n, 6) states, or (n, 7) ASSET states with time in the last column, in time order

    Returns
    -------
    mirrored : np.ndarray
        Mirrored states in time order. With a time column, time runs from the original trajectory's start time.
    """
    traj = np.asarray(traj, dtype=float)
    out = traj[::-1].copy()
    out[:, [1, 3, 5]] *= -1.0
    if traj.shape[1] > 6:
        out[:, 6] = traj[0, 6] + traj[-1, 6] - out[:, 6]
    return out
