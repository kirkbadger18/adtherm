"""Rotation matrices for the rigid-body Euler angles.

The convention is that of the original AdTherm ``functions.py`` (and of the
AdTherm paper's SI): ``R = R1(gamma) @ R2(beta) @ R0(alpha)`` acting in the
reference adsorbate's principal-axis frame, where

* ``R0(alpha)`` rotates about the first principal axis,
* ``R2(beta)`` rotates about the third principal axis,
* ``R1(gamma)`` rotates about the second principal axis by ``-gamma``.

Positions are rotated as ``x' = P @ R @ P.T @ x``, where the columns of ``P``
are the principal axes and ``x`` is relative to the COM. With
``alpha, gamma`` in [-pi, pi] and ``beta`` in [-pi/2, pi/2] every rotation
has a unique set of angles (except at ``beta = +-pi/2``).
"""

import numpy as np


def _r0(alpha):
    c, s = np.cos(alpha), np.sin(alpha)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _r1(gamma):
    c, s = np.cos(gamma), np.sin(gamma)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def _r2(beta):
    c, s = np.cos(beta), np.sin(beta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _dr0(alpha):
    c, s = np.cos(alpha), np.sin(alpha)
    return np.array([[0, 0, 0], [0, -s, -c], [0, c, -s]])


def _dr1(gamma):
    c, s = np.cos(gamma), np.sin(gamma)
    return np.array([[-s, 0, -c], [0, 0, 0], [c, 0, -s]])


def _dr2(beta):
    c, s = np.cos(beta), np.sin(beta)
    return np.array([[-s, -c, 0], [c, -s, 0], [0, 0, 0]])


def rotation_matrix(alpha, beta, gamma) -> np.ndarray:
    return _r1(gamma) @ _r2(beta) @ _r0(alpha)


def rotation_matrix_derivatives(alpha, beta, gamma):
    """Return (dR/dalpha, dR/dbeta, dR/dgamma)."""
    r0, r1, r2 = _r0(alpha), _r1(gamma), _r2(beta)
    d_alpha = r1 @ r2 @ _dr0(alpha)
    d_beta = r1 @ _dr2(beta) @ r0
    d_gamma = _dr1(gamma) @ r2 @ r0
    return d_alpha, d_beta, d_gamma


def full_angles(angles) -> np.ndarray:
    """(alpha, beta, gamma) from three angles, or from the (beta, gamma) of
    a diatomic, whose spin about its own bond is dropped (alpha = 0)."""
    angles = np.asarray(angles, dtype=float)
    return angles if len(angles) == 3 else np.concatenate([[0.0], angles])


def euler_angles(rotation) -> np.ndarray:
    """Inverse of ``rotation_matrix``: (alpha, beta, gamma) of a rotation.

    Returns the unique angles with ``alpha, gamma`` in [-pi, pi] and
    ``beta`` in [-pi/2, pi/2]; the original code found the same angles by a
    least-squares search over that domain. From ``R = R1 R2 R0``:
    ``R[1,0] = sin(beta)``, ``R[0,0], R[2,0] = cos(beta) (cos, sin)(gamma)``
    and ``R[1,1], R[1,2] = cos(beta) (cos, -sin)(alpha)``.
    """
    r = np.asarray(rotation, dtype=float)
    beta = np.arctan2(r[1, 0], np.hypot(r[0, 0], r[2, 0]))
    gamma = np.arctan2(r[2, 0], r[0, 0])
    alpha = np.arctan2(-r[1, 2], r[1, 1])
    return np.array([alpha, beta, gamma])
