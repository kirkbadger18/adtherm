import numpy as np
import pytest
from scipy.optimize import least_squares

from adtherm.geometry_generation.rotations import (euler_angles,
                                                   rotation_matrix,
                                                   rotation_matrix_derivatives)

LOWER = np.array([-np.pi, -np.pi / 2, -np.pi])
UPPER = -LOWER
ANGLES = np.random.default_rng(3).uniform(LOWER, UPPER, size=(10, 3))


@pytest.mark.parametrize("angles", ANGLES)
def test_rotation_is_proper_orthogonal(angles):
    rot = rotation_matrix(*angles)
    np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(rot), 1.0)


def test_zero_angles_is_identity():
    np.testing.assert_allclose(rotation_matrix(0, 0, 0), np.eye(3))


def test_matches_si_convention():
    """R = Ry(gamma) Rz(beta) Rx(alpha), with Ry's sines as in the SI."""
    a, b, g = 0.3, -0.7, 1.9
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)],
                   [0, np.sin(a), np.cos(a)]])
    rz = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0],
                   [0, 0, 1]])
    ry = np.array([[np.cos(g), 0, -np.sin(g)], [0, 1, 0],
                   [np.sin(g), 0, np.cos(g)]])
    np.testing.assert_allclose(rotation_matrix(a, b, g), ry @ rz @ rx)


@pytest.mark.parametrize("angles", ANGLES)
def test_derivatives_match_finite_differences(angles):
    h = 1e-6
    analytic = rotation_matrix_derivatives(*angles)
    for i in range(3):
        step = np.zeros(3)
        step[i] = h
        numeric = (rotation_matrix(*(angles + step))
                   - rotation_matrix(*(angles - step))) / (2 * h)
        np.testing.assert_allclose(analytic[i], numeric, atol=1e-8)


@pytest.mark.parametrize("angles", ANGLES)
def test_euler_angles_inverts_rotation_matrix(angles):
    np.testing.assert_allclose(euler_angles(rotation_matrix(*angles)),
                               angles, atol=1e-12)


def test_euler_angles_canonicalises_out_of_range_angles():
    angles = np.array([2.5, 2.0, -3.0])  # beta beyond pi/2
    recovered = euler_angles(rotation_matrix(*angles))
    assert np.all((recovered >= LOWER) & (recovered <= UPPER))
    np.testing.assert_allclose(rotation_matrix(*recovered),
                               rotation_matrix(*angles), atol=1e-12)


@pytest.mark.parametrize("angles", ANGLES[:5])
def test_euler_angles_match_original_least_squares_search(angles):
    """The original code solved R(x) = R by bounded least squares."""
    target = rotation_matrix(*angles)
    fit = least_squares(lambda x: (rotation_matrix(*x) - target).ravel(),
                        np.zeros(3), method="dogbox", bounds=(LOWER, UPPER),
                        xtol=1e-15, ftol=1e-15, gtol=1e-15)
    np.testing.assert_allclose(euler_angles(target), fit.x, atol=1e-6)
