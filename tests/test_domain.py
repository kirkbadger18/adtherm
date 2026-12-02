import numpy as np
import pytest
from ase.build import fcc111

from adtherm.geometry_generation.coordinates import primitive_surface_cell
from adtherm.geometry_generation.domain import RigidCoordDomain
from adtherm.geometry_generation.rotations import rotation_matrix

SLAB = fcc111("Cu", size=(3, 3, 4), vacuum=10.0)
CELL = primitive_surface_cell(SLAB)


def _domain(n_atoms=1, z=(1.0, 3.0)):
    return RigidCoordDomain(list(range(n_atoms)), z, CELL)


@pytest.mark.parametrize("n_atoms,ndim", [(1, 3), (2, 5), (3, 6), (6, 6)])
def test_dimensions(n_atoms, ndim):
    domain = _domain(n_atoms)
    assert domain.N_dimensions == ndim
    assert len(domain.coordinate_names()) == ndim
    assert domain.box_lower_bounds().shape == (ndim,)
    assert domain.box_lower_bounds()[2] == 1.0
    assert domain.box_upper_bounds()[2] == 3.0


def test_coordinate_names():
    assert _domain(1).coordinate_names() == ["x", "y", "z"]
    assert _domain(2).coordinate_names() == ["x", "y", "z", "beta", "gamma"]
    assert _domain(4).coordinate_names() == ["x", "y", "z", "alpha", "beta",
                                             "gamma"]


def test_diatomic_angle_bounds():
    domain = _domain(2)
    np.testing.assert_allclose(domain.box_lower_bounds()[3:],
                               [-np.pi / 2, -np.pi])
    np.testing.assert_allclose(domain.box_upper_bounds()[3:],
                               [np.pi / 2, np.pi])


def test_diatomic_same_geometry_compares_bond_direction():
    domain = _domain(2)
    a = np.array([0.3, 0.4, 2.0, 0.5, 1.0])
    assert domain.same_geometry(a, a + [*CELL[1], 0, 0, 0])
    assert not domain.same_geometry(a, a + [0, 0, 0, 0.01, 0])
    assert not domain.same_geometry(a, a + [0, 0, 0, 0, 0.01])


def test_rejects_inverted_z_bounds():
    with pytest.raises(ValueError):
        _domain(1, (3.0, 1.0))


def test_matches_original_hexagonal_formula():
    """Old code: vx = (L/3, 0), vy = (L/6, sqrt(3) L / 6) for a 3x3 slab."""
    length = SLAB.cell.cellpar()[0] / 3.0
    old = np.array([[length, 0.0],
                    [0.5 * length, np.sqrt(3) * length / 2]])
    ab = np.array([[0.3, 0.7], [1.2, -0.4]])
    np.testing.assert_allclose(_domain().frac_to_xy(ab), ab @ old)


def test_frac_xy_round_trip():
    domain = _domain()
    ab = np.random.default_rng(0).uniform(-2, 2, size=(20, 2))
    np.testing.assert_allclose(domain.xy_to_frac(domain.frac_to_xy(ab)), ab)


def test_wrap_moves_xy_into_cell_by_lattice_vectors():
    domain = _domain()
    coords = np.random.default_rng(1).uniform(-8, 8, size=(50, 3))
    wrapped = domain.wrap(coords)
    ab = domain.xy_to_frac(wrapped[:, :2])
    assert np.all((ab >= 0) & (ab < 1))
    shift = domain.xy_to_frac(coords[:, :2] - wrapped[:, :2])
    np.testing.assert_allclose(shift, np.round(shift), atol=1e-12)
    np.testing.assert_array_equal(wrapped[:, 2], coords[:, 2])


def test_wrap_leaves_angles_and_input_alone():
    domain = _domain(3)
    coords = np.array([[9.0, -4.0, 2.0, 3.0, 1.0, -3.0]])
    wrapped = domain.wrap(coords)
    np.testing.assert_array_equal(coords,
                                  [[9.0, -4.0, 2.0, 3.0, 1.0, -3.0]])
    np.testing.assert_array_equal(wrapped[0, 2:], coords[0, 2:])


def test_box_to_rigid_maps_unit_square_onto_cell():
    domain = _domain(3)
    box = np.array([[0.0, 0.0, 2.0, 0.1, 0.2, 0.3],
                    [1.0, 1.0, 2.5, -0.1, -0.2, -0.3]])
    rigid = domain.box_to_rigid(box)
    np.testing.assert_allclose(rigid[0, :2], 0)
    np.testing.assert_allclose(rigid[1, :2], CELL[0] + CELL[1])
    np.testing.assert_array_equal(rigid[:, 2:], box[:, 2:])


def test_is_inside_checks_z_only():
    domain = _domain()
    coords = np.array([[50.0, -9.0, 2.0],
                       [0.5, 0.5, 0.9],
                       [0.5, 0.5, 3.1]])
    np.testing.assert_array_equal(domain.is_inside(coords),
                                  [True, False, False])


def test_same_geometry():
    domain = _domain(3)
    a = np.array([0.3, 0.4, 2.0, 0.5, -0.2, 1.0])
    b = a.copy()
    b[:2] += 2 * CELL[0] - CELL[1]
    assert domain.same_geometry(a, b)
    # An equivalent set of Euler angles is the same orientation.
    c = a.copy()
    c[3:] = [a[3] + np.pi, np.pi - a[4], a[5] + np.pi]
    np.testing.assert_allclose(rotation_matrix(*c[3:]),
                               rotation_matrix(*a[3:]), atol=1e-12)
    assert domain.same_geometry(a, c)
    d = a.copy()
    d[4] += 0.01
    assert not domain.same_geometry(a, d)
    e = a.copy()
    e[2] += 0.01
    assert not domain.same_geometry(a, e)
