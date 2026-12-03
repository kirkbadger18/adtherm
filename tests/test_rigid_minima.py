import numpy as np
import pytest
from ase.build import add_adsorbate, fcc111

from adtherm.geometry_generation.coordinates import (AdsorbateReference,
                                                     CoordinateConverter,
                                                     primitive_surface_cell)
from adtherm.geometry_generation.domain import RigidCoordDomain
from adtherm.geometry_generation.rigid_minima import (RigidMinima,
                                                      floor_frequencies,
                                                      frequencies,
                                                      project_hessian)


def _h_on_cu(site):
    slab = fcc111("Cu", size=(3, 3, 4), vacuum=10.0)
    add_adsorbate(slab, "H", 1.5, site)
    return slab


def _rigid_minima(minima, hessians, idx):
    conv = CoordinateConverter(AdsorbateReference(minima[0], idx))
    domain = RigidCoordDomain(idx, (0.0, 30.0),
                              primitive_surface_cell(minima[0]))
    return RigidMinima(minima, hessians, idx, conv, domain), conv, domain


def test_monatomic_coords_are_wrapped_positions():
    minima = [_h_on_cu("ontop"), _h_on_cu("fcc")]
    hessians = [np.diag([1.0, 2.0, 3.0]), 2 * np.eye(3)]
    rm, _, domain = _rigid_minima(minima, hessians, [36])
    assert rm.rigid_coords.shape == (2, 3)
    for coord, minimum in zip(rm.rigid_coords, minima):
        shift = domain.xy_to_frac(coord[:2] - minimum.positions[36, :2])
        np.testing.assert_allclose(shift, np.round(shift), atol=1e-10)
        assert np.isclose(coord[2], minimum.positions[36, 2])
    # Cartesian rigid coordinates: the monatomic rigid Hessian is H itself.
    for rigid, h in zip(rm.rigid_hessians, hessians):
        np.testing.assert_allclose(rigid, h)


def test_polyatomic_minima(methanol_minima):
    minima, hessians, idx = methanol_minima
    rm, conv, _ = _rigid_minima(minima, hessians, idx)
    assert rm.rigid_coords.shape == (2, 6)
    np.testing.assert_allclose(rm.rigid_coords[0, 3:], 0, atol=1e-12)
    assert not np.allclose(rm.rigid_coords[1, 3:], 0)
    for k, minimum in enumerate(minima):
        template = rm.templates[k]
        np.testing.assert_allclose(template.angles, rm.rigid_coords[k, 3:])
        coord = rm.rigid_coords[k].copy()
        coord[:3] = template.com
        np.testing.assert_allclose(conv.to_cartesian(coord, template)[0],
                                   minimum.positions[idx], atol=1e-12)


def test_rigid_hessians_use_each_minimum_basis(methanol_minima):
    minima, hessians, idx = methanol_minima
    rm, conv, _ = _rigid_minima(minima, hessians, idx)
    for k in range(2):
        basis = conv.basis(rm.rigid_coords[k], rm.templates[k])
        np.testing.assert_allclose(rm.rigid_hessians[k],
                                   project_hessian(hessians[k], basis))
        assert np.all(np.linalg.eigvalsh(rm.rigid_hessians[k]) > 0)


def test_symmetry_equivalent_minima_have_equal_translational_stiffness(
        methanol_minima):
    """An isotropic Cartesian Hessian gives the same x, y, z block for any
    orientation (the basis translation columns are unit translations)."""
    minima, hessians, idx = methanol_minima
    rm, _, _ = _rigid_minima(minima, [hessians[0], hessians[0]], idx)
    np.testing.assert_allclose(rm.rigid_hessians[0][:3, :3],
                               rm.rigid_hessians[1][:3, :3])
    np.testing.assert_allclose(rm.rigid_hessians[0][:3, :3],
                               3.0 * len(idx) * np.eye(3))


def test_rejects_wrong_hessian_shape():
    slab = _h_on_cu("fcc")
    with pytest.raises(ValueError):
        _rigid_minima([slab], [np.eye(6)], [36])


def test_rejects_wrong_hessian_count():
    slab = _h_on_cu("fcc")
    with pytest.raises(ValueError):
        _rigid_minima([slab], [np.eye(3), np.eye(3)], [36])


# --- Frequency floor ----------------------------------------------------


def _hessian_with_modes(seed=0):
    """A random symmetric 6x6 Hessian (2 atoms) with a negative mode."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    return q @ np.diag([-0.02, 1e-6, 0.3, 1.0, 2.0, 4.0]) @ q.T


def test_frequencies_match_ase():
    from ase import Atoms
    from ase.vibrations import VibrationsData
    atoms = Atoms("CO", positions=[(0, 0, 0), (0, 0, 1.2)])
    hessian = _hessian_with_modes()
    ase_freqs = VibrationsData.from_2d(atoms, hessian).get_frequencies()
    expected = np.where(np.abs(ase_freqs.imag) > 0, -np.abs(ase_freqs.imag),
                        ase_freqs.real)
    np.testing.assert_allclose(np.sort(frequencies(hessian,
                                                   atoms.get_masses())),
                               np.sort(expected), rtol=1e-8, atol=1e-6)


def test_floor_raises_only_low_modes():
    masses = np.array([12.0, 16.0])
    hessian = _hessian_with_modes()
    before = frequencies(hessian, masses)
    floored, raised = floor_frequencies(hessian, masses, 10.0)
    after = frequencies(floored, masses)
    assert np.sum(before < 10.0) == 2
    np.testing.assert_allclose(np.sort(raised), np.sort(before[before < 10]))
    np.testing.assert_allclose(after[:2], 10.0, rtol=1e-8)
    np.testing.assert_allclose(after[2:], before[2:], rtol=1e-8)
    np.testing.assert_allclose(floored, floored.T)


def test_floor_leaves_stiff_hessians_unchanged():
    masses = np.array([1.0])
    hessian = np.diag([1.0, 2.0, 5.0])
    floored, raised = floor_frequencies(hessian, masses, 10.0)
    assert floored is hessian
    assert len(raised) == 0


def test_imaginary_mode_is_floored_with_warning():
    slab = _h_on_cu("fcc")
    hessian = np.diag([-0.05, 1.0, 5.0])
    with pytest.warns(UserWarning, match=r"Minimum 0: raised 1 mode.*i"):
        rm, _, _ = _rigid_minima_floored([slab], [hessian], [36], 10.0)
    assert len(rm.raised_frequencies[0]) == 1
    assert rm.raised_frequencies[0][0] < 0
    assert np.all(np.linalg.eigvalsh(rm.rigid_hessians[0]) > 0)
    np.testing.assert_allclose(rm.rigid_hessians[0][1:, 1:],
                               np.diag([1.0, 5.0]))
    np.testing.assert_array_equal(rm.hessians_3N[0], hessian)


def _rigid_minima_floored(minima, hessians, idx, min_frequency):
    conv = CoordinateConverter(AdsorbateReference(minima[0], idx))
    domain = RigidCoordDomain(idx, (0.0, 30.0),
                              primitive_surface_cell(minima[0]))
    rm = RigidMinima(minima, hessians, idx, conv, domain, min_frequency)
    return rm, conv, domain


def test_shape_rmsd_is_small_for_matching_minima(methanol_minima):
    minima, hessians, idx = methanol_minima
    rm, _, _ = _rigid_minima(minima, hessians, idx)
    assert rm.shape_rmsd[0] < 1e-10
    assert 0 < rm.shape_rmsd[1] < 0.05


def test_warns_when_atoms_are_listed_in_another_order(methanol_minima):
    minima, hessians, idx = methanol_minima
    swapped = minima[1].copy()
    swapped.positions[[idx[0], idx[1]]] = swapped.positions[[idx[1], idx[0]]]
    with pytest.warns(UserWarning, match="same order"):
        rm, _, _ = _rigid_minima([minima[0], swapped], hessians, idx)
    assert rm.shape_rmsd[1] > 0.2
