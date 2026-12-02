import numpy as np
import pytest
from ase.build import add_adsorbate, fcc111, molecule

from adtherm.geometry_generation.coordinates import (AdsorbateReference,
                                                     CoordinateConverter,
                                                     SupercellNotFoundError,
                                                     primitive_surface_cell,
                                                     principal_axes)
from adtherm.geometry_generation.rotations import rotation_matrix

ANGLE_LOW = np.array([-np.pi, -np.pi / 2, -np.pi])


def _slab(size=(3, 3, 4)):
    slab = fcc111("Cu", size=size, vacuum=10.0)
    add_adsorbate(slab, "H", 1.5, "fcc")
    return slab, [len(slab) - 1]


def _random_coords(n, seed=0):
    rng = np.random.default_rng(seed)
    xyz = rng.uniform([0, 0, 15], [3, 3, 17], size=(n, 3))
    return np.hstack([xyz, rng.uniform(ANGLE_LOW, -ANGLE_LOW, size=(n, 3))])


# --- Surface cell -------------------------------------------------------


@pytest.mark.parametrize("size", [(2, 2, 3), (3, 3, 4), (4, 3, 3)])
def test_surface_cell_from_ase_metadata(size):
    slab, _ = _slab(size)
    expected = np.asarray(slab.cell)[:2, :2] / np.array(size[:2])[:, None]
    np.testing.assert_allclose(primitive_surface_cell(slab), expected)


def test_surface_cell_without_metadata_raises_with_instructions():
    slab, _ = _slab((3, 3, 4))
    slab.info.clear()
    with pytest.raises(SupercellNotFoundError, match=r"supercell=\(3, 3\)"):
        primitive_surface_cell(slab)


def test_surface_cell_without_metadata_uses_explicit_supercell():
    slab, _ = _slab((3, 3, 4))
    expected = primitive_surface_cell(slab)
    slab.info.clear()
    np.testing.assert_allclose(primitive_surface_cell(slab, (3, 3)),
                               expected)


@pytest.mark.parametrize("bad", [(3,), (3, 0), (3, 3, 3)])
def test_surface_cell_rejects_bad_supercell(bad):
    slab, _ = _slab((3, 3, 4))
    with pytest.raises(ValueError):
        primitive_surface_cell(slab, bad)


def test_surface_cell_explicit_supercell_overrides_metadata():
    slab, _ = _slab((2, 2, 3))
    cell = primitive_surface_cell(slab, supercell=(1, 1))
    np.testing.assert_allclose(cell, np.asarray(slab.cell)[:2, :2])


# --- Reference frame ----------------------------------------------------


def test_principal_axes_match_ase(methanol_minima):
    minima, _, idx = methanol_minima
    ads = minima[0][idx]
    ads.pbc = False
    pos = ads.positions - ads.get_center_of_mass()
    np.testing.assert_allclose(
        principal_axes(pos, ads.get_masses()),
        ads.get_moments_of_inertia(vectors=True)[1].T, atol=1e-12)


def test_reference_axes_are_right_handed(methanol_minima):
    minima, _, idx = methanol_minima
    axes = AdsorbateReference(minima[0], idx).principal_axes
    np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(axes), 1.0)


@pytest.mark.parametrize("angles", _random_coords(6, seed=4)[:, 3:])
def test_orientation_of_rotated_reference(methanol_minima, angles):
    """Rotating the reference by R(angles) is recovered as those angles."""
    minima, _, idx = methanol_minima
    ref = AdsorbateReference(minima[0], idx)
    pa = ref.principal_axes
    rotated = (pa @ rotation_matrix(*angles) @ pa.T @ ref.positions.T).T
    np.testing.assert_allclose(ref.orientation(rotated), angles, atol=1e-10)
    np.testing.assert_allclose(ref.orientation(ref.positions), 0,
                               atol=1e-12)


# --- Monatomic conversion -----------------------------------------------


def test_monatomic_coords_are_the_atom_position():
    slab, idx = _slab()
    conv = CoordinateConverter(AdsorbateReference(slab, idx))
    rigid = np.array([[0.25, 0.5, 13.0], [0.9, 0.1, 12.5]])
    pos = conv.to_cartesian(rigid)
    assert pos.shape == (2, 1, 3)
    np.testing.assert_allclose(pos[:, 0, :], rigid)
    np.testing.assert_allclose(conv.to_rigid(pos), rigid)
    np.testing.assert_allclose(conv.basis(rigid[0]), np.eye(3))


# --- Polyatomic conversion ----------------------------------------------


def test_reference_rebuilt_at_its_own_coords(methanol_minima):
    minima, _, idx = methanol_minima
    ref = AdsorbateReference(minima[0], idx)
    conv = CoordinateConverter(ref)
    coords = conv.to_rigid(minima[0].positions[idx][None])
    np.testing.assert_allclose(coords[0, :3], ref.com)
    np.testing.assert_allclose(coords[0, 3:], 0, atol=1e-12)
    np.testing.assert_allclose(conv.to_cartesian(coords)[0],
                               minima[0].positions[idx], atol=1e-12)


def test_polyatomic_round_trip(methanol_minima):
    minima, _, idx = methanol_minima
    conv = CoordinateConverter(AdsorbateReference(minima[0], idx))
    coords = _random_coords(20)
    np.testing.assert_allclose(conv.to_rigid(conv.to_cartesian(coords)),
                               coords, atol=1e-10)


def test_rigid_placement_keeps_internal_geometry(methanol_minima):
    minima, _, idx = methanol_minima
    conv = CoordinateConverter(AdsorbateReference(minima[0], idx))
    pos = conv.to_cartesian(_random_coords(5))
    ref = minima[0].positions[idx]
    ref_dist = np.linalg.norm(ref[:, None] - ref[None], axis=-1)
    for p in pos:
        np.testing.assert_allclose(
            np.linalg.norm(p[:, None] - p[None], axis=-1), ref_dist,
            atol=1e-12)


def test_template_reproduced_at_its_own_coords(methanol_minima):
    minima, _, idx = methanol_minima
    conv = CoordinateConverter(AdsorbateReference(minima[0], idx))
    positions = minima[1].positions[idx]
    template = conv.template(positions)
    coords = conv.to_rigid(positions[None])
    assert not np.allclose(coords[0, 3:], 0)
    np.testing.assert_allclose(template.angles, coords[0, 3:])
    np.testing.assert_allclose(conv.to_cartesian(coords, template)[0],
                               positions, atol=1e-12)


@pytest.mark.parametrize("which", [0, 1])
def test_basis_matches_finite_differences(methanol_minima, which):
    minima, _, idx = methanol_minima
    conv = CoordinateConverter(AdsorbateReference(minima[0], idx))
    template = conv.template(minima[which].positions[idx])
    q0 = conv.to_rigid(minima[which].positions[idx][None])[0]
    basis = conv.basis(q0, template)
    assert basis.shape == (3 * len(idx), 6)
    h = 1e-6
    for i in range(6):
        step = h * np.eye(6)[i]
        numeric = (conv.to_cartesian(q0 + step, template)
                   - conv.to_cartesian(q0 - step, template)) / (2 * h)
        np.testing.assert_allclose(basis[:, i], numeric.reshape(-1),
                                   atol=1e-7)


def test_adsorbate_split_across_cell_boundary(methanol_minima):
    """DFT codes wrap atoms into the cell; molecules are reassembled."""
    minima, _, idx = methanol_minima
    conv = CoordinateConverter(AdsorbateReference(minima[0], idx))
    coords = np.array([[0.05, 0.05, 16.0, 0.4, -0.3, 1.0]])
    pos = conv.to_cartesian(coords)
    split = pos.copy()
    split[0, :, :2] = np.mod(split[0, :, :2] @ np.linalg.inv(
        minima[0].cell[:2, :2]), 1.0) @ minima[0].cell[:2, :2]
    assert not np.allclose(split, pos)
    rigid = conv.to_rigid(split)
    np.testing.assert_allclose(rigid[0, 2:], coords[0, 2:], atol=1e-10)
    shift = np.linalg.solve(minima[0].cell[:2, :2].T,
                            rigid[0, :2] - coords[0, :2])
    np.testing.assert_allclose(shift, np.round(shift), atol=1e-10)


# --- Diatomic conversion ------------------------------------------------


def _co_converter(co_minima):
    minima, _, idx = co_minima
    return CoordinateConverter(AdsorbateReference(minima[0], idx))


def test_diatomic_frame_is_reproducible(co_minima):
    """First axis atom 0 -> 1, second from lab x, independent of eigh."""
    minima, _, idx = co_minima
    axes = AdsorbateReference(minima[0], idx).principal_axes
    np.testing.assert_allclose(axes, np.eye(3)[:, [2, 0, 1]], atol=1e-12)
    # A bond almost along x falls back to lab y for the second axis.
    slab = minima[0].copy()
    com = slab[idx].get_center_of_mass()
    slab.positions[idx] = com + np.array([[-0.6, 0.01, 0.0],
                                          [0.6, -0.01, 0.0]])
    axes = AdsorbateReference(slab, idx).principal_axes
    np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(axes), 1.0)
    assert abs(axes[:, 1] @ [1, 0, 0]) < 0.1


def test_diatomic_coords_round_trip(co_minima):
    conv = _co_converter(co_minima)
    assert conv.ndim == 5
    rng = np.random.default_rng(0)
    coords = np.hstack([
        rng.uniform([0, 0, 15], [3, 3, 17], size=(500, 3)),
        rng.uniform([-1.5, -np.pi], [1.5, np.pi], size=(500, 2))])
    np.testing.assert_allclose(conv.to_rigid(conv.to_cartesian(coords)),
                               coords, atol=1e-9)


def test_diatomic_every_bond_direction_round_trips(co_minima):
    """Geometry -> coords -> geometry for bonds pointing anywhere."""
    minima, _, idx = co_minima
    conv = _co_converter(co_minima)
    ref = conv.reference
    rng = np.random.default_rng(1)
    u = rng.normal(size=(500, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    bond = np.linalg.norm(ref.positions[1] - ref.positions[0])
    w = ref.masses / ref.masses.sum()
    geoms = np.stack([-w[1] * bond * u, w[0] * bond * u], axis=1)
    geoms += rng.uniform([0, 0, 15], [3, 3, 17], size=(500, 1, 3))
    coords = conv.to_rigid(geoms)
    assert np.all(np.abs(coords[:, 3]) <= np.pi / 2)
    assert np.all(np.abs(coords[:, 4]) <= np.pi)
    np.testing.assert_allclose(conv.to_cartesian(coords), geoms, atol=1e-12)
    # Swapping the atoms reverses the bond: a different orientation.
    swapped = conv.to_rigid(geoms[:, ::-1])
    assert np.all(np.linalg.norm(swapped[:, 3:] - coords[:, 3:], axis=1)
                  > 1e-3)


def test_diatomic_tilt_is_recovered(co_minima):
    minima, _, idx = co_minima
    conv = _co_converter(co_minima)
    beta, gamma = conv.to_rigid(minima[1].positions[idx][None])[0, 3:]
    # Bond direction in the reference frame (first axis = upright bond).
    np.testing.assert_allclose(np.cos(beta) * np.cos(gamma),
                               np.cos(np.radians(35)), atol=1e-12)


@pytest.mark.parametrize("which", [0, 1])
def test_diatomic_basis_matches_finite_differences(co_minima, which):
    minima, _, idx = co_minima
    conv = _co_converter(co_minima)
    template = conv.template(minima[which].positions[idx])
    q0 = conv.to_rigid(minima[which].positions[idx][None])[0]
    np.testing.assert_allclose(conv.to_cartesian(q0, template)[0],
                               minima[which].positions[idx], atol=1e-12)
    basis = conv.basis(q0, template)
    assert basis.shape == (6, 5)
    h = 1e-6
    for i in range(5):
        step = h * np.eye(5)[i]
        numeric = (conv.to_cartesian(q0 + step, template)
                   - conv.to_cartesian(q0 - step, template)) / (2 * h)
        np.testing.assert_allclose(basis[:, i], numeric.reshape(-1),
                                   atol=1e-7)


# --- Special shapes and best-fit orientation ---------------------------


def _molecule_on_cu(name, size=(3, 3, 3)):
    slab = fcc111("Cu", size=size, vacuum=10.0)
    n = len(slab)
    add_adsorbate(slab, molecule(name), 3.0, "ontop")
    idx = list(range(n, len(slab)))
    if name == "CH3":  # adsorbed methyl is pyramidal (C3v)
        slab.positions[idx[1:], 2] += 0.35
    return slab, idx


def _lab_rotation(rng):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = rng.uniform(0, 2 * np.pi)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


SHAPES = [("H2CO", 6), ("CH3", 6), ("NH3", 6), ("CH4", 6), ("C6H6", 6),
          ("CO2", 5)]


@pytest.mark.parametrize("name,ndim", SHAPES, ids=[s[0] for s in SHAPES])
def test_rigid_copies_of_any_shape_round_trip(name, ndim):
    """Planar, symmetric-top, spherical-top and linear adsorbates."""
    slab, idx = _molecule_on_cu(name)
    conv = CoordinateConverter(AdsorbateReference(slab, idx))
    assert conv.ndim == ndim
    rng = np.random.default_rng(0)
    ref = conv.reference.positions
    for _ in range(50):
        x = ref @ _lab_rotation(rng).T + rng.uniform([0, 0, 15],
                                                     [3, 3, 17])
        np.testing.assert_allclose(conv.to_cartesian(conv.to_rigid(x[None])),
                                   x[None], atol=1e-10)


@pytest.mark.parametrize("name", ["CH3", "NH3", "CH4", "CH3OH"])
def test_distorted_copies_get_the_best_fit_orientation(name):
    slab, idx = _molecule_on_cu(name)
    ref = AdsorbateReference(slab, idx)
    pa = ref.principal_axes
    rng = np.random.default_rng(1)
    for _ in range(50):
        angles = rng.uniform(ANGLE_LOW, -ANGLE_LOW)
        true = rotation_matrix(*angles)
        x = (pa @ true @ pa.T @ ref.positions.T).T
        x = x + rng.normal(scale=0.03, size=x.shape)
        x -= ref.masses @ x / ref.masses.sum()
        found = rotation_matrix(*ref.orientation(x))
        error = np.degrees(np.arccos(np.clip(
            (np.trace(found @ true.T) - 1) / 2, -1, 1)))
        assert error < 10.0


def test_best_fit_rotation_matches_numerical_position_fit(methanol_minima):
    """Kabsch = minimising the mass-weighted position mismatch over the
    Euler angles, as a least-squares fit would."""
    from scipy.optimize import minimize
    minima, _, idx = methanol_minima
    ref = AdsorbateReference(minima[0], idx)
    conv = CoordinateConverter(ref)
    x = conv.unwrap(minima[1].positions[idx][None])[0]
    x -= ref.masses @ x / ref.masses.sum()
    pa = ref.principal_axes

    def mismatch(angles):
        built = (pa @ rotation_matrix(*angles) @ pa.T @ ref.positions.T).T
        return ref.masses @ np.sum((built - x) ** 2, axis=1)

    angles = ref.orientation(x)
    fit = minimize(mismatch, angles + 0.2, method="BFGS",
                   options={"gtol": 1e-12})
    assert mismatch(angles) <= fit.fun + 1e-10
    np.testing.assert_allclose(rotation_matrix(*fit.x),
                               rotation_matrix(*angles), atol=1e-5)


@pytest.mark.parametrize("name", ["NH3", "CH4", "C6H6", "CH3OH"])
def test_reference_frame_is_reproducible(name):
    """The frame depends only on the reference geometry: not on eigh's
    signs or its choice within degenerate axes."""
    slab, idx = _molecule_on_cu(name)
    ref = AdsorbateReference(slab, idx)
    axes = ref.principal_axes
    np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(axes), 1.0)
    shifted = slab.copy()
    shifted.positions[idx] += [0.37, -0.21, 0.05]
    np.testing.assert_allclose(AdsorbateReference(shifted, idx)
                               .principal_axes, axes, atol=1e-10)


def test_large_adsorbate_is_unwrapped_through_bonds():
    """Benzene spans more than half of a 3x3 Cu(111) cell from any atom."""
    slab, idx = _molecule_on_cu("C6H6")
    conv = CoordinateConverter(AdsorbateReference(slab, idx))
    whole = slab.positions[idx]
    np.testing.assert_allclose(conv.unwrap(whole[None])[0], whole,
                               atol=1e-12)
    wrapped = slab.copy()
    wrapped.wrap()
    split = wrapped.positions[idx]
    assert not np.allclose(split, whole)
    rejoined = conv.unwrap(split[None])[0]
    np.testing.assert_allclose(rejoined - rejoined[0], whole - whole[0],
                               atol=1e-10)
