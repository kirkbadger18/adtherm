"""Tests for the Generator: construction, sampling, converting, writing."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import add_adsorbate, fcc111
from ase.io import read
from ase.units import kB

from adtherm.geometry_generation import Generator


def _build_system(adsorbate: Atoms):
    """Return (minimum, adsorbate_indices) for an adsorbate on Cu(111)."""
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=10.0)
    n_slab = len(slab)
    add_adsorbate(slab, adsorbate, height=2.0, position=(0.0, 0.0))
    adsorbate_indices = list(range(n_slab, len(slab)))
    return slab, adsorbate_indices


def _fake_hessian(n_adsorbate_atoms: int, seed: int = 0) -> np.ndarray:
    """A symmetric positive-definite 3N x 3N Hessian."""
    rng = np.random.default_rng(seed)
    dof = 3 * n_adsorbate_atoms
    a = rng.standard_normal((dof, dof))
    return a @ a.T + dof * np.eye(dof)


# (label, adsorbate) -- one atom and >2 atoms.
ADSORBATES = [
    ("monatomic", Atoms("O", positions=[(0.0, 0.0, 0.0)])),
    ("polyatomic", Atoms("OHH", positions=[(0.0, 0.0, 0.0),
                                           (0.76, 0.0, 0.59),
                                           (-0.76, 0.0, 0.59)])),
]
DIATOMIC = Atoms("CO", positions=[(0.0, 0.0, 0.0), (0.0, 0.0, 1.13)])


@pytest.mark.parametrize(
    "label,adsorbate", ADSORBATES, ids=[a[0] for a in ADSORBATES]
)
def test_generator_instantiates(label, adsorbate):
    minimum, adsorbate_indices = _build_system(adsorbate)
    hessians = [_fake_hessian(len(adsorbate_indices))]

    generator = Generator(
        minima=[minimum],
        hessians_3N=hessians,
        adsorbate_indices=adsorbate_indices,
    )

    assert isinstance(generator, Generator)
    assert generator.minima == [minimum]
    assert generator.adsorbate_indices == adsorbate_indices
    assert generator.rigid_domain is not None
    assert generator.coord_converter is not None
    assert generator.traj_factory is not None


def test_diatomic_instantiates():
    minimum, adsorbate_indices = _build_system(DIATOMIC)
    gen = Generator([minimum], [_fake_hessian(2)], adsorbate_indices)
    assert gen.rigid_domain.N_dimensions == 5


# --- End-to-end sampling for a monatomic adsorbate ---------------------------

RIGID = "adtherm_rigid_coords"


def _h_on_cu(site):
    slab = fcc111("Cu", size=(3, 3, 4), vacuum=10.0)
    add_adsorbate(slab, "H", 1.5, site)
    return slab


@pytest.fixture
def h_generator():
    minima = [_h_on_cu("ontop"), _h_on_cu("fcc")]
    hessians = [np.diag([1.0, 1.0, 5.0]), np.diag([2.0, 2.0, 6.0])]
    return Generator(minima, hessians, [36], seed=0)


def test_default_z_bounds_bracket_minima_coms(h_generator):
    com_z = h_generator.rigid_minima.coms[:, 2]
    lower, upper = h_generator.rigid_domain.z
    assert np.isclose(lower, com_z.min() - 0.5)
    assert np.isclose(upper, com_z.max() + 1.0)


def test_dz_limits_are_configurable():
    gen = Generator([_h_on_cu("fcc")], [np.eye(3)], [36],
                    dz_limits=(-1.0, 3.0))
    com_z = gen.rigid_minima.coms[0, 2]
    np.testing.assert_allclose(gen.rigid_domain.z,
                               [com_z - 1.0, com_z + 3.0])


def test_supercell_is_read_from_ase_metadata():
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=10.0)
    add_adsorbate(slab, "H", 1.5, "fcc")
    gen = Generator([slab], [np.eye(3)], [len(slab) - 1])
    np.testing.assert_allclose(gen.rigid_domain.surface_cell,
                               np.asarray(slab.cell)[:2, :2] / 2)


def _check_samples(gen, images, coords):
    template = gen.minima[0]
    slab_idx = [i for i in range(len(template)) if i != 36]
    assert coords.shape == (len(images), 3)
    for atoms, coord in zip(images, coords):
        np.testing.assert_array_equal(atoms.info[RIGID], coord)
        assert gen.rigid_domain.is_inside(coord)
        np.testing.assert_allclose(atoms.positions[36], coord)
        ab = gen.rigid_domain.xy_to_frac(coord[:2])
        assert np.all((ab >= 0) & (ab < 1))
        np.testing.assert_array_equal(atoms.positions[slab_idx],
                                      template.positions[slab_idx])
        assert gen.geometry_filter.is_valid(atoms)
        assert atoms.calc is None


@pytest.mark.parametrize("method", ["sobol", "random"])
def test_uniform_generation_end_to_end(h_generator, method):
    images, coords = getattr(h_generator, f"generate_{method}_samples")(32)
    assert len(images) == 32
    _check_samples(h_generator, images, coords)


def test_gaussian_generation_end_to_end(h_generator):
    images, coords = h_generator.generate_gaussian_samples(20, T=500.0)
    assert len(images) == 40  # N per minimum
    _check_samples(h_generator, images, coords)


def test_generation_is_reproducible_with_seed():
    def coords(seed):
        gen = Generator([_h_on_cu("fcc")], [np.eye(3)], [36], seed=seed)
        return gen.generate_sobol_samples(16)[1]
    np.testing.assert_array_equal(coords(7), coords(7))


def test_rejected_samples_are_replaced():
    """A strict distance limit forces redraws but still returns N."""
    gen = Generator([_h_on_cu("fcc")], [np.eye(3)], [36],
                    min_distance=1.6, seed=1)
    images, coords = gen.generate_sobol_samples(16)
    assert len(images) == 16
    _check_samples(gen, images, coords)


def test_impossible_limits_raise_instead_of_looping():
    gen = Generator([_h_on_cu("fcc")], [np.eye(3)], [36],
                    min_distance=50.0, seed=1)
    with pytest.raises(RuntimeError):
        gen.generate_sobol_samples(4)


# --- Converting and writing ----------------------------------------------


def test_to_atoms_and_to_rigid_round_trip(h_generator):
    images, coords = h_generator.generate_sobol_samples(16)
    np.testing.assert_allclose(h_generator.to_rigid(images), coords,
                               atol=1e-12)
    rebuilt = h_generator.to_atoms(coords)
    for a, b in zip(images, rebuilt):
        np.testing.assert_allclose(a.positions, b.positions, atol=1e-12)


def test_to_rigid_works_without_stored_coords(h_generator):
    images, coords = h_generator.generate_random_samples(8)
    for atoms in images:
        atoms.info.clear()
    np.testing.assert_allclose(h_generator.to_rigid(images), coords,
                               atol=1e-12)


def test_to_rigid_wraps_periodic_images(h_generator):
    images, coords = h_generator.generate_random_samples(4)
    cell = h_generator.rigid_domain.surface_cell
    for atoms in images:
        atoms.info.clear()
        atoms.positions[36, :2] += 2 * cell[0] - 3 * cell[1]
    np.testing.assert_allclose(h_generator.to_rigid(images), coords,
                               atol=1e-10)


def test_to_rigid_warns_when_stored_coords_disagree(h_generator):
    images, coords = h_generator.generate_random_samples(2)
    images[0].positions[36, 2] += 0.3
    with pytest.warns(UserWarning, match="do not match"):
        result = h_generator.to_rigid(images)
    assert np.isclose(result[0, 2], coords[0, 2] + 0.3)


def test_to_atoms_wraps_and_tags(h_generator):
    cell = h_generator.rigid_domain.surface_cell
    xy = 1.25 * cell[0] - 0.5 * cell[1]
    atoms = h_generator.to_atoms([*xy, 18.0])
    assert len(atoms) == 1
    expected = [*(0.25 * cell[0] + 0.5 * cell[1]), 18.0]
    np.testing.assert_allclose(atoms[0].info[RIGID], expected)
    np.testing.assert_allclose(atoms[0].positions[36], expected)


def test_to_atoms_rejects_wrong_width(h_generator):
    with pytest.raises(ValueError):
        h_generator.to_atoms(np.zeros((2, 5)))


def test_written_files_round_trip(h_generator, tmp_path):
    images, coords = h_generator.generate_gaussian_samples(5, T=300.0)
    traj = tmp_path / "set.traj"
    dat = tmp_path / "x_train.dat"
    h_generator.write_atoms(images, traj)
    h_generator.write_coords(coords, dat)

    assert dat.read_text().startswith("# x y z\n")
    np.testing.assert_allclose(np.loadtxt(dat), coords)
    read_back = read(traj, ":")
    np.testing.assert_allclose(h_generator.to_rigid(read_back), coords,
                               atol=1e-12)
    # .dat -> Atoms reproduces the written geometries.
    for a, b in zip(read_back, h_generator.to_atoms(np.loadtxt(dat))):
        np.testing.assert_allclose(a.positions, b.positions, atol=1e-10)


def test_write_coords_rejects_wrong_width(h_generator, tmp_path):
    with pytest.raises(ValueError):
        h_generator.write_coords(np.zeros((2, 6)), tmp_path / "x.dat")


def test_imaginary_mode_floored_by_default():
    hessian = np.diag([-0.05, 1.0, 5.0])
    with pytest.warns(UserWarning, match="raised 1 mode"):
        gen = Generator([_h_on_cu("fcc")], [hessian], [36], seed=0)
    images, coords = gen.generate_gaussian_samples(8, T=300.0)
    _check_samples(gen, images, coords)


def test_imaginary_mode_raises_when_floor_disabled():
    hessian = np.diag([-0.05, 1.0, 5.0])
    gen = Generator([_h_on_cu("fcc")], [hessian], [36],
                    min_frequency=None)
    with pytest.raises(ValueError, match="Minimum 0"):
        gen.generate_gaussian_samples(8, T=300.0)


# --- Polyatomic (6-D) sampling ----------------------------------------


@pytest.fixture
def meoh_generator(methanol_minima):
    minima, hessians, idx = methanol_minima
    return Generator(minima, hessians, idx, seed=0)


def _internal_distances(positions):
    return np.linalg.norm(positions[:, None] - positions[None], axis=-1)


def _check_polyatomic(gen, images, coords):
    idx = gen.adsorbate_indices
    masses = images[0].get_masses()[idx]
    assert coords.shape == (len(images), 6)
    np.testing.assert_allclose(gen.to_rigid(images), coords, atol=1e-10)
    for atoms, coord in zip(images, coords):
        np.testing.assert_array_equal(atoms.info[RIGID], coord)
        com = masses @ atoms.positions[idx] / masses.sum()
        np.testing.assert_allclose(com, coord[:3], atol=1e-10)
        assert gen.rigid_domain.is_inside(coord)
        assert gen.geometry_filter.is_valid(atoms)
        assert np.all(np.abs(coord[3:]) <= [np.pi, np.pi / 2, np.pi])


@pytest.mark.parametrize("method", ["sobol", "random"])
def test_polyatomic_uniform_generation(meoh_generator, method):
    gen = meoh_generator
    images, coords = getattr(gen, f"generate_{method}_samples")(32)
    assert len(images) == 32
    _check_polyatomic(gen, images, coords)
    # Uniform samples use the first minimum's adsorbate and round trip.
    for a, b in zip(images, gen.to_atoms(coords)):
        np.testing.assert_allclose(a.positions, b.positions, atol=1e-10)


def test_polyatomic_gaussian_uses_each_minimum_geometry(meoh_generator):
    gen = meoh_generator
    images, coords = gen.generate_gaussian_samples(16, T=300.0)
    assert len(images) == 32
    _check_polyatomic(gen, images, coords)
    idx = gen.adsorbate_indices
    for k, minimum in enumerate(gen.minima):
        expected = _internal_distances(minimum.positions[idx])
        for atoms in images[16 * k:16 * (k + 1)]:
            np.testing.assert_allclose(
                _internal_distances(atoms.positions[idx]), expected,
                atol=1e-10)
    # The two minima differ internally, so the templates matter.
    assert not np.allclose(_internal_distances(gen.minima[0].positions[idx]),
                           _internal_distances(gen.minima[1].positions[idx]))


def test_polyatomic_gaussian_spread_matches_rigid_hessian(meoh_generator):
    gen = meoh_generator
    T = 50.0
    _, coords = gen.generate_gaussian_samples(4000, T=T)
    for k in range(2):
        mean = gen.rigid_minima.rigid_coords[k]
        diff = coords[4000 * k:4000 * (k + 1)] - mean
        dab = gen.rigid_domain.xy_to_frac(diff[:, :2])
        diff[:, :2] = gen.rigid_domain.frac_to_xy(dab - np.round(dab))
        expected = kB * T * np.linalg.inv(gen.rigid_minima.rigid_hessians[k])
        np.testing.assert_allclose(np.cov(diff.T), expected,
                                   atol=0.1 * np.abs(expected).max())


def test_polyatomic_written_files_round_trip(meoh_generator, tmp_path):
    gen = meoh_generator
    images, coords = gen.generate_sobol_samples(8)
    gen.write_atoms(images, tmp_path / "set.traj")
    gen.write_coords(coords, tmp_path / "x_train.dat")
    assert (tmp_path / "x_train.dat").read_text().startswith(
        "# x y z alpha beta gamma\n")
    np.testing.assert_allclose(gen.to_rigid(read(tmp_path / "set.traj", ":")),
                               np.loadtxt(tmp_path / "x_train.dat"),
                               atol=1e-10)


# --- Temperature ladder and AutoGenerator --------------------------------


def test_gaussian_temperature_ladder(meoh_generator):
    gen = meoh_generator
    temperatures = [1.0, 100.0, 1000.0]
    images, coords = gen.generate_gaussian_samples(4, temperatures)
    assert len(images) == 4 * 2 * 3
    _check_polyatomic(gen, images, coords)
    tags = [(a.info["adtherm_temperature"], a.info["adtherm_minimum"])
            for a in images]
    assert tags == [(T, k) for T in temperatures for k in (0, 1)
                    for _ in range(4)]


def test_hotter_samples_spread_further(meoh_generator):
    gen = meoh_generator
    _, coords = gen.generate_gaussian_samples(200, [10.0, 1000.0])
    mean = gen.rigid_minima.rigid_coords[0]
    cold = np.abs(coords[:200, 2] - mean[2]).mean()
    hot = np.abs(coords[400:600, 2] - mean[2]).mean()
    assert hot > 5 * cold


def test_sobol_from_another_minimum(meoh_generator):
    gen = meoh_generator
    images, coords = gen.generate_sobol_samples(8, minimum=1)
    _check_polyatomic(gen, images, coords)
    idx = gen.adsorbate_indices
    expected = _internal_distances(gen.minima[1].positions[idx])
    for atoms in images:
        np.testing.assert_allclose(_internal_distances(atoms.positions[idx]),
                                   expected, atol=1e-10)
    with pytest.raises(ValueError):
        gen.generate_sobol_samples(8, minimum=2)


def test_autogenerator_defaults_follow_the_paper(methanol_minima):
    from adtherm.geometry_generation import AutoGenerator
    minima, hessians, idx = methanol_minima
    with pytest.warns(UserWarning, match="stored energy"):
        gen = AutoGenerator(minima, hessians, idx)
    assert gen.n_sobol == 1400
    assert len(gen.temperatures) == 50
    assert gen.n_per_temperature * len(gen.temperatures) == 400
    np.testing.assert_allclose(gen.temperatures,
                               np.logspace(-1, 4, 50))


def test_autogenerator_rejects_bad_temperature_range(methanol_minima):
    from adtherm.geometry_generation import AutoGenerator
    minima, hessians, idx = methanol_minima
    with pytest.raises(ValueError):
        AutoGenerator(minima, hessians, idx, T_low=100.0, T_high=10.0)


def test_autogenerator_picks_lowest_energy_minimum(methanol_minima):
    from ase.calculators.singlepoint import SinglePointCalculator
    from adtherm.geometry_generation import AutoGenerator
    minima, hessians, idx = methanol_minima
    with pytest.warns(UserWarning, match="stored energy"):
        assert AutoGenerator(minima, hessians, idx).sobol_minimum == 0
    for atoms, energy in zip(minima, [-1.0, -2.0]):
        atoms.calc = SinglePointCalculator(atoms, energy=energy)
    assert AutoGenerator(minima, hessians, idx).sobol_minimum == 1


def test_autogenerator_generates_one_training_list(methanol_minima,
                                                   tmp_path):
    from adtherm.geometry_generation import AutoGenerator
    minima, hessians, idx = methanol_minima
    with pytest.warns(UserWarning, match="stored energy"):
        gen = AutoGenerator(minima, hessians, idx, n_sobol=16,
                            n_per_temperature=2, n_temperatures=2,
                            T_low=10.0, T_high=1000.0, seed=0)
    images, coords = gen.generate_samples()
    assert len(images) == 16 + 2 * 2 * 2
    _check_polyatomic(gen, images, coords)
    methods = [atoms.info["adtherm_method"] for atoms in images]
    assert methods == ["sobol"] * 16 + ["gauss"] * 8
    gen.write_atoms(images, tmp_path / "set.traj")
    gen.write_coords(coords, tmp_path / "x_train.dat")
    np.testing.assert_allclose(gen.to_rigid(read(tmp_path / "set.traj", ":")),
                               np.loadtxt(tmp_path / "x_train.dat"),
                               atol=1e-10)


# --- Diatomic (5-D) sampling ----------------------------------------------


@pytest.fixture
def co_generator(co_minima):
    minima, hessians, idx = co_minima
    return Generator(minima, hessians, idx, seed=0)


def _check_diatomic(gen, images, coords):
    idx = gen.adsorbate_indices
    masses = images[0].get_masses()[idx]
    assert coords.shape == (len(images), 5)
    np.testing.assert_allclose(gen.to_rigid(images), coords, atol=1e-10)
    for atoms, coord in zip(images, coords):
        com = masses @ atoms.positions[idx] / masses.sum()
        np.testing.assert_allclose(com, coord[:3], atol=1e-10)
        assert gen.rigid_domain.is_inside(coord)
        assert np.all(np.abs(coord[3:]) <= [np.pi / 2, np.pi])
        assert np.isclose(np.linalg.norm(atoms.positions[idx[1]]
                                         - atoms.positions[idx[0]]), 1.15)


def test_diatomic_minima(co_generator):
    coords = co_generator.rigid_minima.rigid_coords
    np.testing.assert_allclose(coords[0, 3:], 0, atol=1e-12)
    assert not np.allclose(coords[1, 3:], 0)
    for h in co_generator.rigid_minima.rigid_hessians:
        assert h.shape == (5, 5)
        assert np.all(np.linalg.eigvalsh(h) > 0)


@pytest.mark.parametrize("method", ["sobol", "random"])
def test_diatomic_uniform_generation(co_generator, method):
    images, coords = getattr(co_generator, f"generate_{method}_samples")(64)
    _check_diatomic(co_generator, images, coords)
    for a, b in zip(images, co_generator.to_atoms(coords)):
        np.testing.assert_allclose(a.positions, b.positions, atol=1e-10)


def test_diatomic_gaussian_spread_matches_rigid_hessian(co_generator):
    gen = co_generator
    T = 50.0
    images, coords = gen.generate_gaussian_samples(4000, T)
    _check_diatomic(gen, images[::50], coords[::50])
    for k in range(2):
        mean = gen.rigid_minima.rigid_coords[k]
        diff = coords[4000 * k:4000 * (k + 1)] - mean
        dab = gen.rigid_domain.xy_to_frac(diff[:, :2])
        diff[:, :2] = gen.rigid_domain.frac_to_xy(dab - np.round(dab))
        diff[:, 4] = (diff[:, 4] + np.pi) % (2 * np.pi) - np.pi
        expected = kB * T * np.linalg.inv(gen.rigid_minima.rigid_hessians[k])
        np.testing.assert_allclose(np.cov(diff.T), expected,
                                   atol=0.1 * np.abs(expected).max())


def test_diatomic_autogenerator(co_minima):
    from adtherm.geometry_generation import AutoGenerator
    minima, hessians, idx = co_minima
    with pytest.warns(UserWarning, match="stored energy"):
        gen = AutoGenerator(minima, hessians, idx, n_sobol=16,
                            n_per_temperature=2, n_temperatures=3, seed=0)
    images, coords = gen.generate_samples()
    assert len(images) == 16 + 2 * 2 * 3
    _check_diatomic(gen, images, coords)


def test_linear_triatomic_generation():
    from ase.build import molecule
    slab = fcc111("Cu", size=(3, 3, 3), vacuum=10.0)
    n = len(slab)
    add_adsorbate(slab, molecule("CO2"), 3.0, "ontop")
    idx = [n, n + 1, n + 2]
    gen = Generator([slab], [_fake_hessian(3)], idx, seed=0)
    assert gen.rigid_domain.coordinate_names()[3:] == ["beta", "gamma"]
    for images, coords in [gen.generate_sobol_samples(16),
                           gen.generate_gaussian_samples(8, 300.0)]:
        assert coords.shape == (len(images), 5)
        np.testing.assert_allclose(gen.to_rigid(images), coords, atol=1e-10)
