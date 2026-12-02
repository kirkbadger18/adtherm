import numpy as np
import pytest
from ase.units import kB

from ase.build import fcc111

from adtherm.geometry_generation.coordinates import primitive_surface_cell
from adtherm.geometry_generation.domain import RigidCoordDomain
from adtherm.geometry_generation.sampler import (GaussianSampler,
                                                 RandomSampler, SobolSampler)


CELL = primitive_surface_cell(fcc111("Cu", size=(3, 3, 3)))


@pytest.fixture
def domain():
    return RigidCoordDomain([0], (10.0, 12.0), CELL)


@pytest.mark.parametrize("cls", [SobolSampler, RandomSampler])
@pytest.mark.parametrize("n_atoms", [1, 3])
def test_uniform_samplers_fill_the_cell(cls, n_atoms):
    domain = RigidCoordDomain(list(range(n_atoms)), (10.0, 12.0), CELL)
    samples = cls(domain, seed=0).draw_samples(256)
    assert samples.shape == (256, domain.N_dimensions)
    assert np.all(domain.is_inside(samples))
    ab = domain.xy_to_frac(samples[:, :2])
    assert np.all((ab >= 0) & (ab <= 1))
    # Even coverage of the rhombus: each half holds about half the points.
    assert 0.4 < np.mean(ab[:, 1] < 0.5) < 0.6
    if n_atoms > 1:
        angles = samples[:, 3:]
        bound = np.array([np.pi, np.pi / 2, np.pi])
        assert np.all(np.abs(angles) <= bound)
        assert np.all(np.abs(angles).max(axis=0) > 0.9 * bound)


@pytest.mark.parametrize("cls", [SobolSampler, RandomSampler])
def test_samplers_continue_their_sequence(cls, domain):
    sampler = cls(domain, seed=0)
    first = sampler.draw_samples(8)
    second = sampler.draw_samples(8)
    assert not np.allclose(first, second)


@pytest.mark.parametrize("cls", [SobolSampler, RandomSampler])
def test_samplers_are_reproducible_with_a_seed(cls, domain):
    np.testing.assert_array_equal(cls(domain, seed=5).draw_samples(16),
                                  cls(domain, seed=5).draw_samples(16))


def test_gaussian_covariance_is_kT_over_hessian(domain):
    hessian = np.array([[4.0, 1.0, 0.0],
                        [1.0, 3.0, 0.5],
                        [0.0, 0.5, 2.0]])
    mean = np.array([0.3, 0.4, 11.0])
    T = 600.0
    sampler = GaussianSampler(domain, mean, hessian, T, seed=0)
    samples = sampler.draw_samples(200_000)
    expected = kB * T * np.linalg.inv(hessian)
    np.testing.assert_allclose(samples.mean(axis=0), mean, atol=2e-3)
    np.testing.assert_allclose(np.cov(samples.T), expected,
                               atol=0.03 * np.abs(expected).max())


def test_gaussian_rejects_non_positive_definite_hessian(domain):
    with pytest.raises(ValueError):
        GaussianSampler(domain, np.zeros(3), -np.eye(3), 300.0)


def test_gaussian_rejects_non_positive_temperature(domain):
    with pytest.raises(ValueError):
        GaussianSampler(domain, np.zeros(3), np.eye(3), 0.0)
