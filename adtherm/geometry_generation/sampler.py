from .domain import RigidCoordDomain
from abc import ABC, abstractmethod
import warnings
from ase.units import kB
import numpy as np
import numpy.linalg as LA
from scipy.stats import qmc


class BaseSampler(ABC):
    """Draws raw rigid coordinates. Samplers are stateful: repeated calls
    continue the sequence, so rejected samples can be topped up."""

    def __init__(self,
                 domain: RigidCoordDomain,
                 seed=None,
                 ):
        self.domain = domain
        self.seed = seed

    @abstractmethod
    def draw_samples(self, N) -> np.ndarray:
        pass


class SobolSampler(BaseSampler):
    """Scrambled Sobol sequence, uniform over the surface cell (in
    fractional coordinates), the z range and the angle ranges."""

    def __init__(self, domain, seed=None):
        super().__init__(domain, seed)
        self._engine = qmc.Sobol(d=self.domain.N_dimensions,
                                 scramble=True,
                                 seed=seed,
                                 )

    def draw_samples(self, N):
        # Draws continue one sequence, topped up after rejections, so their
        # sizes are rarely powers of 2; SciPy's warning about that does not
        # apply.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*power of 2",
                                    category=UserWarning)
            unit = self._engine.random(n=N)
        samples = qmc.scale(unit,
                            self.domain.box_lower_bounds(),
                            self.domain.box_upper_bounds())
        return self.domain.box_to_rigid(samples)


class RandomSampler(BaseSampler):
    """Uniform random samples over the same box as ``SobolSampler``."""

    def __init__(self, domain, seed=None):
        super().__init__(domain, seed)
        self._rng = np.random.default_rng(seed)

    def draw_samples(self, N):
        samples = self._rng.uniform(self.domain.box_lower_bounds(),
                                    self.domain.box_upper_bounds(),
                                    size=(N, self.domain.N_dimensions))
        return self.domain.box_to_rigid(samples)


class GaussianSampler(BaseSampler):
    """Harmonic (Boltzmann) samples around one minimum.

    The covariance is ``kB * T * inv(H)``, with ``H`` the rigid Hessian in
    the same rigid coordinates as ``mean`` (eV/Angstrom^2, eV/rad^2).
    Samples are not bounded: wrapping and the z check happen downstream.
    """

    def __init__(self, domain, mean, rigid_hessian, T, seed=None):
        super().__init__(domain, seed)
        if T <= 0:
            raise ValueError(f"Temperature must be positive, got {T}.")
        self.mean = np.asarray(mean, dtype=float)
        self.rigid_hessian = np.asarray(rigid_hessian, dtype=float)
        self.T = T
        eigenvalues = LA.eigvalsh(self.rigid_hessian)
        if np.any(eigenvalues <= 0):
            raise ValueError(
                "Rigid Hessian is not positive definite (eigenvalues "
                f"{np.round(eigenvalues, 4)}), so this structure is not a "
                "minimum: a negative eigenvalue means a saddle point "
                "(imaginary vibrational frequency). Check its frequencies "
                "and relax it to a true minimum, or leave it out.")
        self.covariance = kB * T * LA.inv(self.rigid_hessian)
        self._rng = np.random.default_rng(seed)

    def draw_samples(self, N):
        return self._rng.multivariate_normal(self.mean,
                                             self.covariance,
                                             size=N,
                                             method="cholesky")
