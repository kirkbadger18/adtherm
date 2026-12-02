import warnings

from ase import units
from ase.atoms import Atoms
import numpy as np
from .coordinates import CoordinateConverter
from .domain import RigidCoordDomain

# hbar * omega [eV] = _FREQ_SCALE * sqrt(eigenvalue [eV / (Angstrom^2 amu)]),
# as in ase.vibrations.VibrationsData.
_FREQ_SCALE = units._hbar * 1e10 / np.sqrt(units._e * units._amu)

# Warn when a minimum's adsorbate differs from the reference by more than
# this mass-weighted RMSD (Angstrom) after best-fit alignment.
SHAPE_RMSD_WARNING = 0.2


def frequencies(hessian_3N, masses) -> np.ndarray:
    """Harmonic frequencies in cm^-1 (imaginary ones as negative numbers).

    Same values as ASE's ``VibrationsData.get_frequencies()``, which
    reports imaginary frequencies as imaginary numbers instead.
    """
    eigvals = np.linalg.eigvalsh(_mass_weighted(hessian_3N, masses))
    return (np.sign(eigvals) * _FREQ_SCALE * np.sqrt(np.abs(eigvals))
            / units.invcm)


def floor_frequencies(hessian_3N, masses, min_frequency):
    """Raise every mode below ``min_frequency`` (cm^-1) to it.

    Imaginary and very soft modes would make the Gaussian covariance
    ``kB T H^-1`` undefined or unphysically wide. The mass-weighted Hessian
    is diagonalised, its eigenvalues below that of ``min_frequency`` are
    replaced, and the Hessian is rebuilt: every other mode is unchanged.
    Returns ``(hessian, raised)``, with ``raised`` the original
    frequencies (cm^-1, imaginary as negative) of the modes that changed.
    """
    hessian_3N = np.asarray(hessian_3N, dtype=float)
    weighted = _mass_weighted(hessian_3N, masses)
    eigvals, eigvecs = np.linalg.eigh(weighted)
    floor = (min_frequency * units.invcm / _FREQ_SCALE) ** 2
    low = eigvals < floor
    if not np.any(low):
        return hessian_3N, np.zeros(0)
    raised = (np.sign(eigvals[low]) * _FREQ_SCALE
              * np.sqrt(np.abs(eigvals[low])) / units.invcm)
    eigvals = np.where(low, floor, eigvals)
    sqrt_m = np.sqrt(np.repeat(masses, 3))
    weighted = eigvecs @ np.diag(eigvals) @ eigvecs.T
    return sqrt_m[:, None] * weighted * sqrt_m[None, :], raised


def _mass_weighted(hessian_3N, masses):
    inv_sqrt_m = 1.0 / np.sqrt(np.repeat(masses, 3))
    hessian_3N = np.asarray(hessian_3N, dtype=float)
    weighted = inv_sqrt_m[:, None] * hessian_3N * inv_sqrt_m[None, :]
    return 0.5 * (weighted + weighted.T)


def project_hessian(hessian_3N: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Project a 3N Cartesian Hessian onto rigid coordinates: B^T H B."""
    return basis.T @ hessian_3N @ basis


class RigidMinima:
    """The minima expressed in rigid coordinates, with rigid Hessians.

    For each minimum k:

    * ``templates[k]`` is its adsorbate, used to build samples around it,
    * ``rigid_coords[k]`` is its COM (x, y wrapped into the surface cell)
      and, for 2+ atoms, its orientation relative to minimum 0,
    * ``rigid_hessians[k]`` is ``B^T H B`` with ``B`` the exact derivative
      of the template placement at the minimum.

    If ``min_frequency`` (cm^-1) is set, modes of the 3N Hessians below it,
    imaginary ones included, are raised to it before projecting (with a
    warning), so every rigid Hessian is positive definite.
    ``raised_frequencies[k]`` lists the original frequencies that were
    raised. ``hessians_3N`` keeps the Hessians as given.

    ``shape_rmsd[k]`` is the mass-weighted RMSD (Angstrom) between minimum
    k's adsorbate and minimum 0's, placed at minimum k's rigid coordinates.
    Above ``SHAPE_RMSD_WARNING`` a warning is issued: the atoms may be
    listed in a different order, or the adsorbate changes shape between
    minima, which rigid-body coordinates cannot describe.
    """

    def __init__(self,
                 minima: list[Atoms],
                 hessians_3N: list[np.ndarray],
                 adsorbate_indices: list,
                 coordinate_converter: CoordinateConverter,
                 domain: RigidCoordDomain,
                 min_frequency: float = None,
                 ):

        self.minima = minima
        self.hessians_3N = [np.asarray(h, dtype=float) for h in hessians_3N]
        self.adsorbate_indices = list(adsorbate_indices)
        self.coordinate_converter = coordinate_converter
        self.domain = domain
        if len(self.hessians_3N) != len(self.minima):
            raise ValueError("Need one 3N Hessian per minimum.")
        dof = 3 * len(self.adsorbate_indices)
        for h in self.hessians_3N:
            if h.shape != (dof, dof):
                raise ValueError(
                    f"Expected a {dof}x{dof} Hessian, got {h.shape}.")
        positions = np.array([m.positions[self.adsorbate_indices]
                              for m in self.minima])
        self.templates = [coordinate_converter.template(p)
                          for p in positions]
        self.coms = np.array([t.com for t in self.templates])
        self.rigid_coords = domain.wrap(coordinate_converter.to_rigid(
            positions))
        self.shape_rmsd = self._shape_rmsd(positions)
        hessians = self.hessians_3N
        self.raised_frequencies = [np.zeros(0) for _ in hessians]
        if min_frequency is not None:
            masses = coordinate_converter.reference.masses
            floored = [floor_frequencies(h, masses, min_frequency)
                       for h in hessians]
            hessians = [h for h, _ in floored]
            self.raised_frequencies = [raised for _, raised in floored]
            for k, raised in enumerate(self.raised_frequencies):
                if len(raised):
                    shown = ", ".join(f"{abs(f):.1f}i" if f < 0
                                      else f"{f:.1f}" for f in raised)
                    warnings.warn(
                        f"Minimum {k}: raised {len(raised)} mode(s) "
                        f"({shown} cm^-1) to {min_frequency:g} cm^-1 for "
                        f"Gaussian sampling.", stacklevel=3)
        self.rigid_hessians = [
            project_hessian(h, coordinate_converter.basis(q, t))
            for h, q, t in zip(hessians, self.rigid_coords,
                               self.templates)]

    def _shape_rmsd(self, positions) -> np.ndarray:
        conv = self.coordinate_converter
        masses = conv.reference.masses
        rmsd = []
        for k, (template, coord) in enumerate(zip(self.templates,
                                                  self.rigid_coords)):
            placed = conv.to_cartesian(np.r_[template.com, coord[3:]])[0]
            actual = conv.unwrap(positions[k][None])[0]
            rmsd.append(np.sqrt(masses @ np.sum((placed - actual) ** 2,
                                                axis=1) / masses.sum()))
            if rmsd[-1] > SHAPE_RMSD_WARNING:
                warnings.warn(
                    f"Minimum {k}: its adsorbate differs from minimum 0's by "
                    f"an RMSD of {rmsd[-1]:.2f} Angstrom after best-fit "
                    f"alignment. Check that the adsorbate atoms are listed "
                    f"in the same order in every minimum; rigid-body "
                    f"coordinates also assume the adsorbate keeps one "
                    f"shape.", stacklevel=3)
        return np.array(rmsd)
