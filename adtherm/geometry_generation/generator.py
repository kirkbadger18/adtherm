import warnings

import numpy as np
from ase.atoms import Atoms
from ase.io import write

from .coordinates import (AdsorbateReference, CoordinateConverter,
                          primitive_surface_cell)
from .domain import RigidCoordDomain
from .rigid_minima import RigidMinima
from .sampler import (BaseSampler, GaussianSampler, RandomSampler,
                      SobolSampler)
from .trajectory_factory import TrajectoryFactory
from .validation import DistanceFilter

RIGID_COORDS_KEY = "adtherm_rigid_coords"
TEMPERATURE_KEY = "adtherm_temperature"
MINIMUM_KEY = "adtherm_minimum"
METHOD_KEY = "adtherm_method"


class Generator:
    """
    This class handles generating a list of ASE atoms objects which need to be
    evaluated with DFT and are used by the AdTherm workflow to train a
    surrogate energy surface.

    A Generator object is instantiated using a list of ASE Atoms objects
    that contain the coordinates and potential energies at the minima.
    It takes the 3N hessians for each minima as well, which can be
    obtained using ASE and the VibtrationsData object. Lastly the indices of
    the adsorbate need to be specified.

    Optional arguments:

    supercell
        Size of the slab in primitive surface cells, e.g. ``(3, 3)``. If
        None, it is read from the ``ase.build`` metadata on the first
        minimum; if that metadata is missing (e.g. minima read from DFT
        output), an error is raised asking for this argument.
    dz_limits
        ``(below, above)`` offsets in Angstrom defining the sampled COM
        heights: from the lowest minimum COM plus ``below`` to the highest
        minimum COM plus ``above``.
    min_distance, max_distance
        Samples with any adsorbate-to-surface distance outside these limits
        are rejected and redrawn. ``max_distance=None`` disables the upper
        limit.
    min_frequency
        Floor in cm^-1 (default 10) for the vibrational modes behind the
        Gaussian samples: modes below it, imaginary ones included, are
        raised to it, with a warning. Anharmonic minima often have soft or
        slightly imaginary modes; this keeps their Gaussian widths finite.
        None disables it, so a Hessian that is not positive definite raises
        an error instead.
    seed
        Seed for the samplers, for reproducible sample sets.

    Rigid coordinates are the adsorbate COM ``x, y, z`` (Cartesian
    Angstrom, x and y wrapped into one primitive surface cell) and Euler
    angles (radians) giving its orientation relative to the adsorbate of the
    first minimum: ``beta, gamma`` for linear adsorbates (the direction of
    the molecular axis) and ``alpha, beta, gamma`` otherwise. Orientations
    are best-fit (Kabsch) rotations of the first minimum's adsorbate, so
    adsorbate atoms must be listed in the same order in every minimum.

    The ``generate_*`` methods return ``(atoms, coords)``: a list of Atoms
    objects and an (M, ndim) array of their rigid coordinates, row i
    belonging to atoms[i]. Coordinates are always computed from the
    geometry itself, so ``to_rigid(atoms)`` gives the same array. Each
    Atoms object also stores its row in
    ``atoms.info['adtherm_rigid_coords']``. ``to_atoms`` and ``to_rigid``
    convert between the two forms, and ``write_atoms`` / ``write_coords``
    save them to disk.
    """

    def __init__(self,
                 minima: list[Atoms],
                 hessians_3N: list[np.ndarray],
                 adsorbate_indices: list,
                 supercell=None,
                 dz_limits=(-0.5, 1.0),
                 min_distance: float = 0.2,
                 max_distance: float = None,
                 min_frequency: float = 10.0,
                 seed=None,
                 ):
        self.minima = minima
        self.Hessians_3N = hessians_3N
        self.adsorbate_indices = adsorbate_indices
        self.seed = seed
        self.reference = AdsorbateReference(self.minima[0],
                                            self.adsorbate_indices)
        surface_cell = primitive_surface_cell(self.minima[0], supercell)
        com_z = [m[adsorbate_indices].get_center_of_mass()[2]
                 for m in self.minima]
        z_bounds = (min(com_z) + dz_limits[0], max(com_z) + dz_limits[1])
        self.coord_converter = CoordinateConverter(self.reference)
        self.rigid_domain = RigidCoordDomain(self.adsorbate_indices,
                                             z_bounds, surface_cell,
                                             self.coord_converter.ndim)
        self.rigid_minima = RigidMinima(self.minima,
                                        self.Hessians_3N,
                                        self.adsorbate_indices,
                                        self.coord_converter,
                                        self.rigid_domain,
                                        min_frequency,
                                        )
        self.traj_factory = TrajectoryFactory(self.reference.atoms,
                                              self.adsorbate_indices)
        self.geometry_filter = DistanceFilter(self.adsorbate_indices,
                                              min_distance,
                                              max_distance)

    # --- Conversion between rigid coordinates and Atoms ---------------------

    def to_atoms(self, coords) -> list[Atoms]:
        """Rigid coordinates (M, ndim) -> list of M Atoms objects.

        The adsorbate of the first minimum is placed at each set of
        coordinates on that minimum's slab, with x, y wrapped into the
        primitive cell. No domain or distance checks are applied: every row
        becomes a geometry.
        """
        coords = np.atleast_2d(np.asarray(coords, dtype=float))
        if coords.shape[1] != self.rigid_domain.N_dimensions:
            raise ValueError(
                f"Expected {self.rigid_domain.N_dimensions} columns "
                f"({' '.join(self.rigid_domain.coordinate_names())}), got "
                f"{coords.shape[1]}.")
        return self._build(self.rigid_domain.wrap(coords))

    def _build(self, coords, template=None) -> list[Atoms]:
        positions = self.coord_converter.to_cartesian(coords, template)
        images = self.traj_factory.build_trajectories(positions)
        for coord, atoms in zip(coords, images):
            atoms.info[RIGID_COORDS_KEY] = coord
        return images

    def to_rigid(self, images: list[Atoms]) -> np.ndarray:
        """List of Atoms objects -> rigid coordinates (M, ndim).

        Coordinates are recomputed from the adsorbate positions, so this
        works on any geometries (e.g. read back from DFT output), with
        in-plane coordinates wrapped into the primitive cell. If an Atoms
        object also carries stored coordinates that disagree, a warning is
        issued and the recomputed values are used.
        """
        positions = np.array([atoms.positions[self.adsorbate_indices]
                              for atoms in images])
        coords = self.rigid_domain.wrap(
            self.coord_converter.to_rigid(positions))
        for i, (coord, atoms) in enumerate(zip(coords, images)):
            stored = atoms.info.get(RIGID_COORDS_KEY)
            if stored is None:
                continue
            if not self.rigid_domain.same_geometry(coord, stored):
                warnings.warn(
                    f"Atoms {i}: stored rigid coordinates {stored} do not "
                    f"match its adsorbate positions {coord}; using the "
                    f"positions.", stacklevel=2)
        return coords

    # --- Writing ------------------------------------------------------------

    def write_atoms(self, images: list[Atoms], filename: str):
        """Write geometries to any ASE-supported file (e.g. ``set.traj``)."""
        write(filename, images)

    def write_coords(self, coords, filename: str):
        """Write rigid coordinates as a text file, one row per geometry."""
        coords = np.atleast_2d(coords)
        if coords.shape[1] != self.rigid_domain.N_dimensions:
            raise ValueError(
                f"Expected {self.rigid_domain.N_dimensions} columns, got "
                f"{coords.shape[1]}.")
        header = " ".join(self.rigid_domain.coordinate_names())
        np.savetxt(filename, coords, header=header)

    # --- Sampling -----------------------------------------------------------

    def _collect(self,
                 sampler: BaseSampler,
                 N: int,
                 template=None,
                 max_draws_factor: int = 100,
                 ) -> tuple[list[Atoms], np.ndarray]:
        """Draw from ``sampler`` until ``N`` samples pass every check.

        Samples are built from ``template`` (default: the first minimum's
        adsorbate), and their coordinates are then recomputed from the
        built geometry, which keeps angles in their canonical ranges.
        """
        accepted = []
        n_drawn = 0
        max_draws = max_draws_factor * max(N, 10)
        while len(accepted) < N:
            if n_drawn >= max_draws:
                raise RuntimeError(
                    f"Only {len(accepted)} of {N} samples were valid after "
                    f"{n_drawn} draws; check the domain and distance limits.")
            batch = sampler.draw_samples(N - len(accepted))
            n_drawn += len(batch)
            batch = self.rigid_domain.wrap(batch)
            batch = batch[self.rigid_domain.is_inside(batch)]
            if len(batch) == 0:
                continue
            accepted.extend(atoms for atoms in self._build(batch, template)
                            if self.geometry_filter.is_valid(atoms))
        positions = np.array([atoms.positions[self.adsorbate_indices]
                              for atoms in accepted])
        coords = self.rigid_domain.wrap(
            self.coord_converter.to_rigid(positions))
        for coord, atoms in zip(coords, accepted):
            atoms.info[RIGID_COORDS_KEY] = coord
        return accepted, coords

    def generate_gaussian_samples(self,
                                  N: int,
                                  T,
                                  ) -> tuple[list[Atoms], np.ndarray]:
        """Harmonic (Boltzmann) samples around every minimum.

        Samples around minimum k are drawn from a Gaussian centred on its
        rigid coordinates with covariance ``kB * T * inv(H_k)``, ``H_k`` its
        rigid Hessian, and are built from minimum k's own adsorbate.
        See: {insert Badger2026 paper}

        N
            Samples per minimum and per temperature.
        T
            Temperature in K, or a sequence of temperatures. It controls the
            Gaussian width; since the systems studied are anharmonic, sample
            well above and below the temperature of interest.

        Returns (atoms, coords), grouped by temperature, then by minimum.
        Each Atoms object records its temperature and minimum in
        ``atoms.info['adtherm_temperature']`` and
        ``atoms.info['adtherm_minimum']``.
        """
        temperatures = np.atleast_1d(np.asarray(T, dtype=float))
        images, coords = [], []
        for i, temperature in enumerate(temperatures):
            for k, (mean, hessian, template) in enumerate(
                    zip(self.rigid_minima.rigid_coords,
                        self.rigid_minima.rigid_hessians,
                        self.rigid_minima.templates)):
                seed = None if self.seed is None else (self.seed, i, k)
                try:
                    sampler = GaussianSampler(self.rigid_domain, mean,
                                              hessian, temperature, seed=seed)
                except ValueError as err:
                    raise ValueError(f"Minimum {k}: {err}") from None
                new_images, new_coords = self._collect(sampler, N, template)
                for atoms in new_images:
                    atoms.info[TEMPERATURE_KEY] = float(temperature)
                    atoms.info[MINIMUM_KEY] = k
                images.extend(new_images)
                coords.append(new_coords)
        return images, np.vstack(coords)

    def generate_sobol_samples(self,
                               N: int,
                               minimum: int = 0,
                               ) -> tuple[list[Atoms], np.ndarray]:
        """Samples from a scrambled Sobol sequence, evenly covering every
        position and orientation in the domain.

        N is the number of samples. Samples are built from the adsorbate of
        minimum number ``minimum``. Returns (atoms, coords).
        """
        sampler = SobolSampler(self.rigid_domain, seed=self.seed)
        return self._collect(sampler, N, self._template(minimum))

    def generate_random_samples(self,
                                N: int,
                                minimum: int = 0,
                                ) -> tuple[list[Atoms], np.ndarray]:
        """Uniform random samples over the same domain as the Sobol samples.

        N is the number of samples. Samples are built from the adsorbate of
        minimum number ``minimum``. Returns (atoms, coords).
        """
        sampler = RandomSampler(self.rigid_domain, seed=self.seed)
        return self._collect(sampler, N, self._template(minimum))

    def _template(self, minimum: int):
        if not 0 <= minimum < len(self.minima):
            raise ValueError(f"`minimum` must be between 0 and "
                             f"{len(self.minima) - 1}, got {minimum}.")
        return self.rigid_minima.templates[minimum]


class AutoGenerator(Generator):
    """A Generator with a default sampling recipe built in.

    ``generate_samples()`` returns one training list combining:

    Sobol samples
        ``n_sobol`` samples over the whole domain, built from the
        adsorbate of the lowest-energy minimum.
    Gaussian samples
        ``n_per_temperature`` samples per minimum at each of
        ``n_temperatures`` temperatures, log-spaced from ``T_low`` to
        ``T_high`` (K). The low temperatures pin down the minima, the high
        ones reach the anharmonic regions between them.

    The defaults (1400 Sobol; 8 per minimum at 50 temperatures from 0.1 to
    10,000 K, i.e. 400 per minimum) follow the AdTherm paper. Every other
    argument is passed to ``Generator``.
    """

    def __init__(self, minima, hessians_3N, adsorbate_indices,
                 n_sobol: int = 1400,
                 n_temperatures: int = 50,
                 T_low: float = 0.1,
                 T_high: float = 10000.0,
                 n_per_temperature: int = 8,
                 **kwargs):
        super().__init__(minima, hessians_3N, adsorbate_indices, **kwargs)
        if not 0 < T_low < T_high:
            raise ValueError(f"Need 0 < T_low < T_high, got {T_low} and "
                             f"{T_high}.")
        self.n_sobol = n_sobol
        self.n_per_temperature = n_per_temperature
        self.temperatures = np.logspace(np.log10(T_low), np.log10(T_high),
                                        n_temperatures)
        self.sobol_minimum = self._lowest_energy_minimum()

    def _lowest_energy_minimum(self) -> int:
        """Index of the lowest-energy minimum (0, with a warning, if any
        minimum has no stored energy)."""
        energies = []
        for atoms in self.minima:
            results = getattr(atoms.calc, "results", {})
            if "energy" not in results:
                warnings.warn(
                    "Not every minimum has a stored energy, so the Sobol "
                    "samples are built from minimum 0 instead of the "
                    "lowest-energy minimum.", stacklevel=3)
                return 0
            energies.append(results["energy"])
        return int(np.argmin(energies))

    def generate_samples(self) -> tuple[list[Atoms], np.ndarray]:
        """Generate the training list: the Sobol samples, then the
        Gaussian samples.

        Returns ``(atoms, coords)`` like the other ``generate_*`` methods.
        Each Atoms object records its sampler (``"sobol"`` or ``"gauss"``)
        in ``atoms.info['adtherm_method']``.
        """
        sobol_atoms, sobol_coords = self.generate_sobol_samples(
            self.n_sobol, self.sobol_minimum)
        gauss_atoms, gauss_coords = self.generate_gaussian_samples(
            self.n_per_temperature, self.temperatures)
        for method, images in [("sobol", sobol_atoms),
                               ("gauss", gauss_atoms)]:
            for atoms in images:
                atoms.info[METHOD_KEY] = method
        return (sobol_atoms + gauss_atoms,
                np.vstack([sobol_coords, gauss_coords]))
