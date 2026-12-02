"""Reference adsorbate and rigid <-> Cartesian coordinate conversion.

Rigid coordinates are ``[x, y, z]`` (monatomic), ``[x, y, z, beta, gamma]``
(linear: diatomics, CO2, ...) or ``[x, y, z, alpha, beta, gamma]``: the
Cartesian position of the adsorbate center of mass (COM) in Angstrom, and
the Euler angles (radians, see ``rotations``) of its orientation relative to
the reference adsorbate, the adsorbate of the first minimum. A linear
adsorbate's spin about its own axis changes nothing, so its ``alpha`` is
fixed at 0.

A geometry is built from a *template*, one of the minima's adsorbates, as

    X = P @ R(alpha, beta, gamma) @ R_k.T @ P.T @ (X_k - C_k) + (x, y, z)

where ``P`` holds the reference principal axes as columns, ``X_k - C_k``
are the template's COM-relative positions and ``R_k`` its orientation, so
the template is reproduced exactly at its own rigid coordinates.
"""

from ase.atoms import Atoms
from ase.geometry import get_distances
import numpy as np
import numpy.linalg as LA

from .rotations import (euler_angles, full_angles, rotation_matrix,
                        rotation_matrix_derivatives)


class SupercellNotFoundError(ValueError):
    """Raised when the slab's supercell size cannot be determined."""


def primitive_surface_cell(atoms: Atoms, supercell=None) -> np.ndarray:
    """Return the 2x2 in-plane primitive surface cell (rows are a1, a2).

    If ``supercell`` is None, the cell is taken from the metadata that
    ``ase.build`` surface builders (fcc111, ...) store in
    ``atoms.info['adsorbate_info']['cell']``. If that metadata is missing,
    a ``SupercellNotFoundError`` is raised. Passing ``supercell``
    explicitly (e.g. ``(2, 2)``) always overrides the metadata.
    """
    if supercell is None:
        info = atoms.info.get("adsorbate_info", {})
        if "cell" in info:
            return np.array(info["cell"], dtype=float)
        raise SupercellNotFoundError(
            "Could not determine the slab's supercell size: the first "
            "minimum has no ASE surface metadata "
            "(atoms.info['adsorbate_info']['cell'], which ase.build surface "
            "builders such as fcc111 set, but which is lost when reading "
            "DFT output files).\n"
            "Pass the number of primitive surface cells along each in-plane "
            "lattice vector with the `supercell` argument when creating the "
            "generator, e.g. for a 3x3 slab:\n"
            "    Generator(minima, hessians_3N, adsorbate_indices, "
            "supercell=(3, 3))")
    supercell = np.asarray(supercell, dtype=float)
    if supercell.shape != (2,) or np.any(supercell <= 0):
        raise ValueError(
            f"`supercell` must be two positive numbers such as (3, 3), "
            f"got {supercell.tolist()}.")
    cell = np.asarray(atoms.cell, dtype=float)[:2, :2]
    return cell / supercell[:, None]


# Moments of inertia closer than this (relative to the largest) are treated
# as equal; a smallest moment below it marks a linear adsorbate.
DEGENERACY_TOLERANCE = 1e-3


def inertia_tensor(positions, masses) -> np.ndarray:
    """Inertia tensor of COM-relative ``positions``."""
    positions = np.asarray(positions, dtype=float)
    r2 = np.einsum("i,ij,ij->", masses, positions, positions)
    return r2 * np.eye(3) - np.einsum("i,ij,ik->jk", masses, positions,
                                      positions)


def principal_axes(positions, masses) -> np.ndarray:
    """Principal axes of inertia as columns, by ascending moment.

    ``positions`` are relative to the COM. Same result as ASE's
    ``get_moments_of_inertia(vectors=True)[1].T``.
    """
    return LA.eigh(inertia_tensor(positions, masses))[1]


def best_fit_rotation(reference, positions, masses) -> np.ndarray:
    """Proper rotation ``R`` minimising ``sum_i m_i |R ref_i - x_i|^2``.

    Mass-weighted Kabsch alignment of COM-relative ``reference`` onto
    COM-relative ``positions``, with atoms matched by index. Exact for a
    rotated copy; the best overlay for a distorted one.
    """
    covariance = (masses[:, None] * reference).T @ positions
    u, _, vt = LA.svd(covariance)
    d = np.sign(LA.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


class AdsorbateReference:
    """The reference adsorbate (from the first minimum) and its frame.

    ``positions`` are COM-relative. ``principal_axes`` (columns) is the
    frame the Euler angles act in: the principal axes of inertia by
    ascending moment, made reproducible:

    * each axis is signed so that the atom furthest along it (lowest index
      on ties) has a positive projection, and the frame is right-handed;
    * axes with equal moments (symmetric and spherical tops) are arbitrary
      in their plane, so they are built from atom positions instead;
    * a linear adsorbate (any number of atoms) has its first axis along
      the line, from its first atom to its last, its second from lab x
      with the line component removed (lab y if the line is within ~25
      degrees of x), and only two angles, ``beta, gamma``.

    The orientation of any geometry is the best-fit (Kabsch) rotation of
    this adsorbate onto it, so atoms are matched by index.
    """

    def __init__(self,
                 reference_atoms: Atoms,
                 adsorbate_indices: list,
                 ):
        self.atoms = reference_atoms
        self.ads_indices = list(adsorbate_indices)
        self.masses = reference_atoms.get_masses()[self.ads_indices]
        positions = unwrap_adsorbate(
            reference_atoms.positions[self.ads_indices],
            reference_atoms.cell, reference_atoms.pbc)
        self.com = self.masses @ positions / self.masses.sum()
        self.positions = positions - self.com
        moments = LA.eigvalsh(inertia_tensor(self.positions, self.masses))
        self.principal_moments = moments
        self.linear = (self.n_atoms == 2 or
                       (self.n_atoms > 2
                        and moments[0] < DEGENERACY_TOLERANCE * moments[2]))
        if self.linear:
            self.principal_axes = _linear_frame(self.positions)
        elif self.n_atoms > 2:
            self.principal_axes = _reference_frame(self.positions,
                                                   self.masses)
        else:
            self.principal_axes = np.eye(3)

    @property
    def n_atoms(self) -> int:
        return len(self.ads_indices)

    def orientation(self, positions) -> np.ndarray:
        """Euler angles of COM-relative ``positions`` relative to the
        reference.

        ``(alpha, beta, gamma)`` of the best-fit rotation of the reference
        onto ``positions``, expressed in the reference frame. For a linear
        adsorbate only its direction matters: returns ``(beta, gamma)`` such
        that ``R(0, beta, gamma) @ e1`` is its first -> last atom direction
        in the reference frame.
        """
        axes = self.principal_axes
        if self.linear:
            line = positions[-1] - positions[0]
            u = axes.T @ (line / LA.norm(line))
            return np.array([np.arctan2(u[1], np.hypot(u[0], u[2])),
                             np.arctan2(u[2], u[0])])
        rotation = best_fit_rotation(self.positions, positions, self.masses)
        return euler_angles(axes.T @ rotation @ axes)


def _signed(axis, positions) -> np.ndarray:
    """``axis`` signed so the atom furthest along it projects positively."""
    projections = positions @ axis
    return axis if projections[_first_max(np.abs(projections))] > 0 \
        else -axis


def _first_max(values) -> int:
    """Index of the largest value, the lowest index among near-ties."""
    values = np.asarray(values)
    return int(np.flatnonzero(values >= values.max() * (1 - 1e-6))[0])


def _perpendicular_axis(axis, positions) -> np.ndarray:
    """Unit vector perpendicular to ``axis`` towards the atom furthest from
    it (lowest index on ties)."""
    perp = positions - np.outer(positions @ axis, axis)
    vector = perp[_first_max(LA.norm(perp, axis=1))]
    return vector / LA.norm(vector)


def _reference_frame(positions, masses) -> np.ndarray:
    """Reproducible right-handed frame of a non-linear adsorbate."""
    moments, axes = LA.eigh(inertia_tensor(positions, masses))
    tol = DEGENERACY_TOLERANCE * moments[2]
    low_pair = moments[1] - moments[0] < tol
    high_pair = moments[2] - moments[1] < tol
    if low_pair and high_pair:  # spherical top: no preferred axes
        first = _perpendicular_axis(np.zeros(3), positions)
        second = _perpendicular_axis(first, positions)
        return np.column_stack([first, second, np.cross(first, second)])
    if low_pair:  # oblate top: the third axis is the unique one
        third = _signed(axes[:, 2], positions)
        first = _perpendicular_axis(third, positions)
        return np.column_stack([first, np.cross(third, first), third])
    first = _signed(axes[:, 0], positions)
    if high_pair:  # prolate top: the first axis is the unique one
        second = _perpendicular_axis(first, positions)
    else:
        second = _signed(axes[:, 1], positions)
    return np.column_stack([first, second, np.cross(first, second)])


def _linear_frame(positions) -> np.ndarray:
    """Reproducible right-handed frame whose first axis is the line."""
    line = positions[-1] - positions[0]
    line = line / LA.norm(line)
    lab = np.eye(3)[0] if abs(line[0]) < 0.9 else np.eye(3)[1]
    second = lab - (lab @ line) * line
    second /= LA.norm(second)
    return np.column_stack([line, second, np.cross(line, second)])


def unwrap_adsorbate(positions, cell, pbc) -> np.ndarray:
    """Make an adsorbate whole across periodic boundaries.

    Molecules split by a DFT code's wrapping are reassembled. Starting from
    the first adsorbate atom, each remaining atom is attached at the
    periodic image closest to an atom already placed, so only bonds (not
    the whole molecule) need to be shorter than half the cell.
    """
    positions = np.asarray(positions, dtype=float)
    if not np.any(pbc) or len(positions) == 1:
        return positions.copy()
    vectors, distances = get_distances(positions, cell=cell, pbc=pbc)
    whole = positions.copy()
    placed = np.zeros(len(positions), dtype=bool)
    placed[0] = True
    while not placed.all():
        # Closest (placed i, unplaced j) pair: attach j to i (Prim's
        # minimum spanning tree over minimum-image distances).
        gaps = np.where(placed[:, None] & ~placed[None, :], distances,
                        np.inf)
        i, j = np.unravel_index(np.argmin(gaps), gaps.shape)
        whole[j] = whole[i] + vectors[i, j]
        placed[j] = True
    return whole


class AdsorbateTemplate:
    """An adsorbate geometry that rigid coordinates rotate and translate.

    ``body`` (3, n_atoms) are the template's coordinates in the frame where
    ``X = P @ R(angles) @ body + COM``; ``angles`` are the template's own
    orientation, so it is reproduced exactly at its rigid coordinates.
    """

    def __init__(self, reference: AdsorbateReference, positions):
        positions = np.asarray(positions, dtype=float)
        masses = reference.masses
        self.com = masses @ positions / masses.sum()
        relative = positions - self.com
        if reference.n_atoms > 1:
            self.angles = reference.orientation(relative)
            rotation = rotation_matrix(*full_angles(self.angles))
        else:
            self.angles = np.zeros(0)
            rotation = np.eye(3)
        self.body = rotation.T @ reference.principal_axes.T @ relative.T


class CoordinateConverter:
    """Converts between rigid coordinates and Cartesian positions."""

    def __init__(self, reference: AdsorbateReference):
        self.reference = reference
        self.rotate = reference.n_atoms > 1
        self.ndim = 3 if not self.rotate else 5 if reference.linear else 6
        self.cell = reference.atoms.cell
        self.pbc = reference.atoms.pbc
        self.reference_template = AdsorbateTemplate(reference,
                                                    reference.positions)

    def unwrap(self, positions) -> np.ndarray:
        """Adsorbate positions (M, n_atoms, 3), each made whole."""
        return np.array([unwrap_adsorbate(p, self.cell, self.pbc)
                         for p in np.asarray(positions, dtype=float)])

    def template(self, positions) -> AdsorbateTemplate:
        """Template from absolute adsorbate positions (n_atoms, 3)."""
        positions = unwrap_adsorbate(positions, self.cell, self.pbc)
        return AdsorbateTemplate(self.reference, positions)

    def _check(self, rigid_coords):
        rigid_coords = np.atleast_2d(np.asarray(rigid_coords, dtype=float))
        if rigid_coords.shape[1] != self.ndim:
            raise ValueError(f"Expected {self.ndim} rigid coordinates, got "
                             f"{rigid_coords.shape[1]}.")
        return rigid_coords

    def _rotated_body(self, angles, template):
        if not self.rotate:
            return template.body.T
        rot = rotation_matrix(*full_angles(angles))
        return (self.reference.principal_axes @ rot @ template.body).T

    def to_cartesian(self, rigid_coords, template=None) -> np.ndarray:
        """Rigid coords (M, ndim) -> adsorbate positions (M, n_atoms, 3).

        ``template`` (default: the reference adsorbate) is the geometry
        that is rotated and translated.
        """
        rigid_coords = self._check(rigid_coords)
        template = template or self.reference_template
        return np.array([self._rotated_body(q[3:], template) + q[:3]
                         for q in rigid_coords])

    def to_rigid(self, positions) -> np.ndarray:
        """Adsorbate positions (M, n_atoms, 3) -> rigid coords (M, ndim).

        Positions need not be whole (they are unwrapped first); the in-plane
        coordinates are not wrapped into the surface cell.
        """
        positions = self.unwrap(positions)
        masses = self.reference.masses
        coms = np.einsum("i,mij->mj", masses, positions) / masses.sum()
        if not self.rotate:
            return coms
        angles = np.array([self.reference.orientation(p - com)
                           for p, com in zip(positions, coms)])
        return np.hstack([coms, angles])

    def basis(self, rigid_coord, template=None) -> np.ndarray:
        """Wilson B matrix d(positions)/d(rigid coords), (3 n_atoms, ndim).

        The exact derivative of ``to_cartesian`` with the same template,
        rows flattened atom-major (x0, y0, z0, x1, ...) to match a 3N
        Cartesian Hessian.
        """
        rigid_coord = self._check(rigid_coord)[0]
        template = template or self.reference_template
        n = self.reference.n_atoms
        columns = [np.tile(np.eye(3)[i], n) for i in range(3)]
        if self.rotate:
            axes = self.reference.principal_axes
            derivatives = rotation_matrix_derivatives(
                *full_angles(rigid_coord[3:]))
            # A diatomic has no alpha column.
            for d_rot in derivatives[6 - self.ndim:]:
                columns.append((axes @ d_rot @ template.body).T.reshape(-1))
        return np.column_stack(columns)
