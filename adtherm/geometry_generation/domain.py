import numpy as np
import numpy.linalg as LA

from .rotations import full_angles, rotation_matrix


class RigidCoordDomain:
    """The rigid-coordinate sampling domain.

    Rigid coordinates are ``x, y, z`` (COM, Cartesian Angstrom) followed by
    ``beta, gamma`` for linear adsorbates or ``alpha, beta, gamma`` for
    other adsorbates of 2+ atoms (radians). The
    in-plane domain is one primitive surface cell (rows of
    ``surface_cell``); ``z_bounds`` are absolute COM heights. Angles span
    ``alpha, gamma`` in [-pi, pi] and ``beta`` in [-pi/2, pi/2].

    Uniform samplers draw in a *box*: fractional coordinates in [0, 1)
    along the surface lattice vectors instead of x, y, so that the
    rhombus-shaped cell is covered evenly; ``box_to_rigid`` converts.
    """

    def __init__(self, adsorbate_indices, z_bounds, surface_cell,
                 n_dimensions=None):
        self.N_atoms = len(adsorbate_indices)
        self.z = [float(z_bounds[0]), float(z_bounds[1])]
        if self.z[0] >= self.z[1]:
            raise ValueError(f"z_bounds must be increasing, got {z_bounds}")
        self.surface_cell = np.asarray(surface_cell, dtype=float)
        self._inv_surface_cell = LA.inv(self.surface_cell)
        # 5 for linear adsorbates of any size; the default assumes only
        # diatomics are linear.
        self.N_dimensions = (n_dimensions if n_dimensions is not None
                             else {1: 3, 2: 5}.get(self.N_atoms, 6))

    def coordinate_names(self) -> list[str]:
        names = ["x", "y", "z"]
        if self.N_dimensions == 5:
            names += ["beta", "gamma"]
        if self.N_dimensions == 6:
            names += ["alpha", "beta", "gamma"]
        return names

    # --- In-plane coordinates -----------------------------------------------

    def frac_to_xy(self, ab):
        """Fractional lattice coordinates (..., 2) -> Cartesian x, y."""
        return np.asarray(ab, dtype=float) @ self.surface_cell

    def xy_to_frac(self, xy):
        """Cartesian x, y (..., 2) -> fractional lattice coordinates."""
        return np.asarray(xy, dtype=float) @ self._inv_surface_cell

    def wrap(self, coords) -> np.ndarray:
        """Move x, y into the primitive cell by whole lattice vectors.

        Periodic images are equivalent, so this never rejects a sample.
        Returns a copy; other coordinates are unchanged.
        """
        coords = np.array(coords, dtype=float)
        ab = np.mod(self.xy_to_frac(coords[..., :2]), 1.0)
        coords[..., :2] = self.frac_to_xy(ab)
        return coords

    # --- Uniform sampling box -----------------------------------------------

    def box_lower_bounds(self) -> np.ndarray:
        lower = [0.0, 0.0, self.z[0]]
        if self.N_dimensions == 5:
            lower += [-np.pi / 2, -np.pi]
        if self.N_dimensions == 6:
            lower += [-np.pi, -np.pi / 2, -np.pi]
        return np.array(lower)

    def box_upper_bounds(self) -> np.ndarray:
        upper = [1.0, 1.0, self.z[1]]
        if self.N_dimensions == 5:
            upper += [np.pi / 2, np.pi]
        if self.N_dimensions == 6:
            upper += [np.pi, np.pi / 2, np.pi]
        return np.array(upper)

    def box_to_rigid(self, box) -> np.ndarray:
        """Box samples (fractional a, b first) -> rigid coordinates."""
        coords = np.array(box, dtype=float)
        coords[..., :2] = self.frac_to_xy(coords[..., :2])
        return coords

    # --- Checks -------------------------------------------------------------

    def is_inside(self, coords) -> np.ndarray:
        """True where the COM height lies within the z bounds.

        x, y are periodic (see ``wrap``) and every angle describes a valid
        orientation, so only z can put a sample outside the domain (as in
        the original code).
        """
        z = np.asarray(coords, dtype=float)[..., 2]
        return (z >= self.z[0]) & (z <= self.z[1])

    def same_geometry(self, a, b, atol=1e-6) -> bool:
        """True if two rigid coordinates describe the same placement:
        x, y equal up to lattice vectors, and angles giving the same
        rotation."""
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        dab = self.xy_to_frac(a[:2] - b[:2])
        dxy = self.frac_to_xy(dab - np.round(dab))
        if not (np.all(np.abs(dxy) < atol) and abs(a[2] - b[2]) < atol):
            return False
        if self.N_dimensions == 3:
            return True
        rot_a = rotation_matrix(*full_angles(a[3:]))
        rot_b = rotation_matrix(*full_angles(b[3:]))
        if self.N_dimensions == 5:
            # Only the bond direction matters for a diatomic.
            return np.allclose(rot_a[:, 0], rot_b[:, 0], atol=atol)
        return np.allclose(rot_a, rot_b, atol=atol)
