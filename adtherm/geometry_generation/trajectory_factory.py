from ase.atoms import Atoms
import numpy as np


class TrajectoryFactory:
    """Builds full Atoms objects by placing the adsorbate on a template."""

    def __init__(self,
                 template: Atoms,
                 adsorbate_indices: list,
                 ):
        self.template = template
        self.adsorbate_indices = list(adsorbate_indices)

    def build_trajectories(self, adsorbate_positions) -> list[Atoms]:
        """Adsorbate positions (M, n_atoms, 3) -> M Atoms objects.

        The copies carry no calculator; the slab and constraints come from
        the template.
        """
        images = []
        for positions in np.asarray(adsorbate_positions, dtype=float):
            atoms = self.template.copy()
            atoms.calc = None
            atoms.positions[self.adsorbate_indices] = positions
            images.append(atoms)
        return images
