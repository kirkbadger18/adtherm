from ase.atoms import Atoms
from ase.geometry import get_distances
import numpy as np


class DistanceFilter:
    """Rejects geometries where the adsorbate is too close to (or, if
    ``max_distance`` is set, too far from) the rest of the system.

    Distances use the minimum-image convention, so an adsorbate near a cell
    edge is checked against periodic images of the slab.
    """

    def __init__(self,
                 adsorbate_indices: list,
                 min_distance: float = 0.2,
                 max_distance: float = None,
                 ):
        self.adsorbate_indices = list(adsorbate_indices)
        self.min_distance = min_distance
        self.max_distance = max_distance

    def is_valid(self, atoms: Atoms) -> bool:
        ads = set(self.adsorbate_indices)
        others = [i for i in range(len(atoms)) if i not in ads]
        if not others:
            return True
        _, dist = get_distances(atoms.positions[self.adsorbate_indices],
                                atoms.positions[others],
                                cell=atoms.cell,
                                pbc=atoms.pbc)
        if np.min(dist) < self.min_distance:
            return False
        if self.max_distance is not None and \
                np.max(dist) > self.max_distance:
            return False
        return True
