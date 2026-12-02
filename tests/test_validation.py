import numpy as np
from ase import Atoms

from adtherm.geometry_generation.validation import DistanceFilter


def _system(ads_xy, ads_z=1.5, pbc=(True, True, False)):
    """One surface atom at the origin, adsorbate at (x, y, z), 10 A cell."""
    return Atoms("CuH",
                 positions=[(0.0, 0.0, 0.0), (*ads_xy, ads_z)],
                 cell=[10.0, 10.0, 20.0],
                 pbc=pbc)


def test_accepts_reasonable_geometry():
    assert DistanceFilter([1]).is_valid(_system((0.0, 0.0), 1.5))


def test_rejects_too_close():
    assert not DistanceFilter([1]).is_valid(_system((0.0, 0.0), 0.1))


def test_uses_periodic_images():
    """Adsorbate near the far cell edge sits right above an image."""
    atoms = _system((9.95, 0.0), 0.1)
    assert not DistanceFilter([1]).is_valid(atoms)
    atoms.pbc = False
    assert DistanceFilter([1]).is_valid(atoms)


def test_max_distance_is_optional():
    atoms = _system((0.0, 0.0), 8.0)
    assert DistanceFilter([1]).is_valid(atoms)
    assert not DistanceFilter([1], max_distance=5.0).is_valid(atoms)


def test_min_distance_is_configurable():
    atoms = _system((0.0, 0.0), 1.0)
    assert DistanceFilter([1], min_distance=0.5).is_valid(atoms)
    assert not DistanceFilter([1], min_distance=np.sqrt(2)).is_valid(atoms)
