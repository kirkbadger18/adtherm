import sys
from pathlib import Path

import numpy as np
import pytest
from ase.build import add_adsorbate, fcc111, molecule

# Make the package importable when tests run without an editable install
# (`pip install -e .` also puts the repo root on the path).
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))


def _methanol_on_cu():
    slab = fcc111("Cu", size=(3, 3, 3), vacuum=10.0)
    n_slab = len(slab)
    meoh = molecule("CH3OH")
    oxygen = [a.index for a in meoh if a.symbol == "O"][0]
    add_adsorbate(slab, meoh, 2.2, "ontop", mol_index=oxygen)
    return slab, list(range(n_slab, len(slab)))


@pytest.fixture
def methanol_minima():
    """Two methanol 'minima' on Cu(111) and fake positive-definite Hessians.

    The second is the first rotated, moved to an fcc site and slightly
    distorted, so it is a distinct template.
    """
    first, idx = _methanol_on_cu()
    second = first.copy()
    ads = second[idx]
    ads.rotate(70, "z", center="COM")
    ads.rotate(15, "x", center="COM")
    ads.positions[-1] += [0.03, -0.02, 0.01]
    shift = np.asarray(first.info["adsorbate_info"]["sites"]["fcc"])
    shift = shift @ np.asarray(first.info["adsorbate_info"]["cell"])
    second.positions[idx] = ads.positions + [*shift, -0.1]
    hessians = [3.0 * np.eye(3 * len(idx)), 5.0 * np.eye(3 * len(idx))]
    return [first, second], hessians, idx


def _co_hessian(atoms, idx):
    """Spring Hessian: C-O stretch, C-surface (stiff z), O bending."""
    c, o = atoms.positions[idx]
    b = (o - c) / np.linalg.norm(o - c)
    bb = np.outer(b, b)
    h = np.zeros((6, 6))
    h[:3, :3] = 100.0 * bb + np.diag([0.6, 0.6, 12.0])
    h[3:, 3:] = 100.0 * bb + 0.4 * (np.eye(3) - bb)
    h[:3, 3:] = h[3:, :3] = -100.0 * bb
    return h


@pytest.fixture
def co_minima():
    """Rigid CO on Pt(111): upright on top, and tilted 35 degrees at fcc."""
    from ase import Atoms
    upright = fcc111("Pt", size=(3, 3, 3), vacuum=10.0)
    co = Atoms("CO", positions=[(0, 0, 0), (0, 0, 1.15)])
    add_adsorbate(upright, co, 1.85, "ontop", mol_index=0)
    idx = [27, 28]
    tilted = upright.copy()
    ads = tilted[idx]
    ads.rotate(35, "x", center="COM")
    ads.rotate(70, "z", center="COM")
    info = upright.info["adsorbate_info"]
    shift = np.asarray(info["sites"]["fcc"]) @ np.asarray(info["cell"])
    tilted.positions[idx] = ads.positions + [*shift, -0.15]
    minima = [upright, tilted]
    return minima, [_co_hessian(m, idx) for m in minima], idx
