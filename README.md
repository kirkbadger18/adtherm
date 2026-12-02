<p align="center">
  <img width="255" height="103.4366" src="AdTherm_logo.png">
</p>

# Adsorbate Thermochemistry | AdTherm

AdTherm is a code that performs Monte Carlo phase space integration (MC-PSI) to calculate adsorbate partition functions that include anharmonicity, as well as anharmonic thermophysical quantities of adsorbates.

## Status

This package currently provides the **geometry-generation** step of the
AdTherm workflow: from the relaxed minima of an adsorbate and their Hessians,
it generates the training geometries (and their rigid-body coordinates) to
evaluate with DFT for the surrogate energy surface.

## How to Install

AdTherm needs Python 3.10 or newer and installs with pip, together with its
dependencies (NumPy, SciPy and ASE). Nothing needs to be added to your
`PATH`.

Install directly from GitHub:

```bash
pip install "git+https://github.com/kirkbadger18/adtherm.git@AdTherm_packaged"
```

or from a local clone:

```bash
git clone -b AdTherm_packaged https://github.com/kirkbadger18/adtherm.git
cd adtherm
pip install .
```

The packaged version currently lives on the `AdTherm_packaged` branch; once
it is merged into `main`, drop `@AdTherm_packaged` and `-b AdTherm_packaged`
from the commands above.

For development, install the clone in editable mode with the test
dependencies and run the tests:

```bash
pip install -e ".[dev]"
pytest
```

The example notebooks additionally use
[MACE](https://github.com/ACEsuit/mace) as a stand-in for DFT, plus
matplotlib and Jupyter:

```bash
pip install mace-torch matplotlib jupyter
```

## How to Use

You provide:

1. **The minima**: ASE `Atoms` objects of the adsorbate relaxed in each of
   its binding sites, on the same slab, with their energies attached (for
   example, as read back from your DFT output).
2. **Their Hessians**: the 3N×3N Hessian of the N adsorbate atoms at each
   minimum, for example from ASE's `Vibrations`.
3. **The adsorbate indices**: which atoms of the slab are the adsorbate,
   listed in the same order in every minimum.

`AutoGenerator` then produces a complete training set in one call:

```python
from ase.io import read
from ase.vibrations import Vibrations
from adtherm.geometry_generation import AutoGenerator

minima = [read("bridge/opt.traj"), read("top/opt.traj")]
indices = [36, 37, 38, 39, 40, 41]

hessians = []
for i, minimum in enumerate(minima):
    minimum.calc = calc  # your DFT calculator
    vib = Vibrations(minimum, indices=indices, name=f"vib_{i}")
    vib.run()
    hessians.append(vib.get_vibrations().get_hessian_2d())

generator = AutoGenerator(minima, hessians, indices)
atoms, coords = generator.generate_samples()

generator.write_atoms(atoms, "train_set.traj")   # geometries to run with DFT
generator.write_coords(coords, "x_train.dat")    # their rigid coordinates
```

Each geometry is described by **rigid-body coordinates**: the adsorbate's
center of mass `x, y, z` (Å) and its orientation relative to the first
minimum as Euler angles `alpha, beta, gamma` (radians). Linear adsorbates
(CO, CO2, ...) use only `beta, gamma`, and atoms only `x, y, z`. Row *i* of
`coords` describes `atoms[i]`, and the two convert back and forth with
`generator.to_rigid(atoms)` and `generator.to_atoms(coords)`.

The training set combines two kinds of samples:

| Samples | Default | Purpose |
|---|---|---|
| Sobol | `n_sobol=1400` | Even coverage of every position and orientation, built from the lowest-energy minimum. |
| Gaussian | `n_per_temperature=8` per minimum at each of `n_temperatures=50` temperatures, log-spaced from `T_low=0.1` to `T_high=10000` K | Harmonic samples around each minimum, from tight (low T) to far-reaching (high T). |

Each default is an argument of `AutoGenerator`. For full control, use
`Generator` and its `generate_sobol_samples`, `generate_random_samples` and
`generate_gaussian_samples` methods directly.

A few things are worth knowing:

- **Supercell size** is read from the slab's ASE metadata (set by builders
  such as `ase.build.fcc111`). It is lost when reading DFT output files; in
  that case pass it explicitly, e.g. `supercell=(3, 3)`.
- **Soft or imaginary modes** are raised to `min_frequency=10` cm⁻¹ for the
  Gaussian samples, with a warning.
- **The sampled heights** run from 0.5 Å below the lowest minimum's center
  of mass to 1 Å above the highest (`dz_limits`).
- **Every geometry is filtered**: samples outside the height range or with an
  adsorbate atom too close to the surface are redrawn.

### Examples

- [`examples/autogenerate_methanol.ipynb`](examples/autogenerate_methanol.ipynb):
  the complete workflow above for methanol on Cu(111), from relaxation and
  vibrational analysis to the saved training set.
- [`examples/generate_geometries_methanol.ipynb`](examples/generate_geometries_methanol.ipynb):
  the same system using `Generator` directly, with each sampler called
  separately.

## How to Give Feedback

Please post any issues to the [issues page](https://github.com/franklingoldsmith/adtherm/issues)

Please let us know if you intend to use AdTherm or have any questions about it (feel free to send an email to katrin_blondal@brown.edu or franklin_goldsmith@brown.edu).

## Credits
 - [ECC project](https://www.ecc-project.org/)
 - [Goldsmith group](https://www.brown.edu/Departments/Engineering/Labs/Goldsmith/index.html)
 - The approach taken in this project is inspired by a project of another student in the Goldsmith group, Dr. Xi Chen, who has now graduated: Generating rate constants for barrierless gas-phase reactions with VRC-TST using [rotd_py](https://bitbucket.org/xi_chen_1/rotd_python/src/master/)


