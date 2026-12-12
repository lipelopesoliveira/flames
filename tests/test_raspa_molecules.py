"""RASPA molecule files with massless charge sites (TIP4P M, TIP5P L)."""

from pathlib import Path

import numpy as np
import pytest
from ase.calculators.calculator import Calculator, all_changes
from ase.data import vdw_radii

import flames
from flames.calculators.virtual_sites import StripVirtualSites
from flames.raspa_io import check_water_geometry, fix_water_m_site, read_raspa_molecule

FF = Path(flames.__file__).parent / "data" / "ForceFields" / "ForceFields"
PSEUDO = FF / "UFF" / "pseudo_atoms.def"


def molecule(name):
    return read_raspa_molecule(str(FF / "MoleculeDefinitions" / f"{name}.def"), str(PSEUDO))


def test_tip4p_massless_site():
    atoms, eos = molecule("TIP4P")
    assert (atoms.numbers == 0).sum() == 1 and atoms.get_masses()[atoms.numbers == 0][0] == 0.0
    assert list(atoms.arrays["labels"]) == ["M_T4", "Ow_T4", "Hw_T4", "Hw_T4"]
    assert atoms.get_initial_charges().sum() == pytest.approx(0.0, abs=1e-6)
    assert eos["criticalTemperature"] == pytest.approx(588.2)
    assert check_water_geometry(atoms) == []


def test_tip5p_lone_pairs():
    atoms, _ = molecule("TIP5P")
    assert (atoms.numbers == 0).sum() == 2
    assert check_water_geometry(atoms) == []


def test_off_bisector_m_site_is_detected_and_fixed():
    atoms, _ = molecule("TIP4P")
    o, m = int(np.flatnonzero(atoms.numbers == 8)[0]), int(np.flatnonzero(atoms.numbers == 0)[0])
    bad = atoms.copy()
    bad.positions[m] += [0.0, 0.0, 0.1]
    assert check_water_geometry(bad)
    fixed = fix_water_m_site(bad)
    assert check_water_geometry(fixed) == []
    assert np.linalg.norm(fixed.positions[m] - fixed.positions[o]) == pytest.approx(
        np.linalg.norm(bad.positions[m] - bad.positions[o])
    )


def test_unknown_pseudo_atom_raises(tmp_path):
    (tmp_path / "pseudo_atoms.def").write_text("#number of pseudo atoms\n0\n#type print as chem\n")
    with pytest.raises(KeyError, match="pseudo atoms"):
        read_raspa_molecule(
            str(FF / "MoleculeDefinitions" / "CO2.def"), str(tmp_path / "pseudo_atoms.def")
        )


class CountingModel(Calculator):
    implemented_properties = ["energy", "forces", "stress"]  # noqa: RUF012

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        assert (atoms.numbers != 0).all(), "a dummy atom reached the MLFF"
        self.results = {
            "energy": float(len(atoms)),
            "forces": np.ones((len(atoms), 3)),
            "stress": np.zeros(6),
        }


def test_strip_virtual_sites():
    atoms, _ = molecule("TIP4P")
    atoms.center(vacuum=5.0)
    atoms.calc = StripVirtualSites(CountingModel())
    assert atoms.get_potential_energy() == 3.0
    f = atoms.get_forces()
    assert np.all(f[atoms.numbers == 0] == 0) and np.all(f[atoms.numbers != 0] == 1)


def test_dummy_atoms_never_overlap(tmp_path):
    from flames.adsorbate import Adsorbate
    from flames.gcmc import GCMC

    from .conftest import ZeroModel, make_toy_framework

    water, eos = molecule("TIP4P")
    g = GCMC(
        calculator=ZeroModel(),
        framework_atoms=make_toy_framework(),
        adsorbates=Adsorbate("H2O", water, eos=eos),
        temperature=300.0,
        pressure=1e3,
        device="cpu",
        vdw_radii=vdw_radii,
        vdw_factor=0.6,
        output_to_file=False,
        debug=False,
        output_folder=str(tmp_path),
        random_seed=1,
        cutoff_radius=6.0,
        automatic_supercell=False,
        framework_energy=0.0,
        adsorbate_energy={"H2O": 0.0},
    )
    assert g.vdw_radii[0] == 0.0
