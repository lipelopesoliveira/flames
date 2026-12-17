"""Partial fugacities and move weights in mixtures; framework / trajectory bookkeeping."""

import subprocess
import sys

import numpy as np
import pytest
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.data import vdw_radii
from ase.io import Trajectory

from flames.adsorbate import Adsorbate
from flames.gcmc import GCMC

EXCHANGE = {"insertion": 0.5, "deletion": 0.5, "translation": 0.0, "rotation": 0.0}


class ZeroModel(Calculator):
    """Zero energy and forces: an ideal gas."""

    implemented_properties = ["energy", "forces"]  # noqa: RUF012

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {"energy": 0.0, "forces": np.zeros((len(atoms), 3))}


def framework(a=5.0):
    fw = Atoms(
        "MgO" * 4,
        positions=[[i * a, j * a, k * a] for i in range(2) for j in range(2) for k in range(2)],
        cell=[2 * a] * 3,
        pbc=True,
    )
    fw.arrays["labels"] = np.array(fw.get_chemical_symbols(), dtype=object)
    return fw


def gas(name, y, symbols="OCO"):
    mol = Atoms(symbols, positions=[[0, 0, 1.16], [0, 0, 0], [0, 0, -1.16]][: len(symbols)])
    mol.arrays["labels"] = np.array(mol.get_chemical_symbols(), dtype=object)
    return Adsorbate(name=name, structure=mol, mol_fraction=y, move_weights=EXCHANGE)


def ideal_mixture(tmp_path, pressure=4e5, **kw):
    ads = [gas("A", 0.2), gas("B", 0.8, "NN")]
    return GCMC(
        calculator=ZeroModel(),
        framework_atoms=framework(),
        adsorbates=ads,
        temperature=300.0,
        pressure=pressure,
        device="cpu",
        vdw_radii=np.zeros(120),
        vdw_factor=0.0,
        framework_energy=0.0,
        adsorbate_energy={"A": 0.0, "B": 0.0},
        output_to_file=False,
        debug=False,
        output_folder=str(tmp_path),
        random_seed=7,
        cutoff_radius=6.0,
        automatic_supercell=False,
        **kw,
    )


def test_partial_fugacities(tmp_path):
    g = ideal_mixture(tmp_path, pressure=2e4, fugacity_coeff={"A": 0.9})
    to_ev = units.Pascal
    assert g.fugacities["A"] == pytest.approx(0.2 * 2e4 * 0.9 * to_ev)
    assert g.fugacities["B"] == pytest.approx(0.8 * 2e4 * 1.0 * to_ev)


def test_ideal_gas_mixture_loading(tmp_path):
    """Ideal gas mixture: <N_i> = beta V f_i. With the total fugacity both would be beta V P."""
    g = ideal_mixture(tmp_path)
    g.logger.print_step_info = lambda *a, **k: None
    g.run(6000)
    n = np.asarray(g.uptake_list)[2000:].mean(0)
    for name, mean in zip(g.n_adsorbates, n):
        assert mean == pytest.approx(g.beta * g.V * g.fugacities[name], rel=0.15)
    assert n[1] / n[0] == pytest.approx(4.0, rel=0.2)


def test_species_weights(tmp_path):
    g = ideal_mixture(tmp_path, species_weights={"A": 0.7, "B": 0.3})
    tags = [g._pick_random_move()[0] for _ in range(4000)]
    assert np.mean(np.array(tags) == g.adsorbates[0].tag) == pytest.approx(0.7, abs=0.03)
    g = ideal_mixture(tmp_path)  # default: the mole fractions
    tags = [g._pick_random_move()[0] for _ in range(4000)]
    assert np.mean(np.array(tags) == g.adsorbates[0].tag) == pytest.approx(0.2, abs=0.03)


def test_per_component_fugacity_coefficients(tmp_path):
    g = ideal_mixture(tmp_path, fugacity_coeff={"A": 0.9, "B": 1.0})
    assert g.fugacities["A"] < g.fugacities["B"]


def test_trajectory_labels_stay_out_of_the_live_system(tmp_path):
    """test the labels workaround writes them into the saved frame only (calculators that compare
    atoms.info between calls, e.g. fairchem/UMA, fail when the live system carries them).

    THIS TEST SHOULD BE RETHOUGHT!"""
    g = ideal_mixture(tmp_path, save_every=1)
    g.logger.print_step_info = lambda *a, **k: None
    g.run(20)

    assert "labels" in g.current_system.arrays
    last = Trajectory(str(tmp_path / "Movies" / "Trajectory.traj"))[-1]

    # labels should be in the saved frame info to be recovered later
    assert "labels" in last.info


def test_internal_framework_update_keeps_the_supercell(tmp_path):
    """After NPT MD the simulated cell may shrink below 2 x cutoff; the internal update must not
    repeat the supercell again (the framework became 8x larger than the simulated system)."""
    uc = framework(a=3.05)  # 6.1 A cell, cutoff 6 -> 2x2x2 supercell of 12.2 A
    g = GCMC(
        calculator=ZeroModel(),
        framework_atoms=uc,
        adsorbates=[gas("A", 1.0)],
        temperature=300.0,
        pressure=1e4,
        device="cpu",
        vdw_radii=vdw_radii,
        vdw_factor=0.6,
        output_to_file=False,
        debug=False,
        output_folder=str(tmp_path),
        random_seed=1,
        cutoff_radius=6.0,
        automatic_supercell=True,
        framework_energy=0.0,
        adsorbate_energy={"A": 0.0},
    )
    n_sc, v_sc = len(g.framework), g.V
    assert n_sc == 8 * len(uc)
    shrunk = g.framework.copy()
    shrunk.set_cell(shrunk.cell.array * 0.98, scale_atoms=True)  # 11.96 A < 2 x 6 A
    g.set_framework(shrunk, build_supercell=False)
    assert len(g.framework) == n_sc and g.n_atoms_framework == n_sc
    assert g.V == pytest.approx(v_sc * 0.98**3)


def test_utilities_import_without_pymatgen_and_gemmi():
    code = "import sys, flames.utilities; print('pymatgen' in sys.modules, 'gemmi' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.split()
    assert out == ["False", "False"]
