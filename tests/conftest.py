"""Shared fixtures: a small charged toy framework, a TraPPE CO2 and helpers for fast simulations."""

import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

import flames
from flames.adsorbate import Adsorbate

DATA = Path(flames.__file__).parent / "data"
CO2_EOS = {
    "criticalTemperature": 304.1282,
    "criticalPressure": 7377300.0,
    "acentricFactor": 0.22394,
}
MOVES = {"insertion": 0.25, "deletion": 0.25, "translation": 0.25, "rotation": 0.25}


def lj_parameters() -> dict:
    """UFF framework + TraPPE CO2 Lennard-Jones parameters shipped with flames."""
    params = json.loads((DATA / "UFF_lj_params.json").read_text())
    params.update(json.loads((DATA / "TraPPE_lj_params.json").read_text()))
    return params


def co2_atoms() -> Atoms:
    """Rigid TraPPE CO2 with labels and charges."""
    co2 = Atoms("OCO", positions=[[0, 0, 1.16], [0, 0, 0], [0, 0, -1.16]])
    co2.arrays["labels"] = np.array(["O_co2", "C_co2", "O_co2"], dtype=object)
    co2.set_initial_charges([-0.35, 0.70, -0.35])
    return co2


def co2_adsorbate(**kwargs) -> Adsorbate:
    kwargs.setdefault("move_weights", MOVES)
    return Adsorbate(name="CO2", structure=co2_atoms(), eos=CO2_EOS, **kwargs)


def make_toy_framework(charged: bool = True, a: float = 5.0, reps: int = 2) -> Atoms:
    """Cubic lattice of alternating Mg / O sites (spacing a), repeated reps x reps x reps."""
    pos = [[i * a, j * a, k * a] for i in range(2) for j in range(2) for k in range(2)]
    sym = ["Mg", "O"] * 4
    fw = Atoms(sym, positions=pos, cell=[2 * a] * 3, pbc=True)
    fw.set_initial_charges([1.0 if s == "Mg" else -1.0 for s in sym] if charged else [0.0] * 8)
    fw = fw.repeat((reps, reps, reps))
    fw.arrays["labels"] = np.array(fw.get_chemical_symbols(), dtype=object)
    return fw


class ZeroModel(Calculator):
    """Zero energy and forces: an ideal gas."""

    implemented_properties = ["energy", "forces"]  # noqa: RUF012

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {"energy": 0.0, "forces": np.zeros((len(atoms), 3))}


@pytest.fixture
def toy_framework() -> Atoms:
    return make_toy_framework()


@pytest.fixture
def quiet():
    """Silence the per-step logger of a simulator."""

    def _q(sim):
        sim.logger.print_step_info = lambda *a, **k: None
        return sim

    return _q
