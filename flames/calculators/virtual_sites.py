"""
Wrapper that hides massless virtual sites (ASE dummy atoms ``X``, Z = 0) from a calculator.

Rigid water models such as TIP4P / TIP5P carry charge on massless sites. They are needed by
the classical LJ + Ewald model and by the CBMC bias, but an MLFF (MACE, UMA, ...) cannot
evaluate dummy atoms. ``StripVirtualSites(calc)`` evaluates ``calc`` on the real atoms only and
returns zero forces on the virtual sites.
"""

from __future__ import annotations

import numpy as np
from ase.calculators.calculator import Calculator, all_changes


class StripVirtualSites(Calculator):
    implemented_properties = ["energy", "free_energy", "forces", "stress"]  # noqa: RUF012

    def __init__(self, calculator: Calculator, **kwargs):
        super().__init__(**kwargs)
        self.inner = calculator

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        real = self.atoms.numbers != 0
        sub = self.atoms[real]
        sub.calc = self.inner
        energy = sub.get_potential_energy()
        self.results = {"energy": energy, "free_energy": energy}
        if "forces" in properties:
            forces = np.zeros((len(self.atoms), 3))
            forces[real] = sub.get_forces()
            self.results["forces"] = forces
        if "stress" in properties:
            self.results["stress"] = sub.get_stress()
