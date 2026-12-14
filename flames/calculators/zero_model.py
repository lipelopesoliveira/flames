import numpy as np
from ase.calculators.calculator import Calculator, all_changes

class ZeroModel(Calculator):
    """Zero energy and forces: an ideal gas."""

    implemented_properties = ["energy"]  # noqa: RUF012

    def calculate(self, atoms=None, properties=("energy"), system_changes=all_changes) -> None:
        super().calculate(atoms, properties, system_changes)
        self.results = {"energy": 0.0}