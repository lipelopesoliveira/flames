from __future__ import annotations

import warnings
from copy import deepcopy
from typing import Any

import ase.io
import numpy as np
from ase.atoms import Atoms

from flames.eos import BaseEOS, PengRobinsonEOS
from flames.move_weights import MoveWeights


class Adsorbate:
    """
    Represents an independent adsorbate species in a simulation, including its
    atomic structure, movement probabilities, and equation of state.

    Attributes:
        name (str): The identifier for the adsorbate species.
        structure (list[ase.atoms.Atoms] | None): The atomic configuration(s) of the adsorbate.
        move_weights (MoveWeights): The probabilities/weights for different Monte Carlo moves.
        eos (BaseEOS | None): The equation of state associated with the adsorbate.
    """

    def __init__(
        self,
        name: str,
        structure: Atoms | str,
        molar_mass: float | None = None,
        mol_fraction: float = 1.0,
        move_weights: MoveWeights | dict[str, float] | None = None,
        eos: BaseEOS | dict[str, float] | None = None,
        tag: int = 0,
        rnd_generator: np.random.Generator | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Initializes an Adsorbate instance.

        Args:
            name (str): The name of the adsorbate species (e.g., 'CO2', 'N2').
            structure (Atoms | str | list[Atoms] | None): The structural representation.
                If a string is provided, it is treated as a file path and read via ASE.
            mol_fraction (float): The mole fraction of the adsorbate in the gas phase.
            move_weights (MoveWeights | dict[str, float] | None): Move probabilities. If a dict
                is passed, it initializes a MoveWeights object. If None, uses defaults.
            eos (BaseEOS | dict[str, float] | None): Equation of state object or parameters.
            **kwargs (Any): Additional keyword arguments passed to `ase.io.read`.
        """
        self._name = name
        self._mol_fraction = mol_fraction
        self._tag = tag
        self._rnd_generator = (
            rnd_generator if rnd_generator is not None else np.random.default_rng()
        )

        self._structure: list[Atoms] = []  # Initialize as an empty list; will be set properly below
        self.structure = structure  # This will handle the structure assignment and validation

        self._molar_mass = molar_mass if molar_mass is not None else self.get_molar_mass()

        # Initialize defaults, then route through setters. Empty dict triggers default MoveWeights
        self._move_weights: MoveWeights = MoveWeights()
        self.move_weights = move_weights if move_weights is not None else {}

        # Route through setter to handle EOS initialization
        self._eos = BaseEOS(molar_mass=self.molar_mass)
        self.eos = eos

    @classmethod
    def from_raspa(
        cls,
        molecule: str,
        name: str | None = None,
        force_field: Any = "UFF",
        pseudo_atoms: str | None = None,
        **kwargs: Any,
    ) -> "Adsorbate":
        """
        Adsorbate from a RASPA molecule definition: a bundled one by name (``"CO2"``,
        ``"TIP4P"``, see :func:`flames.forcefield.available_molecules`) or a ``.def`` file.
        Labels, charges, masses and the Peng-Robinson constants come from the definition and the
        pseudo atoms of ``force_field`` (or ``pseudo_atoms``); every label must have parameters
        in ``force_field``. Other keyword arguments go to :class:`Adsorbate`.
        """
        from flames.forcefield import load_molecule

        atoms, eos = load_molecule(molecule, force_field=force_field, pseudo_atoms=pseudo_atoms)
        default = (
            molecule if not molecule.lower().endswith(".def") else molecule.rsplit("/", 1)[-1][:-4]
        )
        kwargs.setdefault("eos", eos)
        return cls(name=name or default, structure=atoms, **kwargs)

    def __repr__(self) -> str:
        """Returns a string representation of the Adsorbate object."""
        return f"Adsorbate(name={self.name}, mol_fraction={self.mol_fraction}, molar_mass={self.molar_mass}, structure={self.structure}, move_weights={self.move_weights}, eos={self.eos})"

    def __str__(self) -> str:
        """Returns a human-readable string summarizing the Adsorbate."""
        return f"Adsorbate: {self.name}, Mole Fraction: {self.mol_fraction}, Molar Mass: {self.molar_mass}, Structure: {self.structure}, Move Weights: {self.move_weights}, EOS: {self.eos}"

    @property
    def molar_mass(self) -> float:
        """float: The molar mass of the adsorbate in g/mol. If not explicitly set, it is calculated from the structure."""
        return self._molar_mass

    @molar_mass.setter
    def molar_mass(self, value: float) -> None:
        self._molar_mass = value

    @property
    def name(self) -> str:
        """str: The name of the adsorbate species."""
        return self._name

    @name.setter
    def name(self, value: str) -> None:
        self._name = value

    @property
    def mol_fraction(self) -> float:
        """float: The mole fraction of the adsorbate in the gas phase."""
        return self._mol_fraction

    @mol_fraction.setter
    def mol_fraction(self, value: float) -> None:
        if not (0 <= value <= 1):
            raise ValueError("Mole fraction must be between 0 and 1.")
        self._mol_fraction = value

    @property
    def tag(self) -> int:
        """int: The tag associated with the adsorbate, useful for identification in simulations."""
        return self._tag

    @tag.setter
    def tag(self, value: int) -> None:
        self._tag = value
        for structure in self._structure:
            structure.set_tags(np.ones(len(structure), dtype=int) * value)  # type: ignore

    @property
    def structure(self) -> Atoms:
        """Atoms: The structure of the adsorbate."""

        # Return one randomly selected structure if multiple are present
        index = self._rnd_generator.integers(0, len(self._structure))
        return self._structure[index]

    @structure.setter
    def structure(self, value: str | Atoms | list[Atoms]) -> None:
        """
        Sets the structure of the adsorbate, ensuring it is stored as a list of Atoms.

        Args:
            value (str | Atoms | list[Atoms]): The structure to set. Strings are
                interpreted as file paths and read using ASE's default read behavior.

        Raises:
            TypeError: If the input is not a recognized structure type or valid file.
        """

        if type(value) not in [str, Atoms, list]:
            raise TypeError(
                "Structure must be a string (file path), an ASE Atoms object, or a list of ASE Atoms objects."
            )

        if isinstance(value, str):
            self._structure = ase.io.read(value, index=":")  # type: ignore
        elif isinstance(value, list):
            if not all(isinstance(atom, Atoms) for atom in value):
                raise TypeError("All elements in the list must be ASE Atoms objects.")
            self._structure = value
        elif isinstance(value, Atoms):
            self._structure = [value]

    @property
    def move_weights(self) -> MoveWeights:
        """MoveWeights: The object managing Monte Carlo move probabilities."""
        return self._move_weights

    @move_weights.setter
    def move_weights(self, value: MoveWeights | dict[str, float]) -> None:
        """
        Sets the move weights for the adsorbate.

        Args:
            value (MoveWeights | dict[str, float]): A MoveWeights instance, or a dictionary
                of move probabilities to construct one.

        Raises:
            TypeError: If the input is neither a MoveWeights instance nor a dictionary.
        """
        if isinstance(value, MoveWeights):
            self._move_weights = value
        elif isinstance(value, dict):
            self._move_weights = MoveWeights(**value)
        else:
            raise TypeError(
                "Weights must be a MoveWeights object or a dictionary of move probabilities."
            )

    @property
    def eos(self) -> BaseEOS | None:
        """BaseEOS | None: The equation of state model for the adsorbate."""
        return self._eos

    @eos.setter
    def eos(self, value: BaseEOS | PengRobinsonEOS | dict[str, float] | None) -> None:
        """
        Sets the Equation of State (EOS) for the adsorbate.

        Args:
            value (BaseEOS | PengRobinsonEOS | dict[str, float] | None): The EOS object,
                or a dictionary of parameters to initialize a PengRobinsonEOS.
                If a dict is used, the structure must be set first to calculate molar mass.

        Raises:
            TypeError: If structure is missing when passing a dict, or if the value type is invalid.
        """
        if value is None:
            self._eos = BaseEOS(molar_mass=self.molar_mass)
        elif isinstance(value, (BaseEOS, PengRobinsonEOS)):
            self._eos = value
        elif isinstance(value, dict):
            if not self.structure:
                raise TypeError(
                    "Structure must be set before setting EOS parameters via dictionary."
                )
            self._eos = PengRobinsonEOS(**value, molar_mass=self.molar_mass)
        else:
            raise TypeError(
                "EOS must be a BaseEOS or PengRobinsonEOS object, a dictionary of EOS parameters, or None."
            )

    @property
    def rnd_generator(self) -> np.random.Generator:
        """np.random.Generator: The random number generator used for stochastic processes."""
        return self._rnd_generator

    @rnd_generator.setter
    def rnd_generator(self, value: np.random.Generator) -> None:
        """
        Sets the random number generator for the adsorbate.

        Args:
            value (np.random.Generator): A NumPy random number generator instance.
        """
        self._rnd_generator = value

    def get_molar_mass(self) -> float:
        """
        Calculates the molar mass of the adsorbate based on its structure.

        Returns:
            float: The molar mass in g/mol.

        Raises:
            TypeError: If the structure is not set or is empty.
        """
        return self.structure.get_masses().sum()  # type: ignore

    def set_cell(self, cell: np.ndarray) -> None:
        """
        Sets the simulation cell for all structures of the adsorbate.

        Args:
            cell (np.ndarray): A 3x3 array representing the simulation cell vectors.
        """
        for structure in self._structure:
            structure.set_cell(cell)  # type: ignore

    def set_pbc(self, pbc: bool | list[bool]) -> None:
        """
        Sets the periodic boundary conditions for all structures of the adsorbate.

        Args:
            pbc (bool | list[bool]): A boolean or list of booleans indicating periodicity in each dimension.
        """
        for structure in self._structure:
            structure.set_pbc(pbc)  # type: ignore

    def set_calculator(self, calculator: Any, overwrite: bool = True) -> None:
        """
        Assigns a calculator to all structures of the adsorbate.

        Args:
            calculator (Any):
                An ASE calculator instance.
        overwrite (bool):
            If True, existing calculators will be overwritten. If False, a warning is issued instead.
        """
        for structure in self._structure:
            if structure.calc is None:
                structure.calc = calculator  # type: ignore
            elif structure.calc is not None and overwrite:
                structure.calc = calculator  # type: ignore
                warnings.warn(
                    f"Structure {structure} already has a calculator assigned. Overwriting it."
                )
            else:
                warnings.warn(
                    f"Structure {structure} already has a calculator assigned. Use overwrite=True to replace it."
                )

    def pick_random_move(self, generator: np.random.Generator | None = None) -> str:
        """
        Selects a random Monte Carlo move based on the adsorbate's move weights.

        Args:
            generator (np.random.Generator | None): An optional NumPy random number generator.
                If None, the default RNG is used.

        Returns:
            str: The string identifier of the selected move.
        """
        if generator is None:
            generator = np.random.default_rng()

        return self.move_weights.pick_random_move(generator=generator)

    def pick_structure(self) -> Atoms | list[Atoms]:
        """
        Randomly selects and returns a copy of one of the adsorbate's structures.

        Args:
            generator (np.random.Generator | None): An optional NumPy random number generator.
                If None, the default RNG is used.

        Returns:
            Atoms | list[Atoms]: A deep copy of the selected atomic structure.

        Raises:
            TypeError: If no structure has been assigned to the adsorbate.
        """

        return deepcopy(self.structure)
