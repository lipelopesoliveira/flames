from __future__ import annotations

import os
from copy import deepcopy

import ase
import deprecation
import numpy as np
from ase import units
from ase.build import make_supercell
from ase.calculators import calculator
from ase.io.trajectory import TrajectoryWriter
from ase.optimize import LBFGS
from numpy.typing import NDArray

from flames.adsorbate import Adsorbate
from flames.ase_utils import (
    crystalOptimization,
    nPT_Berendsen,
    nPT_MTKNPT,
    nPT_NoseHoover,
    nVT_Berendsen,
    nVT_Langevin,
    nVT_NoseHoover,
)
from flames.eos import BaseEOS, PengRobinsonMixtureEOS
from flames.logger import BaseLogger
from flames.md import run_md_simulation
from flames.utilities import (
    calculate_unit_cells,
    get_density,
    get_perpendicular_lengths,
)
from flames.version import VERSION


class BaseSimulator:
    """
    This class handles all base parameters for the simulations.
    Separates the basic logic used in the simulations from the specific implementation details.

    :param calculator:
        The calculator to use for energy calculations. Can be any ASE-compatible calculator.
        The output of the calculator should be in eV.
    :type calculator: ase.calculators.calculator.Calculator

    :param adsorbate_calculator:
        The calculator to use for adsorbate energy calculations. Can be any ASE-compatible calculator.
        The output of the calculator should be in eV.
    :type adsorbate_calculator: ase.calculators.calculator.Calculator | None

    :param framework_atoms:
        The framework structure as an ASE Atoms object.
    :type framework_atoms: ase.Atoms

    :param adsorbate_atoms:
        The adsorbate structure as an ASE Atoms object.
    :type adsorbate_atoms: ase.Atoms

    :param temperature:
        Temperature of the ideal reservoir in Kelvin.
    :type temperature: float

    :param pressure:
        Pressure of the ideal reservoir in Pascal.
    :type pressure: float

    :param device:
        Device to run the simulation on, e.g., ``'cpu'`` or ``'cuda'``.
    :type device: str

    :param vdw_radii:
        Van der Waals radii for the atoms in the framework and adsorbate.
        Should be an array of the same length as the number of atomic numbers in ASE.
    :type vdw_radii: np.ndarray

    :param framework_energy:
        Total energy of the framework.
    :type framework_energy: float

    :param adsorbate_energy:
        Total energy of the adsorbate.
    :type adsorbate_energy: float

    :param vdw_factor:
        Factor to scale the Van der Waals radii. Default is ``0.6``.
    :type vdw_factor: float, optional

    :param max_deltaE:
        Maximum energy difference (in eV) to consider for acceptance criteria.
        This is used to avoid overflow due to problematic calculations. Default is ``1.555`` eV (approx. 150 kJ/mol).
    :type max_deltaE: float, optional

    :param save_every:
        Frequency at which to save the simulation state and results. Default is ``100``.
    :type save_every: int, optional

    :param save_rejected:
        If ``True``, saves the rejected moves in a trajectory file. Default is ``False``.
    :type save_rejected: bool, optional

    :param output_to_file:
        If ``True``, writes the output to a file named ``GCMC_Output.out`` in the results directory.
    :type output_to_file: bool, optional

    :param output_folder:
        Folder to save the output files. If ``None``, a folder named ``results_<T>_<P>`` will be created
        based on the temperature and pressure. Default is ``None``.
    :type output_folder: str or None, optional

    :param debug:
        If ``True``, prints detailed debug information during the simulation. Default is ``False``.
    :type debug: bool, optional

    :param fugacity_coeff:
        Fugacity coefficient to correct the pressure. Default is ``None``, which computes
        ``phi_i`` from the adsorbates' Equation of State (via :class:`PengRobinsonMixtureEOS`,
        reducing to ``1.0`` for ideal-gas ``BaseEOS``). Pass a float or a dict ``{name: phi_i}``
        to override EOS values explicitly.
    :type fugacity_coeff: float or dict or None, optional

    :param void_fraction:
        Helium void fraction of the framework (non-negative, typically in ``[0, 1]``).
        Used to compute excess adsorption uptake. Default is ``0.0``.
    :type void_fraction: float, optional

    :param species_weights:
        Probability of choosing each adsorbate for a move, ``{name: weight}`` (normalised). Default
        ``None``: the mole fractions, as before. Decouples the move frequencies from the gas
        composition, e.g. for trace CO2 in humid air.
    :type species_weights: dict or None, optional

    :param random_seed:
        Random seed for reproducibility. Default is ``None``.
    :type random_seed: int or None, optional

    :param cutoff_radius:
        Interaction potential cut-off radius used to estimate the minimum unit cell. Default is ``6.0``.
    :type cutoff_radius: float, optional

    :param automatic_supercell:
        If ``True``, automatically creates a supercell based on the cutoff radius. Default is ``True``.
    :type automatic_supercell: bool, optional
    """

    def __init__(
        self,
        calculator: calculator.Calculator,
        framework_atoms: ase.Atoms,
        adsorbates: Adsorbate | list[Adsorbate],
        temperature: float,
        pressure: float,
        device: str,
        vdw_radii: NDArray[np.float64],
        adsorbate_calculator: calculator.Calculator | None = None,
        framework_energy: float | None = None,
        adsorbate_energy: float | list[float] | dict[str, float] | None = None,
        vdw_factor: float = 0.6,
        overlap_tolerance: float = 0.0,
        max_deltaE: float = 1.555,
        save_every: int = 100,
        print_every: int = 100,
        save_rejected: bool = False,
        output_to_file: bool = True,
        output_folder: str | None = None,
        debug: bool = False,
        fugacity_coeff: float | dict[str, float] | None = None,
        species_weights: dict | None = None,
        void_fraction: float = 0.0,
        random_seed: int | None = None,
        cutoff_radius: float = 6.0,
        automatic_supercell: bool = True,
    ):

        if void_fraction < 0:
            raise ValueError(f"void_fraction must be non-negative, got {void_fraction}.")

        self.random_seed = random_seed if random_seed is not None else np.random.randint(1, 1000000)
        self.rnd_generator = np.random.default_rng(self.random_seed)
        self.cutoff = cutoff_radius
        self.automatic_supercell = automatic_supercell
        self.void_fraction = float(void_fraction)

        # -- General definitions for output --
        if output_folder is not None:
            self.out_folder = output_folder
        else:
            self.out_folder = f"results_{temperature:.2f}_{pressure:.2f}"

        os.makedirs(self.out_folder, exist_ok=True)
        os.makedirs(os.path.join(self.out_folder, "Movies"), exist_ok=True)

        if output_to_file:
            self.out_file = open(os.path.join(self.out_folder, "Output.out"), "a")  # noqa: SIM115
        else:
            self.out_file = open(os.devnull, "w")  # noqa: SIM115

        self.trajectory = os.path.join(self.out_folder, "Movies", "Trajectory.traj")

        self.logger = BaseLogger(self, output_file=self.out_file)

        self.save_rejected = save_rejected

        self.save_every = save_every
        self.print_every = print_every
        self.debug = debug

        # -- General definitions for framework and adsorbate --

        self.calculator = calculator
        self.adsorbate_calculator = (
            adsorbate_calculator if adsorbate_calculator is not None else calculator
        )
        self.device = device

        self.set_framework(framework_atoms, framework_energy=framework_energy)

        self.current_system = self.framework.copy()
        self.current_system.calc = self.calculator

        if framework_energy:
            self.current_total_energy = framework_energy * np.prod(self.ideal_supercell)  # type: ignore
        else:
            self.current_total_energy = self.framework_energy  # type: ignore

        self.set_adsorbates(adsorbates, adsorbate_energy=adsorbate_energy)

        self.mol_fractions = {
            adsorbate.name: adsorbate.mol_fraction for adsorbate in self.adsorbates
        }

        # General definitions for simulation parameters
        self.T = temperature
        self.P = pressure

        # Multi-component Peng-Robinson EOS (reduces to pure PR or ideal gas automatically)
        self.mixture_eos = PengRobinsonMixtureEOS(
            components=[
                (
                    adsorbate.eos
                    if adsorbate.eos is not None
                    else BaseEOS(molar_mass=adsorbate.molar_mass)
                )
                for adsorbate in self.adsorbates
            ],
            mol_fractions=[adsorbate.mol_fraction for adsorbate in self.adsorbates],
        )

        eos_phis = dict(
            zip(
                [ads.name for ads in self.adsorbates],
                self.mixture_eos.get_fugacity_coefficients(self.T, self.P),
            )
        )

        self.fugacity_coeff: float | dict[str, float]
        if fugacity_coeff is None:
            if len(self.adsorbates) == 1:
                self.fugacity_coeff = float(eos_phis[self.adsorbates[0].name])
            else:
                self.fugacity_coeff = eos_phis
        elif isinstance(fugacity_coeff, dict):
            self.fugacity_coeff = {
                ads.name: float(fugacity_coeff.get(ads.name, eos_phis[ads.name]))
                for ads in self.adsorbates
            }
        else:
            self.fugacity_coeff = float(fugacity_coeff)

        self.species_weights = species_weights

        # Fugacity from Pa (J/m^3) to eV / Angs^3
        phi_scalar = self.fugacity_coeff if not isinstance(self.fugacity_coeff, dict) else 1.0
        self.fugacity = (self.P * phi_scalar) * units.Pascal

        # Partial fugacities f_i = y_i P phi_i of every component (eV / A^3). The insertion /
        # deletion rules of component i must use f_i (the total P phi would treat every
        # component as pure at the total pressure).
        # `fugacity_coeff` may be None (from EOS), a float, or {name: phi_i}.
        self.fugacities = {}
        for adsorbate in self.adsorbates:
            phi = (
                self.fugacity_coeff[adsorbate.name]
                if isinstance(self.fugacity_coeff, dict)
                else self.fugacity_coeff
            )
            self.fugacities[adsorbate.name] = (adsorbate.mol_fraction * self.P * phi) * units.Pascal

        self.beta = 1 / (units.kB * self.T)  # Boltzmann weight, 1 / [eV/K * K]

        # Get the ideal supercell. This will be updated by the set_framework method
        self.ideal_supercell = (
            self._get_ideal_supercell() if self.automatic_supercell else np.array([1, 1, 1])
        )

        self.vdw_radii: NDArray[np.float64] = (
            np.array(vdw_radii) * vdw_factor
        )  # Adjust van der Waals radii to avoid overlap

        # Replace any NaN value by 1.5 on self.vdw to avoid potential problems
        self.vdw_radii[np.isnan(self.vdw_radii)] = 1.5

        # dummy atoms (Z = 0: massless charge sites of TIP4P/TIP5P water) never overlap
        self.vdw_radii[0] = 0.0

        # Allowed overlap distance subtracted from the sum of vdW radii
        self.overlap_tolerance = overlap_tolerance

        # Use an max deltaE to avoid errors on the calculator
        self.max_deltaE = max_deltaE

    @property
    def conv_factors(self) -> dict[str, dict[str, float]]:
        """
        Get the conversion factors for different units.

        Returns
        -------
        dict[str, dict[str, float]]
            A dictionary containing conversion factors for different units.
        """

        # Constants for unit conversions
        atm2pa = 101325
        mol2cm3 = units.kB / units.J * units.mol * 273.15 / atm2pa

        conv_factors = {
            "nmol": {
                adsorbate.name: 1 / np.prod(self.ideal_supercell) for adsorbate in self.adsorbates
            },
            "mol/kg": {
                adsorbate.name: (1 / units.mol) / self.get_framework_mass()
                for adsorbate in self.adsorbates
            },
            "mg/g": {
                adsorbate.name: (self.adsorbate_mass[adsorbate.name] * 1e3)
                / self.get_framework_mass()
                for adsorbate in self.adsorbates
            },
            "cm^3 STP/gr": {
                adsorbate.name: mol2cm3 / units.mol / self.get_framework_mass() * 1e3
                for adsorbate in self.adsorbates
            },
            "cm^3 STP/cm^3": {
                adsorbate.name: 1e6
                * mol2cm3
                / units.mol
                / (self.framework.get_volume() * (1e-8**3))
                for adsorbate in self.adsorbates
            },
            "% wt": {
                adsorbate.name: (
                    self.adsorbate_mass[adsorbate.name] / self.get_framework_mass() * 100
                )
                for adsorbate in self.adsorbates
            },
        }

        return conv_factors

    def _compute_excess_nmol(self, volume: float) -> dict[str, float]:
        """
        Compute the number of bulk-phase molecules of each adsorbate that would occupy
        the accessible pore volume ``volume * self.void_fraction`` at ``(self.T, self.P)``.

        Parameters
        ----------
        volume : float
            Simulation cell volume in Angstrom^3.

        Returns
        -------
        dict[str, float]
            Mapping from adsorbate name to bulk-phase molecule count in the simulation box.
        """
        if self.void_fraction == 0.0 or self.P == 0.0:
            return {adsorbate.name: 0.0 for adsorbate in self.adsorbates}

        molar_densities = self.mixture_eos.get_component_bulk_molar_densities(self.T, self.P)
        volume_m3 = volume / (units.m**3)
        return {
            adsorbate.name: float(rho * units.mol * volume_m3 * self.void_fraction)
            for adsorbate, rho in zip(self.adsorbates, molar_densities)
        }

    @property
    def excess_nmol(self) -> dict[str, float]:
        """
        Number of bulk-phase molecules of each adsorbate in the accessible pore volume
        of the current simulation box (``self.V * self.void_fraction``).
        """
        return self._compute_excess_nmol(self.V)

    def _save_trajectory(self, atoms: ase.Atoms | None = None) -> None:
        """
        Save the trajectory of the simulation to a trajectory file if
        the current iteration is a multiple of the save frequency.

        Parameters
        ----------
        atoms : ase.Atoms | None
            The atoms to save to the trajectory. If None, the current system is used.
        """

        if atoms is None:
            # Workaround to save the labels in Trajectory.info since ASE's Trajectory does not
            # support custom arrays.
            atoms = deepcopy(self.current_system)

        if "labels" in atoms.arrays:
            atoms.info["labels"] = atoms.get_array("labels")

        with TrajectoryWriter(self.trajectory, mode="a") as traj:
            traj.write(atoms)  # type: ignore

    def _save_rejected(self, atoms_trial: ase.Atoms) -> None:
        """
        Helper to conditionally write the rejected configuration to the trajectory.

        Parameters
        ----------
        atoms_trial : ase.Atoms
            The trial configuration that was rejected.
        """
        if self.save_rejected:
            with TrajectoryWriter(
                os.path.join(self.out_folder, "Movies", "Trajectory_rejected.traj"), "a"
            ) as traj:
                traj.write(atoms_trial)  # type: ignore

    def _save_warning(self, atoms_trial: ase.Atoms) -> None:
        """
        Helper to conditionally write the warning configuration to the trajectory.

        Parameters
        ----------
        atoms_trial : ase.Atoms
            The trial configuration that was rejected.
        """
        with TrajectoryWriter(
            os.path.join(self.out_folder, "Movies", "Trajectory_warning.traj"), "a"
        ) as traj:
            traj.write(atoms_trial)  # type: ignore

    def _get_ideal_supercell(self) -> np.ndarray:
        """
        Get the ideal supercell dimensions based on the cutoff radius.

        Returns
        -------
        np.ndarray
            An array of three integers representing the number of unit cells in each dimension.
        """
        return calculate_unit_cells(self.framework.get_cell(), cutoff=self.cutoff)

    def get_framework_mass(self) -> float:
        """
        Calculate the mass of the framework in kg.

        Returns
        -------
        float
            The mass of the framework in kg.
        """
        return float(np.sum(self.framework.get_masses()) / units.kg)

    def set_framework(
        self,
        framework_atoms: ase.Atoms,
        framework_energy: float | None = None,
        build_supercell: bool = True,
    ) -> None:
        """
        Set the framework structure for the simulation.

        Parameters
        ----------
        framework_atoms : ase.Atoms
            The new framework structure as an ASE Atoms object.
        framework_energy : float or None, optional
            The energy of the framework in eV. If None, the energy will be calculated using the provided model.
        build_supercell : bool, optional
            Repeat ``framework_atoms`` into the automatic supercell (default True, for the input
            unit cell). Internal updates of the simulated cell (after MD, optimisation or a restart)
            pass False: their framework already is the supercell, and recomputing the repetition on
            it (e.g. after an NPT segment shrank a width below 2 x cutoff) would repeat it again and
            desynchronise the framework from the simulated system.
        """
        self.framework = framework_atoms.copy()
        # self.framework.set_tags(np.zeros(len(self.framework), dtype=int))

        if build_supercell:
            self.ideal_supercell = self._get_ideal_supercell()

        if (
            build_supercell
            and not np.array_equal(self.ideal_supercell, np.array([1, 1, 1]))
            and self.automatic_supercell
        ):
            self.framework = make_supercell(self.framework, np.eye(3) * self.ideal_supercell)

        self.cell = np.array(self.framework.get_cell())
        self.perpendicular_cell = get_perpendicular_lengths(self.framework.get_cell()) * np.eye(3)

        self.framework.calc = self.calculator
        if framework_energy is not None:
            self.framework_energy = framework_energy * float(np.prod(self.ideal_supercell))
        else:
            self.framework_energy = float(self.framework.get_potential_energy())

        self.n_atoms_framework = len(self.framework)
        self.V = self.framework.get_volume()
        self.framework_mass = self.get_framework_mass()

        # Get the framework density in g/cm^3
        self.framework_density = get_density(self.framework)

    def set_adsorbates(
        self,
        adsorbates: Adsorbate | list[Adsorbate],
        adsorbate_energy: float | list[float] | dict[str, float] | None = None,
    ) -> None:
        """
        Set the adsorbate structure for the simulation.

        Parameters
        ----------
        adsorbates : Adsorbate
            The list of adsorbate structure(s) as an Adsorbate object.
        adsorbate_energy : float or None, optional
            The energy of the adsorbate in eV. If None, the energy will be calculated using the provided calculator.
        n_adsorbates : int
            Number of adsorbate molecules in the framework.
        """
        if not isinstance(adsorbates, (Adsorbate, list)):
            raise TypeError(
                "Adsorbates must be an Adsorbate object or a list of Adsorbate objects. Not ",
                type(adsorbates),
            )

        if isinstance(adsorbates, Adsorbate):
            adsorbates = [adsorbates]

        self.adsorbates = adsorbates

        # Check if mol fractions sum to 1
        self.adsorbate_mol_fractions = {
            adsorbate.name: adsorbate.mol_fraction for adsorbate in self.adsorbates
        }
        if not np.isclose(sum(self.adsorbate_mol_fractions.values()), 1.0):
            raise ValueError(
                f"Mole fractions must sum to 1. Current sum: {sum(self.adsorbate_mol_fractions.values())}"
            )

        # Set tags and properties for each adsorbate
        for i, adsorbate in enumerate(self.adsorbates):
            adsorbate.tag = i + 1
            adsorbate.set_cell(self.framework.get_cell())  # type: ignore
            adsorbate.set_pbc([True, True, True])  # type: ignore
            adsorbate.set_calculator(self.adsorbate_calculator)  # type: ignore
            adsorbate.rnd_generator = self.rnd_generator

        if isinstance(adsorbate_energy, float):
            if len(self.adsorbates) != 1:
                raise ValueError(
                    "If multiple adsorbates are provided, adsorbate_energy must be a list or dict."
                )

            self.adsorbate_energy = {self.adsorbates[0].name: adsorbate_energy}

        elif isinstance(adsorbate_energy, list):
            if len(adsorbate_energy) != len(self.adsorbates):
                raise ValueError(
                    "Length of adsorbate_energy list must match the number of adsorbates."
                )
            self.adsorbate_energy = {
                adsorbate.name: energy
                for adsorbate, energy in zip(self.adsorbates, adsorbate_energy)
            }

        elif isinstance(adsorbate_energy, dict):
            if set(adsorbate_energy.keys()) != {adsorbate.name for adsorbate in self.adsorbates}:
                raise ValueError(
                    "Keys of adsorbate_energy dict must match the names of the adsorbates."
                )
            self.adsorbate_energy = adsorbate_energy

        else:
            self.adsorbate_energy = {
                adsorbate.name: adsorbate.structure.get_potential_energy()  # type: ignore
                for adsorbate in self.adsorbates
            }

        self.n_adsorbate_atoms = {
            adsorbate.name: len(adsorbate.structure) for adsorbate in self.adsorbates
        }
        self.adsorbate_mass = {
            adsorbate.name: adsorbate.get_molar_mass() / units.kg for adsorbate in self.adsorbates
        }

        # self.n_atoms_framework -= self.n_adsorbate_atoms * n_adsorbates
        # self.n_adsorbates = n_adsorbates

    def adsorbate_by_tag(self, tag: int) -> Adsorbate:
        """
        Get the adsorbate object corresponding to a given tag.

        Parameters
        ----------
        tag : int
            The tag of the adsorbate.

        Returns
        -------
        Adsorbate
            The adsorbate object corresponding to the given tag.
        """
        for ads in self.adsorbates:
            if ads.tag == tag:
                return ads

        raise ValueError(f"No adsorbate found with tag {tag}.")

    def get_adsorbates_index(self, tag: int) -> list[list]:
        """
        Get a list of index of the adsorbate molecules in the current system.
        If a tag is provided, only returns the indices for adsorbates matching that tag.

        Parameters
        ----------
        tag : int
            The tag of the adsorbate to look for.

        Returns
        -------
        list[list]
            A list of lists containing the indices of the adsorbate molecules.
        """
        adsorbates_list = []

        for adsorbate in self.adsorbates:
            if adsorbate.tag != tag:
                continue

            indices = np.where(self.current_system.get_tags() == tag)[0]

            if len(indices) > 0:
                adsorbates_list.extend(indices.reshape(-1, len(adsorbate.structure)).tolist())

        return adsorbates_list

    def set_state(self, state: ase.Atoms) -> None:
        """
        Set the current state of the simulation.

        Parameters
        ----------
        state : ase.Atoms
            The current state of the simulation as an ASE Atoms object.
        """
        self.current_system = state.copy()
        self.current_system.calc = self.calculator
        self.current_total_energy = self.current_system.get_potential_energy()

    def _pick_random_move(self) -> tuple[int, str]:
        """
        Randomly select a move from the `move_weights` dict.
        If there is no molecule on the system, always return insertion.

        Returns
        -------
        adsorbate_tag: int
        move: str
        """

        # Pick an adsorbate: by default with the mol fractions; `species_weights` decouples the
        # move frequencies from the gas composition (any fixed choice is valid)
        # Can be used for extra-framework atoms, e.g. couterions.
        if self.species_weights:
            weights = np.array(
                [self.species_weights.get(ads.name, 0.0) for ads in self.adsorbates], dtype=float
            )
        else:
            weights = np.array([ads.mol_fraction for ads in self.adsorbates], dtype=float)
        ads = self.rnd_generator.choice(np.array(self.adsorbates), p=weights / weights.sum())

        move = ads.pick_random_move(self.rnd_generator)

        return ads.tag, move

    def optimize_framework(
        self,
        max_steps: int = 1000,
        opt_cell: bool = True,
        fix_symmetry: bool = True,
        hydrostatic_strain: bool = True,
        symm_tol: float = 1e-3,
        max_force: float = 0.05,
    ) -> None:
        """
        Optimize the framework structure using the provided calculator.

        Parameters
        ----------
        max_steps : int, optional
            Maximum number of optimization steps (default is 1000).
        tol : float, optional
            Tolerance for convergence (default is 1e-5).

        Returns
        -------
        ase.Atoms
            The optimized framework structure.
        """

        print(
            """
=======================================================================================================
Start optimizing framework structure...
=======================================================================================================
              """,
            file=self.out_file,
            flush=True,
        )

        _resultsDict, optFramework = crystalOptimization(
            atoms_in=self.framework,
            calculator=self.calculator,
            optimizer=LBFGS,  # type: ignore
            fmax=max_force,
            opt_cell=opt_cell,
            fix_symmetry=fix_symmetry,
            hydrostatic_strain=hydrostatic_strain,
            constant_volume=False,
            scalar_pressure=0,
            max_steps=max_steps,
            trajectory_filename=self.trajectory,  # type: ignore
            verbose=True,
            symm_tol=symm_tol,
            out_file=self.out_file,  # type: ignore
        )

        # Remove any constraints from the optimized framework
        optFramework.set_constraint(None)

        self.set_framework(optFramework.copy(), build_supercell=False)

    def optimize_adsorbate(self, max_steps: int = 1000, max_force: float = 0.05) -> None:
        """
        Optimize the adsorbate structure using the provided calculator.

        Parameters
        ----------
        max_steps : int, optional
            Maximum number of optimization steps (default is 1000).
        symm_tol : float, optional
            Tolerance for symmetry (default is 1e-3).
        max_force : float, optional
            Maximum force tolerance for convergence (default is 0.05 eV/Å).

        Returns
        -------
        ase.Atoms
            The optimized adsorbate structure.
        """

        print(
            """
=======================================================================================================
Start optimizing adsorbate structure...
=======================================================================================================
              """,
            file=self.out_file,
            flush=True,
        )

        for i in range(len(self.adsorbates)):

            _resultsDict, optAdsorbate = crystalOptimization(
                atoms_in=self.adsorbates[i].structure,  # type: ignore
                calculator=self.calculator,
                optimizer=LBFGS,  # type: ignore
                fmax=max_force,
                opt_cell=False,
                fix_symmetry=False,
                hydrostatic_strain=True,
                constant_volume=True,
                scalar_pressure=self.P,
                max_steps=max_steps,
                trajectory_filename=f"Adsorbate_{self.adsorbates[i].name}_Optimization.traj",
                verbose=True,
                symm_tol=1e3,
                out_file=self.out_file,  # type: ignore
            )

            self.adsorbates[i].structure = optAdsorbate.copy()
            self.adsorbates[i].structure.set_constraint(None)  # type: ignore
            self.adsorbates[i].structure.set_cell(self.framework.get_cell())  # type: ignore
            self.adsorbates[i].structure.calc = self.calculator  # type: ignore
            self.adsorbate_energy = {
                self.adsorbates[i].name: self.adsorbates[i].structure.get_potential_energy()  # type: ignore
            }

    def md(
        self,
        nsteps,
        atoms: ase.Atoms | None = None,
        time_step: float = 0.5,
        ensemble: str = "NVT",
        thermostat: str = "NoseHoover",
        output_interval: int = 100,
        movie_interval: int = 100,
        calculator: calculator.Calculator | None = None,
        update_state: bool = True,
        trajectory_file: TrajectoryWriter | str | None = None,
        set_momenta: bool = True,
        **kwargs,
    ) -> ase.Atoms:
        """
        Run a molecular dynamics simulation using the specified ensemble and thermostat.

        Parameters
        ----------
        nsteps : int
            Number of steps to run the MD simulation.
        time_step : float, optional
            Time step for the MD simulation in femtoseconds (default is 0.5 fs).
        ensemble : str, optional
            The ensemble to use for the MD simulation (default is "NVT").
            Can be one of "NVT" or "NPT".
        thermostat : str, optional
            The thermostat to use for the MD simulation (default is "NoseHoover").
            For NVT, can be one of "Berendsen", "NoseHoover", or "Langevin".
            For NPT, can be one of "Berendsen", "NoseHoover", or "MTKNPT".
        output_interval : int, optional
            The interval for logging output (default is 100 steps).
        movie_interval : int, optional
            The interval for saving trajectory frames (default is 100 steps).
        calculator : ase.calculators.calculator.Calculator or None, optional
            The calculator to use for energy calculations. If None, the default calculator will be used.
        update_state : bool, optional
            If True, updates the current state of the simulation with the final state after MD.
            If False, returns the final state without updating. This difference is important for using
            the same method in the GCMC simulations when a MD step is used as a move. Default is True.
        trajectory_file : TrajectoryWriter, str or None, optional
            If provided, saves the trajectory to the specified file instead of the default trajectory.
        set_momenta : bool, optional
            Whether to set the atomic momenta to a Maxwell-Boltzmann distribution of the simulation temperature.
        **kwargs : optional
            Additional parameters passed directly to the specific MD thermostat (e.g., taut, tdamp, friction).

            NVT Berendsen:
                - taut : float, optional
                    Time constant for the Berendsen thermostat in fs (default is 1.0 fs).

            NVT Nose-Hoover:
                - tdamp : float, optional
                    Time constant for the Nose-Hoover thermostat in fs (default is 50.0 fs).
                - tchain : int, optional
                    Number of thermostats in the Nose-Hoover chain (default is 3).
                - tloop : int, optional
                    Number of loops for the Nose-Hoover chain (default is 1).

            NVT Langevin:
                - friction : float, optional
                    Friction coefficient for the Langevin dynamics (default is 0.01).

            NPT Berendsen:
                - isotropic : bool, optional
                    Whether to use isotropic pressure coupling (default is True).
                - compressibility : float, optional
                    Compressibility of the material in bar^-1 (default is 1e-4 bar^-1).
                - taut : float, optional
                    Time constant for the Berendsen thermostat in fs (default is 10.0 fs).
                - taup : float, optional
                    Time constant for the Berendsen barostat in fs (default is 500.0 fs).

            NPT Nose-Hoover:
                - ttime : float, optional
                    Time constant for the Nose-Hoover thermostat in fs (default is 25.0 fs).
                - ptime : float, optional
                    Time constant for the Parrinello-Rahman barostat in fs (default is 75.0 fs).
                - bulk_modulus : float, optional
                    Bulk modulus of the material in GPa (default is 30.0 GPa).

            NPT MTK:
                - tdamp : float, optional
                    Time constant for the Nose-Hoover thermostat in fs (default is 50.0 fs).
                - pdamp : float, optional
                    Time constant for the Nose-Hoover barostat in fs (default is 500.0 fs).
                - tchain : int, optional
                    Number of thermostats in the Nose-Hoover chain (default is 3).
                - pchain : int, optional
                    Number of barostats in the Nose-Hoover chain (default is 3).
                - tloop : int, optional
                    Number of loops for the Nose-Hoover thermostat chain (default is 1).
                - ploop : int, optional
                    Number of loops for the Nose-Hoover barostat chain (default is 1).
                - vol_constraint : bool, optional
                    If True, the (N, V, sigma_a = 0, T)-ensemble is sampled, which allows for full
                    cell fluctuations while keeping the cell volume fixed (default is False).
        """

        if atoms is not None:
            current_state = atoms.copy()
        else:
            current_state = self.current_system.copy()

        new_state = run_md_simulation(
            atoms=current_state,
            calculator=calculator if calculator else self.calculator,
            temperature=self.T,
            pressure=self.P * 1e-5,
            time_step=time_step,
            num_md_steps=nsteps,
            ensemble=ensemble,
            thermostat=thermostat,
            out_folder=self.out_folder,
            out_file=self.out_file,  # type: ignore
            output_interval=output_interval,
            movie_interval=movie_interval,
            trajectory_file=trajectory_file if trajectory_file is not None else self.trajectory,  # type: ignore
            set_momenta=set_momenta,
            **kwargs,
        )

        if update_state:
            self.set_state(new_state)
            self.set_framework(
                new_state[: self.n_atoms_framework].copy(), build_supercell=False  # type: ignore
            )

        return new_state

    @deprecation.deprecated(
        deprecated_in="0.5.0",
        removed_in="0.6.0",
        current_version=VERSION,
        details="The npt method is deprecated. Use the md method with ensemble='NPT' instead.",
    )
    def npt(
        self,
        nsteps,
        time_step: float = 0.5,
        mode: str = "iso_shape",
        driver: str = "MTKNPT",
        set_momenta: bool = True,
        output_interval: int = 100,
        movie_interval: int = 100,
        calculator: calculator.Calculator | None = None,
        **kwargs,
    ) -> None | ase.Atoms:
        """
        Run a NPT simulation using the Berendsen thermostat and barostat.

        Parameters
        ----------
        nsteps : int
            Number of steps to run the NPT simulation.
        time_step : float, optional
            Time step for the NPT simulation (default is 0.5 fs).
        mode : str, optional
            The mode of the NPT simulation (default is "iso_shape").
            Can be one of "iso_shape", "aniso_shape", or "aniso_flex".
        driver : str, optional
            The driver to use for the NPT simulation.
            Can be Berendsen, NoseHoover or MTKNPT (default is "MTKNPT").
        set_momenta : bool, optional
            Whether to set the atomic momenta to a Maxwell-Boltzmann distribution of the simulation temperature.
        output_interval : int, optional
            The interval for logging output (default is 100 steps).
        movie_interval : int, optional
            The interval for saving trajectory frames (default is 100 step).
        calculator : ase.calculators.calculator.Calculator or None, optional
            The calculator to use for energy calculations. If None, the default calculator will be used.
        kwargs : optional
            Arguments passed to the ase molecular dynamics class.
        """

        allowed_modes = ["iso_shape", "aniso_shape", "aniso_flex"]
        assert mode in allowed_modes, f"Mode must be one of {allowed_modes}."

        if not calculator:
            calculator = self.calculator

        if (mode == "iso_shape" or mode == "aniso_shape") and driver == "Berendsen":

            self.logger._print_warning(
                "Berendsen barostat is not strictly time-reversible and should not be used in combinations with GCMC simulations. "
                "It is implemented for testing purposes only. Use MTKNPT or NoseHoover instead."
            )

            new_state = nPT_Berendsen(
                atoms=self.current_system,
                calculator=calculator,
                temperature=self.T,
                pressure=self.P * 1e-5,
                time_step=time_step,
                num_md_steps=nsteps,
                isotropic=mode == "iso_shape",
                out_folder=self.out_folder,
                out_file=self.out_file,  # type: ignore
                output_interval=output_interval,
                movie_interval=movie_interval,
                trajectory_file=self.trajectory,
                set_momenta=set_momenta,
                **kwargs,
            )
        elif driver == "NoseHoover":

            new_state = nPT_NoseHoover(
                atoms=self.current_system,
                calculator=calculator,
                temperature=self.T,
                pressure=self.P * 1e-5,
                time_step=time_step,
                num_md_steps=nsteps,
                out_folder=self.out_folder,
                out_file=self.out_file,  # type: ignore
                output_interval=output_interval,
                movie_interval=movie_interval,
                trajectory_file=self.trajectory,
                set_momenta=set_momenta,
                **kwargs,
            )

        elif driver == "MTKNPT":

            isotropic = bool(mode == "iso_flex" or mode == "iso_shape")

            new_state = nPT_MTKNPT(
                atoms=self.current_system,
                calculator=calculator,
                temperature=self.T,
                pressure=self.P * 1e-5,
                time_step=time_step,
                num_md_steps=nsteps,
                isotropic=isotropic,
                out_folder=self.out_folder,
                out_file=self.out_file,  # type: ignore
                output_interval=output_interval,
                movie_interval=movie_interval,
                trajectory_file=self.trajectory,
                set_momenta=set_momenta,
                **kwargs,
            )

        else:
            raise ValueError(
                f"Driver must be one of 'Berendsen', 'NoseHoover' or 'MTKNPT'. Not {driver}."
            )

        return new_state

    @deprecation.deprecated(
        deprecated_in="0.5.0",
        removed_in="0.6.0",
        current_version=VERSION,
        details="The nvt method is deprecated. Use the md method with ensemble='NVT' instead.",
    )
    def nvt(
        self,
        nsteps,
        time_step: float = 0.5,
        set_momenta: bool = True,
        driver: str = "NoseHoover",
        output_interval: int = 100,
        movie_interval: int = 100,
        calculator: calculator.Calculator | None = None,
        **kwargs,
    ):
        """
        Run a NVT simulation using the specified thermostat.

        Parameters
        ----------
        nsteps : int
            Number of steps to run the NVT simulation.
        time_step : float, optional
            Time step for the NVT simulation in femtoseconds (default is 0.5 fs).
        set_momenta : bool, optional
            Whether to set the atomic momenta to a Maxwell-Boltzmann distribution of the simulation temperature.
        driver : str, optional
            The driver to use for the NVT simulation. Can be "NoseHoover" (default), Langevin, or "Berendsen" (Not recommended, for testing purposes only).
        output_interval : int, optional
            The interval for logging output (default is 100 steps).
        movie_interval : int, optional
            The interval for saving trajectory frames (default is 100 step).
        calculator : ase.calculators.calculator.Calculator or None, optional
            The calculator to use for energy calculations. If None, the default calculator will be used.
        kwargs : optional
            Arguments passed to the ase molecular dynamics class.

        For NoseHoover:
        - tdamp : float, optional
            Time constant for the thermostat in fs (default is 50.0 fs).
        - tchain : int, optional
            Length of the Nose-Hoover chain (default is 3).
        - tloop : int, optional
            Number of loops for the Nose-Hoover chain (default is 1).

        For Langevin:
        - friction : float, optional
            Friction coefficient for the Langevin thermostat in fs^-1 (default is 0.1 fs^-1).

        For Berendsen:
        - tau : float, optional
            Time constant for the Berendsen thermostat in fs (default is 1.0 fs).
        """
        if not calculator:
            calculator = self.calculator

        assert driver in [
            "Berendsen",
            "Langevin",
            "NoseHoover",
        ], "Driver must be one of 'Berendsen', 'Langevin', or 'NoseHoover'."

        if driver == "NoseHoover":

            new_state = nVT_NoseHoover(
                atoms=self.current_system,
                calculator=calculator,
                temperature=self.T,
                time_step=time_step,
                num_md_steps=nsteps,
                out_folder=self.out_folder,
                out_file=self.out_file,  # type: ignore
                output_interval=output_interval,
                movie_interval=movie_interval,
                mc_trajectory=self.trajectory,
                set_momenta=set_momenta,
                **kwargs,
            )

            self.set_state(new_state)

        if driver == "Langevin":

            new_state = nVT_Langevin(
                atoms=self.current_system,
                calculator=calculator,
                temperature=self.T,
                time_step=time_step,
                num_md_steps=nsteps,
                out_folder=self.out_folder,
                out_file=self.out_file,  # type: ignore
                output_interval=output_interval,
                movie_interval=movie_interval,
                mc_trajectory=self.trajectory,
                set_momenta=set_momenta,
                **kwargs,
            )

            self.set_state(new_state)

        if driver == "Berendsen":
            self.logger._print_warning(
                "Berendsen barostat is not strictly time-reversible and should not be used in combinations with GCMC simulations!"
                "It is implemented for testing purposes only. Use MTKNPT or NoseHoover instead."
            )

            new_state = nVT_Berendsen(
                atoms=self.current_system,
                calculator=calculator,
                temperature=self.T,
                time_step=time_step,
                num_md_steps=nsteps,
                out_folder=self.out_folder,
                out_file=self.out_file,  # type: ignore
                output_interval=output_interval,
                movie_interval=movie_interval,
                mc_trajectory=self.trajectory,
                set_momenta=set_momenta,
                **kwargs,
            )

            self.set_state(new_state)
