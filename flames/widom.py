from __future__ import annotations

import json
import math
import os
from datetime import datetime

import ase
import numpy as np
from ase import units
from ase.calculators import calculator
from ase.io import write
from numpy.typing import NDArray
from tqdm import tqdm

from flames import VERSION
from flames.adsorbate import Adsorbate
from flames.base_simulator import BaseSimulator
from flames.calculators.incremental import IncrementalClassical
from flames.cbmc import CBMCBias
from flames.charges import bias_framework_charges, map_to_supercell
from flames.logger import WidomLogger
from flames.operations import check_overlap_vesin, random_mol_insertion


class Widom(BaseSimulator):
    """
    Base class for Widom insertion method using ASE.

    This class performs the Widom insertion method to calculate the enthalpy of adsorption and Henry coefficient of an adsorbate in a framework.

    Currently, it supports only one adsorbate molecule and any ASE-compatible calculator for energy calculations.

    :param framework_atoms:
        The empty framework structure where the adsorbate will be inserted.
    :type framework_atoms: ase.Atoms

    :param adsorbate_atoms:
        The adsorbate molecule to be inserted into the framework.
    :type adsorbate_atoms: Adsorbate

    :param temperature:
        Temperature of the ideal reservoir in Kelvin.
    :type temperature: float

    :param calculator:
        The calculator to use for energy calculations. Can be any ASE-compatible calculator.
        The output of the calculator should be in eV.
    :type calculator: ase.calculators.calculator.Calculator

    :param adsorbate_calculator:
        The calculator to use for adsorbate energy calculations. Can be any ASE-compatible calculator.
        The output of the calculator should be in eV.
    :type adsorbate_calculator: ase.calculators.calculator.Calculator | None

    :param vdw_radii:
        Van der Waals radii of the atoms in the framework and adsorbate.
    :type vdw_radii: np.ndarray

    :param framework_energy:
        Pre-calculated potential energy of the empty framework in eV. If not provided, it will be calculated during initialization.
    :type framework_energy: float or None, optional

    :param adsorbate_energy:
        Pre-calculated potential energy of the adsorbate molecule in eV. If not provided, it will be calculated during initialization.
    :type adsorbate_energy: float or None, optional

    :param vdw_factor:
        Factor to scale the Van der Waals radii. Default is ``0.6``.
    :type vdw_factor: float, optional

    :param max_deltaE:
        Maximum energy difference (in eV) to consider for acceptance criteria.
        This is used to avoid overflow due to problematic calculations. Default is ``1.555`` eV (approx. 150 kJ/mol).
    :type max_deltaE: float, optional

    :param device:
        Device to run the calculations on, either ``'cpu'`` or ``'cuda'``. Default is ``'cpu'``.
    :type device: str, optional

    :param save_snapshots:
        Whether to save the simulation state and results. Default is ``True``.
    :type save_snapshots: bool, optional

    :param save_rejected:
        If ``True``, saves the rejected moves in a trajectory file. Default is ``False``.
    :type save_rejected: bool, optional

    :param output_to_file:
        If ``True``, writes the output to a file named ``Widom_Output.out`` in the ``results`` directory. Default is ``True``.
    :type output_to_file: bool, optional

    :param save_only_adsorbate:
        If ``True``, saves only the adsorbate atoms in the trajectory file. Default is ``False``.
    :type save_only_adsorbate: bool, optional

    :param output_folder:
        Folder to save the output files. If ``None``, a folder named ``results_<T>_<P>`` will be created.
    :type output_folder: str or None, optional

    :param debug:
        If ``True``, enables debug mode with more verbose output. Default is ``False``.
    :type debug: bool, optional

    :param random_seed:
        Random seed for reproducibility. Default is ``None``.
    :type random_seed: int or None, optional

    :param cutoff_radius:
        Interaction potential cut-off radius used to estimate the minimum unit cell. Default is ``6.0``.
    :type cutoff_radius: float, optional

    :param automatic_supercell:
        Whether to automatically create a supercell based on the cutoff radius. Default is ``True``.
    :type automatic_supercell: bool, optional
    """

    def __init__(
        self,
        framework_atoms: ase.Atoms,
        adsorbate_atoms: Adsorbate,
        temperature: float,
        calculator: calculator.Calculator,
        vdw_radii: NDArray[np.float64],
        vdw_factor: float = 0.6,
        overlap_tolerance: float = 0.0,
        adsorbate_calculator: calculator.Calculator | None = None,
        max_deltaE: float = 1.555,
        save_every: int = 100,
        print_every: int = 1,
        device: str = "cpu",
        save_snapshots: bool = True,
        save_rejected: bool = False,
        output_to_file: bool = True,
        save_only_adsorbate: bool = False,
        output_folder: str | None = None,
        debug: bool = False,
        random_seed: int | None = None,
        cutoff_radius: float = 6.0,
        automatic_supercell: bool = True,
        incremental_energy: bool = False,
        cbmc: CBMCBias | None = None,
    ) -> None:
        """
        Initialize the Widom insertion simulation.
        """

        # cell of the framework as given (before any automatic supercell), for the CBMC grids
        unit_cell = np.array(framework_atoms.get_cell(), dtype=float)

        # the CBMC bias needs framework charges for charged guests: a CIF without charges gets
        # PACMAN DDEC6 charges (with a warning), or an error unless zero charges are approved
        # (used by the bias only; the framework and the model are left unchanged)
        bias_charges = None
        if cbmc is not None and cbmc.use_charges:
            bias_charges = bias_framework_charges(
                framework_atoms,
                (
                    adsorbate_atoms
                    if isinstance(adsorbate_atoms, (list, tuple))
                    else [adsorbate_atoms]
                ),
                approve_zero_charge=cbmc.approve_zero_charge,
                charge_type=cbmc.charge_type,
                log=lambda msg: print(msg, flush=True),
            )
        given_framework = framework_atoms.copy()

        super().__init__(
            calculator=calculator,
            adsorbate_calculator=adsorbate_calculator,
            framework_atoms=framework_atoms,
            adsorbates=adsorbate_atoms,
            temperature=temperature,
            pressure=0.0,
            device=device,
            vdw_radii=vdw_radii,
            vdw_factor=vdw_factor,
            overlap_tolerance=overlap_tolerance,
            max_deltaE=max_deltaE,
            save_every=save_every,
            print_every=print_every,
            save_rejected=save_rejected,
            output_to_file=output_to_file,
            output_folder=output_folder,
            debug=debug,
            fugacity_coeff=0.0,
            random_seed=random_seed,
            cutoff_radius=cutoff_radius,
            automatic_supercell=automatic_supercell,
        )

        self.logger: WidomLogger = WidomLogger(simulation=self, output_file=self.out_file)
        # Check if there is only on adsorbate molecule
        if len(self.adsorbates) != 1:
            raise ValueError(
                "Widom insertion method currently supports only one adsorbate molecule."
            )

        self.start_time = datetime.now()

        self.void_fraction = 1

        self.minimum_configuration: ase.Atoms = self.framework.copy()
        self.minimum_energy: float = 0
        self.base_iteration = 0
        self.n_adsorbates = {adsorbate_atoms.name: 0}

        self._n_splits: int = 5
        self._int_energy_list: list[float] = []
        self._weight_list: list[float] = []
        self._block_counts: NDArray[np.int64] = np.zeros(self._n_splits, dtype=np.int64)
        self._block_sum_boltz: NDArray[np.float64] = np.zeros(self._n_splits, dtype=np.float64)
        self._block_sum_e_boltz: NDArray[np.float64] = np.zeros(self._n_splits, dtype=np.float64)

        self.kH: float = 0.0
        self.kH_std_dv: float = 0.0
        self.dH: float = 0.0
        self.dH_std_dv: float = 0.0

        # Single-molecule energy differences instead of full-system energies (classical LJ / Ewald models only)
        self.incremental = (
            IncrementalClassical.from_model(calculator) if incremental_energy else None
        )

        self.MAX_ENERGY_ERROR = 1e10
        self.save_snapshots = save_snapshots
        self.save_only_adsorbate = save_only_adsorbate

        # Configurational-bias insertion / deletion (RASPA-like). The bias grids are built
        # on the (super)cell actually simulated, hence after the framework has been set.
        self.cbmc = cbmc
        if self.cbmc is not None:
            # repetitions of the given cell in the simulated one (ideal_supercell is
            # recomputed on the supercell by BaseSimulator, so it cannot be used here)
            reps = np.rint(np.diag(np.array(self.framework.get_cell()) @ np.linalg.inv(unit_cell)))
            if bias_charges is not None:
                self.cbmc.framework_charges = map_to_supercell(  # type: ignore
                    bias_charges, given_framework, self.framework
                )
            self.cbmc.setup(self.framework, reps.astype(int), self.adsorbates, self.beta)

    @property
    def int_energy_list(self) -> NDArray[np.float64]:
        """
        Get the list of interaction energies for the current simulation.

        Returns
        -------
            np.ndarray: The list of interaction energies for the current simulation.
        """
        return np.array(self._int_energy_list)

    @property
    def boltz_fac(self) -> NDArray[np.float64]:
        """
        Get the Boltzmann factors for the current interaction energy list.

        Returns
        -------
            np.ndarray: The Boltzmann factors for the current interaction energy list.
        """
        return np.array(self._weight_list)
        # return np.exp(-self.beta * self.int_energy_list)

    @property
    def non_overlapped_count(self) -> int:
        """
        Get the number of non-overlapped insertions in the current simulation.

        Returns
        -------
            int: The number of non-overlapped insertions in the current simulation.
        """

        return len([e for e in self.int_energy_list if e < self.MAX_ENERGY_ERROR])

    def _record_energy(self, deltaE: float, weight: float) -> None:
        """
        Record a single insertion energy and update O(1) running block sums.

        Parameters
        ----------
            deltaE: float
                The insertion energy to record.
            weight: float
                The Boltzmann factor associated with the insertion energy.
        """
        b = len(self._int_energy_list) % self._n_splits
        self._int_energy_list.append(deltaE)
        self._weight_list.append(weight)

        self._block_counts[b] += 1
        self._block_sum_boltz[b] += weight
        self._block_sum_e_boltz[b] += deltaE * weight

    def _compute_kH(self) -> float:
        """
        Compute the Henry coefficient (kH) using the Boltzmann factors.

        kH = β <exp(-β ΔE)> / ρ [mol kg-1 Pa-1]

        where ρ is the framework density in kg/m3.

        Returns
        -------
            float: The Henry coefficient in mol kg-1 Pa-1
        """
        n = len(self._int_energy_list)
        if n == 0:
            return 0.0

        mean_boltz = float(self._block_sum_boltz.sum()) / n
        return (
            self.beta
            * mean_boltz
            * (units.J / (units.mol * self.framework_density * 1e3))  # 1e3 converts kg/m3 to g/cm3
        )

    def _compute_kH_std(self) -> float:
        """
        Compute the standard deviation of the Henry coefficient (kH) using the Boltzmann factors.

        kH = β <exp(-β ΔE)> / ρ [mol kg-1 Pa-1]

        It uses _n_splits to compute the standard deviation of the Henry coefficient.


        Returns
        -------
            float: The standard deviation of the Henry coefficient in mol kg-1 Pa-1
        """

        if len(self._int_energy_list) <= self._n_splits:
            return 0.0

        block_means = self._block_sum_boltz / self._block_counts

        kH_blocks = (
            self.beta
            * block_means
            * (units.J / (units.mol * self.framework_density * 1e3))  # 1e3 converts kg/m3 to g/cm3
        )
        return float(kH_blocks.std())

    def _compute_dH(self) -> float:
        """
        Compute the enthalpy of adsorption (ΔH^0) using the integral energy list and Boltzmann factors.

        ΔH^0 = < ΔE * exp(-β ΔE) > / <exp(-β ΔE)> - kB.T # [kJ/mol]

        Returns
        -------
            float: The ΔH^0 energy in kJ/mol
        """
        sum_boltz = float(self._block_sum_boltz.sum())

        if sum_boltz == 0.0:
            return 0.0

        sum_e_boltz = float(self._block_sum_e_boltz.sum())

        return ((sum_e_boltz / sum_boltz) - units.kB * self.T) / (units.kJ / units.mol)

    def _compute_dH_std(self) -> float:
        """
        Compute the standard deviation of the enthalpy of adsorption (ΔH^0) using the integral energy list and Boltzmann factors.

        ΔH^0 = < ΔE * exp(-β ΔE) > / <exp(-β ΔE)> - kB.T # [kJ/mol]

        It uses _n_splits to compute the standard deviation of the enthalpy of adsorption.

        Returns
        -------
            float: The standard deviation of ΔH^0 energy in kJ/mol
        """

        if len(self._int_energy_list) <= self._n_splits or np.any(self._block_sum_boltz == 0.0):
            return 0.0

        dH_blocks = ((self._block_sum_e_boltz / self._block_sum_boltz) - units.kB * self.T) / (
            units.kJ / units.mol
        )
        return float(dH_blocks.std())

    def _save_rejected_if_enabled(self, atoms_trial: ase.Atoms) -> None:
        """
        Helper to conditionally write the rejected configuration to the trajectory.

        Parameters
        ----------
        atoms_trial : ase.Atoms
            The trial configuration that was rejected.
        """
        if self.save_rejected:
            self.rejected_trajectory.write(atoms_trial)  # type: ignore

    def _save_state(
        self,
    ) -> None:
        """
        Save the current state of the simulation if the iteration matches the save frequency.
        """

        np.save(
            os.path.join(self.out_folder, f"int_energy_{self.P:.5f}.npy"),
            np.array(self.int_energy_list),
        )

        np.save(
            os.path.join(self.out_folder, f"weights_{self.P:.5f}.npy"),
            np.array(self._weight_list),
        )

    def _save_minimum_configuration(self, deltaE: float, atoms_trial: ase.Atoms) -> None:
        """
        Save the minimum energy configuration found during the simulation if the latest insertion has a lower energy.

        Parameters
        ----------
        deltaE : float
            The change in energy associated with the latest insertion.
        atoms_trial : ase.Atoms
            The trial configuration of the latest insertion.
        """

        if deltaE < self.minimum_energy:
            self.minimum_configuration = atoms_trial.copy()
            self.minimum_energy = deltaE
            tmp_name = f"minimum_configuration_{deltaE / (units.kJ / units.mol):.2f}.cif"

            write(
                os.path.join(os.path.join(self.out_folder, "Movies", tmp_name)),
                atoms_trial,
                format="cif",
            )

    def update_statistics(self) -> None:
        """
        Update the statistics of the Widom insertion method after a new insertion.
        """
        self.kH = self._compute_kH()
        self.dH = self._compute_dH()

        # Calculate standard deviation using cross-validation
        self.kH_std_dv = self._compute_kH_std()
        self.dH_std_dv = self._compute_dH_std()

    def save_results(self, file_name: str = "Widom_Results.json") -> None:
        """
        Save a json file with the main results of the simulation.

        Parameters
        ----------
        file_name : str, optional
            Name of the output json file (default is 'Widom_Results.json').
        """

        results = {
            "code_version": VERSION,
            "random_seed": self.random_seed,
            "enlapsed_time_hours": (datetime.now() - self.start_time).total_seconds() / 3600,
            "total_insertions": len(self._int_energy_list),
            "temperature_K": self.T,
            "henry_coefficient_mol_kg-1_Pa-1": self.kH,
            "henry_coefficient_std_mol_kg-1_Pa-1": self.kH_std_dv,
            "enthalpy_of_adsorption_kJ_mol-1": self.dH,
            "enthalpy_of_adsorption_std_kJ_mol-1": self.dH_std_dv,
        }

        with open(os.path.join(self.out_folder, file_name), "w") as f:
            json.dump(results, f, indent=4)

    def restart(self) -> None:
        """
        Restart the simulation from the last state.

        This method loads the last saved state from the trajectory file and restores the simulation to that state.
        It also loads the uptake, total energy, and total adsorbates lists from the saved files if they exist.
        """

        print("Restarting simulation...")

        # Check if the energy file exists
        energy_file_path = os.path.join(self.out_folder, f"int_energy_{self.P:.5f}.npy")
        weights_file_path = os.path.join(self.out_folder, f"weights_{self.P:.5f}.npy")
        if not os.path.exists(energy_file_path):
            print(
                f"WARNING: No saved state found at {energy_file_path}. Starting a new simulation."
            )
            self.logger.warnings.append(
                f"WARNING: No saved state found at {energy_file_path}. Starting a new simulation."
            )
            return

        loaded_energies = np.load(energy_file_path)
        loaded_weights = (
            np.load(weights_file_path)
            if os.path.exists(weights_file_path)
            else np.exp(-self.beta * loaded_energies)
        )

        self._int_energy_list = loaded_energies.tolist()
        self._weight_list = loaded_weights.tolist()
        self.base_iteration = len(self._int_energy_list)

        # Rebuild the 5 round-robin block accumulators in one pass
        self._block_counts.fill(0)
        self._block_sum_boltz.fill(0.0)
        self._block_sum_e_boltz.fill(0.0)

        for b in range(self._n_splits):
            chunk = loaded_energies[b :: self._n_splits]
            if chunk.size > 0:
                w = np.exp(-self.beta * chunk)
                self._block_counts[b] = chunk.size
                self._block_sum_boltz[b] = float(w.sum())
                self._block_sum_e_boltz[b] = float(np.dot(chunk, w))

        self.update_statistics()
        self.logger.print_restart_info()

    def try_insertion(self) -> tuple[float, float, ase.Atoms]:
        """
        Try to insert a new adsorbate molecule into the framework.
        This method randomly places the adsorbate in the framework and checks for van der Waals overlap.
        If there is no overlap, it calculates the new potential energy and decides whether to accept the insertion
        based on the acceptance criteria.

        Returns
        -------
        deltaE : float
            The change in energy associated with the insertion. If the insertion fails, returns a large value (1000.0).
        weight : float
            The Boltzmann factor associated with the insertion energy.
        atoms_trial : ase.Atoms
            The trial configuration after the insertion attempt.
        """

        if self.cbmc is not None:
            pos, u_bias, logw = self.cbmc.grow(
                name=self.adsorbates[0].name,
                others=self.cbmc.others(self.current_system),
                rng=self.rnd_generator,
                cell=self.framework.cell.array,
            )
            mol = self.adsorbates[0].structure.copy()
            mol.set_positions(pos)
            atoms_trial = self.framework + mol
        else:
            u_bias, logw = 0.0, 0.0
            atoms_trial = random_mol_insertion(
                framework=self.framework,
                molecule=self.adsorbates[0].structure,
                rnd_generator=self.rnd_generator,
            )

        overlaped = check_overlap_vesin(
            atoms=atoms_trial,
            group1_indices=np.arange(len(self.framework)),
            group2_indices=np.arange(len(self.framework), len(atoms_trial)),
            vdw_radii=self.vdw_radii,
            overlap_tolerance=self.overlap_tolerance,
        )

        if overlaped:
            # Add interaction energy to the info dictionary
            atoms_trial.info["interaction_energy"] = self.MAX_ENERGY_ERROR
            return self.MAX_ENERGY_ERROR, 0.0, atoms_trial

        # Set the same calculator to the trial atoms
        atoms_trial.calc = self.calculator

        # Energy calculation
        if self.incremental is not None:
            d_cross, _ = self.incremental.insertion(
                self.current_system, atoms_trial[len(self.current_system) :]
            )
            # ΔE is the interaction energy of the trial configuration
            deltaE = d_cross
        else:
            atoms_trial.calc = self.calculator
            e_new = atoms_trial.get_potential_energy()

            # Calculate the interaction energy of the trial configuration
            # ΔE (N -> N + 1) = E_new - (E_old + E_adsorbate)
            deltaE = e_new - (
                self.framework_energy + self.adsorbate_energy[self.adsorbates[0].name]
            )

        # Add interaction energy to the info dictionary
        atoms_trial.info["interaction_energy"] = deltaE

        weight = math.exp(logw - self.beta * (deltaE - u_bias))

        return deltaE, weight, atoms_trial

    def step(self, iteration: int) -> None:
        """
        Run a single iteration of the Widom insertion method.

        Parameters
        ----------
        iteration : int
            The current iteration number.
        """
        actual_iteration = iteration + self.base_iteration

        step_time_start = datetime.now()

        deltaE, weight, atoms_trial = self.try_insertion()

        self._record_energy(deltaE, weight)

        self._save_minimum_configuration(deltaE, atoms_trial)  # type: ignore

        # Only save energy list (and optional snapshot) on save_every
        if actual_iteration % self.save_every == 0:
            self._save_state()
            if self.save_snapshots:
                self._save_trajectory(
                    atoms=(
                        atoms_trial[self.n_atoms_framework :]
                        if self.save_only_adsorbate
                        else atoms_trial
                    ),
                )

        # Only calculate statistics and print on print_every (O(1))
        if actual_iteration % self.print_every == 0:
            self.update_statistics()
            self.logger.print_iteration_info(
                [
                    actual_iteration,
                    deltaE,
                    deltaE / (units.kJ / units.mol),
                    self.kH,
                    self.dH,
                    (datetime.now() - step_time_start).total_seconds(),
                ],
            )

    def run(self, N: int) -> None:
        """
        Run the Widom insertion method for N iterations.

        Parameters
        ----------
        N : int
            The number of iterations to run.
        """

        self.logger.print_run_header()

        for iteration in tqdm(range(1, N + 1), disable=(self.out_file is None), desc="Widom Step"):
            self.step(iteration)

        # Ensure final statistics and state are always synced when N % freq != 0
        self.update_statistics()
        if N > 0 and (N + self.base_iteration) % self.save_every != 0:
            self._save_state()
