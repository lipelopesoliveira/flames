from __future__ import annotations

from abc import ABC
from collections.abc import Sequence

import numpy as np
from ase import units
from numpy.typing import NDArray


class BaseEOS(ABC):
    """
    Abstract base class for Equations of State.
    Contains generic thermodynamic properties and relationships.
    """

    def __init__(
        self,
        molar_mass: float = 1.0,
        Tc: float = 1.0,
        Pc: float = 1.0,
        omega: float = 1.0,
    ) -> None:
        """Initialize the base EOS with a molar mass.
        Parameters:
        -----------
        molar_mass (float): Molar mass of the substance (g/mol).
        """
        self._molar_mass = molar_mass
        self.Tc = Tc
        self.Pc = Pc
        self.omega = omega

        # Universal gas constant in J/(mol*K)
        self.R = units.kB / units.J * units.mol

    def get_stable_phase_properties(
        self, temperature: float, pressure: float
    ) -> tuple[float, float, str]:
        """
        Returns the compressibility (Z), fugacity coefficient (phi), and phase name of the stable phase.
        This method should be implemented by subclasses to provide specific EOS calculations.
        """
        return 1, 1, "Ideal Gas"  # Default implementation for ideal gas behavior

    def get_compressibility(self, temperature: float, pressure: float) -> float:
        """Calculate the compressibility factor Z for the thermodynamically stable phase."""
        Z, _, _ = self.get_stable_phase_properties(temperature, pressure)
        return Z

    @property
    def molar_mass(self) -> float:
        return self._molar_mass

    @molar_mass.setter
    def molar_mass(self, value: float) -> None:
        if value <= 0:
            raise ValueError("Molar mass must be greater than zero.")
        self._molar_mass = value

    def get_fugacity_coefficient(self, temperature: float, pressure: float) -> float:
        """Calculate the fugacity coefficient phi for the thermodynamically stable phase."""
        _, phi, _ = self.get_stable_phase_properties(temperature, pressure)
        return phi

    def get_phase_state(self, temperature: float, pressure: float) -> str:
        """Returns a string indicating the current thermodynamically stable phase."""
        _, _, phase = self.get_stable_phase_properties(temperature, pressure)
        return phase

    def get_bulk_phase_density(self, temperature: float, pressure: float) -> float:
        """
        Calculate the bulk phase density using the compressibility factor.

        Parameters:
        -----------
        temperature (float):
            Temperature in Kelvin.
        pressure (float):
            Pressure in Pascals.

        Returns:
        --------
        density (float):
            Bulk phase density in kg/m^3
        """
        Z = self.get_compressibility(temperature, pressure)
        molar_volume = self.R * temperature * Z / pressure if pressure != 0 else float("inf")

        density = 1e-3 * self.molar_mass / molar_volume
        return float(density)

    def get_bulk_phase_molar_density(self, temperature: float, pressure: float) -> float:
        """
        Calculate the equivalent bulk phase molar density.

        Parameters:
        -----------
        temperature (float):
            Temperature in Kelvin.
        pressure (float):
            Pressure in Pascals.

        Returns:
        --------
        molar_density (float):
            Bulk phase molar density in mol/m^3

        """
        Z = self.get_compressibility(temperature, pressure)
        molar_volume = self.R * temperature * Z / pressure if pressure != 0 else float("inf")

        molar_density = 1 / molar_volume
        return float(molar_density)


class PengRobinsonEOS(BaseEOS):
    """
    Peng-Robinson Equation of State implementation.

    This class calculates the compressibility factor and fugacity coefficient
    based on the Peng-Robinson EOS, which is widely used for corrections to
    real gas behavior.

    Attributes:
        Tc (float): Critical temperature of the substance (K).
        Pc (float): Critical pressure of the substance (Pa).
        omega (float): Acentric factor of the substance.
        molar_mass (float): Molar mass of the substance (g/mol).

    Methods:
        get_compressibility(): Calculates the compressibility factor Z.
        get_fugacity_coefficient(): Calculates the fugacity coefficient phi.
        get_bulk_phase_density(): Calculates the bulk phase density (kg/m^3).
        get_bulk_phase_molar_density(): Calculates the bulk phase molar density (mol/m^3).

    """

    def __init__(
        self,
        criticalTemperature: float,
        criticalPressure: float,
        acentricFactor: float,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.Tc = criticalTemperature
        self.Pc = criticalPressure
        self.omega = acentricFactor

        # Peng-Robinson specific constants calculation
        nc = (1 + (4 - np.sqrt(8)) ** (1 / 3) + (4 + np.sqrt(8)) ** (1 / 3)) ** (-1)
        self.omega_a = (8 + 40 * nc) / (49 - 37 * nc)
        self.omega_b = nc / (3 + nc)

        self.a = self.omega_a * self.R**2 * self.Tc**2 / self.Pc
        self.b = self.omega_b * self.R * self.Tc / self.Pc

        self.kappa = 0.37464 + 1.54226 * self.omega - 0.26992 * self.omega**2

    def __repr__(self) -> str:
        return (
            f"PengRobinsonEOS(Tc={self.Tc}, Pc={self.Pc}, omega={self.omega}, "
            f"molar_mass={self.molar_mass})"
        )

    def __str__(self) -> str:
        return (
            f"Peng-Robinson EOS with Tc={self.Tc} K, Pc={self.Pc} Pa, "
            f"omega={self.omega}, molar mass={self.molar_mass} kg/mol"
        )

    def __eq__(self, other) -> bool:
        if not isinstance(other, PengRobinsonEOS):
            return NotImplemented
        return (
            bool(np.isclose(self.Tc, other.Tc))
            and bool(np.isclose(self.Pc, other.Pc))
            and bool(np.isclose(self.omega, other.omega))
            and bool(np.isclose(self.molar_mass, other.molar_mass))
        )

    def reducedTemperature(self, temperature: float) -> float:
        return temperature / self.Tc

    def alpha(self, temperature: float) -> float:
        """Calculate the temperature-dependent alpha parameter for the PR EOS."""
        return (1 + self.kappa * (1 - np.sqrt(self.reducedTemperature(temperature)))) ** 2

    def calculate_eos_parameters(self, temperature: float, pressure: float) -> tuple[float, float]:
        """Calculate parameters A and B for the PR EOS."""
        A = self.a * self.alpha(temperature) * pressure / (self.R**2 * temperature**2)
        B = self.b * pressure / (self.R * temperature)
        return A, B

    def _calculate_phi_for_z(self, Z: float, A: float, B: float) -> float:
        """Helper method to calculate fugacity coefficient for a specific Z root."""
        ln_phi = (
            (Z - 1)
            - np.log(Z - B)
            - A
            / (2 * np.sqrt(2) * B)
            * np.log((Z + (1 + np.sqrt(2)) * B) / (Z + (1 - np.sqrt(2)) * B))
        )
        return float(np.exp(ln_phi))

    def get_stable_phase_properties(
        self, temperature: float, pressure: float
    ) -> tuple[float, float, str]:
        """
        Finds all physical roots of the PR cubic equation and determines the stable phase.
        Returns:
        --------
        Z (float): Compressibility factor of the stable phase.
        phi (float): Fugacity coefficient of the stable phase.
        phase (str): Description of the stable phase. Can be:
            - "Fluid is supercritical"
            - "Fluid is a vapour"
            - "Fluid is a liquid"
            - "Vapour=stable, Liquid=metastable"
            - "Liquid=stable, Vapour=metastable"
            - "Vapor-Liquid Equilibrium"
        """
        if pressure < 0:
            raise ValueError("Pressure must be non-negative.")
        if pressure == 0.0:
            return 1.0, 1.0, "Ideal Gas"

        A, B = self.calculate_eos_parameters(temperature, pressure)
        coefficients = [1, -(1 - B), (A - 2 * B - 3 * B**2), -(A * B - B**2 - B**3)]

        # Calculate all roots
        roots = np.roots(coefficients)

        # Filter for real roots
        real_roots = roots[np.isclose(roots.imag, 0)].real

        # Filter for physical roots (compressibility must be greater than excluded volume B)
        physical_roots = np.sort(real_roots[real_roots > B])

        if len(physical_roots) == 0:
            raise ValueError("No physical roots (Z > B) found for given conditions.")

        elif len(physical_roots) == 1:
            # Single phase region
            Z = float(physical_roots[0])
            phi = self._calculate_phi_for_z(Z, A, B)

            # Classify the single phase based on critical point
            if temperature > self.Tc and pressure > self.Pc:
                phase = "Fluid is supercritical"
            elif temperature < self.Tc and pressure < self.Pc:
                phase = "Fluid is a vapour"
            else:
                phase = "Fluid is a liquid"

        # Two-phase region (2 or 3 real roots)
        # If 3 real roots, the middle root is non-physical and
        # usually filtered/ignored by taking min/max
        elif len(physical_roots) == 2 or len(physical_roots) == 3:
            Z_liquid = float(physical_roots[0])  # Smallest root
            Z_vapour = float(physical_roots[-1])  # Largest root

            phi_liquid = self._calculate_phi_for_z(Z_liquid, A, B)
            phi_vapor = self._calculate_phi_for_z(Z_vapour, A, B)

            # The most stable phase has the lowest fugacity coefficient
            if np.isclose(phi_vapor, phi_liquid, rtol=1e-5):
                Z, phi, phase = Z_vapour, phi_vapor, "Vapor-Liquid Equilibrium"

            elif phi_vapor < phi_liquid:
                Z, phi, phase = Z_vapour, phi_vapor, "Vapour=stable, Liquid=metastable"
            else:
                Z, phi, phase = Z_liquid, phi_liquid, "Liquid=stable, Vapour=metastable"

        else:
            raise ValueError(
                "Unexpected number of physical roots found. Check EOS parameters."
                f"Number of physical roots: {len(physical_roots)}"
            )

        return Z, phi, phase


class PengRobinsonMixtureEOS:
    """
    Multi-component Peng-Robinson Equation of State using classical van der Waals
    one-fluid mixing rules.

    Reduces identically to :class:`PengRobinsonEOS` for a single real-gas component
    and to the ideal gas law when all components use :class:`BaseEOS` (or at ``P = 0``).

    Parameters
    ----------
    components : Sequence[BaseEOS]
        Equation of state object for each component in the mixture.
        Components using :class:`BaseEOS` (ideal gas) contribute ``a_i = 0, b_i = 0``.
    mol_fractions : Sequence[float] | NDArray[np.float64]
        Bulk gas-phase mole fractions ``y_i`` for each component (must sum to 1).
    binary_interaction_params : NDArray[np.float64] | None, optional
        Symmetric matrix of binary interaction parameters ``k_ij`` with zeros on the
        diagonal. Defaults to all zeros.
    """

    def __init__(
        self,
        components: Sequence[BaseEOS],
        mol_fractions: Sequence[float] | NDArray[np.float64],
        binary_interaction_params: NDArray[np.float64] | None = None,
    ) -> None:
        if len(components) == 0:
            raise ValueError("At least one component EOS must be provided.")
        if len(components) != len(mol_fractions):
            raise ValueError(
                f"Number of components ({len(components)}) must match number of "
                f"mole fractions ({len(mol_fractions)})."
            )

        y = np.asarray(mol_fractions, dtype=float)
        if np.any(y < 0):
            raise ValueError("Mole fractions must be non-negative.")
        if not np.isclose(y.sum(), 1.0):
            raise ValueError(f"Mole fractions must sum to 1. Current sum: {y.sum()}")

        n = len(components)
        if binary_interaction_params is None:
            k_ij = np.zeros((n, n), dtype=float)
        else:
            k_ij = np.asarray(binary_interaction_params, dtype=float)
            if k_ij.shape != (n, n):
                raise ValueError(
                    f"binary_interaction_params must have shape {(n, n)}, got {k_ij.shape}."
                )

        self.components: list[BaseEOS] = list(components)
        self.mol_fractions: NDArray[np.float64] = y
        self.k_ij: NDArray[np.float64] = k_ij
        self.R: float = float(units.kB / units.J * units.mol)

    def _component_ab(self, temperature: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return pure-component a_i(T) and b_i arrays (zeros for ideal-gas BaseEOS)."""
        n = len(self.components)
        a_i = np.zeros(n, dtype=float)
        b_i = np.zeros(n, dtype=float)
        for idx, comp in enumerate(self.components):
            if isinstance(comp, PengRobinsonEOS):
                a_i[idx] = comp.a * comp.alpha(temperature)
                b_i[idx] = comp.b
        return a_i, b_i

    @staticmethod
    def _mix_phi_for_z(Z: float, A: float, B: float) -> float:
        """Mixture fugacity coefficient exp(sum_i y_i ln phi_i) for root selection."""
        sqrt2 = np.sqrt(2.0)
        ln_phi_mix = (
            (Z - 1.0)
            - np.log(Z - B)
            - A / (2.0 * sqrt2 * B) * np.log((Z + (1.0 + sqrt2) * B) / (Z + (1.0 - sqrt2) * B))
        )
        return float(np.exp(ln_phi_mix))

    def _component_phis_for_z(
        self,
        Z: float,
        A: float,
        B: float,
        a_ij: NDArray[np.float64],
        a_mix: float,
        b_i: NDArray[np.float64],
        b_mix: float,
    ) -> list[float]:
        """Calculate partial fugacity coefficients phi_i for every component at root Z."""
        sqrt2 = np.sqrt(2.0)
        log_term = np.log((Z + (1.0 + sqrt2) * B) / (Z + (1.0 - sqrt2) * B))
        prefactor = A / (2.0 * sqrt2 * B)

        phis: list[float] = []
        for idx in range(len(self.components)):
            b_ratio = b_i[idx] / b_mix
            a_term = (
                2.0 * float(np.dot(self.mol_fractions, a_ij[idx])) / a_mix if a_mix > 0 else 0.0
            )
            ln_phi_i = (
                b_ratio * (Z - 1.0) - np.log(Z - B) - prefactor * (a_term - b_ratio) * log_term
            )
            phis.append(float(np.exp(ln_phi_i)))
        return phis

    def get_stable_phase_properties(
        self, temperature: float, pressure: float
    ) -> tuple[float, list[float], str]:
        """
        Solve the Peng-Robinson mixture cubic EOS and return the thermodynamically
        stable compressibility factor ``Z``, component fugacity coefficients ``[phi_i]``,
        and phase description.
        """
        if pressure < 0:
            raise ValueError("Pressure must be non-negative.")

        n = len(self.components)
        if pressure == 0.0:
            return 1.0, [1.0] * n, "Ideal Gas"

        a_i, b_i = self._component_ab(temperature)
        b_mix = float(np.dot(self.mol_fractions, b_i))
        if b_mix == 0.0:
            return 1.0, [1.0] * n, "Ideal Gas"

        a_ij = np.sqrt(np.outer(a_i, a_i)) * (1.0 - self.k_ij)
        a_mix = float(self.mol_fractions @ a_ij @ self.mol_fractions)

        A = a_mix * pressure / (self.R**2 * temperature**2)
        B = b_mix * pressure / (self.R * temperature)

        coefficients = [1.0, -(1.0 - B), (A - 2.0 * B - 3.0 * B**2), -(A * B - B**2 - B**3)]
        roots = np.roots(coefficients)
        real_roots = roots[np.isclose(roots.imag, 0)].real
        physical_roots = np.sort(real_roots[real_roots > B])

        if len(physical_roots) == 0:
            raise ValueError("No physical roots (Z > B) found for given mixture conditions.")

        if len(physical_roots) == 1:
            Z = float(physical_roots[0])
            pr_mask = [isinstance(c, PengRobinsonEOS) for c in self.components]
            pr_y_sum = sum(y for y, is_pr in zip(self.mol_fractions, pr_mask) if is_pr)
            tc_mix = (
                sum(
                    y * c.Tc
                    for y, c, is_pr in zip(self.mol_fractions, self.components, pr_mask)
                    if is_pr
                )
                / pr_y_sum
            )
            pc_mix = (
                sum(
                    y * c.Pc
                    for y, c, is_pr in zip(self.mol_fractions, self.components, pr_mask)
                    if is_pr
                )
                / pr_y_sum
            )
            if temperature > tc_mix and pressure > pc_mix:
                phase = "Fluid is supercritical"
            elif temperature < tc_mix and pressure < pc_mix:
                phase = "Fluid is a vapour"
            else:
                phase = "Fluid is a liquid"
        elif len(physical_roots) in (2, 3):
            Z_liquid = float(physical_roots[0])
            Z_vapour = float(physical_roots[-1])

            phi_liquid = self._mix_phi_for_z(Z_liquid, A, B)
            phi_vapor = self._mix_phi_for_z(Z_vapour, A, B)

            if np.isclose(phi_vapor, phi_liquid, rtol=1e-5):
                Z, phase = Z_vapour, "Vapor-Liquid Equilibrium"
            elif phi_vapor < phi_liquid:
                Z, phase = Z_vapour, "Vapour=stable, Liquid=metastable"
            else:
                Z, phase = Z_liquid, "Liquid=stable, Vapour=metastable"
        else:
            raise ValueError(
                "Unexpected number of physical roots found. Check EOS parameters."
                f"Number of physical roots: {len(physical_roots)}"
            )

        phis = self._component_phis_for_z(Z, A, B, a_ij, a_mix, b_i, b_mix)
        return Z, phis, phase

    def get_compressibility(self, temperature: float, pressure: float) -> float:
        """Return the compressibility factor ``Z`` of the mixture."""
        Z, _, _ = self.get_stable_phase_properties(temperature, pressure)
        return Z

    def get_fugacity_coefficients(self, temperature: float, pressure: float) -> list[float]:
        """Return partial fugacity coefficients ``[phi_i]`` for each component."""
        _, phis, _ = self.get_stable_phase_properties(temperature, pressure)
        return phis

    def get_bulk_phase_molar_density(self, temperature: float, pressure: float) -> float:
        """Return total bulk molar density ``P / (Z R T)`` in mol/m^3."""
        if pressure == 0.0:
            return 0.0
        Z = self.get_compressibility(temperature, pressure)
        molar_volume = self.R * temperature * Z / pressure
        return float(1.0 / molar_volume)

    def get_component_bulk_molar_densities(
        self, temperature: float, pressure: float
    ) -> list[float]:
        """Return bulk molar density ``y_i * rho_mix`` in mol/m^3 for each component."""
        rho_mix = self.get_bulk_phase_molar_density(temperature, pressure)
        return [float(y * rho_mix) for y in self.mol_fractions]

    def get_component_bulk_densities(self, temperature: float, pressure: float) -> list[float]:
        """Return bulk mass density ``1e-3 * M_i * y_i * rho_mix`` in kg/m^3 for each component."""
        molar_densities = self.get_component_bulk_molar_densities(temperature, pressure)
        return [
            float(1e-3 * comp.molar_mass * rho)
            for comp, rho in zip(self.components, molar_densities)
        ]

    def get_bulk_phase_density(self, temperature: float, pressure: float) -> float:
        """Return total bulk mass density in kg/m^3."""
        return float(sum(self.get_component_bulk_densities(temperature, pressure)))
