from __future__ import annotations

from abc import ABC
from collections.abc import Sequence

import numpy as np
from ase import units
from numpy.typing import NDArray


class BaseEOS(ABC):
    """
    Abstract base class for Equations of State (EOS).

    Provides generic thermodynamic property calculations and defaults to
    ideal-gas behavior (``Z = 1``, ``phi = 1``). Subclasses should override
    :meth:`get_stable_phase_properties` to implement real-fluid models.

    Parameters
    ----------
    molar_mass : float, default=1.0
        Molar mass of the substance in g/mol. Must be strictly positive.
    Tc : float, default=1.0
        Critical temperature in K.
    Pc : float, default=1.0
        Critical pressure in Pa.
    omega : float, default=1.0
        Acentric factor (dimensionless).
    """

    def __init__(
        self,
        molar_mass: float = 1.0,
        Tc: float = 1.0,
        Pc: float = 1.0,
        omega: float = 1.0,
    ) -> None:
        self.molar_mass = molar_mass
        self.Tc = Tc
        self.Pc = Pc
        self.omega = omega

        # Universal gas constant in J/(mol*K) derived from ase.units
        self.R: float = float(units.kB / units.J * units.mol)

    @property
    def molar_mass(self) -> float:
        """Molar mass of the substance in g/mol."""
        return self._molar_mass

    @molar_mass.setter
    def molar_mass(self, value: float) -> None:
        if value <= 0:
            raise ValueError("Molar mass must be greater than zero.")
        self._molar_mass = float(value)

    @staticmethod
    def _validate_state(temperature: float, pressure: float) -> None:
        """Validate that temperature is positive and pressure is non-negative."""
        if temperature <= 0:
            raise ValueError(f"Temperature must be positive, got {temperature} K.")
        if pressure < 0:
            raise ValueError(f"Pressure must be non-negative, got {pressure} Pa.")

    def get_stable_phase_properties(
        self,
        temperature: float,
        pressure: float,
    ) -> tuple[float, float, str]:
        """
        Return the compressibility factor, fugacity coefficient, and phase label
        for the thermodynamically stable phase.

        Defaults to ideal-gas behavior. Subclasses should override this method.

        Parameters
        ----------
        temperature : float
            Temperature in K. Must be strictly positive.
        pressure : float
            Pressure in Pa. Must be non-negative.

        Returns
        -------
        Z : float
            Compressibility factor (dimensionless).
        phi : float
            Fugacity coefficient (dimensionless).
        phase : str
            Description of the thermodynamically stable phase.

        Raises
        ------
        ValueError
            If ``temperature <= 0`` or ``pressure < 0``.
        """
        self._validate_state(temperature, pressure)
        return 1.0, 1.0, "Ideal Gas"

    def get_compressibility(self, temperature: float, pressure: float) -> float:
        """
        Calculate the compressibility factor ``Z`` for the stable phase.

        Parameters
        ----------
        temperature : float
            Temperature in K.
        pressure : float
            Pressure in Pa.

        Returns
        -------
        Z : float
            Compressibility factor (dimensionless).
        """
        Z, _, _ = self.get_stable_phase_properties(temperature, pressure)
        return Z

    def get_fugacity_coefficient(self, temperature: float, pressure: float) -> float:
        """
        Calculate the fugacity coefficient ``phi`` for the stable phase.

        Parameters
        ----------
        temperature : float
            Temperature in K.
        pressure : float
            Pressure in Pa.

        Returns
        -------
        phi : float
            Fugacity coefficient (dimensionless).
        """
        _, phi, _ = self.get_stable_phase_properties(temperature, pressure)
        return phi

    def get_phase_state(self, temperature: float, pressure: float) -> str:
        """
        Return the thermodynamically stable phase description.

        Parameters
        ----------
        temperature : float
            Temperature in K.
        pressure : float
            Pressure in Pa.

        Returns
        -------
        phase : str
            One of:
            - ``"Ideal Gas"``
            - ``"Fluid is supercritical"``
            - ``"Fluid is a vapour"``
            - ``"Fluid is a liquid"``
            - ``"Vapour=stable, Liquid=metastable"``
            - ``"Liquid=stable, Vapour=metastable"``
            - ``"Vapor-Liquid Equilibrium"``
        """
        _, _, phase = self.get_stable_phase_properties(temperature, pressure)
        return phase

    def get_bulk_phase_molar_density(self, temperature: float, pressure: float) -> float:
        """
        Calculate the bulk phase molar density ``P / (Z * R * T)``.

        Parameters
        ----------
        temperature : float
            Temperature in K.
        pressure : float
            Pressure in Pa.

        Returns
        -------
        molar_density : float
            Bulk phase molar density in mol/m^3.
        """
        Z = self.get_compressibility(temperature, pressure)
        if pressure == 0.0:
            return 0.0
        molar_volume = self.R * temperature * Z / pressure
        return float(1.0 / molar_volume)

    def get_bulk_phase_density(self, temperature: float, pressure: float) -> float:
        """
        Calculate the bulk phase mass density.

        Parameters
        ----------
        temperature : float
            Temperature in K.
        pressure : float
            Pressure in Pa.

        Returns
        -------
        density : float
            Bulk phase mass density in kg/m^3.
        """
        molar_density = self.get_bulk_phase_molar_density(temperature, pressure)
        # Convert molar_mass from g/mol to kg/mol via 1e-3
        return float(1e-3 * self.molar_mass * molar_density)


class PengRobinsonEOS(BaseEOS):
    """
    Single-component Peng-Robinson Equation of State.

    Calculates compressibility factors, fugacity coefficients, phase stability,
    and bulk densities for real fluids using the Peng-Robinson (1976) cubic EOS.

    Parameters
    ----------
    criticalTemperature : float
        Critical temperature ``Tc`` in K. Must be strictly positive.
    criticalPressure : float
        Critical pressure ``Pc`` in Pa. Must be strictly positive.
    acentricFactor : float
        Pitzer acentric factor ``omega`` (dimensionless).
    *args, **kwargs
        Additional arguments forwarded to :class:`BaseEOS` (e.g., ``molar_mass`` in g/mol).

    Raises
    ------
    ValueError
        If ``criticalTemperature <= 0`` or ``criticalPressure <= 0``.
    """

    def __init__(
        self,
        criticalTemperature: float,
        criticalPressure: float,
        acentricFactor: float,
        *args,
        **kwargs,
    ) -> None:
        if criticalTemperature <= 0:
            raise ValueError(f"Critical temperature must be positive, got {criticalTemperature} K.")
        if criticalPressure <= 0:
            raise ValueError(f"Critical pressure must be positive, got {criticalPressure} Pa.")

        super().__init__(*args, **kwargs)

        self.Tc = float(criticalTemperature)
        self.Pc = float(criticalPressure)
        self.omega = float(acentricFactor)

        # Peng-Robinson dimensionless constants
        nc = (1.0 + (4.0 - np.sqrt(8.0)) ** (1.0 / 3.0) + (4.0 + np.sqrt(8.0)) ** (1.0 / 3.0)) ** (
            -1.0
        )
        self.omega_a: float = float((8.0 + 40.0 * nc) / (49.0 - 37.0 * nc))
        self.omega_b: float = float(nc / (3.0 + nc))

        # Attraction parameter a [Pa * m^6 / mol^2] and covolume b [m^3 / mol]
        self.a: float = self.omega_a * self.R**2 * self.Tc**2 / self.Pc
        self.b: float = self.omega_b * self.R * self.Tc / self.Pc

        self.kappa: float = 0.37464 + 1.54226 * self.omega - 0.26992 * self.omega**2

    def __repr__(self) -> str:
        return (
            f"PengRobinsonEOS(Tc={self.Tc}, Pc={self.Pc}, omega={self.omega}, "
            f"molar_mass={self.molar_mass})"
        )

    def __str__(self) -> str:
        return (
            f"Peng-Robinson EOS with Tc={self.Tc} K, Pc={self.Pc} Pa, "
            f"omega={self.omega}, molar mass={self.molar_mass} g/mol"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PengRobinsonEOS):
            return NotImplemented
        return (
            bool(np.isclose(self.Tc, other.Tc))
            and bool(np.isclose(self.Pc, other.Pc))
            and bool(np.isclose(self.omega, other.omega))
            and bool(np.isclose(self.molar_mass, other.molar_mass))
        )

    def reducedTemperature(self, temperature: float) -> float:
        """
        Calculate the reduced temperature ``T_r = T / Tc``.

        Parameters
        ----------
        temperature : float
            Temperature in K.

        Returns
        -------
        Tr : float
            Reduced temperature (dimensionless).
        """
        return temperature / self.Tc

    def alpha(self, temperature: float) -> float:
        """
        Calculate the temperature-dependent Peng-Robinson ``alpha(T)`` function.

        Parameters
        ----------
        temperature : float
            Temperature in K.

        Returns
        -------
        alpha : float
            Dimensionless temperature correction factor for the attraction parameter.
        """
        return float(
            (1.0 + self.kappa * (1.0 - np.sqrt(self.reducedTemperature(temperature)))) ** 2
        )

    def calculate_eos_parameters(self, temperature: float, pressure: float) -> tuple[float, float]:
        """
        Calculate the dimensionless cubic EOS parameters ``A`` and ``B``.

        Parameters
        ----------
        temperature : float
            Temperature in K.
        pressure : float
            Pressure in Pa.

        Returns
        -------
        A : float
            Dimensionless attraction parameter ``a * alpha(T) * P / (R^2 * T^2)``.
        B : float
            Dimensionless covolume parameter ``b * P / (R * T)``.
        """
        A = self.a * self.alpha(temperature) * pressure / (self.R**2 * temperature**2)
        B = self.b * pressure / (self.R * temperature)
        return float(A), float(B)

    def _calculate_phi_for_z(self, Z: float, A: float, B: float) -> float:
        """
        Calculate the fugacity coefficient ``phi`` for a given compressibility root ``Z``.

        Parameters
        ----------
        Z : float
            Compressibility factor root (must satisfy ``Z > B``).
        A : float
            Dimensionless attraction parameter.
        B : float
            Dimensionless covolume parameter.

        Returns
        -------
        phi : float
            Fugacity coefficient (dimensionless).
        """
        sqrt2 = np.sqrt(2.0)
        ln_phi = (
            (Z - 1.0)
            - np.log(Z - B)
            - (A / (2.0 * sqrt2 * B)) * np.log((Z + (1.0 + sqrt2) * B) / (Z + (1.0 - sqrt2) * B))
        )
        return float(np.exp(ln_phi))

    def get_stable_phase_properties(
        self, temperature: float, pressure: float
    ) -> tuple[float, float, str]:
        """
        Solve the Peng-Robinson cubic equation and determine the stable phase.

        Finds all real physical roots (``Z > B``). When multiple roots exist,
        the thermodynamically stable phase is selected as the root with the
        lowest fugacity coefficient (lowest molar Gibbs energy).

        Parameters
        ----------
        temperature : float
            Temperature in K. Must be strictly positive.
        pressure : float
            Pressure in Pa. Must be non-negative.

        Returns
        -------
        Z : float
            Compressibility factor of the stable phase (dimensionless).
        phi : float
            Fugacity coefficient of the stable phase (dimensionless).
        phase : str
            Description of the stable phase.

        Raises
        ------
        ValueError
            If ``temperature <= 0``, ``pressure < 0``, or no physical roots
            (``Z > B``) are found.
        """
        self._validate_state(temperature, pressure)
        if pressure == 0.0:
            return 1.0, 1.0, "Ideal Gas"

        A, B = self.calculate_eos_parameters(temperature, pressure)
        coefficients = [1.0, -(1.0 - B), (A - 2.0 * B - 3.0 * B**2), -(A * B - B**2 - B**3)]

        roots = np.roots(coefficients)
        real_roots = roots[np.isclose(roots.imag, 0.0)].real
        physical_roots = np.sort(real_roots[real_roots > B])

        if len(physical_roots) == 0:
            raise ValueError("No physical roots (Z > B) found for given conditions.")

        if len(physical_roots) == 1:
            Z = float(physical_roots[0])
            phi = self._calculate_phi_for_z(Z, A, B)

            if temperature >= self.Tc and pressure >= self.Pc:
                phase = "Fluid is supercritical"
            elif pressure < self.Pc:
                phase = "Fluid is a vapour"
            else:
                phase = "Fluid is a liquid"

        elif len(physical_roots) in (2, 3):
            Z_liquid = float(physical_roots[0])
            Z_vapour = float(physical_roots[-1])

            phi_liquid = self._calculate_phi_for_z(Z_liquid, A, B)
            phi_vapor = self._calculate_phi_for_z(Z_vapour, A, B)

            if np.isclose(phi_vapor, phi_liquid, rtol=1e-5):
                Z, phi, phase = Z_vapour, phi_vapor, "Vapor-Liquid Equilibrium"
            elif phi_vapor < phi_liquid:
                Z, phi, phase = Z_vapour, phi_vapor, "Vapour=stable, Liquid=metastable"
            else:
                Z, phi, phase = Z_liquid, phi_liquid, "Liquid=stable, Vapour=metastable"

        else:
            raise ValueError(
                "Unexpected number of physical roots found. Check EOS parameters. "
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
        Bulk mole fractions ``y_i`` for each component (must be non-negative and sum to 1).
    binary_interaction_params : NDArray[np.float64] | None, optional
        Symmetric ``(n, n)`` matrix of binary interaction parameters ``k_ij`` with
        zeros on the diagonal. Defaults to an all-zero matrix.

    Raises
    ------
    ValueError
        If ``components`` is empty, lengths do not match, mole fractions are invalid,
        or ``binary_interaction_params`` is not symmetric with a zero diagonal.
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
            if not np.allclose(k_ij, k_ij.T):
                raise ValueError("binary_interaction_params (k_ij) must be symmetric.")
            if not np.allclose(np.diag(k_ij), 0.0):
                raise ValueError(
                    "binary_interaction_params (k_ij) must have zeros on the diagonal."
                )

        self.components: list[BaseEOS] = list(components)
        self.mol_fractions: NDArray[np.float64] = y
        self.k_ij: NDArray[np.float64] = k_ij
        self.R: float = float(units.kB / units.J * units.mol)

    def _component_ab(self, temperature: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Compute pure-component ``a_i(T)`` and ``b_i`` arrays.

        Ideal-gas :class:`BaseEOS` components contribute zeros.

        Parameters
        ----------
        temperature : float
            Temperature in K.

        Returns
        -------
        a_i : NDArray[np.float64]
            Pure-component attraction parameters ``a_i * alpha_i(T)`` in Pa*m^6/mol^2.
        b_i : NDArray[np.float64]
            Pure-component covolume parameters in m^3/mol.
        """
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
        """
        Calculate the mixture fugacity coefficient ``exp(sum_i y_i ln phi_i)``
        for selecting the thermodynamically stable root.

        Parameters
        ----------
        Z : float
            Compressibility factor root (must satisfy ``Z > B``).
        A : float
            Dimensionless mixture attraction parameter.
        B : float
            Dimensionless mixture covolume parameter.

        Returns
        -------
        phi_mix : float
            Mixture fugacity coefficient (dimensionless).
        """
        sqrt2 = np.sqrt(2.0)
        ln_phi_mix = (
            (Z - 1.0)
            - np.log(Z - B)
            - (A / (2.0 * sqrt2 * B)) * np.log((Z + (1.0 + sqrt2) * B) / (Z + (1.0 - sqrt2) * B))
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
        """
        Calculate partial fugacity coefficients ``phi_i`` for each component at root ``Z``.

        Parameters
        ----------
        Z : float
            Compressibility factor of the stable phase.
        A : float
            Dimensionless mixture attraction parameter.
        B : float
            Dimensionless mixture covolume parameter.
        a_ij : NDArray[np.float64]
            Symmetric cross-interaction matrix ``sqrt(a_i * a_j) * (1 - k_ij)``.
        a_mix : float
            Mixture attraction parameter ``y^T a_ij y`` in Pa*m^6/mol^2.
        b_i : NDArray[np.float64]
            Pure-component covolume array in m^3/mol.
        b_mix : float
            Mixture covolume ``sum_i y_i b_i`` in m^3/mol.

        Returns
        -------
        phis : list[float]
            Partial fugacity coefficients for each component (dimensionless).
        """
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

        Parameters
        ----------
        temperature : float
            Temperature in K. Must be strictly positive.
        pressure : float
            Pressure in Pa. Must be non-negative.

        Returns
        -------
        Z : float
            Compressibility factor of the stable phase (dimensionless).
        phis : list[float]
            Partial fugacity coefficients for each component (dimensionless).
        phase : str
            Description of the stable phase.

        Raises
        ------
        ValueError
            If ``temperature <= 0``, ``pressure < 0``, or no physical roots
            (``Z > B``) are found.
        """
        BaseEOS._validate_state(temperature, pressure)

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
        real_roots = roots[np.isclose(roots.imag, 0.0)].real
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
            if temperature >= tc_mix and pressure >= pc_mix:
                phase = "Fluid is supercritical"
            elif pressure < pc_mix:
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
                "Unexpected number of physical roots found. Check EOS parameters. "
                f"Number of physical roots: {len(physical_roots)}"
            )

        phis = self._component_phis_for_z(Z, A, B, a_ij, a_mix, b_i, b_mix)
        return Z, phis, phase

    def get_compressibility(self, temperature: float, pressure: float) -> float:
        """
        Return the compressibility factor ``Z`` of the mixture.

        Parameters
        ----------
        temperature : float
            Temperature in K.
        pressure : float
            Pressure in Pa.

        Returns
        -------
        Z : float
            Compressibility factor (dimensionless).
        """
        Z, _, _ = self.get_stable_phase_properties(temperature, pressure)
        return Z

    def get_fugacity_coefficients(self, temperature: float, pressure: float) -> list[float]:
        """
        Return partial fugacity coefficients ``[phi_i]`` for each component.

        Parameters
        ----------
        temperature : float
            Temperature in K.
        pressure : float
            Pressure in Pa.

        Returns
        -------
        phis : list[float]
            Partial fugacity coefficients (dimensionless).
        """
        _, phis, _ = self.get_stable_phase_properties(temperature, pressure)
        return phis

    def get_bulk_phase_molar_density(self, temperature: float, pressure: float) -> float:
        """
        Calculate total bulk molar density ``P / (Z * R * T)``.

        Parameters
        ----------
        temperature : float
            Temperature in K.
        pressure : float
            Pressure in Pa.

        Returns
        -------
        molar_density : float
            Total bulk molar density in mol/m^3.
        """
        Z = self.get_compressibility(temperature, pressure)
        if pressure == 0.0:
            return 0.0
        molar_volume = self.R * temperature * Z / pressure
        return float(1.0 / molar_volume)

    def get_component_bulk_molar_densities(
        self, temperature: float, pressure: float
    ) -> list[float]:
        """
        Calculate bulk molar density ``y_i * rho_mix`` for each component.

        Parameters
        ----------
        temperature : float
            Temperature in K.
        pressure : float
            Pressure in Pa.

        Returns
        -------
        molar_densities : list[float]
            Component bulk molar densities in mol/m^3.
        """
        rho_mix = self.get_bulk_phase_molar_density(temperature, pressure)
        return [float(y * rho_mix) for y in self.mol_fractions]

    def get_component_bulk_densities(self, temperature: float, pressure: float) -> list[float]:
        """
        Calculate bulk mass density ``1e-3 * M_i * y_i * rho_mix`` for each component.

        Parameters
        ----------
        temperature : float
            Temperature in K.
        pressure : float
            Pressure in Pa.

        Returns
        -------
        densities : list[float]
            Component bulk mass densities in kg/m^3.
        """
        molar_densities = self.get_component_bulk_molar_densities(temperature, pressure)
        return [
            float(1e-3 * comp.molar_mass * rho)
            for comp, rho in zip(self.components, molar_densities)
        ]

    def get_bulk_phase_density(self, temperature: float, pressure: float) -> float:
        """
        Calculate total bulk mass density of the mixture.

        Parameters
        ----------
        temperature : float
            Temperature in K.
        pressure : float
            Pressure in Pa.

        Returns
        -------
        density : float
            Total bulk mass density in kg/m^3.
        """
        return float(sum(self.get_component_bulk_densities(temperature, pressure)))
