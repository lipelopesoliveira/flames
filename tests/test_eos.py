import json
from pathlib import Path

import numpy as np
import pytest
from ase import units

from flames.eos import BaseEOS, PengRobinsonEOS, PengRobinsonMixtureEOS

RASPA_MIX_DATA_PATH = Path(__file__).parent / "data" / "raspa_eos_mix_results.json"

# CALF-20 supercell pore volume (V_box * void_fraction) used to generate raspa_eos_mix_results.json
RASPA_MIX_PORE_VOLUME_A3 = 9819.026166644046  # Angstrom^3 (26537.90857920 A^3 * 0.37)

TIP4P_EW_TC = 628.0  # Kelvin
TIP4P_EW_PC = 14100000.0  # Pascals
TIP4P_EW_OMEGA = 0.5293  # Acentric factor
TIP4P_EW_MOLAR_MASS = 18.01528  # g/mol
CO2_RASPA_MOLAR_MASS = 44.0095  # g/mol (from RASPA2 UFF/TraPPE pseudo_atoms.def)

# --- Shared Test Data: CO2 at 298.15 K and 1 atm
T_TEST = 298.15  # Kelvin
P_TEST = 101325.0  # Pascals (1 atm)
MOLAR_MASS_TEST = 44.01  # g/mol
TC_TEST = 304.1282  # Kelvin
PC_TEST = 7377300.0  # Pascals
OMEGA_TEST = 0.22394  # Acentric factor

COMPRESSIBILITY_RASPA = {
    (250, 100000000): 1.6106631629,
    (250, 10000000): 0.1897261743,
    (250, 1000000): 0.9020656185,
    (250, 100000): 0.9908049323,
    (250, 500000000): 7.0710324702,
    (250, 50000000): 0.8552847391,
    (250, 5000000): 0.0971565493,
    (250, 500000): 0.9528113012,
    (280, 100000000): 1.5092229709,
    (280, 10000000): 0.2013847898,
    (280, 1000000): 0.9313689577,
    (280, 100000): 0.9933843885,
    (280, 500000000): 6.4057345212,
    (280, 50000000): 0.8231883674,
    (280, 5000000): 0.108854879,
    (280, 500000): 0.9664023488,
    (298, 100000000): 1.4631578348,
    (298, 10000000): 0.2272577531,
    (298, 1000000): 0.943686222,
    (298, 100000): 0.9945133087,
    (298, 500000000): 6.0725331127,
    (298, 50000000): 0.8145121154,
    (298, 5000000): 0.6596598902,
    (298, 500000): 0.9722583989,
    (323, 100000000): 1.4136623984,
    (323, 10000000): 0.4344461506,
    (323, 1000000): 0.9566144963,
    (323, 100000): 0.9957260179,
    (323, 500000000): 5.6731688092,
    (323, 50000000): 0.8142576612,
    (323, 5000000): 0.7636006677,
    (323, 500000): 0.9784903519,
    (353, 100000000): 1.3719132642,
    (353, 10000000): 0.665665114,
    (353, 1000000): 0.9677730258,
    (353, 100000): 0.9967951576,
    (353, 500000000): 5.2709642579,
    (353, 50000000): 0.8298037395,
    (353, 5000000): 0.8348881131,
    (353, 500000): 0.9839362997,
    (400, 100000000): 1.3342088691,
    (400, 10000000): 0.8109759155,
    (400, 1000000): 0.9793379863,
    (400, 100000): 0.9979246421,
    (400, 500000000): 4.7662441406,
    (400, 50000000): 0.8784412001,
    (400, 5000000): 0.8994890171,
    (400, 500000): 0.989642907,
}

FUGACITY_RASPA = {
    (250, 100000000): 0.0817247912,
    (250, 10000000): 0.1747524418,
    (250, 1000000): 0.9098532491,
    (250, 100000): 0.9908749551,
    (250, 500000000): 6.0903197424,
    (250, 50000000): 0.0714515133,
    (250, 5000000): 0.3175238947,
    (250, 500000): 0.954639074,
    (280, 100000000): 0.1546170157,
    (280, 10000000): 0.3464033336,
    (280, 1000000): 0.9349892451,
    (280, 100000): 0.9934185105,
    (280, 500000000): 6.9782373788,
    (280, 50000000): 0.1411649648,
    (280, 5000000): 0.6241794704,
    (280, 500000): 0.9672767924,
    (298, 100000000): 0.2090806949,
    (298, 10000000): 0.4681289307,
    (298, 1000000): 0.9460174803,
    (298, 100000): 0.9945357133,
    (298, 500000000): 7.3678894896,
    (298, 50000000): 0.1942655305,
    (298, 5000000): 0.7409245394,
    (298, 500000): 0.9728280185,
    (323, 100000000): 0.2947090003,
    (323, 10000000): 0.6177776407,
    (323, 1000000): 0.9578899337,
    (323, 100000): 0.9957385348,
    (323, 500000000): 7.7534204589,
    (323, 50000000): 0.2781490693,
    (323, 5000000): 0.7995789496,
    (323, 500000): 0.9788058097,
    (353, 100000000): 0.4066586015,
    (353, 10000000): 0.7193552966,
    (353, 1000000): 0.9683830469,
    (353, 100000): 0.9968012668,
    (353, 500000000): 8.0179338341,
    (353, 50000000): 0.386831656,
    (353, 5000000): 0.8498954121,
    (353, 500000): 0.9840889368,
    (400, 100000000): 0.5848829598,
    (400, 10000000): 0.8186278954,
    (400, 1000000): 0.9794994087,
    (400, 100000): 0.9979263174,
    (400, 500000000): 8.1150262773,
    (400, 50000000): 0.5537583662,
    (400, 5000000): 0.9027273983,
    (400, 500000): 0.9896841213,
}

DENSITY_RASPA = {
    (250.0, 100000.0): 2.1368988271,
    (250.0, 1000000.0): 23.4711295326,
    (250.0, 10000000.0): 1115.9503454489,
    (250.0, 100000000.0): 1314.5205940771,
    (250.0, 500000.0): 11.1105414848,
    (250.0, 5000000.0): 1089.6073982699,
    (250.0, 50000000.0): 1237.7456307428,
    (250.0, 500000000.0): 1497.1292429576,
    (280.0, 100000.0): 1.9029911446,
    (280.0, 1000000.0): 20.2970227737,
    (280.0, 10000000.0): 938.7013269163,
    (280.0, 100000000.0): 1252.56620853,
    (280.0, 500000.0): 9.7806141341,
    (280.0, 5000000.0): 868.3127997715,
    (280.0, 50000000.0): 1148.2193925781,
    (280.0, 500000000.0): 1475.554199299,
    (298.0, 100000.0): 1.7860156739,
    (298.0, 1000000.0): 18.822107558,
    (298.0, 10000000.0): 781.5866932186,
    (298.0, 100000000.0): 1213.9608694363,
    (298.0, 500000.0): 9.1344870827,
    (298.0, 5000000.0): 134.6312231124,
    (298.0, 50000000.0): 1090.3560079856,
    (298.0, 500000000.0): 1462.5003472706,
    (323.0, 100000.0): 1.6457723125,
    (323.0, 1000000.0): 17.130602948,
    (323.0, 10000000.0): 377.2017104234,
    (323.0, 100000000.0): 1159.2147551458,
    (323.0, 500000.0): 8.3738092452,
    (323.0, 5000000.0): 107.3033576531,
    (323.0, 50000000.0): 1006.2774899272,
    (323.0, 500000000.0): 1444.2883387617,
    (353.0, 100000.0): 1.5042897778,
    (353.0, 1000000.0): 15.4940128126,
    (353.0, 10000000.0): 225.2587276565,
    (353.0, 100000000.0): 1092.9763603162,
    (353.0, 500000.0): 7.6197451329,
    (353.0, 5000000.0): 89.8005818199,
    (353.0, 50000000.0): 903.5080795132,
    (353.0, 500000000.0): 1422.3856326593,
    (400.0, 100000.0): 1.3260331795,
    (400.0, 1000000.0): 13.5119969271,
    (400.0, 10000000.0): 163.1714531581,
    (400.0, 100000000.0): 991.8096160281,
    (400.0, 500000.0): 6.6856498277,
    (400.0, 5000000.0): 73.557384303,
    (400.0, 50000000.0): 753.1984986193,
    (400.0, 500000000.0): 1388.1802390905,
}


# 1. Concrete subclass to test BaseEOS's default "return 1" behavior
class IdealGasEOS(BaseEOS):
    """
    Because BaseEOS has @abstractmethod decorators, it cannot be instantiated.
    This concrete class allows us to test the base class's default return values.
    """

    def get_compressibility(self, temperature: float, pressure: float) -> float:
        return super().get_compressibility(temperature, pressure)

    def get_fugacity_coefficient(self, temperature: float, pressure: float) -> float:
        return super().get_fugacity_coefficient(temperature, pressure)


@pytest.fixture
def base_eos() -> IdealGasEOS:
    """Fixture providing an IdealGasEOS instance to test BaseEOS logic."""
    return IdealGasEOS(
        molar_mass=MOLAR_MASS_TEST,
    )


@pytest.fixture
def pr_eos() -> PengRobinsonEOS:
    """Fixture providing a PengRobinsonEOS instance."""
    # Notice how temperature, pressure, and molar_mass are passed as kwargs
    # to satisfy the *args, **kwargs passed to super().__init__ in PR EOS.
    return PengRobinsonEOS(
        criticalTemperature=TC_TEST,
        criticalPressure=PC_TEST,
        acentricFactor=OMEGA_TEST,
        molar_mass=MOLAR_MASS_TEST,
    )


# --- Tests for BaseEOS (via IdealGasEOS) ---


def test_base_eos_initialization(base_eos):
    """Test that properties are properly assigned in the base class."""
    assert base_eos.molar_mass == MOLAR_MASS_TEST
    assert hasattr(base_eos, "R")
    assert base_eos.R > 0  # Universal gas constant should be populated


def test_base_eos_abstract_defaults(base_eos):
    """Test that BaseEOS default methods return 1 as defined."""
    assert base_eos.get_compressibility(T_TEST, P_TEST) == 1.0
    assert base_eos.get_fugacity_coefficient(T_TEST, P_TEST) == 1.0


def test_base_eos_density(base_eos):
    """Test bulk density calculation with Ideal Gas assumption (Z=1)."""
    expected_molar_volume = base_eos.R * T_TEST * 1.0 / P_TEST
    expected_density = (1e-3 * MOLAR_MASS_TEST) / expected_molar_volume

    assert base_eos.get_bulk_phase_density(T_TEST, P_TEST) == pytest.approx(
        expected_density, rel=1e-5
    )


def test_base_eos_molar_density(base_eos):
    """Test molar density calculation with Ideal Gas assumption (Z=1)."""
    expected_molar_volume = base_eos.R * T_TEST * 1.0 / P_TEST
    expected_molar_density = 1.0 / expected_molar_volume

    assert base_eos.get_bulk_phase_molar_density(T_TEST, P_TEST) == pytest.approx(
        expected_molar_density, rel=1e-5
    )


# --- Tests for PengRobinsonEOS ---


def test_pr_eos_initialization(pr_eos):
    """Test that PR specific constants and base kwargs are initialized correctly."""
    assert pr_eos.Tc == TC_TEST
    assert pr_eos.Pc == PC_TEST
    assert pr_eos.omega == OMEGA_TEST
    assert pr_eos.reducedTemperature(T_TEST) == T_TEST / TC_TEST

    # Internal PR Constants
    assert pr_eos.a > 0
    assert pr_eos.b > 0
    assert pr_eos.kappa > 0
    assert pr_eos.alpha(T_TEST) > 0


def test_pr_eos_parameters(pr_eos):
    """Test calculation of A and B dimensionless parameters."""
    A, B = pr_eos.calculate_eos_parameters(T_TEST, P_TEST)
    assert A > 0
    assert B > 0
    assert isinstance(A, float)
    assert isinstance(B, float)


def test_pr_eos_compressibility(pr_eos):
    """
    Test PR compressibility.
    For CO2 gas at 1 atm and 298K, Z should be real, a float, and slightly less than 1.
    """
    z = pr_eos.get_compressibility(T_TEST, P_TEST)
    assert isinstance(z, float)
    assert 0.98 < z < 1.0


def test_pr_eos_fugacity_coefficient(pr_eos):
    """
    Test PR fugacity coefficient.
    For CO2 gas at 1 atm and 298K, phi should be slightly less than 1.
    """
    phi = pr_eos.get_fugacity_coefficient(T_TEST, P_TEST)
    assert isinstance(phi, float)
    assert 0.98 < phi < 1.0


def test_pr_eos_density_vs_ideal(base_eos, pr_eos):
    """
    Compare PR density to Ideal Gas density.
    Because Z < 1 for CO2 at 1 atm (attractive forces), the real gas occupies
    less volume than an ideal gas, making its density slightly higher.
    """
    ideal_density = base_eos.get_bulk_phase_density(T_TEST, P_TEST)
    pr_density = pr_eos.get_bulk_phase_density(T_TEST, P_TEST)

    assert pr_density > ideal_density


def test_compressibility_against_raspa(pr_eos):
    """
    Test PR EOS compressibility factor against RASPA reference values.
    """
    for (T, P), Z_ref in COMPRESSIBILITY_RASPA.items():
        Z_pr = pr_eos.get_compressibility(T, P)
        assert Z_pr == pytest.approx(
            Z_ref, rel=1e-3
        ), f"Failed for T={T}, P={P}: Z_pr={Z_pr}, Z_ref={Z_ref}"


def test_fugacity_coefficient_against_raspa(pr_eos):
    """
    Test PR EOS fugacity coefficient against RASPA reference values.
    """
    for (T, P), phi_ref in FUGACITY_RASPA.items():
        phi_pr = pr_eos.get_fugacity_coefficient(T, P)
        assert phi_pr == pytest.approx(
            phi_ref, rel=1e-3
        ), f"Failed for T={T}, P={P}: phi_pr={phi_pr}, phi_ref={phi_ref}"


def test_density_against_raspa(pr_eos):
    """
    Test PR EOS density against RASPA reference values.
    """
    for (T, P), density_ref in DENSITY_RASPA.items():
        density_pr = pr_eos.get_bulk_phase_density(T, P)

        assert density_pr == pytest.approx(
            density_ref, rel=1e-3
        ), f"Failed for T={T}, P={P}: density_pr={density_pr}, density_ref={density_ref}"


def test_pr_eos_zero_and_negative_pressure(pr_eos):
    """Zero pressure gives the exact ideal-gas limit without NaN; negative pressure raises."""
    assert pr_eos.get_stable_phase_properties(T_TEST, 0.0) == (1.0, 1.0, "Ideal Gas")
    assert pr_eos.get_bulk_phase_density(T_TEST, 0.0) == 0.0
    assert pr_eos.get_bulk_phase_molar_density(T_TEST, 0.0) == 0.0

    with pytest.raises(ValueError, match="non-negative"):
        pr_eos.get_stable_phase_properties(T_TEST, -1.0)


# --- Tests for PengRobinsonMixtureEOS ---


def test_pr_mixture_single_component_matches_pure_raspa(pr_eos):
    """Single-component PengRobinsonMixtureEOS must match pure PengRobinsonEOS identically."""
    mix = PengRobinsonMixtureEOS([pr_eos], [1.0])
    for T, P in COMPRESSIBILITY_RASPA:
        Z_pure, phi_pure, phase_pure = pr_eos.get_stable_phase_properties(T, P)
        Z_mix, phis_mix, phase_mix = mix.get_stable_phase_properties(T, P)
        assert Z_mix == pytest.approx(Z_pure, rel=1e-12)
        assert phis_mix == [pytest.approx(phi_pure, rel=1e-12)]
        assert phase_mix == phase_pure
        assert mix.get_bulk_phase_density(T, P) == pytest.approx(
            pr_eos.get_bulk_phase_density(T, P), rel=1e-12
        )
        assert mix.get_component_bulk_molar_densities(T, P) == [
            pytest.approx(pr_eos.get_bulk_phase_molar_density(T, P), rel=1e-12)
        ]


def test_pr_mixture_identical_species_split(pr_eos):
    """Splitting a pure species into two identical components leaves Z, phi, and total density invariant."""
    mix = PengRobinsonMixtureEOS([pr_eos, pr_eos], [0.3, 0.7])
    for T, P in [(298.0, 1e5), (298.0, 5e6), (353.0, 1e7)]:
        Z_pure, phi_pure, _ = pr_eos.get_stable_phase_properties(T, P)
        Z_mix, phis_mix, _ = mix.get_stable_phase_properties(T, P)
        assert Z_mix == pytest.approx(Z_pure, rel=1e-12)
        assert phis_mix[0] == pytest.approx(phi_pure, rel=1e-12)
        assert phis_mix[1] == pytest.approx(phi_pure, rel=1e-12)

        rho_pure = pr_eos.get_bulk_phase_molar_density(T, P)
        rhos = mix.get_component_bulk_molar_densities(T, P)
        assert rhos[0] == pytest.approx(0.3 * rho_pure, rel=1e-12)
        assert rhos[1] == pytest.approx(0.7 * rho_pure, rel=1e-12)
        assert sum(rhos) == pytest.approx(rho_pure, rel=1e-12)


def test_pr_mixture_binary_thermodynamic_consistency(pr_eos):
    """Binary CO2 + CH4 mixture satisfies sum_i y_i ln(phi_i) == ln(phi_mix) and ideal limits."""
    ch4_eos = PengRobinsonEOS(
        criticalTemperature=190.564,
        criticalPressure=4599200.0,
        acentricFactor=0.01142,
        molar_mass=16.043,
    )
    y = [0.4, 0.6]
    mix = PengRobinsonMixtureEOS([pr_eos, ch4_eos], y)

    # High pressure (50 bar, 300 K): real-gas deviation + exact Gibbs identity
    T, P = 300.0, 5e6
    Z, phis, _ = mix.get_stable_phase_properties(T, P)
    a_i, b_i = mix._component_ab(T)
    a_ij = np.sqrt(np.outer(a_i, a_i))
    a_mix = float(mix.mol_fractions @ a_ij @ mix.mol_fractions)
    b_mix = float(np.dot(mix.mol_fractions, b_i))
    A = a_mix * P / (mix.R**2 * T**2)
    B = b_mix * P / (mix.R * T)

    phi_mix_direct = mix._mix_phi_for_z(Z, A, B)
    phi_mix_from_parts = float(np.exp(np.dot(y, np.log(phis))))
    assert phi_mix_from_parts == pytest.approx(phi_mix_direct, rel=1e-12)
    assert phis[0] != pytest.approx(phis[1])  # distinct species have distinct partial fugacities

    rhos = mix.get_component_bulk_molar_densities(T, P)
    assert sum(rhos) == pytest.approx(mix.get_bulk_phase_molar_density(T, P), rel=1e-12)
    assert rhos[0] / rhos[1] == pytest.approx(y[0] / y[1], rel=1e-12)

    # Non-zero binary interaction parameter k_12 preserves thermodynamic identity
    k_ij = np.array([[0.0, 0.1], [0.1, 0.0]])
    mix_k = PengRobinsonMixtureEOS([pr_eos, ch4_eos], y, binary_interaction_params=k_ij)
    Z_k, phis_k, _ = mix_k.get_stable_phase_properties(T, P)
    assert phis_k != phis
    a_ij_k = np.sqrt(np.outer(a_i, a_i)) * (1.0 - k_ij)
    a_mix_k = float(mix_k.mol_fractions @ a_ij_k @ mix_k.mol_fractions)
    A_k = a_mix_k * P / (mix_k.R**2 * T**2)
    assert float(np.exp(np.dot(y, np.log(phis_k)))) == pytest.approx(
        mix_k._mix_phi_for_z(Z_k, A_k, B), rel=1e-12
    )

    # Zero pressure limit
    assert mix.get_stable_phase_properties(T, 0.0) == (1.0, [1.0, 1.0], "Ideal Gas")
    assert mix.get_component_bulk_molar_densities(T, 0.0) == [0.0, 0.0]


def test_pr_mixture_ideal_and_heterogeneous(pr_eos):
    """Pure ideal-gas mixtures and mixed PR + ideal-gas mixtures behave consistently."""
    ideal_a = BaseEOS(molar_mass=28.014)
    ideal_b = BaseEOS(molar_mass=44.01)
    ideal_mix = PengRobinsonMixtureEOS([ideal_a, ideal_b], [0.25, 0.75])
    assert ideal_mix.get_stable_phase_properties(300.0, 1e6) == (1.0, [1.0, 1.0], "Ideal Gas")
    rho_total = 1e6 / (ideal_mix.R * 300.0)
    assert ideal_mix.get_component_bulk_molar_densities(300.0, 1e6) == [
        pytest.approx(0.25 * rho_total, rel=1e-12),
        pytest.approx(0.75 * rho_total, rel=1e-12),
    ]

    # Mixed PR + BaseEOS satisfies Gibbs identity
    y = [0.5, 0.5]
    mixed = PengRobinsonMixtureEOS([pr_eos, ideal_a], y)
    Z, phis, _ = mixed.get_stable_phase_properties(300.0, 5e6)
    a_i, b_i = mixed._component_ab(300.0)
    a_mix = float(mixed.mol_fractions @ np.sqrt(np.outer(a_i, a_i)) @ mixed.mol_fractions)
    b_mix = float(np.dot(mixed.mol_fractions, b_i))
    A = a_mix * 5e6 / (mixed.R**2 * 300.0**2)
    B = b_mix * 5e6 / (mixed.R * 300.0)
    assert float(np.exp(np.dot(y, np.log(phis)))) == pytest.approx(
        mixed._mix_phi_for_z(Z, A, B), rel=1e-12
    )


def test_pr_mixture_validation(pr_eos):
    with pytest.raises(ValueError, match="At least one"):
        PengRobinsonMixtureEOS([], [])
    with pytest.raises(ValueError, match="must match"):
        PengRobinsonMixtureEOS([pr_eos], [0.5, 0.5])
    with pytest.raises(ValueError, match="non-negative"):
        PengRobinsonMixtureEOS([pr_eos, pr_eos], [-0.1, 1.1])
    with pytest.raises(ValueError, match="sum to 1"):
        PengRobinsonMixtureEOS([pr_eos, pr_eos], [0.3, 0.3])
    with pytest.raises(ValueError, match="shape"):
        PengRobinsonMixtureEOS(
            [pr_eos, pr_eos], [0.5, 0.5], binary_interaction_params=np.zeros((3, 3))
        )


@pytest.fixture(scope="module")
def raspa_mix_reference() -> list[dict]:
    """Load RASPA2 CO2 (0.6) + TIP4P_Ew (0.4) mixture reference data."""
    return json.loads(RASPA_MIX_DATA_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def pr_mixture_eos() -> PengRobinsonMixtureEOS:
    """PengRobinsonMixtureEOS for the 60% CO2 + 40% TIP4P_Ew reference mixture."""
    co2_eos = PengRobinsonEOS(
        criticalTemperature=TC_TEST,
        criticalPressure=PC_TEST,
        acentricFactor=OMEGA_TEST,
        molar_mass=CO2_RASPA_MOLAR_MASS,
    )
    h2o_eos = PengRobinsonEOS(
        criticalTemperature=TIP4P_EW_TC,
        criticalPressure=TIP4P_EW_PC,
        acentricFactor=TIP4P_EW_OMEGA,
        molar_mass=TIP4P_EW_MOLAR_MASS,
    )
    return PengRobinsonMixtureEOS([co2_eos, h2o_eos], [0.6, 0.4])


def test_pr_mixture_compressibility_against_raspa(pr_mixture_eos, raspa_mix_reference):
    """Test PengRobinsonMixtureEOS compressibility Z against RASPA2 CO2 + TIP4P_Ew data."""
    for entry in raspa_mix_reference:
        T = entry["CO2"]["Temperature"]
        P = entry["CO2"]["Pressure"]
        Z_ref = entry["CO2"]["Compressibility"]

        Z_mix = pr_mixture_eos.get_compressibility(T, P)
        assert Z_mix == pytest.approx(
            Z_ref, rel=1e-3
        ), f"Failed for T={T}, P={P}: Z_mix={Z_mix}, Z_ref={Z_ref}"


def test_pr_mixture_fugacity_coefficients_against_raspa(pr_mixture_eos, raspa_mix_reference):
    """Test PengRobinsonMixtureEOS partial fugacity coefficients against RASPA2 data."""
    for entry in raspa_mix_reference:
        T = entry["CO2"]["Temperature"]
        P = entry["CO2"]["Pressure"]
        phis = pr_mixture_eos.get_fugacity_coefficients(T, P)

        for idx, name in enumerate(("CO2", "TIP4P_Ew")):
            phi_ref = entry[name]["Fugacity Coefficient"]
            # rel=3e-3 accounts for exact vs 5-digit rounded omega_a/omega_b amplified by exp()
            # at extreme pressures (up to 1 GPa); abs=1e-9 covers RASPA2 10-decimal zero rounding.
            assert phis[idx] == pytest.approx(
                phi_ref, rel=3e-3, abs=1e-9
            ), f"Failed for {name} at T={T}, P={P}: phi={phis[idx]}, phi_ref={phi_ref}"


def test_pr_mixture_density_against_raspa(pr_mixture_eos, raspa_mix_reference):
    """Test PengRobinsonMixtureEOS bulk phase densities against RASPA2 CO2 + TIP4P_Ew data."""
    for entry in raspa_mix_reference:
        T = entry["CO2"]["Temperature"]
        P = entry["CO2"]["Pressure"]

        rho_molar_mix = pr_mixture_eos.get_bulk_phase_molar_density(T, P)
        partial_densities = pr_mixture_eos.get_component_bulk_densities(T, P)
        total_density = pr_mixture_eos.get_bulk_phase_density(T, P)

        assert total_density == pytest.approx(sum(partial_densities), rel=1e-12)

        for idx, (name, comp) in enumerate(zip(("CO2", "TIP4P_Ew"), pr_mixture_eos.components)):
            y_i = entry[name]["MolFraction"]
            rho_ref = entry[name]["Bulk Phase Density"]

            # RASPA2 reports M_i * P / (Z_mix * R * T) without y_i, while FLAMES
            # get_component_bulk_densities returns the partial density y_i * M_i * rho_mix.
            assert 1e-3 * comp.molar_mass * rho_molar_mix == pytest.approx(
                rho_ref, rel=1e-3
            ), f"Failed unscaled density for {name} at T={T}, P={P}"
            assert partial_densities[idx] == pytest.approx(
                y_i * rho_ref, rel=1e-3
            ), f"Failed partial density for {name} at T={T}, P={P}"


def test_pr_mixture_excess_molecules_against_raspa(pr_mixture_eos, raspa_mix_reference):
    """Test bulk excess-molecule counts derived from PengRobinsonMixtureEOS against RASPA2."""
    pore_volume_m3 = RASPA_MIX_PORE_VOLUME_A3 / (units.m**3)

    for entry in raspa_mix_reference:
        T = entry["CO2"]["Temperature"]
        P = entry["CO2"]["Pressure"]
        molar_densities = pr_mixture_eos.get_component_bulk_molar_densities(T, P)

        for idx, name in enumerate(("CO2", "TIP4P_Ew")):
            excess_ref = entry[name]["Excess Molecules"]
            excess_flames = molar_densities[idx] * units.mol * pore_volume_m3
            assert excess_flames == pytest.approx(
                excess_ref, rel=1e-3, abs=1e-9
            ), f"Failed for {name} at T={T}, P={P}: excess={excess_flames}, ref={excess_ref}"
