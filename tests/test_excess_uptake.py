"""Tests for GCMC excess uptake, EOS fugacity wiring, mixtures, volume updates, and logging."""

import json

import numpy as np
import pytest
from ase import Atoms, units

from flames.adsorbate import Adsorbate
from flames.calculators.zero_model import ZeroModel
from flames.eos import PengRobinsonEOS, PengRobinsonMixtureEOS
from flames.gcmc import GCMC

from .conftest import CO2_EOS, co2_atoms, make_toy_framework

CH4_EOS = {
    "criticalTemperature": 190.564,
    "criticalPressure": 4599200.0,
    "acentricFactor": 0.01142,
}
EXCHANGE = {"insertion": 0.5, "deletion": 0.5, "translation": 0.0, "rotation": 0.0}


def _ch4_atoms() -> Atoms:
    ch4 = Atoms("C", positions=[[0.0, 0.0, 0.0]])
    ch4.arrays["labels"] = np.array(["CH4_sp3"], dtype=object)
    return ch4


def _make_gcmc(tmp_path, adsorbates, pressure=1e5, temperature=298.0, void_fraction=0.7, **kw):
    fw = make_toy_framework(charged=False, a=5.0, reps=2)  # 20x20x20 = 8000 A^3
    return GCMC(
        calculator=ZeroModel(),
        framework_atoms=fw,
        adsorbates=adsorbates,
        temperature=temperature,
        pressure=pressure,
        device="cpu",
        vdw_radii=np.zeros(120),
        vdw_factor=0.0,
        framework_energy=0.0,
        adsorbate_energy={
            ads.name: 0.0 for ads in (adsorbates if isinstance(adsorbates, list) else [adsorbates])
        },
        output_to_file=kw.pop("output_to_file", False),
        debug=False,
        output_folder=str(tmp_path),
        random_seed=kw.pop("random_seed", 42),
        cutoff_radius=6.0,
        automatic_supercell=False,
        void_fraction=void_fraction,
        **kw,
    )


def test_single_component_excess_nmol_units_and_pr_eos(tmp_path):
    """excess_nmol converts mol/m^3 * A^3 -> molecules via units.mol / units.m**3."""
    co2 = Adsorbate(name="CO2", structure=co2_atoms(), eos=CO2_EOS, move_weights=EXCHANGE)
    # 50 bar at 298 K: CO2 is dense (~134.6 kg/m^3), so bulk molecules in 8000 A^3 is O(10)
    g = _make_gcmc(tmp_path, [co2], pressure=5e6, temperature=298.0, void_fraction=0.65)

    pr = PengRobinsonEOS(**CO2_EOS, molar_mass=co2.molar_mass)
    rho_mol_m3 = pr.get_bulk_phase_molar_density(298.0, 5e6)
    expected_bulk = rho_mol_m3 * units.mol * (g.V / units.m**3) * 0.65

    assert g.excess_nmol["CO2"] == pytest.approx(expected_bulk, rel=1e-12)
    # Sanity check magnitude: O(10) molecules, NOT O(1e7)
    assert 5.0 < g.excess_nmol["CO2"] < 20.0


def test_eos_fugacity_coeff_wired_into_gcmc(tmp_path):
    """GCMC computes fugacity_coeff from EOS by default and allows explicit overrides."""
    co2 = Adsorbate(name="CO2", structure=co2_atoms(), eos=CO2_EOS, move_weights=EXCHANGE)
    g = _make_gcmc(tmp_path / "eos", [co2], pressure=5e6, temperature=298.0, void_fraction=0.5)

    pr = PengRobinsonEOS(**CO2_EOS, molar_mass=co2.molar_mass)
    phi_expected = pr.get_fugacity_coefficient(298.0, 5e6)
    assert isinstance(g.fugacity_coeff, float)
    assert g.fugacity_coeff == pytest.approx(phi_expected, rel=1e-12)
    assert g.fugacity == pytest.approx(5e6 * phi_expected * units.Pascal, rel=1e-12)
    assert g.fugacities["CO2"] == pytest.approx(5e6 * phi_expected * units.Pascal, rel=1e-12)

    # Explicit override still takes precedence
    co2_override = Adsorbate(name="CO2", structure=co2_atoms(), eos=CO2_EOS, move_weights=EXCHANGE)
    g_override = _make_gcmc(
        tmp_path / "override",
        [co2_override],
        pressure=5e6,
        temperature=298.0,
        void_fraction=0.5,
        fugacity_coeff=0.85,
    )
    assert g_override.fugacity_coeff == pytest.approx(0.85)
    assert g_override.fugacities["CO2"] == pytest.approx(5e6 * 0.85 * units.Pascal, rel=1e-12)


def test_void_fraction_zero_and_negative(tmp_path):
    """Default void_fraction=0 gives zero bulk subtraction; negative void_fraction raises."""
    co2 = Adsorbate(name="CO2", structure=co2_atoms(), eos=CO2_EOS, move_weights=EXCHANGE)
    g = _make_gcmc(tmp_path, [co2], pressure=5e6, temperature=298.0, void_fraction=0.0)
    assert g.excess_nmol["CO2"] == 0.0

    with pytest.raises(ValueError, match="non-negative"):
        _make_gcmc(tmp_path / "bad", [co2], pressure=1e5, void_fraction=-0.1)


def test_ideal_gas_empty_box_has_zero_excess_uptake(tmp_path):
    """Analytical check: ideal gas (BaseEOS, ZeroModel) in an empty box (void_fraction=1)
    has exact bulk count beta*V*f_i and zero excess uptake in all units."""
    a = Adsorbate(name="A", structure=co2_atoms(), mol_fraction=0.3, move_weights=EXCHANGE)
    b = Adsorbate(name="B", structure=_ch4_atoms(), mol_fraction=0.7, move_weights=EXCHANGE)
    g = _make_gcmc(tmp_path, [a, b], pressure=1e6, temperature=300.0, void_fraction=1.0)

    # Exact identity: N_bulk == beta * V * f_i
    for name in ("A", "B"):
        expected_n = g.beta * g.V * g.fugacities[name]
        assert g.excess_nmol[name] == pytest.approx(expected_n, rel=1e-12)

    # Run GCMC and verify saved JSON excess_uptake is ~0 while absolute_uptake is ~beta*V*f_i
    g.logger.print_step_info = lambda *args, **kwargs: None
    g.run(6000)
    g.save_results("results.json")

    data = json.loads((tmp_path / "results.json").read_text())
    assert data["simulation"]["void_fraction"] == pytest.approx(1.0)
    for name in ("A", "B"):
        abs_nmol = data["results"][name]["absolute_uptake"]["nmol"]["mean"]
        exc_nmol = data["results"][name]["excess_uptake"]["nmol"]["mean"]
        assert abs_nmol - exc_nmol == pytest.approx(g.excess_nmol[name], rel=1e-12)
        assert abs(exc_nmol) < 0.35 * abs_nmol

        # Verify unit consistency across every unit entry
        for unit_name, factor_map in g.conv_factors.items():
            abs_u = data["results"][name]["absolute_uptake"][unit_name]["mean"]
            exc_u = data["results"][name]["excess_uptake"][unit_name]["mean"]
            assert abs_u - exc_u == pytest.approx(g.excess_nmol[name] * factor_map[name], rel=1e-12)


def test_real_gas_mixture_excess_and_fugacities(tmp_path):
    """Binary CO2 + CH4 mixture uses PengRobinsonMixtureEOS for both fugacity and excess_nmol."""
    co2 = Adsorbate(
        name="CO2", structure=co2_atoms(), eos=CO2_EOS, mol_fraction=0.4, move_weights=EXCHANGE
    )
    ch4 = Adsorbate(
        name="CH4", structure=_ch4_atoms(), eos=CH4_EOS, mol_fraction=0.6, move_weights=EXCHANGE
    )
    P, T, vf = 5e6, 300.0, 0.6
    g = _make_gcmc(tmp_path, [co2, ch4], pressure=P, temperature=T, void_fraction=vf)

    mix = PengRobinsonMixtureEOS([co2.eos, ch4.eos], [0.4, 0.6])
    phis = mix.get_fugacity_coefficients(T, P)
    rhos = mix.get_component_bulk_molar_densities(T, P)

    assert isinstance(g.fugacity_coeff, dict)
    assert g.fugacity_coeff["CO2"] == pytest.approx(phis[0], rel=1e-12)
    assert g.fugacity_coeff["CH4"] == pytest.approx(phis[1], rel=1e-12)
    assert g.fugacities["CO2"] == pytest.approx(0.4 * P * phis[0] * units.Pascal, rel=1e-12)
    assert g.fugacities["CH4"] == pytest.approx(0.6 * P * phis[1] * units.Pascal, rel=1e-12)

    for ads, rho in zip((co2, ch4), rhos):
        expected = rho * units.mol * (g.V / units.m**3) * vf
        assert g.excess_nmol[ads.name] == pytest.approx(expected, rel=1e-12)

    # Identical species split into two fractions must sum to pure excess_nmol
    co2_1 = Adsorbate(
        name="CO2_1", structure=co2_atoms(), eos=CO2_EOS, mol_fraction=0.3, move_weights=EXCHANGE
    )
    co2_2 = Adsorbate(
        name="CO2_2", structure=co2_atoms(), eos=CO2_EOS, mol_fraction=0.7, move_weights=EXCHANGE
    )
    g_split = _make_gcmc(
        tmp_path / "split", [co2_1, co2_2], pressure=P, temperature=T, void_fraction=vf
    )
    g_pure = _make_gcmc(
        tmp_path / "pure",
        [co2 := Adsorbate(name="CO2", structure=co2_atoms(), eos=CO2_EOS, move_weights=EXCHANGE)],
        pressure=P,
        temperature=T,
        void_fraction=vf,
    )
    assert g_split.excess_nmol["CO2_1"] + g_split.excess_nmol["CO2_2"] == pytest.approx(
        g_pure.excess_nmol["CO2"], rel=1e-12
    )


def test_excess_nmol_tracks_volume_changes(tmp_path):
    """excess_nmol updates dynamically when framework volume changes and equilibrate uses mean volume."""
    co2 = Adsorbate(name="CO2", structure=co2_atoms(), eos=CO2_EOS, move_weights=EXCHANGE)
    g = _make_gcmc(tmp_path, [co2], pressure=5e6, temperature=298.0, void_fraction=0.5)
    initial_excess = g.excess_nmol["CO2"]

    # Scale cell volume by 1.2^3 = 1.728
    scaled = g.framework.copy()
    scaled.set_cell(scaled.cell.array * 1.2, scale_atoms=True)
    g.set_framework(scaled, framework_energy=0.0, build_supercell=False)
    assert g.excess_nmol["CO2"] == pytest.approx(initial_excess * 1.2**3, rel=1e-12)

    # Simulate a fluctuating-volume trajectory (e.g., NPT-GCMC) and check equilibrate uses mean V
    n_steps = 200
    g.uptake_list = [[9 if i % 2 == 0 else 11] for i in range(n_steps)]
    g.total_ads_list = [-0.9 if i % 2 == 0 else -1.1 for i in range(n_steps)]
    g.volume_list = [8000.0 if i % 2 == 0 else 12000.0 for i in range(n_steps)]
    g.equilibrate()
    assert g.equilibrated_results["average_volume"] == pytest.approx(10000.0, rel=1e-2)
    expected_eq_excess = g._compute_excess_nmol(g.equilibrated_results["average_volume"])["CO2"]
    assert g.equilibrated_results["excess_nmol_CO2"] == pytest.approx(expected_eq_excess, rel=1e-12)


def test_logger_header_and_summary_excess_consistency(tmp_path):
    """Logger header and summary print the corrected excess values and proper labels."""
    co2 = Adsorbate(name="CO2", structure=co2_atoms(), eos=CO2_EOS, move_weights=EXCHANGE)
    g = _make_gcmc(
        tmp_path,
        [co2],
        pressure=5e6,
        temperature=298.0,
        void_fraction=0.6,
        output_to_file=True,
    )
    g.logger.print_header()

    # Populate synthetic equilibrated trajectory to test summary + save_results directly
    g.uptake_list = [[24 if i % 2 == 0 else 26] for i in range(200)]
    g.total_ads_list = [-1.0 if i % 2 == 0 else -1.2 for i in range(200)]
    g.volume_list = [float(g.V) for _ in range(200)]
    g.logger.print_summary()
    g.save_results("results.json")
    g.out_file.close()

    out_text = (tmp_path / "Output.out").read_text()
    data = json.loads((tmp_path / "results.json").read_text())

    # Header prints void fraction and exact excess_nmol
    assert "Void fraction: 0.600000 [-]" in out_text
    assert f"Amount of excess molecules:        {g.excess_nmol['CO2']:.10f} [-]" in out_text
    assert "Critical temperature [K]:" in out_text

    # Summary prints "Average loading excess" labels and matches JSON excess_uptake
    abs_nmol = data["results"]["CO2"]["absolute_uptake"]["nmol"]["mean"]
    expected_excess_nmol = data["results"]["CO2"]["excess_uptake"]["nmol"]["mean"]
    assert expected_excess_nmol == pytest.approx(abs_nmol - g.excess_nmol["CO2"], rel=1e-12)
    assert "Average loading excess [molecules/unit cell]" in out_text
    assert "Average loading excess [mol/kg framework]" in out_text
    assert "Average excess absolute" not in out_text
    assert f"{expected_excess_nmol:12.5f}" in out_text
