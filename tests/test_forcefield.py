import json
import os

import numpy as np
import pytest
from ase import Atoms

from flames.adsorbate import Adsorbate
from flames.calculators.lennard_jones import LennardJones
from flames.forcefield import (
    DATA_DIR,
    ForceField,
    ForceFieldError,
    available_force_fields,
    available_molecules,
    load_force_field,
    load_molecule,
)
from flames.raspa_io import check_water_geometry

MIXING = """# general rule for shifted vs truncated
truncated
# general rule tailcorrections
no
# number of defined interactions
4
# type interaction epsilon sigma
C_      lennard-jones  50.0  3.4
Ow      lennard-jones  80.0  3.1
Hw      none
Xx_     buckingham     1.0  2.0  3.0
# general mixing rule
Lorentz-Berthelot
"""
PSEUDO = """#number of pseudo atoms
2
#type print as chem oxidation mass charge polarization B-factor radii connectivity anisotropic anisotropic-type tinker-type
Ow  yes O O 0 15.9994 -0.8 0.0 1.0 0.7 0 0 relative 0
Hw  yes H H 0 1.00794  0.4 0.0 1.0 0.7 0 0 relative 0
"""
WATER = """# critical constants: Temperature [T], Pressure [Pa], and Acentric factor [-]
647.0
22064000.0
0.344
#Number Of Atoms
3
# Number of groups
1
# group
rigid
# number of atoms
3
# atomic positions
0 Ow   0.0     0.0  0.0
1 Hw   0.757   0.0  0.586
2 Hw  -0.757   0.0  0.586
# Chiral centers Bond  BondDipoles Bend  UrayBradley InvBend  Torsion Imp. Torsion Bond/Bond Stretch/Bend Bend/Bend Stretch/Torsion Bend/Torsion IntraVDW IntraCoulomb
               0    2            0    0            0       0        0            0         0            0         0               0            0        0            0
# Bond stretch: atom n1-n2, type, parameters
0 1 RIGID_BOND
0 2 RIGID_BOND
# Number of config moves
0
"""


@pytest.fixture
def raspa_dir(tmp_path):
    (tmp_path / "force_field_mixing_rules.def").write_text(MIXING)
    (tmp_path / "pseudo_atoms.def").write_text(PSEUDO)
    (tmp_path / "W3.def").write_text(WATER)
    return tmp_path


def test_bundled_data():
    assert {"UFF", "DREIDING"} <= set(available_force_fields())
    assert {"CO2", "N2", "TIP4P", "TIP5P"} <= set(available_molecules())


def test_uff_wildcards_and_guests():
    ff = load_force_field()  # UFF is the default
    assert ff.name == "UFF" and ff.shifted
    assert ff["C"] == ff["C1"] == ff["C12"] == {"sigma": 3.43085, "epsilon": 52.83806}
    assert ff["Cl"]["sigma"] == pytest.approx(3.51638)  # not the C_ wildcard
    assert ff["Cs"]["sigma"] == pytest.approx(4.02419)
    assert ff["O_co2"] == {"sigma": 3.05, "epsilon": 79.0}
    assert ff["Hw_T4"] == {"sigma": 0.0, "epsilon": 0.0}  # "none" = no LJ
    assert load_force_field("uff")["Zn"] == ff["Zn"]  # case-insensitive name


def test_bundled_parameter_fixes():
    """Values fixed in the bundled ForceFields (UFF: Rappe et al. 1992, Table 1; TraPPE N2)."""
    uff, dre = load_force_field("UFF"), load_force_field("DREIDING")
    assert uff["Cr"] == {"sigma": 2.69319, "epsilon": 7.54829}  # x = 3.023 A
    assert uff["Mo"] == {"sigma": 2.71902, "epsilon": 28.18030}  # D = 0.056 kcal/mol (was Nb's)
    assert uff["Li"] == {"sigma": 2.18359, "epsilon": 12.58049}
    assert uff["CG2R61"] == uff["C_Ar"] == uff["C"]
    assert uff["N_n2"] == {"sigma": 3.31, "epsilon": 36.0}
    assert dre["Mg"] == uff["Mg"]


def test_dreiding_rule_order_for_raspa():
    """RASPA applies 'X_' to every label starting with X and the last match wins, so a shorter
    wildcard must come before the longer ones (S_ before Si_, I_ before In_)."""
    rules = [r[0] for r in load_force_field("DREIDING").rules]
    for i, a in enumerate(rules):
        for b in rules[i + 1 :]:
            assert not (b.endswith("_") and a != b and a.startswith(b[:-1])), f"{b} shadows {a}"


def test_bundled_molecules_are_neutral():
    for name in ("CO2", "N2", "SO2", "SPC-E", "TIP4P", "TIP4P_Ew", "TIP5P", "TIP5P_Ew"):
        atoms, _ = load_molecule(name)
        assert abs(atoms.get_initial_charges().sum()) < 1e-6, name


@pytest.mark.parametrize("label", ["Kr", "I", "C_ar", "O_co2_Z", "Xe"])
def test_missing_labels_raise(label):
    ff = load_force_field("UFF")
    assert label not in ff
    with pytest.raises(ForceFieldError, match=label):
        ff[label]


def test_unsupported_interaction_raises():
    with pytest.raises(ForceFieldError, match="feynman-hibbs"):
        load_force_field("UFF")["H_com"]


def test_check_lists_all_missing_labels():
    with pytest.raises(ForceFieldError) as err:
        load_force_field("UFF").check(["C", "Kr", "Xe", "Kr"], what="framework")
    msg = str(err.value)
    assert "Kr" in msg and "Xe" in msg and msg.count("'Kr'") == 1


def test_custom_raspa_force_field(raspa_dir):
    ff = load_force_field(str(raspa_dir))
    assert not ff.shifted and ff.pseudo_atoms_path.endswith("pseudo_atoms.def")
    assert ff["C3"] == {"sigma": 3.4, "epsilon": 50.0}
    assert ff["Hw"]["epsilon"] == 0.0
    with pytest.raises(ForceFieldError, match="buckingham"):
        ff["Xx1"]
    assert load_force_field(str(raspa_dir / "force_field_mixing_rules.def"))["Ow"]["sigma"] == 3.1


def test_unsupported_mixing_rule(tmp_path):
    (tmp_path / "force_field_mixing_rules.def").write_text(
        MIXING.replace("Lorentz-Berthelot", "Jorgensen")
    )
    with pytest.raises(ForceFieldError, match="mixing rule"):
        load_force_field(str(tmp_path))


def test_force_field_def_overrides_rejected(raspa_dir):
    (raspa_dir / "force_field.def").write_text("# rules to overwrite\n1\nC_ Ow lennard-jones 1 1\n")
    with pytest.raises(ForceFieldError, match="force_field.def"):
        load_force_field(str(raspa_dir))


def test_json_and_dict(tmp_path):
    d = {"Zn": {"sigma": 2.46, "epsilon": 62.4}}
    p = tmp_path / "ff.json"
    p.write_text(json.dumps(d))
    assert load_force_field(str(p))["Zn"] == d["Zn"]
    assert load_force_field(d)["Zn"] == d["Zn"]
    assert "Zn1" not in load_force_field(d)  # JSON / dict labels are exact


def test_bundled_molecules():
    co2, eos = load_molecule("CO2")
    assert list(co2.arrays["labels"]) == ["O_co2", "C_co2", "O_co2"]
    assert co2.get_initial_charges().sum() == pytest.approx(0.0)
    assert eos["criticalTemperature"] == pytest.approx(304.1282)
    tip4p, _ = load_molecule("tip4p")  # case-insensitive
    assert (tip4p.numbers == 0).sum() == 1  # massless M site
    assert check_water_geometry(tip4p) == []
    tip5p, _ = load_molecule("TIP5P")
    assert (tip5p.numbers == 0).sum() == 2


def test_user_molecule_and_pseudo_atoms(raspa_dir):
    w, eos = load_molecule(str(raspa_dir / "W3.def"), force_field=str(raspa_dir))
    assert w.get_chemical_symbols() == ["O", "H", "H"]
    assert np.allclose(w.get_initial_charges(), [-0.8, 0.4, 0.4])
    assert eos["criticalPressure"] == pytest.approx(22064000.0)


def test_molecule_label_without_lj_raises(raspa_dir):
    with pytest.raises(ForceFieldError, match="O_co2"):
        load_molecule(
            "CO2",
            force_field=str(raspa_dir),
            pseudo_atoms=os.path.join(DATA_DIR, "UFF", "pseudo_atoms.def"),
        )


def test_unknown_molecule():
    with pytest.raises(FileNotFoundError, match="available"):
        load_molecule("NotAMolecule")


def test_adsorbate_from_raspa():
    ads = Adsorbate.from_raspa("TIP4P", name="H2O", mol_fraction=0.2)
    assert ads.name == "H2O" and ads.mol_fraction == 0.2
    assert ads.molar_mass == pytest.approx(18.01528, rel=1e-4)
    assert Adsorbate.from_raspa("CO2").name == "CO2"


def test_lj_calculator_accepts_force_field(toy_framework):
    a = toy_framework.copy()
    co2, _ = load_molecule("CO2")
    co2.translate([2.0, 2.0, 2.0])
    a += co2
    a.arrays["labels"] = np.array(
        list(toy_framework.arrays["labels"]) + list(co2.arrays["labels"]), dtype=object
    )
    uff = load_force_field("UFF")
    labels = {str(x) for x in a.arrays["labels"]}
    as_dict = {k: uff[k] for k in labels}
    e = []
    for params in ("UFF", uff, as_dict):
        b = a.copy()
        b.calc = LennardJones(params, vdw_cutoff=7.9, shifted=True)
        e.append(b.get_potential_energy())
    assert e[0] == pytest.approx(e[1]) == pytest.approx(e[2])


def test_lj_calculator_missing_label_raises():
    a = Atoms("Kr2", positions=[[0, 0, 0], [2, 0, 0]], cell=[10] * 3, pbc=True)
    a.calc = LennardJones("UFF", vdw_cutoff=4.0)
    with pytest.raises(ForceFieldError, match="Kr"):
        a.get_potential_energy()


def test_force_field_repr_and_mapping():
    ff = ForceField(
        [("C_", "lennard-jones", 1.0, 2.0), ("C1", "lennard-jones", 3.0, 4.0)], name="t"
    )
    assert ff["C1"] == {"sigma": 4.0, "epsilon": 3.0}  # later rule wins
    assert ff["C2"] == {"sigma": 2.0, "epsilon": 1.0}
    assert len(ff) == 2 and set(ff) == {"C_", "C1"}
    assert "t" in repr(ff)


def test_cbmc_bias_takes_force_field_names(toy_framework, tmp_path):
    from ase.data import vdw_radii

    from flames.calculators.zero_model import ZeroModel
    from flames.cbmc import CBMCBias
    from flames.gcmc import GCMC

    g = GCMC(
        calculator=ZeroModel(),
        framework_atoms=toy_framework,
        adsorbates=[Adsorbate.from_raspa("CO2")],
        temperature=300.0,
        pressure=1e4,
        device="cpu",
        vdw_radii=vdw_radii,
        vdw_factor=0.6,
        output_to_file=False,
        debug=False,
        output_folder=str(tmp_path),
        random_seed=1,
        cutoff_radius=7.9,
        automatic_supercell=False,
        framework_energy=0.0,
        adsorbate_energy={"CO2": 0.0},
        cbmc=CBMCBias(
            "UFF", n_trials_first_bead=5, n_trials_orientation=2, cutoff=7.9, grid_spacing=0.5
        ),
    )
    assert g.cbmc.lj.name == "UFF"


def test_cbmc_rejects_unknown_framework_types(tmp_path):
    from ase.data import vdw_radii

    from flames.calculators.zero_model import ZeroModel
    from flames.cbmc import CBMCBias
    from flames.gcmc import GCMC

    fw = Atoms(
        "Kr8", positions=np.random.default_rng(0).random((8, 3)) * 16, cell=[16] * 3, pbc=True
    )
    with pytest.raises(ForceFieldError, match="Kr"):
        GCMC(
            calculator=ZeroModel(),
            framework_atoms=fw,
            adsorbates=[Adsorbate.from_raspa("CO2")],
            temperature=300.0,
            pressure=1e4,
            device="cpu",
            vdw_radii=vdw_radii,
            vdw_factor=0.6,
            output_to_file=False,
            debug=False,
            output_folder=str(tmp_path),
            random_seed=1,
            cutoff_radius=7.9,
            automatic_supercell=False,
            framework_energy=0.0,
            adsorbate_energy={"CO2": 0.0},
            cbmc=CBMCBias(
                "UFF",
                n_trials_first_bead=5,
                n_trials_orientation=2,
                cutoff=7.9,
                grid_spacing=0.5,
                approve_zero_charge=True,
            ),
        )
