"""Framework charges for the CBMC bias when the framework has none (PACMAN-charge or explicit opt-out)."""

import os

import numpy as np
import pytest

from flames import charges
from flames.calculators.zero_model import ZeroModel
from flames.cbmc import CBMCBias
from flames.charges import (
    ChargeError,
    bias_framework_charges,
    has_charges,
    map_to_supercell,
)
from flames.gcmc import GCMC

from .conftest import co2_adsorbate, lj_parameters, make_toy_framework


@pytest.fixture
def uncharged_framework():
    return make_toy_framework(charged=False)


@pytest.fixture
def co2():
    return co2_adsorbate()


@pytest.fixture
def uncharged_guest():
    ads = co2_adsorbate()
    ads.structure.set_initial_charges(np.zeros(len(ads.structure)))
    return ads


def test_charged_framework_is_kept(toy_framework, co2):
    assert has_charges(toy_framework)
    assert bias_framework_charges(toy_framework, [co2]) is None


def test_uncharged_guests_need_no_charges(uncharged_framework, uncharged_guest):
    assert bias_framework_charges(uncharged_framework, [uncharged_guest]) is None


def test_missing_pacman_raises(monkeypatch, uncharged_framework, co2):
    monkeypatch.setattr(charges, "pacman_available", lambda: False)
    with pytest.raises(ChargeError, match="approve_zero_charge"):
        bias_framework_charges(uncharged_framework, [co2])


def test_approved_zero_charges(monkeypatch, uncharged_framework, co2):
    monkeypatch.setattr(charges, "pacman_available", lambda: False)
    msgs: list[str] = []
    assert (
        bias_framework_charges(
            uncharged_framework, [co2], approve_zero_charge=True, log=msgs.append
        )
        is None
    )
    assert msgs and "without electrostatics" in msgs[0]


def test_pacman_used_when_available(monkeypatch, uncharged_framework, co2):
    fake = np.linspace(-1, 1, len(uncharged_framework))
    monkeypatch.setattr(charges, "pacman_available", lambda: True)
    monkeypatch.setattr(charges, "pacman_charges", lambda atoms, charge_type="DDEC6": fake)
    msgs: list[str] = []
    q = bias_framework_charges(uncharged_framework, [co2], log=msgs.append)
    assert np.allclose(q, fake)
    assert "WARNING" in msgs[0] and "PACMAN" in msgs[0] and "DDEC6" in msgs[0]


def test_map_to_supercell(toy_framework):
    uc = toy_framework
    q = np.arange(len(uc), dtype=float)
    sc = uc.repeat((2, 1, 1))
    assert np.allclose(map_to_supercell(q, uc, sc), np.tile(q, 2))
    shuffled = sc[np.random.default_rng(0).permutation(len(sc))]
    assert np.allclose(map_to_supercell(map_to_supercell(q, uc, shuffled), shuffled, uc), q)


def _gcmc(framework, ads, tmp_path, **cbmc_kw):
    return GCMC(
        calculator=ZeroModel(),
        framework_atoms=framework,
        adsorbates=ads,
        temperature=300.0,
        pressure=1e4,
        device="cpu",
        vdw_radii=np.zeros(120),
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
            lj_parameters(),
            n_trials_first_bead=5,
            n_trials_orientation=3,
            cutoff=7.9,
            grid_spacing=0.5,
            **cbmc_kw,
        ),
    )


@pytest.mark.parametrize("as_list", [True, False])
def test_gcmc_uses_bias_only_charges(monkeypatch, uncharged_framework, co2, tmp_path, as_list):
    fake = np.where(np.array(uncharged_framework.get_chemical_symbols()) == "Mg", 1.0, -1.0)
    monkeypatch.setattr(charges, "pacman_available", lambda: True)
    monkeypatch.setattr(charges, "pacman_charges", lambda atoms, charge_type="DDEC6": fake)
    g = _gcmc(uncharged_framework, [co2] if as_list else co2, tmp_path)
    assert np.allclose(g.cbmc.framework_charges, fake)  # the bias sees the charges ...
    assert not has_charges(g.framework)  # ... the framework / model do not


def test_gcmc_refuses_zero_charges(monkeypatch, uncharged_framework, co2, tmp_path):
    monkeypatch.setattr(charges, "pacman_available", lambda: False)
    with pytest.raises(ChargeError):
        _gcmc(uncharged_framework, [co2], tmp_path)
    assert (
        _gcmc(uncharged_framework, [co2], tmp_path, approve_zero_charge=True).cbmc.framework_charges
        is None
    )


@pytest.mark.skipif(not charges.pacman_available(), reason="PACMAN-charge not installed")
def test_real_pacman_charges():
    from flames.utilities import read_cif

    fw = read_cif(os.path.join(os.path.dirname(__file__), "mofs", "MgMOF-74.cif"))
    fw.set_initial_charges(None)
    q = charges.pacman_charges(fw)
    assert len(q) == len(fw) and abs(q.sum()) < 1e-3
    sym = np.array(fw.get_chemical_symbols())
    assert q[sym == "Mg"].mean() > 0.5 and q[sym == "O"].mean() < -0.3
