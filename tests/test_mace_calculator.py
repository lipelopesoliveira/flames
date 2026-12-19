"""mace_calculator: choice of the cuEquivariance backend, and equal results with and without it."""

import sys
import types
from typing import Any

import numpy as np
import pytest

from flames.calculators import e3nn_compat
from flames.calculators import mace as fm

from .test_mlff_models import _model, _structure


@pytest.fixture
def fake_mace(monkeypatch):
    """A stand-in MACECalculator that records its arguments (no torch or checkpoint needed)."""
    calls = []

    class MACECalculator:
        convertible = True
        error = 0.0  # of the forces of the converted model
        models = (types.SimpleNamespace(atomic_numbers=[1, 6, 8, 28]),)

        def __init__(self, **kwargs):
            calls.append(kwargs)
            if kwargs.get("enable_cueq") and not self.convertible:
                raise RuntimeError("cannot convert")
            self.cueq = kwargs.get("enable_cueq", False)

        def get_forces(self, atoms):
            return np.ones((len(atoms), 3)) + (self.error if self.cueq else 0.0)

        def reset(self):
            pass

    module: Any = types.ModuleType("mace.calculators")
    module.MACECalculator = MACECalculator
    monkeypatch.setitem(sys.modules, "mace", types.ModuleType("mace"))
    monkeypatch.setitem(sys.modules, "mace.calculators", module)
    monkeypatch.setattr(e3nn_compat, "load_mace_model", lambda path, map_location: object())
    return calls, MACECalculator


@pytest.mark.parametrize(
    "cueq, installed, expected",
    [("auto", True, True), ("auto", False, False), ("off", True, False), ("on", True, True)],
)
def test_backend_choice(fake_mace, monkeypatch, cueq, installed, expected):
    calls, _ = fake_mace
    monkeypatch.setattr(fm, "cueq_available", lambda device: installed)
    fm.mace_calculator("m.model", device="cuda", head="h", cueq=cueq)
    assert calls[-1].get("enable_cueq", False) is expected
    assert calls[-1]["head"] == "h"


def test_unconvertible_model(fake_mace, monkeypatch):
    _, calculator = fake_mace
    calculator.convertible = False
    monkeypatch.setattr(fm, "cueq_available", lambda device: True)
    with pytest.warns(UserWarning, match="continuing with e3nn"):
        assert not fm.mace_calculator("m.model", cueq="auto").cueq
    with pytest.raises(RuntimeError, match="cannot convert"):
        fm.mace_calculator("m.model", cueq="on")


def test_wrong_conversion_is_not_used(fake_mace, monkeypatch):
    _, calculator = fake_mace
    calculator.error = 0.01
    monkeypatch.setattr(fm, "cueq_available", lambda device: True)
    with pytest.warns(UserWarning, match="other forces"):
        assert not fm.mace_calculator("m.model", cueq="auto").cueq
    with pytest.raises(RuntimeError, match="other forces"):
        fm.mace_calculator("m.model", cueq="on")


def test_legacy_wigner_signs_are_scoped():
    o3 = pytest.importorskip("e3nn.o3")
    before = o3.wigner_3j(1, 2, 2).clone()
    same = o3.wigner_3j(1, 1, 2).clone()
    with e3nn_compat.legacy_wigner_signs(types.SimpleNamespace(from_e3nn_04=True)):
        assert np.allclose(o3.wigner_3j(1, 2, 2), -before)
        assert np.allclose(o3.wigner_3j(1, 1, 2), same)
    assert np.allclose(o3.wigner_3j(1, 2, 2), before)
    with e3nn_compat.legacy_wigner_signs(types.SimpleNamespace()):
        assert np.allclose(o3.wigner_3j(1, 2, 2), before)


def test_cueq_needs_cuda():
    assert not fm.cueq_available("cpu")
    with pytest.raises(RuntimeError, match="CUDA"):
        fm.mace_calculator("m.model", device="cpu", cueq="on")
    with pytest.raises(ValueError, match="cueq must be"):
        fm.mace_calculator("m.model", cueq="yes")


@pytest.mark.parametrize("name", ["uMOF-MH", "uMOF-POLAR"])
def test_same_energies_and_forces(name):
    path = _model(name)
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not fm.cueq_available("cuda"):
        pytest.skip("needs CUDA and cuEquivariance")
    if name == "uMOF-POLAR":
        pytest.importorskip("graph_longrange")
    e, f = {}, {}
    for cueq in ("off", "on"):
        a = _structure()
        a.calc = fm.mace_calculator(path, dtype="float64", head="r2scan+d4", cueq=cueq)
        f[cueq], e[cueq] = a.get_forces(), a.get_potential_energy()
    assert e["on"] == pytest.approx(e["off"], abs=1e-5)
    assert np.abs(f["on"] - f["off"]).max() < 1e-5
