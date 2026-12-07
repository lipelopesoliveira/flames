"""
MLFF checkpoints against reference energies/forces (tests/data/mlff_reference.json).

The references were computed with the environments the models were made for (uMOF: mace-torch
0.3.16 + e3nn 0.4.4; UMA: fairchem-core 2.21). Run in a shared environment (e3nn >= 0.5) these
tests check that one environment serves MACE and UMA models. They need the checkpoint files:

    FLAMES_MODEL_DIR=/path/to/models pytest tests/test_mlff_models.py

(files uMOF-MH.model, uMOF-POLAR.model, uma-s-1p2.pt in that directory or one level below);
without them the tests are skipped.
"""

import glob
import json
import os

import numpy as np
import pytest
from ase import Atoms

with open(os.path.join(os.path.dirname(__file__), "data", "mlff_reference.json")) as _f:
    REF = json.load(_f)


def _structure():
    s = REF["structure"]
    return Atoms(s["symbols"], positions=s["positions"], cell=s["cell"], pbc=True)


def _model(name):
    """Checkpoint `name` (with .model or .pt) in $FLAMES_MODEL_DIR or one directory below."""
    root = os.environ.get("FLAMES_MODEL_DIR")
    if not root:
        pytest.skip("FLAMES_MODEL_DIR not set")
    for d in [root, *sorted(glob.glob(os.path.join(root, "*", "")))]:
        for cand in (name + ".model", name + ".pt"):
            if os.path.isfile(os.path.join(d, cand)):
                return os.path.join(d, cand)
    pytest.skip(f"{name} not in FLAMES_MODEL_DIR")


@pytest.mark.parametrize("name", ["uMOF-MH", "uMOF-POLAR"])
def test_mace_checkpoint_matches_reference(name):
    pytest.importorskip("mace")
    if name == "uMOF-POLAR":
        pytest.importorskip("graph_longrange")
    from mace.calculators import MACECalculator

    from flames.calculators.e3nn_compat import load_mace_model

    model = load_mace_model(_model(name), map_location="cpu")
    calc = MACECalculator(
        models=model,
        device="cpu",
        default_dtype="float64",
        head="r2scan+d4",
        model_type="PolarMACE" if type(model).__name__ == "PolarMACE" else "MACE",
    )
    a = _structure()
    a.calc = calc
    ref = REF["models"][name]
    assert a.get_potential_energy() == pytest.approx(ref["energy"], abs=1e-6)
    assert np.abs(a.get_forces() - np.array(ref["forces"])).max() < 1e-5
    if "charges" in ref:
        assert np.abs(np.asarray(calc.results["charges"]) - np.array(ref["charges"])).max() < 1e-6


def test_uma_checkpoint_matches_reference():
    pytest.importorskip("fairchem.core")
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.units.mlip_unit import load_predict_unit

    a = _structure()
    a.calc = FAIRChemCalculator(
        load_predict_unit(_model("uma-s-1p2"), device="cpu"), task_name="odac"
    )
    ref = REF["models"]["uma-s-1p2"]
    assert a.get_potential_energy() == pytest.approx(ref["energy"], abs=1e-4)
    assert np.abs(a.get_forces() - np.array(ref["forces"])).max() < 1e-4
