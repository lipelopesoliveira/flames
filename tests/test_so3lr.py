"""SO3LR calculator wrapper: device pair list == SO3LR's own path, determinism, stable shapes.

Skipped without the ``so3lr`` package (it needs JAX; ``FLAMES_SO3LR_MODEL`` selects the model).
"""

import os
from typing import Any

import numpy as np
import pytest
from ase.build import molecule

pytest.importorskip("so3lr")

from flames.calculators.so3lr import StableCapacities, so3lr_calculator

MODEL = os.environ.get("FLAMES_SO3LR_MODEL", "so3lr-tauri-s")
MOFS = os.path.join(os.path.dirname(__file__), "mofs")


def _system(seed=0, n_co2=2):
    """Small triclinic framework (MgMOF-74) with CO2 partly outside the cell."""
    from flames.utilities import read_cif

    a = read_cif(os.path.join(MOFS, "MgMOF-74.cif"))
    a.set_initial_charges(None)
    rng = np.random.default_rng(seed)
    for _ in range(n_co2):
        m = molecule("CO2")
        m.positions += rng.random(3) @ a.cell.array + 0.9 * a.cell.array[2]
        a += m
    a.positions += rng.normal(scale=0.02, size=a.positions.shape)
    return a


@pytest.fixture(scope="module")
def calcs():
    host = so3lr_calculator(model=MODEL)
    host.device_neighbors = False
    return host, so3lr_calculator(model=MODEL)


@pytest.mark.parametrize("kspace", ["p3m", "ewald", None])
def test_kspace_options_match_so3lr_path(kspace):
    from so3lr.ase_utils import make_ase_calculator

    kw: dict[str, Any] = {"smearing": 2.0, "spacing": 1.55} if kspace else {}
    kw = {"kspace_" + k: v for k, v in kw.items()}
    a = _system(seed=6)
    b = a.copy()
    a.calc = so3lr_calculator(
        model=MODEL, precision="float64", kspace_electrostatics=kspace, calculate_stress=True
    )
    b.calc = make_ase_calculator(
        model=MODEL,
        lr_cutoff=12.0,
        precision="float64",
        kspace_electrostatics=kspace,
        calculate_stress=True,
        **kw,
    )
    assert a.get_forces() == pytest.approx(b.get_forces(), abs=1e-6)
    # the stress of so3lr's P3M is itself approximate (~3e-5 eV/A^3 from finite differences)
    tol = 1e-4 if kspace == "p3m" else 1e-6
    assert a.get_stress() == pytest.approx(b.get_stress(), abs=tol)
    assert a.get_potential_energy() == pytest.approx(b.get_potential_energy(), abs=1e-5)


def test_device_pairs_match_so3lr_path(calcs):
    host, dev = calcs
    a = _system()
    b = a.copy()
    b.calc = host
    c = a.copy()
    c.calc = dev
    assert c.get_forces() == pytest.approx(b.get_forces(), abs=5e-4)
    assert c.get_potential_energy() == pytest.approx(b.get_potential_energy(), abs=2e-4)


def test_energy_only_equals_full_and_is_deterministic(calcs):
    _, dev = calcs
    a = _system(seed=1)
    a.calc = dev
    e = []
    for _ in range(3):
        dev.results = {}
        e.append(a.get_potential_energy())  # energy only
    dev.results = {}
    a.get_forces()
    assert max(e) - min(e) < 2e-4  # ~1e-5 on a GPU; TF32 matrix products would give ~1e-2 eV
    assert a.get_potential_energy() == pytest.approx(e[0], abs=1e-4)  # float32 summation order


def test_forces_are_energy_gradient():
    dev = so3lr_calculator(
        model=MODEL, precision="float64"
    )  # float32 energies are too noisy for this
    a = _system(seed=2, n_co2=1)
    a.calc = dev
    f = a.get_forces()
    i, h = len(a) - 2, 1e-3
    e = []
    for s in (+1, -1):
        b = a.copy()
        b.positions[i, 0] += s * h
        b.calc = dev
        e.append(b.get_potential_energy())
    assert -(e[0] - e[1]) / (2 * h) == pytest.approx(f[i, 0], abs=1e-4)


def test_stress_matches_so3lr_path_and_finite_differences():
    kw: dict[str, Any] = {"model": MODEL, "precision": "float64", "calculate_stress": True}
    kw["kspace_electrostatics"] = "pme"  # exact derivatives of its own energy, unlike P3M
    dev, host = so3lr_calculator(**kw), so3lr_calculator(**kw)
    host.device_neighbors = False
    a = _system(seed=4)  # CO2 outside the cell: the strain must act on the wrapped positions
    b = a.copy()
    a.calc, b.calc = dev, host
    s = a.get_stress(voigt=False)
    assert s == pytest.approx(b.get_stress(voigt=False), abs=1e-7)
    assert a.get_forces() == pytest.approx(b.get_forces(), abs=1e-6)
    h = 1e-4
    for u, v in ((0, 0), (1, 2)):
        eps = np.zeros((3, 3))
        eps[u, v] += 0.5 * h
        eps[v, u] += 0.5 * h
        e = []
        for sign in (+1, -1):
            c = a.copy()
            c.set_cell(a.cell.array @ (np.eye(3) + sign * eps), scale_atoms=True)
            c.calc = dev
            e.append(c.get_potential_energy())
        assert (e[0] - e[1]) / (2 * h * a.get_volume()) == pytest.approx(s[u, v], abs=2e-6)


def test_forces_then_stress_cost_one_evaluation():
    from flames.calculators.virtual_sites import StripVirtualSites

    dev = so3lr_calculator(model=MODEL, calculate_stress=True)
    a = _system(seed=5)
    wrapped = StripVirtualSites(dev)
    wrapped.calculate(a, ["energy", "forces", "stress"])
    assert dev.n_full + dev.n_energy_only == 1
    a.calc = dev
    dev.reset()
    a.get_forces()
    a.get_stress()
    a.get_potential_energy()
    assert dev.n_full + dev.n_energy_only == 2


def test_revisiting_a_loading_does_not_grow_capacities(calcs):
    _, dev = calcs
    a = _system(seed=3)
    a.calc = dev
    a.get_potential_energy()
    grown = dev.capacities.grown
    for k in range(4):  # same N, other configurations
        b = _system(seed=10 + k)
        b.calc = dev
        b.get_potential_energy()
    assert dev.capacities.grown - grown <= 1


def test_capacities_grow_in_steps_and_never_shrink():
    c = StableCapacities(100)
    assert c(10, 150, 950) == (200, 1100)
    assert c(10, 50, 50) == (200, 1100)
    assert c(10, 250, 50) == (300, 1100)
    c.seen(10, 250, 1000)
    assert c.guess(20)[0] >= 4 * 250
    assert min(StableCapacities(100)(3, 0, 0)) > 0  # no pairs: still a non-empty list


def test_optimization_uses_the_cpu_pair_list(calcs):
    from flames.calculators import so3lr
    from flames.calculators.virtual_sites import StripVirtualSites

    _, dev = calcs
    wrapped = StripVirtualSites(dev)
    with so3lr.optimization_pair_list(wrapped, 100):
        assert not dev.device_neighbors
    assert dev.device_neighbors
    with so3lr.optimization_pair_list(wrapped, so3lr.OPT_HOST_MAX_ATOMS + 1):
        assert dev.device_neighbors


def test_non_periodic_uses_so3lr_path(calcs):
    _, dev = calcs
    m = molecule("CO2")
    m.calc = dev
    assert np.isfinite(m.get_potential_energy())


def test_gcmc_runs_with_so3lr(tmp_path, calcs):
    from ase.data import vdw_radii

    from flames.adsorbate import Adsorbate
    from flames.gcmc import GCMC
    from flames.utilities import read_cif

    _, dev = calcs
    fw = read_cif(os.path.join(MOFS, "MgMOF-74.cif"))
    g = GCMC(
        calculator=dev,
        framework_atoms=fw,
        adsorbates=[Adsorbate.from_raspa("CO2")],
        temperature=298.0,
        pressure=1e5,
        device="cpu",
        vdw_radii=vdw_radii,
        vdw_factor=0.6,
        output_to_file=False,
        output_folder=str(tmp_path),
        random_seed=1,
        automatic_supercell=False,
    )
    g.run(20)
    assert len(g.uptake_list) > 0
