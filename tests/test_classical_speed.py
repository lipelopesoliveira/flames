"""Fast overlap check and single-molecule (incremental) energies for LennardJones + Ewald."""

import numpy as np
import pytest
from ase.calculators import mixing
from ase.data import vdw_radii

from flames.calculators.ewald import Ewald
from flames.calculators.incremental import IncrementalClassical
from flames.calculators.lennard_jones import LennardJones
from flames.calculators.zero_model import ZeroModel
from flames.gcmc import GCMC
from flames.operations import check_overlap_vesin

from .conftest import co2_adsorbate, co2_atoms, lj_parameters


def classical_model(ewald=True, cutoff=7.9):
    calcs = [LennardJones(lj_parameters(), vdw_cutoff=cutoff, shifted=True)]
    if ewald:
        calcs.append(Ewald(cutoff=cutoff, precision=1e-6))
    return mixing.SumCalculator(calcs)


def energy(atoms, model):
    a = atoms.copy()
    a.calc = model
    return a.get_potential_energy()


def test_fast_overlap_matches_reference(toy_framework):
    """The single-molecule fast path gives the same decisions as all minimum-image pair distances."""
    rng = np.random.default_rng(0)
    radii = np.array(vdw_radii) * 0.6
    radii[np.isnan(radii)] = 1.5
    big = toy_framework.repeat((2, 2, 2))  # 20 A cell: the fast path applies
    n_fw = len(big)
    for _ in range(5):
        m = co2_atoms()
        m.rotate(rng.random() * 360, rng.normal(size=3))
        m.translate(rng.random(3) @ big.cell.array)
        a = big.copy() + m
        a.wrap()
        g1, g2 = np.arange(n_fw), np.arange(n_fw, len(a))
        ref = any(
            (a.get_distances(k, g1, mic=True) < radii[a.numbers[k]] + radii[a.numbers[g1]]).any()
            for k in g2
        )
        assert check_overlap_vesin(a, g1, g2, radii) == ref


def test_incremental_energies_match_full(toy_framework):
    model = classical_model()
    inc = IncrementalClassical.from_model(model)
    rng = np.random.default_rng(2)
    system = toy_framework.copy()
    system.set_tags(0)

    for _ in range(3):  # successive insertions: host-guest and guest-guest terms
        m = co2_atoms()
        m.translate(rng.random(3) @ system.cell.array)
        m.set_tags(1)
        trial = system.copy() + m
        trial.wrap()
        d, token = inc.insertion(system, trial[len(system) :])
        ref = energy(trial, model) - energy(system, model) - energy(trial[len(system) :], model)
        assert d == pytest.approx(ref, abs=1e-6)
        inc.commit(trial, token)
        system = trial

    idx = np.arange(len(system) - 3, len(system))
    new = system.positions[idx] + [0.3, -0.2, 0.1]
    d, _ = inc.move(system, idx, new)
    moved = system.copy()
    moved.positions[idx] = new
    assert d == pytest.approx(energy(moved, model) - energy(system, model), abs=1e-6)
    d, _ = inc.deletion(system, idx)
    ref = (
        energy(system, model)
        - energy(system[: len(system) - 3], model)
        - energy(system[idx], model)
    )
    assert d == pytest.approx(ref, abs=1e-6)


def _gcmc(framework, model, tmp_path, **kw):
    return GCMC(
        calculator=model,
        framework_atoms=framework,
        adsorbates=[co2_adsorbate()],
        temperature=300.0,
        pressure=kw.pop("pressure", 2e6),
        device="cpu",
        vdw_radii=vdw_radii,
        vdw_factor=0.6,
        output_to_file=False,
        debug=False,
        output_folder=str(tmp_path),
        random_seed=kw.pop("seed", 5),
        cutoff_radius=kw.pop("cutoff", 7.9),
        automatic_supercell=False,
        **kw,
    )


def test_same_seed_incremental_and_full_gcmc(toy_framework, tmp_path, quiet):
    """Same seed, same decisions: incremental energies change only the cost of a step."""
    runs = []
    for inc in (False, True):
        g = quiet(
            _gcmc(
                toy_framework,
                classical_model(ewald=False),
                tmp_path / str(inc),
                incremental_energy=inc,
            )
        )
        g.run(150)
        runs.append((np.asarray(g.uptake_list)[:, 0].copy(), g.current_total_energy))
    assert runs[1][0].max() > 0
    assert np.array_equal(runs[0][0], runs[1][0])
    assert runs[0][1] == pytest.approx(runs[1][1], abs=1e-4)


def test_incremental_check_resynchronises(toy_framework, tmp_path, quiet):
    g = quiet(
        _gcmc(
            toy_framework,
            classical_model(),
            tmp_path,
            incremental_energy=True,
            incremental_check_every=20,
        )
    )
    g.run(100)
    full = energy(g.current_system, classical_model())
    assert g.current_total_energy == pytest.approx(full, abs=1e-3)


def test_incremental_rejects_other_models():
    with pytest.raises(ValueError, match="ZeroModel"):
        IncrementalClassical.from_model(ZeroModel())
