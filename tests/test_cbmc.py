"""Configurational-bias insertion / deletion: exactness for any model and efficiency."""

import numpy as np
import pytest
from ase.calculators import mixing
from ase.calculators.calculator import Calculator, all_changes
from ase.data import vdw_radii
from scipy.spatial.transform import Rotation

from flames.calculators.ewald import Ewald
from flames.calculators.lennard_jones import LennardJones
from flames.calculators.zero_model import ZeroModel
from flames.cbmc import CBMCBias
from flames.gcmc import GCMC

from .conftest import co2_adsorbate, lj_parameters

EXCHANGE = {"insertion": 0.5, "deletion": 0.5, "translation": 0.0, "rotation": 0.0}


def _cbmc(**kw) -> CBMCBias:
    kw.setdefault("n_trials_first_bead", 20)
    kw.setdefault("n_trials_orientation", 5)
    return CBMCBias(lj_parameters(), cutoff=7.9, grid_spacing=0.25, **kw)


def _gcmc(framework, model, tmp_path, pressure, cbmc=None, seed=11, **kw):
    return GCMC(
        calculator=model,
        framework_atoms=framework,
        adsorbates=[co2_adsorbate(move_weights=EXCHANGE)],
        temperature=300.0,
        pressure=pressure,
        device="cpu",
        vdw_radii=np.zeros(120),
        vdw_factor=0.0,
        framework_energy=0.0,
        adsorbate_energy={"CO2": 0.0},
        output_to_file=False,
        debug=False,
        output_folder=str(tmp_path),
        random_seed=seed,
        cutoff_radius=7.9,
        automatic_supercell=False,
        cbmc=cbmc,
        **kw,
    )


def _mean_n(g, steps, burn):
    g.logger.print_step_info = lambda *a, **k: None
    g.run(steps)
    return float(np.asarray(g.uptake_list)[burn:, 0].mean())


class BiasModel(Calculator):
    """scale x host-guest energy of every guest from the CBMC grids, no guest-guest terms: the exact
    answer is Poisson with lambda = beta V f <exp(-beta scale U)>, whatever the CBMC trials do."""

    implemented_properties = ["energy", "forces"]  # noqa: RUF012

    def __init__(self, scale=1.0):
        super().__init__()
        self.cbmc = None
        self.scale = scale

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        idx = np.flatnonzero(atoms.get_tags() != 0)
        e = 0.0
        if len(idx):
            self.cbmc._use_cell(atoms.cell.array)
            for mol in atoms.positions[idx].reshape(-1, 3, 3):
                e += self.cbmc._energies("CO2", mol, np.arange(3), None).sum()
        self.results = {"energy": float(self.scale * e), "forces": np.zeros((len(atoms), 3))}


def _widom(cbmc, beta, n=200_000, seed=4):
    rng = np.random.default_rng(seed)
    m = cbmc.mol["CO2"]
    cbmc._use_cell(cbmc.cell)
    bead = rng.random((n, 3)) @ cbmc.cell
    rots = Rotation.random(n, random_state=seed).as_matrix()
    pos = bead[:, None, :] + np.einsum("nij,aj->nai", rots, m["rel"])
    u = sum(cbmc._energies("CO2", pos[:, a], np.full(n, a), None) for a in range(3))
    return float(np.exp(-beta * u).mean())


@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_cbmc_detailed_balance_exact(toy_framework, tmp_path, scale):
    """Non-interacting guests in the CBMC-grid energy landscape U, model energy = scale * U:
    <N> = beta V f <exp(-beta scale U)> exactly. scale = 0.5 checks that the difference between the
    model and the bias is corrected in the acceptance rule. (The model must forbid the regions the
    capped bias never proposes -- here both forbid the framework cores.)"""
    model = BiasModel(scale)
    g = _gcmc(
        toy_framework, model, tmp_path / "p", 1e5, cbmc=_cbmc(use_charges=False, guest_guest=False)
    )
    w = _widom(g.cbmc, g.beta * scale)
    pressure = 3.0 / (g.beta * g.V * g.fugacity / 1e5 * w)
    g = _gcmc(
        toy_framework, model, tmp_path, pressure, cbmc=_cbmc(use_charges=False, guest_guest=False)
    )
    model.cbmc = g.cbmc
    lam = g.beta * g.V * g.fugacity * w
    assert w < 0.7  # far from a uniform landscape: ignoring the Rosenbluth weights would fail
    assert _mean_n(g, 10000, 1000) == pytest.approx(lam, rel=0.10)


def test_cbmc_inserts_where_random_fails(toy_framework, tmp_path):
    """A dense framework: CBMC finds the few open sites, single random trials rarely do."""
    co2_ins = {"insertion": 0.5, "deletion": 0.5, "translation": 0.0, "rotation": 0.0}
    n = {}
    for use in (False, True):
        model = mixing.SumCalculator(
            [
                LennardJones(lj_parameters(), vdw_cutoff=7.9, shifted=True),
                Ewald(cutoff=7.9, precision=1e-6),
            ]
        )
        g = GCMC(
            calculator=model,
            framework_atoms=toy_framework,
            adsorbates=[co2_adsorbate(move_weights=co2_ins)],
            temperature=300.0,
            pressure=1e3,
            device="cpu",
            vdw_radii=vdw_radii,
            vdw_factor=0.6,
            output_to_file=False,
            debug=False,
            output_folder=str(tmp_path / str(use)),
            random_seed=3,
            cutoff_radius=7.9,
            automatic_supercell=False,
            cbmc=_cbmc(n_trials_first_bead=50, n_trials_orientation=10) if use else None,
        )
        # g.logger.print_step_info = lambda *a, **k: None
        g.run(60)
        n[use] = int(np.asarray(g.uptake_list)[-1, 0])
    assert n[True] > n[False]


def test_log_space_acceptance_does_not_overflow(toy_framework, tmp_path):
    g = _gcmc(toy_framework, ZeroModel(), tmp_path, 1e5)
    with np.errstate(over="raise"):
        assert g._insertion_acceptance(
            deltaE=-50.0, adsorbate_tag=g.adsorbates[0].tag, log_bias=5.0
        )
