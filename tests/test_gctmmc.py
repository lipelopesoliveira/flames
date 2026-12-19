"""GC-TMMC against exact results for non-interacting adsorbates."""

import numpy as np
import pytest
from ase.calculators.calculator import Calculator, all_changes
from scipy.spatial.transform import Rotation

from flames.adsorbate import Adsorbate
from flames.calculators.zero_model import ZeroModel
from flames.cbmc import CBMCBias
from flames.gctmmc import GCTMMC, merge_gctmmc_states

MW = {"insertion": 0.5, "deletion": 0.5, "translation": 0.25, "rotation": 0.25}


def _sim(framework, model, tmp_path, pressure, n_max, cbmc=None, **kw):
    co2 = Adsorbate.from_raspa("CO2", move_weights=MW)
    g = GCTMMC(
        calculator=model,
        framework_atoms=framework,
        adsorbates=[co2],
        temperature=300.0,
        pressure=pressure,
        device="cpu",
        vdw_radii=np.zeros(120),
        vdw_factor=0.0,
        framework_energy=0.0,
        adsorbate_energy={"CO2": 0.0},
        output_to_file=True,
        output_folder=str(tmp_path),
        debug=False,
        random_seed=kw.pop("seed", 11),
        cutoff_radius=7.9,
        automatic_supercell=False,
        cbmc=cbmc,
        n_max=n_max,
        tmmc_save_every=10**9,
        **kw,
    )
    # g.logger.print_step_info = lambda *a, **k: None
    return g


def _poisson_check(g, ln_lam, tol):
    d = np.diff(g.ln_pi())
    const = d + np.log(np.arange(g.n_min, g.n_max) + 1)
    assert np.all(np.isfinite(const))
    assert const.mean() == pytest.approx(ln_lam, abs=tol)
    return const


def test_ideal_gas_poisson(toy_framework, tmp_path):
    """Ideal gas (zero energy): Pi(N) is Poisson with lambda = beta V f exactly."""
    probe = _sim(toy_framework, ZeroModel(), tmp_path / "p", 1e5, 6)
    lam = 3.0
    pressure = lam / (
        probe.beta * probe.V * probe.fugacities["CO2"] / 1e5
    )  # fugacity ~ P (phi ~ 1)
    g = _sim(toy_framework, ZeroModel(), tmp_path, pressure, 8, wl_lnf_final=0.25)
    g.run(12000)
    assert g.phase == "TMMC"
    lam_exact = g.beta * g.V * g.fugacities["CO2"]
    _poisson_check(g, np.log(lam_exact), 0.12)
    assert g.p_ref_pa == pytest.approx(pressure * g.fugacity_coeff)
    iso = g.isotherm([g.p_ref_pa])[0]
    assert iso["N"] == pytest.approx(lam_exact, rel=0.15)


class BiasModel(Calculator):
    """Host-guest energy of every guest from the CBMC grids (no guest-guest): the model the bias
    describes exactly, so Pi(N) is Poisson with lambda = beta V f <exp(-beta U)>."""

    def __init__(self) -> None:
        super().__init__()
        self.implemented_properties = ["energy", "forces"]
        self.cbmc: CBMCBias | None = None

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        idx = np.flatnonzero(atoms.get_tags() != 0)
        e = 0.0
        if len(idx):
            assert self.cbmc is not None
            self.cbmc._use_cell(atoms.cell.array)
            pos = atoms.positions[idx].reshape(-1, 3, 3)
            for mol in pos:
                e += self.cbmc._energies("CO2", mol, np.arange(3), None).sum()
        self.results = {"energy": float(e), "forces": np.zeros((len(atoms), 3))}


def _widom(cbmc, beta, n=200_000, seed=4):
    rng = np.random.default_rng(seed)
    m = cbmc.mol["CO2"]
    cbmc._use_cell(cbmc.cell)
    bead = rng.random((n, 3)) @ cbmc.cell
    rots = Rotation.random(n, random_state=seed).as_matrix()
    pos = bead[:, None, :] + np.einsum("nij,aj->nai", rots, m["rel"])
    u = sum(cbmc._energies("CO2", pos[:, a], np.full(n, a), None) for a in range(3))
    w = np.exp(-beta * u)
    return w.mean(), w.std() / np.sqrt(n)


@pytest.mark.slow
def test_cbmc_detailed_balance_exact(toy_framework, tmp_path):
    """CBMC + GC-TMMC with a non-trivial energy landscape against the exact Poisson result."""
    model = BiasModel()
    cbmc = CBMCBias(
        "UFF",
        n_trials_first_bead=20,
        n_trials_orientation=5,
        cutoff=7.9,
        grid_spacing=0.25,
        use_charges=False,
        guest_guest=False,
    )
    g = _sim(toy_framework, model, tmp_path, 1e5, 8, cbmc=cbmc, wl_lnf_final=0.25)
    model.cbmc = g.cbmc
    w, dw = _widom(g.cbmc, g.beta)
    lam_per_pa = g.beta * g.V * g.fugacities["CO2"] / 1e5 * w
    pressure = 3.0 / lam_per_pa
    g = _sim(toy_framework, model, tmp_path / "run", pressure, 8, cbmc=cbmc, wl_lnf_final=0.25)
    model.cbmc = g.cbmc
    g.run(15000)
    assert g.phase == "TMMC"
    lam = g.beta * g.V * g.fugacities["CO2"] * w
    _poisson_check(g, np.log(lam), 0.15 + dw / w)


def test_state_save_load_and_merge(toy_framework, tmp_path):
    a = _sim(toy_framework, ZeroModel(), tmp_path / "a", 2e5, 6, wl_lnf_initial=0.0, seed=1)
    a.run(1500)
    b = _sim(
        toy_framework, ZeroModel(), tmp_path / "b", 2e5, 6, n_min=4, wl_lnf_initial=0.0, seed=2
    )
    b.equilibrate(300)
    b.run(1500)
    a.save_tmmc_state()
    b.save_tmmc_state()
    m = merge_gctmmc_states(
        [tmp_path / "a" / "gctmmc_state.npz", tmp_path / "b" / "gctmmc_state.npz"]
    )
    assert (m["n_min"], m["n_max"]) == (0, 6)
    assert np.allclose(m["C"][:7], a.C + np.pad(b.C, ((4, 0), (0, 0)))[:7])
    c = _sim(toy_framework, ZeroModel(), tmp_path / "a", 2e5, 6, wl_lnf_initial=0.0, seed=1)
    c.load_tmmc_state(str(tmp_path / "a" / "gctmmc_state.npz"))
    assert np.array_equal(c.C, a.C) and c.gc_steps == a.gc_steps and c.n_current == a.n_current


def test_wl_max_steps_switches_to_tmmc(toy_framework, tmp_path):
    g = _sim(toy_framework, ZeroModel(), tmp_path, 2e5, 6, wl_lnf_final=1e-6, wl_max_steps=400)
    g.run(600)
    assert g.phase == "TMMC" and g.C.sum() > 0


def test_mixture_tmmc_in_one_component(toy_framework, tmp_path):
    """Ideal CO2 + water: Pi(N_CO2) is Poisson with lambda = beta V f_CO2 and <N_H2O> = beta V f_H2O,
    with water moved by plain GC moves at its partial fugacity."""
    p_co2, p_h2o = 1.5e6, 1.0e6  # lambda ~ 2.9 and 1.9
    P = p_co2 + p_h2o
    co2 = Adsorbate.from_raspa("CO2", mol_fraction=p_co2 / P, move_weights=MW)
    h2o = Adsorbate.from_raspa("TIP4P", name="H2O", mol_fraction=p_h2o / P, move_weights=MW)
    g = GCTMMC(
        calculator=ZeroModel(),
        framework_atoms=toy_framework,
        adsorbates=[co2, h2o],
        temperature=300.0,
        pressure=P,
        device="cpu",
        vdw_radii=np.zeros(120),
        vdw_factor=0.0,
        framework_energy=0.0,
        adsorbate_energy={"CO2": 0.0, "H2O": 0.0},
        output_to_file=True,
        output_folder=str(tmp_path),
        debug=False,
        random_seed=5,
        cutoff_radius=7.9,
        automatic_supercell=False,
        n_max=8,
        tmmc_species="CO2",
        species_weights={"CO2": 0.5, "H2O": 0.5},
        fugacity_coeff=1.0,
        wl_lnf_initial=0.0,
        tmmc_save_every=10**9,
    )
    # g.logger.print_step_info = lambda *a, **k: None
    g.run(12000)
    lam_co2 = g.beta * g.V * g.fugacities["CO2"]
    _poisson_check(g, np.log(lam_co2), 0.15)
    iso = g.isotherm([g.p_ref_pa])[0]
    assert iso["N_H2O"] == pytest.approx(g.beta * g.V * g.fugacities["H2O"], rel=0.15)


def test_after_md_hook_and_rigid_guest_refit(toy_framework, tmp_path, monkeypatch):
    """run_cycles calls after_md after every MD segment; restore_rigid_guests puts flexed molecules back
    to the rigid reference geometry (centre and orientation kept)."""
    g = _sim(toy_framework, ZeroModel(), tmp_path, 2e6, 6, wl_lnf_initial=0.0)
    g.run(400)
    assert g.n_current > 0

    def flex_guests(nsteps, **kwargs):  # stand-in for MD with a flexible model
        s = g.current_system.copy()
        idx = np.flatnonzero(s.get_tags() != 0)
        s.positions[idx] += np.random.default_rng(0).normal(scale=0.05, size=(len(idx), 3))
        g.set_state(s)

    monkeypatch.setattr(g, "md_segment", flex_guests)
    calls, shifts = [], []

    def after_md(sim):
        calls.append(sim.md_segments)
        shifts.append(sim.restore_rigid_guests())

    g.run_cycles(
        n_cycles=3,
        gc_steps=10,
        md_steps=1,
        after_md=after_md,
    )
    assert calls == [1, 2, 3] and all(0.0 < x < 0.5 for x in shifts)
    ref = g.adsorbates[0].structure
    d_ref = np.linalg.norm(ref.positions[0] - ref.positions[1])
    for block in g.get_adsorbates_index(tag=g.adsorbates[0].tag):
        d = g.current_system.get_distance(block[0], block[1], mic=True)
        assert d == pytest.approx(d_ref, abs=1e-8)
