# CBMC and GC-TMMC for ultramicroporous materials

This page describes configurational-bias Monte Carlo (CBMC) insertion, single-molecule energies for
classical models, the bundled force fields, mixtures and the single-chain GC-TMMC of FLAMES, and how
to run them from Python or from the command line. Runnable examples: `examples/ISM_examples`
(CO2 in KAUST-7 and MIL-120).

## Why CBMC

GCMC with one random insertion trial per move inserts a molecule at a uniformly random position and
orientation, rejects it on a hard-sphere overlap and otherwise applies Metropolis. In
ultramicroporous frameworks almost every trial lands on the framework. For CO2 in KAUST-7
(NbOFFIVE-1-Ni, 298 K, 40 Pa) only 0.08 % of random insertions have a negative host-guest
energy, and one first insertion is accepted per ~2400 attempts. With an MLFF, where every attempt
costs one model evaluation, the pores do not fill in a reachable number of steps. Tightening the
overlap filter does not help: the CO2 site is closer to the framework F atoms than the sum of
their Bondi radii.

`CBMCBias` implements RASPA-style rigid-molecule CBMC (Esselink et al., *Phys. Rev. E* 51, 1560,
1995): `k1` trial positions of a first bead and `k2` orientations, each picked with its Boltzmann
weight in a cheap classical *bias* (LJ + Ewald potential of the framework on unit-cell grids plus
guest-guest LJ / damped Coulomb). The model is evaluated once, for the selected trial, and the
acceptance rule

    P_acc(N -> N+1) = min(1, beta V f / (N+1) * W_new * exp(-beta (dE_model - u_bias,new)))
    P_acc(N -> N-1) = min(1, N / (beta V f) / W_old * exp(-beta (dE_model + u_bias,old)))

corrects the difference exactly (`W`: normalised Rosenbluth weight). **The sampling is exact for any
model**; the bias only decides how efficient it is. With 500 x 30 trials the first insertion in
KAUST-7 is accepted once per ~3 attempts.

The bias proposes only configurations it does not forbid (grid energies are capped, sites closer
than 1 A to a framework atom are overlaps, as in RASPA). The model must forbid these too, which
holds for any physical model of a framework.

```python
from ase.data import vdw_radii
from flames.adsorbate import Adsorbate
from flames.cbmc import CBMCBias
from flames.gcmc import GCMC
from flames.utilities import read_cif

framework = read_cif("KAUST-7.cif")          # keeps _atom_site_charge (ase.io.read does not)
co2 = Adsorbate.from_raspa("CO2")             # bundled TraPPE CO2 with UFF pseudo atoms
gcmc = GCMC(
    model=model, framework_atoms=framework, adsorbates=co2, temperature=298.0, pressure=40.0,
    device="cuda", vdw_radii=vdw_radii, vdw_factor=0.6, cutoff_radius=6.0, automatic_supercell=True,
    cbmc=CBMCBias("UFF", n_trials_first_bead=500, n_trials_orientation=30, cutoff=12.8),
)
gcmc.run(20_000)
```

Acceptance rules are evaluated in log space (no overflow at strongly binding sites).

### Framework charges for the bias

For charged guests (CO2, water) the bias needs framework charges. If the framework has none (a CIF
without `_atom_site_charge`, as is common for MLFF work):

- with [PACMAN-charge](https://github.com/mtap-research/PACMAN-charge) installed
  (`pip install "flames[charges]"`), DDEC6 charges are predicted (`CBMCBias(charge_type=...)` for
  Bader, CM5, REPEAT) and a WARNING is printed. They are used **by the bias only**: the framework and
  the model energies are unchanged;
- otherwise `ChargeError` is raised, unless `CBMCBias(approve_zero_charge=True)` accepts a bias
  without electrostatics (still exact, less efficient).

Any reasonable charges work (CIF/DDEC, PACMAN, or charges of a polarisable MLFF such as
uMOF-POLAR); they change the convergence, not the result.

## Single-molecule energies for classical models

`GCMC(incremental_energy=True)` computes the energy change of inserting, deleting, translating,
rotating or reinserting one molecule for `LennardJones` + `Ewald` (cached structure
factor, factorised per-molecule update) instead of the whole system: 0.2 ms instead of 218 ms per
energy for 2016 framework atoms + 30 CO2. `incremental_check_every=k` compares with a full
evaluation every `k` steps. Classical models only; identity swaps and MD moves use the full energy.

## Force fields and molecules

The [ForceFields](https://github.com/lipelopesoliveira/ForceFields) collection is bundled in
`flames/data/ForceFields` (UFF and DREIDING for frameworks, TraPPE-like guests, RASPA molecule files).

```python
from flames.forcefield import load_force_field, load_molecule, available_molecules

uff = load_force_field("UFF")        # or "DREIDING", a RASPA directory, mixing_rules.def, JSON, dict
uff["Zn"], uff["O_co2"]              # {"sigma": A, "epsilon": K}
water = Adsorbate.from_raspa("TIP4P", name="H2O", mol_fraction=0.1)
own = Adsorbate.from_raspa("my_mol.def", force_field="my_ff/")
```

- Framework atoms are looked up by `atoms.arrays["labels"]` if present, else by element.
- RASPA wildcards apply (`C_` matches `C`, `C1`, `C12`), later rules override earlier ones. The match
  is stricter than in RASPA: `C_` does not match `Cl`, `Co` or `C_xyz`, so an undefined guest type is
  an error instead of silently getting framework parameters.
- A label without parameters, an unsupported interaction (Feynman-Hibbs), a mixing rule other than
  Lorentz-Berthelot or overrides in `force_field.def` raise `ForceFieldError`.
- Massless charge sites (TIP4P M, TIP5P L) become dummy atoms `X` with zero overlap radius;
  `StripVirtualSites(calc)` evaluates an MLFF on the real atoms only.

## Mixtures

Each component `i` is inserted and deleted at its partial fugacity `f_i = y_i P phi_i`
(`fugacity_coeff` may be a float or `{name: phi_i}`); `species_weights={name: w}` sets how often
each component is moved independently of the gas composition (with 40 Pa CO2 in humid air, moving
by mole fraction would spend only a few percent of the moves on CO2).

## GC-TMMC

`flames.gctmmc.GCTMMC` samples the loading `N` of one component in a window `[n_min, n_max]` in a
single grand-canonical chain:

1. Wang-Landau phase: shapes the bias only;
2. TMMC phase: collects the unbiased insertion / deletion acceptance probabilities in a collection
   matrix `C` (CBMC factors included) with a block-constant bias;
3. `ln Pi(N)` from `C`; the isotherm at **any** fugacity by reweighting
   `ln Pi(N; f) = ln Pi(N; f0) + N ln(f / f0)`, and `Q_st` from the fluctuation formula.

```python
from flames.gctmmc import GCTMMC, merge_gctmmc_states

sim = GCTMMC(model=calc, framework_atoms=framework, adsorbates=co2, temperature=298.0, pressure=40.0,
             device="cuda", vdw_radii=vdw_radii, vdw_factor=0.6, cutoff_radius=6.0,
             cbmc=CBMCBias("UFF", n_trials_first_bead=500, n_trials_orientation=30, cutoff=12.8),
             n_max=10, wl_lnf_final=0.0625, tmmc_update_every=500)
sim.run(20_000)                                               # rigid framework, or
sim.run_cycles(n_cycles=100, gc_steps=200, md_steps=100,      # flexible: GC-TMMC + NPT MD cycles
               md_kwargs={"thermostat": "mtk", "time_step": 0.5})
res = sim.save_tmmc_results(fugacities_pa=[1, 5, 10, 20, 40, 100, 400])
```

Even when only one operating point matters, `ln Pi(N)` shows how the uptake grows around it: two
materials with 0.5 mmol/g at 40 Pa may give 1.0 mmol/g at 80 Pa or 0.65 mmol/g at 1000 Pa.

- **Windows**: overlapping windows run independently (one core each for classical models) and are
  combined with `merge_gctmmc_states`; the Wang-Landau phase of a narrow window converges much faster.
- **Mixtures**: `tmmc_species="CO2"` defines `N`; other components (water at a fixed humidity) use
  ordinary GC moves at their partial fugacities and `<N_other>(N)` is reported with the isotherm.
  `equilibrate(steps, others_only=True)` loads the co-adsorbate at fixed `N` first.
- **Checks**: the isotherm is meaningful only after "WL done ... TMMC phase"; `P_last_macrostate` must
  be small at the highest pressure of interest (otherwise extend the window).
- **Slow co-adsorbates**: when water fills the pores (tens of molecules per cell) it changes faster
  than Wang-Landau converges. Use `wl_max_steps`, `wl_lnf_initial=0` (bias from `C` only) from a
  water-equilibrated state, or plain CBMC-GCMC.
- **Hybrid runs**: `run_cycles(..., after_md=f)` calls `f(sim)` after every MD segment.
  `sim.restore_rigid_guests()` refits molecules to their rigid geometry (needed when the MD model is
  flexible and the GC model rigid), and `flames.charges.MappedChargeUpdater` refreshes framework
  charges predicted by a model, mapped onto a reference scheme (`q = k q_model + b_element`).

`GCTMMC` complements `flames.tmmc.TMMC` (test insertions / deletions on given configurations per
macrostate): it needs no external propagator and gives `ln Pi(N)` and the isotherm from one run.

## Command line

```bash
flames-check                                       # versions, bundled data, a short CBMC GCMC
flames-gctmmc --framework KAUST-7.cif --adsorbate CO2 --pressure 40 --temperature 298 \
    --model classical --device cpu --n-max 12 --steps 40000 --out co2_w00_12
flames-gctmmc ... --model uMOF-MH --mace-head r2scan+d4 --mode flex --cycles 60   # MLFF, flexible
flames-gctmmc ... --model uma-s-1p2 --uma-task odac                               # UMA (fairchem)
flames-gctmmc ... --co-adsorbate TIP4P:3184:H2O --unbiased --n-max 40             # humid, plain GCMC
WINDOWS="0:9 8:17 16:25" OUT=run PARALLEL=3 scripts/run_gctmmc_windows.sh --framework ... --steps 60000
flames-gctmmc-merge run/w*/ --pressures 10 40 100 --out merged.json
```

Models are given as files or by name from `$FLAMES_MODEL_DIR`; `flames-gctmmc --help` lists every
option (CBMC trials, `--approve-zero-charge-cbmc=True`, `--framework-charges q.npy`, Wang-Landau and
TMMC settings, `--init-from`, `--restart`).

## SO3LR models

[SO3LR](https://github.com/general-molecular-simulations/so3lr) (JAX) needs Python >= 3.12 and is
not on PyPI. Its code is under the MIT License, but the weights of the `so3lr-tauri-*` models are
under CC BY-NC 4.0: **non-commercial use only**, including models fine-tuned from them.

```bash
git clone https://github.com/general-molecular-simulations/so3lr.git && cd so3lr
uv sync --locked --extra cuda12 && . .venv/bin/activate
uv pip install -e /path/to/flames
flames-gctmmc --framework KAUST-7.cif --adsorbate CO2 --pressure 40 --temperature 298 \
    --model so3lr:so3lr-tauri-l --n-max 10 --steps 25000 --out co2_so3lr
```

```python
from flames.calculators.so3lr import so3lr_calculator

model = so3lr_calculator("so3lr-tauri-l", cache_dir="~/.cache/flames-xla")
```

- **Electrostatics**: P3M by default (`--so3lr-kspace`). With the Coulomb sum truncated at 12 A
  (`none`), CO2 in KAUST-7 is overbound by about 7 kJ/mol. Use `pme` for NPT MD: the stress of
  SO3LR's P3M is off by tens of bar.
- **Compilation**: JAX compiles once per number of atoms (a few seconds each). The command line
  keeps the compiled code in `$FLAMES_XLA_CACHE` (default `~/.cache/flames-xla`) for later runs.
  `flames.calculators.so3lr.warmup` compiles a range of loadings in advance.
- **Matrix products** run in full float32 (`matmul_precision="highest"`). In JAX's default mode on
  an RTX 5080, the energy of one configuration of 112 atoms changed by 9 meV (mixed precision) from
  call to call.

## Installation

```bash
pip install -e ".[mace,charges]"        # MACE models + PACMAN charges
scripts/install_shared_env.sh           # MACE and UMA (fairchem) in one environment
docker build -t flames . && docker run --rm --gpus all -v /path/models:/models:ro flames
```

mace-torch pins `e3nn==0.4.4`, fairchem-core needs `e3nn>=0.5`. MACE runs with e3nn >= 0.5:
`flames.calculators.e3nn_compat.load_mace_model` rebuilds checkpoints written with e3nn 0.4 from their
own configuration (identical energies, forces and charges for uMOF-MH / uMOF-POLAR), so the script
installs mace-torch without that pin.

### Faster MACE with cuEquivariance

```bash
pip install -e ".[mace,cueq-cu12]"      # or cueq-cu13: the CUDA version of torch
EXTRAS=cueq-cu13 scripts/install_shared_env.sh
```

With these packages and an NVIDIA GPU, `flames-gctmmc` runs MACE and PolarMACE models with
[cuEquivariance](https://github.com/NVIDIA/cuEquivariance) kernels (`--mace-cueq off` disables it,
`on` requires it). In Python:

```python
from flames.calculators.mace import mace_calculator

model = mace_calculator("uMOF-MH.model", head="r2scan+d4")   # cueq="auto"
```

| 478 atoms (KAUST-7 + 10 CO2), RTX 5080, float32 | e3nn | cuEquivariance |
|---|---|---|
| uMOF-MH | 97 ms, 4.0 GB | 30 ms, 1.2 GB |
| uMOF-POLAR | 215 ms, 5.8 GB | 111 ms, 3.0 GB |

The converted model is compared with the original on a small structure at start-up. If the forces
differ, `auto` continues with e3nn and prints a warning, and `on` stops.

## Validation (`tests/`)

| Test | Result |
|---|---|
| `test_cbmc.py` | non-interacting guests in the bias landscape `U` with model energy `U` and `0.5 U`: `<N> = beta V f <exp(-beta U)>` (without the Rosenbluth correction 13.1 instead of 3.0) |
| `test_so3lr.py` | energies, forces and stress against SO3LR's own calculator and finite differences; skipped without `so3lr` |
| `test_gctmmc.py` | exact Poisson `ln Pi(N)` for an ideal gas, with CBMC in a non-uniform landscape, and for one component of an ideal mixture (plus `<N_other>`) |
| `test_classical_speed.py` | single-molecule energies equal full energies; same-seed trajectories with and without them; fast overlap equals all minimum-image distances |
| `test_mixtures_and_framework_updates.py` | ideal mixture: `<N_i> = beta V f_i` |
| `test_mace_calculator.py` | choice of the cuEquivariance backend; uMOF-MH / uMOF-POLAR energies and forces with and without it (CUDA, `FLAMES_MODEL_DIR`) |
| `test_mlff_models.py` | uMOF-MH / uMOF-POLAR / UMA-S energies, forces, charges against stored references (`FLAMES_MODEL_DIR`) |

On KAUST-7 with the classical UFF/TraPPE model, GC-TMMC (8 merged windows) gives 38.9 CO2 per 3x3x4
cell at 40 Pa (1.28 mmol/g) against 39.05 from a long unbiased GCMC chain and 1.23 mmol/g from
RASPA2.
