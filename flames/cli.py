"""
Command-line drivers for GC-TMMC / GCMC with CBMC.

``flames-gctmmc``        one GC-TMMC window (or a plain GCMC chain with ``--unbiased``), rigid
                         framework or alternating GC and NPT MD (``--mode flex``)
``flames-gctmmc-merge``  merge the ``gctmmc_state.npz`` of several windows into one isotherm

Examples::

    # CO2 in a rigid framework with uMOF-MH (MACE), N = 0..12, 0.15 bar, 303 K
    flames-gctmmc --framework MIL-120.cif --adsorbate CO2 --pressure 15000 --temperature 303 \\
        --model uMOF-MH.model --mace-head r2scan+d4 --n-max 12 --steps 20000 --out co2_w00_12

    # same with water at 75 % RH (TIP4P, plain GC moves at its partial pressure), flexible
    flames-gctmmc ... --co-adsorbate TIP4P:3184:H2O --mode flex --cycles 60

    # classical UFF/TraPPE LJ + Ewald (the CIF must carry charges for the model)
    flames-gctmmc --framework KAUST-7.cif --adsorbate CO2 --pressure 40 --model classical ...

    flames-gctmmc-merge co2_w*/ --pressures 1000 5000 15000
"""

from __future__ import annotations

import os
from typing import Any

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one walker per process; many processes share the CPU
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")  # Triton kernels need Python.h on some hosts

import argparse
import glob
import json
import sys
import time

DEFAULT_PRESSURES = [100, 1000, 2000, 5000, 10000, 15000, 20000, 50000, 100000]


def str2bool(value) -> bool:
    if isinstance(value, bool):
        return value
    v = str(value).strip().lower()
    if v in ("1", "true", "yes", "y", "on"):
        return True
    if v in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected True/False, got {value!r}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="flames-gctmmc",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    s = p.add_argument_group("system")
    s.add_argument("--framework", required=True, help="framework CIF (P1 or with symmetry)")
    s.add_argument(
        "--framework-labels",
        choices=["element", "cif"],
        default="element",
        help="force-field types of the framework atoms: element symbols (default) or CIF labels",
    )
    s.add_argument(
        "--framework-charges",
        default=None,
        help=".npy with one charge per framework atom (overrides the CIF charges)",
    )
    s.add_argument(
        "--adsorbate",
        required=True,
        help="TMMC component: bundled molecule name (CO2, N2, TIP4P, ...) or a RASPA .def file",
    )
    s.add_argument(
        "--name", default=None, help="name of the TMMC component (default: molecule name)"
    )
    s.add_argument(
        "--pressure", type=float, required=True, help="partial pressure of the TMMC component, Pa"
    )
    s.add_argument(
        "--co-adsorbate",
        action="append",
        default=[],
        metavar="MOLECULE:P_PA[:NAME]",
        help="other component simulated with plain GC moves at partial pressure P_PA (repeatable)",
    )
    s.add_argument("--temperature", type=float, default=298.0)
    s.add_argument(
        "--force-field",
        default="UFF",
        help="LJ parameters of the CBMC bias (and of --model classical): UFF, DREIDING, a RASPA "
        "force-field directory, force_field_mixing_rules.def or JSON",
    )
    s.add_argument(
        "--pseudo-atoms", default=None, help="RASPA pseudo_atoms.def for user molecule files"
    )
    s.add_argument(
        "--species-weight",
        type=float,
        default=0.4,
        help="mixtures: fraction of the moves acting on the TMMC component",
    )

    m = p.add_argument_group("model")
    m.add_argument(
        "--model",
        required=True,
        help="'classical' (LJ + Ewald of --force-field), a MACE .model file, or a fairchem/UMA "
        "checkpoint (fairchem:<file>, or a file name starting with 'uma'); files are also "
        "looked up in $FLAMES_MODEL_DIR (/models in the Docker image), with or without "
        "the .model/.pt extension; or a SO3LR model (so3lr:so3lr-tauri-m, so3lr:so3lr-tauri-l, "
        "so3lr:<fine-tuned model directory>)",
    )
    m.add_argument("--device", default="cuda")
    m.add_argument(
        "--so3lr-lr-cutoff",
        type=float,
        default=12.0,
        help="SO3LR: real-space cutoff of the long-range electrostatics and dispersion, A",
    )
    m.add_argument(
        "--so3lr-kspace",
        default="p3m",
        choices=["p3m", "pme", "ewald", "none"],
        help="SO3LR: reciprocal-space electrostatics (none: Coulomb sum truncated at the cutoff)",
    )
    m.add_argument("--dtype", default="float32", choices=["float32", "float64"], help="MACE dtype")
    m.add_argument(
        "--mace-head", default=None, help="MACE head (multi-head models, e.g. r2scan+d4)"
    )
    m.add_argument("--uma-task", default="odac", help="fairchem/UMA task name")
    m.add_argument(
        "--cutoff", type=float, default=12.8, help="classical model / CBMC bias cutoff, A"
    )

    c = p.add_argument_group("CBMC")
    c.add_argument("--cbmc-k1", type=int, default=500, help="trial positions of the first bead")
    c.add_argument("--cbmc-k2", type=int, default=30, help="trial orientations")
    c.add_argument(
        "--approve-zero-charge-cbmc",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="framework without charges and no PACMAN-charge: build the bias without "
        "electrostatics instead of stopping (=True)",
    )
    c.add_argument(
        "--charge-type", default="DDEC6", help="PACMAN charge model for CIFs without charges"
    )

    t = p.add_argument_group("GC-TMMC")
    t.add_argument("--n-min", type=int, default=0)
    t.add_argument("--n-max", type=int, required=True)
    t.add_argument("--unbiased", action="store_true", help="plain GCMC chain (no TMMC bias)")
    t.add_argument(
        "--wl-lnf-initial", type=float, default=1.0, help="0 = TMMC from the start (no Wang-Landau)"
    )
    t.add_argument("--wl-lnf-final", type=float, default=0.125)
    t.add_argument(
        "--wl-max-steps", type=int, default=0, help="end the WL phase after this many steps"
    )
    t.add_argument("--wl-flatness", type=float, default=0.8)
    t.add_argument("--update-every", type=int, default=300, help="TMMC block length")

    r = p.add_argument_group("run")
    r.add_argument(
        "--mode",
        choices=["fixed", "flex"],
        default="fixed",
        help="rigid framework, or cycles of GC steps + NPT MD (flexible framework)",
    )
    r.add_argument("--steps", type=int, default=20000, help="fixed: GC steps")
    r.add_argument("--cycles", type=int, default=60, help="flex: GC + MD cycles")
    r.add_argument("--cycle-gc", type=int, default=300)
    r.add_argument("--cycle-md", type=int, default=100)
    r.add_argument("--md-timestep", type=float, default=0.5, help="fs")
    r.add_argument("--eq-drive", type=int, default=0, help="steps to drive N into the window first")
    r.add_argument(
        "--eq-others", type=int, default=0, help="mixtures: steps moving only the co-adsorbates"
    )
    r.add_argument(
        "--init-from", default=None, help="start configuration (.traj, e.g. a water-loaded state)"
    )
    r.add_argument("--restart", action="store_true", help="continue from <out>/gctmmc_state.npz")
    r.add_argument(
        "--pressures",
        type=float,
        nargs="+",
        default=DEFAULT_PRESSURES,
        help="partial pressures of the isotherm written at the end, Pa",
    )
    r.add_argument("--vdw-factor", type=float, default=0.6)
    r.add_argument("--out", required=True)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--save-every", type=int, default=200)
    r.add_argument(
        "--numba-threads", type=int, default=int(os.environ.get("NUMBA_NUM_THREADS", "4"))
    )
    return p


def resolve_model_path(name: str) -> str:
    """A model file as given, or looked up in ``$FLAMES_MODEL_DIR`` (``/models`` in the Docker image) and
    its subdirectories, also without its extension (``uMOF-MH`` -> ``uMOF-MH.model``, ``uma-s-1p2`` -> ``uma-s-1p2.pt``).
    """
    if os.path.isfile(name):
        return name
    root = os.environ.get("FLAMES_MODEL_DIR", "")
    dirs = (
        [root] + sorted(glob.glob(os.path.join(root, "*", ""))) if root else [""]
    )  # and one level down
    for d in dirs:
        for cand in (name, name + ".model", name + ".pt"):
            path = os.path.join(d, cand) if d else cand
            if os.path.isfile(path):
                return path
    where = (
        f" or in FLAMES_MODEL_DIR={root}"
        if root
        else " (set FLAMES_MODEL_DIR to look in a model directory)"
    )
    raise SystemExit(f"model file {name!r} not found{where}")


def load_model(args, framework):
    """ASE calculator from ``--model``; MLFFs are wrapped so that massless sites are skipped."""
    from flames.calculators.virtual_sites import StripVirtualSites

    spec = args.model
    if spec == "classical":
        from ase.calculators import mixing

        from flames.calculators.ewald import Ewald
        from flames.calculators.lennard_jones import LennardJones
        from flames.charges import has_charges

        lj = LennardJones(args.force_field, vdw_cutoff=args.cutoff, shifted=True)
        if not has_charges(framework):
            print(
                "WARNING: --model classical with a framework without charges: Lennard-Jones only, no "
                "electrostatics in the model energy.",
                flush=True,
            )
            return mixing.SumCalculator([lj]), True
        return mixing.SumCalculator([lj, Ewald(cutoff=args.cutoff, precision=1e-6)]), True
    if spec.startswith("so3lr:"):
        from flames.calculators.so3lr import so3lr_calculator

        cache = os.environ.get(
            "FLAMES_XLA_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "flames-xla")
        )
        precision = "mixed" if args.dtype == "float32" else "float64"
        calc = so3lr_calculator(
            model=spec.removeprefix("so3lr:"),
            lr_cutoff=args.so3lr_lr_cutoff,
            kspace_electrostatics=None if args.so3lr_kspace == "none" else args.so3lr_kspace,
            precision=precision,
            calculate_stress=args.mode == "flex",
            cache_dir=cache,
        )
        return StripVirtualSites(calc), False
    fairchem = spec.startswith("fairchem:") or os.path.basename(spec).lower().startswith("uma")
    path = resolve_model_path(spec.removeprefix("fairchem:").removeprefix("mace:"))
    if fairchem:
        from fairchem.core import FAIRChemCalculator
        from fairchem.core.units.mlip_unit import load_predict_unit

        unit = load_predict_unit(path, inference_settings="default", device=args.device)
        return StripVirtualSites(FAIRChemCalculator(unit, task_name=args.uma_task)), False
    from mace.calculators import MACECalculator

    from flames.calculators.e3nn_compat import load_mace_model

    mdl = load_mace_model(path, map_location=args.device)  # also with e3nn >= 0.5 (shared UMA env)
    kw = {"head": args.mace_head} if args.mace_head else {}
    model_type = "PolarMACE" if type(mdl).__name__ == "PolarMACE" else "MACE"
    return (
        StripVirtualSites(
            MACECalculator(
                models=mdl,
                device=args.device,
                default_dtype=args.dtype,
                model_type=model_type,
                **kw,
            )
        ),
        False,
    )


def parse_co_adsorbate(spec: str):
    parts = spec.split(":")
    if len(parts) not in (2, 3):
        raise SystemExit(f"--co-adsorbate {spec!r}: expected MOLECULE:P_PA[:NAME]")
    return parts[0], float(parts[1]), (parts[2] if len(parts) == 3 else None)


def gctmmc_main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    import warnings

    import numpy as np
    from ase.data import vdw_radii
    from numba import set_num_threads

    from flames.adsorbate import Adsorbate
    from flames.cbmc import CBMCBias
    from flames.gctmmc import GCTMMC
    from flames.utilities import read_cif

    set_num_threads(args.numba_threads)  # flames' LJ calculator sets 1 thread on import
    warnings.filterwarnings("ignore", module="ase")

    framework = read_cif(args.framework)
    if args.framework_labels == "element":
        framework.arrays["labels"] = np.array(framework.get_chemical_symbols(), dtype=object)
    if args.framework_charges:
        framework.set_initial_charges(np.load(args.framework_charges))

    mw = {"insertion": 0.5, "deletion": 0.5, "translation": 0.25, "rotation": 0.25}
    others = [parse_co_adsorbate(x) for x in args.co_adsorbate]
    p_total = args.pressure + sum(p for _, p, _ in others)
    ads = [
        Adsorbate.from_raspa(
            args.adsorbate,
            name=args.name,
            force_field=args.force_field,
            pseudo_atoms=args.pseudo_atoms,
            mol_fraction=args.pressure / p_total,
            move_weights=mw,
        )
    ]
    for mol, p, name in others:
        ads.append(
            Adsorbate.from_raspa(
                mol,
                name=name,
                force_field=args.force_field,
                pseudo_atoms=args.pseudo_atoms,
                mol_fraction=p / p_total,
                move_weights=mw,
            )
        )
    names = [a.name for a in ads]
    if len(set(names)) != len(names):
        raise SystemExit(f"component names must differ: {names} (use --name / MOLECULE:P:NAME)")

    model, classical = load_model(args, framework)
    kw: dict[str, Any] = {}
    if others:
        w = args.species_weight
        kw = {
            "tmmc_species": ads[0].name,
            "species_weights": {ads[0].name: w, **{a.name: (1 - w) / len(others) for a in ads[1:]}},
        }
    if args.unbiased:
        tkw: dict[str, Any] = {
            "wl_lnf_initial": 0.0,
            "wl_lnf_final": 0.0,
            "tmmc_update_every": 10**12,
        }
    else:
        tkw = {
            "wl_lnf_initial": args.wl_lnf_initial,
            "wl_lnf_final": args.wl_lnf_final,
            "wl_max_steps": args.wl_max_steps,
            "wl_flatness": args.wl_flatness,
            "tmmc_update_every": args.update_every,
        }
    if classical:
        kw["incremental_energy"] = True
    cbmc = CBMCBias(
        args.force_field,
        n_trials_first_bead=args.cbmc_k1,
        n_trials_orientation=args.cbmc_k2,
        cutoff=args.cutoff,
        approve_zero_charge=args.approve_zero_charge_cbmc,
        charge_type=args.charge_type,
    )
    sim = GCTMMC(
        calculator=model,
        framework_atoms=framework,
        adsorbates=ads,
        temperature=args.temperature,
        pressure=p_total,
        device=args.device,
        vdw_radii=vdw_radii,
        vdw_factor=args.vdw_factor,
        save_every=args.save_every,
        debug=False,
        output_to_file=True,
        output_folder=args.out,
        random_seed=args.seed,
        cutoff_radius=args.cutoff if classical else 6.0,
        automatic_supercell=True,
        cbmc=cbmc,
        n_min=args.n_min,
        n_max=args.n_max,
        tmmc_save_every=args.save_every,
        **kw,
        **tkw,
    )
    print(
        f"{len(sim.framework)} framework atoms, V = {sim.V * 1e30:.0f} A^3, T = {args.temperature} K, "
        f"P({ads[0].name}) = {args.pressure:g} Pa"
        + "".join(f", P({a.name}) = {p:g} Pa" for a, (_, p, _) in zip(ads[1:], others)),
        flush=True,
    )
    state = os.path.join(args.out, "gctmmc_state.npz")
    restarted = args.restart and os.path.exists(state)
    if restarted:
        sim.load_tmmc_state(state)
        print(f"restarted at {sim.gc_steps} GC steps", flush=True)
    elif args.init_from:
        sim.load_state(args.init_from)
        sim.set_framework(sim.current_system[: sim.n_atoms_framework].copy(), build_supercell=False)
        print(f"initial state {args.init_from}: N = {dict(sim.n_adsorbates)}", flush=True)
    sim.logger.print_header()

    t0 = time.perf_counter()
    if not restarted:
        if args.eq_drive:
            sim.equilibrate(args.eq_drive)
        if args.eq_others and others:
            sim.equilibrate(args.eq_others, others_only=True)
        if args.eq_drive or args.eq_others:
            print(f"equilibrated: N = {dict(sim.n_adsorbates)}", flush=True)
    if args.mode == "fixed":
        sim.run(args.steps)
    else:
        md = {
            "thermostat": "mtk",
            "time_step": args.md_timestep,
            "output_interval": args.cycle_md,
            "movie_interval": args.cycle_md,
        }
        sim.run_cycles(
            n_cycles=args.cycles, gc_steps=args.cycle_gc, md_steps=args.cycle_md, md_kwargs=md
        )

    res = sim.save_tmmc_results(fugacities_pa=args.pressures)
    print(
        f"done in {(time.perf_counter() - t0) / 3600:.2f} h: {sim.gc_steps} GC steps, {sim.md_segments} MD "
        f"segments, phase {res['phase']}; N = {dict(sim.n_adsorbates)}",
        flush=True,
    )
    if args.unbiased:
        up = np.asarray(sim.uptake_list[1:], dtype=float)
        half = up[len(up) // 2 :] if len(up) else up
        if len(half):
            mol_kg = sim.conv_factors["mol/kg"]
            print(
                "plain GCMC, mean over the second half: "
                + ", ".join(
                    f"{n} {v:.2f} ({v * mol_kg[n]:.3f} mol/kg)"
                    for n, v in zip(sim.n_adsorbates, half.mean(0))
                ),
                flush=True,
            )
    else:
        _print_isotherm(res["isotherm"], ads[0].name)
    return 0


def _f(v, spec):
    return "nan" if v is None else format(v, spec)


def _print_isotherm(rows, name=""):
    if rows and not any(r["N"] == r["N"] for r in rows):  # all NaN
        print(
            "  isotherm not available yet (no transitions collected: still in the Wang-Landau phase?)"
        )
        return
    for r in rows:
        extra = "".join(
            f"  {k} = {_f(v, '5.2f')}" for k, v in r.items() if k.startswith("N_") and k != "N_last"
        )
        print(
            f"  P{'_' + name if name else ''} {r['fugacity_Pa']:9.1f} Pa: N = {_f(r['N'], '6.2f')}  {_f(r['mol/kg'], '.3f')} mol/kg  "
            f"Qst = {_f(r['Qst_kJ_mol'], '5.1f')} kJ/mol{extra}  P(N_max) = {_f(r['P_last_macrostate'], '.1e')}",
            flush=True,
        )


def merge_main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="flames-gctmmc-merge",
        description="Merge GC-TMMC windows (directories or gctmmc_state.npz files).",
    )
    p.add_argument("inputs", nargs="+")
    p.add_argument("--pressures", type=float, nargs="+", default=DEFAULT_PRESSURES)
    p.add_argument("--out", default=None, help="write the merged result as JSON")
    args = p.parse_args(argv)

    import numpy as np

    from flames.gctmmc import merge_gctmmc_states

    files = []
    for x in args.inputs:
        files += sorted(glob.glob(os.path.join(x, "gctmmc_state.npz"))) if os.path.isdir(x) else [x]
    if not files:
        raise SystemExit("no gctmmc_state.npz found")
    m = merge_gctmmc_states(files)
    known = np.isfinite(m["ln_pi"])
    rows = m["C"].sum(1)
    iso = m["isotherm"](args.pressures)
    print(
        f"{len(files)} windows, N {m['n_min']}..{m['n_max']}, ln Pi known on {known.sum()}/{len(known)}, "
        f"min attempts per macrostate {rows.min():.0f}"
    )
    _print_isotherm(iso)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(
                {
                    "windows": files,
                    "n_min": m["n_min"],
                    "n_max": m["n_max"],
                    "ln_pi": [float(x) if np.isfinite(x) else None for x in m["ln_pi"]],
                    "attempts": rows.tolist(),
                    "isotherm": iso,
                },
                f,
                indent=2,
            )
    return 0


if __name__ == "__main__":
    sys.exit(gctmmc_main())
