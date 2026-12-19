"""
Check a flames installation: ``flames-check`` (or ``python -m flames.check_install``).

Prints the versions of flames and its dependencies, the optional components (MACE, fairchem,
PACMAN-charge, CUDA), checks the bundled force fields and molecules, and runs a short CBMC GCMC
of CO2 in a small LJ + Ewald test framework. Exit code 0 if the core checks pass.

    flames-check            # core checks + short run
    flames-check --quick    # no simulation
    flames-check --require mace,charges   # also fail if these optional parts are missing
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import sys
import tempfile
import time
import traceback

OPTIONAL = {
    "mace": "mace",
    "cueq": "cuequivariance_torch",
    "uma": "fairchem.core",
    "so3lr": "so3lr",
    "charges": "PACMANCharge",
    "torch": "torch",
}


def _version(module: str) -> str:
    try:
        from importlib.metadata import version

        dist = {
            "PACMANCharge": "PACMAN-charge",
            "fairchem.core": "fairchem-core",
            "mace": "mace-torch",
            "cuequivariance_torch": "cuequivariance-torch",
        }
        return version(dist.get(module, module))
    except Exception:  # noqa: BLE001
        mod = importlib.import_module(module)
        return getattr(mod, "__version__", "?")


def _ok(label: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'ok' if ok else 'FAIL'}] {label}{(': ' + detail) if detail else ''}", flush=True)
    return ok


def small_framework():
    """A 16 A cubic toy framework of +-1 charged Mg / O sites (fast, deterministic)."""
    import numpy as np
    from ase import Atoms

    a = 4.0
    pos = [[i * a, j * a, k * a] for i in range(2) for j in range(2) for k in range(2)]
    fw = Atoms("Mg8", positions=pos, cell=[2 * a] * 3, pbc=True)
    sym = ["Mg", "O"] * 4
    fw.set_chemical_symbols(sym)
    fw.set_initial_charges([1.0 if s == "Mg" else -1.0 for s in sym])
    fw.arrays["labels"] = np.array(sym, dtype=object)
    return fw.repeat((2, 2, 2))


def run_short_gcmc(steps: int = 200) -> float:
    """CBMC GCMC of CO2 with UFF/TraPPE LJ + Ewald; returns the time per step in ms."""
    import numpy as np
    from ase.calculators import mixing
    from ase.data import vdw_radii

    from flames.adsorbate import Adsorbate
    from flames.calculators.ewald import Ewald
    from flames.calculators.lennard_jones import LennardJones
    from flames.cbmc import CBMCBias
    from flames.gcmc import GCMC

    co2 = Adsorbate.from_raspa("CO2")
    model = mixing.SumCalculator(
        [
            LennardJones("UFF", vdw_cutoff=7.9, shifted=True),
            Ewald(cutoff=7.9, precision=1e-5),
        ]
    )
    with tempfile.TemporaryDirectory() as tmp:
        g = GCMC(
            calculator=model,
            framework_atoms=small_framework(),
            adsorbates=co2,
            temperature=300.0,
            pressure=1e5,
            device="cpu",
            vdw_radii=vdw_radii,
            vdw_factor=0.6,
            output_to_file=True,
            output_folder=tmp,
            debug=False,
            random_seed=3,
            cutoff_radius=7.9,
            automatic_supercell=False,
            cbmc=CBMCBias(
                "UFF", n_trials_first_bead=20, n_trials_orientation=5, cutoff=7.9, grid_spacing=0.25
            ),
            incremental_energy=True,
            incremental_check_every=50,
        )
        # g.logger.print_step_info = lambda *a, **k: None
        t0 = time.perf_counter()
        g.run(steps)
        dt = (time.perf_counter() - t0) / steps * 1e3
        n = int(np.asarray(g.uptake_list)[-1, 0])
        if n == 0:
            raise RuntimeError("no CO2 inserted")
    # the running (incremental) energy omits the Ewald interaction of each molecule with its own
    # periodic images, which is noticeable in this 16 A cell; the acceptance rules do not use it
    print(
        f"       {steps} steps, {dt:.1f} ms/step, final N = {n}, running vs full energy "
        f"{g.incremental_max_drift:.1e} eV",
        flush=True,
    )
    return dt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="flames-check",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--quick", action="store_true", help="skip the short simulation")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument(
        "--require",
        default="",
        help="comma-separated optional parts that must be present: " + ", ".join(OPTIONAL),
    )
    args = ap.parse_args(argv)
    good = True

    import flames

    print(
        f"flames {flames.VERSION} ({os.path.dirname(flames.__file__)}), Python {sys.version.split()[0]}"
    )
    print("core dependencies:")
    for mod in ("numpy", "scipy", "ase", "numba", "vesin", "pymser", "gemmi", "pymatgen", "tqdm"):
        try:
            good &= _ok(mod, True, _version(mod))
        except Exception as err:  # noqa: BLE001  # pragma: no cover - reported to the user
            good &= _ok(mod, False, str(err))

    print("optional components:")
    required = {x.strip() for x in args.require.split(",") if x.strip()}
    for key, mod in OPTIONAL.items():
        present = importlib.util.find_spec(mod.split(".")[0]) is not None
        detail = _version(mod) if present else "not installed"
        if key == "torch" and present:
            import torch

            detail += f", CUDA {'available: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not available'}"
        ok = present or key not in required
        good &= _ok(f"{key} ({mod})", ok, detail)

    print("bundled data:")
    try:
        from flames.forcefield import (
            available_force_fields,
            available_molecules,
            load_force_field,
            load_molecule,
        )

        ffs, mols = available_force_fields(), available_molecules()
        good &= _ok("force fields", "UFF" in ffs, ", ".join(ffs))
        uff = load_force_field("UFF")
        good &= _ok("UFF parameters", uff["Zn"]["sigma"] > 0 and "C_co2" in uff, repr(uff))
        loaded = []
        for m in ("CO2", "N2", "TIP4P", "TIP5P"):
            load_molecule(m)
            loaded.append(m)
        good &= _ok("molecules", True, f"{len(mols)} bundled; loaded {', '.join(loaded)}")
    except Exception as err:  # noqa: BLE001
        good &= _ok("bundled data", False, f"{type(err).__name__}: {err}")

    if not args.quick:
        print("short CBMC GCMC (CO2, LJ + Ewald, toy framework):")
        try:
            run_short_gcmc(args.steps)
            good &= _ok("simulation", True)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            good &= _ok("simulation", False)

    print("all checks passed" if good else "SOME CHECKS FAILED")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
