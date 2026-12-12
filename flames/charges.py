"""
Framework charges for the CBMC bias.

The CBMC bias includes the electrostatic energy of the guests in the field of the framework
charges. A CIF without ``_atom_site_charge`` gives zero charges, and for charged guests (CO2,
water) the bias would then miss the dominant host-guest term. :func:`bias_framework_charges`
handles this case:

* if `PACMAN-charge <https://github.com/mtap-research/PACMAN-charge>`_ (recommended, optional:
  ``pip install "flames[charges]"``) is installed, DDEC6 charges are predicted by PACMAN and a
  warning says so;
* otherwise an error is raised, unless the user explicitly approves a bias without
  electrostatics (``CBMCBias(approve_zero_charge=True)``). The sampling stays exact either way
  (the model energy decides), only less efficient.

The charges are used for the bias only; the energies always come from the model.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import types
import warnings

import numpy as np
from ase import Atoms
from ase.io import write

from flames.utilities import read_cif


class ChargeError(RuntimeError):
    """Charges are needed but not available."""


def has_charges(atoms: Atoms, tol: float = 1e-8) -> bool:
    return bool(np.any(np.abs(atoms.get_initial_charges()) > tol))


def pacman_available() -> bool:
    return importlib.util.find_spec("PACMANCharge") is not None


def _import_pacman():
    # PACMAN-charge imports pkg_resources (removed from setuptools >= 81) without using it
    if importlib.util.find_spec("pkg_resources") is None and "pkg_resources" not in sys.modules:
        stub = types.ModuleType("pkg_resources")

        def resource_filename(pkg: str, name: str) -> str:
            spec = importlib.util.find_spec(pkg)
            if spec is None:
                raise ModuleNotFoundError(pkg)
            if spec.origin is not None:
                package_dir = os.path.dirname(spec.origin)
            elif spec.submodule_search_locations:
                package_dir = next(iter(spec.submodule_search_locations))
            else:
                raise ModuleNotFoundError(pkg)
            return os.path.join(package_dir, name)

        stub.resource_filename = resource_filename  # type: ignore[attr-defined]
        sys.modules["pkg_resources"] = stub
    from PACMANCharge import pmcharge

    return pmcharge


def pacman_charges(atoms: Atoms, charge_type: str = "DDEC6") -> np.ndarray:
    """Partial charges of ``atoms`` (periodic framework) predicted by PACMAN-charge."""
    if not pacman_available():
        raise ChargeError("PACMAN-charge is not installed (pip install PACMAN-charge)")
    pmcharge = _import_pacman()
    with tempfile.TemporaryDirectory() as tmp:
        cif = os.path.join(tmp, "framework.cif")
        plain = atoms.copy()
        plain.set_initial_charges(None)
        write(cif, plain, format="cif")
        with contextlib.redirect_stdout(io.StringIO()):  # predict() prints its settings
            pmcharge.predict(
                cif_file=cif,
                charge_type=charge_type,
                digits=6,
                atom_type=True,
                neutral=True,
                keep_connect=True,
            )
        out = os.path.join(tmp, "framework_pacman.cif")
        if not os.path.isfile(out):  # predict() prints exceptions instead of raising them
            raise ChargeError(
                f"PACMAN-charge did not produce charges for {atoms.get_chemical_formula()}"
            )
        charged = read_cif(out)  # ase.io.read ignores _atom_site_charge
    q = charged.get_initial_charges()
    if len(charged) != len(atoms) or not np.allclose(
        charged.get_scaled_positions() % 1.0, atoms.get_scaled_positions() % 1.0, atol=1e-4
    ):
        raise ChargeError("PACMAN-charge returned a structure with a different atom order")
    return np.asarray(q, dtype=float)


def bias_framework_charges(
    framework: Atoms,
    adsorbates=(),
    approve_zero_charge: bool = False,
    charge_type: str = "DDEC6",
    log=None,
) -> np.ndarray | None:
    """
    Charges the CBMC bias should use for a framework without charges, or None.

    Returns None if ``framework`` has charges, if no adsorbate is charged, or if
    ``approve_zero_charge`` is set (bias without electrostatics, with a warning); otherwise the
    PACMAN charges of ``framework`` (with a warning). Raises :class:`ChargeError` if they are
    needed and PACMAN-charge is not installed. The framework itself is not changed, so a
    classical model still sees the charges the user gave.
    """
    charged_guests = [a.name for a in adsorbates if has_charges(a.structure)]
    if has_charges(framework) or not charged_guests:
        return None
    say = log or (lambda msg: warnings.warn(msg, stacklevel=3))
    if approve_zero_charge:
        say(
            "WARNING: the framework has no charges; the CBMC bias for "
            f"{', '.join(charged_guests)} is built without electrostatics (approved by the user). "
            "Sampling stays exact but insertions can be much less efficient."
        )
        return None
    if not pacman_available():
        raise ChargeError(
            "The framework has no partial charges, but the CBMC bias needs them for the charged guests "
            f"{', '.join(charged_guests)}. Either give a CIF with _atom_site_charge (or set "
            "atoms.set_initial_charges), install PACMAN-charge (pip install 'flames[charges]') to "
            "predict DDEC6 charges, or run the CBMC bias without electrostatics with "
            "CBMCBias(approve_zero_charge=True)."
        )
    say(
        f"WARNING: the framework has no partial charges; the CBMC bias uses {charge_type} charges "
        "predicted by PACMAN-charge (bias only: the energies come from the model)."
    )
    return pacman_charges(framework, charge_type=charge_type)


def map_to_supercell(
    values: np.ndarray, unit_cell: Atoms, supercell: Atoms, tol: float = 1e-3
) -> np.ndarray:
    """Per-atom ``values`` of ``unit_cell`` transferred to the atoms of a ``supercell`` of it."""
    inv = np.linalg.inv(unit_cell.cell.array)
    f_uc = (unit_cell.positions @ inv) % 1.0
    f_sc = (supercell.positions @ inv) % 1.0
    out = np.empty(len(supercell), dtype=np.float64)
    for i, f in enumerate(f_sc):
        d = f_uc - f
        d -= np.round(d)
        j = int(np.argmin((d**2).sum(1)))
        if np.abs(d[j]).max() > tol or unit_cell.numbers[j] != supercell.numbers[i]:
            raise ChargeError(f"supercell atom {i} has no image in the unit cell")
        out[i] = values[j]
    return out


class MappedChargeUpdater:
    """
    Geometry-dependent framework charges from a charge-predicting model, mapped onto a reference
    charge scheme: ``q = slope * q_model + offset[element]``, then neutralised.

    Fit it on one geometry where reference charges (e.g. DDEC) are known with :meth:`fit`; use it as
    ``GCTMMC.run_cycles(..., after_md=updater)``: after every MD segment the model charges of the new
    framework geometry are computed, mapped and written into the simulated system, and the classical
    energies (framework, total) are recomputed. With ``rebuild_bias_every=1`` the CBMC bias follows.
    """

    def __init__(self, calculator, slope: float, offsets: dict, charge_key: str = "charges"):
        self.calculator = calculator
        self.slope = float(slope)
        self.offsets = {str(k): float(v) for k, v in offsets.items()}
        self.charge_key = charge_key
        self.history: list[dict] = []

    def model_charges(self, framework: Atoms) -> np.ndarray:
        a = framework.copy()
        a.set_initial_charges(None)
        a.calc = self.calculator
        a.get_potential_energy()
        return np.asarray(self.calculator.results[self.charge_key], dtype=float)

    @classmethod
    def fit(cls, calculator, framework: Atoms, reference: np.ndarray, charge_key: str = "charges"):
        """Least-squares slope through the origin plus per-element offsets; returns (updater, stats)."""
        upd = cls(calculator, 1.0, {}, charge_key)
        qm = upd.model_charges(framework)
        ref = np.asarray(reference, dtype=float)
        sym = np.array(framework.get_chemical_symbols())
        slope = float(qm @ ref / (qm @ qm))
        offsets = {
            el: float(ref[sym == el].mean() - slope * qm[sym == el].mean())
            for el in sorted(set(sym))
        }
        upd.slope, upd.offsets = slope, offsets
        q = upd.map(qm, sym)
        stats = {
            "r": float(np.corrcoef(qm, ref)[0, 1]),
            "rmse": float(np.sqrt(np.mean((q - ref) ** 2))),
            "slope": slope,
            "offsets": offsets,
        }
        return upd, stats

    def map(self, q_model: np.ndarray, symbols) -> np.ndarray:
        q = self.slope * np.asarray(q_model, dtype=float) + np.array(
            [self.offsets[str(e)] for e in symbols]
        )
        return q - q.mean()

    def charges(self, framework: Atoms) -> np.ndarray:
        return self.map(self.model_charges(framework), framework.get_chemical_symbols())

    def __call__(self, sim) -> None:
        n = sim.n_atoms_framework
        fw = sim.current_system[:n].copy()
        q = self.charges(fw)
        system = sim.current_system.copy()
        qs = system.get_initial_charges()
        qs[:n] = q
        system.set_initial_charges(qs)
        fw.set_initial_charges(q)
        sim.set_framework(
            fw, build_supercell=False
        )  # classical framework energy with the new charges
        sim.set_state(system)  # classical total energy with the new charges
        if getattr(sim, "incremental", None) is not None:
            sim.incremental._ref_pos = None  # rebuild the single-molecule cache
        self.history.append(
            {
                "md_segment": sim.md_segments,
                "q_min": float(q.min()),
                "q_max": float(q.max()),
                "volume": float(system.get_volume()),
            }
        )
