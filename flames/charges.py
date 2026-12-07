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
        stub.resource_filename = lambda pkg, name: os.path.join(  # type: ignore[attr-defined]
            os.path.dirname(importlib.util.find_spec(pkg).origin), name
        )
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
    out = np.empty(len(supercell))
    for i, f in enumerate(f_sc):
        d = f_uc - f
        d -= np.round(d)
        j = int(np.argmin((d**2).sum(1)))
        if np.abs(d[j]).max() > tol or unit_cell.numbers[j] != supercell.numbers[i]:
            raise ChargeError(f"supercell atom {i} has no image in the unit cell")
        out[i] = values[j]
    return out
