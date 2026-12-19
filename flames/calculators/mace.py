"""
MACE models as ASE calculators for flames, with cuEquivariance where it is available.

cuEquivariance (https://github.com/NVIDIA/cuEquivariance) replaces the e3nn tensor products of a
loaded MACE model by NVIDIA's CUDA kernels: same weights, same energies within rounding, less time
and memory per evaluation. Because a conversion can go wrong without an error (e.g. other sign
conventions in another e3nn version), the converted model is compared with the original on a small
structure before it is used. It needs an NVIDIA GPU and ``pip install "flames[cueq-cu12]"`` (or
``cueq-cu13``, matching the CUDA version of torch).
"""

from __future__ import annotations

import importlib.util
import warnings
from typing import Any

import numpy as np
from ase import Atoms

CUEQ_PACKAGES = ("cuequivariance", "cuequivariance_torch", "cuequivariance_ops_torch")


def cueq_available(device: str) -> bool:
    """True on a CUDA device with cuEquivariance and its CUDA kernels installed."""
    return str(device).startswith("cuda") and all(
        importlib.util.find_spec(name) is not None for name in CUEQ_PACKAGES
    )


def _probe(calc) -> Atoms:
    """Eight atoms of (up to eight) elements of the model on a distorted 2 A grid."""
    numbers = [int(z) for z in calc.models[0].atomic_numbers]
    common = [z for z in (1, 6, 7, 8) if z in numbers]
    numbers = common + [z for z in numbers if z not in common]
    grid = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)], float)
    jitter = np.random.default_rng(0).uniform(-0.2, 0.2, grid.shape)
    return Atoms(
        np.resize(numbers[:8], 8), positions=2.0 * grid + jitter, cell=[9.0, 9.5, 10.0], pbc=True
    )


def _forces_agree(calc, reference, rtol: float = 1e-3) -> bool:
    atoms = _probe(reference)
    f = calc.get_forces(atoms)
    f_ref = reference.get_forces(atoms)
    return bool(np.abs(f - f_ref).max() <= rtol * max(np.abs(f_ref).max(), 1.0))


def mace_calculator(
    path: str,
    device: str = "cuda",
    dtype: str = "float32",
    head: str | None = None,
    cueq: str = "auto",
    **kwargs: Any,
):
    """
    ``MACECalculator`` of a checkpoint (MACE or PolarMACE, also with e3nn >= 0.5).

    Parameters
    ----------
    path : str
        MACE ``.model`` file.
    device : str
        Torch device.
    dtype : str
        ``float32`` or ``float64``.
    head : str or None
        Head of a multi-head model.
    cueq : str
        ``"auto"`` (default): use cuEquivariance if :func:`cueq_available`, and fall back to e3nn
        with a warning if the model cannot be converted or the converted model gives other forces.
        ``"on"``: raise in these cases. ``"off"``: e3nn.
    **kwargs
        Passed to ``MACECalculator``.
    """
    if cueq not in ("auto", "on", "off"):
        raise ValueError(f"cueq must be 'auto', 'on' or 'off', got {cueq!r}.")
    available = cueq != "off" and cueq_available(device)
    if cueq == "on" and not available:
        raise RuntimeError(
            "cueq='on' needs a CUDA device and cuEquivariance: "
            'pip install "flames[cueq-cu12]" (or cueq-cu13, as the CUDA version of torch).'
        )
    if head:
        kwargs["head"] = head

    from mace.calculators import MACECalculator

    from flames.calculators.e3nn_compat import legacy_wigner_signs, load_mace_model

    def build(**extra: Any):
        model = load_mace_model(path, map_location=device)
        with legacy_wigner_signs(model):
            return MACECalculator(
                models=model,
                device=device,
                default_dtype=dtype,
                model_type="PolarMACE" if type(model).__name__ == "PolarMACE" else "MACE",
                **extra,
                **kwargs,
            )

    reference = build()
    if not available:
        return reference
    try:
        calc = build(enable_cueq=True)
        if not _forces_agree(calc, reference):
            raise RuntimeError("the converted model gives other forces than the original")
        calc.reset()
        return calc
    except Exception as err:
        if cueq == "on":
            raise
        warnings.warn(f"cuEquivariance not used for {path} ({err}); continuing with e3nn.")
    return reference
