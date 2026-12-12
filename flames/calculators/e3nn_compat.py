"""
Load MACE models pickled with e3nn 0.4.x in an environment with e3nn >= 0.5.

mace-torch pins ``e3nn==0.4.4`` while fairchem (UMA) needs ``e3nn>=0.5``. The only incompatibility
found for the uMOF / MACE checkpoints is the pickle format of e3nn's ``CodeGenMixin``: 0.4.x stores
each generated submodule as ``{name: torchscript_bytes}``, 0.5+ as ``{name: (type, bytes)}``.
:func:`patch_e3nn_legacy_pickles` makes the new loader accept the old entries (as "torchscript",
which is what they are); energies, forces and charges are then identical to an e3nn 0.4.4
environment (``tests/test_mlff_models.py``).
"""

from __future__ import annotations

_PATCHED = False


def patch_e3nn_legacy_pickles() -> bool:
    """Idempotent; returns True if e3nn >= 0.5 is installed and the loader was patched."""
    global _PATCHED
    if _PATCHED:
        return True
    try:
        from e3nn.util.codegen import _mixin
    except ImportError:
        return False
    cls = _mixin.CodeGenMixin
    original = cls.__setstate__
    import inspect

    if "buffer_type" not in inspect.getsource(original):  # e3nn 0.4.x: nothing to do
        return False

    def __setstate__(self, d):
        state = d.get("__codegen__")
        if state and any(isinstance(v, (bytes, bytearray)) for v in state.values()):
            d = dict(d)
            d["__codegen__"] = {
                k: ("torchscript", bytes(v)) if isinstance(v, (bytes, bytearray)) else v
                for k, v in state.items()
            }
        return original(self, d)

    cls.__setstate__ = __setstate__
    _PATCHED = True
    return True


def _e3nn_version() -> tuple[int, ...]:
    import e3nn

    return tuple(int(x) for x in e3nn.__version__.split(".")[:2])


def _is_legacy(model) -> bool:
    """True if the model was unpickled from an e3nn 0.4.x checkpoint into e3nn >= 0.5."""
    for mod in model.modules():
        if type(mod).__name__ == "SphericalHarmonics" and not hasattr(mod, "sph_func"):
            return True
    return False


def load_mace_model(path: str, map_location="cpu"):
    """
    ``torch.load`` of a MACE checkpoint that also works with e3nn >= 0.5.

    With e3nn 0.4.x the file is loaded as is. With e3nn >= 0.5 a checkpoint written with e3nn 0.4.x
    unpickles (see :func:`patch_e3nn_legacy_pickles`) but its e3nn submodules have the old internal
    layout, so the model is rebuilt from its own configuration
    (``mace.tools.scripts_utils.extract_config_mace_model``) and its weights are loaded strictly.
    Supported: ScaleShiftMACE, MACELES, PolarMACE (the classes the MACE extractor knows).
    """
    import torch

    if _e3nn_version() < (0, 5):
        return torch.load(path, map_location=map_location, weights_only=False)
    patch_e3nn_legacy_pickles()
    old = torch.load(path, map_location="cpu", weights_only=False)
    if not _is_legacy(old):
        return old.to(map_location)
    import mace.modules as modules
    from mace.tools.scripts_utils import extract_config_mace_model

    cfg = extract_config_mace_model(old)
    if "error" in cfg:
        raise RuntimeError(
            f"{path}: written with e3nn 0.4.x and cannot be rebuilt for e3nn "
            f"{'.'.join(map(str, _e3nn_version()))}: {cfg['error']}"
        )
    dtype = next(old.parameters()).dtype
    new = getattr(modules, type(old).__name__)(**cfg).to(dtype)
    state = old.state_dict()
    # e3nn 0.4.x Gate: ElementwiseTensorProduct without weights stored an empty `weight` and a
    # constant `output_mask`; e3nn >= 0.5 has no such buffers. Nothing learned is dropped.
    expected = set(new.state_dict())
    for key in [k for k in state if k not in expected]:
        legacy = key.endswith(".mul.output_mask") or (
            key.endswith(".mul.weight") and state[key].numel() == 0
        )
        if not legacy:
            raise RuntimeError(f"{path}: parameter {key} has no counterpart in the rebuilt model")
        del state[key]
    new.load_state_dict(state, strict=True)
    for attr in ("heads",):
        if hasattr(old, attr):
            setattr(new, attr, getattr(old, attr))
    return new.eval().to(map_location)
