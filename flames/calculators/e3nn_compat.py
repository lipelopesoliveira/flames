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

from contextlib import contextmanager

_PATCHED = False

# Wigner 3j symbols (l <= 11, in any order of the three l) whose sign differs between e3nn 0.4.4
# and e3nn >= 0.5; all others agree.
_FLIPPED_3J = {
    (a, b, c)
    for a, pairs in {
        1: [(2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (8, 8), (9, 9), (10, 10), (11, 11)],
        3: [(4, 6), (5, 7), (6, 8), (7, 9), (8, 10), (9, 11)],
        4: [(4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10), (10, 11)],
        5: [(5, 5), (6, 6), (6, 10), (7, 7), (7, 11), (8, 8), (9, 9), (10, 10), (11, 11)],
        6: [(6, 9), (7, 10), (8, 11)],
        7: [(7, 9), (8, 10), (9, 11)],
        8: [(8, 9), (9, 10), (10, 11)],
        9: [(9, 9), (10, 10), (11, 11)],
    }.items()
    for b, c in pairs
}


def _clear_cueq_cache() -> None:
    try:
        from cuequivariance import descriptors
    except ImportError:
        return
    clear = getattr(descriptors.symmetric_contraction, "cache_clear", None)
    if clear is not None:
        clear()


@contextmanager
def legacy_wigner_signs(model):
    """
    ``e3nn.o3.wigner_3j`` with the signs of e3nn 0.4 while ``model`` is converted to cuEquivariance.

    The product weights of a MACE checkpoint refer to a basis built from Wigner 3j symbols. The
    e3nn model stores that basis; the conversion rebuilds it, and with the signs of e3nn >= 0.5
    the converted model of an old checkpoint silently gives other energies. Does nothing for
    models that :func:`load_mace_model` did not rebuild from an e3nn 0.4 checkpoint.
    """
    if not getattr(model, "from_e3nn_04", False):
        yield
        return
    from e3nn import o3

    original = o3.wigner_3j

    def wigner_3j(l1, l2, l3, *args, **kwargs):
        if max(l1, l2, l3) > 11:
            raise NotImplementedError("sign convention of e3nn 0.4 is tabulated for l <= 11")
        value = original(l1, l2, l3, *args, **kwargs)
        return -value if tuple(sorted((l1, l2, l3))) in _FLIPPED_3J else value

    _clear_cueq_cache()
    o3.wigner_3j = wigner_3j
    try:
        yield
    finally:
        o3.wigner_3j = original
        _clear_cueq_cache()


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
    from mace import modules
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
    new.from_e3nn_04 = True  # see legacy_wigner_signs
    return new.eval().to(map_location)
