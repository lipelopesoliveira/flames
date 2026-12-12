import pytest

e3nn = pytest.importorskip("e3nn")


def test_patch_is_idempotent_and_version_aware():
    from flames.calculators.e3nn_compat import _e3nn_version, patch_e3nn_legacy_pickles

    first = patch_e3nn_legacy_pickles()
    assert patch_e3nn_legacy_pickles() == first
    assert first == (_e3nn_version() >= (0, 5))


def test_legacy_codegen_state_is_accepted():
    from flames.calculators.e3nn_compat import _e3nn_version, patch_e3nn_legacy_pickles

    if _e3nn_version() < (0, 5):
        pytest.skip("e3nn 0.4.x reads its own format")
    import io

    import torch
    from e3nn.util.codegen import CodeGenMixin

    patch_e3nn_legacy_pickles()

    class M(CodeGenMixin, torch.nn.Module):
        pass

    buf = io.BytesIO()
    torch.jit.save(torch.jit.script(torch.nn.Linear(2, 2)), buf)
    m = M.__new__(M)
    torch.nn.Module.__init__(m)
    state = dict(m.__dict__)
    state["__codegen__"] = {"lin": buf.getvalue()}  # the e3nn 0.4.x layout
    m.__setstate__(state)
    assert isinstance(m.lin, torch.jit.ScriptModule)
