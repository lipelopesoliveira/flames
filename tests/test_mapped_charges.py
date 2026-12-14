"""Geometry-dependent framework charges mapped onto a reference scheme (for hybrid MC / MD runs)."""

import numpy as np

from flames.calculators.zero_model import ZeroModel

from .test_gctmmc import _sim


def test_mapped_charges_follow_the_geometry(toy_framework, tmp_path):
    """MappedChargeUpdater fits q_ref ~ k q_model + b_element and refreshes the charges after MD."""
    from ase.calculators.calculator import Calculator, all_changes

    from flames.charges import MappedChargeUpdater

    class ChargeModel(Calculator):  # "model charges": half of the reference, shifted per element
        implemented_properties = ["energy", "charges"]  # noqa: RUF012

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            q = np.where(np.array(atoms.get_chemical_symbols()) == "Mg", 0.4, -0.6)
            self.results = {"energy": 0.0, "charges": q + 0.01 * atoms.positions[:, 0] / 10}

    ref = toy_framework.get_initial_charges()
    upd, stats = MappedChargeUpdater.fit(ChargeModel(), toy_framework, ref)
    assert stats["r"] > 0.99 and stats["rmse"] < 0.02
    g = _sim(toy_framework, ZeroModel(), tmp_path, 2e5, 4, wl_lnf_initial=0.0)
    moved = g.current_system.copy()
    moved.positions[: len(g.framework)] += [0.5, 0.0, 0.0]
    g.set_state(moved)
    upd(g)
    q = g.current_system.get_initial_charges()[: g.n_atoms_framework]
    assert abs(q.sum()) < 1e-10 and np.allclose(q, upd.charges(g.framework))
    assert len(upd.history) == 1
