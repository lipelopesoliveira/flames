"""StripVirtualSites: an MLFF sees the real atoms only, and MD can ask for forces and stress."""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.lj import LennardJones

from flames.calculators.virtual_sites import StripVirtualSites


def test_forces_and_stress_of_the_real_atoms():
    real = Atoms("Ar2", positions=[[0, 0, 0], [0, 0, 3.6]], cell=[12] * 3, pbc=True)
    real.calc = LennardJones(sigma=3.4, epsilon=0.01, rc=5.0)
    full = real + Atoms("X", positions=[[0.5, 0, 1.0]])
    full.calc = StripVirtualSites(LennardJones(sigma=3.4, epsilon=0.01, rc=5.0))

    assert full.get_potential_energy() == pytest.approx(real.get_potential_energy())
    assert np.allclose(full.get_forces()[:2], real.get_forces())
    assert np.all(full.get_forces()[2] == 0)
    assert np.allclose(full.get_stress(), real.get_stress())
