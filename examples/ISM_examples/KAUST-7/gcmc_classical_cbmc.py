"""CO2 in KAUST-7 at 298 K and 40 Pa: classical GCMC with CBMC and single-molecule energies.

    MC_STEPS=5000 python gcmc_classical_cbmc.py          # ~5 min on 4 cores
    CBMC=0 MC_STEPS=5000 python gcmc_classical_cbmc.py   # original FLAMES insertion, for comparison

UFF (framework) + TraPPE CO2, LJ shifted at 12.8 A + Ewald, CIF charges -- the RASPA2 setup.
RASPA2 reference: 1.04 molecules per unit cell = 1.23 mol/kg (39 molecules in the 3x3x4 cell).
With CBMC 500x30 the run reaches ~34 molecules after 5000 steps; without CBMC it stays empty.
"""

import os

import numpy as np
from ase.calculators import mixing
from ase.data import vdw_radii
from numba import set_num_threads

from flames.adsorbate import Adsorbate
from flames.calculators.ewald import Ewald
from flames.calculators.lennard_jones import LennardJones
from flames.cbmc import CBMCBias
from flames.gcmc import GCMC
from flames.utilities import read_cif

here = os.path.dirname(os.path.abspath(__file__))
set_num_threads(int(os.environ.get("NUMBA_NUM_THREADS", "4")))  # flames' LJ module sets 1 on import
steps = int(os.environ.get("MC_STEPS", "5000"))
use_cbmc = os.environ.get("CBMC", "1") == "1"

framework = read_cif(os.path.join(here, "KAUST-7.cif"))  # keeps the CIF charges
framework.arrays["labels"] = np.array(framework.get_chemical_symbols(), dtype=object)  # UFF types
co2 = Adsorbate.from_raspa(
    "CO2",
    force_field="UFF",  # bundled TraPPE CO2 + UFF pseudo atoms
    move_weights={"insertion": 0.5, "deletion": 0.5, "translation": 0.25, "rotation": 0.25},
)
model = mixing.SumCalculator(
    [LennardJones("UFF", vdw_cutoff=12.8, shifted=True), Ewald(cutoff=12.8, precision=1e-6)]
)

gcmc = GCMC(
    calculator=model,
    framework_atoms=framework,
    adsorbates=co2,
    temperature=298.0,
    pressure=40.0,
    device="cpu",
    vdw_radii=vdw_radii,
    vdw_factor=0.6,
    save_frequency=100,
    debug=False,
    output_to_file=True,
    output_folder=os.path.join(here, f"gcmc_classical_{'cbmc' if use_cbmc else 'plain'}"),
    random_seed=42,
    cutoff_radius=12.8,
    automatic_supercell=True,
    cbmc=(
        CBMCBias("UFF", n_trials_first_bead=500, n_trials_orientation=30, cutoff=12.8)
        if use_cbmc
        else None
    ),
    incremental_energy=True,  # classical model: energy change of the moved molecule only
)
gcmc.logger.print_header()
gcmc.run(steps)
gcmc.logger.print_summary()
n = np.asarray(gcmc.uptake_list)[1:, 0]
tail = n[len(n) // 2 :]
print(
    f"<N> over the second half: {tail.mean():.1f} molecules per {len(gcmc.framework)}-atom cell "
    f"= {tail.mean() * gcmc.conv_factors['mol/kg']['CO2']:.3f} mol/kg (RASPA2: 1.23 mol/kg)"
)
