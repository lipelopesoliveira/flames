import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

# Hide UserWarning and RuntimeWarning messages
import warnings

import ase
import json
import numpy as np
from ase.data import vdw_radii
from ase.io import read

from flames.calculators.non_bonded import NonBonded
from flames.adsorbate import Adsorbate
from flames.gcmc import GCMC

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Load the framework structure with partial charges
framework: ase.Atoms = read("MgMOF-74_DDEC.cif", store_tags=True)  # type: ignore
framework.set_initial_charges(framework.info["_atom_site_charge"])
framework.arrays["labels"] = np.array(framework.get_chemical_symbols(), dtype=object)
framework.info = {}


adsorbate = Adsorbate(
    name="CO2",
    structure="co2_labels.xyz",
    eos={"criticalTemperature": 304.1282, "criticalPressure": 7377300.0, "acentricFactor": 0.22394},
    move_weights={"insertion": 0.5, "deletion": 0.5, "translation": 0.5, "rotation": 0.5},
)

with open("UFF.json", "r") as f:
    uff_lj_params = json.loads(f.read())

with open("TraPPE.json", "r") as f:
    trappe_lj_params = json.loads(f.read())

model = NonBonded(
    {**uff_lj_params, **trappe_lj_params}, vdw_cutoff=12.0, ewald_cutoff=12.0
)


Temperature = 298.0  # in Kelvin
pressure = 100_000  # in Pa = 1 bar
MCSteps = 10000


print(
    f"Running GCMC simulation for pressure: {pressure:.2f} Pa at temperature: {Temperature:.2f} K"
)

gcmc = GCMC(
    calculator=model,
    framework_atoms=framework,
    adsorbates=adsorbate,
    temperature=Temperature,
    pressure=pressure,
    device='cpu',
    vdw_radii=vdw_radii,
    vdw_factor=0.6,
    save_every=100,
    print_every=1,
    debug=False,
    output_to_file=True,
    random_seed=42,
    cutoff_radius=12.0,
    automatic_supercell=True,
    incremental_energy=True,
)


gcmc.logger.print_header()

gcmc.run(MCSteps)

gcmc.logger.print_summary()

gcmc.save_results()
