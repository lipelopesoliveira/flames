import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

# Hide UserWarning and RuntimeWarning messages
import warnings

import ase
import torch
import json
import numpy as np
from ase.data import vdw_radii
from ase.io import read

from flames.calculators.non_bonded import NonBonded
from flames.adsorbate import Adsorbate
from flames.widom import Widom

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load the framework structure with partial charges
framework: ase.Atoms = read("MgMOF-74_DDEC.cif", store_tags=True)  # type: ignore
framework.set_initial_charges(framework.info["_atom_site_charge"])
framework.arrays["labels"] = np.array(framework.get_chemical_symbols(), dtype=object)
framework.info = {}

adsorbate = Adsorbate(
    name="CO2",
    structure="co2_labels.xyz",
)

with open("UFF.json", "r") as f:
    uff_lj_params = json.loads(f.read())

with open("TraPPE.json", "r") as f:
    trappe_lj_params = json.loads(f.read())

model = NonBonded(
    {**uff_lj_params, **trappe_lj_params}, vdw_cutoff=12.0, ewald_cutoff=12.0
)

Temperature = 298.0

NSteps = 3000

widom = Widom(
    calculator=model,
    framework_atoms=framework,
    adsorbate_atoms=adsorbate,
    temperature=Temperature,
    device=device,
    vdw_radii=vdw_radii,
    save_every = 100,
    print_every = 100,
    debug=False,
    output_to_file=True,
    random_seed=42,
    cutoff_radius=12.0,
    automatic_supercell=True,
)

widom.logger.print_header()

widom.run(NSteps)
widom.logger.print_summary()
widom.save_results()
