"""Framework charges predicted by a polarisable MACE model (e.g. uMOF-POLAR), for the CBMC bias.

    python charges_from_polar_mace.py MIL-120.cif /path/uMOF-POLAR.model [--head r2scan+d4]

Writes <cif>_charges_<model>.npy (neutralised). The bias only needs reasonable charges: without
them flames predicts DDEC6 charges with PACMAN-charge (if installed). MIL-120.cif has no charges;
MIL-120_charges_umof_polar.npy was made with this script and was used for the runs in README.md.
"""
import argparse
import os

import numpy as np
import torch
from ase.io import read
from mace.calculators import MACECalculator

ap = argparse.ArgumentParser()
ap.add_argument("cif")
ap.add_argument("model")
ap.add_argument("--head", default="r2scan+d4")
args = ap.parse_args()

atoms = read(args.cif)
model = torch.load(args.model, map_location="cpu", weights_only=False)
atoms.calc = MACECalculator(models=model, device="cpu", default_dtype="float64", model_type="PolarMACE",
                            head=args.head)
atoms.get_potential_energy()
q = np.asarray(atoms.calc.results["charges"], dtype=float)
print(f"net charge {q.sum():+.4f} e -> neutralised")
q -= q.mean()
out = f"{os.path.splitext(args.cif)[0]}_charges_{os.path.splitext(os.path.basename(args.model))[0]}.npy"
np.save(out, q)
for el in sorted(set(atoms.get_chemical_symbols())):
    m = np.array(atoms.get_chemical_symbols()) == el
    print(f"  {el:2s}: mean {q[m].mean():+.3f}  min {q[m].min():+.3f}  max {q[m].max():+.3f}")
print(f"written {out}")
