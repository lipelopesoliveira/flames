# CO2 in MIL-120 at 303 K and 0.15 bar, dry and at 75 % RH

`MIL-120.cif`: P1 cell without charges (80 atoms; the simulation uses a 480-atom supercell).
The CBMC bias uses `MIL-120_charges_umof_polar.npy` (made with `charges_from_polar_mace.py`).
Without `--framework-charges`, flames would predict DDEC6 charges with PACMAN-charge (or stop
and ask for `--approve-zero-charge-cbmc=True` if it is not installed).

| Script | Run |
|---|---|
| `run_dry.sh` | `MODEL=uMOF-MH.model HEAD=r2scan+d4 MODE=fixed ./run_dry.sh` -- 6 GC-TMMC windows N = 0..30, merged; `MODE=flex`: 32 x (250 GC-TMMC + 100 NPT MD steps) per window |
| `run_wet_gcmc.sh` | `MODEL=... ./run_wet_gcmc.sh` -- plain GCMC with CO2 + TIP4P at 3184 Pa: 20k steps rigid from empty, then 60 x (300 GC + 100 MD) flexible from that state |
| `charges_from_polar_mace.py` | `python charges_from_polar_mace.py MIL-120.cif uMOF-POLAR.model` |

UMA: `MODEL=fairchem:/path/uma-s-1p2.pt` (fairchem environment).

## Results (mmol/g)

Dry, GC-TMMC:

| Model | rigid | flexible |
|---|---|---|
| uMOF-MH | 4.13 (N = 0 not sampled) | 3.43 |
| uMOF-POLAR | 0.56 (ln Pi known for N = 2..20) | 0.48 |
| UMA-S | 2.51 | 2.55 |

75 % RH, plain GCMC, second-half averages (CO2 / H2O):

| Model | rigid, 20k steps from empty | flexible, from the loaded state |
|---|---|---|
| uMOF-MH | <= 1.1 / 7.8 | 0.007 / 11.6 |
| uMOF-POLAR | ~0 / 8.0 | 0 / 9.5 (water still rising) |
| UMA-S | <= 1.5 / 2.8 | <= 0.9 / 5.9 (water still rising) |

Water displaces CO2 in all three models; the uMOF models adsorb ~3x more water than UMA-S.

## Why GC-TMMC was not used at 75 % RH

Water (40-65 molecules per cell) is a slow coordinate. In a window N_CO2 = 0..6 the water loading
rose from 34 to 60 during the run, the Wang-Landau histogram never became flat and the bias
drifted by ~700 kT over 13 macrostates; forcing the TMMC phase after 12 000 steps
(`--wl-max-steps`) left the chain trapped at N_CO2 = 7 (the bias forbade N -> N-1 by ~95 kT).
For such systems equilibrate the co-adsorbate first and use plain GCMC (`--unbiased`), or
TMMC without WL (`--wl-lnf-initial 0`) from a water-equilibrated state with long runs.
