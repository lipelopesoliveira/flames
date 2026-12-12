# CO2 in KAUST-7 (NbOFFIVE-1-Ni) at 298 K and 40 Pa

`KAUST-7.cif`: P1 unit cell with charges (56 atoms). Force field: UFF (framework) + TraPPE CO2,
LJ shifted at 12.8 A + Ewald -- the RASPA2 setup. RASPA2 reference: **1.04 molecules per unit
cell = 1.23 mol/kg, dH = -58.9 kJ/mol**.

| Script | Run | Result |
|---|---|---|
| `gcmc_classical_cbmc.py` | `MC_STEPS=5000 python gcmc_classical_cbmc.py` (~5 min) | CBMC 500x30: ~34 CO2 per 3x3x4 cell after 5000 steps; `CBMC=0` (original insertion): 0 |
| `run_gctmmc_classical.sh` | 8 windows N = 0..60 in parallel (~3 min on 8 cores) | <N>(40 Pa) = 38.9 per supercell = 1.28 mol/kg, Q_st 60 kJ/mol |
| `run_gctmmc_mlff.sh` | `MODEL=uMOF-MH.model HEAD=r2scan+d4 ./run_gctmmc_mlff.sh` (GPU) | rigid 0.392 mol/kg (Q_st 55 kJ/mol); flexible 0.275 mol/kg (cell +3.5 %) |
| `run_gctmmc_mixture.sh` | CO2 + TIP4P at 10 % RH, 6 windows | CO2 isotherm with co-adsorbed water |

Classical GC-TMMC isotherm (merged windows):

| P (Pa) | 1 | 5 | 10 | 20 | 30 | 40 | 60 | 100 |
|---|---|---|---|---|---|---|---|---|
| mol/kg | 0.071 | 0.300 | 0.554 | 0.896 | 1.119 | 1.279 | 1.490 | 1.750 |
| Q_st (kJ/mol) | 60.8 | 60.6 | 61.1 | 60.4 | 60.4 | 60.2 | 60.3 | 62.8 |

Why it needs CBMC: only 0.083 % of random CO2 insertions have a negative host-guest energy,
and the first insertion is accepted once per ~2360 random attempts (CBMC 500x30: once per 2.7).
