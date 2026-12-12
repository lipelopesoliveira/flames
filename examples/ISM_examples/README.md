# ISM examples: CO2 capture in ultramicroporous MOFs

Two ultramicroporous frameworks where GCMC with single random insertion trials cannot load CO2;
they motivated the CBMC, single-molecule-energy and GC-TMMC features (see the documentation page
[CBMC and GC-TMMC](../../docs/source/tutorials/advanced/cbmc_gctmmc.md)).

| Example | System | What it shows |
|---|---|---|
| [KAUST-7](KAUST-7) | NbOFFIVE-1-Ni, CO2 at 298 K / 40 Pa (direct air capture) | classical GCMC vs RASPA2; GC-TMMC isotherm in parallel windows; uMOF-MH rigid vs flexible; CO2 + water |
| [MIL-120](MIL-120) | Al-MOF, CO2 at 303 K / 0.15 bar, dry and 75 % RH | CIF without charges; three MLFFs (uMOF-MH, uMOF-POLAR, UMA-S), rigid vs flexible; why plain GCMC is used in humid conditions |

Requirements: `scripts/install_shared_env.sh` (MACE and UMA in one environment; the uMOF models
need `mace-torch >= 0.3.16`, uMOF-POLAR also `graph_longrange 0.4.0`, both installed by the script). The model files are not included; pass them with `MODEL=...`.
All scripts call `flames-gctmmc` / `scripts/run_gctmmc_windows.sh` and write their output next
to the script.
