<div align="center">

![GitHub-Mark-Light](docs/source/_static/img/logo_horizontal_light.png#gh-light-mode-only)
![GitHub-Mark-Dark ](docs/source/_static/img/logo_horizontal_dark.png#gh-dark-mode-only)

[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/license/mit)
[![Paper](https://img.shields.io/badge/ChemRxiv-10.26434/15004623/v2-purple)](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15004623/v2)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg?logo=python&logoColor=white)](https://python.org/downloads)
[![Tests](https://github.com/lipelopesoliveira/flames/actions/workflows/main.yml/badge.svg)](https://github.com/lipelopesoliveira/flames/actions/workflows/main.yml)

## FLAMES – Flexible Lattice Adsorption by Monte Carlo Engine Simulation

A computational chemistry toolkit for adsorption simulations in porous materials, built to work with [ASE](https://ase-lib.org/) and designed for integration with machine-learned interatomic potentials, classical force fields, and DFT.

</div>

---

## 📖 Overview

**FLAMES** is a Python package for running Monte Carlo simulations, including Grand Canonical Monte Carlo (GCMC), Widom test particle insertion, Transition Matrix Monte Carlo (TMMC), and molecular dynamics (MD) simulations of guest molecules in nanoporous frameworks such as MOFs, COFs, and zeolites. The toolkit integrates with several machine-learned interatomic potentials (e.g. MACE, DeepMD, eSEN, UMA, etc.), tight-binding methods (e.g. DFTB, xTB), and DFT methods via ASE calculator adapters. The package also provides an implementation of non-bonded classical force fields (Lennard-Jones + Ewald summation) and supports hybrid workflows combining classical and ML potentials.

> [!WARNING]
> **Alpha Software:** FLAMES is under active development and intended for research use. APIs may change, and you should verify results carefully. Please check the [CHANGELOG](CHANGELOG.md) for recent updates and report bugs via [GitHub Issues](https://github.com/lipelopesoliveira/flames/issues).

### Key Capabilities

| Capability | Description |
|------------|-------------|
| **Widom Insertion** | Henry coefficients and adsorption enthalpy from test-particle insertions |
| **GCMC** | Grand Canonical Monte Carlo with insertion/deletion/movement moves |
| **Hybrid GCMC/MD** | Hybrid simulations combining GCMC and MD moves with thermostats and barostats |
| **TMMC** | Transition Matrix Monte Carlo for efficient sampling of configurational space |
| **ML Potentials** | Support for MACE, DeepMD, UMA, and other MLIPs via ASE calculator interface |
| **Force Fields** | Custom implementation of non-bonded classical force fields (Lennard-Jones and Ewald summation) |
| **Advanced Methods** | CBMC (configurational-bias), GC-TMMC, and others |

---

### FLAMES is currently in **active development**, which means:

- 🌱 **Growing Daily**: New features, optimizations, and bug fixes are being added regularly as we build this toolkit together.
- 🔬 **Research-Focused**: This software is designed for research and exploration — perfect for pushing the boundaries of what's possible in adsorption simulations.
- 🚀 **Early Access**: You get to experience cutting-edge capabilities before they're polished for general release.

### What This Means for You

- **You're a Pioneer**: By using FLAMES now, you're helping shape its future through real-world usage and feedback.
- **Discover First**: Get hands-on with advanced features like ML potentials, hybrid GCMC/MD workflows, and configurational-bias methods before they're widely available.
- **Help Us Improve**: Every bug report, feature request, and use case you share directly contributes to making FLAMES better for everyone.

While we're excited about what FLAMES can do, please keep in mind:

> 📌 **Use at your own risk** — This is alpha software intend for research and development purposes only. It may contain bugs or unexpected behaviors typical of early-stage projects. Not suitable for production environments or safety-critical applications.

### Making the Most of Your Experience

To get the best results during this alpha phase:

1. **Stay Updated**: Regularly update to the latest version — you may find fresh improvements and bug corrections frequently!
2. **Check Recent Changes**: Review the [CHANGELOG](CHANGELOG.md) to see what's new and what issues have been fixed.
3. **Read Before Running**: Browse the [documentation](docs/source/) to understand features relevant to your simulations.
4. **Report Issues**: Found something unexpected? Share it via [GitHub Issues](https://github.com/lipelopesoliveira/flames/issues) — thank you in advance for helping us improve!
5. **Get in touch**: If you have questions, suggestions, or want to collaborate just create an issue.

---

## 🚀 Quick Start

### Installation

#### First step: Conda environment setup

The ``environment.yml`` file contains all dependencies required to run FLAMES. To create and activate the environment, run:

```bash
# Create and activate environment
conda env create -f environment.yml
conda activate flames
```

If you intended to use FLAMES with a specific MLIP (e.g., DeepMD, UMA, etc.), please ensure that the corresponding packages are installed and accessible in your environment.

#### Option 1: Manual import (no installation, recommended)

```python
import sys
sys.path.append("/path/to/flames/flames")
from flames.gcmc import GCMC
```

#### Option 2: Install from GitHub

```bash
# Install FLAMES from GitHub
pip install git+https://github.com/lipelopesoliveira/flames.git
```

#### Option 3: pip install from source

```bash
git clone https://github.com/lipelopesoliveira/flames.git
cd flames
pip install -e .
```

---

## 📚 Examples & Tutorials

The `examples/` directory contains runnable scripts demonstrating typical workflows.

### Basic Tutorials

- **[Widom Insertion](https://lipelopesoliveira.github.io/flames/docs/_build/html/tutorials/basic/widom.html)** – Calculate Henry coefficients and identify stable adsorption sites
- **[Rigid GCMC](https://lipelopesoliveira.github.io/flames/docs/_build/html/tutorials/basic/gcmc.html)** – Standard GCMC simulation for porous materials
- **[Isotherm Calculations](https://lipelopesoliveira.github.io/flames/docs/_build/html/tutorials/basic/isotherm.html)** – Generate adsorption isotherms across pressure ranges
- **[Multicomponent GCMC](https://lipelopesoliveira.github.io/flames/docs/_build/html/tutorials/basic/multiple_ads.html)** – Simulate competitive adsorption of multiple species

### Intermediate Tutorials

- **[Hybrid GCMC/MD](https://lipelopesoliveira.github.io/flames/docs/_build/html/tutorials/intermediate/hybrid_gcmc_md.html)** – Hybrid workflows combining MD and GCMC steps

### Advanced Tutorials

- **[Hybrid GCMC/MD with Mixed Calculators](https://lipelopesoliveira.github.io/flames/docs/_build/html/tutorials/advanced/hybrid_gcmc_md_mixed_calc.html)** – Combine classical and ML potentials
- **[TMMC Simulations](https://lipelopesoliveira.github.io/flames/docs/_build/html/tutorials/advanced/hybrid_tmmc_md.html)** – Transition Matrix Monte Carlo for enhanced sampling

### Calculator Examples

- **[Lennard-Jones](https://lipelopesoliveira.github.io/flames/docs/_build/html/tutorials/calculators/lennard_jones.html)** – Classical force-field interactions based on Lennard-Jones potentials

---

## 🔧 Requirements

| Package | Minimum Version |
|---------|-----------------|
| Python | ≥ 3.10 |
| numpy | ≥ 1.2 |
| scipy | ≥ 1.6.3 |
| numba | latest |
| ase | latest |


Use `conda env create -f environment.yml` to install all dependencies at once.

---

## 📁 Project Structure

```
flames/
├── flames/                   # Main package
│   ├── gcmc.py               # GCMC simulator
│   ├── widom.py              # Widom insertion simulator
│   ├── tmmc.py               # TMMC simulator
│   ├── calculators/          # Custom calculators for ASE
│   │   ├── lennard_jones.py  # Custom implementation of Lennard-Jones potential
│   │   ├── ewald.py          # Custom implementation of Ewald summation
│   │   ├── non_bonded.py     # Combined implementation of LJ/Ewald for non-bonded interactions
│   │   ├── incremental.py    # Incremental energy calculations for LJ/Ewald
│   │   └── gnp.py            # Generalized Nonbonded Potential (GNP) calculator
│   ├── ase_utils.py          # MD thermostats/barostats wrappers
│   ├── utilities.py          # Core utility functions
│   ├── logger.py             # Logging helpers
│   └── ...                   # Other modules
├── examples/                 # Example scripts
│   ├── Basic/                # Widom, GCMC, isotherms
│   ├── Intermediate/         # Geometry optimization, MD+GCMC
│   ├── Advanced/             # Hybrid methods, TMMC
│   └── Calculators/          # Calculator-specific examples
├── docs/                     # Sphinx documentation
├── tests/                    # Unit tests (pytest)
├── data/                     # Molecular structures, FF parameters
├── environment.yml           # Conda environment
└── pyproject.toml            # Packaging metadata
```

---

## 📖 Documentation

Full documentation is available at the [online docs](https://lipelopesoliveira.github.io/flames/docs/_build/html/index.html).

### Quick Links

- [Installation Guide](https://lipelopesoliveira.github.io/flames/docs/_build/html/installation.html) – Detailed setup instructions
- [Overview](https://lipelopesoliveira.github.io/flames/docs/_build/html/overview.html) – Package architecture and capabilities
- [Basic Tutorials](https://lipelopesoliveira.github.io/flames/docs/_build/html/tutorials/basic/index.html) – Getting started with GCMC and Widom
- [Advanced Methods](https://lipelopesoliveira.github.io/flames/docs/_build/html/tutorials/advanced/index.html) – CBMC, GC-TMMC, hybrid workflows
- [Calculator Descriptions](https://lipelopesoliveira.github.io/flames/docs/_build/html/tutorials/calculators/index.html) – Force field and ML potential details

---

## 📝 Citation

If you use FLAMES in your research, please cite:

> F. L. Oliveira, S. Grigolleto, H-D Saßnick, and G. Maurin,  
> _FLAMES – A flexible and extensible code for Monte Carlo simulations of nanoporous materials_  
> ChemRxiv 2026  
> **10.26434/chemrxiv.15004623/v2** [DOI](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15004623/v2)

---

## 📄 License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.

---

## 🤝 Contributing

Contributions are welcome! See [CONTRIBUTING.md](docs/source/CONTRIBUTING.md) for guidelines.
