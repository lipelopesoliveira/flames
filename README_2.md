![GitHub-Mark-Light](docs/source/_static/img/logo_horizontal_light.png#gh-light-mode-only)
![GitHub-Mark-Dark ](docs/source/_static/img/logo_horizontal_dark.png#gh-dark-mode-only)

<div align="center">

[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/license/mit)
[![Paper](https://img.shields.io/badge/ChemArxiv-10.26434/15004623/v2-purple)](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15004623/v2)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg?logo=python&logoColor=white)](https://python.org/downloads)
[![Tests](https://github.com/lipelopesoliveira/flames/actions/workflows/main.yml/badge.svg)](https://github.com/lipelopesoliveira/flames/actions/workflows/main.yml)

</div>

<div align="center">

## FLAMES – Flexible Lattice Adsorption by Monte Carlo Engine Simulation

A computational chemistry toolkit for adsorption simulations in porous materials, built around [ASE](https://wiki.seas.harvard.edu/Ase) and designed for integration with machine learning potentials, classical force fields, and DFT.

</div>

---

## 📖 Overview

**FLAMES** is a Python package for Grand Canonical Monte Carlo (GCMC), Widom insertion tests, and molecular dynamics (MD) simulations of guest molecules in nanoporous frameworks like MOFs, COFs, and zeolites. The toolkit integrates seamlessly with machine learning potentials (MACE, DeepMD), classical force fields (LJ, UFF, TraPPE), and tight-binding/DFT methods via ASE calculator adapters.

### Key Capabilities

| Capability | Description |
|------------|-------------|
| **GCMC** | Grand Canonical Monte Carlo with insertion/deletion/movement moves |
| **Widom Insertion** | Henry coefficients and adsorption enthalpy from test-particle insertions |
| **MD Integration** | Hybrid GCMC/MD workflows with thermostats and barostats |
| **ML Potentials** | Support for MACE, DeepMD, CP2K via ASE calculator interface |
| **Force Fields** | Classical LJ, UFF, TraPPE force fields |
| **Advanced Methods** | CBMC (configurational-bias), GC-TMMC, hybrid calculators |
| **Analysis Tools** | Geometry optimization, overlap detection, thermodynamic conversions |

---

FLAMES is currently in **active development**, which means:

- 🌱 **Growing Daily**: New features, optimizations, and bug fixes are being added regularly as we build this toolkit together.
- 🔬 **Research-Focused**: This software is designed for research and exploration — perfect for pushing the boundaries of what's possible in adsorption simulations.
- 🚀 **Early Access**: You get to experience cutting-edge capabilities before they're polished for general release.

### What This Means for You

- **You're a Pioneer**: By using FLAMES now, you're helping shape its future through real-world usage and feedback.
- **Discover First**: Get hands-on with advanced features like ML potentials, hybrid GCMC/MD workflows, and configurational-bias methods before they're widely available.
- **Help Us Improve**: Every bug report, feature request, and use case you share directly contributes to making FLAMES better for everyone.

### Responsible Usage

While we're excited about what FLAMES can do, please keep in mind:

> 📌 **Use at your own risk** — This is alpha software intended for research and development purposes only. It may contain bugs or unexpected behaviors typical of early-stage projects. Not suitable for production environments or safety-critical applications.

### Making the Most of Your Experience

To get the best results during this alpha phase:

1. **Stay Current**: Regularly update to the latest version — you'll find fresh improvements frequently!
2. **Check Recent Changes**: Review the [CHANGELOG](CHANGELOG.md) to see what's new and what issues have been fixed.
3. **Read Before Running**: Browse the [documentation](docs/source/) to understand features relevant to your simulations.
4. **Report Issues**: Found something unexpected? Share it via [GitHub Issues](https://github.com/lipelopesoliveira/flames/issues) — thank you in advance for helping us improve!

---

## 🚀 Quick Start

### Installation

#### Option 1: Conda environment (recommended)

```bash
# Create and activate environment
conda env create -f environment.yml
conda activate flames

# Install FLAMES from GitHub
pip install git+https://github.com/lipelopesoliveira/flames.git
```

#### Option 2: Manual import (no installation)

```python
import sys
sys.path.append("/path/to/flames/flames")
from flames.gcmc import GCMC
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

- **[Widom Insertion](examples/Basic/1-Widom/run_widom.py)** – Calculate Henry coefficients and identify stable adsorption sites
- **[Rigid GCMC](examples/Basic/2-Rigid_GCMC/run_GCMC.py)** – Standard GCMC simulation for porous materials
- **[Isotherm Calculations](examples/Basic/3-Rigid_GCMC_Isotherm/run_GCMC_Isotherm.py)** – Generate adsorption isotherms across pressure ranges

### Intermediate Tutorials

- **[Geometry Optimization + GCMC](examples/Intermediate/1-Geometry_Optimization_GCMC/)** – Optimize framework structure before simulation
- **[MD with GCMC](examples/Intermediate/2-MD_GCMC/)** – Hybrid workflows combining MD and GCMC steps

### Advanced Tutorials

- **[Hybrid GCMC/MD with Mixed Calculators](examples/Advanced/01-Hybrid_GCMC_MD_mixed_calculators/)** – Combine classical and ML potentials
- **[TMMC Simulations](examples/Advanced/02-TMMC/)** – Thermodynamic integration methods

### Calculator Examples

| Calculator | Tutorial | Description |
|------------|----------|-------------|
| **Lennard-Jones** | `examples/Calculators/ClassicalFF/` | Classical force-field interactions |
| **DeepMD** | `examples/Calculators/DeepMD/` | Deep potential models |
| **CP2K** | `examples/Calculators/CP2K/` | Tight-binding and DFT via CP2K |

---

## 🔧 Requirements

| Package | Minimum Version |
|---------|-----------------|
| Python | ≥ 3.10 |
| pymatgen | ≥ 2022.0.0 |
| numpy | ≥ 1.2 |
| scipy | ≥ 1.6.3 |
| ase | latest |
| gemmi | latest |

Use `conda env create -f environment.yml` to install all dependencies at once.

---

## 📁 Project Structure

```
flames/
├── flames/                    # Main package
│   ├── gcmc.py               # GCMC simulator
│   ├── widom.py              # Widom insertion tool
│   ├── ase_utils.py          # MD thermostats/barostats
│   ├── calculators.py        # ML and classical calculator adapters
│   ├── utilities.py          # Core utility functions
│   ├── logger.py             # Logging helpers
│   └── ...                   # Other modules
├── examples/                 # Example scripts
│   ├── Basic/               # Widom, GCMC, isotherms
│   ├── Intermediate/        # Geometry optimization, MD+GCMC
│   ├── Advanced/            # Hybrid methods, TMMC
│   └── Calculators/         # Calculator-specific examples
├── docs/                     # Sphinx documentation
├── tests/                    # Unit tests (pytest)
├── data/                     # Molecular structures, FF parameters
├── environment.yml           # Conda environment
└── pyproject.toml           # Packaging metadata
```

---

## 📖 Documentation

Full documentation is available at the [online docs](https://lipelopesoliveira.github.io/flames/docs/_build/html/index.html).

### Quick Links

- [Installation Guide](docs/source/installation.md) – Detailed setup instructions
- [Overview](docs/source/overview.md) – Package architecture and capabilities
- [Basic Tutorials](docs/source/tutorials/basic/index.md) – Getting started with GCMC and Widom
- [Advanced Methods](docs/source/tutorials/advanced/index.md) – CBMC, GC-TMMC, hybrid workflows
- [Calculator Descriptions](docs/source/calculator_description/) – Force field and ML potential details

---

## 🧪 Testing & Development

```bash
# Install with development dependencies
pip install -e ".[dev]"

# Run tests
pytest -q

# Build documentation
cd docs && make html
```

---

## 📝 Citation

If you use FLAMES in your research, please cite:

> F. L. Oliveira, G. Sabrina, H-D Saßnick, and G. Maurin,  
> _FLAMES – A flexible and extensible code for Monte Carlo simulations of nanoporous materials_  
> ChemRxiv 2026  
> **10.26434/chemrxiv.15004623/v2** [DOI](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15004623/v2)

---

## 📄 License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.

---

## 🤝 Contributing

Contributions are welcome! See [CONTRIBUTING.md](docs/source/CONTRIBUTING.md) for guidelines.
