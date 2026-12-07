"""
Read RASPA molecule definitions (``*.def``) together with ``pseudo_atoms.def`` into ASE.

Massless charge sites of RASPA (e.g. the M site of TIP4P, the lone pairs of TIP5P; chemical
element "-" in pseudo_atoms.def) become ASE dummy atoms ``X`` (atomic number 0, mass 0). They
carry charge (and no LJ): they have a zero overlap radius, the CBMC first bead is never a massless
site, and MLFFs are evaluated without them
(:class:`flames.calculators.virtual_sites.StripVirtualSites`).
"""

from __future__ import annotations

import re
import warnings

import numpy as np
from ase import Atoms


def read_pseudo_atoms(path: str) -> dict:
    """{label: {"element", "mass", "charge"}} from a RASPA pseudo_atoms.def."""
    out = {}
    with open(path) as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    for ln in lines[1:]:  # first data line is the number of pseudo atoms
        cols = ln.split()
        if len(cols) < 7:
            continue
        label, chem, mass, charge = cols[0], cols[3], float(cols[5]), float(cols[6])
        out[label] = {"element": "X" if chem == "-" else chem, "mass": mass, "charge": charge}
    return out


def read_raspa_molecule(def_path: str, pseudo_atoms_path: str) -> tuple[Atoms, dict]:
    """
    Read a rigid RASPA molecule.

    Returns ``(atoms, eos)`` where ``atoms`` has ``arrays["labels"]`` (RASPA pseudo-atom names),
    initial charges and masses from pseudo_atoms.def, and ``eos`` holds the critical constants
    in the FLAMES format (``criticalTemperature``, ``criticalPressure``, ``acentricFactor``).
    """
    pseudo = read_pseudo_atoms(pseudo_atoms_path)
    with open(def_path) as f:
        raw = [re.split(r"//", ln)[0].rstrip() for ln in f]
    data = [ln.strip() for ln in raw if ln.strip() and not ln.lstrip().startswith("#")]
    tc, pc, w = float(data[0].split()[0]), float(data[1].split()[0]), float(data[2].split()[0])
    n_atoms = int(data[3].split()[0])
    # atomic positions follow "# atomic positions"; find the first line of the form "0 label x y z"
    start = next(
        i
        for i, ln in enumerate(data)
        if re.match(r"^0\s+\S+\s+[-+0-9.eE]+\s+[-+0-9.eE]+\s+[-+0-9.eE]+$", ln)
    )
    labels, pos = [], []
    for ln in data[start : start + n_atoms]:
        cols = ln.split()
        labels.append(cols[1])
        pos.append([float(c) for c in cols[2:5]])
    missing = [lab for lab in labels if lab not in pseudo]
    if missing:
        raise KeyError(f"{def_path}: pseudo atoms {missing} not in {pseudo_atoms_path}")
    atoms = Atoms(symbols=[pseudo[lab]["element"] for lab in labels], positions=np.array(pos))
    atoms.set_masses([pseudo[lab]["mass"] for lab in labels])
    atoms.set_initial_charges([pseudo[lab]["charge"] for lab in labels])
    atoms.arrays["labels"] = np.array(labels, dtype=object)
    q = atoms.get_initial_charges().sum()
    if abs(q) > 1e-6:
        warnings.warn(f"{def_path}: net charge {q:+.6f} e")
    eos = {"criticalTemperature": tc, "criticalPressure": pc, "acentricFactor": w}
    return atoms, eos


def check_water_geometry(atoms: Atoms, tol: float = 1e-3) -> list[str]:
    """
    Sanity checks for 4-/5-site rigid water: the TIP4P M site must lie on the H-O-H bisector
    (towards the H atoms), the TIP5P lone pairs in the plane perpendicular to H-O-H, on the side
    opposite to the H atoms. Returns a list of problems (empty if fine).
    """
    z = atoms.numbers
    o = np.flatnonzero(z == 8)
    h = np.flatnonzero(z == 1)
    v = np.flatnonzero(z == 0)
    if len(o) != 1 or len(h) != 2 or len(v) not in (1, 2):
        return []
    p = atoms.positions
    bis = (p[h[0]] - p[o[0]]) + (p[h[1]] - p[o[0]])
    bis /= np.linalg.norm(bis)
    normal = np.cross(p[h[0]] - p[o[0]], p[h[1]] - p[o[0]])
    normal /= np.linalg.norm(normal)
    problems = []
    for i in v:
        d = p[i] - p[o[0]]
        if len(v) == 1:  # TIP4P-like M site
            off = np.linalg.norm(d - np.dot(d, bis) * bis)
            if off > tol or np.dot(d, bis) <= 0:
                problems.append(
                    f"M site {p[i].round(4).tolist()} is not on the H-O-H bisector towards H "
                    f"(expected {(p[o[0]] + np.linalg.norm(d) * bis).round(4).tolist()})"
                )
        else:  # TIP5P-like lone pairs
            in_plane = abs(np.dot(d, np.cross(bis, normal)))
            if in_plane > tol or np.dot(d, bis) >= 0:
                problems.append(
                    f"lone pair {p[i].round(4).tolist()} is not opposite to H / perpendicular to H-O-H"
                )
    return problems


def fix_water_m_site(atoms: Atoms) -> Atoms:
    """Return a copy with the TIP4P M site moved onto the H-O-H bisector (same O-M distance)."""
    a = atoms.copy()
    z = a.numbers
    o, h, v = np.flatnonzero(z == 8)[0], np.flatnonzero(z == 1), np.flatnonzero(z == 0)
    if len(v) != 1:
        return a
    p = a.positions
    bis = (p[h[0]] - p[o]) + (p[h[1]] - p[o])
    bis /= np.linalg.norm(bis)
    p[v[0]] = p[o] + np.linalg.norm(p[v[0]] - p[o]) * bis
    a.positions = p
    return a
