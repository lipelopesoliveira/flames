"""
Force fields and molecules in the RASPA2 format.

The package ships the `ForceFields <https://github.com/lipelopesoliveira/ForceFields>`_ collection
in ``flames/data/ForceFields``: the UFF and DREIDING framework parameters (plus TraPPE-like
parameters of common guests) and rigid molecule definitions (CO2, N2, H2O, TIP4P, TIP5P, ...).

* :func:`load_force_field` -- ``"UFF"`` (default), ``"DREIDING"``, a RASPA force-field directory
  (``force_field_mixing_rules.def`` [+ ``pseudo_atoms.def``, ``force_field.def``]), a
  ``force_field_mixing_rules.def`` file, or a JSON file ``{label: {"sigma": A, "epsilon": K}}``.
* :func:`load_molecule` -- a molecule of the library by name (``"CO2"``, ``"TIP4P"``) or a
  user ``.def`` file, with labels, charges and masses from the pseudo atoms of the force field.

A :class:`ForceField` is a read-only mapping ``label -> {"sigma": A, "epsilon": K}`` that resolves
RASPA wildcards (``"C_"`` matches ``C`` and numbered labels ``C1``, ``C12``; later definitions
override earlier ones, as in RASPA). The match is stricter than in RASPA on purpose: ``"C_"`` does
not match ``Cl``, ``Co`` or ``C_xyz``, so a guest type such as ``O_co2_Z`` that the force field
does not define is an error rather than silently getting the parameters of framework O. Unknown labels and unsupported interaction types
raise :class:`ForceFieldError` instead of silently using wrong parameters.
"""

from __future__ import annotations

import json
import os
import re
import warnings
from collections.abc import Iterable, Mapping

from ase import Atoms

DATA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "ForceFields", "ForceFields"
)
MOLECULE_DIR = os.path.join(DATA_DIR, "MoleculeDefinitions")
DEFAULT_FORCE_FIELD = "UFF"


class ForceFieldError(KeyError):
    """A label is missing from the force field or uses an unsupported interaction."""

    def __str__(self) -> str:  # KeyError would print the message with quotes
        return str(self.args[0]) if self.args else ""


def available_force_fields() -> list[str]:
    """Names of the force fields shipped with flames."""
    return sorted(
        d
        for d in os.listdir(DATA_DIR)
        if os.path.isfile(os.path.join(DATA_DIR, d, "force_field_mixing_rules.def"))
    )


def available_molecules() -> list[str]:
    """Names of the molecule definitions shipped with flames (file names without ``.def``)."""
    return sorted(f[:-4] for f in os.listdir(MOLECULE_DIR) if f.endswith(".def"))


def _data_lines(path: str) -> list[str]:
    """Non-empty lines without ``//`` comments and without ``#`` comment lines."""
    out = []
    with open(path) as f:
        for ln in f:
            ln = ln.split("//")[0].strip()
            if ln and not ln.startswith("#"):
                out.append(ln)
    return out


class ForceField(Mapping):
    """
    Lennard-Jones parameters ``{label: {"sigma": A, "epsilon": K}}`` with RASPA wildcard matching.

    Parameters
    ----------
    rules : list of (pattern, interaction, epsilon_K, sigma_A)
        In file order; a pattern ending with ``_`` is a wildcard for the prefix followed by
        nothing or digits; later entries win.
    name : str
        Name used in messages.
    mixing_rule, shifted, tail_corrections :
        As given in ``force_field_mixing_rules.def`` (only Lorentz-Berthelot is supported).
    pseudo_atoms_path : str or None
        ``pseudo_atoms.def`` of the force field (charges / masses of the guest pseudo atoms).
    """

    SUPPORTED = ("lennard-jones", "none")

    def __init__(
        self,
        rules,
        name="custom",
        mixing_rule="Lorentz-Berthelot",
        shifted=True,
        tail_corrections=False,
        pseudo_atoms_path=None,
    ):
        if mixing_rule.lower() != "lorentz-berthelot":
            raise ForceFieldError(
                f"force field {name}: mixing rule {mixing_rule!r} is not supported "
                "(only Lorentz-Berthelot)"
            )
        self.rules = [(p, i.lower(), float(e), float(s)) for p, i, e, s in rules]
        self.name = name
        self.mixing_rule = mixing_rule
        self.shifted = bool(shifted)
        self.tail_corrections = bool(tail_corrections)
        self.pseudo_atoms_path = pseudo_atoms_path
        self._cache: dict = {}

    # ----------------------------------------------------------- construction
    @classmethod
    def from_raspa(cls, path: str, name: str | None = None) -> ForceField:
        """Read a RASPA force field directory or ``force_field_mixing_rules.def`` file."""
        directory = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
        mixing = os.path.join(path, "force_field_mixing_rules.def") if os.path.isdir(path) else path
        if not os.path.isfile(mixing):
            raise FileNotFoundError(f"no force_field_mixing_rules.def in {path}")
        lines = _data_lines(mixing)
        shifted = lines[0].split()[0].lower()
        if shifted not in ("shifted", "truncated"):
            raise ForceFieldError(f"{mixing}: expected 'shifted' or 'truncated', got {lines[0]!r}")
        tail = lines[1].split()[0].lower() == "yes"
        n = int(lines[2].split()[0])
        rules = []
        for ln in lines[3 : 3 + n]:
            cols = ln.split()
            interaction = cols[1]
            if interaction.lower() == "none":
                rules.append((cols[0], "none", 0.0, 0.0))
            else:
                rules.append((cols[0], interaction, float(cols[2]), float(cols[3])))
        mixing_rule = lines[3 + n].split()[0] if len(lines) > 3 + n else "Lorentz-Berthelot"

        overrides = os.path.join(directory, "force_field.def")
        if os.path.isfile(overrides):
            counts = [
                int(x.split()[0])
                for x in _data_lines(overrides)
                if re.match(r"^-?\d+$", x.split()[0])
            ]
            if any(counts):
                raise ForceFieldError(
                    f"{overrides}: explicit interactions / overrides are not supported; merge them "
                    "into force_field_mixing_rules.def"
                )
        pseudo = os.path.join(directory, "pseudo_atoms.def")
        return cls(
            rules,
            name=name or os.path.basename(os.path.normpath(directory)),
            mixing_rule=mixing_rule,
            shifted=shifted == "shifted",
            tail_corrections=tail,
            pseudo_atoms_path=pseudo if os.path.isfile(pseudo) else None,
        )

    @classmethod
    def from_json(cls, path: str) -> ForceField:
        """``{label: {"sigma": A, "epsilon": K}}`` (exact labels, no wildcards)."""
        with open(path) as f:
            d = json.load(f)
        return cls(
            [(k, "lennard-jones", v["epsilon"], v["sigma"]) for k, v in d.items()],
            name=os.path.basename(path),
        )

    @classmethod
    def from_dict(cls, d: Mapping, name: str = "custom") -> ForceField:
        return cls(
            [(k, "lennard-jones", v["epsilon"], v["sigma"]) for k, v in d.items()], name=name
        )

    # ----------------------------------------------------------- lookup
    @staticmethod
    def _matches(pattern: str, label: str) -> bool:
        if pattern == label:
            return True
        if not pattern.endswith("_"):
            return False
        prefix = pattern[:-1]
        if not label.startswith(prefix):
            return False
        # only the element itself or a numbered label (C, C1, C12): not Cl, Co, C_ar, O_co2_Z
        rest = label[len(prefix) :]
        return rest == "" or rest.isdigit()

    def resolve(self, label: str) -> tuple[str, str, float, float] | None:
        """The rule that applies to ``label`` (the last matching one) or None."""
        if label not in self._cache:
            hit = None
            for rule in self.rules:
                if self._matches(rule[0], label):
                    hit = rule
            self._cache[label] = hit
        return self._cache[label]

    def __getitem__(self, label: str) -> dict:
        rule = self.resolve(str(label))
        if rule is None:
            raise ForceFieldError(f"atom type {label!r} is not defined in force field {self.name}")
        if rule[1] not in self.SUPPORTED:
            raise ForceFieldError(
                f"atom type {label!r}: interaction {rule[1]!r} of force field {self.name} "
                f"is not supported (only {', '.join(self.SUPPORTED)})"
            )
        return {"sigma": rule[3], "epsilon": rule[2]}

    def __contains__(self, label) -> bool:
        try:
            self[label]
            return True
        except ForceFieldError:
            return False

    def __iter__(self):
        return iter(dict.fromkeys(r[0] for r in self.rules))

    def __len__(self) -> int:
        return len({r[0] for r in self.rules})

    def check(self, labels: Iterable[str], what: str = "system") -> None:
        """Raise one :class:`ForceFieldError` listing every label of ``labels`` without parameters."""
        bad = []
        for lab in dict.fromkeys(str(x) for x in labels):
            try:
                self[lab]
            except ForceFieldError as err:
                bad.append(str(err))
        if bad:
            raise ForceFieldError(
                f"{what}: " + "; ".join(bad) + ". Use another force field, give your own "
                "(RASPA force_field_mixing_rules.def or JSON) or set atoms.arrays['labels']."
            )

    def __repr__(self) -> str:
        return (
            f"ForceField({self.name!r}, {len(self.rules)} rules, {self.mixing_rule}, "
            f"{'shifted' if self.shifted else 'truncated'})"
        )


def load_force_field(spec=DEFAULT_FORCE_FIELD) -> ForceField:
    """
    ``spec``: a :class:`ForceField`; a dict ``{label: {"sigma", "epsilon"}}``; the name of a
    bundled force field (``"UFF"``, ``"DREIDING"``, case-insensitive); a RASPA force-field
    directory or ``force_field_mixing_rules.def``; or a JSON file.
    """
    if isinstance(spec, ForceField):
        return spec
    if isinstance(spec, Mapping):
        return ForceField.from_dict(spec)
    spec = str(spec)
    if os.path.exists(spec):
        return ForceField.from_json(spec) if spec.endswith(".json") else ForceField.from_raspa(spec)
    names = {n.lower(): n for n in available_force_fields()}
    if spec.lower() in names:
        return ForceField.from_raspa(os.path.join(DATA_DIR, names[spec.lower()]))
    raise FileNotFoundError(
        f"force field {spec!r}: not a file/directory and not one of {sorted(names.values())}"
    )


def molecule_path(name: str) -> str:
    """Path of a bundled molecule definition (case-insensitive name, with or without ``.def``)."""
    base = name[:-4] if name.lower().endswith(".def") else name
    for f in os.listdir(MOLECULE_DIR):
        if f.lower() == base.lower() + ".def":
            return os.path.join(MOLECULE_DIR, f)
    raise FileNotFoundError(
        f"molecule {name!r} is not bundled; available: {', '.join(available_molecules())}"
    )


def load_molecule(
    name: str,
    force_field=DEFAULT_FORCE_FIELD,
    pseudo_atoms: str | None = None,
    check_lj: bool = True,
) -> tuple[Atoms, dict]:
    """
    Load a rigid molecule: ``(atoms, eos)``.

    ``name`` is a bundled molecule (``"CO2"``, ``"TIP4P"``, see :func:`available_molecules`) or the
    path of a RASPA ``.def`` file. Labels, charges and masses come from ``pseudo_atoms`` (a RASPA
    ``pseudo_atoms.def``; default: the one of the force field, for the bundled ones the
    ``pseudo_atoms.def`` of UFF/DREIDING that lists the guest pseudo atoms). Massless charge sites
    become dummy atoms ``X``. With ``check_lj`` every label must have LJ parameters (or ``none``)
    in ``force_field``, otherwise :class:`ForceFieldError` is raised.
    """
    from flames.raspa_io import check_water_geometry, read_raspa_molecule

    ff = load_force_field(force_field)
    path = name if os.path.isfile(name) else molecule_path(name)
    pseudo = pseudo_atoms or ff.pseudo_atoms_path
    if pseudo is None:
        pseudo = os.path.join(DATA_DIR, DEFAULT_FORCE_FIELD, "pseudo_atoms.def")
    atoms, eos = read_raspa_molecule(path, pseudo)
    if check_lj:
        ff.check(atoms.arrays["labels"], what=f"molecule {os.path.basename(path)}")
    problems = check_water_geometry(atoms)
    if problems:
        warnings.warn(f"{path}: " + "; ".join(problems) + " (see flames.raspa_io.fix_water_m_site)")
    return atoms, eos
