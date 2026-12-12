import json

import numpy as np
import pytest

from flames import charges
from flames.charges import ChargeError
from flames.cli import build_parser, gctmmc_main, merge_main, str2bool

from .conftest import make_toy_framework


def write_p1_cif(atoms, path, charges=True):
    """Minimal P1 CIF with (optionally) _atom_site_charge."""
    a, b, c, al, be, ga = atoms.cell.cellpar()
    lines = [
        "data_toy",
        f"_cell_length_a {a:.6f}",
        f"_cell_length_b {b:.6f}",
        f"_cell_length_c {c:.6f}",
        f"_cell_angle_alpha {al:.4f}",
        f"_cell_angle_beta {be:.4f}",
        f"_cell_angle_gamma {ga:.4f}",
        "_symmetry_space_group_name_H-M 'P 1'",
        "loop_",
        "_symmetry_equiv_pos_as_xyz",
        "'x, y, z'",
        "loop_",
        "_atom_site_type_symbol",
        "_atom_site_label",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
    ] + (["_atom_site_charge"] if charges else [])
    for i, (s, f, q) in enumerate(
        zip(atoms.get_chemical_symbols(), atoms.get_scaled_positions(), atoms.get_initial_charges())
    ):
        lines.append(
            f"{s} {s}{i + 1} {f[0]:.6f} {f[1]:.6f} {f[2]:.6f}" + (f" {q:.4f}" if charges else "")
        )
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def cif(tmp_path):
    def _cif(charged=True):
        p = tmp_path / ("toy.cif" if charged else "toy_nocharge.cif")
        write_p1_cif(make_toy_framework(charged=charged), p, charges=charged)
        return str(p)

    return _cif


BASE = [
    "--adsorbate",
    "CO2",
    "--pressure",
    "2e6",
    "--temperature",
    "300",
    "--model",
    "classical",
    "--device",
    "cpu",
    "--cutoff",
    "7.9",
    "--cbmc-k1",
    "20",
    "--cbmc-k2",
    "4",
    "--save-every",
    "100",
    "--numba-threads",
    "1",
]


@pytest.mark.parametrize(
    "value,expected", [("True", True), ("yes", True), ("0", False), ("false", False)]
)
def test_str2bool(value, expected):
    assert str2bool(value) is expected


def test_approve_flag_forms():
    p = build_parser()
    base = [
        "--framework",
        "x.cif",
        "--adsorbate",
        "CO2",
        "--pressure",
        "1",
        "--model",
        "classical",
        "--n-max",
        "2",
        "--out",
        "o",
    ]
    assert p.parse_args(base).approve_zero_charge_cbmc is False
    assert p.parse_args(base + ["--approve-zero-charge-cbmc"]).approve_zero_charge_cbmc is True
    assert p.parse_args(base + ["--approve-zero-charge-cbmc=True"]).approve_zero_charge_cbmc is True


def test_windows_and_merge(cif, tmp_path, capsys):
    # LJ-only toy (the charged one binds CO2 so strongly that short windows stay at their top)
    fw = cif(charged=False)
    for lo, hi, seed in ((0, 3, 1), (2, 5, 2)):
        rc = gctmmc_main(
            [
                "--framework",
                fw,
                *BASE,
                "--approve-zero-charge-cbmc",
                "--n-min",
                str(lo),
                "--n-max",
                str(hi),
                "--steps",
                "600",
                "--wl-lnf-initial",
                "0",
                "--eq-drive",
                "200",
                "--seed",
                str(seed),
                "--out",
                str(tmp_path / f"w{lo}"),
                "--pressures",
                "1e5",
                "2e6",
            ]
        )
        assert rc == 0
        res = json.loads((tmp_path / f"w{lo}" / "gctmmc_results.json").read_text())
        assert res["phase"] == "TMMC" and res["window"] == [lo, hi]
    out = tmp_path / "merged.json"
    assert (
        merge_main(
            [str(tmp_path / "w0"), str(tmp_path / "w2"), "--pressures", "2e6", "--out", str(out)]
        )
        == 0
    )
    merged = json.loads(out.read_text())
    assert merged["n_min"] == 0 and merged["n_max"] == 5
    assert (
        sum(x is not None for x in merged["ln_pi"]) >= 4
    )  # short runs: the top may not be reached
    assert "windows" in capsys.readouterr().out


def test_mixture_unbiased(cif, tmp_path):
    rc = gctmmc_main(
        [
            "--framework",
            cif(),
            *BASE,
            "--co-adsorbate",
            "TIP4P:3000:H2O",
            "--unbiased",
            "--n-max",
            "20",
            "--steps",
            "300",
            "--out",
            str(tmp_path / "mix"),
        ]
    )
    assert rc == 0
    res = json.loads((tmp_path / "mix" / "gctmmc_results.json").read_text())
    assert res["tmmc_species"] == "CO2" and "H2O" in res["other_species_fugacity_Pa"]


def test_zero_charge_cif(cif, tmp_path, monkeypatch):
    monkeypatch.setattr(charges, "pacman_available", lambda: False)
    args = ["--framework", cif(charged=False), *BASE, "--n-max", "3", "--steps", "50"]
    with pytest.raises(ChargeError):
        gctmmc_main(args + ["--out", str(tmp_path / "a")])
    assert (
        gctmmc_main(args + ["--out", str(tmp_path / "b"), "--approve-zero-charge-cbmc=True"]) == 0
    )


def test_framework_charges_file(cif, tmp_path, monkeypatch):
    monkeypatch.setattr(charges, "pacman_available", lambda: False)
    q = make_toy_framework().get_initial_charges()
    np.save(tmp_path / "q.npy", q)
    assert (
        gctmmc_main(
            [
                "--framework",
                cif(charged=False),
                *BASE,
                "--framework-charges",
                str(tmp_path / "q.npy"),
                "--n-max",
                "3",
                "--steps",
                "50",
                "--out",
                str(tmp_path / "c"),
            ]
        )
        == 0
    )


def test_model_lookup_in_model_dir(tmp_path, monkeypatch):
    from flames.cli import resolve_model_path

    (tmp_path / "uMOF-MH.model").write_text("x")
    (tmp_path / "uma-s-1p2.pt").write_text("x")
    monkeypatch.setenv("FLAMES_MODEL_DIR", str(tmp_path))
    assert resolve_model_path("uMOF-MH") == str(tmp_path / "uMOF-MH.model")
    assert resolve_model_path("uMOF-MH.model") == str(tmp_path / "uMOF-MH.model")
    assert resolve_model_path("uma-s-1p2") == str(tmp_path / "uma-s-1p2.pt")
    with pytest.raises(SystemExit, match="FLAMES_MODEL_DIR"):
        resolve_model_path("missing")


@pytest.mark.slow
@pytest.mark.parametrize("name,module", [("uMOF-MH", "mace"), ("uma-s-1p2", "fairchem.core")])
def test_cli_runs_with_mlff(name, module, tmp_path):
    """flames-gctmmc with an MLFF found by name in $FLAMES_MODEL_DIR (CPU, a few CBMC steps)."""
    import os

    pytest.importorskip(module)
    if not os.environ.get("FLAMES_MODEL_DIR"):
        pytest.skip("FLAMES_MODEL_DIR not set")
    from flames.cli import resolve_model_path

    try:
        resolve_model_path(name)
    except SystemExit:
        pytest.skip(f"{name} not in FLAMES_MODEL_DIR")
    cif = os.path.join(os.path.dirname(__file__), "mofs", "MgMOF-74.cif")
    args = [
        "--framework",
        cif,
        "--adsorbate",
        "CO2",
        "--pressure",
        "40",
        "--temperature",
        "298",
        "--model",
        name,
        "--device",
        "cpu",
        "--n-max",
        "2",
        "--steps",
        "3",
        "--cbmc-k1",
        "20",
        "--cbmc-k2",
        "4",
        "--out",
        str(tmp_path / "run"),
        "--numba-threads",
        "1",
    ]
    if name.startswith("uMOF"):
        args += ["--mace-head", "r2scan+d4", "--dtype", "float64"]
    assert gctmmc_main(args) == 0
    assert os.path.isfile(tmp_path / "run" / "gctmmc_results.json")
