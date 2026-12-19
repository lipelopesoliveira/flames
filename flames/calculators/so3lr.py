"""
SO3LR (https://github.com/general-molecular-simulations/so3lr) as an ASE calculator for flames.

:func:`so3lr_calculator` builds SO3LR's own ASE calculator (``AseCalculatorSparse``) with four
changes that matter for Monte Carlo and for small periodic cells:

1. **Matrix products in full float32** (``jax_default_matmul_precision="highest"``). On GPUs
   with TF32 (Ampere and later) JAX otherwise runs them in TF32, and the energy of the *same*
   configuration then changes from call to call by ~10 meV (mixed precision) or ~25 meV
   (float32) for a 112-atom MOF. In GCMC that is random noise of ~0.4 kT in every acceptance
   test. SO3LR's own MD engine also uses "highest"; the cost here is within a few percent.
2. **Stable shapes.** JAX compiles once per array shape. SO3LR sizes the pair lists from the
   current number of pairs and keeps that size only while the number of atoms is unchanged, so
   in GCMC (N changes at every accepted insertion / deletion) the number of compilations grows
   with the run. Here capacities are kept per N and only grow, in steps of ``capacity_step``.
3. **Energy-only evaluation.** GCMC moves need the energy, not the forces; asking only for the
   energy skips the backward pass.
4. **Faster neighbour search**: the explicit periodic images (exact for any cell shape and size)
   come from vesin instead of matscipy, 2.5-4x faster.

Optional: a persistent XLA compilation cache (``cache_dir``) shared by restarts and TMMC
windows, and :func:`warmup` to compile the shapes of a range of loadings before a run.

Periodic systems use P3M electrostatics by default, as SO3LR's command line does; SO3LR's own ASE
calculators truncate the Coulomb sum at ``lr_cutoff`` unless told otherwise.

The default ``precision="mixed"`` (float32 network, float64 positions and energy sum) needs
``jax_enable_x64``, which this module switches on: GCMC energy differences of ~0.1 eV between
totals of ~10^3 eV are not resolved by a float32 sum.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from typing import Any

import numpy as np

MODELS = ("so3lr-tauri-s", "so3lr-tauri-m", "so3lr-tauri-l", "so3lr")


# Geometry optimisations up to this size use the CPU pair list (see optimization_pair_list)
OPT_HOST_MAX_ATOMS = 400


@contextmanager
def optimization_pair_list(calculator: Any, n_atoms: int):
    """
    Use the CPU pair list of a SO3LR calculator during a short geometry optimisation.

    An optimisation takes tens of steps, so compiling (or loading from the cache) the larger
    device kernel costs more than it saves in small cells: for 112 atoms the CPU list is faster
    both with a cold and a warm compilation cache; for 448 atoms with a warm cache it is not.
    Does nothing above ``OPT_HOST_MAX_ATOMS`` atoms and for other calculators. Wrappers with the
    calculator in ``inner`` (StripVirtualSites) are looked through.
    """
    calc = calculator
    while not hasattr(calc, "device_neighbors") and hasattr(calc, "inner"):
        calc = calc.inner
    if not hasattr(calc, "device_neighbors") or n_atoms > OPT_HOST_MAX_ATOMS:
        yield
        return
    before = calc.device_neighbors
    calc.device_neighbors = False
    try:
        yield
    finally:
        calc.device_neighbors = before


def _round_up(n: int, step: int) -> int:
    return max(step, int(np.ceil(n / step)) * step)


class StableCapacities:
    """Pair-list capacities per number of atoms, grown in steps and never shrunk."""

    def __init__(self, step: int):
        self.step = int(step)
        self.caps: dict[int, tuple[int, int]] = {}
        self.counts: dict[int, tuple[int, int]] = {}  # largest pair counts seen per N
        self.grown = 0

    def guess(self, n_atoms: int) -> tuple[int, int]:
        """Capacities for an N not seen yet, scaled from the closest N seen (pairs ~ N^2)."""
        if not self.counts:
            return self(n_atoms, self.step, 4 * self.step)
        k = min(self.counts, key=lambda m: abs(m - n_atoms))
        f = (n_atoms / k) ** 2
        n_sr, n_lr = self.counts[k]
        return self(n_atoms, int(n_sr * f * 1.05), int(n_lr * f * 1.05))

    def seen(self, n_atoms: int, n_sr: int, n_lr: int) -> None:
        old = self.counts.get(n_atoms, (0, 0))
        self.counts[n_atoms] = (max(old[0], n_sr), max(old[1], n_lr))

    def __call__(self, n_atoms: int, n_sr: int, n_lr: int) -> tuple[int, int]:
        old = self.caps.get(n_atoms, (0, 0))
        new = (
            old[0] if 0 < old[0] >= n_sr else _round_up(int(n_sr * 1.1), self.step),
            old[1] if 0 < old[1] >= n_lr else _round_up(int(n_lr * 1.1), self.step),
        )
        if new != old:
            self.caps[n_atoms] = new
            self.grown += 1
        return new


def _pair_search():
    try:
        from vesin import ase_neighbor_list

        return ase_neighbor_list
    except ImportError:  # pragma: no cover
        from so3lr.mlff.calculators.exact_neighbors import _neighbour_list

        return _neighbour_list


def enable_compilation_cache(cache_dir: str) -> None:
    """Persistent XLA cache: compiled kernels are reused across processes and runs."""
    import jax

    cache_dir = os.path.expanduser(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", cache_dir)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)


def _calculator_class():
    """Subclass of SO3LR's AseCalculatorSparse (defined lazily: importing so3lr imports JAX)."""
    import jax
    from glp.calculators.utils import get_strain, strain_system
    from so3lr.mlff.calculators import exact_neighbors as en
    from so3lr.mlff.calculators.ase_calculator import (
        AseCalculatorSparse,
        _system_to_graph,
        matrix_to_voigt,
    )

    search = _pair_search()

    class So3lrFlamesCalculator(AseCalculatorSparse):
        """SO3LR ASE calculator with stable shapes, energy-only path and vesin neighbours."""

        def __init__(self, potential, *args, **kwargs):
            super().__init__(potential, *args, **kwargs)
            self.capacities = StableCapacities(4096)
            self.n_energy_only = 0
            self.n_full = 0
            has_aux = bool(kwargs.get("has_aux", False))

            @jax.jit
            def energy_fn(system, neighbors):
                out = potential(_system_to_graph(system, neighbors), has_aux=has_aux)
                e = out[0] if has_aux else out
                return {"energy": e.astype(system.R.dtype).sum()}

            self._energy_fn = energy_fn
            self._full_fn: Any = self.calculate_fn  # type: ignore[has-type]
            self.device_neighbors = True
            self._template: Any = None
            self._shift_key: Any = None
            self._k_grid: Any = None
            lr_cut = self._long_range_cutoff()
            self._fused: Any = (
                type(self).make_fused(potential, float(self.cutoff), float(lr_cut), has_aux)
                if lr_cut is not None
                else None
            )

        def _use_exact(self, atoms):  # explicit images for every periodic cell
            return True

        def _exact_neighbors(self, atoms):
            n = len(atoms)
            lr_cut = self._long_range_cutoff()
            i, j, S, d = search("ijSd", atoms, float(max(self.cutoff, lr_cut or 0.0)))
            i, j, S = i.astype(np.int32), j.astype(np.int32), np.asarray(S, dtype=np.int32)
            sr = d < self.cutoff
            lr = (i, j, S) if lr_cut is not None else (i[sr], j[sr], S[sr])
            self.capacities.seen(n, int(sr.sum()), len(lr[0]))
            cap, cap_lr = self.capacities(n, int(sr.sum()), len(lr[0]))
            nb = en.ExactNeighbors(
                *en._padded(i[sr], j[sr], S[sr], cap, n), *en._padded(*lr, cap_lr, n)
            )
            return jax.device_put(nb)

        # ------------------------------------------------------------ host path
        def _host_calculate(self, atoms, properties, system_changes, energy_only):
            """SO3LR's own path (vesin pairs on the CPU); also records the System template."""
            captured = {}
            fn = self._energy_fn if energy_only else self._full_fn

            def capture(system, neighbors):
                captured["system"] = system
                return fn(system, neighbors)

            self.calculate_fn = capture
            try:
                super().calculate(atoms, properties, system_changes)
            finally:
                self.calculate_fn = self._full_fn
            return captured.get("system")

        # ---------------------------------------------------------- device path
        def _template_key(self, atoms):
            return (
                tuple(atoms.numbers),
                tuple(bool(x) for x in atoms.pbc),
                atoms.info.get("charge"),
                atoms.info.get("multiplicity"),
                atoms.info.get("spin"),
            )

        def _device_ok(self, atoms):
            return (
                self.device_neighbors
                and "k_grid" not in atoms.info
                and bool(np.all(atoms.pbc))
                and self._long_range_cutoff() is not None
            )

        def _make_template(self, atoms):
            """The glp System of ``atoms`` as SO3LR's calculate builds it (charge, spin, head)."""
            import jax.numpy as jnp
            from glp import atoms_to_system
            from so3lr.mlff.nn.observable.dispersion_ref_data import (
                check_atomic_numbers_supported,
            )
            from so3lr.structure_info import recorded_charge_and_unpaired

            check_atomic_numbers_supported(
                atoms.get_atomic_numbers(),
                self.supported_atomic_numbers,
                context=type(self).__name__,
            )
            charge, unpaired = recorded_charge_and_unpaired(atoms)
            plain = atoms.copy()
            plain.calc = None
            if "charge" in plain.info and charge is None:
                plain.info.pop("charge", None)
            system = atoms_to_system(plain, dtype=self.dtype)
            system = system._replace(
                total_charge=jnp.array(
                    [0.0 if charge is None else float(charge)], dtype=self.dtype
                ),
                num_unpaired_electrons=jnp.array(
                    [0.0 if unpaired is None else float(unpaired)], dtype=self.dtype
                ),
            )
            if getattr(system, "theory_mask", None) is not None:
                k = system.theory_mask.shape[-1]
                system = system._replace(
                    theory_mask=jnp.eye(k, dtype=self.dtype)[self.head_index].reshape(1, -1)
                )
            return system

        def _shifts(self, cell):
            """Integer lattice shifts that can hold a pair within the cutoff (wrapped atoms)."""
            rc = float(max(self.cutoff, self._long_range_cutoff() or 0.0))
            cell = np.asarray(cell, float)
            vol = abs(np.linalg.det(cell))
            heights = [
                vol / np.linalg.norm(np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3]))
                for k in range(3)
            ]
            ks = [int(np.floor(rc / h)) + 1 for h in heights]
            grid = (
                np.mgrid[-ks[0] : ks[0] + 1, -ks[1] : ks[1] + 1, -ks[2] : ks[2] + 1]
                .reshape(3, -1)
                .T
            )
            return grid.astype(np.int32)

        def _k_shape(self, cell):
            """Shape of jaxpme's k-grid for this cell (its own helpers run uncompiled JAX ops)."""
            n = np.ceil(np.linalg.norm(cell, axis=1).astype(self.dtype) / self.kspace_spacing)
            if self.kspace_electrostatics != "ewald":  # mesh: next power of two
                n = 2 ** np.ceil(np.log2(2 * n + 1))
            return tuple(int(k) for k in n)

        def calculate(self, atoms=None, properties=("energy",), system_changes=None):
            from ase.calculators.calculator import Calculator, all_changes

            system_changes = all_changes if system_changes is None else system_changes
            energy_only = set(properties) <= {"energy", "free_energy"}
            if energy_only:
                self.n_energy_only += 1
            else:
                self.n_full += 1
            atoms = atoms if atoms is not None else self.atoms
            if not self._device_ok(atoms):
                self._host_calculate(atoms, properties, system_changes, energy_only)
                return
            key = self._template_key(atoms)
            if self._template is None or self._template[0] != key:
                self._template = (key, self._make_template(atoms))
            Calculator.calculate(self, atoms, properties, system_changes)
            # with calculate_stress the forces always come with the stress, as in SO3LR itself:
            # callers that ask for the two separately (NPT drivers) then cost one evaluation
            stress = not energy_only and (self.calculate_stress or "stress" in properties)
            mode = "energy" if energy_only else ("stress" if stress else "forces")
            self._device_calculate(atoms, mode)

        def _device_calculate(self, atoms, mode):
            import jax.numpy as jnp

            cell = np.array(atoms.get_cell())
            shifts = self._shifts(cell)
            if (
                self._shift_key is None
                or self._shift_key[0] != shifts.shape
                or not np.array_equal(self._shift_key[1], shifts)
            ):
                self._shift_key = (shifts.shape, shifts, jax.device_put(shifts))
            system = self._template[1]._replace(
                R=jnp.asarray(atoms.positions, dtype=self.dtype),
                cell=jnp.asarray(cell.T, dtype=self.dtype),
            )
            if self.kspace_electrostatics is not None:
                shape = self._k_shape(cell)
                if self._k_grid is None or self._k_grid[0].shape != shape:
                    self._k_grid = (
                        jnp.ones(shape),  # only its shape is used
                        jnp.array([self.kspace_smearing], dtype=self.dtype),
                    )
                system = system._replace(k_grid=self._k_grid[0], k_smearing=self._k_grid[1])
            n = len(atoms)
            cap_sr, cap_lr = self.capacities.caps.get(n, (0, 0))
            if cap_sr == 0:
                cap_sr, cap_lr = self.capacities.guess(n)
            while True:
                out = self._fused(system, self._shift_key[2], cap_sr, cap_lr, mode)
                n_sr, n_lr = int(out["n_sr"]), int(out["n_lr"])
                self.capacities.seen(n, n_sr, n_lr)
                if n_sr <= cap_sr and n_lr <= cap_lr:
                    break
                cap_sr, cap_lr = self.capacities(n, n_sr, n_lr)  # grow and redo (one compilation)
            self.results = {"energy": float(out["energy"]), "free_energy": float(out["energy"])}
            for key in ("forces", "stress"):
                if key in out:
                    self.results[key] = np.asarray(out[key], dtype=self.dtype)

    def make_fused(potential, cutoff, lr_cutoff, has_aux):
        """One jitted function: pair list on the device (all images, compacted to a fixed
        capacity), the model energy and, for mode "forces" / "stress", its derivatives."""
        from functools import partial

        import jax.numpy as jnp

        @partial(jax.jit, static_argnames=("cap_sr", "cap_lr", "mode"))
        def fused(system, shifts, cap_sr, cap_lr, mode):
            R, cols = system.R, system.cell
            rows = cols.T
            n = R.shape[0]
            frac = R @ jnp.linalg.inv(rows)
            R_w = (
                R - jnp.floor(jax.lax.stop_gradient(frac)) @ rows
            )  # same pairs as for wrapped atoms
            svec = shifts.astype(R.dtype) @ rows
            d = (
                R_w[None, None, :, :] - R_w[None, :, None, :] + svec[:, None, None, :]
            )  # (s, i, j, 3)
            d2 = jax.lax.stop_gradient(jnp.sum(d * d, axis=-1))
            not_self = ~(
                jnp.all(shifts == 0, axis=1)[:, None, None] & jnp.eye(n, dtype=bool)[None, :, :]
            )
            lr_mask = (d2 < lr_cutoff**2) & not_self
            sr_mask = (d2 < cutoff**2) & not_self

            def compact(mask, cap):
                (flat,) = jnp.nonzero(mask.ravel(), size=cap, fill_value=-1)
                valid = flat >= 0
                s_idx, rem = jnp.divmod(jnp.where(valid, flat, 0), n * n)
                i_idx, j_idx = jnp.divmod(rem, n)
                pad = jnp.int32(n)
                i_idx = jnp.where(valid, i_idx, pad).astype(jnp.int32)
                j_idx = jnp.where(valid, j_idx, pad).astype(jnp.int32)
                S = jnp.where(valid[:, None], shifts[s_idx], 0).astype(jnp.int32)
                return i_idx, j_idx, S, mask.sum()

            ci, cj, S, n_sr = compact(sr_mask, cap_sr)
            ci_lr, cj_lr, S_lr, n_lr = compact(lr_mask, cap_lr)
            nb = en.ExactNeighbors(ci, cj, S, ci_lr, cj_lr, S_lr)

            # The positions enter the graph wrapped, and the strain acts on the wrapped positions:
            # straining R first would leave the lattice translation of atoms outside the cell
            # unstrained (right forces, wrong virial). R_w - R is constant, so the forces agree.
            shift_w = jax.lax.stop_gradient(R_w - R)

            def energy(Rx, strain=None):
                sys_w = system._replace(R=Rx + shift_w)
                if strain is not None:
                    sys_w = strain_system(sys_w, strain)
                out = potential(_system_to_graph(sys_w, nb), has_aux=has_aux)
                e = out[0] if has_aux else out
                return e.astype(Rx.dtype).sum()

            counts = {"n_sr": n_sr, "n_lr": n_lr}
            if mode == "energy":
                return {"energy": energy(R), **counts}
            if mode == "forces":
                e, g = jax.value_and_grad(energy)(R)
                return {"energy": e, "forces": -g, **counts}
            strain0 = get_strain(dtype=R.dtype)
            e, (g, gs) = jax.value_and_grad(energy, argnums=(0, 1))(R, strain0)
            stress = matrix_to_voigt(gs / jnp.abs(jnp.linalg.det(cols)))
            return {"energy": e, "forces": -g, "stress": stress, **counts}

        return fused

    So3lrFlamesCalculator.make_fused = staticmethod(make_fused)
    return So3lrFlamesCalculator


def so3lr_calculator(
    model: str = "so3lr-tauri-m",
    lr_cutoff: float = 12.0,
    precision: str = "mixed",
    calculate_stress: bool = False,
    kspace_electrostatics: str | None = "p3m",
    kspace_smearing: float | None = None,
    kspace_spacing: float | None = None,
    capacity_step: int = 4096,
    cache_dir: str | None = None,
    matmul_precision: str = "highest",
    **kwargs: Any,
):
    """
    ASE calculator of a SO3LR model for flames.

    Parameters
    ----------
    model : str
        ``so3lr-tauri-s`` / ``-m`` / ``-l``, ``so3lr`` (original model, H C N O F P S Cl only),
        or the path of a fine-tuned model.
    lr_cutoff : float
        Real-space cutoff of the long-range electrostatics and dispersion, A.
    precision : str
        ``mixed`` (default), ``float32`` or ``float64``.
    calculate_stress : bool
        Needed for NPT MD and cell optimisation.
    kspace_electrostatics, kspace_smearing, kspace_spacing :
        ``"p3m"`` (default, as in SO3LR's own CLI for periodic systems; smearing 2 A, spacing
        1.55 A), ``"pme"`` or ``"ewald"``; ignored for non-periodic systems. None truncates the
        Coulomb sum smoothly at ``lr_cutoff``: CO2 in KAUST-7 is then overbound by ~7 kJ/mol,
        and total energies are offset, so do not mix energies of the two settings.
        The stress of so3lr's P3M deviates from finite differences by a few 1e-5 eV/A^3 (tens of
        bar); use ``"pme"`` or ``"ewald"`` where that matters (NPT, cell optimisation).
    capacity_step : int
        Pair-list capacities are multiples of this (fewer compilations, more padded pairs).
    cache_dir : str or None
        Persistent XLA compilation cache directory.
    matmul_precision : str
        JAX matrix-product precision; keep ``"highest"`` for Monte Carlo (see the module docs).
    """
    import jax

    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", matmul_precision)
    if cache_dir:
        enable_compilation_cache(cache_dir)
    from so3lr.mlff.calculators.ase_calculator import calculator_precision
    from so3lr.model_registry import resolve_model

    if kspace_electrostatics is not None:
        kspace_smearing = 2.0 if kspace_smearing is None else kspace_smearing
        kspace_spacing = 1.55 if kspace_spacing is None else kspace_spacing
    spec = resolve_model(model)
    cls = _calculator_class()
    calc = cls.create_from_workdir(
        workdir=spec.dir,
        lr_cutoff=lr_cutoff,
        dispersion_energy_cutoff_lr_damping=kwargs.pop("dispersion_energy_cutoff_lr_damping", 2.0),
        from_file=spec.from_file,
        calculate_stress=calculate_stress,
        calculate_hessian=False,
        precision=calculator_precision(precision, None),
        head_index=spec.head_index,
        kspace_electrostatics=kspace_electrostatics,
        kspace_smearing=kspace_smearing,
        kspace_spacing=kspace_spacing,
        **kwargs,
    )
    calc.capacities = StableCapacities(capacity_step)
    return calc


def warmup(
    calc, framework, molecule, n_values, rng_seed: int = 0, min_distance: float = 2.0
) -> float:
    """
    Compile the shapes of the given loadings before a run: evaluates ``framework`` with ``n``
    copies of ``molecule`` at random non-overlapping positions for every ``n`` in ``n_values``
    (energy only and energy + forces). Returns the wall time, s.
    """
    from ase.geometry import get_distances
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(rng_seed)
    t0 = time.perf_counter()
    for n in sorted({int(x) for x in n_values}):
        system = framework.copy()
        placed = tries = 0
        while placed < n and tries < 20000:
            tries += 1
            mol = molecule.copy()
            mol.positions -= mol.get_center_of_mass()
            mol.positions = Rotation.random(random_state=int(rng.integers(1 << 31))).apply(
                mol.positions
            )
            mol.positions += rng.random(3) @ system.cell.array
            _, d = get_distances(mol.positions, system.positions, cell=system.cell, pbc=True)
            if d.min() > min_distance:
                system += mol
                placed += 1
        system.calc = calc
        system.get_potential_energy()
        calc.results = {}
        system.get_forces()
    return time.perf_counter() - t0
