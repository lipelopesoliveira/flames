from __future__ import annotations

import math

import numpy as np
from ase import units
from ase.calculators.calculator import Calculator, all_changes
from numba import get_num_threads, njit, prange
from vesin import NeighborList


@njit(fastmath=True, parallel=False, cache=True)
def _compute_lj_total_serial(
    i_idx, j_idx, distances, atom_types, A_table, B_table, shift_table, shifted
) -> float:
    r"""
    Evaluates the total Lennard-Jones energy serially using exact pair distances from Vesin.

    Computes the pairwise van der Waals sum over unique atom pairs within the cutoff:

    .. math::

        E_{\mathrm{LJ}} = \sum_{i < j} \left( \frac{A_{ij}}{r_{ij}^{12}} - \frac{B_{ij}}{r_{ij}^{6}} - U_{\mathrm{shift}, ij} \right)

    where :math:`A_{ij} = 4\epsilon_{ij}\sigma_{ij}^{12}`,
    :math:`B_{ij} = 4\epsilon_{ij}\sigma_{ij}^{6}`, and :math:`U_{\mathrm{shift}, ij}` is
    subtracted only when ``shifted`` is ``True``. Avoiding per-atom array writes enables
    tighter SIMD vectorization when only the total energy is requested.

    Parameters
    ----------
    i_idx : np.ndarray
        1D array of indices for the first atom in each unique pair.
    j_idx : np.ndarray
        1D array of indices for the second atom in each unique pair.
    distances : np.ndarray
        1D array of interatomic distances for each pair within the cutoff.
    atom_types : np.ndarray
        1D ``int32`` array mapping each atom index to its type index.
    A_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{12}` coefficients in eV.
    B_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{6}` coefficients in eV.
    shift_table : np.ndarray
        2D lookup table of potential energy shifts evaluated at the cutoff distance in eV.
    shifted : bool
        If ``True``, subtracts ``shift_table[t_i, t_j]`` from each pair interaction.

    Returns
    -------
    float
        Total Lennard-Jones potential energy in eV.
    """
    total_energy = 0.0

    if shifted:
        for k in range(len(i_idx)):
            r = distances[k]
            if r > 1e-8:
                t_i = atom_types[i_idx[k]]
                t_j = atom_types[j_idx[k]]
                inv_r2 = 1.0 / (r * r)
                inv_r6 = inv_r2 * inv_r2 * inv_r2
                total_energy += (
                    inv_r6 * (A_table[t_i, t_j] * inv_r6 - B_table[t_i, t_j])
                    - shift_table[t_i, t_j]
                )
    else:
        for k in range(len(i_idx)):
            r = distances[k]
            if r > 1e-8:
                t_i = atom_types[i_idx[k]]
                t_j = atom_types[j_idx[k]]
                inv_r2 = 1.0 / (r * r)
                inv_r6 = inv_r2 * inv_r2 * inv_r2
                total_energy += inv_r6 * (A_table[t_i, t_j] * inv_r6 - B_table[t_i, t_j])

    return total_energy


@njit(fastmath=True, parallel=True, cache=True)
def _compute_lj_total_parallel(
    i_idx, j_idx, distances, atom_types, A_table, B_table, shift_table, shifted
) -> float:
    r"""
    Evaluates the total Lennard-Jones energy in parallel using exact pair distances from Vesin.

    Computes the same total pairwise sum as :func:`_compute_lj_total_serial`, distributed
    across worker threads via ``prange`` when the pair count exceeds the parallelization
    threshold.

    Parameters
    ----------
    i_idx : np.ndarray
        1D array of indices for the first atom in each unique pair.
    j_idx : np.ndarray
        1D array of indices for the second atom in each unique pair.
    distances : np.ndarray
        1D array of interatomic distances for each pair within the cutoff.
    atom_types : np.ndarray
        1D ``int32`` array mapping each atom index to its type index.
    A_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{12}` coefficients in eV.
    B_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{6}` coefficients in eV.
    shift_table : np.ndarray
        2D lookup table of potential energy shifts evaluated at the cutoff distance in eV.
    shifted : bool
        If ``True``, subtracts ``shift_table[t_i, t_j]`` from each pair interaction.

    Returns
    -------
    float
        Total Lennard-Jones potential energy in eV.
    """
    total_energy = 0.0

    if shifted:
        for k in prange(len(i_idx)):
            r = distances[k]
            if r > 1e-8:
                t_i = atom_types[i_idx[k]]
                t_j = atom_types[j_idx[k]]
                inv_r2 = 1.0 / (r * r)
                inv_r6 = inv_r2 * inv_r2 * inv_r2
                total_energy += (
                    inv_r6 * (A_table[t_i, t_j] * inv_r6 - B_table[t_i, t_j])
                    - shift_table[t_i, t_j]
                )
    else:
        for k in prange(len(i_idx)):
            r = distances[k]
            if r > 1e-8:
                t_i = atom_types[i_idx[k]]
                t_j = atom_types[j_idx[k]]
                inv_r2 = 1.0 / (r * r)
                inv_r6 = inv_r2 * inv_r2 * inv_r2
                total_energy += inv_r6 * (A_table[t_i, t_j] * inv_r6 - B_table[t_i, t_j])

    return total_energy


@njit(fastmath=True, parallel=False, cache=True)
def _compute_lj_atomic_serial(
    i_idx, j_idx, distances, atom_types, A_table, B_table, shift_table, shifted
) -> tuple[float, np.ndarray]:
    r"""
    Evaluates total and per-atom Lennard-Jones energies serially.

    Because Vesin is configured with ``full_list=False``, each unique pair is visited once
    and its interaction energy is split equally between atoms :math:`i` and :math:`j`:

    .. math::

        E_i = \frac{1}{2} \sum_{j \ne i} U(r_{ij})

    Parameters
    ----------
    i_idx : np.ndarray
        1D array of indices for the first atom in each unique pair.
    j_idx : np.ndarray
        1D array of indices for the second atom in each unique pair.
    distances : np.ndarray
        1D array of interatomic distances for each pair within the cutoff.
    atom_types : np.ndarray
        1D ``int32`` array mapping each atom index to its type index.
    A_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{12}` coefficients in eV.
    B_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{6}` coefficients in eV.
    shift_table : np.ndarray
        2D lookup table of potential energy shifts evaluated at the cutoff distance in eV.
    shifted : bool
        If ``True``, subtracts ``shift_table[t_i, t_j]`` from each pair interaction.

    Returns
    -------
    tuple[float, np.ndarray]
        Total Lennard-Jones energy in eV and 1D array of per-atom energies in eV.
    """
    total_energy = 0.0
    energies = np.zeros(len(atom_types), dtype=np.float64)

    if shifted:
        for k in range(len(i_idx)):
            r = distances[k]
            if r > 1e-8:
                i = i_idx[k]
                j = j_idx[k]
                t_i = atom_types[i]
                t_j = atom_types[j]
                inv_r2 = 1.0 / (r * r)
                inv_r6 = inv_r2 * inv_r2 * inv_r2
                u = (
                    inv_r6 * (A_table[t_i, t_j] * inv_r6 - B_table[t_i, t_j])
                    - shift_table[t_i, t_j]
                )
                total_energy += u
                u_half = 0.5 * u
                energies[i] += u_half
                energies[j] += u_half
    else:
        for k in range(len(i_idx)):
            r = distances[k]
            if r > 1e-8:
                i = i_idx[k]
                j = j_idx[k]
                t_i = atom_types[i]
                t_j = atom_types[j]
                inv_r2 = 1.0 / (r * r)
                inv_r6 = inv_r2 * inv_r2 * inv_r2
                u = inv_r6 * (A_table[t_i, t_j] * inv_r6 - B_table[t_i, t_j])
                total_energy += u
                u_half = 0.5 * u
                energies[i] += u_half
                energies[j] += u_half

    return total_energy, energies


@njit(fastmath=True, parallel=True, cache=True)
def _compute_lj_atomic_parallel(
    i_idx,
    j_idx,
    distances,
    atom_types,
    A_table,
    B_table,
    shift_table,
    shifted,
    n_chunks,
) -> tuple[float, np.ndarray]:
    r"""
    Evaluates total and per-atom Lennard-Jones energies in parallel without data races.

    Partitions the pair list into ``n_chunks`` contiguous slices processed via ``prange``.
    Each chunk accumulates half-pair energies into its own row of ``local_energies``
    ``(n_chunks, n_atoms)``, avoiding both write races and runtime ``get_thread_id()``
    calls so Numba disk caching remains enabled.

    Parameters
    ----------
    i_idx : np.ndarray
        1D array of indices for the first atom in each unique pair.
    j_idx : np.ndarray
        1D array of indices for the second atom in each unique pair.
    distances : np.ndarray
        1D array of interatomic distances for each pair within the cutoff.
    atom_types : np.ndarray
        1D ``int32`` array mapping each atom index to its type index.
    A_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{12}` coefficients in eV.
    B_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{6}` coefficients in eV.
    shift_table : np.ndarray
        2D lookup table of potential energy shifts evaluated at the cutoff distance in eV.
    shifted : bool
        If ``True``, subtracts ``shift_table[t_i, t_j]`` from each pair interaction.
    n_chunks : int
        Number of parallel partitions (typically ``numba.get_num_threads()``).

    Returns
    -------
    tuple[float, np.ndarray]
        Total Lennard-Jones energy in eV and 1D array of per-atom energies in eV.
    """
    n_pairs = len(i_idx)
    n_atoms = len(atom_types)
    local_energies = np.zeros((n_chunks, n_atoms), dtype=np.float64)
    total_energy = 0.0

    for c in prange(n_chunks):
        start = (c * n_pairs) // n_chunks
        end = ((c + 1) * n_pairs) // n_chunks
        chunk_energy = 0.0

        if shifted:
            for k in range(start, end):
                r = distances[k]
                if r > 1e-8:
                    i = i_idx[k]
                    j = j_idx[k]
                    t_i = atom_types[i]
                    t_j = atom_types[j]
                    inv_r2 = 1.0 / (r * r)
                    inv_r6 = inv_r2 * inv_r2 * inv_r2
                    u = (
                        inv_r6 * (A_table[t_i, t_j] * inv_r6 - B_table[t_i, t_j])
                        - shift_table[t_i, t_j]
                    )
                    chunk_energy += u
                    u_half = 0.5 * u
                    local_energies[c, i] += u_half
                    local_energies[c, j] += u_half
        else:
            for k in range(start, end):
                r = distances[k]
                if r > 1e-8:
                    i = i_idx[k]
                    j = j_idx[k]
                    t_i = atom_types[i]
                    t_j = atom_types[j]
                    inv_r2 = 1.0 / (r * r)
                    inv_r6 = inv_r2 * inv_r2 * inv_r2
                    u = inv_r6 * (A_table[t_i, t_j] * inv_r6 - B_table[t_i, t_j])
                    chunk_energy += u
                    u_half = 0.5 * u
                    local_energies[c, i] += u_half
                    local_energies[c, j] += u_half

        total_energy += chunk_energy

    energies = np.zeros(n_atoms, dtype=np.float64)
    for c in range(n_chunks):
        for a in range(n_atoms):
            energies[a] += local_energies[c, a]

    return total_energy, energies


class LennardJones(Calculator):
    r"""
    Custom Lennard-Jones calculator for periodic systems, optimized with Vesin and Numba.

    Evaluates the pairwise van der Waals potential energy using a cached Vesin neighbor
    list and Numba kernels:

    .. math::

        E_{\mathrm{LJ}}(r) = 4 \epsilon \left[ \left( \frac{\sigma}{r} \right)^{12} - \left( \frac{\sigma}{r} \right)^{6} \right]

    where :math:`\epsilon` is the depth of the potential well, :math:`\sigma` is the
    zero-crossing distance, and :math:`r` is the interatomic distance. The calculator
    supports multiple particle types with Lorentz-Berthelot mixing rules, caches atomic
    type mappings between evaluations, and dispatches to race-free serial or parallel
    kernels based on pair count and requested properties.

    Parameters
    ----------
    lj_parameters : dict
        Dictionary mapping particle labels to dicts with ``'epsilon'`` (in Kelvin) and
        ``'sigma'`` (in Angstroms) keys in the form: {"label": {"epsilon": 1.0, "sigma": 1.0}}
    vdw_cutoff : float, optional
        Cutoff distance for van der Waals interactions in Angstroms.
        Default is ``12.0``.
    shifted : bool, optional
        If ``True``, shifts each pair potential so it vanishes continuously at
        ``vdw_cutoff``.
        Default is ``False``.
    parallel_pair_threshold : int, optional
        Minimum number of real-space pairs required before dispatching to the
        multi-threaded Numba kernels.
        Default is ``30000``.
    """

    def __init__(self, lj_parameters: dict, **kwargs) -> None:
        super().__init__(**kwargs)

        self.lj_params: dict = lj_parameters
        self.vdw_cutoff = float(self.parameters.get("vdw_cutoff", 12.0))  # type: ignore
        self.shifted = bool(self.parameters.get("shifted", False))  # type: ignore
        self.parallel_pair_threshold = int(
            self.parameters.get("parallel_pair_threshold", 30_000)  # type: ignore
        )
        self.implemented_properties = ["energy", "energies", "lennard_jones_energy"]

        # Cache Vesin instance so C++ state is reused across evaluations
        self.neighbor_calculator = NeighborList(cutoff=self.vdw_cutoff, full_list=False)

        # Build L1-friendly Lorentz-Berthelot lookup tables (eV)
        self.unique_labels = list(self.lj_params.keys())
        self.label_to_type = {label: i for i, label in enumerate(self.unique_labels)}

        num_types = len(self.unique_labels)
        self.A_table = np.zeros((num_types, num_types), dtype=np.float64)
        self.B_table = np.zeros((num_types, num_types), dtype=np.float64)
        self.shift_table = np.zeros((num_types, num_types), dtype=np.float64)

        inv_rc2 = 1.0 / (self.vdw_cutoff * self.vdw_cutoff)
        inv_rc6 = inv_rc2 * inv_rc2 * inv_rc2

        for i, l1 in enumerate(self.unique_labels):
            for j, l2 in enumerate(self.unique_labels):
                sig = 0.5 * (self.lj_params[l1]["sigma"] + self.lj_params[l2]["sigma"])
                eps = (
                    math.sqrt(self.lj_params[l1]["epsilon"] * self.lj_params[l2]["epsilon"])
                    * units.kB
                )

                sig6 = sig**6
                A = 4.0 * eps * (sig6 * sig6)
                B = 4.0 * eps * sig6

                self.A_table[i, j] = A
                self.B_table[i, j] = B

                if self.shifted:
                    self.shift_table[i, j] = inv_rc6 * (A * inv_rc6 - B)

        # Cached integer atom-type mapping
        self._cached_atom_types: np.ndarray | None = None
        self._cached_numbers: np.ndarray | None = None
        self._cached_labels: np.ndarray | None = None

    def _is_atom_type_cache_valid(self, numbers: np.ndarray, labels: np.ndarray | None) -> bool:
        """Check whether the cached atom-type array still matches the current atoms."""
        if self._cached_atom_types is None or self._cached_numbers is None:
            return False

        if not np.array_equal(numbers, self._cached_numbers):
            return False

        if labels is None and self._cached_labels is None:
            return True

        if labels is None or self._cached_labels is None:
            return False

        return np.array_equal(labels, self._cached_labels)

    def _get_atom_types(self, atoms) -> np.ndarray:
        r"""
        Return the cached ``int32`` atom-type array, rebuilding only if species or labels changed.

        When a ``"labels"`` array is present on ``atoms``, each label is looked up in
        ``self.label_to_type``; if a label is not found in the force field parameters
        (including placeholder values such as ``"0"``), the lookup falls back to the
        atom's chemical symbol.

        Parameters
        ----------
        atoms : ase.Atoms
            Atomic structure whose particle types are mapped to table indices.

        Returns
        -------
        np.ndarray
            Contiguous ``int32`` array of type indices matching ``self.A_table``.
        """
        numbers = atoms.numbers
        labels = atoms.arrays.get("labels")

        # Reuse the cached array if neither species nor labels changed
        if self._is_atom_type_cache_valid(numbers, labels):
            return self._cached_atom_types  # type: ignore

        # Map each atom to its force-field type index (prefer label, fall back to symbol)
        symbols = atoms.get_chemical_symbols()
        type_ids: list[int] = []

        if labels is None:
            for sym in symbols:
                type_ids.append(self.label_to_type[sym])
        else:
            for lbl, sym in zip(labels.tolist(), symbols):
                key = lbl if lbl in self.label_to_type else sym
                type_ids.append(self.label_to_type[key])

        atom_types = np.array(type_ids, dtype=np.int32)

        # Update the cache for subsequent evaluations
        self._cached_numbers = numbers.copy()
        self._cached_labels = None if labels is None else labels.copy()
        self._cached_atom_types = atom_types

        return atom_types

    def calculate(self, atoms=None, properties=None, system_changes=all_changes) -> None:
        r"""
        Compute the periodic Lennard-Jones energy and optional per-atom energies.

        Uses the cached Vesin neighbor list and dispatches to a total-energy-only kernel
        unless ``"energies"`` is explicitly requested in ``properties``.

        Parameters
        ----------
        atoms : ase.Atoms, optional
            Atomic structure on which to evaluate the Lennard-Jones energy.
        properties : list of str, optional
            Properties to calculate. Defaults to ``self.implemented_properties``.
        system_changes : list of str, optional
            Changes made to the ``atoms`` object since the last calculation.
        """

    def __init__(self, lj_parameters, **kwargs):
        """
        Parameters
        ----------
        lj_parameters : dict, str or ForceField
            Dictionary containing the Lennard-Jones parameters, or a force field accepted by
            :func:`flames.forcefield.load_force_field` (``"UFF"``, a RASPA directory, a JSON file).
            The parameters should be in the form:
            "O": {
                "sigma": 3.03315,  # In Angstroms
                "epsilon": 48.1581 # In Kelvin
                }
        vdw_cutoff : float, optional
            Cutoff distance for the van der Waals interactions.
            Default is 12.0 Angstroms.
        shifted : bool, optional
            Whether to apply a shift to the potential
            to ensure it goes to zero at the cutoff.
        """

        Calculator.__init__(self, **kwargs)

        if not isinstance(lj_parameters, dict):
            from flames.forcefield import load_force_field

            lj_parameters = load_force_field(lj_parameters)
        self.lj_params = lj_parameters
        self.vdw_cutoff = kwargs.get("vdw_cutoff", 12.0)
        self.shifted = kwargs.get("shifted", False)
        self.implemented_properties = ["energy", "energies", "lennard_jones_energy"]

    def calculate(
        self,
        atoms=None,
        properties=None,
        system_changes=all_changes,
    ):

        if properties is None:
            properties = self.implemented_properties

        super().calculate(atoms, properties, system_changes)

        positions = np.ascontiguousarray(self.atoms.positions, dtype=np.float64)  # type: ignore
        cell = np.ascontiguousarray(self.atoms.cell.array, dtype=np.float64)  # type: ignore
        atom_types = self._get_atom_types(self.atoms)

        i_idx, j_idx, distances = self.neighbor_calculator.compute(
            points=positions,
            box=cell,
            periodic=True,
            quantities="ijd",
        )

        need_atomic = "energies" in properties
        use_parallel = len(i_idx) >= self.parallel_pair_threshold

        if need_atomic:
            if use_parallel:
                total_e, atomic_e = _compute_lj_atomic_parallel(
                    i_idx,
                    j_idx,
                    distances,
                    atom_types,
                    self.A_table,
                    self.B_table,
                    self.shift_table,
                    self.shifted,
                    max(1, get_num_threads()),
                )
            else:
                total_e, atomic_e = _compute_lj_atomic_serial(
                    i_idx,
                    j_idx,
                    distances,
                    atom_types,
                    self.A_table,
                    self.B_table,
                    self.shift_table,
                    self.shifted,
                )
            self.results["energies"] = atomic_e
        else:
            if use_parallel:
                total_e = _compute_lj_total_parallel(
                    i_idx,
                    j_idx,
                    distances,
                    atom_types,
                    self.A_table,
                    self.B_table,
                    self.shift_table,
                    self.shifted,
                )
            else:
                total_e = _compute_lj_total_serial(
                    i_idx,
                    j_idx,
                    distances,
                    atom_types,
                    self.A_table,
                    self.B_table,
                    self.shift_table,
                    self.shifted,
                )

        self.results["energy"] = total_e
        self.results["lennard_jones_energy"] = total_e
