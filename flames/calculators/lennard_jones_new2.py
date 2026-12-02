import numpy as np
from ase import units
from ase.calculators.calculator import Calculator, all_changes
from numba import get_num_threads, get_thread_id, njit, prange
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
        2D lookup table of precomputed :math:`4\epsilon\sigma^{12}` coefficients.
    B_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{6}` coefficients.
    shift_table : np.ndarray
        2D lookup table of potential energy shifts evaluated at the cutoff distance.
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
    across threads via ``prange`` when the pair count exceeds the parallelization threshold.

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
        2D lookup table of precomputed :math:`4\epsilon\sigma^{12}` coefficients.
    B_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{6}` coefficients.
    shift_table : np.ndarray
        2D lookup table of potential energy shifts evaluated at the cutoff distance.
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
        2D lookup table of precomputed :math:`4\epsilon\sigma^{12}` coefficients.
    B_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{6}` coefficients.
    shift_table : np.ndarray
        2D lookup table of potential energy shifts evaluated at the cutoff distance.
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
    i_idx, j_idx, distances, atom_types, A_table, B_table, shift_table, shifted
) -> tuple[float, np.ndarray]:
    r"""
    Evaluates total and per-atom Lennard-Jones energies in parallel without data races.

    Each worker thread accumulates half-pair energies into its own row of a thread-local
    buffer ``(n_threads, n_atoms)`` indexed by :func:`numba.get_thread_id`, which is then
    reduced into the final per-atom array after the ``prange`` loop completes.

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
        2D lookup table of precomputed :math:`4\epsilon\sigma^{12}` coefficients.
    B_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{6}` coefficients.
    shift_table : np.ndarray
        2D lookup table of potential energy shifts evaluated at the cutoff distance.
    shifted : bool
        If ``True``, subtracts ``shift_table[t_i, t_j]`` from each pair interaction.

    Returns
    -------
    tuple[float, np.ndarray]
        Total Lennard-Jones energy in eV and 1D array of per-atom energies in eV.
    """
    n_atoms = len(atom_types)
    n_threads = get_num_threads()
    local_energies = np.zeros((n_threads, n_atoms), dtype=np.float64)
    total_energy = 0.0

    if shifted:
        for k in prange(len(i_idx)):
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
                tid = get_thread_id()
                local_energies[tid, i] += u_half
                local_energies[tid, j] += u_half
    else:
        for k in prange(len(i_idx)):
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
                tid = get_thread_id()
                local_energies[tid, i] += u_half
                local_energies[tid, j] += u_half

    energies = np.zeros(n_atoms, dtype=np.float64)
    for t in range(n_threads):
        for a in range(n_atoms):
            energies[a] += local_energies[t, a]

    return total_energy, energies


class CustomLennardJones(Calculator):
    r"""
    Custom Lennard-Jones calculator for periodic systems, optimized with Vesin and Numba.

    This calculator uses a cached Vesin neighbor list and Numba kernels to compute the
    pairwise Lennard-Jones potential energy:

    .. math::

        U(r) = 4 \epsilon \left[ \left( \frac{\sigma}{r} \right)^{12} - \left( \frac{\sigma}{r} \right)^{6} \right]

    where :math:`\epsilon` is the depth of the potential well, :math:`\sigma` is the
    zero-crossing distance, and :math:`r` is the interatomic distance. The calculator
    supports multiple particle types using Lorentz-Berthelot mixing rules, caches atomic
    type mappings between evaluations, and dispatches to race-free serial or parallel
    kernels based on pair count and requested properties.

    Parameters
    ----------
    lj_parameters : dict
        Dictionary mapping particle labels to dicts with ``'epsilon'`` (in Kelvin) and
        ``'sigma'`` (in Angstroms) keys.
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

        # Build L1-friendly type lookup tables (A, B, and cutoff shifts)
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
                # Lorentz-Berthelot mixing; convert epsilon from Kelvin to eV (* units.kB)
                sig = 0.5 * (self.lj_params[l1]["sigma"] + self.lj_params[l2]["sigma"])
                eps = (
                    np.sqrt(self.lj_params[l1]["epsilon"] * self.lj_params[l2]["epsilon"])
                    * units.kB
                )

                sig6 = sig**6
                A = 4.0 * eps * (sig6 * sig6)
                B = 4.0 * eps * sig6

                self.A_table[i, j] = A
                self.B_table[i, j] = B

                if self.shifted:
                    self.shift_table[i, j] = inv_rc6 * (A * inv_rc6 - B)

        # Cached integer atom-type mapping to avoid rebuilding it in Python every step
        self._cached_atom_types: np.ndarray | None = None
        self._cached_numbers: np.ndarray | None = None
        self._cached_labels: np.ndarray | None = None

    def _get_atom_types(self, atoms) -> np.ndarray:
        r"""
        Return the cached ``int32`` atom-type array, rebuilding only if species or labels changed.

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
        has_labels = "labels" in atoms.arrays
        labels_arr = atoms.arrays["labels"] if has_labels else None

        if (
            self._cached_atom_types is not None
            and self._cached_numbers is not None
            and np.array_equal(numbers, self._cached_numbers)
            and (
                (not has_labels and self._cached_labels is None)
                or (
                    has_labels
                    and self._cached_labels is not None
                    and np.array_equal(labels_arr, self._cached_labels)
                )
            )
        ):
            return self._cached_atom_types

        symbols = atoms.get_chemical_symbols()
        if has_labels:
            label_list = labels_arr.tolist()
            atom_types = np.array(
                [
                    self.label_to_type[symbols[idx] if str(lbl) == "0" else lbl]
                    for idx, lbl in enumerate(label_list)
                ],
                dtype=np.int32,
            )
            self._cached_labels = labels_arr.copy()
        else:
            atom_types = np.array(
                [self.label_to_type[sym] for sym in symbols],
                dtype=np.int32,
            )
            self._cached_labels = None

        self._cached_numbers = numbers.copy()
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
        if properties is None:
            properties = self.implemented_properties

        super().calculate(atoms, properties, system_changes)

        positions = np.ascontiguousarray(self.atoms.positions, dtype=np.float64)  # type: ignore
        cell = np.ascontiguousarray(self.atoms.cell.array, dtype=np.float64)  # type: ignore
        atom_types = self._get_atom_types(self.atoms)

        # Vesin neighbor list reuses the cached C++ calculator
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
