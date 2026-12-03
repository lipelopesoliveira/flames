from __future__ import annotations

import math

import numpy as np
from ase import units
from ase.calculators.calculator import Calculator, all_changes
from numba import get_num_threads, njit, prange
from vesin import NeighborList

_EV_A_PER_E2 = units.Hartree * units.Bohr


@njit(fastmath=True, parallel=False, cache=True)
def _compute_real_fused_total_serial(
    i_idx,
    j_idx,
    distances,
    atom_types,
    charges,
    A_table,
    B_table,
    shift_table,
    shifted,
    vdw_cutoff,
    coulomb_cutoff,
    alpha,
) -> tuple[float, float]:
    r"""
    Evaluates Lennard-Jones and real-space Ewald total energies serially in one pass.

    Streams over the shared Vesin unique-pair list once, accumulating the short-range
    van der Waals sum for pairs within ``vdw_cutoff`` and the screened Coulomb sum for
    charged pairs within ``coulomb_cutoff``:

    .. math::

        E_{\mathrm{LJ}} = \sum_{r_{ij} \le r_c^{\mathrm{vdW}}}
        \left( \frac{A_{ij}}{r_{ij}^{12}} - \frac{B_{ij}}{r_{ij}^{6}} - U_{\mathrm{shift}, ij} \right),
        \qquad
        E_{\mathrm{real}} = \sum_{r_{ij} \le r_c^{\mathrm{coul}}}
        \frac{q_i q_j \,\mathrm{erfc}(\alpha r_{ij})}{r_{ij}}

    Neutral pairs (:math:`q_i q_j = 0`) bypass ``math.erfc`` completely.

    Parameters
    ----------
    i_idx : np.ndarray
        1D array of indices for the first atom in each unique pair.
    j_idx : np.ndarray
        1D array of indices for the second atom in each unique pair.
    distances : np.ndarray
        1D array of interatomic distances for each pair within ``max(vdw_cutoff, coulomb_cutoff)``.
    atom_types : np.ndarray
        1D ``int32`` array mapping each atom index to its Lennard-Jones type index.
    charges : np.ndarray
        1D ``float64`` array of atomic partial charges.
    A_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{12}` coefficients in eV.
    B_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{6}` coefficients in eV.
    shift_table : np.ndarray
        2D lookup table of Lennard-Jones potential shifts evaluated at ``vdw_cutoff``.
    shifted : bool
        If ``True``, subtracts ``shift_table[t_i, t_j]`` from each Lennard-Jones pair.
    vdw_cutoff : float
        Cutoff distance for van der Waals interactions in Angstroms.
    coulomb_cutoff : float
        Cutoff distance for real-space Ewald interactions in Angstroms.
    alpha : float
        Ewald splitting parameter in :math:`\text{\AA}^{-1}`.

    Returns
    -------
    tuple[float, float]
        Lennard-Jones energy in eV and real-space Ewald energy in internal Coulomb units.
    """
    u_lj = 0.0
    u_real = 0.0

    for k in range(len(i_idx)):
        r = distances[k]
        if r <= 1e-8:
            continue

        i = i_idx[k]
        j = j_idx[k]

        if r <= vdw_cutoff:
            t_i = atom_types[i]
            t_j = atom_types[j]
            inv_r2 = 1.0 / (r * r)
            inv_r6 = inv_r2 * inv_r2 * inv_r2
            e_pair = inv_r6 * (A_table[t_i, t_j] * inv_r6 - B_table[t_i, t_j])
            if shifted:
                e_pair -= shift_table[t_i, t_j]
            u_lj += e_pair

        if r <= coulomb_cutoff:
            qq = charges[i] * charges[j]
            if qq != 0.0:
                u_real += qq * math.erfc(alpha * r) / r

    return u_lj, u_real


@njit(fastmath=True, parallel=True, cache=True)
def _compute_real_fused_total_parallel(
    i_idx,
    j_idx,
    distances,
    atom_types,
    charges,
    A_table,
    B_table,
    shift_table,
    shifted,
    vdw_cutoff,
    coulomb_cutoff,
    alpha,
) -> tuple[float, float]:
    r"""
    Evaluates Lennard-Jones and real-space Ewald total energies in parallel in one pass.

    Computes the same fused pair sums as :func:`_compute_real_fused_total_serial`,
    distributed across worker threads via ``prange`` when the pair count exceeds the
    parallelization threshold.

    Parameters
    ----------
    i_idx : np.ndarray
        1D array of indices for the first atom in each unique pair.
    j_idx : np.ndarray
        1D array of indices for the second atom in each unique pair.
    distances : np.ndarray
        1D array of interatomic distances for each pair within ``max(vdw_cutoff, coulomb_cutoff)``.
    atom_types : np.ndarray
        1D ``int32`` array mapping each atom index to its Lennard-Jones type index.
    charges : np.ndarray
        1D ``float64`` array of atomic partial charges.
    A_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{12}` coefficients in eV.
    B_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{6}` coefficients in eV.
    shift_table : np.ndarray
        2D lookup table of Lennard-Jones potential shifts evaluated at ``vdw_cutoff``.
    shifted : bool
        If ``True``, subtracts ``shift_table[t_i, t_j]`` from each Lennard-Jones pair.
    vdw_cutoff : float
        Cutoff distance for van der Waals interactions in Angstroms.
    coulomb_cutoff : float
        Cutoff distance for real-space Ewald interactions in Angstroms.
    alpha : float
        Ewald splitting parameter in :math:`\text{\AA}^{-1}`.

    Returns
    -------
    tuple[float, float]
        Lennard-Jones energy in eV and real-space Ewald energy in internal Coulomb units.
    """
    u_lj = 0.0
    u_real = 0.0

    for k in prange(len(i_idx)):
        r = distances[k]
        if r <= 1e-8:
            continue

        i = i_idx[k]
        j = j_idx[k]

        if r <= vdw_cutoff:
            t_i = atom_types[i]
            t_j = atom_types[j]
            inv_r2 = 1.0 / (r * r)
            inv_r6 = inv_r2 * inv_r2 * inv_r2
            e_pair = inv_r6 * (A_table[t_i, t_j] * inv_r6 - B_table[t_i, t_j])
            if shifted:
                e_pair -= shift_table[t_i, t_j]
            u_lj += e_pair

        if r <= coulomb_cutoff:
            qq = charges[i] * charges[j]
            if qq != 0.0:
                u_real += qq * math.erfc(alpha * r) / r

    return u_lj, u_real


@njit(fastmath=True, parallel=False, cache=True)
def _compute_real_fused_atomic_serial(
    i_idx,
    j_idx,
    distances,
    atom_types,
    charges,
    A_table,
    B_table,
    shift_table,
    shifted,
    vdw_cutoff,
    coulomb_cutoff,
    alpha,
    coulomb_to_ev,
) -> tuple[float, float, np.ndarray]:
    r"""
    Evaluates fused total and per-atom Lennard-Jones + real-space Ewald energies serially.

    Because Vesin is configured with ``full_list=False``, each unique pair is visited once
    and its combined energy is split equally between atoms :math:`i` and :math:`j` in eV.

    Parameters
    ----------
    i_idx : np.ndarray
        1D array of indices for the first atom in each unique pair.
    j_idx : np.ndarray
        1D array of indices for the second atom in each unique pair.
    distances : np.ndarray
        1D array of interatomic distances for each pair.
    atom_types : np.ndarray
        1D ``int32`` array mapping each atom index to its Lennard-Jones type index.
    charges : np.ndarray
        1D ``float64`` array of atomic partial charges.
    A_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{12}` coefficients in eV.
    B_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{6}` coefficients in eV.
    shift_table : np.ndarray
        2D lookup table of Lennard-Jones potential shifts evaluated at ``vdw_cutoff``.
    shifted : bool
        If ``True``, subtracts ``shift_table[t_i, t_j]`` from each Lennard-Jones pair.
    vdw_cutoff : float
        Cutoff distance for van der Waals interactions in Angstroms.
    coulomb_cutoff : float
        Cutoff distance for real-space Ewald interactions in Angstroms.
    alpha : float
        Ewald splitting parameter in :math:`\text{\AA}^{-1}`.
    coulomb_to_ev : float
        Conversion factor from internal Coulomb units (:math:`e^2 / \text{\AA}`) to eV.

    Returns
    -------
    tuple[float, float, np.ndarray]
        Total Lennard-Jones energy in eV, total real-space Ewald energy in internal
        Coulomb units, and 1D array of combined per-atom real-space energies in eV.
    """
    u_lj = 0.0
    u_real = 0.0
    energies = np.zeros(len(atom_types), dtype=np.float64)

    for k in range(len(i_idx)):
        r = distances[k]
        if r <= 1e-8:
            continue

        i = i_idx[k]
        j = j_idx[k]
        pair_ev = 0.0

        if r <= vdw_cutoff:
            t_i = atom_types[i]
            t_j = atom_types[j]
            inv_r2 = 1.0 / (r * r)
            inv_r6 = inv_r2 * inv_r2 * inv_r2
            e_lj = inv_r6 * (A_table[t_i, t_j] * inv_r6 - B_table[t_i, t_j])
            if shifted:
                e_lj -= shift_table[t_i, t_j]
            u_lj += e_lj
            pair_ev += e_lj

        if r <= coulomb_cutoff:
            qq = charges[i] * charges[j]
            if qq != 0.0:
                e_real = qq * math.erfc(alpha * r) / r
                u_real += e_real
                pair_ev += e_real * coulomb_to_ev

        if pair_ev != 0.0:
            half_ev = 0.5 * pair_ev
            energies[i] += half_ev
            energies[j] += half_ev

    return u_lj, u_real, energies


@njit(fastmath=True, parallel=True, cache=True)
def _compute_real_fused_atomic_parallel(
    i_idx,
    j_idx,
    distances,
    atom_types,
    charges,
    A_table,
    B_table,
    shift_table,
    shifted,
    vdw_cutoff,
    coulomb_cutoff,
    alpha,
    coulomb_to_ev,
    n_chunks,
) -> tuple[float, float, np.ndarray]:
    r"""
    Evaluates fused total and per-atom Lennard-Jones + real-space Ewald energies in parallel.

    Partitions the pair list into ``n_chunks`` contiguous slices processed via ``prange``.
    Each chunk writes into its own row of ``local_energies`` ``(n_chunks, n_atoms)``,
    avoiding both write races and runtime ``get_thread_id()`` calls so Numba disk caching
    remains enabled.

    Parameters
    ----------
    i_idx : np.ndarray
        1D array of indices for the first atom in each unique pair.
    j_idx : np.ndarray
        1D array of indices for the second atom in each unique pair.
    distances : np.ndarray
        1D array of interatomic distances for each pair.
    atom_types : np.ndarray
        1D ``int32`` array mapping each atom index to its Lennard-Jones type index.
    charges : np.ndarray
        1D ``float64`` array of atomic partial charges.
    A_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{12}` coefficients in eV.
    B_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{6}` coefficients in eV.
    shift_table : np.ndarray
        2D lookup table of Lennard-Jones potential shifts evaluated at ``vdw_cutoff``.
    shifted : bool
        If ``True``, subtracts ``shift_table[t_i, t_j]`` from each Lennard-Jones pair.
    vdw_cutoff : float
        Cutoff distance for van der Waals interactions in Angstroms.
    coulomb_cutoff : float
        Cutoff distance for real-space Ewald interactions in Angstroms.
    alpha : float
        Ewald splitting parameter in :math:`\text{\AA}^{-1}`.
    coulomb_to_ev : float
        Conversion factor from internal Coulomb units (:math:`e^2 / \text{\AA}`) to eV.
    n_chunks : int
        Number of parallel partitions (typically ``numba.get_num_threads()``).

    Returns
    -------
    tuple[float, float, np.ndarray]
        Total Lennard-Jones energy in eV, total real-space Ewald energy in internal
        Coulomb units, and 1D array of combined per-atom real-space energies in eV.
    """
    n_pairs = len(i_idx)
    n_atoms = len(atom_types)
    local_energies = np.zeros((n_chunks, n_atoms), dtype=np.float64)
    u_lj = 0.0
    u_real = 0.0

    for c in prange(n_chunks):
        start = (c * n_pairs) // n_chunks
        end = ((c + 1) * n_pairs) // n_chunks
        chunk_lj = 0.0
        chunk_real = 0.0

        for k in range(start, end):
            r = distances[k]
            if r <= 1e-8:
                continue

            i = i_idx[k]
            j = j_idx[k]
            pair_ev = 0.0

            if r <= vdw_cutoff:
                t_i = atom_types[i]
                t_j = atom_types[j]
                inv_r2 = 1.0 / (r * r)
                inv_r6 = inv_r2 * inv_r2 * inv_r2
                e_lj = inv_r6 * (A_table[t_i, t_j] * inv_r6 - B_table[t_i, t_j])
                if shifted:
                    e_lj -= shift_table[t_i, t_j]
                chunk_lj += e_lj
                pair_ev += e_lj

            if r <= coulomb_cutoff:
                qq = charges[i] * charges[j]
                if qq != 0.0:
                    e_real = qq * math.erfc(alpha * r) / r
                    chunk_real += e_real
                    pair_ev += e_real * coulomb_to_ev

            if pair_ev != 0.0:
                half_ev = 0.5 * pair_ev
                local_energies[c, i] += half_ev
                local_energies[c, j] += half_ev

        u_lj += chunk_lj
        u_real += chunk_real

    energies = np.zeros(n_atoms, dtype=np.float64)
    for c in range(n_chunks):
        for a in range(n_atoms):
            energies[a] += local_energies[c, a]

    return u_lj, u_real, energies


@njit(fastmath=True, parallel=True, cache=True)
def _build_phase_tables(positions, charges, recip_cell, nx, ny, nz):
    r"""
    Builds separable 1D complex phase tables for the reciprocal-space Ewald sum.

    Factorizes each plane wave along the three reciprocal lattice vectors,

    .. math::

        e^{i \mathbf{k} \cdot \mathbf{r}_j} =
        \left(e^{i \mathbf{b}_0 \cdot \mathbf{r}_j}\right)^h
        \left(e^{i \mathbf{b}_1 \cdot \mathbf{r}_j}\right)^k
        \left(e^{i \mathbf{b}_2 \cdot \mathbf{r}_j}\right)^l

    requiring only :math:`3N` trigonometric evaluations per step. Atomic charges
    :math:`q_j` are folded into the :math:`h` table, and negative :math:`k, l`
    entries are filled via complex conjugation.

    Parameters
    ----------
    positions : np.ndarray
        Contiguous ``(N, 3)`` array of charged atom positions.
    charges : np.ndarray
        Contiguous ``(N,)`` array of non-zero atomic partial charges.
    recip_cell : np.ndarray
        The ``(3, 3)`` reciprocal lattice matrix with reciprocal vectors as rows.
    nx, ny, nz : int
        Maximum Miller index bounds along each reciprocal lattice axis.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Real and imaginary phase tables ``(ex_re, ex_im, ey_re, ey_im, ez_re, ez_im)``
        with the atom index last for contiguous SIMD reductions.
    """
    n_atoms = len(charges)

    ex_re = np.empty((nx + 1, n_atoms), dtype=np.float64)
    ex_im = np.empty((nx + 1, n_atoms), dtype=np.float64)
    ey_re = np.empty((2 * ny + 1, n_atoms), dtype=np.float64)
    ey_im = np.empty((2 * ny + 1, n_atoms), dtype=np.float64)
    ez_re = np.empty((2 * nz + 1, n_atoms), dtype=np.float64)
    ez_im = np.empty((2 * nz + 1, n_atoms), dtype=np.float64)

    for j in prange(n_atoms):
        x = positions[j, 0]
        y = positions[j, 1]
        z = positions[j, 2]
        q = charges[j]

        tx = recip_cell[0, 0] * x + recip_cell[0, 1] * y + recip_cell[0, 2] * z
        ty = recip_cell[1, 0] * x + recip_cell[1, 1] * y + recip_cell[1, 2] * z
        tz = recip_cell[2, 0] * x + recip_cell[2, 1] * y + recip_cell[2, 2] * z

        # h = 0 .. nx (includes q_j)
        cx, sx = math.cos(tx), math.sin(tx)
        ex_re[0, j] = q
        ex_im[0, j] = 0.0
        pr, pi = q, 0.0
        for h in range(1, nx + 1):
            nr = pr * cx - pi * sx
            ni = pr * sx + pi * cx
            ex_re[h, j] = nr
            ex_im[h, j] = ni
            pr, pi = nr, ni

        # k = -ny .. ny via conjugate symmetry
        cy, sy = math.cos(ty), math.sin(ty)
        ey_re[ny, j] = 1.0
        ey_im[ny, j] = 0.0
        pr, pi = 1.0, 0.0
        for k in range(1, ny + 1):
            nr = pr * cy - pi * sy
            ni = pr * sy + pi * cy
            ey_re[ny + k, j] = nr
            ey_im[ny + k, j] = ni
            ey_re[ny - k, j] = nr
            ey_im[ny - k, j] = -ni
            pr, pi = nr, ni

        # l = -nz .. nz via conjugate symmetry
        cz, sz = math.cos(tz), math.sin(tz)
        ez_re[nz, j] = 1.0
        ez_im[nz, j] = 0.0
        pr, pi = 1.0, 0.0
        for l in range(1, nz + 1):
            nr = pr * cz - pi * sz
            ni = pr * sz + pi * cz
            ez_re[nz + l, j] = nr
            ez_im[nz + l, j] = ni
            ez_re[nz - l, j] = nr
            ez_im[nz - l, j] = -ni
            pr, pi = nr, ni

    return ex_re, ex_im, ey_re, ey_im, ez_re, ez_im


@njit(fastmath=True, parallel=True, cache=True)
def _compute_ewald_recip_total(
    positions,
    charges,
    recip_cell,
    nx,
    ny,
    nz,
    hk_h,
    hk_k,
    hk_offsets,
    l_indices,
    weights,
) -> float:
    r"""
    Evaluates the total reciprocal-space Ewald energy over a cached half-space sphere.

    Exploiting inversion symmetry :math:`\vert S(-\mathbf{k}) \vert^2 = \vert S(\mathbf{k}) \vert^2`,
    evaluates:

    .. math::

        E_{\mathrm{recip}} = \frac{4\pi}{V} \sum_{\mathbf{k} \in \mathcal{H}_+}
        \frac{\exp\!\left(-\frac{k^2}{4\alpha^2}\right)}{k^2}
        \left\vert \sum_{j=1}^{N} q_j e^{i \mathbf{k} \cdot \mathbf{r}_j} \right\vert^2

    using separable phase tables from :func:`_build_phase_tables` and CSR-grouped
    ``(h, k)`` pencils.

    Parameters
    ----------
    positions : np.ndarray
        Contiguous ``(N, 3)`` array of charged particle positions.
    charges : np.ndarray
        Contiguous ``(N,)`` array of non-zero particle charges.
    recip_cell : np.ndarray
        The ``(3, 3)`` reciprocal lattice matrix.
    nx, ny, nz : int
        Maximum Miller index bounds along each reciprocal lattice axis.
    hk_h : np.ndarray
        1D array of :math:`h` indices for each non-empty ``(h, k)`` pencil.
    hk_k : np.ndarray
        1D array of shifted :math:`k + n_y` indices for each non-empty ``(h, k)`` pencil.
    hk_offsets : np.ndarray
        CSR offset array mapping each ``(h, k)`` pencil to its slice in ``l_indices`` and ``weights``.
    l_indices : np.ndarray
        1D array of shifted :math:`l + n_z` indices for all valid half-space :math:`\mathbf{k}`-vectors.
    weights : np.ndarray
        Precomputed scalar weights :math:`\frac{4\pi}{V} \frac{\exp(-k^2 / 4\alpha^2)}{k^2}`.

    Returns
    -------
    float
        Total reciprocal-space Ewald energy in internal Coulomb units.
    """
    n_atoms = len(charges)
    ex_re, ex_im, ey_re, ey_im, ez_re, ez_im = _build_phase_tables(
        positions, charges, recip_cell, nx, ny, nz
    )

    u_recip = 0.0
    n_hk = len(hk_h)
    for p in prange(n_hk):
        h_idx = hk_h[p]
        k_idx = hk_k[p]
        start = hk_offsets[p]
        end = hk_offsets[p + 1]

        qxy_re = np.empty(n_atoms, dtype=np.float64)
        qxy_im = np.empty(n_atoms, dtype=np.float64)
        for j in range(n_atoms):
            xr = ex_re[h_idx, j]
            xi = ex_im[h_idx, j]
            yr = ey_re[k_idx, j]
            yi = ey_im[k_idx, j]
            qxy_re[j] = xr * yr - xi * yi
            qxy_im[j] = xr * yi + xi * yr

        pencil_sum = 0.0
        for m in range(start, end):
            l_idx = l_indices[m]
            sr = 0.0
            si = 0.0
            for j in range(n_atoms):
                ar = qxy_re[j]
                ai = qxy_im[j]
                br = ez_re[l_idx, j]
                bi = ez_im[l_idx, j]
                sr += ar * br - ai * bi
                si += ar * bi + ai * br
            pencil_sum += weights[m] * (sr * sr + si * si)

        u_recip += pencil_sum

    return u_recip


@njit(fastmath=True, parallel=True, cache=True)
def _compute_ewald_recip_atomic(
    positions,
    charges,
    recip_cell,
    nx,
    ny,
    nz,
    hk_h,
    hk_k,
    hk_offsets,
    l_indices,
    weights,
    n_chunks,
) -> tuple[float, np.ndarray]:
    r"""
    Evaluates total and per-atom reciprocal-space Ewald energies without data races.

    Decomposes the reciprocal-space sum exactly across charged atoms via:

    .. math::

        E_{\mathrm{recip}, j} = \sum_{\mathbf{k} \in \mathcal{H}_+} w(\mathbf{k}) \,
        \mathrm{Re}\!\left[ q_j e^{i \mathbf{k} \cdot \mathbf{r}_j} S^{*}(\mathbf{k}) \right]

    Uses strided ``(h, k)`` pencil assignment across ``n_chunks`` parallel workers so
    equatorial and polar pencils load-balance evenly without calling ``get_thread_id()``,
    preserving Numba disk caching.

    Parameters
    ----------
    positions : np.ndarray
        Contiguous ``(N, 3)`` array of charged particle positions.
    charges : np.ndarray
        Contiguous ``(N,)`` array of non-zero particle charges.
    recip_cell : np.ndarray
        The ``(3, 3)`` reciprocal lattice matrix.
    nx, ny, nz : int
        Maximum Miller index bounds along each reciprocal lattice axis.
    hk_h : np.ndarray
        1D array of :math:`h` indices for each non-empty ``(h, k)`` pencil.
    hk_k : np.ndarray
        1D array of shifted :math:`k + n_y` indices for each non-empty ``(h, k)`` pencil.
    hk_offsets : np.ndarray
        CSR offset array mapping each ``(h, k)`` pencil to its slice in ``l_indices`` and ``weights``.
    l_indices : np.ndarray
        1D array of shifted :math:`l + n_z` indices for all valid half-space :math:`\mathbf{k}`-vectors.
    weights : np.ndarray
        Precomputed scalar weights :math:`\frac{4\pi}{V} \frac{\exp(-k^2 / 4\alpha^2)}{k^2}`.
    n_chunks : int
        Number of parallel partitions (typically ``numba.get_num_threads()``).

    Returns
    -------
    tuple[float, np.ndarray]
        Total reciprocal-space energy and per-atom reciprocal energies for the charged
        subset, both in internal Coulomb units.
    """
    n_atoms = len(charges)
    ex_re, ex_im, ey_re, ey_im, ez_re, ez_im = _build_phase_tables(
        positions, charges, recip_cell, nx, ny, nz
    )

    local_energies = np.zeros((n_chunks, n_atoms), dtype=np.float64)
    u_recip = 0.0
    n_hk = len(hk_h)

    for c in prange(n_chunks):
        qxy_re = np.empty(n_atoms, dtype=np.float64)
        qxy_im = np.empty(n_atoms, dtype=np.float64)
        chunk_sum = 0.0

        # Strided assignment balances long equatorial and short polar pencils
        for p in range(c, n_hk, n_chunks):
            h_idx = hk_h[p]
            k_idx = hk_k[p]
            start = hk_offsets[p]
            end = hk_offsets[p + 1]

            for j in range(n_atoms):
                xr = ex_re[h_idx, j]
                xi = ex_im[h_idx, j]
                yr = ey_re[k_idx, j]
                yi = ey_im[k_idx, j]
                qxy_re[j] = xr * yr - xi * yi
                qxy_im[j] = xr * yi + xi * yr

            for m in range(start, end):
                l_idx = l_indices[m]
                sr = 0.0
                si = 0.0
                for j in range(n_atoms):
                    ar = qxy_re[j]
                    ai = qxy_im[j]
                    br = ez_re[l_idx, j]
                    bi = ez_im[l_idx, j]
                    sr += ar * br - ai * bi
                    si += ar * bi + ai * br

                w = weights[m]
                chunk_sum += w * (sr * sr + si * si)
                wsr = w * sr
                wsi = w * si

                for j in range(n_atoms):
                    ar = qxy_re[j]
                    ai = qxy_im[j]
                    br = ez_re[l_idx, j]
                    bi = ez_im[l_idx, j]
                    cr = ar * br - ai * bi
                    ci = ar * bi + ai * br
                    local_energies[c, j] += cr * wsr + ci * wsi

        u_recip += chunk_sum

    atomic_recip = np.zeros(n_atoms, dtype=np.float64)
    for c in range(n_chunks):
        for j in range(n_atoms):
            atomic_recip[j] += local_energies[c, j]

    return u_recip, atomic_recip


class NonBonded(Calculator):
    r"""
    Combined Lennard-Jones and Ewald summation ASE calculator using a single shared Vesin
    neighbor list and fused Numba kernels.

    Evaluates the total periodic non-bonded interaction energy as the sum of short-range
    Lennard-Jones dispersion/repulsion and long-range Ewald electrostatics:

    .. math::

        E_{\mathrm{total}} = E_{\mathrm{LJ}} + E_{\mathrm{real}} + E_{\mathrm{recip}} + E_{\mathrm{self}} + E_{\mathrm{bg}}

    with pairwise van der Waals interactions governed by Lorentz-Berthelot mixing,

    .. math::

        U_{\mathrm{LJ}}(r) = 4 \epsilon \left[ \left( \frac{\sigma}{r} \right)^{12} - \left( \frac{\sigma}{r} \right)^{6} \right]

    and electrostatic interactions partitioned by the Ewald splitting parameter :math:`\alpha`:

    .. math::

        \frac{1}{r} = \frac{\mathrm{erfc}(\alpha r)}{r} + \frac{\mathrm{erf}(\alpha r)}{r}

    Sharing one Vesin neighbor list at ``max(vdw_cutoff, coulomb_cutoff)`` halves neighbor-search
    overhead, while the fused real-space kernel evaluates both pair potentials in a single memory
    sweep. The reciprocal-space plan and integer atom-type mapping are cached until the cell
    or atomic labels change.

    Parameters
    ----------
    lj_parameters : dict
        Dictionary mapping particle labels to dicts with ``'epsilon'`` (in Kelvin) and
        ``'sigma'`` (in Angstroms) keys.
    vdw_cutoff : float, optional
        Cutoff distance for van der Waals interactions in Angstroms.
        Default is ``12.0``.
    coulomb_cutoff : float, optional
        Cutoff distance for real-space Ewald interactions in Angstroms.
        Default is ``12.0``.
    precision : float, optional
        Desired Ewald summation precision, controlling :math:`\alpha` and :math:`k_{\max}`.
        Default is ``1e-6``.
    shifted : bool, optional
        If ``True``, shifts each Lennard-Jones pair potential to zero at ``vdw_cutoff``.
        Default is ``False``.
    parallel_pair_threshold : int, optional
        Minimum number of real-space pairs required before dispatching to the
        multi-threaded fused real-space Numba kernel.
        Default is ``10000``.
    """

    def __init__(self, lj_parameters: dict, **kwargs) -> None:
        super().__init__(**kwargs)

        self.lj_params: dict = lj_parameters
        self.vdw_cutoff = float(self.parameters.get("vdw_cutoff", 12.0))  # type: ignore
        self.coulomb_cutoff = float(self.parameters.get("coulomb_cutoff", 12.0))  # type: ignore
        self.precision = float(self.parameters.get("precision", 1e-6))  # type: ignore
        self.shifted = bool(self.parameters.get("shifted", False))  # type: ignore
        self.parallel_pair_threshold = int(
            self.parameters.get("parallel_pair_threshold", 10_000)  # type: ignore
        )

        self.implemented_properties = [
            "energy",
            "energies",
            "lennard_jones_energy",
            "electrostatic_energy",
        ]

        # Single shared Vesin neighbor list sized to the larger cutoff
        self.max_cutoff = max(self.vdw_cutoff, self.coulomb_cutoff)
        self.neighbor_calculator = NeighborList(cutoff=self.max_cutoff, full_list=False)

        # Precompute Lorentz-Berthelot Lennard-Jones lookup tables (eV)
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

        # Cached Ewald cell parameters and half-space spherical k-vector plan
        self._cached_cell: np.ndarray | None = None
        self.alpha: float = math.sqrt(-math.log(self.precision)) / self.coulomb_cutoff
        self.grid_limits: tuple[int, int, int] = (1, 1, 1)
        self.recip_cell: np.ndarray | None = None
        self.volume: float | None = None

        self._hk_h: np.ndarray | None = None
        self._hk_k: np.ndarray | None = None
        self._hk_offsets: np.ndarray | None = None
        self._l_indices: np.ndarray | None = None
        self._k_weights: np.ndarray | None = None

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

    def _tune_ewald_parameters(self, cell: np.ndarray) -> None:
        r"""
        Tune Ewald reciprocal-space parameters and precompute the spherical half-space plan.

        Computes the cell volume, reciprocal lattice matrix :math:`\mathbf{B} = 2\pi(\mathbf{A}^{-1})^{\top}`,
        exact Miller index bounds valid for orthorhombic and triclinic cells,

        .. math::

            n_i = \left\lceil \frac{k_{\max} \Vert \mathbf{a}_i \Vert}{2\pi} \right\rceil

        and caches all reciprocal lattice vectors inside the half-sphere
        :math:`0 < \vert\mathbf{k}\vert^2 \le k_{\max}^2` along with their Gaussian weights
        in a CSR-like ``(h, k)`` pencil layout.

        Parameters
        ----------
        cell : np.ndarray
            The ``(3, 3)`` simulation cell matrix with lattice vectors as rows.
        """
        self.volume = float(abs(np.linalg.det(cell)))
        k_max = 2.0 * self.alpha * math.sqrt(-math.log(self.precision))
        k_max_sq = k_max * k_max

        recip_cell = np.ascontiguousarray(2.0 * np.pi * np.linalg.inv(cell).T, dtype=np.float64)
        cell_lengths = np.linalg.norm(cell, axis=1)
        nx = math.ceil(k_max * cell_lengths[0] / (2.0 * np.pi))
        ny = math.ceil(k_max * cell_lengths[1] / (2.0 * np.pi))
        nz = math.ceil(k_max * cell_lengths[2] / (2.0 * np.pi))

        inv_4alpha2 = 1.0 / (4.0 * self.alpha * self.alpha)
        # Half-space prefactor: 2 * (2 * pi / V) = 4 * pi / V
        prefactor = 4.0 * math.pi / self.volume

        hk_h: list[int] = []
        hk_k: list[int] = []
        hk_offsets: list[int] = [0]
        l_indices: list[int] = []
        weights: list[float] = []

        # Half-space: (h > 0) or (h == 0 and k > 0) or (h == 0 and k == 0 and l > 0)
        for h in range(nx + 1):
            k_start = 0 if h == 0 else -ny
            for k in range(k_start, ny + 1):
                l_start = 1 if (h == 0 and k == 0) else -nz
                kx_hk = h * recip_cell[0, 0] + k * recip_cell[1, 0]
                ky_hk = h * recip_cell[0, 1] + k * recip_cell[1, 1]
                kz_hk = h * recip_cell[0, 2] + k * recip_cell[1, 2]

                l_pencil: list[int] = []
                w_pencil: list[float] = []
                for l in range(l_start, nz + 1):
                    kx = kx_hk + l * recip_cell[2, 0]
                    ky = ky_hk + l * recip_cell[2, 1]
                    kz = kz_hk + l * recip_cell[2, 2]
                    k_sq = kx * kx + ky * ky + kz * kz
                    if 0.0 < k_sq <= k_max_sq:
                        l_pencil.append(l + nz)
                        w_pencil.append(prefactor * math.exp(-k_sq * inv_4alpha2) / k_sq)

                if l_pencil:
                    hk_h.append(h)
                    hk_k.append(k + ny)
                    l_indices.extend(l_pencil)
                    weights.extend(w_pencil)
                    hk_offsets.append(len(l_indices))

        self.recip_cell = recip_cell
        self.grid_limits = (nx, ny, nz)
        self._hk_h = np.asarray(hk_h, dtype=np.int32)
        self._hk_k = np.asarray(hk_k, dtype=np.int32)
        self._hk_offsets = np.asarray(hk_offsets, dtype=np.int32)
        self._l_indices = np.asarray(l_indices, dtype=np.int32)
        self._k_weights = np.asarray(weights, dtype=np.float64)
        self._cached_cell = cell.copy()

    def calculate(self, atoms=None, properties=None, system_changes=all_changes) -> None:
        r"""
        Compute combined Lennard-Jones and Ewald electrostatic energies in one pass.

        Builds a single shared Vesin neighbor list, evaluates Lennard-Jones and real-space
        Ewald sums together in a fused Numba kernel, adds the reciprocal-space, self-energy,
        and neutralizing background plasma corrections for non-zero charges,

        .. math::

            E_{\mathrm{self}} = -\frac{\alpha}{\sqrt{\pi}} \sum_{i=1}^{N} q_i^2,
            \qquad
            E_{\mathrm{bg}} = -\frac{\pi}{2 \alpha^2 V} \left( \sum_{i=1}^{N} q_i \right)^2

        and stores total, component, and optional per-atom energies in ``self.results`` (eV).

        Parameters
        ----------
        atoms : ase.Atoms, optional
            Atomic structure on which to evaluate the non-bonded energy.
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
        charges = np.ascontiguousarray(
            self.atoms.get_initial_charges(), dtype=np.float64  # type: ignore
        )
        atom_types = self._get_atom_types(self.atoms)

        # 1. Single shared Vesin neighbor list for both Lennard-Jones and real-space Ewald
        i_idx, j_idx, distances = self.neighbor_calculator.compute(
            points=positions,
            box=cell,
            periodic=True,
            quantities="ijd",
        )

        need_atomic = "energies" in properties
        use_parallel = len(i_idx) >= self.parallel_pair_threshold
        n_chunks = get_num_threads()

        atomic_e_ev = np.empty(len(positions), dtype=np.float64)

        # 2. Fused real-space pass: Lennard-Jones (eV) + Ewald real-space (internal units)
        if need_atomic:
            if use_parallel:
                u_lj_ev, u_real, atomic_e_ev = _compute_real_fused_atomic_parallel(
                    i_idx,
                    j_idx,
                    distances,
                    atom_types,
                    charges,
                    self.A_table,
                    self.B_table,
                    self.shift_table,
                    self.shifted,
                    self.vdw_cutoff,
                    self.coulomb_cutoff,
                    self.alpha,
                    _EV_A_PER_E2,
                    n_chunks,
                )
            else:
                u_lj_ev, u_real, atomic_e_ev = _compute_real_fused_atomic_serial(
                    i_idx,
                    j_idx,
                    distances,
                    atom_types,
                    charges,
                    self.A_table,
                    self.B_table,
                    self.shift_table,
                    self.shifted,
                    self.vdw_cutoff,
                    self.coulomb_cutoff,
                    self.alpha,
                    _EV_A_PER_E2,
                )
        else:
            if use_parallel:
                u_lj_ev, u_real = _compute_real_fused_total_parallel(
                    i_idx,
                    j_idx,
                    distances,
                    atom_types,
                    charges,
                    self.A_table,
                    self.B_table,
                    self.shift_table,
                    self.shifted,
                    self.vdw_cutoff,
                    self.coulomb_cutoff,
                    self.alpha,
                )
            else:
                u_lj_ev, u_real = _compute_real_fused_total_serial(
                    i_idx,
                    j_idx,
                    distances,
                    atom_types,
                    charges,
                    self.A_table,
                    self.B_table,
                    self.shift_table,
                    self.shifted,
                    self.vdw_cutoff,
                    self.coulomb_cutoff,
                    self.alpha,
                )

        # 3. Reciprocal-space, self-energy, and neutralizing background terms
        nz_mask = charges != 0.0
        if np.any(nz_mask):
            if self._cached_cell is None or not np.allclose(
                cell, self._cached_cell, rtol=1e-12, atol=1e-12
            ):
                self._tune_ewald_parameters(cell)

            if np.all(nz_mask):
                pos_q, q_nz = positions, charges
            else:
                pos_q = np.ascontiguousarray(positions[nz_mask])
                q_nz = np.ascontiguousarray(charges[nz_mask])

            nx, ny, nz = self.grid_limits
            self_prefactor = -(self.alpha / math.sqrt(math.pi))
            bg_prefactor = -(math.pi / (2.0 * self.alpha * self.alpha * self.volume))  # type: ignore
            q_net = float(np.sum(q_nz))
            u_bg = bg_prefactor * (q_net * q_net)

            if need_atomic:
                u_recip, atomic_recip = _compute_ewald_recip_atomic(
                    pos_q,
                    q_nz,
                    self.recip_cell,
                    nx,
                    ny,
                    nz,
                    self._hk_h,
                    self._hk_k,
                    self._hk_offsets,
                    self._l_indices,
                    self._k_weights,
                    n_chunks,
                )
                atomic_self = self_prefactor * (q_nz * q_nz)
                atomic_bg = (bg_prefactor * q_net) * q_nz
                u_self = float(np.sum(atomic_self))
                atomic_e_ev[nz_mask] += (atomic_recip + atomic_self + atomic_bg) * _EV_A_PER_E2
            else:
                u_recip = _compute_ewald_recip_total(
                    pos_q,
                    q_nz,
                    self.recip_cell,
                    nx,
                    ny,
                    nz,
                    self._hk_h,
                    self._hk_k,
                    self._hk_offsets,
                    self._l_indices,
                    self._k_weights,
                )
                u_self = self_prefactor * float(np.dot(q_nz, q_nz))

            u_coul_ev = (u_real + u_recip + u_self + u_bg) * _EV_A_PER_E2
        else:
            u_coul_ev = 0.0

        total_energy_ev = u_lj_ev + u_coul_ev

        self.results["energy"] = total_energy_ev
        self.results["lennard_jones_energy"] = u_lj_ev
        self.results["electrostatic_energy"] = u_coul_ev
        if need_atomic:
            self.results["energies"] = atomic_e_ev
