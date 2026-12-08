import math

import numpy as np
from ase import units
from ase.calculators.calculator import Calculator, all_changes
from numba import get_num_threads, njit, prange
from vesin import NeighborList

_EV_A_PER_E2 = units.Hartree * units.Bohr


@njit(fastmath=True, parallel=False, cache=True)
def _compute_ewald_real_total_serial(distances, i_idx, j_idx, charges, alpha) -> float:
    r"""
    Evaluates the total real-space Ewald energy serially using exact pair distances from Vesin.

    The real-space contribution represents the short-range interaction of point charges
    screened by local Gaussian charge distributions, safely truncated at :math:`r_c`:

    .. math::

        E_{\mathrm{real}} = \frac{1}{2} \sum_{i=1}^{N} \sum_{j=1}^{N} \sideset{}{'}\sum_{\mathbf{n}}
        \frac{q_i q_j \,\mathrm{erfc}\!\left(\alpha \vert\mathbf{r}_{ij} + \mathbf{n}\vert\right)}
        {\vert\mathbf{r}_{ij} + \mathbf{n}\vert}

    Because Vesin is configured with ``full_list=False``, each unique pair is visited once
    and neutral pairs (:math:`q_i q_j = 0`) bypass ``math.erfc``.

    Parameters
    ----------
    distances : np.ndarray
        1D array of interatomic distances for each unique pair within the cutoff.
    i_idx : np.ndarray
        1D array of indices for the first atom in each pair.
    j_idx : np.ndarray
        1D array of indices for the second atom in each pair.
    charges : np.ndarray
        1D ``float64`` array of atomic partial charges.
    alpha : float
        Ewald splitting parameter in :math:`\text{\AA}^{-1}`.

    Returns
    -------
    float
        Real-space Ewald energy contribution in internal Coulomb units.
    """
    u_real = 0.0
    for k in range(len(distances)):
        r = distances[k]
        if r > 1e-8:
            qq = charges[i_idx[k]] * charges[j_idx[k]]
            if qq != 0.0:
                u_real += qq * math.erfc(alpha * r) / r
    return u_real


@njit(fastmath=True, parallel=True, cache=True)
def _compute_ewald_real_total_parallel(distances, i_idx, j_idx, charges, alpha) -> float:
    r"""
    Evaluates the total real-space Ewald energy in parallel using exact pair distances from Vesin.

    Computes the same screened short-range Coulomb sum as
    :func:`_compute_ewald_real_total_serial`, distributed across worker threads via
    ``prange`` when the pair count exceeds the parallelization threshold.

    Parameters
    ----------
    distances : np.ndarray
        1D array of interatomic distances for each unique pair within the cutoff.
    i_idx : np.ndarray
        1D array of indices for the first atom in each pair.
    j_idx : np.ndarray
        1D array of indices for the second atom in each pair.
    charges : np.ndarray
        1D ``float64`` array of atomic partial charges.
    alpha : float
        Ewald splitting parameter in :math:`\text{\AA}^{-1}`.

    Returns
    -------
    float
        Real-space Ewald energy contribution in internal Coulomb units.
    """
    u_real = 0.0
    for k in prange(len(distances)):
        r = distances[k]
        if r > 1e-8:
            qq = charges[i_idx[k]] * charges[j_idx[k]]
            if qq != 0.0:
                u_real += qq * math.erfc(alpha * r) / r
    return u_real


@njit(fastmath=True, parallel=False, cache=True)
def _compute_ewald_real_atomic_serial(
    distances, i_idx, j_idx, charges, alpha
) -> tuple[float, np.ndarray]:
    r"""
    Evaluates total and per-atom real-space Ewald energies serially.

    Splits each unique pair interaction equally between atoms :math:`i` and :math:`j`.

    Parameters
    ----------
    distances : np.ndarray
        1D array of interatomic distances for each unique pair within the cutoff.
    i_idx : np.ndarray
        1D array of indices for the first atom in each pair.
    j_idx : np.ndarray
        1D array of indices for the second atom in each pair.
    charges : np.ndarray
        1D ``float64`` array of atomic partial charges.
    alpha : float
        Ewald splitting parameter in :math:`\text{\AA}^{-1}`.

    Returns
    -------
    tuple[float, np.ndarray]
        Total real-space Ewald energy and 1D per-atom real-space energies in internal
        Coulomb units.
    """
    u_real = 0.0
    atomic_real = np.zeros(len(charges), dtype=np.float64)

    for k in range(len(distances)):
        r = distances[k]
        if r > 1e-8:
            i = i_idx[k]
            j = j_idx[k]
            qq = charges[i] * charges[j]
            if qq != 0.0:
                u = qq * math.erfc(alpha * r) / r
                u_real += u
                u_half = 0.5 * u
                atomic_real[i] += u_half
                atomic_real[j] += u_half

    return u_real, atomic_real


@njit(fastmath=True, parallel=True, cache=True)
def _compute_ewald_real_atomic_parallel(
    distances, i_idx, j_idx, charges, alpha, n_chunks
) -> tuple[float, np.ndarray]:
    r"""
    Evaluates total and per-atom real-space Ewald energies in parallel without data races.

    Partitions the pair list into ``n_chunks`` contiguous slices processed via ``prange``.
    Each chunk accumulates into its own row of ``local_energies`` ``(n_chunks, n_atoms)``,
    avoiding write races and preserving Numba disk caching.

    Parameters
    ----------
    distances : np.ndarray
        1D array of interatomic distances for each unique pair within the cutoff.
    i_idx : np.ndarray
        1D array of indices for the first atom in each pair.
    j_idx : np.ndarray
        1D array of indices for the second atom in each pair.
    charges : np.ndarray
        1D ``float64`` array of atomic partial charges.
    alpha : float
        Ewald splitting parameter in :math:`\text{\AA}^{-1}`.
    n_chunks : int
        Number of parallel partitions (typically ``numba.get_num_threads()``).

    Returns
    -------
    tuple[float, np.ndarray]
        Total real-space Ewald energy and 1D per-atom real-space energies in internal
        Coulomb units.
    """
    n_pairs = len(distances)
    n_atoms = len(charges)
    local_energies = np.zeros((n_chunks, n_atoms), dtype=np.float64)
    u_real = 0.0

    for c in prange(n_chunks):
        start = (c * n_pairs) // n_chunks
        end = ((c + 1) * n_pairs) // n_chunks
        chunk_real = 0.0

        for k in range(start, end):
            r = distances[k]
            if r > 1e-8:
                i = i_idx[k]
                j = j_idx[k]
                qq = charges[i] * charges[j]
                if qq != 0.0:
                    u = qq * math.erfc(alpha * r) / r
                    chunk_real += u
                    u_half = 0.5 * u
                    local_energies[c, i] += u_half
                    local_energies[c, j] += u_half

        u_real += chunk_real

    atomic_real = np.zeros(n_atoms, dtype=np.float64)
    for c in range(n_chunks):
        for a in range(n_atoms):
            atomic_real[a] += local_energies[c, a]

    return u_real, atomic_real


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
    entries are populated via complex conjugation.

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


class Ewald(Calculator):
    r"""
    Custom Ewald calculator for periodic Coulomb interactions, optimized with Vesin and Numba.

    The Ewald summation method resolves the conditionally convergent periodic Coulomb series
    by partitioning it into rapidly converging short- and long-range sums via a screening
    parameter :math:`\alpha`:

    .. math::

        \frac{1}{r} = \frac{\mathrm{erfc}(\alpha r)}{r} + \frac{\mathrm{erf}(\alpha r)}{r}

    Separating the total electrostatic energy into real-space, reciprocal-space, self-energy,
    and neutralizing background plasma terms gives:

    .. math::

        E_{\mathrm{electrostatic}} = E_{\mathrm{real}} + E_{\mathrm{recip}} + E_{\mathrm{self}} + E_{\mathrm{bg}}

    The real-space sum uses a cached Vesin neighbor list, while the reciprocal-space sum
    uses a cached half-space spherical :math:`\mathbf{k}`-vector plan and separable complex
    exponentials in Numba.

    Parameters
    ----------
    cutoff : float, optional
        Cutoff distance for the real-space Ewald sum in Angstroms.
        Default is ``12.0``.
    precision : float, optional
        Desired Ewald summation precision, controlling :math:`\alpha` and :math:`k_{\max}`.
        Default is ``1e-6``.
    parallel_pair_threshold : int, optional
        Minimum number of real-space pairs required before dispatching to the
        multi-threaded real-space Numba kernel.
        Default is ``10000``.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.cutoff = float(self.parameters.get("cutoff", 12.0))  # type: ignore
        self.precision = float(self.parameters.get("precision", 1e-6))  # type: ignore
        self.parallel_pair_threshold = int(
            self.parameters.get("parallel_pair_threshold", 10_000)  # type: ignore
        )

        self.implemented_properties = ["energy", "energies", "electrostatic_energy"]

        # Cache cell-dependent parameters and k-space plan until the cell changes
        self._cached_cell: np.ndarray | None = None
        self.alpha: float = math.sqrt(-math.log(self.precision)) / self.cutoff
        self.grid_limits: tuple[int, int, int] = (1, 1, 1)
        self.recip_cell: np.ndarray | None = None
        self.volume: float | None = None

        # Precomputed half-space spherical k-space plan (CSR pencil layout)
        self._hk_h: np.ndarray | None = None
        self._hk_k: np.ndarray | None = None
        self._hk_offsets: np.ndarray | None = None
        self._l_indices: np.ndarray | None = None
        self._k_weights: np.ndarray | None = None

        # Initialize Vesin once; cell and positions are updated during calculate()
        self.neighbor_calculator = NeighborList(cutoff=self.cutoff, full_list=False)

    def _tune_ewald_parameters(self, cell: np.ndarray) -> None:
        r"""
        Tune Ewald reciprocal-space parameters and precompute the spherical half-space plan.

        Computes the cell volume, reciprocal lattice matrix :math:`\mathbf{B} = 2\pi(\mathbf{A}^{-1})^{\top}`,
        exact Miller index bounds valid for both orthorhombic and triclinic cells,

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
        Compute the periodic electrostatic energy and optional per-atom energies via Ewald summation.

        Evaluates the real-space, reciprocal-space, self-energy, and neutralizing background
        plasma corrections,

        .. math::

            E_{\mathrm{self}} = -\frac{\alpha}{\sqrt{\pi}} \sum_{i=1}^{N} q_i^2,
            \qquad
            E_{\mathrm{bg}} = -\frac{\pi}{2 \alpha^2 V} \left( \sum_{i=1}^{N} q_i \right)^2

        and converts the total energy from atomic Coulomb units (:math:`e^2 / \text{\AA}`)
        to electronvolts (eV).

        Parameters
        ----------
        atoms : ase.Atoms, optional
            Atomic structure on which to evaluate the electrostatic energy.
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
        need_atomic = "energies" in properties

        nz_mask = charges != 0.0
        if not np.any(nz_mask):
            self.results["energy"] = 0.0
            self.results["electrostatic_energy"] = 0.0
            if need_atomic:
                self.results["energies"] = np.zeros(len(charges), dtype=np.float64)
            return

        # Recalculate Ewald parameters and k-space plan only if the cell changes
        if self._cached_cell is None or not np.allclose(
            cell, self._cached_cell, rtol=1e-12, atol=1e-12
        ):
            self._tune_ewald_parameters(cell)

        # 1. Real Space: Vesin (C++) + Numba
        i_idx, j_idx, distances = self.neighbor_calculator.compute(
            points=positions,
            box=cell,
            periodic=True,
            quantities="ijd",
        )

        use_parallel = len(distances) >= self.parallel_pair_threshold
        n_chunks = max(1, get_num_threads())

        atomic_coul = None
        if need_atomic:
            if use_parallel:
                u_real, atomic_coul = _compute_ewald_real_atomic_parallel(
                    distances, i_idx, j_idx, charges, self.alpha, n_chunks
                )
            else:
                u_real, atomic_coul = _compute_ewald_real_atomic_serial(
                    distances, i_idx, j_idx, charges, self.alpha
                )
        else:
            if use_parallel:
                u_real = _compute_ewald_real_total_parallel(
                    distances, i_idx, j_idx, charges, self.alpha
                )
            else:
                u_real = _compute_ewald_real_total_serial(
                    distances, i_idx, j_idx, charges, self.alpha
                )

        # 2. Reciprocal Space, Self Energy, and Neutralizing Background Correction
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
            assert atomic_coul is not None
            atomic_coul[nz_mask] += atomic_recip + atomic_self + atomic_bg
            self.results["energies"] = atomic_coul * _EV_A_PER_E2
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

        total_energy_ev = (u_real + u_recip + u_self + u_bg) * _EV_A_PER_E2

        self.results["energy"] = total_energy_ev
        self.results["electrostatic_energy"] = total_energy_ev
