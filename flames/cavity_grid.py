"""Cavity-bias 3D voxel discretization for Grand Canonical Monte Carlo (GCMC).

This module partitions the periodic unit cell of a porous crystalline framework
(e.g., MOFs, zeolites, COFs) into a uniform 3D grid of equal-volume voxels and
classifies each voxel as *accessible* (clash-free) or *non-accessible* (blocked
by host atoms).

Theoretical Background
----------------------
In standard Grand Canonical Monte Carlo (GCMC), trial molecule insertions are
proposed uniformly across the entire unit cell volume :math:`V`. In dense
microporous materials or close to saturated conditions, most trial insertions
overlap with framework or adsorbate atoms and are immediately rejected, slowing
convergence.

In **cavity-bias GCMC** [1], the unit cell is partitioned into a
static accessible subspace :math:`V_{\\text{acc}} = P_{\\text{cav}} V` and a
blocked subspace :math:`V \\setminus V_{\\text{acc}}`, where
:math:`P_{\\text{cav}} = N_{\\text{acc}} / N_{\\text{total}}` is the accessible
volume fraction (porosity). Trial insertions are drawn uniformly only from
:math:`V_{\\text{acc}}`, boosting the proposal density by :math:`1 / P_{\\text{cav}}`.
To satisfy microscopic reversibility (detailed balance):

1. Insertion acceptance probabilities are multiplied by :math:`P_{\\text{cav}}`.
2. Deletion moves check whether the chosen molecule resides inside
   :math:`V_{\\text{acc}}` via :meth:`Cavity.is_accessible`. If a previous
   translation/rotation move carried the molecule into a blocked voxel, its
   reverse insertion probability is zero, so deletion must be rejected.
3. Trial positions must be sampled continuously within each voxel
   (``jitter=True``) so insertion moves can reverse continuous translations.

[1] Mihaly Mezei (1980) A cavity-biased (T, V, μ) Monte Carlo method for the computer
simulation of fluids, Molecular Physics: An International Journal at the Interface Between
Chemistry and Physics, 40:4, 901-906

Crystallographic Convention
---------------------------
Following ASE conventions, all 3D coordinates are **row vectors**. The unit
cell matrix :math:`\\mathbf{H} \\in \\mathbb{R}^{3 \\times 3}` stores the lattice
vectors :math:`\\mathbf{a}, \\mathbf{b}, \\mathbf{c}` as its rows, so fractional
coordinates :math:`\\mathbf{f} \\in [0, 1)^3` map to Cartesian coordinates via:

.. math::
    \\mathbf{r} = \\mathbf{f} \\mathbf{H}, \\qquad
    \\mathbf{f} = \\mathbf{r} \\mathbf{H}^{-1}
"""

from __future__ import annotations

import math

import ase
import numpy as np
from numba import njit
from numpy.typing import ArrayLike, NDArray

from flames.utilities import get_atomic_radii

# Type aliases for clarity and static type checking with mypy
Float64Array = NDArray[np.float64]
Int64Array = NDArray[np.int64]
FlatIndexArray = NDArray[np.int32] | NDArray[np.int64]
BoolArray = NDArray[np.bool_]


@njit(cache=True)
def _stamp_exclusion_spheres(
    frac_atoms: Float64Array,
    cutoffs: Float64Array,
    n_bins: Int64Array,
    gram: Float64Array,
    inv_col_norms: Float64Array,
) -> BoolArray:
    """Stamp periodic exclusion spheres via analytical z-chord solving.

    Theoretical Background
    ----------------------
    In row-vector fractional coordinates, the squared Euclidean distance
    between a voxel center and an atom separated by fractional displacement
    :math:`\\Delta \\mathbf{f} = (u, v, w)` is governed by the crystallographic
    **metric tensor** :math:`\\mathbf{G} = \\mathbf{H}\\mathbf{H}^\\top`:

    .. math::
        \\|\\Delta \\mathbf{r}\\|^2
        = \\Delta \\mathbf{f} \\mathbf{G} \\Delta \\mathbf{f}^\\top
        = g_{00} u^2 + g_{11} v^2 + g_{22} w^2
          + 2 g_{01} u v + 2 g_{02} u w + 2 g_{12} v w

    Rather than testing every 3D voxel in a bounding box (:math:`O(R^3/h^3)`
    distance evaluations), we hold :math:`(u, v)` fixed along each grid
    column :math:`(i, j)` and rewrite the sphere condition
    :math:`\\|\\Delta \\mathbf{r}\\|^2 \\le r^2` as a 1D quadratic inequality
    in :math:`w`:

    .. math::
        g_{22} w^2 + 2 b' w + (c_{xy} - r^2) \\le 0

    where :math:`b' = g_{02} u + g_{12} v` and
    :math:`c_{xy} = g_{00} u^2 + g_{11} v^2 + 2 g_{01} u v`.
    Because :math:`\\mathbf{G}` is positive definite,
    :math:`g_{22} = \\|\\mathbf{c}\\|^2 > 0`, so the parabola opens upward.
    Whenever the reduced discriminant
    :math:`\\Delta' = b'^2 - g_{22}(c_{xy} - r^2) \\ge 0`, the sphere intersects
    the ray along the closed interval:

    .. math::
        w \\in \\left[\\frac{-b' - \\sqrt{\\Delta'}}{g_{22}},\\;
                      \\frac{-b' + \\sqrt{\\Delta'}}{g_{22}}\\right]

    Converting :math:`[w_{\\min}, w_{\\max}]` to integer grid indices yields
    the exact blocked chord ``[k_lo, k_hi]``, reducing floating-point work
    to :math:`O(R^2 / h^2)` and enabling contiguous C-order writes along ``z``.

    Parameters
    ----------
    frac_atoms : ndarray of float64, shape (N_atoms, 3)
        Wrapped fractional atomic coordinates in ``[0, 1)``.
    cutoffs : ndarray of float64, shape (N_atoms,)
        Per-atom exclusion radius ``atom_vdw_radius + probe_radius`` in Angstroms.
    n_bins : ndarray of int64, shape (3,)
        Number of grid subdivisions ``(nx, ny, nz)`` along each lattice vector.
    gram : ndarray of float64, shape (3, 3)
        Metric tensor :math:`\\mathbf{G} = \\mathbf{H}\\mathbf{H}^\\top`.
    inv_col_norms : ndarray of float64, shape (3,)
        Euclidean norms of the columns of :math:`\\mathbf{H}^{-1}`, equal to
        :math:`1 / h_d` where :math:`h_d` is the perpendicular height of the
        unit cell along axis :math:`d`.

    Returns
    -------
    mask : ndarray of bool, shape (nx, ny, nz)
        3D boolean mask where ``True`` indicates an accessible voxel and
        ``False`` indicates a voxel inside at least one exclusion sphere.
    """
    nx, ny, nz = n_bins[0], n_bins[1], n_bins[2]
    mask = np.ones((nx, ny, nz), dtype=np.bool_)

    # Unpack symmetric metric tensor entries into scalar registers
    g00, g01, g02 = gram[0, 0], gram[0, 1], gram[0, 2]
    g11, g12, g22 = gram[1, 1], gram[1, 2], gram[2, 2]
    inv_g22 = 1.0 / g22
    inv_nx = 1.0 / nx
    inv_ny = 1.0 / ny

    for a in range(frac_atoms.shape[0]):
        r = cutoffs[a]
        if r <= 0.0:
            continue
        r2 = r * r
        fx, fy, fz = frac_atoms[a, 0], frac_atoms[a, 1], frac_atoms[a, 2]

        # Exact fractional bounding excursion along axes 0 and 1:
        # By Cauchy-Schwarz, |df_d| = |dr . (H^-1)_{:, d}| <= r * ||(H^-1)_{:, d}||.
        dfx = r * inv_col_norms[0]
        dfy = r * inv_col_norms[1]

        # Voxel center index i sits at fractional coordinate (i + 0.5) / n_bins.
        # Solve fx - dfx <= (i + 0.5) / nx <= fx + dfx for integer bounds [lo, hi].
        # Bounds may fall outside [0, n - 1] when spheres cross cell faces or
        # wrap across multiple periodic images in small/skewed triclinic cells.
        lo_x = math.ceil((fx - dfx) * nx - 0.5)
        hi_x = math.floor((fx + dfx) * nx - 0.5)
        lo_y = math.ceil((fy - dfy) * ny - 0.5)
        hi_y = math.floor((fy + dfy) * ny - 0.5)

        for i in range(lo_x, hi_x + 1):
            # Python/Numba floor-modulo guarantees ix in [0, nx - 1]
            ix = i % nx
            u = (i + 0.5) * inv_nx - fx  # Unwrapped fractional displacement along a
            u2_g00 = g00 * u * u
            two_g01_u = 2.0 * g01 * u
            g02_u = g02 * u

            for j in range(lo_y, hi_y + 1):
                iy = j % ny
                v = (j + 0.5) * inv_ny - fy  # Unwrapped fractional displacement along b

                # Evaluate quadratic coefficients for the z-ray fixed at (u, v)
                base_xy = u2_g00 + g11 * v * v + two_g01_u * v
                half_c = g02_u + g12 * v

                # Reduced discriminant: if negative, the ray misses the sphere entirely
                disc = half_c * half_c - g22 * (base_xy - r2)
                if disc < 0.0:
                    continue

                # Exact fractional w-interval inside the exclusion sphere
                sqrt_d = math.sqrt(disc)
                w_min = (-half_c - sqrt_d) * inv_g22
                w_max = (-half_c + sqrt_d) * inv_g22

                # Convert continuous [fz + w_min, fz + w_max] to discrete z-voxel indices
                k_lo = math.ceil((fz + w_min) * nz - 0.5)
                k_hi = math.floor((fz + w_max) * nz - 0.5)
                if k_lo > k_hi:
                    continue

                # Stamp the blocked chord onto the periodic z-column in C-contiguous slices
                if k_hi - k_lo + 1 >= nz:
                    # Chord spans at least one full unit cell length along c
                    mask[ix, iy, :] = False
                else:
                    lo_m = k_lo % nz
                    hi_m = k_hi % nz
                    if lo_m <= hi_m:
                        # Single contiguous segment inside [0, nz - 1]
                        mask[ix, iy, lo_m : hi_m + 1] = False
                    else:
                        # Chord crosses the periodic z-boundary: split into two slices
                        mask[ix, iy, lo_m:] = False
                        mask[ix, iy, : hi_m + 1] = False

    return mask


class CavityGrid:
    """Discretizes a periodic porous framework into accessible 3D voxels.

    Divides the unit cell into :math:`N_x \\times N_y \\times N_z` identical
    parallelepiped voxels of equal volume :math:`V_{\\text{cell}} / (N_x N_y N_z)`
    and classifies each voxel by testing periodic van der Waals overlaps between
    a spherical probe at the voxel center and every framework atom.

    To minimize RAM overhead on fine grids, only the 3D boolean mask (1 byte per
    voxel) and a 1D array of flat C-order accessible voxel indices (4 bytes per
    accessible voxel in ``int32``) are stored eagerly. Full ``(K, 3)`` Cartesian
    coordinate arrays are materialized lazily via properties.

    Parameters
    ----------
    framework : ase.Atoms
        Host porous framework. Must define a non-degenerate 3D unit cell
        (``cell.rank == 3``). Periodic boundary conditions are enforced on an
        internal copy; the input ``Atoms`` object is not modified.
    probe_radius : float, default=1.2
        Radius of the spherical probe molecule in Angstroms (e.g., ``1.2`` Å for
        :math:`\\text{H}_2`, ``1.65`` Å for :math:`\\text{CO}_2`, ``1.82`` Å for
        :math:`\\text{N}_2`).
    spacing : float, default=0.25
        Target grid spacing along each lattice vector in Angstroms. The actual
        bin count along axis :math:`d` is
        :math:`N_d = \\max(1, \\lceil \\|\\mathbf{h}_d\\| / \\text{spacing} \\rceil)`.

    Attributes
    ----------
    framework : ase.Atoms
        Internal copy of the host structure with 3D PBC enabled and wrapped atoms.
    cell_matrix : ndarray of float64, shape (3, 3)
        Unit cell matrix :math:`\\mathbf{H}` whose rows are the lattice vectors.
    n_bins : ndarray of int64, shape (3,)
        Number of voxel subdivisions ``(nx, ny, nz)`` along each lattice vector.
    voxel_vectors : ndarray of float64, shape (3, 3)
        Row vectors defining the edges of a single grid voxel,
        :math:`\\mathbf{H}_d / N_d`.
    total_voxels : int
        Total number of voxels in the unit cell (``nx * ny * nz``).
    accessible_mask : ndarray of bool, shape (nx, ny, nz)
        3D boolean grid where ``True`` marks an accessible voxel and ``False``
        marks a blocked voxel.
    accessible_indices : ndarray of int32 or int64, shape (K,)
        Compact 1D C-order flat indices of all accessible voxels. Automatically
        promotes from ``int32`` to ``int64`` if ``total_voxels > 2**31 - 1``.

    Raises
    ------
    ValueError
        If ``framework`` does not have a 3D cell, or if ``spacing <= 0``, ``probe_radius < 0``.
    """

    def __init__(
        self,
        framework: ase.Atoms,
        vdw_radii: list[float] | Float64Array,
        probe_radius: float = 1.2,
        spacing: float = 0.1,
    ) -> None:
        # Validate inputs before allocating any grid memory
        if framework.cell.rank != 3:
            raise ValueError(
                "`framework` must have a 3D unit cell with non-zero volume."
            )
        if spacing <= 0.0:
            raise ValueError("`spacing` must be strictly positive.")
        if probe_radius < 0.0:
            raise ValueError("`probe_radius` must be non-negative.")

        # Enforce 3D PBC on a defensive copy so wrap() brings all atoms into [0, 1)^3
        self.framework: ase.Atoms = framework.copy()
        self.framework.set_pbc(True)  # type: ignore
        self.framework.wrap()  # type: ignore

        # Precompute crystallographic matrices:
        #  - cell_matrix (H): rows are lattice vectors (a, b, c)
        #  - _inv_cell (H^-1): maps Cartesian -> fractional coordinates
        #  - _inv_cell_col_norms: ||(H^-1)_{:, d}|| = 1 / perpendicular_height_d
        #  - _gram (G = H @ H.T): metric tensor for fractional squared distances
        self.cell_matrix: Float64Array = np.ascontiguousarray(
            self.framework.cell.array, dtype=np.float64
        )
        self._inv_cell: Float64Array = np.linalg.inv(self.cell_matrix)  # type: ignore
        self._inv_cell_col_norms: Float64Array = np.linalg.norm(self._inv_cell, axis=0)
        self._gram: Float64Array = np.ascontiguousarray(
            self.cell_matrix @ self.cell_matrix.T, dtype=np.float64
        )

        self.probe_radius: float = float(probe_radius)
        self.spacing: float = float(spacing)
        self.vdw_radii: Float64Array = get_atomic_radii(self.framework, vdw_radii=vdw_radii)  # type: ignore

        # Determine uniform grid resolution along each lattice vector
        cell_lengths: Float64Array = np.linalg.norm(self.cell_matrix, axis=1)
        self.n_bins: Int64Array = np.maximum(
            np.ceil(cell_lengths / self.spacing).astype(np.int64), 1
        )
        self._nx: int = int(self.n_bins[0])
        self._ny: int = int(self.n_bins[1])
        self._nz: int = int(self.n_bins[2])
        self._inv_nx: float = 1.0 / self._nx
        self._inv_ny: float = 1.0 / self._ny
        self._inv_nz: float = 1.0 / self._nz

        self.voxel_vectors: Float64Array = self.cell_matrix / self.n_bins[:, None]
        self.total_voxels: int = self._nx * self._ny * self._nz

        # Stamp exclusion spheres onto the 3D grid via compiled Numba kernel
        self.accessible_mask: BoolArray = self._compute_accessibility_mask()

        # Extract compact flat indices (4 bytes/voxel in int32 vs 24 bytes in float64)
        idx_dtype = (
            np.int32 if self.total_voxels <= np.iinfo(np.int32).max else np.int64
        )
        self.accessible_indices: FlatIndexArray = np.flatnonzero(self.accessible_mask).astype(idx_dtype) # type: ignore

    def _compute_accessibility_mask(self) -> BoolArray:
        """Prepare atomic inputs and run the Numba sphere-stamping kernel.

        Returns
        -------
        mask : ndarray of bool, shape (nx, ny, nz)
            Boolean grid where ``True`` denotes an accessible voxel.

        Raises
        ------
        ValueError
            If any atom produces a negative effective exclusion radius.
        """
        if len(self.framework) == 0:
            return np.ones((self._nx, self._ny, self._nz), dtype=bool)

        atom_radii = self.vdw_radii
        cutoffs: Float64Array = np.ascontiguousarray(
            atom_radii + self.probe_radius, dtype=np.float64
        )
        if np.any(cutoffs < 0.0):
            raise ValueError(
                "Effective exclusion radii (atom_radius + probe_radius) must be non-negative."
            )

        frac_atoms: Float64Array = np.ascontiguousarray(
            self.framework.get_scaled_positions(wrap=True), dtype=np.float64
        )

        return _stamp_exclusion_spheres(
            frac_atoms, cutoffs, self.n_bins, self._gram, self._inv_cell_col_norms
        )

    def _flat_indices_to_cartesian(
        self, flat_indices: NDArray[np.integer]
    ) -> Float64Array:
        """Convert 1D C-order flat voxel indices into Cartesian voxel centers.

        A voxel at integer indices :math:`(i_x, i_y, i_z)` has flat C-order index
        :math:`\\text{idx} = (i_x N_y + i_y) N_z + i_z` and fractional center
        :math:`((i_x + 0.5)/N_x,\\; (i_y + 0.5)/N_y,\\; (i_z + 0.5)/N_z)`.

        Parameters
        ----------
        flat_indices : ndarray of integer, shape (M,)
            1D array of C-order flat indices into ``accessible_mask``.

        Returns
        -------
        coords : ndarray of float64, shape (M, 3)
            Cartesian coordinates of the corresponding voxel centers in Angstroms.
        """
        if flat_indices.size == 0:
            return np.empty((0, 3), dtype=np.float64)

        ix, iy, iz = np.unravel_index(flat_indices, (self._nx, self._ny, self._nz))

        # Convert voxel indices to fractional coordinates of the voxel centers
        frac = np.column_stack(
            (
                (ix + 0.5) * self._inv_nx,
                (iy + 0.5) * self._inv_ny,
                (iz + 0.5) * self._inv_nz,
            )
        )

        return frac @ self.cell_matrix

    @property
    def n_accessible(self) -> int:
        """int : Number of accessible voxels in the unit cell."""
        return int(self.accessible_indices.size)

    @property
    def porosity_fraction(self) -> float:
        """float : Accessible volume fraction :math:`P_{\\text{cav}} \\in [0, 1]`.

        Because all voxels are congruent parallelepipeds of identical volume,
        the volume ratio :math:`V_{\\text{acc}} / V_{\\text{cell}}` equals the
        count ratio :math:`N_{\\text{acc}} / N_{\\text{total}}`. This factor
        enters directly into the cavity-bias GCMC insertion/deletion acceptance
        probabilities.
        """
        if self.total_voxels == 0:
            return 0.0
        return self.accessible_indices.size / self.total_voxels

    @property
    def accessible_voxels(self) -> Float64Array:
        """ndarray of float64, shape (K, 3) : Cartesian centers of accessible voxels.

        Computed lazily from ``accessible_indices`` so Monte Carlo runs do not
        keep large coordinate arrays resident in RAM.
        """
        return self._flat_indices_to_cartesian(self.accessible_indices)

    @property
    def non_accessible_voxels(self) -> Float64Array:
        """ndarray of float64, shape (M - K, 3) : Cartesian centers of blocked voxels.

        Computed lazily on access (primarily intended for visualization or debugging).
        """
        return self._flat_indices_to_cartesian(np.flatnonzero(~self.accessible_mask))

    def is_accessible(self, position: ArrayLike) -> bool | BoolArray:
        """Check in :math:`O(1)` time whether Cartesian point(s) lie in accessible voxels.

        Theoretical Background
        ----------------------
        In cavity-bias GCMC, trial insertions only target :math:`V_{\\text{acc}}`.
        During a **deletion** move on an existing adsorbate at position
        :math:`\\mathbf{r}`, detailed balance requires checking whether
        :math:`\\mathbf{r} \\in V_{\\text{acc}}`:

        * If ``True``, the deletion may proceed with the standard cavity-bias
          acceptance ratio (containing :math:`1 / P_{\\text{cav}}`).
        * If ``False``, the reverse insertion probability is strictly zero, so
          the deletion move **must be rejected immediately**.

        Parameters
        ----------
        position : array_like, shape (3,) or (N, 3)
            Cartesian coordinate(s) in Angstroms. Arbitrary periodic images are
            automatically wrapped into the primary unit cell.

        Returns
        -------
        accessible : bool or ndarray of bool
            Scalar ``bool`` when ``position`` has shape ``(3,)``, or a 1D boolean
            array of shape ``(N,)`` when ``position`` has shape ``(N, 3)``.

        Raises
        ------
        ValueError
            If ``position`` does not have shape ``(3,)`` or ``(N, 3)``.
        """
        pos: Float64Array = np.asarray(position, dtype=np.float64)
        if pos.shape[-1] != 3 or pos.ndim not in (1, 2):
            raise ValueError("`position` must have shape (3,) or (N, 3).")

        # Map Cartesian -> wrapped fractional coordinates in [0, 1)
        frac = (pos @ self._inv_cell) % 1.0

        # Scale to grid indices. The trailing `% self.n_bins` protects against
        # IEEE-754 edge cases where `(-1e-17) % 1.0` rounds up to `1.0`.
        idx = np.floor(frac * self.n_bins).astype(np.int64) % self.n_bins

        # If the input was a single point, return a scalar boolean; otherwise return a 1D boolean array
        if pos.ndim == 1:
            return bool(self.accessible_mask[idx[0], idx[1], idx[2]])
        
        return self.accessible_mask[idx[..., 0], idx[..., 1], idx[..., 2]]

    def get_random_accessible_voxel(
        self,
        rnd_generator: np.random.Generator,
        jitter: bool = True,
    ) -> Float64Array:
        """Draw a uniform random position from the accessible subspace in :math:`O(1)` time.

        Theoretical Background
        ----------------------
        Because every voxel has equal volume, picking an accessible voxel
        uniformly at random (probability :math:`1 / N_{\\text{acc}}`) and then
        sampling uniformly within that voxel's fractional bounds
        :math:`[i_d / N_d,\\; (i_d + 1) / N_d)` generates an exact uniform
        continuous distribution over :math:`V_{\\text{acc}}` with probability
        density :math:`1 / V_{\\text{acc}} = 1 / (P_{\\text{cav}} V_{\\text{cell}})`.

        Setting ``jitter=False`` converts the proposal distribution onto
        discrete grid centers (Dirac deltas), which breaks microscopic
        reversibility when combined with continuous translation moves; keep
        ``jitter=True`` for GCMC simulations.

        Parameters
        ----------
        rnd_generator : numpy.random.Generator
            NumPy random generator instance (e.g., ``np.random.default_rng(seed)``)
            for reproducible sampling.
        jitter : bool, default=True
            If ``True``, samples a continuous position uniformly inside the
            selected voxel.
            If ``False``, returns the exact voxel center. False should 
            only be used for debugging or visualization, as it breaks microscopic
            reversibility when combined with continuous translation moves.

        Returns
        -------
        point : ndarray of float64, shape (3,)
            Cartesian coordinates ``(x, y, z)`` in Angstroms inside an accessible
            voxel.

        Raises
        ------
        RuntimeError
            If no accessible voxels exist (``n_accessible == 0``).
        """
        n_acc = self.accessible_indices.size
        if n_acc == 0:
            raise RuntimeError(
                "No accessible voxels available. Try reducing `probe_radius`."
            )

        # Pick one accessible voxel uniformly in O(1) time
        flat_idx: int = int(self.accessible_indices[rnd_generator.integers(0, n_acc)])

        # Unravel C-order flat index: flat_idx = (ix * ny + iy) * nz + iz
        iz = flat_idx % self._nz
        rem = flat_idx // self._nz
        iy = rem % self._ny
        ix = rem // self._ny

        # Sample a point inside the voxel. The default offset is the voxel center.
        off = np.array((0.5, 0.5, 0.5), dtype=np.float64)

        # Use a small random offset to sample continuously inside the voxel
        if jitter:
            # Small interior margin (eps) guarantees that transforming
            # frac -> Cartesian -> frac in `is_accessible()` never crosses
            # a voxel face due to floating-point rounding.
            eps = 1e-12
            off = rnd_generator.uniform(eps, 1.0 - eps, size=3)

        # Sample fractional coordinates inside voxel (ix, iy, iz)
        frac = np.array(
            (
                (ix + off[0]) * self._inv_nx,
                (iy + off[1]) * self._inv_ny,
                (iz + off[2]) * self._inv_nz,
            ),
            dtype=np.float64,
        )

        # Transform fractional -> Cartesian with a single 3-vector matrix product
        return frac @ self.cell_matrix