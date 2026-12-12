r"""
Incremental (single-molecule) energy differences for classical ``flames`` calculators.

Standard ASE energy evaluations compute the full system energy for every Monte Carlo trial
move, which scales as :math:`\mathcal{O}(N^2)` in real space and
:math:`\mathcal{O}(N N_k)` in reciprocal space. For a rigid adsorbate molecule :math:`M`
inserted into, deleted from, or moved within a rest system :math:`R`, only the
cross-interactions between :math:`M` and :math:`R` change:

.. math::

    \Delta E_{\mathrm{cross}}(M, R)
    = \Delta E_{\mathrm{LJ}}(M, R)
    + \Delta E_{\mathrm{real}}(M, R)
    + \Delta E_{\mathrm{recip}}(M, R)
    + \Delta E_{\mathrm{bg}}(M, R)

Because the total energy of the full system satisfies
:math:`E(R \cup M) = E(R) + E(M) + \Delta E_{\mathrm{cross}}(M, R)` with
:math:`E(M) = E_{\mathrm{ads}}`, the three GCMC move types reduce to:

* **Insertion:** :math:`E_{\mathrm{new}} = E_{\mathrm{old}} + E_{\mathrm{ads}} + \Delta E_{\mathrm{cross}}(M_{\mathrm{new}}, R)`
* **Deletion:** :math:`E_{\mathrm{new}} = E_{\mathrm{old}} - E_{\mathrm{ads}} - \Delta E_{\mathrm{cross}}(M_{\mathrm{old}}, R)`
* **Translation / Rotation / Reinsertion:** :math:`E_{\mathrm{new}} = E_{\mathrm{old}} + \Delta E_{\mathrm{cross}}(M_{\mathrm{new}}, R) - \Delta E_{\mathrm{cross}}(M_{\mathrm{old}}, R)`

The total reciprocal-space structure factor :math:`S(\mathbf{k})` and net charge
:math:`Q_{\mathrm{tot}}` are cached and updated in :math:`\mathcal{O}(n_M N_k)` on accepted
moves. Using the exact same Lennard-Jones lookup tables, half-space spherical
:math:`\mathbf{k}`-vector plan, Ewald :math:`\alpha`, cutoffs, and background correction
as :class:`~flames.calculators.lennard_jones.LennardJones`,
:class:`~flames.calculators.ewald.Ewald`, and
:class:`~flames.calculators.non_bonded.NonBonded`, the incremental energies match full
evaluations to floating-point round-off.
"""

from __future__ import annotations

import math
from typing import Any

import ase
import numpy as np
from ase import units
from ase.calculators.mixing import SumCalculator
from numba import njit, prange

from flames.calculators.ewald import Ewald, _build_phase_tables
from flames.calculators.lennard_jones import LennardJones
from flames.calculators.non_bonded import NonBonded

_EV_A_PER_E2: float = units.Hartree * units.Bohr


@njit(fastmath=True, parallel=True, cache=True)
def _cross_real_tables(
    mol_pos: np.ndarray,
    mol_types: np.ndarray,
    mol_q: np.ndarray,
    sys_pos: np.ndarray,
    sys_types: np.ndarray,
    sys_q: np.ndarray,
    include: np.ndarray,
    cell: np.ndarray,
    inv_cell: np.ndarray,
    A_table: np.ndarray,
    B_table: np.ndarray,
    shift_table: np.ndarray,
    rc_lj: float,
    rc_coul: float,
    alpha: float,
    shifted: bool,
    do_lj: bool,
    do_coul: bool,
) -> tuple[float, float]:
    r"""
    Evaluates the real-space Lennard-Jones and screened Coulomb cross-energies between a
    single molecule and the included atoms of the rest of the system.

    Applies the minimum-image convention in fractional coordinates (valid for both
    orthorhombic and triclinic cells with perpendicular widths :math:`\ge 2 r_c`) and
    accumulates:

    .. math::

        \Delta E_{\mathrm{LJ}} = \sum_{a \in M} \sum_{\substack{j \in R \\ r_{aj} \le r_c^{\mathrm{vdW}}}}
        \left( \frac{A_{t_a t_j}}{r_{aj}^{12}} - \frac{B_{t_a t_j}}{r_{aj}^{6}} - U_{\mathrm{shift}, t_a t_j} \right),
        \qquad
        \Delta E_{\mathrm{real}} = \sum_{a \in M} \sum_{\substack{j \in R \\ r_{aj} \le r_c^{\mathrm{coul}}}}
        \frac{q_a q_j \,\mathrm{erfc}(\alpha r_{aj})}{r_{aj}}

    Parameters
    ----------
    mol_pos : np.ndarray
        Contiguous ``(n_mol, 3)`` array of Cartesian coordinates of the molecule atoms.
    mol_types : np.ndarray
        1D ``int32`` array of Lennard-Jones type indices for the molecule atoms.
    mol_q : np.ndarray
        1D ``float64`` array of partial charges for the molecule atoms.
    sys_pos : np.ndarray
        Contiguous ``(N, 3)`` array of Cartesian coordinates of the cached system.
    sys_types : np.ndarray
        1D ``int32`` array of Lennard-Jones type indices for the cached system.
    sys_q : np.ndarray
        1D ``float64`` array of partial charges for the cached system.
    include : np.ndarray
        1D boolean mask of length ``N``; ``False`` excludes the molecule's own atoms.
    cell : np.ndarray
        The ``(3, 3)`` simulation cell matrix with lattice vectors as rows.
    inv_cell : np.ndarray
        Inverse of ``cell`` used to map Cartesian displacements to fractional coordinates.
    A_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{12}` coefficients in eV.
    B_table : np.ndarray
        2D lookup table of precomputed :math:`4\epsilon\sigma^{6}` coefficients in eV.
    shift_table : np.ndarray
        2D lookup table of Lennard-Jones potential shifts at ``rc_lj`` in eV.
    rc_lj : float
        Van der Waals cutoff radius in Angstroms.
    rc_coul : float
        Real-space Ewald cutoff radius in Angstroms.
    alpha : float
        Ewald splitting parameter in :math:`\text{\AA}^{-1}`.
    shifted : bool
        If ``True``, subtracts ``shift_table[t_a, t_j]`` from each Lennard-Jones pair.
    do_lj : bool
        Whether to evaluate Lennard-Jones interactions.
    do_coul : bool
        Whether to evaluate real-space Ewald interactions.

    Returns
    -------
    tuple[float, float]
        Cross Lennard-Jones energy in eV and cross real-space Ewald energy in internal
        Coulomb units (:math:`e^2 / \text{\AA}`).
    """
    n_sys = sys_pos.shape[0]
    n_mol = mol_pos.shape[0]
    rc_lj2 = rc_lj * rc_lj
    rc_coul2 = rc_coul * rc_coul

    e_lj = 0.0
    e_real = 0.0

    for j in prange(n_sys):
        if not include[j]:
            continue

        xj = sys_pos[j, 0]
        yj = sys_pos[j, 1]
        zj = sys_pos[j, 2]
        tj = sys_types[j]
        qj = sys_q[j]

        for a in range(n_mol):
            d0 = xj - mol_pos[a, 0]
            d1 = yj - mol_pos[a, 1]
            d2 = zj - mol_pos[a, 2]

            # Minimum-image convention in fractional coordinates
            s0 = d0 * inv_cell[0, 0] + d1 * inv_cell[1, 0] + d2 * inv_cell[2, 0]
            s1 = d0 * inv_cell[0, 1] + d1 * inv_cell[1, 1] + d2 * inv_cell[2, 1]
            s2 = d0 * inv_cell[0, 2] + d1 * inv_cell[1, 2] + d2 * inv_cell[2, 2]

            s0 -= round(s0)
            s1 -= round(s1)
            s2 -= round(s2)

            d0 = s0 * cell[0, 0] + s1 * cell[1, 0] + s2 * cell[2, 0]
            d1 = s0 * cell[0, 1] + s1 * cell[1, 1] + s2 * cell[2, 1]
            d2 = s0 * cell[0, 2] + s1 * cell[1, 2] + s2 * cell[2, 2]

            r2 = d0 * d0 + d1 * d1 + d2 * d2
            if r2 <= 1e-16:
                continue

            if do_lj and r2 <= rc_lj2:
                ta = mol_types[a]
                inv_r2 = 1.0 / r2
                inv_r6 = inv_r2 * inv_r2 * inv_r2
                u = inv_r6 * (A_table[ta, tj] * inv_r6 - B_table[ta, tj])
                if shifted:
                    u -= shift_table[ta, tj]
                e_lj += u

            if do_coul and r2 <= rc_coul2:
                qq = mol_q[a] * qj
                if qq != 0.0:
                    r = math.sqrt(r2)
                    e_real += qq * math.erfc(alpha * r) / r

    return e_lj, e_real


@njit(fastmath=True, parallel=True, cache=True)
def _structure_factor_halfspace(
    positions: np.ndarray,
    charges: np.ndarray,
    recip_cell: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
    hk_h: np.ndarray,
    hk_k: np.ndarray,
    hk_offsets: np.ndarray,
    l_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Evaluates the charge structure factor :math:`S(\mathbf{k})` over the cached half-space
    spherical :math:`\mathbf{k}`-vector plan.

    Computes

    .. math::

        S(\mathbf{k}) = \sum_{j=1}^{N} q_j e^{i \mathbf{k} \cdot \mathbf{r}_j},
        \qquad \mathbf{k} \in \mathcal{H}_+

    using separable 1D phase tables from :func:`~flames.calculators.ewald._build_phase_tables`
    and the CSR-grouped ``(h, k)`` pencil layout shared with :class:`Ewald` and
    :class:`NonBonded`.

    Parameters
    ----------
    positions : np.ndarray
        Contiguous ``(N, 3)`` array of charged atom coordinates.
    charges : np.ndarray
        Contiguous ``(N,)`` array of non-zero partial charges.
    recip_cell : np.ndarray
        The ``(3, 3)`` reciprocal lattice matrix with reciprocal vectors as rows.
    nx, ny, nz : int
        Maximum Miller index bounds along each reciprocal lattice axis.
    hk_h : np.ndarray
        1D ``int32`` array of :math:`h` indices for each non-empty ``(h, k)`` pencil.
    hk_k : np.ndarray
        1D ``int32`` array of shifted :math:`k + n_y` indices for each pencil.
    hk_offsets : np.ndarray
        CSR offset array mapping each pencil to its slice in ``l_indices``.
    l_indices : np.ndarray
        1D ``int32`` array of shifted :math:`l + n_z` indices for all valid half-space
        :math:`\mathbf{k}`-vectors.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Real and imaginary parts ``(s_re, s_im)`` of :math:`S(\mathbf{k})`, each of
        length ``len(l_indices)``.
    """
    n_k = len(l_indices)
    s_re = np.zeros(n_k, dtype=np.float64)
    s_im = np.zeros(n_k, dtype=np.float64)

    n_atoms = len(charges)
    if n_atoms == 0 or n_k == 0:
        return s_re, s_im

    ex_re, ex_im, ey_re, ey_im, ez_re, ez_im = _build_phase_tables(
        positions, charges, recip_cell, nx, ny, nz
    )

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
            s_re[m] = sr
            s_im[m] = si

    return s_re, s_im


class IncrementalClassical:
    r"""
    Exact single-molecule energy differences for classical ``flames`` calculators.

    Supports :class:`LennardJones`, :class:`Ewald`, :class:`NonBonded`, and
    :class:`~ase.calculators.mixing.SumCalculator` combinations thereof. Construct an
    instance via :meth:`from_model`, then call :meth:`insertion`, :meth:`deletion`, or
    :meth:`move` for each trial move and :meth:`commit` when a move is accepted.

    For reciprocal-space Ewald electrostatics over the half-space sphere
    :math:`\mathcal{H}_+`, writing :math:`S(\mathbf{k}) = S_R(\mathbf{k}) + S_M(\mathbf{k})`
    yields the exact cross-interaction:

    .. math::

        \Delta E_{\mathrm{recip}}(M, R)
        = 2 \sum_{\mathbf{k} \in \mathcal{H}_+} w(\mathbf{k}) \,
          \mathrm{Re}\!\left[ S_R(\mathbf{k}) S_M^{*}(\mathbf{k}) \right],
        \qquad
        w(\mathbf{k}) = \frac{4\pi}{V} \frac{\exp(-k^2 / 4\alpha^2)}{k^2}

    and for the neutralizing background plasma term
    :math:`E_{\mathrm{bg}} = -\frac{\pi}{2\alpha^2 V} (Q_R + Q_M)^2`:

    .. math::

        \Delta E_{\mathrm{bg}}(M, R) = -\frac{\pi}{\alpha^2 V} Q_R Q_M

    The cache automatically re-synchronizes if the system is modified outside
    :meth:`commit` (e.g. after hybrid MD moves or restarts).

    Parameters
    ----------
    lj : LennardJones | NonBonded | None
        Calculator providing Lennard-Jones lookup tables and cutoff parameters.
    ewald : Ewald | NonBonded | None
        Calculator providing Ewald parameters and the half-space :math:`\mathbf{k}`-space plan.
    """

    def __init__(
        self,
        lj: LennardJones | NonBonded | None,
        ewald: Ewald | NonBonded | None,
    ) -> None:
        if lj is None and ewald is None:
            raise ValueError("Need at least one of LennardJones, Ewald, or NonBonded.")

        self.lj = lj
        self.ewald = ewald

        # Cached LJ lookup tables (dummy 1x1 arrays when LJ is disabled so Numba types stay uniform)
        if self.lj is not None:
            self.A_table: np.ndarray = self.lj.A_table
            self.B_table: np.ndarray = self.lj.B_table
            self.shift_table: np.ndarray = self.lj.shift_table
            self.rc_lj: float = float(self.lj.vdw_cutoff)
            self.shifted: bool = bool(self.lj.shifted)
        else:
            self.A_table = np.zeros((1, 1), dtype=np.float64)
            self.B_table = np.zeros((1, 1), dtype=np.float64)
            self.shift_table = np.zeros((1, 1), dtype=np.float64)
            self.rc_lj = 0.0
            self.shifted = False

        # Cached Ewald cutoff
        if isinstance(self.ewald, NonBonded):
            self.rc_coul: float = float(self.ewald.coulomb_cutoff)
        elif self.ewald is not None:
            self.rc_coul = float(self.ewald.cutoff)
        else:
            self.rc_coul = 0.0

        # Cell-dependent geometry and Ewald state (populated by _setup_cell)
        self.cell: np.ndarray = np.zeros((3, 3), dtype=np.float64)
        self.inv_cell: np.ndarray = np.zeros((3, 3), dtype=np.float64)
        self.alpha: float = 0.0
        self.volume: float = 0.0
        self.bg_cross_prefactor: float = 0.0
        self.grid_limits: tuple[int, int, int] = (1, 1, 1)
        self.recip_cell: np.ndarray | None = None
        self._hk_h: np.ndarray | None = None
        self._hk_k: np.ndarray | None = None
        self._hk_offsets: np.ndarray | None = None
        self._l_indices: np.ndarray | None = None
        self._k_weights: np.ndarray | None = None

        # Cached system state
        self._ref_pos: np.ndarray | None = None
        self._ref_cell: np.ndarray | None = None
        self._ref_numbers: np.ndarray | None = None
        self._ref_tags: np.ndarray | None = None
        self.atom_types: np.ndarray = np.empty(0, dtype=np.int32)
        self.q: np.ndarray = np.empty(0, dtype=np.float64)
        self.q_total: float = 0.0
        self.s_re: np.ndarray = np.empty(0, dtype=np.float64)
        self.s_im: np.ndarray = np.empty(0, dtype=np.float64)
        self.n_resync: int = 0

    @classmethod
    def from_model(cls, model: Any) -> IncrementalClassical:
        """
        Construct an :class:`IncrementalClassical` instance from a classical ASE calculator.

        Parameters
        ----------
        model : LennardJones | Ewald | NonBonded | SumCalculator
            The calculator used by the GCMC simulator.

        Returns
        -------
        IncrementalClassical
            Configured incremental evaluator matching ``model``.
        """
        calcs = list(model.mixer.calcs) if isinstance(model, SumCalculator) else [model]

        non_bonded = [c for c in calcs if isinstance(c, NonBonded)]
        lj = [c for c in calcs if isinstance(c, LennardJones)]
        ew = [c for c in calcs if isinstance(c, Ewald)]
        other = [c for c in calcs if not isinstance(c, (LennardJones, Ewald, NonBonded))]

        if other:
            raise ValueError(
                "Incremental energies are only available for LennardJones, Ewald, and "
                f"NonBonded models; got {[type(c).__name__ for c in calcs]}."
            )

        if non_bonded:
            if len(non_bonded) > 1 or lj or ew:
                raise ValueError(
                    "Cannot combine multiple NonBonded/LennardJones/Ewald calculators; "
                    f"got {[type(c).__name__ for c in calcs]}."
                )
            return cls(non_bonded[0], non_bonded[0])

        if len(lj) > 1 or len(ew) > 1:
            raise ValueError(
                "Expected at most one LennardJones and one Ewald calculator; "
                f"got {[type(c).__name__ for c in calcs]}."
            )

        return cls(lj[0] if lj else None, ew[0] if ew else None)

    # ------------------------------------------------------------------ helpers
    def _extract_params(
        self, atoms: ase.Atoms, idx: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Extract Lennard-Jones integer type indices and partial charges for ``atoms``.

        Parameters
        ----------
        atoms : ase.Atoms
            Structure to inspect.
        idx : np.ndarray | None, optional
            Subset of atom indices. If ``None``, all atoms are extracted.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Contiguous ``int32`` atom-type array and ``float64`` partial-charge array.
        """
        subset = atoms if idx is None else atoms[idx]
        q = np.ascontiguousarray(subset.get_initial_charges(), dtype=np.float64)

        if self.lj is not None:
            symbols = subset.get_chemical_symbols()
            labels = subset.arrays.get("labels")
            label_to_type = self.lj.label_to_type
            if labels is None:
                atom_types = np.array([label_to_type[s] for s in symbols], dtype=np.int32)
            else:
                atom_types = np.array(
                    [
                        label_to_type[lbl if lbl in label_to_type else sym]
                        for lbl, sym in zip(labels.tolist(), symbols)
                    ],
                    dtype=np.int32,
                )
        else:
            atom_types = np.zeros(len(subset), dtype=np.int32)

        return atom_types, q

    def _setup_cell(self, cell: np.ndarray) -> None:
        """
        Validate minimum-image cell widths and synchronize the Ewald reciprocal-space plan.

        Parameters
        ----------
        cell : np.ndarray
            The ``(3, 3)`` simulation cell matrix with lattice vectors as rows.
        """
        self.cell = np.ascontiguousarray(cell, dtype=np.float64)
        self.inv_cell = np.ascontiguousarray(np.linalg.inv(self.cell), dtype=np.float64)

        # Minimum-image convention requires perpendicular cell widths >= 2 * max_cutoff
        widths = 1.0 / np.linalg.norm(self.inv_cell, axis=0)
        max_cut = max(self.rc_lj, self.rc_coul)
        if np.any(widths < 2.0 * max_cut - 1e-8):
            raise ValueError(
                f"Incremental energies require cell widths >= 2 * cutoff ({2.0 * max_cut:.2f} A); "
                f"got {np.round(widths, 2)}. Use automatic_supercell=True."
            )

        if self.ewald is not None:
            self.ewald._tune_ewald_parameters(self.cell)
            self.alpha = float(self.ewald.alpha)
            self.volume = float(self.ewald.volume)  # type: ignore[arg-type]
            self.bg_cross_prefactor = -math.pi / (self.alpha * self.alpha * self.volume)
            self.grid_limits = self.ewald.grid_limits
            self.recip_cell = self.ewald.recip_cell
            self._hk_h = self.ewald._hk_h
            self._hk_k = self.ewald._hk_k
            self._hk_offsets = self.ewald._hk_offsets
            self._l_indices = self.ewald._l_indices
            self._k_weights = self.ewald._k_weights
        else:
            self.alpha = 0.0
            self.volume = float(abs(np.linalg.det(self.cell)))
            self.bg_cross_prefactor = 0.0

    def _compute_sf(
        self, positions: np.ndarray, charges: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""
        Compute the half-space structure factor ``(s_re, s_im)`` for the charged atoms.

        Parameters
        ----------
        positions : np.ndarray
            ``(M, 3)`` Cartesian coordinates.
        charges : np.ndarray
            ``(M,)`` partial charges.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Real and imaginary parts of :math:`S(\mathbf{k})` over :math:`\mathcal{H}_+`.
        """
        assert self._l_indices is not None
        nz_mask = charges != 0.0
        if not np.any(nz_mask):
            n_k = len(self._l_indices)
            return np.zeros(n_k, dtype=np.float64), np.zeros(n_k, dtype=np.float64)

        pos_q = np.ascontiguousarray(positions[nz_mask], dtype=np.float64)
        q_nz = np.ascontiguousarray(charges[nz_mask], dtype=np.float64)
        nx, ny, nz = self.grid_limits

        return _structure_factor_halfspace(
            pos_q,
            q_nz,
            self.recip_cell,  # type: ignore[arg-type]
            nx,
            ny,
            nz,
            self._hk_h,  # type: ignore[arg-type]
            self._hk_k,  # type: ignore[arg-type]
            self._hk_offsets,  # type: ignore[arg-type]
            self._l_indices,
        )

    def sync(self, system: ase.Atoms) -> None:
        """
        Build or rebuild the internal cache if ``system`` differs from the cached state.

        Parameters
        ----------
        system : ase.Atoms
            Current simulation configuration.
        """
        cell = system.cell.array
        if (
            self._ref_pos is not None
            and self._ref_pos.shape == system.positions.shape
            and np.array_equal(self._ref_pos, system.positions)
            and self._ref_cell is not None
            and np.array_equal(self._ref_cell, cell)
            and self._ref_numbers is not None
            and np.array_equal(self._ref_numbers, system.numbers)
        ):
            return

        if self._ref_cell is None or not np.allclose(self._ref_cell, cell, rtol=1e-12, atol=1e-12):
            self._setup_cell(cell)

        self.atom_types, self.q = self._extract_params(system)
        self.q_total = float(np.sum(self.q))

        if self.ewald is not None:
            self.s_re, self.s_im = self._compute_sf(system.positions, self.q)

        self._ref_pos = np.ascontiguousarray(system.positions, dtype=np.float64).copy()
        self._ref_cell = cell.copy()
        self._ref_numbers = system.numbers.copy()
        self._ref_tags = None if system.arrays.get("tags") is None else system.arrays["tags"].copy()
        self.n_resync += 1

    def _cross(
        self,
        mol_pos: np.ndarray,
        mol_types: np.ndarray,
        mol_q: np.ndarray,
        exclude: np.ndarray | None = None,
        s_exclude: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[float, tuple[np.ndarray, np.ndarray] | None]:
        """
        Compute the cross-interaction energy (eV) between a molecule and the rest of the
        cached system (excluding indices in ``exclude``).

        Parameters
        ----------
        mol_pos : np.ndarray
            ``(n_mol, 3)`` Cartesian coordinates of the molecule.
        mol_types : np.ndarray
            ``(n_mol,)`` ``int32`` Lennard-Jones type indices of the molecule.
        mol_q : np.ndarray
            ``(n_mol,)`` ``float64`` partial charges of the molecule.
        exclude : np.ndarray | None, optional
            Atom indices in the cached system to exclude (the molecule's old indices).
        s_exclude : tuple[np.ndarray, np.ndarray] | None, optional
            Precomputed structure factor of the excluded atoms, if already available.

        Returns
        -------
        tuple[float, tuple[np.ndarray, np.ndarray] | None]
            Cross-interaction energy in eV and the molecule's structure factor ``(s_re, s_im)``
            (or ``None`` if Ewald is disabled).
        """
        assert self._ref_pos is not None
        include = np.ones(len(self._ref_pos), dtype=np.bool_)
        if exclude is not None:
            include[exclude] = False

        e_lj, e_real = _cross_real_tables(
            np.ascontiguousarray(mol_pos, dtype=np.float64),
            mol_types,
            mol_q,
            self._ref_pos,
            self.atom_types,
            self.q,
            include,
            self.cell,
            self.inv_cell,
            self.A_table,
            self.B_table,
            self.shift_table,
            self.rc_lj,
            self.rc_coul,
            self.alpha,
            self.shifted,
            self.lj is not None,
            self.ewald is not None,
        )

        energy_ev = e_lj + _EV_A_PER_E2 * e_real
        s_mol: tuple[np.ndarray, np.ndarray] | None = None

        if self.ewald is not None:
            assert self._k_weights is not None
            s_mol = self._compute_sf(mol_pos, mol_q)

            r_re, r_im = self.s_re, self.s_im
            q_rest = self.q_total
            if exclude is not None:
                if s_exclude is None:
                    s_exclude = self._compute_sf(self._ref_pos[exclude], self.q[exclude])
                r_re = r_re - s_exclude[0]
                r_im = r_im - s_exclude[1]
                q_rest -= float(np.sum(self.q[exclude]))

            # Factor of 2: |S_R + S_M|^2 - |S_R|^2 - |S_M|^2 = 2 Re[S_R S_M*]
            e_recip_cross = 2.0 * float(np.dot(self._k_weights, r_re * s_mol[0] + r_im * s_mol[1]))
            e_bg_cross = self.bg_cross_prefactor * q_rest * float(np.sum(mol_q))
            energy_ev += _EV_A_PER_E2 * (e_recip_cross + e_bg_cross)

        return energy_ev, s_mol

    # -------------------------------------------------------------------- moves
    def insertion(self, system: ase.Atoms, molecule: ase.Atoms) -> tuple[float, tuple]:
        r"""
        Compute :math:`\Delta E_{\mathrm{cross}}` for inserting ``molecule`` into ``system``.

        Parameters
        ----------
        system : ase.Atoms
            Current system before insertion.
        molecule : ase.Atoms
            Trial adsorbate molecule with placed coordinates.

        Returns
        -------
        tuple[float, tuple]
            Cross-interaction energy in eV and a commit token to pass to :meth:`commit`
            if the insertion is accepted.
        """
        self.sync(system)
        mol_types, mol_q = self._extract_params(molecule)
        e_cross, s_new = self._cross(molecule.positions, mol_types, mol_q)
        return e_cross, (s_new, None, ("insert", mol_types, mol_q))

    def deletion(self, system: ase.Atoms, idx: np.ndarray) -> tuple[float, tuple]:
        r"""
        Compute :math:`\Delta E_{\mathrm{cross}}` of the molecule at ``idx`` with the rest
        of ``system``.

        Parameters
        ----------
        system : ase.Atoms
            Current system before deletion.
        idx : np.ndarray
            Atom indices of the molecule to be deleted.

        Returns
        -------
        tuple[float, tuple]
            Cross-interaction energy in eV and a commit token to pass to :meth:`commit`
            if the deletion is accepted.
        """
        self.sync(system)
        assert self._ref_pos is not None
        idx = np.asarray(idx, dtype=np.intp)
        s_old = (
            self._compute_sf(self._ref_pos[idx], self.q[idx]) if self.ewald is not None else None
        )
        e_cross, _ = self._cross(
            self._ref_pos[idx],
            self.atom_types[idx],
            self.q[idx],
            exclude=idx,
            s_exclude=s_old,
        )
        return e_cross, (None, s_old, ("delete", idx))

    def move(
        self, system: ase.Atoms, idx: np.ndarray, new_positions: np.ndarray
    ) -> tuple[float, tuple]:
        r"""
        Compute :math:`\Delta E_{\mathrm{cross}}(\mathrm{new}) - \Delta E_{\mathrm{cross}}(\mathrm{old})`
        for displacing rigid molecule ``idx`` to ``new_positions``.

        Parameters
        ----------
        system : ase.Atoms
            Current system before the move.
        idx : np.ndarray
            Atom indices of the molecule being moved.
        new_positions : np.ndarray
            ``(n_mol, 3)`` trial Cartesian coordinates of the molecule.

        Returns
        -------
        tuple[float, tuple]
            Total energy change in eV and a commit token to pass to :meth:`commit`
            if the move is accepted.
        """
        self.sync(system)
        assert self._ref_pos is not None
        idx = np.asarray(idx, dtype=np.intp)
        mol_types = self.atom_types[idx]
        mol_q = self.q[idx]
        s_old = self._compute_sf(self._ref_pos[idx], mol_q) if self.ewald is not None else None

        e_old, _ = self._cross(self._ref_pos[idx], mol_types, mol_q, exclude=idx, s_exclude=s_old)
        e_new, s_new = self._cross(new_positions, mol_types, mol_q, exclude=idx, s_exclude=s_old)
        return e_new - e_old, (s_new, s_old, ("move", idx))

    def commit(self, new_system: ase.Atoms, token: tuple) -> None:
        """
        Update the cached coordinates, atom types, charges, and structure factor after an
        accepted Monte Carlo move.

        Parameters
        ----------
        new_system : ase.Atoms
            Accepted system configuration.
        token : tuple
            Opaque token returned by :meth:`insertion`, :meth:`deletion`, or :meth:`move`.
        """
        assert self._ref_pos is not None
        s_add, s_sub, info = token

        if self.ewald is not None:
            if s_add is not None:
                self.s_re = self.s_re + s_add[0]
                self.s_im = self.s_im + s_add[1]
            if s_sub is not None:
                self.s_re = self.s_re - s_sub[0]
                self.s_im = self.s_im - s_sub[1]

        kind = info[0]
        new_tags = new_system.arrays.get("tags")
        if kind == "insert" and len(new_system) == len(self._ref_pos) + len(info[1]):
            self.atom_types = np.concatenate([self.atom_types, info[1]])
            self.q = np.concatenate([self.q, info[2]])
            self.q_total += float(np.sum(info[2]))
        elif kind == "delete" and len(new_system) == len(self._ref_pos) - len(info[1]):
            self.q_total -= float(np.sum(self.q[info[1]]))
            self.atom_types = np.delete(self.atom_types, info[1])
            self.q = np.delete(self.q, info[1])
        elif not (
            kind == "move"
            and self._ref_numbers is not None
            and np.array_equal(new_system.numbers, self._ref_numbers)
            and (
                (new_tags is None and self._ref_tags is None)
                or (
                    new_tags is not None
                    and self._ref_tags is not None
                    and np.array_equal(new_tags, self._ref_tags)
                )
            )
        ):
            # Atom order changed (e.g. reinsertion appends the molecule): rebuild arrays
            self.atom_types, self.q = self._extract_params(new_system)
            self.q_total = float(np.sum(self.q))

        self._ref_pos = np.ascontiguousarray(new_system.positions, dtype=np.float64).copy()
        self._ref_numbers = new_system.numbers.copy()
        self._ref_tags = None if new_tags is None else new_tags.copy()
