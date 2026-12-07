"""
Incremental (single-molecule) energy differences for the classical flames models.

flames evaluates the *full* system energy for every trial move. For a SumCalculator of
``CustomLennardJones`` and/or ``CustomEwald`` that is O(N^2) per trial (2000+ atoms in a
typical MOF supercell), while only the interactions of the moved molecule change.

With the conventions of those calculators (all pairs incl. intramolecular ones, the
molecule's self energy = ``adsorbate_energy``), the change of the total energy is exactly
the cross interaction of the molecule M with the rest R of the system:

    dE_cross = sum_{i in M, j in R} [u_LJ(r_ij) + q_i q_j erfc(alpha r_ij) / r_ij]
             + (4 pi / V) sum_k exp(-k^2 / 4 alpha^2) / k^2 Re[S_R(k) S_M(k)*]

so that   insertion : E_new = E_old + E_ads + dE_cross(M_new, R)
          deletion  : E_new = E_old - E_ads - dE_cross(M_old, R)
          move      : E_new = E_old + dE_cross(M_new, R) - dE_cross(M_old, R)

The total structure factor S(k) is cached and updated on accepted moves, so a trial costs
O(n_M N + n_M N_k) instead of O(N^2 + N N_k). The same reciprocal grid, alpha, cutoffs and
LJ mixing/shift as the flames calculators are used, so the results agree to round-off.
"""

from __future__ import annotations

import math

import ase
import numpy as np
from ase import units
from ase.calculators.mixing import SumCalculator
from numba import njit, prange

from flames.calculators.ewald import CustomEwald
from flames.calculators.lennard_jones import CustomLennardJones

COULOMB = units.Hartree * units.Bohr  # e^2 / (4 pi eps0) in eV * A, as in CustomEwald


@njit(fastmath=True, parallel=True, cache=True)
def _cross_real(
    mol_pos,
    mol_sig,
    mol_eps,
    mol_q,
    pos,
    sig,
    eps,
    q,
    include,
    cell,
    inv_cell,
    rc_lj,
    rc_coul,
    alpha,
    shifted,
    do_lj,
    do_coul,
):
    """LJ and real-space Ewald energy between molecule atoms and the included system atoms."""
    n = pos.shape[0]
    m = mol_pos.shape[0]
    rc_lj2 = rc_lj * rc_lj
    rc_coul2 = rc_coul * rc_coul
    e_lj = 0.0
    e_real = 0.0
    for j in prange(n):
        if not include[j]:
            continue
        for a in range(m):
            d0 = pos[j, 0] - mol_pos[a, 0]
            d1 = pos[j, 1] - mol_pos[a, 1]
            d2 = pos[j, 2] - mol_pos[a, 2]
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
            if do_lj and r2 <= rc_lj2:
                sg = 0.5 * (mol_sig[a] + sig[j])
                ep = math.sqrt(mol_eps[a] * eps[j])
                s6 = (sg * sg / r2) ** 3
                u = 4.0 * ep * (s6 * s6 - s6)
                if shifted:
                    sc6 = (sg * sg / rc_lj2) ** 3
                    u -= 4.0 * ep * (sc6 * sc6 - sc6)
                e_lj += u
            if do_coul and r2 <= rc_coul2:
                r = math.sqrt(r2)
                e_real += mol_q[a] * q[j] * math.erfc(alpha * r) / r
    return e_lj, e_real


@njit(fastmath=True, parallel=True, cache=True)
def _structure_factor(kvecs, pos, q):
    nk = kvecs.shape[0]
    s_re = np.zeros(nk)
    s_im = np.zeros(nk)
    for k in prange(nk):
        re = 0.0
        im = 0.0
        for i in range(pos.shape[0]):
            kr = kvecs[k, 0] * pos[i, 0] + kvecs[k, 1] * pos[i, 1] + kvecs[k, 2] * pos[i, 2]
            re += q[i] * math.cos(kr)
            im += q[i] * math.sin(kr)
        s_re[k] = re
        s_im[k] = im
    return s_re, s_im


@njit(fastmath=True, parallel=True, cache=True)
def _structure_factor_hkl(pos, q, recip, nx, ny, nz):
    """
    Structure factor on the full rectangular (h, k, l) grid of CustomEwald, in meshgrid 'ij'
    order without (0, 0, 0), using exp(i k.r) = X_h(r) Y_k(r) Z_l(r): per atom only
    2(nx+ny+nz)+3 cos/sin evaluations instead of one per k-vector.
    """
    dy, dz = 2 * ny + 1, 2 * nz + 1
    n_at = pos.shape[0]
    xr = np.empty((n_at, 2 * nx + 1))
    xi = np.empty((n_at, 2 * nx + 1))
    yr = np.empty((n_at, dy))
    yi = np.empty((n_at, dy))
    zr = np.empty((n_at, dz))
    zi = np.empty((n_at, dz))
    for a in range(n_at):
        p1 = recip[0, 0] * pos[a, 0] + recip[0, 1] * pos[a, 1] + recip[0, 2] * pos[a, 2]
        p2 = recip[1, 0] * pos[a, 0] + recip[1, 1] * pos[a, 1] + recip[1, 2] * pos[a, 2]
        p3 = recip[2, 0] * pos[a, 0] + recip[2, 1] * pos[a, 1] + recip[2, 2] * pos[a, 2]
        for h in range(-nx, nx + 1):
            xr[a, h + nx] = q[a] * math.cos(h * p1)
            xi[a, h + nx] = q[a] * math.sin(h * p1)
        for k in range(-ny, ny + 1):
            yr[a, k + ny] = math.cos(k * p2)
            yi[a, k + ny] = math.sin(k * p2)
        for l in range(-nz, nz + 1):
            zr[a, l + nz] = math.cos(l * p3)
            zi[a, l + nz] = math.sin(l * p3)
    total = (2 * nx + 1) * dy * dz
    zero = (nx * dy + ny) * dz + nz
    s_re = np.zeros(total - 1)
    s_im = np.zeros(total - 1)
    for hh in prange(2 * nx + 1):
        for kk in range(dy):
            for ll in range(dz):
                idx = (hh * dy + kk) * dz + ll
                if idx == zero:
                    continue
                o = idx if idx < zero else idx - 1
                re = 0.0
                im = 0.0
                for a in range(n_at):
                    # (x) * (y) * (z) with complex numbers written out
                    ar = xr[a, hh] * yr[a, kk] - xi[a, hh] * yi[a, kk]
                    ai = xr[a, hh] * yi[a, kk] + xi[a, hh] * yr[a, kk]
                    re += ar * zr[a, ll] - ai * zi[a, ll]
                    im += ar * zi[a, ll] + ai * zr[a, ll]
                s_re[o] = re
                s_im[o] = im
    return s_re, s_im


class IncrementalClassical:
    """
    Exact single-molecule energy differences for ``CustomLennardJones`` / ``CustomEwald``.

    Build it with :meth:`from_model`. The simulator calls :meth:`insertion`,
    :meth:`deletion` or :meth:`move` for a trial and :meth:`commit` when it is accepted.
    The cache re-synchronises itself whenever the system changed in any other way.
    """

    def __init__(self, lj: CustomLennardJones | None, ewald: CustomEwald | None):
        if lj is None and ewald is None:
            raise ValueError("Need at least one of CustomLennardJones / CustomEwald.")
        self.lj = lj
        self.ewald = ewald
        self._ref_pos = None
        self._ref_cell = None
        self._ref_numbers = None
        self.n_resync = 0

    @classmethod
    def from_model(cls, model) -> IncrementalClassical:
        """Accept a CustomLennardJones, a CustomEwald or a SumCalculator of them."""
        calcs = list(model.mixer.calcs) if isinstance(model, SumCalculator) else [model]
        lj = [c for c in calcs if isinstance(c, CustomLennardJones)]
        ew = [c for c in calcs if isinstance(c, CustomEwald)]
        other = [c for c in calcs if not isinstance(c, (CustomLennardJones, CustomEwald))]
        if other or len(lj) > 1 or len(ew) > 1:
            raise ValueError(
                "Incremental energies are only available for CustomLennardJones and/or "
                f"CustomEwald models; got {[type(c).__name__ for c in calcs]}."
            )
        return cls(lj[0] if lj else None, ew[0] if ew else None)

    # ----------------------------------------------------------------- helpers
    def _params(self, atoms: ase.Atoms, idx=None):
        """sigma, epsilon (eV), charges of `atoms` (optionally a subset), flames conventions."""
        idx = np.arange(len(atoms)) if idx is None else np.asarray(idx)
        symbols = atoms.symbols[idx] if len(idx) else []
        if "labels" in atoms.arrays:
            labels = [
                str(sym) if str(lab) == "0" else str(lab)
                for sym, lab in zip(symbols, atoms.arrays["labels"][idx])
            ]
        else:
            labels = [str(x) for x in symbols]
        q = atoms.get_initial_charges()[idx].astype(float)
        if self.lj is not None:
            p = self.lj.lj_params
            sig = np.array([p[s]["sigma"] for s in labels], dtype=float)
            eps = np.array([p[s]["epsilon"] * units.kB for s in labels], dtype=float)
        else:
            sig = eps = np.zeros(len(labels))
        return sig, eps, q

    def _setup_cell(self, cell):
        self.cell = np.array(cell, dtype=float)
        self.inv_cell = np.linalg.inv(self.cell)
        widths = 1.0 / np.linalg.norm(self.inv_cell, axis=0)
        cut = max(self.lj.vdw_cutoff if self.lj else 0.0, self.ewald.cutoff if self.ewald else 0.0)
        if np.any(widths < 2.0 * cut - 1e-8):
            raise ValueError(
                f"Incremental energies need cell widths >= 2 x cutoff ({2 * cut:.2f} A); "
                f"got {np.round(widths, 2)}. Use automatic_supercell=True."
            )
        if self.ewald is not None:
            # identical parameters and k-grid as CustomEwald
            self.ewald._tune_ewald_parameters(self.cell)
            self.alpha = float(self.ewald.alpha)
            nx, ny, nz = self.ewald.grid_limits
            hkl = (
                np.array(
                    np.meshgrid(
                        np.arange(-nx, nx + 1),
                        np.arange(-ny, ny + 1),
                        np.arange(-nz, nz + 1),
                        indexing="ij",
                    )
                )
                .reshape(3, -1)
                .T
            )
            hkl = hkl[np.any(hkl != 0, axis=1)]
            self.kvecs = hkl @ self.ewald.recip_cell
            k2 = (self.kvecs**2).sum(1)
            self.kfac = (4.0 * np.pi / self.ewald.volume) * np.exp(-k2 / (4.0 * self.alpha**2)) / k2
        else:
            self.alpha = 0.0

    def sync(self, system: ase.Atoms) -> None:
        """(Re)build the cache for `system` unless it already describes it exactly."""
        cell = system.cell.array
        if (
            self._ref_pos is not None
            and self._ref_pos.shape == system.positions.shape
            and np.array_equal(self._ref_pos, system.positions)
            and np.array_equal(self._ref_cell, cell)
            and np.array_equal(self._ref_numbers, system.numbers)
        ):
            return
        if self._ref_cell is None or not np.array_equal(self._ref_cell, cell):
            self._setup_cell(cell)
        self.sig, self.eps, self.q = self._params(system)
        if self.ewald is not None:
            self.s_re, self.s_im = self._sf(system.positions, self.q)
        self._ref_pos = system.positions.copy()
        self._ref_cell = cell.copy()
        self._ref_numbers = system.numbers.copy()
        self._ref_tags = None if system.arrays.get("tags") is None else system.arrays["tags"].copy()
        self.n_resync += 1

    def _cross(self, system, mol_pos, mol_sig, mol_eps, mol_q, exclude=None, s_exclude=None):
        """Cross energy (eV) of a molecule with the system atoms not in `exclude`,
        plus the molecule's structure factor. `s_exclude` is the (precomputed) structure
        factor of the excluded atoms."""
        include = np.ones(len(system), dtype=np.bool_)
        if exclude is not None:
            include[exclude] = False
        e_lj, e_real = _cross_real(
            np.ascontiguousarray(mol_pos, dtype=float),
            mol_sig,
            mol_eps,
            mol_q,
            self._ref_pos,
            self.sig,
            self.eps,
            self.q,
            include,
            self.cell,
            self.inv_cell,
            self.lj.vdw_cutoff if self.lj else 0.0,
            self.ewald.cutoff if self.ewald else 0.0,
            self.alpha,
            bool(self.lj.shifted) if self.lj else False,
            self.lj is not None,
            self.ewald is not None,
        )
        energy = e_lj + COULOMB * e_real
        sm = None
        if self.ewald is not None:
            sm = self._sf(mol_pos, mol_q)
            r_re, r_im = self.s_re, self.s_im
            if exclude is not None:
                if s_exclude is None:
                    s_exclude = self._sf(self._ref_pos[exclude], self.q[exclude])
                r_re, r_im = r_re - s_exclude[0], r_im - s_exclude[1]
            energy += COULOMB * float(np.dot(self.kfac, r_re * sm[0] + r_im * sm[1]))
        return energy, sm

    def _sf(self, pos, q):
        nx, ny, nz = self.ewald.grid_limits
        return _structure_factor_hkl(
            np.ascontiguousarray(pos, dtype=float),
            np.ascontiguousarray(q, dtype=float),
            np.ascontiguousarray(self.ewald.recip_cell, dtype=float),
            nx,
            ny,
            nz,
        )

    def _mol_sf(self, idx):
        if self.ewald is None:
            return None
        return self._sf(self._ref_pos[idx], self.q[idx])

    # ------------------------------------------------------------------- moves
    def insertion(self, system: ase.Atoms, molecule: ase.Atoms):
        """dE_cross of `molecule` (positions already placed) added to `system`."""
        self.sync(system)
        sig, eps, q = self._params(molecule)
        e, sm = self._cross(system, molecule.positions, sig, eps, q)
        return e, (sm, None, ("insert", sig, eps, q))

    def deletion(self, system: ase.Atoms, idx: np.ndarray):
        """dE_cross of the molecule with atom indices `idx` with the rest of `system`."""
        self.sync(system)
        idx = np.asarray(idx)
        s_old = self._mol_sf(idx)
        e, _ = self._cross(
            system,
            self._ref_pos[idx],
            self.sig[idx],
            self.eps[idx],
            self.q[idx],
            exclude=idx,
            s_exclude=s_old,
        )
        return e, (None, s_old, ("delete", idx))

    def move(self, system: ase.Atoms, idx: np.ndarray, new_positions: np.ndarray):
        """dE_cross(new) - dE_cross(old) for the rigid molecule `idx` moved to `new_positions`."""
        self.sync(system)
        idx = np.asarray(idx)
        sig, eps, q = self.sig[idx], self.eps[idx], self.q[idx]
        s_old = self._mol_sf(idx)
        e_old, _ = self._cross(
            system, self._ref_pos[idx], sig, eps, q, exclude=idx, s_exclude=s_old
        )
        e_new, s_new = self._cross(system, new_positions, sig, eps, q, exclude=idx, s_exclude=s_old)
        return e_new - e_old, (s_new, s_old, ("move", idx))

    def commit(self, new_system: ase.Atoms, token) -> None:
        """Update the cache to `new_system` after an accepted move."""
        s_add, s_sub, info = token
        if self.ewald is not None:
            if s_add is not None:
                self.s_re = self.s_re + s_add[0]
                self.s_im = self.s_im + s_add[1]
            if s_sub is not None:
                self.s_re = self.s_re - s_sub[0]
                self.s_im = self.s_im - s_sub[1]
        kind = info[0]
        if kind == "insert" and len(new_system) == len(self._ref_pos) + len(info[1]):
            self.sig = np.concatenate([self.sig, info[1]])
            self.eps = np.concatenate([self.eps, info[2]])
            self.q = np.concatenate([self.q, info[3]])
        elif kind == "delete" and len(new_system) == len(self._ref_pos) - len(info[1]):
            self.sig = np.delete(self.sig, info[1])
            self.eps = np.delete(self.eps, info[1])
            self.q = np.delete(self.q, info[1])
        elif not (
            kind == "move"
            and np.array_equal(new_system.numbers, self._ref_numbers)
            and np.array_equal(new_system.arrays.get("tags"), self._ref_tags)
        ):
            # atom order changed (e.g. reinsertion appends the molecule): rebuild
            self.sig, self.eps, self.q = self._params(new_system)
        self._ref_pos = new_system.positions.copy()
        self._ref_numbers = new_system.numbers.copy()
        self._ref_tags = (
            None if new_system.arrays.get("tags") is None else new_system.arrays["tags"].copy()
        )
