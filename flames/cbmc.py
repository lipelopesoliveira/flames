"""
Configurational-bias (CBMC) insertion / deletion of rigid adsorbates, RASPA style.

Random insertion (one uniform position + one uniform orientation) is hopeless in
ultramicroporous frameworks: in KAUST-7 less than 0.1 % of the cell volume is
attractive for CO2, so ~2000 insertion attempts are needed per accepted molecule.
Here, as in RASPA (Esselink et al., Phys. Rev. E 51, 1560 (1995)), every insertion
generates ``n_trials_first_bead`` positions of a first bead and ``n_trials_orientation``
orientations of the rest of the molecule, each picked with its Boltzmann weight.

The bias is computed with a *cheap* classical potential only (tabulated framework
LJ + Ewald energy grids, plus LJ / damped-Coulomb guest-guest terms). The actual
simulation model is evaluated once, for the selected trial, and the difference is
corrected in the acceptance rule:

    P_acc(N -> N+1) = min(1, beta V f / (N+1) * W_new * exp(-beta (dE_model - u_bias_new)))
    P_acc(N -> N-1) = min(1, N / (beta V f) / W_old * exp(-beta (dE_model + u_bias_old)))

with ``W`` the (normalised) Rosenbluth weight of the bias. Detailed balance holds for
any bias, so the result is exact for any flames model (classical or MLIP); a good bias
only makes the sampling efficient.
"""

from __future__ import annotations

import math

import ase
import numba as nb
import numpy as np
from ase import units
from scipy.spatial.transform import Rotation

from flames.forcefield import DEFAULT_FORCE_FIELD, load_force_field

COULOMB = 14.399645  # e^2 / (4 pi eps0) in eV * A


@nb.njit(parallel=True, fastmath=True, cache=True)
def _framework_real_space(
    points, pos, cell, inv_cell, sig_fw, eps_fw, q_fw, sig_g, eps_g, rc, alpha, shifted
):
    """LJ energy per guest type and real-space Ewald potential of the framework at `points`."""
    n = points.shape[0]
    ng = sig_g.shape[0]
    out_lj = np.zeros((ng, n))
    out_phi = np.zeros(n)
    out_rmin = np.full(n, 1e9)
    rc2 = rc * rc
    for p in nb.prange(n):
        phi = 0.0
        rmin2 = 1e18
        for j in range(pos.shape[0]):
            d0 = pos[j, 0] - points[p, 0]
            d1 = pos[j, 1] - points[p, 1]
            d2 = pos[j, 2] - points[p, 2]
            # minimum image through fractional coordinates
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
            rmin2 = min(rmin2, r2)
            if r2 > rc2:
                continue
            r2 = max(r2, 1e-6)
            r = math.sqrt(r2)
            phi += q_fw[j] * math.erfc(alpha * r) / r
            for t in range(ng):
                sig = 0.5 * (sig_g[t] + sig_fw[j])
                eps = math.sqrt(eps_g[t] * eps_fw[j])
                s6 = (sig * sig / r2) ** 3
                u = 4.0 * eps * (s6 * s6 - s6)
                if shifted:
                    sc6 = (sig * sig / rc2) ** 3
                    u -= 4.0 * eps * (sc6 * sc6 - sc6)
                out_lj[t, p] += u
        out_phi[p] = phi
        out_rmin[p] = math.sqrt(rmin2)
    return out_lj, out_phi, out_rmin


@nb.njit(parallel=True, fastmath=True, cache=True)
def _framework_recip_space(points, kvecs, pref, s_re, s_im):
    """Reciprocal-space Ewald potential of the framework at `points`."""
    n = points.shape[0]
    out = np.zeros(n)
    for p in nb.prange(n):
        acc = 0.0
        for k in range(kvecs.shape[0]):
            kr = (
                kvecs[k, 0] * points[p, 0] + kvecs[k, 1] * points[p, 1] + kvecs[k, 2] * points[p, 2]
            )
            acc += pref[k] * (s_re[k] * math.cos(kr) + s_im[k] * math.sin(kr))
        out[p] = acc
    return out


@nb.njit(parallel=True, fastmath=True, cache=True)
def _guest_kernel(
    xyz,
    sig,
    eps,
    q,
    opos,
    osig,
    oeps,
    oq,
    cell,
    inv_cell,
    rc,
    alpha,
    shifted,
    use_charges,
    cap,
    r_overlap,
):
    """LJ + damped Coulomb energy of each trial atom with the other adsorbate atoms (MIC)."""
    m = xyz.shape[0]
    out = np.zeros(m)
    rc2 = rc * rc
    for a in nb.prange(m):
        e = 0.0
        for j in range(opos.shape[0]):
            d0 = opos[j, 0] - xyz[a, 0]
            d1 = opos[j, 1] - xyz[a, 1]
            d2 = opos[j, 2] - xyz[a, 2]
            s0 = d0 * inv_cell[0, 0] + d1 * inv_cell[1, 0] + d2 * inv_cell[2, 0]
            s1 = d0 * inv_cell[0, 1] + d1 * inv_cell[1, 1] + d2 * inv_cell[2, 1]
            s2 = d0 * inv_cell[0, 2] + d1 * inv_cell[1, 2] + d2 * inv_cell[2, 2]
            s0 -= round(s0)
            s1 -= round(s1)
            s2 -= round(s2)
            d0 = s0 * cell[0, 0] + s1 * cell[1, 0] + s2 * cell[2, 0]
            d1 = s0 * cell[0, 1] + s1 * cell[1, 1] + s2 * cell[2, 1]
            d2 = s0 * cell[0, 2] + s1 * cell[1, 2] + s2 * cell[2, 2]
            r2 = max(d0 * d0 + d1 * d1 + d2 * d2, 1e-6)
            if r2 < r_overlap * r_overlap:
                e = cap
                break
            if r2 > rc2:
                continue
            sg = 0.5 * (sig[a] + osig[j])
            ep = math.sqrt(eps[a] * oeps[j])
            s6 = (sg * sg / r2) ** 3
            u = 4.0 * ep * (s6 * s6 - s6)
            if shifted:
                sc6 = (sg * sg / rc2) ** 3
                u -= 4.0 * ep * (sc6 * sc6 - sc6)
            if use_charges:
                r = math.sqrt(r2)
                u += COULOMB * q[a] * oq[j] * math.erfc(alpha * r) / r
            e += u
        out[a] = min(max(e, -cap), cap)
    return out


class CBMCBias:
    """
    Configurational-bias insertion / deletion for rigid adsorbates.

    Parameters
    ----------
    lj_parameters : str, dict or ForceField
        Lennard-Jones parameters of the bias for every framework and adsorbate label: the name of
        a bundled force field (default ``"UFF"``), a RASPA force-field directory or
        ``force_field_mixing_rules.def``, a JSON file or a dict ``{label: {"sigma": A,
        "epsilon": K}}`` (see :func:`flames.forcefield.load_force_field`). Framework atoms are
        looked up by ``arrays["labels"]`` if present, else by element. A label without
        parameters raises :class:`flames.forcefield.ForceFieldError`. Used for the bias only.
    n_trials_first_bead : int
        Number of trial positions of the first bead (RASPA default: 10).
    n_trials_orientation : int
        Number of trial orientations of the rest of the molecule (RASPA default: 10).
    cutoff : float
        LJ / real-space cutoff of the bias potential in A.
    grid_spacing : float
        Spacing of the framework energy grids in A (built over one unit cell).
    ewald_precision : float
        Precision used to choose the Ewald parameters of the grid (as in ``Ewald``).
    use_charges : bool
        Include electrostatics in the bias (framework and adsorbate initial charges).
    energy_cap : float
        Grid energies are capped at this value (eV); capped trials get ~zero weight.
    first_bead : dict or None
        ``{adsorbate_name: atom_index}``; default is the real atom closest to the centre of mass.
    overlap_distance : float
        Any guest site closer than this (A) to a framework or another guest atom is an overlap
        (energy_cap), independent of its charge, as in RASPA's grids (default 1.0).
    guest_guest : bool
        Include guest-guest interactions in the bias (default True). The proposals must cover
        every configuration the model allows; with guest_guest=True, overlapping guests are
        (almost) never proposed, which is only correct if the model also forbids them.
    approve_zero_charge : bool
        A framework without charges and charged guests: build the bias without electrostatics
        instead of predicting PACMAN charges (or failing if PACMAN-charge is not installed); see
        :func:`flames.charges.bias_framework_charges`.
    charge_type : str
        PACMAN charge model for frameworks without charges (default ``"DDEC6"``).
    """

    def __init__(
        self,
        lj_parameters=DEFAULT_FORCE_FIELD,
        n_trials_first_bead: int = 10,
        n_trials_orientation: int = 10,
        cutoff: float = 12.0,
        grid_spacing: float = 0.1,
        ewald_precision: float = 1e-6,
        use_charges: bool = True,
        shifted: bool = True,
        energy_cap: float = 10.0,
        first_bead: dict | None = None,
        overlap_distance: float = 1.0,
        guest_guest: bool = True,
        approve_zero_charge: bool = False,
        charge_type: str = "DDEC6",
    ):
        self.lj = load_force_field(lj_parameters)
        self.approve_zero_charge = bool(approve_zero_charge)
        self.charge_type = charge_type
        self.framework_charges = None  # bias-only framework charges (set by GCMC)
        self._cur_cell = np.empty((0, 0))
        self._cur_inv = np.empty((0, 0))
        self.k1 = int(n_trials_first_bead)
        self.k2 = int(n_trials_orientation)
        self.cutoff = cutoff
        self.spacing = grid_spacing
        self.precision = ewald_precision
        self.use_charges = use_charges
        self.shifted = shifted
        self.cap = energy_cap
        self.overlap_distance = float(overlap_distance)
        self.guest_guest = bool(guest_guest)
        self.first_bead_user = first_bead or {}
        self.ready = False

    # ------------------------------------------------------------------ setup
    def setup(
        self, framework: ase.Atoms, supercell: np.ndarray, adsorbates: list, beta: float
    ) -> None:
        """Build the framework energy grids. Called by GCMC after the supercell is set."""
        self._setup_args = (np.asarray(supercell, dtype=int).reshape(3), adsorbates, beta)
        self.beta = beta
        self.cell = np.array(framework.cell.array, dtype=float)
        self.inv_cell = np.linalg.inv(self.cell)
        self.reps = np.asarray(supercell, dtype=int).reshape(3)
        self.alpha = math.sqrt(-math.log(self.precision)) / self.cutoff

        fw_labels = self._labels(framework)
        self.lj.check(fw_labels, what="CBMC bias, framework")
        for ads in adsorbates:
            self.lj.check(self._labels(ads.structure), what=f"CBMC bias, adsorbate {ads.name}")
        sig_fw = np.array([self.lj[s]["sigma"] for s in fw_labels], dtype=float)
        eps_fw = np.array([self.lj[s]["epsilon"] * units.kB for s in fw_labels], dtype=float)
        q_fw = framework.get_initial_charges().astype(float)
        if self.framework_charges is not None:  # e.g. PACMAN charges for a CIF without charges
            q_fw = np.asarray(self.framework_charges, dtype=float)
        if not self.use_charges:
            q_fw = np.zeros_like(q_fw)

        # guest pseudo-atom types (label, charge) over all adsorbates
        self.mol = {}
        types: dict[tuple[str, float], int] = {}
        for ads in adsorbates:
            labels = self._labels(ads.structure)
            q = (
                ads.structure.get_initial_charges().astype(float)
                if self.use_charges
                else np.zeros(len(labels))
            )
            pos = ads.structure.get_positions()
            # default first bead: the real atom closest to the centre of mass (O for water, not
            # the massless M site; C for CO2)
            mass = ads.structure.get_masses()
            com = (mass[:, None] * pos).sum(0) / mass.sum()
            dist = np.where(mass > 0, np.linalg.norm(pos - com, axis=1), np.inf)
            bead = self.first_bead_user.get(ads.name, int(np.argmin(dist)))
            tid = []
            for lab, qi in zip(labels, q):
                key = (lab, round(float(qi), 8))
                types.setdefault(key, len(types))
                tid.append(types[key])
            self.mol[ads.name] = {
                "bead": bead,
                "rel": pos - pos[bead],
                "types": np.array(tid),
                "sigma": np.array([self.lj[s]["sigma"] for s in labels], dtype=float),
                "epsilon": np.array(
                    [self.lj[s]["epsilon"] * units.kB for s in labels], dtype=float
                ),
                "charges": q,
            }
        self.type_keys = sorted(types, key=types.__getitem__)
        sig_g = np.array([self.lj[k[0]]["sigma"] for k in self.type_keys], dtype=float)
        eps_g = np.array([self.lj[k[0]]["epsilon"] * units.kB for k in self.type_keys], dtype=float)
        q_g = np.array([k[1] for k in self.type_keys], dtype=float)

        # grid over one unit cell (fractional), evaluated with the full supercell
        uc = self.cell / self.reps[:, None]
        lengths = np.linalg.norm(uc, axis=1)
        self.n = np.maximum(np.ceil(lengths / self.spacing).astype(int), 4)
        axes = [np.arange(m) / m for m in self.n]
        frac = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        points = frac @ uc

        # the minimum-image real-space sum needs cell widths >= 2 x cutoff; MLFF runs often
        # use smaller cells (e.g. cutoff_radius=6), so replicate the framework for the grid only
        widths = 1.0 / np.linalg.norm(self.inv_cell, axis=0)
        extra = np.maximum(np.ceil(2.0 * self.cutoff / widths - 1e-9).astype(int), 1)
        big = framework.repeat(tuple(extra)) if np.any(extra > 1) else framework
        big_cell = np.array(big.cell.array, dtype=float)
        lj, phi_real, rmin = _framework_real_space(
            points,
            big.get_positions(),
            big_cell,
            np.linalg.inv(big_cell),
            np.tile(sig_fw, np.prod(extra)),
            np.tile(eps_fw, np.prod(extra)),
            np.tile(q_fw, np.prod(extra)),
            sig_g,
            eps_g,
            self.cutoff,
            self.alpha,
            self.shifted,
        )
        phi = phi_real
        if np.any(q_fw != 0):
            phi = phi + self._recip_potential(points, framework.get_positions(), q_fw)
        phi = COULOMB * phi

        # RASPA-style overlap: any site closer than overlap_distance to a framework atom is an
        # overlap, whatever its charge. Charge sites without LJ (water H, M, L) would otherwise
        # get an unbounded Coulomb attraction on framework ions (e.g. H on top of F), which the
        # capped repulsion of the O atom cannot compensate.
        self.grids = np.empty((len(self.type_keys), *self.n))
        for t in range(len(self.type_keys)):
            u = np.clip(lj[t] + q_g[t] * phi, -self.cap, self.cap)
            u[rmin < self.overlap_distance] = self.cap
            self.grids[t] = u.reshape(*self.n)
        self._use_cell(self.cell)
        self.ready = True

    def rebuild(self, framework: ase.Atoms) -> None:
        """
        Rebuild the grids for a new framework geometry (e.g. after an NPT MD segment).

        Only call this between GC segments: insertion and the reverse deletion must see
        the same bias, which holds as long as the grids are fixed during a segment.
        """
        reps, adsorbates, beta = self._setup_args
        self.setup(framework, reps, adsorbates, beta)

    def _use_cell(self, cell) -> None:
        """Evaluate the bias in the (possibly deformed) current cell: the grids are addressed
        by fractional coordinates, trial positions are uniform in the current cell."""
        cell = np.asarray(cell, dtype=float)
        if np.array_equal(cell, self._cur_cell):
            return
        self._cur_cell = cell.copy()
        self._cur_inv = np.linalg.inv(cell)

    def _recip_potential(self, points, positions, q):
        V = abs(np.linalg.det(self.cell))
        kmax = 2.0 * self.alpha * math.sqrt(-math.log(self.precision))
        recip = 2 * np.pi * self.inv_cell.T  # rows: reciprocal lattice vectors
        widths = 1.0 / np.linalg.norm(self.inv_cell, axis=0)  # perpendicular widths
        nk = np.ceil(kmax * widths / (2 * np.pi)).astype(int)
        hkl = (
            np.array(np.meshgrid(*[np.arange(-m, m + 1) for m in nk], indexing="ij"))
            .reshape(3, -1)
            .T
        )
        hkl = hkl[np.any(hkl != 0, axis=1)]
        k = hkl @ recip
        k2 = (k**2).sum(1)
        keep = k2 <= kmax**2
        k, k2 = k[keep], k2[keep]
        kr = positions @ k.T
        s_re, s_im = (q[:, None] * np.cos(kr)).sum(0), (q[:, None] * np.sin(kr)).sum(0)
        # the framework potential is unit-cell periodic: drop k with negligible structure factor
        big = (s_re**2 + s_im**2) > 1e-12 * max(1.0, (q**2).sum())
        k, k2, s_re, s_im = k[big], k2[big], s_re[big], s_im[big]
        pref = 4 * np.pi / V * np.exp(-k2 / (4 * self.alpha**2)) / k2
        return _framework_recip_space(points, k, pref, s_re, s_im)

    @staticmethod
    def _labels(atoms):
        if "labels" in atoms.arrays:
            return [str(s) for s in atoms.arrays["labels"]]
        return atoms.get_chemical_symbols()

    # --------------------------------------------------------------- energies
    def _grid_energy(self, types, xyz):
        """Trilinear interpolation of the framework grids; types (M,), xyz (M,3)."""
        f = (xyz @ self._cur_inv) * self.reps  # fractional coordinates of the unit cell
        f = (f % 1.0) * self.n
        i0 = np.floor(f).astype(int)
        d = f - i0
        i0 %= self.n
        i1 = (i0 + 1) % self.n
        out = np.zeros(len(xyz))
        for cx in (0, 1):
            ix, wx = (i1[:, 0], d[:, 0]) if cx else (i0[:, 0], 1 - d[:, 0])
            for cy in (0, 1):
                iy, wy = (i1[:, 1], d[:, 1]) if cy else (i0[:, 1], 1 - d[:, 1])
                for cz in (0, 1):
                    iz, wz = (i1[:, 2], d[:, 2]) if cz else (i0[:, 2], 1 - d[:, 2])
                    out += wx * wy * wz * self.grids[types, ix, iy, iz]
        return out

    def _guest_energy(self, sig, eps, q, xyz, others):
        """LJ + damped-Coulomb energy of trial atoms (M,) with the other adsorbate atoms."""
        if not self.guest_guest or others is None or len(others["pos"]) == 0:
            return np.zeros(len(xyz))
        return _guest_kernel(
            np.ascontiguousarray(xyz, dtype=float),
            np.ascontiguousarray(sig, dtype=float),
            np.ascontiguousarray(eps, dtype=float),
            np.ascontiguousarray(q, dtype=float),
            np.ascontiguousarray(others["pos"], dtype=float),
            others["sigma"],
            others["epsilon"],
            others["charges"],
            self._cur_cell,
            self._cur_inv,
            self.cutoff,
            self.alpha,
            bool(self.shifted),
            bool(self.use_charges),
            self.cap,
            self.overlap_distance,
        )

    def _energies(self, name, xyz, atom_idx, others):
        m = self.mol[name]
        e = self._grid_energy(m["types"][atom_idx], xyz)
        e += self._guest_energy(
            m["sigma"][atom_idx], m["epsilon"][atom_idx], m["charges"][atom_idx], xyz, others
        )
        return e

    def others(self, system: ase.Atoms, exclude: np.ndarray | None = None) -> dict:
        """Positions / LJ / charges of the adsorbate atoms (tag != 0) in `system`."""
        idx = (
            np.flatnonzero(system.arrays["tags"] != 0)
            if "tags" in system.arrays
            else np.zeros(0, int)
        )
        if exclude is not None and len(exclude):
            idx = np.setdiff1d(idx, exclude)
        if "labels" in system.arrays:
            labels = [str(x) for x in system.arrays["labels"][idx]]
        else:
            labels = [str(x) for x in system.symbols[idx]] if len(idx) else []
        lj = self.lj
        return {
            "pos": np.ascontiguousarray(system.positions[idx]),
            "sigma": np.array([lj[x]["sigma"] for x in labels], dtype=float),
            "epsilon": np.array([lj[x]["epsilon"] for x in labels], dtype=float) * units.kB,
            "charges": (
                system.arrays["initial_charges"][idx].astype(float)
                if self.use_charges and "initial_charges" in system.arrays
                else np.zeros(len(idx))
            ),
        }

    # ------------------------------------------------------------------ moves
    def _log_mean_exp(self, u):
        x = -self.beta * u
        m = x.max()
        return m + math.log(np.exp(x - m).mean())

    def _select(self, u, rng):
        x = -self.beta * u
        p = np.exp(x - x.max())
        p /= p.sum()
        return int(rng.choice(len(u), p=p))

    def _orientations(self, name, bead_pos, rng, n, rel=None):
        rel = self.mol[name]["rel"] if rel is None else rel
        rots = Rotation.random(n, rng=rng)
        return np.stack([bead_pos + r.apply(rel) for r in rots])  # (n, natoms, 3)

    def grow(self, name: str, others: dict, rng: np.random.Generator, cell=None):
        """
        CBMC growth of a new molecule.

        Returns (positions (natoms,3), u_bias of the selected trial, log W) with
        W = <exp(-beta u1)>_k1 * <exp(-beta u2)>_k2 (normalised Rosenbluth weight).
        """
        self._use_cell(self.cell if cell is None else cell)
        m = self.mol[name]
        b = m["bead"]
        rest = np.array([i for i in range(len(m["rel"])) if i != b], dtype=int)

        first = rng.random((self.k1, 3)) @ self._cur_cell
        u1 = self._energies(name, first, np.full(self.k1, b), others)
        i = self._select(u1, rng)
        logw = self._log_mean_exp(u1)

        if len(rest) == 0:
            pos = first[i][None, :]
            return pos, float(u1[i]), logw

        conf = self._orientations(name, first[i], rng, self.k2)
        u2 = (
            self._energies(name, conf[:, rest].reshape(-1, 3), np.tile(rest, self.k2), others)
            .reshape(self.k2, -1)
            .sum(1)
        )
        j = self._select(u2, rng)
        logw += self._log_mean_exp(u2)
        return conf[j], float(u1[i] + u2[j]), logw

    def retrace(
        self, name: str, positions: np.ndarray, others: dict, rng: np.random.Generator, cell=None
    ):
        """
        Rosenbluth weight of an existing molecule (for deletion): the old configuration is
        trial 0, the other k1-1 / k2-1 trials are generated as in `grow`.

        The rotated trials use the molecule's *actual* geometry (identical to the reference
        geometry for rigid molecules; after MD segments molecules may be slightly deformed).

        Returns (u_bias of the old configuration, log W_old).
        """
        self._use_cell(self.cell if cell is None else cell)
        m = self.mol[name]
        b = m["bead"]
        rest = np.array([i for i in range(len(m["rel"])) if i != b], dtype=int)

        first = np.vstack([positions[b][None, :], rng.random((self.k1 - 1, 3)) @ self._cur_cell])
        u1 = self._energies(name, first, np.full(self.k1, b), others)
        logw = self._log_mean_exp(u1)
        if len(rest) == 0:
            return float(u1[0]), logw

        # rotate the rest of the molecule around the old first-bead position; trial 0 = old
        rel = positions - positions[b]
        s = rel @ self._cur_inv
        rel = (s - np.round(s)) @ self._cur_cell  # unwrap the molecule (minimum image)
        conf = np.concatenate(
            [
                positions[None, :, :],
                self._orientations(name, positions[b], rng, self.k2 - 1, rel=rel),
            ]
        )
        u2 = (
            self._energies(name, conf[:, rest].reshape(-1, 3), np.tile(rest, self.k2), others)
            .reshape(self.k2, -1)
            .sum(1)
        )
        logw += self._log_mean_exp(u2)
        return float(u1[0] + u2[0]), logw
