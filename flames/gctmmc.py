"""
Grand-canonical transition-matrix Monte Carlo (GC-TMMC) with CBMC and Wang-Landau biasing.

A single grand-canonical Markov chain (the moves of :class:`flames.gcmc.GCMC`, typically with
CBMC insertion/deletion) is biased with macrostate weights eta(N) so that it visits all
macrostates N_min..N_max. For every insertion / deletion *attempt* the unbiased acceptance
probability P_acc is added to the collection matrix C (Errington, J. Chem. Phys. 118, 9915
(2003); Shen & Errington, J. Chem. Phys. 122, 064508 (2005)):

    C[N, N+d] += P_acc,   C[N, N] += 1 - P_acc          (d = +1 insertion, -1 deletion)

Attempts rejected before the energy evaluation (overlap, no molecule to delete, ...) count as
P_acc = 0. The macrostate distribution follows from detailed balance,

    ln Pi(N+1) - ln Pi(N) = ln[P(N -> N+1) / P(N+1 -> N)],   P(N -> M) = C[N, M] / sum_M' C[N, M']

independently of the bias -- provided the configurations within each macrostate are sampled
from equilibrium, i.e. the bias is not changed at every step. Two phases:

  1. Wang-Landau (WL): eta(N) -= ln f at every step, ln f halved on flat histograms, until
     ln f <= wl_lnf_final. Only shapes the bias; C is NOT collected. (A bias that changes at
     every step keeps pushing the chain out of its current macrostate faster than the
     configurations relax; on KAUST-7 C collected that way underestimated ln Pi by 0.3 kT
     (ln f = 0.06) to 1 kT (ln f = 0.5) per molecule, while C from an unbiased chain reproduces
     the visit histogram exactly.)
  2. TMMC: C and per-macrostate energies are collected. The bias is constant within blocks of
     tmmc_update_every steps. At the end of a block, every ln Pi increment that C already
     determines is taken from C, the others interpolated/extrapolated from the known ones (the WL bias carries the same drag error, ~0.3 kT per molecule, so on its own it can
     trap the chain at one end of a wide window), plus a block-level histogram
     correction (at most 1 kT per block) applied only if the block histogram was not flat.

Because ln Pi is obtained at the reference fugacity f0, any other fugacity follows by
histogram reweighting, ln Pi(N; f) = ln Pi(N; f0) + N ln(f / f0), giving the whole isotherm
<N>(f) (and Q_st from the per-macrostate energies) from one simulation.

Mixtures (``tmmc_species``): the bias and C refer to one component (e.g. CO2); the other
components (e.g. H2O at a fixed humidity) are inserted/deleted/moved with ordinary GC rules at
their own partial fugacity. ln Pi(N) is then the distribution of that component at fixed
chemical potentials of the others, and <N_other>(N) is recorded per macrostate, so reweighting
gives the isotherm of the TMMC component together with the co-adsorbed amounts.

Framework flexibility: :meth:`run_cycles` alternates GC-TMMC segments with short NPT MD
segments (``BaseSimulator.md``) at fixed N, sampling the osmotic ensemble. The collection
matrix is accumulated over all segments, so ln Pi(N) is that of the flexible framework.
"""

from __future__ import annotations

import json
import os

import numpy as np
from ase import units
from ase.io import write

from flames.adsorbate import Adsorbate
from flames.gcmc import GCMC

KJ_MOL_PER_EV = 96.485332


def ln_pi_from_collection(C: np.ndarray) -> np.ndarray:
    """
    ln Pi(N) from a collection matrix C[N, (N-1, N, N+1)] on the contiguous range that has
    transition data, starting at the lowest sampled macrostate (ln Pi = 0 there); NaN elsewhere.
    """
    rows = C.sum(axis=1)
    out = np.full(len(rows), np.nan)
    start = np.flatnonzero(rows > 0)
    if len(start) == 0:
        return out
    out[start[0]] = 0.0
    for i in range(start[0], len(rows) - 1):
        up = C[i, 2] / rows[i] if rows[i] > 0 else 0.0
        down = C[i + 1, 0] / rows[i + 1] if rows[i + 1] > 0 else 0.0
        if up <= 0 or down <= 0:
            break
        out[i + 1] = out[i] + np.log(up) - np.log(down)
    return out


def isotherm_from_collection(
    n_min, C, e_sum, e_count, beta, p_ref_pa, mol_kg, fugacities_pa, other_sums=None
):
    """
    Reweight ln Pi(N; f_ref) to other fugacities (Pa; = pressures for an ideal gas):
    ln Pi(N; f) = ln Pi(N; f_ref) + N ln(f / f_ref). Returns, per fugacity, <N> per simulation cell,
    mol/kg, Q_st (kJ/mol; fluctuation formula with the per-macrostate adsorption energies), the
    last macrostate with a known ln Pi, its probability (must be small: truncation check) and
    whether ln Pi is known on the whole window. ``other_sums`` ({name: per-macrostate sum of
    N_name}) adds the reweighted co-adsorbed amounts ``N_<name>``.
    """
    lp0 = ln_pi_from_collection(C)
    ok = np.isfinite(lp0)
    complete = bool(ok.all())
    if not ok.any():
        return [
            {
                "fugacity_Pa": float(f),
                "N": float("nan"),
                "mol/kg": float("nan"),
                "Qst_kJ_mol": float("nan"),
                "N_last": None,
                "P_last_macrostate": float("nan"),
                "window_complete": False,
            }
            for f in np.atleast_1d(fugacities_pa)
        ]
    n = (n_min + np.arange(len(C)))[ok]
    lp0 = lp0[ok]
    u_n = e_sum[ok] / np.maximum(e_count[ok], 1)  # <U>(N) in eV
    others = {k: v[ok] / np.maximum(e_count[ok], 1) for k, v in (other_sums or {}).items()}
    kT = 1.0 / beta
    out = []
    for f_pa in np.atleast_1d(fugacities_pa):
        lp = lp0 + n * np.log(float(f_pa) / p_ref_pa)
        p = np.exp(lp - lp.max())
        p /= p.sum()
        mean_n = float((n * p).sum())
        var_n = float(((n - mean_n) ** 2 * p).sum())
        mean_u = float((u_n * p).sum())
        cov = float(((u_n - mean_u) * (n - mean_n) * p).sum())
        qst = (-(cov / var_n) + kT) * KJ_MOL_PER_EV if var_n > 1e-12 else float("nan")
        row = {
            "fugacity_Pa": float(f_pa),
            "N": mean_n,
            "mol/kg": mean_n * mol_kg,
            "Qst_kJ_mol": qst,
            "N_last": int(n[-1]),
            "P_last_macrostate": float(p[-1]),
            "window_complete": complete,
        }
        for k, v in others.items():
            row[f"N_{k}"] = float((v * p).sum())
        out.append(row)
    return out


def merge_gctmmc_states(files) -> dict:
    """
    Combine ``gctmmc_state.npz`` files of independent GC-TMMC walkers (same system, temperature
    and reference fugacity; any windows, overlapping or adjacent) by summing their collection
    matrices and per-macrostate energies on the absolute N axis.

    Returns a dict with ``n_min``, ``C``, ``e_sum``, ``e_count``, ``ln_pi`` and ``isotherm(f)``.
    Windows must be contiguous (a gap in N leaves ln Pi undetermined above it).
    """
    states = [np.load(f, allow_pickle=False) for f in files]
    lo = min(int(d["n_min"]) for d in states)
    hi = max(int(d["n_max"]) for d in states)
    m = hi - lo + 1
    C, e_sum, e_count = np.zeros((m, 3)), np.zeros(m), np.zeros(m)
    other = {
        k[len("nother_") :]: np.zeros(m) for d in states for k in d.files if k.startswith("nother_")
    }
    ref = states[0]
    for d in states:
        for key in ("beta", "p_ref_pa"):
            if not np.isclose(float(d[key]), float(ref[key])):
                raise ValueError(f"States differ in {key}; they cannot be merged.")
        a = int(d["n_min"]) - lo
        k = len(d["C"])
        C[a : a + k] += d["C"]
        e_sum[a : a + k] += d["e_sum"]
        e_count[a : a + k] += d["e_count"]
        for name, value in other.items():
            if f"nother_{name}" in d.files:
                value[a : a + k] += d[f"nother_{name}"]
    beta, p_ref, mol_kg = float(ref["beta"]), float(ref["p_ref_pa"]), float(ref["mol_kg"])
    return {
        "n_min": lo,
        "n_max": hi,
        "C": C,
        "e_sum": e_sum,
        "e_count": e_count,
        "ln_pi": ln_pi_from_collection(C),
        "isotherm": lambda f: isotherm_from_collection(
            lo, C, e_sum, e_count, beta, p_ref, mol_kg, f, other_sums=other
        ),
    }


def _kabsch(ref: np.ndarray, cur: np.ndarray):
    """Rotation R (and centroids) minimising |(ref - c_ref) R^T + c_cur - cur|."""
    c_ref, c_cur = ref.mean(0), cur.mean(0)
    h = (ref - c_ref).T @ (cur - c_cur)
    u, _, vt = np.linalg.svd(h)
    dd = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, dd]) @ u.T
    return rot, c_ref, c_cur


class GCTMMC(GCMC):
    """
    GC-TMMC simulation with Wang-Landau -> TMMC biasing (single adsorbate species).

    All arguments of :class:`flames.gcmc.GCMC` are accepted (``cbmc=CBMCBias(...)`` is strongly
    recommended), plus:

    Parameters
    ----------
    tmmc_species : str or None
        Name of the adsorbate whose number defines the macrostate (required for mixtures; the
        other adsorbates are simulated with ordinary GC moves at their partial fugacities).
    n_max : int
        Largest macrostate of the window (choose it so that ln Pi has decayed well below its
        maximum at the highest pressure of interest).
    n_min : int
        Smallest macrostate of the window (default 0).
    wl_lnf_initial : float
        Initial Wang-Landau modification factor ln f (default 1.0).
    wl_lnf_final : float
        End of the WL phase: switch to the TMMC phase (and start collecting C) once ln f drops
        to this value (default 0.0625, i.e. after four flat WL stages).
    wl_flatness : float
        Histogram flatness criterion min(H) >= wl_flatness * mean(H) (default 0.8); also used
        for the block histograms of the TMMC phase.
    wl_check_every : int
        Check the WL flatness every this many steps (default 200).
    wl_max_steps : int
        End the WL phase after at most this many GC steps even if ln f has not reached
        ``wl_lnf_final`` (default 0 = no limit). For slow co-adsorbates (water) the WL histogram
        may never become flat; C is unbiased for any bias, so TMMC can start from a rough one.
    tmmc_update_every : int
        Block length of the TMMC phase: the bias is constant within a block and updated from C
        at its end (default 1000 steps).
    tmmc_save_every : int
        Write the TMMC state (``gctmmc_state.npz`` / ``.traj``) every this many steps (default
        500); it is also written at the end of every :meth:`run`.
    """

    def __init__(
        self,
        *args,
        n_max: int,
        n_min: int = 0,
        tmmc_species: str | None = None,
        wl_lnf_initial: float = 1.0,
        wl_lnf_final: float = 0.0625,
        wl_flatness: float = 0.8,
        wl_check_every: int = 200,
        wl_max_steps: int = 0,
        tmmc_update_every: int = 1000,
        tmmc_save_every: int = 500,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        ads: Adsorbate
        if tmmc_species is None:
            if len(self.adsorbates) != 1:
                raise ValueError("For mixtures give tmmc_species (the component that defines N).")
            ads = self.adsorbates[0]
        else:
            selected = next((a for a in self.adsorbates if a.name == tmmc_species), None)
            if selected is None:
                raise ValueError(f"tmmc_species {tmmc_species!r} is not one of the adsorbates.")
            ads = selected
        # insertion and deletion weights are equal (enforced by MoveWeights), as the
        # ln Pi relation above requires
        self.other_names = [a.name for a in self.adsorbates if a.name != ads.name]
        if self.cbmc is None:
            self.logger._print_warning(
                "WARNING: GCTMMC without CBMC; random insertion is very inefficient in small pores."
            )

        self.ads_name = ads.name
        self.ads_tag = ads.tag
        self.n_min, self.n_max = int(n_min), int(n_max)
        if self.n_max <= self.n_min:
            raise ValueError("n_max must be larger than n_min.")
        m = self.n_max - self.n_min + 1

        # collection matrix: columns = transitions to N-1, N, N+1
        self.C = np.zeros((m, 3))
        self.eta = np.zeros(m)  # log bias weights used by the acceptance rule
        self.eta_tmmc = np.zeros(m)  # base bias of the TMMC phase (-ln Pi from C, stitched to WL)
        self.eta_wl = np.zeros(m)  # WL bias frozen at the end of the WL phase
        self.eta_corr = np.zeros(m)  # block-level anti-trapping correction (TMMC phase)
        self.H = np.zeros(m)  # WL histogram of the current stage / TMMC block histogram
        self.visits = np.zeros(m)  # all visits (all phases)
        self.e_sum = np.zeros(m)  # sum of the total adsorption energy per macrostate (eV)
        self.e2_sum = np.zeros(m)  # sum of its square (eV^2)
        self.e_count = np.zeros(m)  # number of energy samples per macrostate (TMMC phase)
        self.nother_sum = {name: np.zeros(m) for name in self.other_names}  # sum of N_other per N
        self.lnf = float(wl_lnf_initial)
        self.wl_lnf_final = float(wl_lnf_final)
        self.wl_flatness = float(wl_flatness)
        self.wl_check_every = int(wl_check_every)
        self.wl_max_steps = int(wl_max_steps)
        self.tmmc_update_every = int(tmmc_update_every)
        self.tmmc_save_every = int(tmmc_save_every)
        self.phase = "WL" if self.lnf > self.wl_lnf_final else "TMMC"
        self.wl_stage = 0
        self.tmmc_blocks = 0
        self.gc_steps = 0
        self.md_segments = 0
        self.f0 = float(self.fugacities[self.ads_name])  # reference partial fugacity (eV/m^3)
        self.p_ref_pa = self.f0 * units.eV / units.J  # ... in Pa
        self.window_drive = 50.0  # log-acceptance bonus for moves into the window from outside
        self._recorded = True
        self._frozen = False  # equilibration: no bias updates, no collection

    # ----------------------------------------------------------------- helpers
    @property
    def n_current(self) -> int:
        return int(self.n_adsorbates[self.ads_name])

    def _idx(self, n: int) -> int | None:
        return n - self.n_min if self.n_min <= n <= self.n_max else None

    @property
    def collecting(self) -> bool:
        return self.phase == "TMMC" and not self._frozen

    def _record(self, n: int, delta: int, p_acc: float) -> None:
        """Add one insertion (+1) / deletion (-1) attempt from macrostate n to C."""
        self._recorded = True
        i = self._idx(n)
        if i is None or not self.collecting:
            return
        self.C[i, 1 + delta] += p_acc
        self.C[i, 1] += 1.0 - p_acc

    def _biased_accept(self, log_a: float, n_old: int, n_new: int) -> bool:
        """Metropolis with the macrostate bias; moves leaving the window are rejected."""
        i_old, i_new = self._idx(n_old), self._idx(n_new)
        if i_old is None:
            # initialisation only (outside the window nothing is collected or biased): drive the
            # chain into the window, e.g. fill an empty framework up to n_min of a high window
            toward = abs(n_new - np.clip(n_new, self.n_min, self.n_max)) < abs(
                n_old - np.clip(n_old, self.n_min, self.n_max)
            )
            return bool(toward and np.log(self.rnd_generator.random()) < log_a + self.window_drive)
        if i_new is None:
            return False
        bias = self.eta[i_new] - (self.eta[i_old] if i_old is not None else 0.0)
        return bool(np.log(self.rnd_generator.random()) < min(0.0, log_a + bias))

    # --------------------------------------------------- acceptance overrides
    def _insertion_acceptance(self, deltaE, adsorbate_tag, log_bias: float = 0.0) -> bool:
        if adsorbate_tag != self.ads_tag:  # other components: ordinary GC rule
            return super()._insertion_acceptance(deltaE, adsorbate_tag, log_bias)
        n = self.n_current
        log_a = float(
            np.log(self.V * self.beta * self.f0 / (n + 1)) - self.beta * deltaE + log_bias
        )
        p_acc = 1.0 if log_a >= 0 else float(np.exp(log_a))
        self._record(n, +1, p_acc)
        return self._biased_accept(log_a, n, n + 1)

    def _deletion_acceptance(self, deltaE, adsorbate_tag, log_bias: float = 0.0) -> bool:
        if adsorbate_tag != self.ads_tag:
            return super()._deletion_acceptance(deltaE, adsorbate_tag, log_bias)
        n = self.n_current
        log_a = float(np.log(n / (self.V * self.beta * self.f0)) - self.beta * deltaE + log_bias)
        p_acc = 1.0 if log_a >= 0 else float(np.exp(log_a))
        self._record(n, -1, p_acc)
        return self._biased_accept(log_a, n, n - 1)

    def try_insertion(self, adsorbate_tag: int) -> bool:
        if adsorbate_tag != self.ads_tag:
            return super().try_insertion(adsorbate_tag)
        n = self.n_current
        self._recorded = False
        accepted = super().try_insertion(adsorbate_tag)
        if not self._recorded:  # rejected before the acceptance rule (e.g. overlap)
            self._record(n, +1, 0.0)
        return accepted

    def try_deletion(self, adsorbate_tag: int) -> bool:
        if adsorbate_tag != self.ads_tag:
            return super().try_deletion(adsorbate_tag)
        n = self.n_current
        self._recorded = False
        accepted = super().try_deletion(adsorbate_tag)
        if not self._recorded:  # e.g. N = 0
            self._record(n, -1, 0.0)
        return accepted

    # -------------------------------------------------------------- ln Pi(N)
    def ln_pi(self) -> np.ndarray:
        """ln Pi(N) at the reference fugacity (see :func:`ln_pi_from_collection`)."""
        return ln_pi_from_collection(self.C)

    def _stitched_bias(self) -> np.ndarray:
        """
        Bias from the transition matrix wherever it is known, the frozen WL bias elsewhere:
        every increment ln Pi(N+1) - ln Pi(N) is taken from C if both P(N -> N+1) and
        P(N+1 -> N) were observed, otherwise from the WL bias. (Extrapolating known increments
        instead fails across the maximum of Pi.) The WL bias carries a drag error of 0.3-1 kT
        per molecule: on wide windows with a large ln Pi range (MIL-120, 0..28 at 0.15 bar)
        this traps the chain at one end -- use narrow windows and merge them.
        """
        rows = self.C.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            up = np.where(rows[:-1] > 0, self.C[:-1, 2] / rows[:-1], 0.0)
            down = np.where(rows[1:] > 0, self.C[1:, 0] / rows[1:], 0.0)
        known = (up > 0) & (down > 0)
        if not known.any():
            return self.eta_wl.copy()
        inc = -np.diff(self.eta_wl)  # WL estimate where C has no increment yet
        inc[known] = np.log(up[known]) - np.log(down[known])
        base = -np.concatenate([[0.0], np.cumsum(inc)])
        return base - base.max()

    def _start_tmmc(self) -> None:
        """End of the WL phase: freeze the WL bias and start collecting C."""
        self.phase = "TMMC"
        self.eta_wl = self.eta - self.eta.max()  # frozen WL bias (outside the C range)
        self.eta_tmmc = self.eta_wl.copy()
        self.eta_corr[:] = 0.0
        self.H[:] = 0
        self.eta = self.eta_tmmc.copy()
        self.logger._print_warning(
            f"GC-TMMC: WL done at step {self.gc_steps}; TMMC phase, collecting C "
            f"(bias constant within blocks of {self.tmmc_update_every} steps)"
        )

    def _flat(self, h: np.ndarray) -> bool:
        return bool(np.all(h > 0) and h.min() >= self.wl_flatness * h.mean())

    def _update_bias(self) -> None:
        i = self._idx(self.n_current)
        if i is None or self._frozen:
            return
        self.visits[i] += 1
        self.H[i] += 1

        if self.phase == "WL":
            self.eta[i] -= self.lnf
            if self.gc_steps % self.wl_check_every == 0 and self._flat(self.H):
                self.wl_stage += 1
                self.lnf /= 2.0
                self.H[:] = 0
                self.logger._print_warning(
                    f"GC-TMMC: WL stage {self.wl_stage} flat at step {self.gc_steps}; ln f -> {self.lnf:.3e}"
                )
                if self.lnf <= self.wl_lnf_final:
                    self._start_tmmc()
            elif 0 < self.wl_max_steps <= self.gc_steps:
                self.logger._print_warning(
                    f"GC-TMMC: WL phase stopped at step {self.gc_steps} (wl_max_steps), stage "
                    f"{self.wl_stage}, ln f = {self.lnf:.3e}"
                )
                self._start_tmmc()
            return

        # TMMC phase: the bias only changes at block boundaries
        if self.gc_steps % self.tmmc_update_every != 0:
            return
        self.tmmc_blocks += 1
        self.eta_tmmc = self._stitched_bias()
        if self._flat(self.H):
            self.eta_corr[:] = 0.0
        else:
            # histogram reweighting of the block, at most 1 kT per block: macrostates that were
            # not visited are favoured quickly (a trap of a few kT is removed in a few blocks)
            h = (self.H + 1.0) / (self.H.mean() + 1.0)
            self.eta_corr -= np.clip(np.log(h), -1.0, 1.0)
        self.H[:] = 0
        self.eta = self.eta_tmmc + self.eta_corr

    def step(self, iteration: int) -> None:
        super().step(iteration)
        self.gc_steps += 1
        i = self._idx(self.n_current)
        if i is not None and self.collecting:
            e = float(self.total_ads_list[-1]) if self.total_ads_list else 0.0
            self.e_sum[i] += e
            self.e2_sum[i] += e * e
            self.e_count[i] += 1
            for name in self.other_names:
                self.nother_sum[name][i] += self.n_adsorbates[name]
        self._update_bias()
        if self.tmmc_save_every > 0 and self.gc_steps % self.tmmc_save_every == 0:
            self.save_tmmc_state()

    def run(self, N) -> None:
        super().run(N)
        self.save_tmmc_state()

    def equilibrate(self, steps: int, others_only: bool = False) -> None:  # type: ignore[override]
        """
        Steps without bias updates or collection (initialisation). The chain is still driven
        into the window. With ``others_only=True`` only the other components are moved, i.e.
        e.g. the water loading relaxes at fixed N_CO2 before the WL/TMMC phases start.
        Slow co-adsorbates must be equilibrated: on KAUST-7 at 10 % RH, windows started from an
        empty framework had 5-9 water molecules too few at a given N_CO2, which biased C.
        """
        saved = self.species_weights
        if others_only and self.other_names:
            self.species_weights = {name: 1.0 for name in self.other_names}
        self._frozen = True
        try:
            for i in range(steps):
                GCMC.step(self, i)
        finally:
            self._frozen = False
            self.species_weights = saved

    # --------------------------------------------------------- MD + GC cycles
    def run_cycles(
        self,
        n_cycles: int,
        gc_steps: int,
        md_steps: int,
        md_kwargs: dict | None = None,
        rebuild_bias_every: int = 0,
        after_md=None,
    ) -> None:
        """
        Alternate ``gc_steps`` GC-TMMC steps and ``md_steps`` MD steps, ``n_cycles`` times.

        ``md_kwargs`` go to ``BaseSimulator.md`` (default: NPT with the MTK barostat,
        ``thermostat="mtk"``, 0.5 fs). The MD runs at fixed N and the current external pressure;
        ``md()`` updates the state, volume and framework energy. With
        ``rebuild_bias_every = k > 0`` the CBMC grids are rebuilt for the current framework
        geometry after every k-th MD segment (cost: one grid build).

        ``md_kwargs={"calculator": calc}`` runs the MD with another model than the GC moves
        (e.g. an MLFF for the framework dynamics and a classical model for adsorption).
        ``after_md(sim)`` is called after every MD segment, before the bias is rebuilt, e.g. to
        update geometry-dependent framework charges (:class:`flames.charges.MappedChargeUpdater`).
        """
        kw = {"ensemble": "NPT", "thermostat": "mtk", "time_step": 0.5, "set_momenta": True}
        kw.update(md_kwargs or {})
        for c in range(n_cycles):
            self.run(gc_steps)
            if md_steps > 0:
                self.md_segment(md_steps, **kw)
                self.md_segments += 1
                if after_md is not None:
                    after_md(self)
                if (
                    self.cbmc is not None
                    and rebuild_bias_every > 0
                    and self.md_segments % rebuild_bias_every == 0
                ):
                    self.cbmc.rebuild(self.framework)
            self.logger._print_warning(
                f"GC-TMMC cycle {c + 1}/{n_cycles}: N = {self.n_current}, V = {self.current_system.get_volume():.1f} A^3, "
                f"phase {self.phase}, ln f = {self.lnf:.2e}"
            )
            self.save_tmmc_state()

    def restore_rigid_guests(self) -> float:
        """
        Refit every adsorbate molecule to its rigid reference geometry (Kabsch fit to the current
        atoms; centre and orientation are kept, the internal geometry is reset). Needed after MD with
        a flexible model when the GC moves use a rigid-molecule classical model, whose intramolecular
        terms (e.g. LJ between the atoms of one CO2, ~1e3 eV at 1.16 A) depend steeply on the internal
        geometry. Returns the largest atomic displacement (A). Energies are recomputed.
        """
        system = self.current_system.copy()
        pos = system.positions
        inv = np.linalg.inv(system.cell.array)
        shift = 0.0
        for ads in self.adsorbates:
            ref = ads.structure.get_positions()
            for block in self.get_adsorbates_index(tag=ads.tag):
                idx = np.asarray(block)
                cur = pos[idx]
                d = cur - cur[0]
                d = (d @ inv - np.round(d @ inv)) @ system.cell.array  # unwrap (minimum image)
                cur = cur[0] + d
                rot, c_ref, c_cur = _kabsch(ref, cur)
                new = (ref - c_ref) @ rot.T + c_cur
                shift = max(shift, float(np.abs(new - cur).max()))
                pos[idx] = new
        system.positions = pos
        system.wrap()
        self.set_state(system)
        if self.incremental is not None:
            self.incremental._ref_pos = None
        return shift

    def md_segment(self, nsteps: int, **kwargs) -> None:
        """
        ``BaseSimulator.md`` at fixed N. Massless virtual sites (dummy atoms X, e.g. the TIP4P M
        site) cannot be integrated: they are removed for the MD and afterwards placed again on
        each molecule by a rigid (Kabsch) fit of the reference geometry to its real atoms.
        """
        full = self.current_system
        virt = full.numbers == 0
        if not virt.any():
            self.md(nsteps, **kwargs)
            return
        # molecule blocks (atom indices) in the full system, taken before stripping
        blocks = {ads.tag: self.get_adsorbates_index(tag=ads.tag) for ads in self.adsorbates}
        self.set_state(full[~virt])
        self.md(nsteps, **kwargs)
        moved = self.current_system
        new = full.copy()
        new.set_cell(moved.cell, scale_atoms=False)
        real_index = np.cumsum(~virt) - 1  # index in the stripped system of every real atom
        pos = new.positions
        pos[~virt] = moved.positions[real_index[~virt]]
        inv = np.linalg.inv(new.cell.array)
        for ads in self.adsorbates:
            ref = ads.structure.get_positions()
            ref_virt = ads.structure.numbers == 0
            if not ref_virt.any():
                continue
            for block in blocks[ads.tag]:
                idx = np.asarray(block)
                cur = pos[idx[~ref_virt]]
                d = cur - cur[0]
                d = (d @ inv - np.round(d @ inv)) @ new.cell.array  # unwrap (minimum image)
                cur = cur[0] + d
                rot, c_ref, c_cur = _kabsch(ref[~ref_virt], cur)
                pos[idx[ref_virt]] = (ref[ref_virt] - c_ref) @ rot.T + c_cur
        new.positions = pos
        self.set_state(new)  # the framework (volume, energy) was already updated by md()

    # ------------------------------------------------------ results & restart
    def save_tmmc_state(self, file_name: str = "gctmmc_state.npz") -> None:
        """Write C, bias and WL state (npz) and the current configuration (same name, .traj)."""
        state = self.current_system.copy()
        if "labels" in state.arrays:  # ASE Trajectory keeps no custom arrays (flames workaround)
            state.info["labels"] = state.get_array("labels")
        write(os.path.join(self.out_folder, file_name.replace(".npz", ".traj")), state)
        np.savez(
            os.path.join(self.out_folder, file_name),
            C=self.C,
            eta=self.eta,
            eta_tmmc=self.eta_tmmc,
            eta_corr=self.eta_corr,
            eta_wl=self.eta_wl,
            H=self.H,
            visits=self.visits,
            e_sum=self.e_sum,
            e2_sum=self.e2_sum,
            e_count=self.e_count,
            ln_pi=self.ln_pi(),
            lnf=self.lnf,
            phase=self.phase,
            wl_stage=self.wl_stage,
            tmmc_blocks=self.tmmc_blocks,
            gc_steps=self.gc_steps,
            md_segments=self.md_segments,
            n_min=self.n_min,
            n_max=self.n_max,
            f0=self.f0,
            beta=self.beta,
            temperature=self.T,
            p_ref_pa=self.p_ref_pa,
            mol_kg=self.conv_factors["mol/kg"][self.ads_name],
            **{f"nother_{k}": v for k, v in self.nother_sum.items()},
        )

    def load_tmmc_state(self, file_name: str, configuration: bool = True) -> None:
        """
        Restore C, bias and WL state from ``gctmmc_state.npz`` and, with ``configuration=True``,
        the configuration from the matching ``.traj`` (including the MD-deformed framework:
        volume and framework energy are recomputed).
        """
        if configuration:
            traj = file_name.replace(".npz", ".traj")
            self.load_state(traj)
            self.set_framework(
                self.current_system[: self.n_atoms_framework].copy(), build_supercell=False
            )
        d = np.load(file_name, allow_pickle=False)
        if int(d["n_min"]) != self.n_min or int(d["n_max"]) != self.n_max:
            raise ValueError("Macrostate window of the saved state differs.")
        self.C, self.eta, self.H, self.visits = (
            d["C"].copy(),
            d["eta"].copy(),
            d["H"].copy(),
            d["visits"].copy(),
        )
        self.eta_tmmc, self.eta_corr = d["eta_tmmc"].copy(), d["eta_corr"].copy()
        # states written before eta_wl existed: the frozen WL bias was stored in eta_tmmc
        self.eta_wl = d["eta_wl"].copy() if "eta_wl" in d.files else d["eta_tmmc"].copy()
        self.e_sum, self.e2_sum, self.e_count = (
            d["e_sum"].copy(),
            d["e2_sum"].copy(),
            d["e_count"].copy(),
        )
        self.lnf, self.phase, self.wl_stage = float(d["lnf"]), str(d["phase"]), int(d["wl_stage"])
        self.gc_steps, self.md_segments = int(d["gc_steps"]), int(d["md_segments"])
        self.tmmc_blocks = int(d["tmmc_blocks"])
        # a WL state saved with ln f already at the (possibly lowered) end value: switch now
        if self.phase == "WL" and self.lnf <= self.wl_lnf_final:
            self._start_tmmc()
        for name in self.other_names:
            if f"nother_{name}" in d.files:
                self.nother_sum[name] = d[f"nother_{name}"].copy()

    def isotherm(self, fugacities_pa) -> list[dict]:
        """Isotherm by reweighting ln Pi (see :func:`isotherm_from_collection`)."""
        ok = np.isfinite(self.ln_pi())
        if not ok.all():
            known = np.flatnonzero(ok)
            rng = f"{self.n_min + known[0]}..{self.n_min + known[-1]}" if len(known) else "none"
            self.logger._print_warning(
                f"WARNING: ln Pi is only known for N = {rng} (window {self.n_min}..{self.n_max}); "
                "the isotherm is truncated."
            )
        return isotherm_from_collection(
            self.n_min,
            self.C,
            self.e_sum,
            self.e_count,
            self.beta,
            self.p_ref_pa,
            self.conv_factors["mol/kg"][self.ads_name],
            fugacities_pa,
            other_sums=self.nother_sum,
        )

    def save_tmmc_results(self, fugacities_pa=None, file_name: str = "gctmmc_results.json") -> dict:
        if fugacities_pa is None:
            fugacities_pa = self.p_ref_pa * np.logspace(-2, 2, 17)
        res = {
            "temperature_K": self.T,
            "tmmc_species": self.ads_name,
            "other_species_fugacity_Pa": {
                k: float(self.fugacities[k] * units.eV / units.J) for k in self.other_names
            },
            "reference_fugacity_Pa": self.p_ref_pa,
            "window": [self.n_min, self.n_max],
            "gc_steps": self.gc_steps,
            "md_segments": self.md_segments,
            "phase": self.phase,
            "wl_stage": self.wl_stage,
            "lnf": self.lnf,
            "ln_pi": [None if not np.isfinite(x) else float(x) for x in self.ln_pi()],
            "attempts_per_macrostate": self.C.sum(axis=1).tolist(),
            "visits": self.visits.tolist(),
            "isotherm": self.isotherm(fugacities_pa),
        }
        with open(os.path.join(self.out_folder, file_name), "w") as f:
            json.dump(res, f, indent=2)
        return res
