"""Scalable H-SMM and H-SMM-K (experimental).

    from smm.scalable import StudentHSMM, KernelHSMM

`StudentHSMM` fits the Hierarchical SMM (Student-t cells pooled toward their drop-one
parents, all 2^D - 1 subsets) and `KernelHSMM` fits the kernel-cell version
(`smm.kernel_smm.KernelSMM`). Both take integer- or label-coded categorical columns,
`fit(train, val)` with pandas DataFrames, and return a metric dict plus per-row arrays
from `score(test)`. They are meant for many rows (10^5 and more) with up to 15
features; for small data the package estimators are simpler to use and give the same
fit.

Both estimators are computed in "pattern space". For a query x and a training row j,
the pattern P_j(x) is the set of features on which they agree (a D-bit mask). Row j is
in the cell of subset t at x exactly when t is contained in P_j(x), so every cell
statistic at x is a superset sum of per-pattern sums, which one pass over (query,
training row) pairs accumulates. The cell recursions (parents = drop one feature) then
run on these sums, vectorized over queries and over all subsets of one order. This is
the computation of smm/kernel_smm.py, with four changes:

  1. Observation weights in O(D 2^D) per query instead of O(4^D). The mixture weight of
     each cell is passed down the lattice to its parents (top-down), and a subset-sum
     transform then gives the weight of every pattern.
  2. Two cell families: Student-t cells (H-SMM: smm.hierarchy.HierarchicalSubsetMaker
     with the full dictionary, weights fitted as smm.HRSMM / smm.SMM.fit, gamma chosen by
     validation log score over a grid) and kernel cells
     (H-SMM-K: smm.kernel_smm.KernelSMM).
  3. Queries are processed in blocks, so memory is bounded for any n (D <= 15).
  4. Optional subsampling: the mixture weights (and, for kernel cells, the bandwidth and
     gamma) are fitted on `fit_rows` training rows and `val_rows` validation rows. Cell
     statistics and predictions always use every training row. The Dirichlet prior term
     is divided by the full training size, as in a fit on all rows, so subsampling does
     not strengthen the prior (with |S| = 16383 and 4000 rows it would otherwise spread
     about 29% of the weight almost uniformly over the subsets).

With fit_rows = val_rows = None and exact=True both classes reproduce smm.HRSMM and
smm.kernel_smm.KernelSMM (tests/test_scalable.py). With exact=False, H-SMM-K
evaluates its CDF from the observation weights after linear binning of the training
responses onto G grid nodes, and H-SMM evaluates CDF-based scores (CRPS, interval, LS)
on the smallest set of components holding at least 1 - prune_eps of each query's
mixture weight. Means and log densities are always exact.
"""
import itertools
import math
import time

import numpy as np
import pandas as pd
import torch
from scipy import special
from scipy.stats import norm, t as student_t

from . import cells as C
from .crossfit import make_folds
from .model import SubsetWeightsModel, order_aware_alpha
from .scoring import (crps_on_grid, interval_prob_std, kernel_root_tail, log_score_terms,
                      outcome_free_grid, quantile_on_grid)

__all__ = ["StudentHSMM", "KernelHSMM", "Lattice", "Pairs", "superset_sum", "subset_sum"]

SQRT2PI = math.sqrt(2.0 * math.pi)


# --------------------------------------------------------------------------- #
#  lattice and transforms
# --------------------------------------------------------------------------- #
class Lattice:
    """Masks of each order with their drop-one parents (ascending bit order, as
    smm/kernel_smm.py), and the masks in smm's subset order (by order, then
    lexicographic in the feature order)."""

    def __init__(self, D):
        self.D, self.P2 = D, 1 << D
        pc = np.array([bin(m).count("1") for m in range(self.P2)])
        self.levels = []
        for k in range(1, D + 1):
            masks = np.flatnonzero(pc == k)
            par = np.array([[m ^ (1 << d) for d in range(D) if m >> d & 1] for m in masks],
                           np.int64)
            self.levels.append((k, masks, par))
        self.comb = np.array([sum(1 << d for d in c) for r in range(1, D + 1)
                              for c in itertools.combinations(range(D), r)], np.int64)
        self.order = pc


def superset_sum(a, D):
    """In place over the last axis: a[..., t] <- sum over masks P containing t of a[..., P]."""
    assert a.flags.c_contiguous
    lead = a.shape[:-1]
    for d in range(D):
        v = a.reshape(lead + (1 << (D - 1 - d), 2, 1 << d))
        v[..., 0, :] += v[..., 1, :]
    return a


def subset_sum(a, D):
    """In place over the last axis: a[..., P] <- sum over masks t contained in P of a[..., t]."""
    assert a.flags.c_contiguous
    lead = a.shape[:-1]
    for d in range(D):
        v = a.reshape(lead + (1 << (D - 1 - d), 2, 1 << d))
        v[..., 1, :] += v[..., 0, :]
    return a


def _trapz(f, t):
    return np.sum(0.5 * (f[..., 1:] + f[..., :-1]) * np.diff(t), axis=-1)


def _log(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.where(np.isfinite(x) & (x > 0), x, 1e-300))


# --------------------------------------------------------------------------- #
#  the pass over (query, training row) pairs
# --------------------------------------------------------------------------- #
class Pairs:
    """Per query and pattern: counts, sums of y and y^2 of the training rows, and kernel
    sums; pairs in the query's own fold are dropped when folds are given."""

    def __init__(self, Xtr, ytr, pair_chunk=16_000_000):
        self.n, self.D = Xtr.shape
        assert self.D <= 15, "patterns are stored as int16"
        self.P2 = 1 << self.D
        self.cols = [np.ascontiguousarray(Xtr[:, d]) for d in range(self.D)]
        self.y = np.asarray(ytr, float)
        self.pair_chunk = int(pair_chunk)

    def codes(self, Xq):
        code = np.zeros((len(Xq), self.n), np.int16)
        for d in range(self.D):
            code |= (Xq[:, d, None] == self.cols[d][None, :]).astype(np.int16) << d
        return code

    def stats(self, Xq, yq=None, hs=(), fold_q=None, fold_tr=None, raw=(), pair_w=(),
              h_dtype=np.float64, code=None):
        """Superset-summed N, SY, SY2 [m, P2] and H [len(hs), m, P2]; for each name in
        `raw` ("N", "SY", "H") also the per-pattern sums before the superset sum; for each
        callable f(a, b) -> [b - a, n] pair weights in `pair_w`, its per-pattern sum."""
        m, n, P2 = len(Xq), self.n, self.P2
        N = np.zeros((m, P2)); SY = np.zeros((m, P2)); SY2 = np.zeros((m, P2))
        H = np.zeros((len(hs), m, P2), h_dtype)
        PW = [np.zeros((m, P2)) for _ in pair_w]
        c = max(1, self.pair_chunk // n)
        for a in range(0, m, c):
            b = min(m, a + c); r = b - a
            cd = (code[a:b] if code is not None else self.codes(Xq[a:b])).astype(np.int64)
            idx = np.arange(r)[:, None] * P2 + cd
            if fold_q is not None:
                idx = np.where(fold_q[a:b, None] == fold_tr[None, :], r * P2, idx)
            idx = idx.ravel(); L = r * P2 + 1
            N[a:b] = np.bincount(idx, minlength=L)[:-1].reshape(r, P2)
            yy = np.broadcast_to(self.y, (r, n)).ravel()
            SY[a:b] = np.bincount(idx, weights=yy, minlength=L)[:-1].reshape(r, P2)
            SY2[a:b] = np.bincount(idx, weights=yy * yy, minlength=L)[:-1].reshape(r, P2)
            if len(hs):
                d2 = ((yq[a:b, None] - self.y[None, :]) ** 2).ravel()
                for k, h in enumerate(hs):
                    w = np.exp(-0.5 * d2 / (h * h)) / (h * SQRT2PI)
                    H[k, a:b] = np.bincount(idx, weights=w, minlength=L)[:-1].reshape(r, P2)
            for j, f in enumerate(pair_w):
                PW[j][a:b] = np.bincount(idx, weights=np.ravel(f(a, b)),
                                         minlength=L)[:-1].reshape(r, P2)
        out = {name + "_raw": {"N": N, "SY": SY, "H": H}[name].copy() for name in raw}
        out["PW"] = PW
        for arr in (N, SY, SY2):
            superset_sum(arr, self.D)
        superset_sum(H, self.D)
        out.update(N=N, SY=SY, SY2=SY2, H=H)
        return out


def _rows(st, sl):
    """Row block of a stats dict."""
    out = {}
    for k, v in st.items():
        if k == "H":
            out[k] = v[:, sl]
        elif k == "PW":
            out[k] = [p[sl] for p in v]
        else:
            out[k] = v[sl]
    return out


def _blocks(m, size):
    for a in range(0, m, size):
        yield slice(a, min(m, a + size))


def _set_threads(threads):
    if threads:
        torch.set_num_threads(int(threads))


# --------------------------------------------------------------------------- #
#  H-SMM-K: kernel cells
# --------------------------------------------------------------------------- #
class KernelHSMM:
    """smm.kernel_smm.KernelSMM in pattern space (same arguments and selection rules),
    plus fit_rows / val_rows / exact / G (module docstring)."""

    def __init__(self, features, target, hierarchical=True, parent_policy="precision",
                 h_mult=(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0),
                 gammas=(0.0, 0.5, 1.0), kappa1=1.0, root="student", a0=2.0, K=5, alpha=1.1,
                 lr=0.05, epochs=400, patience=40, seed=0, n_select=2000, T_select=512,
                 select="paired", fit_rows=None, val_rows=None, exact=True, G=4096,
                 block=None, pair_chunk=16_000_000, weight_dtype=torch.float64,
                 h_dtype=np.float64, threads=None, verbose=False, kappa_mults=(1.0,),
                 kappa_root=None):
        self.features, self.target = list(features), target
        self.hierarchical, self.parent_policy = hierarchical, parent_policy
        self.h_mult, self.gammas = tuple(h_mult), tuple(gammas)
        self.kappa1, self.root, self.a0 = float(kappa1), root, float(a0)
        # kappa_mults: multipliers of every cell's borrowing strength, selected on validation
        # data with (h, gamma); kappa_root: pseudo-count of the Student-t root (defaults to
        # kappa1, so that the default reproduces smm.kernel_smm.KernelSMM)
        self.kappa_mults = tuple(float(m) for m in kappa_mults)
        self.kappa_root = float(kappa1 if kappa_root is None else kappa_root)
        self.kmult_ = 1.0
        self.K, self.alpha, self.lr, self.epochs, self.patience = K, alpha, lr, epochs, patience
        self.seed, self.n_select, self.T_select, self.select = seed, n_select, T_select, select
        self.fit_rows, self.val_rows, self.exact, self.G = fit_rows, val_rows, exact, int(G)
        self.block, self.pair_chunk = block, pair_chunk
        self.weight_dtype, self.h_dtype = weight_dtype, h_dtype
        self.threads, self.verbose = threads, verbose

    # ------------------------------------------------------------- helpers
    def _codes(self, df):
        return np.column_stack([self.cats_[c].get_indexer(df[c]) for c in self.features])

    def _bs(self):
        return self.block or max(1, min(4096, 8_000_000 // self.lat.P2))

    def _log_t(self, msg):
        if self.verbose:
            print(f"  [H-SMM-K {time.perf_counter() - self._t0:7.1f}s] {msg}", flush=True)

    def _root_student(self, n0, sy0, sy20):
        loc = sy0 / n0
        s2 = np.maximum(sy20 / n0 - loc ** 2, 1e-12)
        k1, a0 = self.kappa_root, self.a0
        return loc, (a0 - 1.0) * s2 * (k1 + 1.0) / (a0 * k1), 2.0 * a0

    def _recursion(self, st, h, gamma, yq=None, Hk=None, mult=1.0, want_R=False):
        lat = self.lat
        N, SY, SY2 = st["N"], st["SY"], st["SY2"]
        r = N.shape[0]
        M = np.full((r, lat.P2), np.nan); E2 = np.full((r, lat.P2), np.nan)
        dens = np.full((r, lat.P2), np.nan) if Hk is not None else None
        lam = np.zeros((r, lat.P2)); omega = {}
        R = None
        if want_R:                                     # root share r_u of every cell
            R = np.full((r, lat.P2), np.nan); R[:, 0] = 1.0
        n0 = N[:, 0]
        if self.root == "kde":
            M[:, 0] = SY[:, 0] / n0
            E2[:, 0] = SY2[:, 0] / n0 + h * h
            if Hk is not None:
                dens[:, 0] = Hk[:, 0] / n0
        else:
            loc, sc2, nu = self._root_student(n0, SY[:, 0], SY2[:, 0])
            M[:, 0] = loc
            E2[:, 0] = sc2 * nu / (nu - 2.0) + loc ** 2
            if Hk is not None:
                dens[:, 0] = student_t.pdf(yq, nu, loc, np.sqrt(sc2))
        with np.errstate(invalid="ignore", divide="ignore"):
            for k, masks, par in lat.levels:
                kappa = mult * self.kappa1 * math.exp(gamma * (k - 1))
                if k == 1 or not self.hierarchical:
                    P = np.zeros((len(masks), 1), np.int64)
                    w = np.ones((r, len(masks), 1))
                else:
                    P = par
                    if self.parent_policy == "equal":
                        raw = np.ones((r,) + P.shape)
                    else:
                        V = E2[:, P] - M[:, P] ** 2
                        raw = (N[:, P] + 1.0) / (np.maximum(V, 0.0) + 1e-9)
                    w = raw / raw.sum(axis=2, keepdims=True)
                omega[k] = (P, w)
                nt = N[:, masks]
                lt = kappa / (nt + kappa)
                lam[:, masks] = lt
                own = nt > 0
                mbar = (w * M[:, P]).sum(2)
                e2bar = (w * E2[:, P]).sum(2)
                M[:, masks] = np.where(own, (1 - lt) * SY[:, masks] / nt + lt * mbar, np.nan)
                E2[:, masks] = np.where(own, (1 - lt) * (SY2[:, masks] / nt + h * h) + lt * e2bar,
                                        np.nan)
                if Hk is not None:
                    dbar = (w * dens[:, P]).sum(2)
                    dens[:, masks] = np.where(own, (1 - lt) * Hk[:, masks] / nt + lt * dbar, np.nan)
                if want_R:
                    R[:, masks] = np.where(own, lt * (w * R[:, P]).sum(2), np.nan)
        return dict(lam=lam, omega=omega, dens=dens, R=R)

    def _B_root_matched(self, st, rec, pi_mask):
        """Control with the root share of the hierarchy: every cell's distribution is
        (1 - r_u) times its own kernel density plus r_u times the root, with the fitted
        mixture weights. Weight per pattern [r, P2] and root share [r]."""
        lat = self.lat
        N = st["N"]; r = N.shape[0]
        obs = N > 0
        obs[:, 0] = False
        w = np.where(obs, pi_mask[None, :], 0.0)
        z = w.sum(axis=1, keepdims=True)
        any_obs = z[:, 0] > 0
        m = np.where(any_obs[:, None], w / np.where(z > 0, z, 1.0), 0.0)
        R = np.where(obs, rec["R"], 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            own = np.where(obs, m * (1.0 - R) / np.where(obs, N, 1.0), 0.0)
        share = np.where(any_obs, (m * R).sum(1), 1.0)
        if self.root == "kde":
            raise NotImplementedError("root-matched control for a Student-t root only")
        return subset_sum(own, lat.D), share

    def _B(self, st, rec, pi_mask):
        """Weight per pattern [r, P2] and root share [r] (top-down pass + subset sum)."""
        lat = self.lat
        N = st["N"]; r = N.shape[0]; P2 = lat.P2
        obs = N > 0
        obs[:, 0] = False                                   # the root is not a component
        w = np.where(obs, pi_mask[None, :], 0.0)
        z = w.sum(axis=1, keepdims=True)
        any_obs = z[:, 0] > 0
        m = np.where(any_obs[:, None], w / np.where(z > 0, z, 1.0), 0.0)
        m[~any_obs, 0] = 1.0
        lam = rec["lam"]
        rowoff = np.arange(r)[:, None, None] * P2
        with np.errstate(invalid="ignore"):
            for k, masks, _ in reversed(lat.levels):
                P, wk = rec["omega"][k]
                ok = obs[:, masks]
                flow = np.where(ok, m[:, masks] * lam[:, masks], 0.0)
                contrib = np.where(ok[:, :, None], flow[:, :, None] * wk, 0.0)
                idx = (rowoff + P[None, :, :]).ravel()
                m += np.bincount(idx, weights=contrib.ravel(), minlength=r * P2).reshape(r, P2)
            own = np.where(obs, m * (1.0 - lam) / np.where(obs, N, 1.0), 0.0)
        if self.root == "kde":
            own[:, 0] = m[:, 0] / N[:, 0]
            share = np.zeros(r)
        else:
            share = m[:, 0].copy()
        return subset_sum(own, lat.D), share

    def _pi_mask(self, pi):
        out = np.zeros(self.lat.P2)
        out[self.cols_] = pi
        return out

    def _bin_weights(self, A):
        """Linear binning of the observation weights A [r, n] onto the G nodes."""
        r, G = A.shape[0], self.G
        idx = (np.arange(r)[:, None] * G + self.bin_lo_[None, :]).ravel()
        W = np.bincount(idx, weights=(A * (1.0 - self.bin_fr_)[None, :]).ravel(), minlength=r * G)
        W += np.bincount(idx + 1, weights=(A * self.bin_fr_[None, :]).ravel(), minlength=r * G)
        return W.reshape(r, G)

    def _mix_weights(self, st, pi):
        obs = st["N"][:, self.cols_] > 0
        w = np.where(obs, pi[None, :], 0.0)
        z = w.sum(axis=1, keepdims=True)
        return np.where(z > 0, w / np.where(z > 0, z, 1.0), 0.0), (z[:, 0] > 0)

    # ------------------------------------------------------------- weights
    def _fit_weights(self, L, obs, fb, Lv, obsv, fbv):
        torch.manual_seed(self.seed)
        dt = self.weight_dtype
        S = L.shape[1]
        eta = torch.zeros(S, dtype=dt, requires_grad=True)
        opt = torch.optim.Adam([eta], lr=self.lr)
        L, Lv = torch.as_tensor(L, dtype=dt), torch.as_tensor(Lv, dtype=dt)
        fb, fbv = torch.as_tensor(fb, dtype=dt), torch.as_tensor(fbv, dtype=dt)
        obs, obsv = torch.as_tensor(obs), torch.as_tensor(obsv)
        n = self.prior_n_            # training size: the prior keeps its full-data strength

        def mix(logpi, Ld, ob, fall):
            neg = torch.finfo(Ld.dtype).min
            lw = (Ld + logpi[None, :]).masked_fill(~ob, neg)
            lz = logpi[None, :].expand_as(Ld).masked_fill(~ob, neg)
            out = torch.logsumexp(lw, 1) - torch.logsumexp(lz, 1)
            return torch.where(ob.any(1), out, fall)

        best, best_eta, bad = np.inf, eta.detach().clone(), 0
        for _ in range(self.epochs):
            opt.zero_grad()
            lp = torch.log_softmax(eta, 0)
            loss = -mix(lp, L, obs, fb).mean() - (self.alpha - 1.0) * lp.sum() / n
            loss.backward(); opt.step()
            with torch.no_grad():
                v = float(-mix(torch.log_softmax(eta, 0), Lv, obsv, fbv).mean())
            if v < best - 1e-6:
                best, best_eta, bad = v, eta.detach().clone(), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        return torch.softmax(best_eta.to(torch.float64), 0).numpy(), best

    def _dens_matrix(self, st, h, kh, g, yq, mult=1.0):
        """Per row: log component densities [m, S], observed mask, root log density."""
        m = st["N"].shape[0]
        L = np.empty((m, len(self.cols_)), np.float32 if self.weight_dtype == torch.float32
                     else np.float64)
        obs = np.empty((m, len(self.cols_)), bool); fb = np.empty(m)
        for sl in _blocks(m, self._bs()):
            sb = _rows(st, sl)
            rec = self._recursion(sb, h, g, yq[sl], sb["H"][kh], mult=mult)
            L[sl] = _log(rec["dens"][:, self.cols_]); obs[sl] = sb["N"][:, self.cols_] > 0
            fb[sl] = _log(rec["dens"][:, 0])
        return L, obs, fb

    def _cdf_rows(self, st, code, pi, h, g, grid, Phi, mult=1.0):
        """Predictive CDF on `grid` for the rows of st (codes [m, n])."""
        pm = self._pi_mask(pi)
        m = st["N"].shape[0]
        F = np.empty((m, len(grid)))
        for sl in _blocks(m, self._bs()):
            sb = _rows(st, sl)
            B, share = self._B(sb, self._recursion(sb, h, g, mult=mult), pm)
            for s2 in _blocks(sl.stop - sl.start, max(1, self.pair_chunk // self.n_)):
                A = np.take_along_axis(B[s2], code[sl][s2].astype(np.int64), axis=1)
                F[sl][s2] = (A @ Phi) if self.exact else (self._bin_weights(A) @ Phi)
            if self.root == "student":
                loc, sc2, nu = self._root_student(sb["N"][:, 0], sb["SY"][:, 0], sb["SY2"][:, 0])
                F[sl] += share[:, None] * student_t.cdf(grid[None, :], nu, loc[:, None],
                                                        np.sqrt(sc2)[:, None])
        return F

    def _Phi(self, grid, h):
        if self.exact:
            return norm.cdf((grid[None, :] - self.ytr_[:, None]) / h)
        return norm.cdf((grid[None, :] - self.bin_c_[:, None]) / h)

    # ------------------------------------------------------------- fit
    def fit(self, train, val):
        self._t0 = t0 = time.perf_counter()
        _set_threads(self.threads)
        self.cats_ = {c: pd.Index(train[c].unique()) for c in self.features}
        Xtr = self._codes(train)
        self.ytr_ = ytr = train[self.target].to_numpy(float)
        n, D = Xtr.shape
        self.n_, self.lat, self.prior_n_ = n, Lattice(D), n
        self.cols_ = np.arange(1, self.lat.P2)              # components in mask order
        rng = np.random.default_rng(self.seed)
        fold = rng.permutation(n) % self.K
        h0 = 1.06 * ytr.std() * n ** (-0.2)
        hs = [c * h0 for c in self.h_mult]
        Xv = self._codes(val); yv = val[self.target].to_numpy(float)
        sel = rng.choice(len(Xv), min(len(Xv), self.n_select), replace=False)
        sub = np.random.default_rng([self.seed, 1])
        F_rows = (np.arange(n) if self.fit_rows is None or self.fit_rows >= n
                  else np.sort(sub.choice(n, self.fit_rows, replace=False)))
        if self.val_rows is None or self.val_rows >= len(Xv):
            V_rows = np.arange(len(Xv))
        else:
            V_rows = np.sort(sub.choice(len(Xv), self.val_rows, replace=False))
            sel = sub.choice(len(V_rows), min(len(V_rows), self.n_select), replace=False)
        if not self.exact:
            lo, hi = ytr.min(), ytr.max()
            self.bin_c_ = np.linspace(lo, hi, self.G)
            pos = (ytr - lo) / max((hi - lo) / (self.G - 1), 1e-300)
            self.bin_lo_ = np.clip(np.floor(pos).astype(np.int64), 0, self.G - 2)
            self.bin_fr_ = np.clip(pos - self.bin_lo_, 0.0, 1.0)
        self.pairs_ = pairs = Pairs(Xtr, ytr, self.pair_chunk)
        st_tr = pairs.stats(Xtr[F_rows], ytr[F_rows], hs, fold_q=fold[F_rows], fold_tr=fold,
                            h_dtype=self.h_dtype)
        self._log_t(f"cross-fitted pattern sums for {len(F_rows)} rows")
        Xvv, yvv = Xv[V_rows], yv[V_rows]
        st_v = pairs.stats(Xvv, yvv, hs, h_dtype=self.h_dtype)
        code_sel = pairs.codes(Xvv[sel])
        st_sel = _rows({k: v for k, v in st_v.items() if k != "PW"}, sel)
        self._log_t(f"validation pattern sums for {len(V_rows)} rows")
        span = max(6 * max(hs), 3 * ytr.std())
        grid = np.linspace(min(ytr.min(), yv.min()) - span, max(ytr.max(), yv.max()) + span,
                           self.T_select)
        results = []
        for kh, h in enumerate(hs):
            Phi = self._Phi(grid, h)
            for g in self.gammas:
                for mlt in self.kappa_mults:
                    L, obs, fb = self._dens_matrix(st_tr, h, kh, g, ytr[F_rows], mlt)
                    Lv, obsv, fbv = self._dens_matrix(st_v, h, kh, g, yvv, mlt)
                    pi, vnll = self._fit_weights(L, obs, fb, Lv, obsv, fbv)
                    del L, Lv
                    Fs = self._cdf_rows(st_sel, code_sel, pi, h, g, grid, Phi, mlt)
                    rows = _trapz((Fs - (grid[None, :] >= yvv[sel, None])) ** 2, grid)
                    results.append(dict(h_mult=self.h_mult[kh], h=h, gamma=g, mult=mlt, pi=pi,
                                        val_nll=vnll, val_crps=float(rows.mean()), rows=rows))
                    self._log_t(f"h x{self.h_mult[kh]} gamma {g} kappa x{mlt}: val NLL "
                                f"{vnll:.4f} val CRPS {rows.mean():.5g}")
        best = min(results, key=lambda r: r["val_crps"])
        se = float(best["rows"].std(ddof=1) / np.sqrt(len(best["rows"])))
        ok = [r for r in results if r["val_crps"] <= best["val_crps"] + se]

        def largest_h(ok):
            hmax = max(r["h_mult"] for r in ok)
            return min((r for r in ok if r["h_mult"] == hmax), key=lambda r: r["val_crps"])
        ok_p = [r for r in results
                if (r["rows"] - best["rows"]).mean()
                <= (r["rows"] - best["rows"]).std(ddof=1) / np.sqrt(len(r["rows"])) + 1e-15]
        self.choices_ = {"min": best, "1se": largest_h(ok), "paired": largest_h(ok_p)}
        self.selection_ = [{k: v for k, v in r.items() if k not in ("pi", "rows")}
                           for r in results]
        self.use(self.select)
        self.fit_seconds_ = time.perf_counter() - t0
        return self

    def use(self, which):
        c = self.choices_[which]
        self.h_, self.gamma_, self.pi_, self.h_mult_ = c["h"], c["gamma"], c["pi"], c["h_mult"]
        self.kmult_ = c.get("mult", 1.0)
        self.select = which
        return self

    # ------------------------------------------------------------- prediction
    def root_params(self):
        """(loc, scale^2, df) of the Student-t root, or None for root="kde"."""
        if self.root != "student":
            return None
        y = self.ytr_
        loc, sc2, nu = self._root_student(np.array([float(len(y))]), np.array([y.sum()]),
                                          np.array([(y * y).sum()]))
        return float(loc[0]), float(sc2[0]), float(nu)

    def observation_weights(self, df):
        """Weights A(x) [m, n] of the training responses and the root share r(x) [m]:
        p(y | x) = sum_i A_i(x) phi_h(y - y_i) + r(x) t_root(y), as KernelSMM."""
        Xq = self._codes(df)
        pm = self._pi_mask(self.pi_)
        A = np.empty((len(Xq), self.n_)); R = np.empty(len(Xq))
        for sl in _blocks(len(Xq), self._bs()):
            code = self.pairs_.codes(Xq[sl])
            st = self.pairs_.stats(Xq[sl], code=code)
            B, r = self._B(st, self._recursion(st, self.h_, self.gamma_, mult=self.kmult_), pm)
            A[sl] = np.take_along_axis(B, code.astype(np.int64), axis=1)
            R[sl] = r
        return A, R

    def predict(self, df):
        """Predictive mean."""
        Xq = self._codes(df)
        pm = self._pi_mask(self.pi_)
        root = self.root_params()
        out = np.empty(len(Xq))
        for sl in _blocks(len(Xq), self._bs()):
            st = self.pairs_.stats(Xq[sl], raw=("SY",))
            B, r = self._B(st, self._recursion(st, self.h_, self.gamma_, mult=self.kmult_), pm)
            out[sl] = (B * st["SY_raw"]).sum(1) + (r * root[0] if root is not None else 0.0)
        return out

    # ------------------------------------------------------------- scoring
    def score(self, df, T=2048, bins=None, zero=None, variant="hier"):
        """Metric dict and per-row arrays, as smm.kernel_smm.KernelSMM.score.
        variant="root_matched" scores the control in which every cell keeps its own kernel
        density and the root share r_u of the fitted hierarchy (same weights, bandwidth)."""
        t0 = time.perf_counter()
        Xq = self._codes(df); y = df[self.target].to_numpy(float)
        h, g, ytr, pairs = self.h_, self.gamma_, self.ytr_, self.pairs_
        grid = outcome_free_grid(ytr, h, T)          # never depends on the scored outcomes
        Phi = self._Phi(grid, h)
        pm = self._pi_mask(self.pi_)
        out = {k: [] for k in ("mean", "logf", "crps", "lo", "hi", "pb", "dmix", "root")}
        rm = variant == "root_matched"
        bs = self._bs()
        for sl in _blocks(len(y), bs):
            code = pairs.codes(Xq[sl])
            yb = y[sl]
            pw = ()
            if bins is not None:
                bl, bh = bins[0][sl], bins[1][sl]
                pw = (lambda a, b: interval_prob_std((bl[a:b, None] - ytr[None, :]) / h,
                                                     (bh[a:b, None] - ytr[None, :]) / h,
                                                     norm.cdf, norm.sf),)
            st = pairs.stats(Xq[sl], yb, [h], raw=("SY", "H"), pair_w=pw, code=code)
            rec = self._recursion(st, h, g, yb, st["H"][0], mult=self.kmult_, want_R=rm)
            B, r = self._B_root_matched(st, rec, pm) if rm else self._B(st, rec, pm)
            out["root"].append(r)
            mu = (B * st["SY_raw"]).sum(1)
            f = (B * st["H_raw"][0]).sum(1)
            if bins is not None:
                pb = (B * st["PW"][0]).sum(1)
            Fb, mass = np.empty((len(yb), T)), np.empty(len(yb))
            for s2 in _blocks(len(yb), max(1, self.pair_chunk // self.n_)):
                A = np.take_along_axis(B[s2], code[s2].astype(np.int64), axis=1)
                Fb[s2] = (A @ Phi) if self.exact else (self._bin_weights(A) @ Phi)
                mass[s2] = A.sum(1)
            sd, tail = None, kernel_root_tail(mass, grid)
            if self.root == "student":
                loc, sc2, nu = self._root_student(st["N"][:, 0], st["SY"][:, 0], st["SY2"][:, 0])
                mu = mu + r * loc
                f = f + r * student_t.pdf(yb, nu, loc, np.sqrt(sc2))
                Fb = Fb + r[:, None] * student_t.cdf(grid[None, :], nu, loc[:, None],
                                                     np.sqrt(sc2)[:, None])
                sd = np.sqrt(sc2)
                tail = kernel_root_tail(mass, grid, r, loc, sd, nu)
                if bins is not None:
                    s_ = np.sqrt(sc2)
                    pb = pb + r * interval_prob_std(
                        (bl - loc) / s_, (bh - loc) / s_,
                        lambda z: student_t.cdf(z, nu), lambda z: student_t.sf(z, nu))
            w, any_obs = self._mix_weights(st, self.pi_)
            out["dmix"].append(np.where(any_obs, np.nansum(w * np.nan_to_num(
                rec["dens"][:, self.cols_]), 1), rec["dens"][:, 0]))
            out["mean"].append(mu); out["logf"].append(np.log(np.maximum(f, 1e-300)))
            out["crps"].append(crps_on_grid(Fb, grid, yb, tail, sd))
            out["lo"].append(quantile_on_grid(Fb, grid, 0.025, tail, sd))
            out["hi"].append(quantile_on_grid(Fb, grid, 0.975, tail, sd))
            if bins is not None:
                out["pb"].append(pb)
        mean, logf, crps = (np.concatenate(out[k]) for k in ("mean", "logf", "crps"))
        lo, hi = np.concatenate(out["lo"]), np.concatenate(out["hi"])
        # the cell recursion and the observation weights must agree (fitted model only)
        dmix = np.concatenate(out["dmix"])
        self.density_check_ = float(np.max(np.abs(np.log(np.maximum(dmix, 1e-300)) - logf)))
        if not rm:
            assert np.allclose(np.log(np.maximum(dmix, 1e-300)), logf, atol=1e-6, rtol=1e-6)
        cov = (y >= lo) & (y <= hi)
        width = hi - lo
        IS = width + (2 / 0.05) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
        metrics = dict(kind="mixture", RMSE=float(np.sqrt(np.mean((mean - y) ** 2))),
                       MAE=float(np.mean(np.abs(mean - y))), NLL=float(-logf.mean()),
                       CRPS=float(crps.mean()), Cov95=float(cov.mean()),
                       IS95=float(IS.mean()), Width=float(width.mean()))
        rows = dict(nll=-logf, sqerr=(mean - y) ** 2, covered95=cov.astype(int), mean=mean,
                    crps=crps, lo=lo, hi=hi, root=np.concatenate(out["root"]))
        metrics["root_share_mean"] = float(rows["root"].mean())
        if bins is not None:
            ls, rows["ls"] = log_score_terms(np.concatenate(out["pb"]), zero)
            metrics.update(ls)
        self.score_seconds_ = time.perf_counter() - t0
        return metrics, rows


# --------------------------------------------------------------------------- #
#  H-SMM: Student-t cells
# --------------------------------------------------------------------------- #
def _t_cdf(z, nu, gauss_df=C.GAUSSIAN_DF):
    """Student-t CDF, Gaussian for nu >= gauss_df (smm.cells uses GAUSSIAN_DF = 1e7)."""
    nu = np.broadcast_to(nu, np.broadcast_shapes(np.shape(z), np.shape(nu)))
    z = np.broadcast_to(z, nu.shape)
    out = special.ndtr(z)
    t = nu < gauss_df
    if t.any():
        out = np.array(out, copy=True)
        out[t] = special.stdtr(nu[t], z[t])
    return out


class StudentHSMM:
    """H-SMM (Student-t cells pooled toward their drop-one parents, the full dictionary),
    fitted as smm.HRSMM with HierarchicalCellConfig(order_gamma=g, pool_location,
    pool_scale, parent_policy) and the defaults kappa0=1, a0=2, alpha0=0.1, lam=0,
    cross_fit=True, K=5 for each g in `gammas`, keeping the best validation log score."""

    def __init__(self, features, target, gammas=(0.0, 0.5, 1.0), pool_location=True,
                 pool_scale=True, parent_policy="inverse_variance_mixture", kappa0=1.0,
                 a0=2.0, eps=1e-9, alpha0=0.1, lam=0.0, K=5, epochs=400, lr=0.05,
                 patience=40, seed=0, fit_rows=None, val_rows=None, prune_eps=0.0,
                 prune_max=None, gauss_df=C.GAUSSIAN_DF, block=None, pair_chunk=16_000_000,
                 threads=None, verbose=False):
        self.features, self.target = list(features), target
        self.gammas = tuple(gammas)
        self.pool_location, self.pool_scale = pool_location, pool_scale
        self.parent_policy = parent_policy
        self.kappa0, self.a0, self.eps = float(kappa0), float(a0), float(eps)
        self.alpha0, self.lam, self.K = alpha0, lam, K
        self.epochs, self.lr, self.patience, self.seed = epochs, lr, patience, seed
        self.fit_rows, self.val_rows, self.prune_eps = fit_rows, val_rows, prune_eps
        self.prune_max, self.gauss_df = prune_max, float(gauss_df)
        self.block, self.pair_chunk, self.threads, self.verbose = block, pair_chunk, threads, verbose

    def _codes(self, df):
        return np.column_stack([self.cats_[c].get_indexer(df[c]) for c in self.features])

    def _bs(self):
        return self.block or max(1, min(4096, 8_000_000 // self.lat.P2))

    def _log_t(self, msg):
        if self.verbose:
            print(f"  [H-SMM {time.perf_counter() - self._t0:7.1f}s] {msg}", flush=True)

    def _prior(self, N, SY, SY2):
        """Per-row empirical-Bayes prior from the root sums (centered y): m0, b0."""
        n0 = N[:, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            m0 = SY[:, 0] / n0
            var = SY2[:, 0] / n0 - m0 ** 2
        var = np.where(np.isfinite(var) & (var > 0), var, 1.0)
        return m0, (self.a0 - 1.0) * var

    def _cells(self, st, gamma):
        """Student-t parameters of every cell [r, P2] (centered location)."""
        lat, a0 = self.lat, self.a0
        N, SY, SY2 = st["N"], st["SY"], st["SY2"]
        r = N.shape[0]
        m0, b0 = self._prior(N, SY, SY2)
        glob_m, glob_v = m0, b0 / (a0 - 1.0)
        out = {k: np.zeros((r, lat.P2)) for k in ("loc", "scale2", "df", "es", "vm")}
        pv = np.zeros((r, lat.P2))
        pool = self.pool_location or self.pool_scale
        with np.errstate(invalid="ignore", divide="ignore"):
            for k, masks, par in lat.levels:
                kappa = self.kappa0 * math.exp(gamma * (k - 1))
                nt = N[:, masks]
                seen = nt > 0
                ns = np.where(seen, nt, 1.0)
                mean = SY[:, masks] / ns
                S = np.maximum(SY2[:, masks] - SY[:, masks] * mean, 0.0)
                if k == 1 or not pool:
                    mb = np.broadcast_to(glob_m[:, None], nt.shape)
                    vb = np.broadcast_to(glob_v[:, None], nt.shape)
                else:
                    lp, pvp = out["loc"][:, par], pv[:, par]
                    raw = (np.ones_like(lp) if self.parent_policy == "equal"
                           else (N[:, par] + 1.0) / (pvp + self.eps))
                    w = raw / raw.sum(axis=2, keepdims=True)
                    mb = (w * lp).sum(2)
                    vb = (w * (pvp + (lp - mb[:, :, None]) ** 2)).sum(2)
                    if not self.pool_location:
                        mb = np.broadcast_to(glob_m[:, None], nt.shape)
                    if not self.pool_scale:
                        vb = np.broadcast_to(glob_v[:, None], nt.shape)
                p = C.student_t_params_from_arrays(np.where(seen, nt, 0.0), np.where(seen, mean, 0.0),
                                                   np.where(seen, S, 0.0), mb, kappa, a0,
                                                   (a0 - 1.0) * vb)
                out["loc"][:, masks] = p["loc"]; out["scale2"][:, masks] = p["scale2"]
                out["df"][:, masks] = p["df"]; out["es"][:, masks] = p["e_sigma2"]
                out["vm"][:, masks] = p["var_mu"]
                pv[:, masks] = p["e_sigma2"] + p["var_mu"]
        fb = C.student_t_params_from_arrays(np.zeros(r), m0, np.zeros(r), m0, self.kappa0, a0, b0)
        return out, fb

    def _components(self, st, gamma):
        """Components in smm subset order, float32 as smm's batch_components, with
        unseen cells filled by the prior predictive; plus mask and per-row fallback."""
        cells, fb = self._cells(st, gamma)
        cols = self.lat.comb
        mask = st["N"][:, cols] > 0
        shift = self.shift_
        c = {}
        for key, fkey in (("loc", "loc"), ("scale2", "scale2"), ("df", "df"),
                          ("e_sigma2", "e_sigma2"), ("var_mu", "var_mu")):
            src = cells[{"e_sigma2": "es", "var_mu": "vm"}.get(key, key)][:, cols]
            fill = fb[fkey][:, None]
            if key == "loc":
                src, fill = src + shift, fill + shift
            c[key] = np.where(mask, src, fill).astype(np.float32)
        c["n"] = st["N"][:, cols].astype(np.float32)
        c["mask"] = mask
        c["fb"] = {k: (fb[k] + (shift if k == "loc" else 0.0)) for k in
                   ("loc", "scale2", "df", "e_sigma2", "var_mu")}
        return c

    def _comp_block(self, st, gamma):
        m = st["N"].shape[0]
        parts = [self._components(_rows(st, sl), gamma) for sl in _blocks(m, self._bs())]
        out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "fb"}
        out["fb"] = {k: np.concatenate([p["fb"][k] for p in parts]) for k in parts[0]["fb"]}
        return out

    # ------------------------------------------------------------- weights
    def _fit_weights(self, cF, yF, cV, yV):
        """smm.SMM.fit: Adam on the masked mixture negative log-posterior (fallback per
        row, reduction="mean"), early-stopped on the validation loss (alpha = 1, no
        fallback), with the component log densities computed once."""
        S = cF["loc"].shape[1]
        yt = torch.tensor(yF.astype(np.float32))
        lc = C.student_t_logpdf(yt.unsqueeze(1), torch.tensor(cF["loc"]),
                                torch.tensor(cF["scale2"]), torch.tensor(cF["df"]))
        fbt = C.student_t_logpdf(yt, *(torch.as_tensor(cF["fb"][k].astype(np.float32))
                                       for k in ("loc", "scale2", "df")))
        mask = torch.tensor(cF["mask"]); none = ~mask.any(1)
        yv = torch.tensor(yV.astype(np.float32))
        lcv = C.student_t_logpdf(yv.unsqueeze(1), torch.tensor(cV["loc"]),
                                 torch.tensor(cV["scale2"]), torch.tensor(cV["df"]))
        maskv = torch.tensor(cV["mask"])
        neg = torch.finfo(torch.float32).min
        alpha_m1 = order_aware_alpha(self.subsets_, self.alpha0, self.lam) - 1.0
        B = self.prior_n_            # training size: the prior keeps its full-data strength

        def log_px(lp, lcomp, mk):
            lw = (lcomp + lp.unsqueeze(0)).masked_fill(~mk, neg)
            lz = lp.unsqueeze(0).expand_as(lw).masked_fill(~mk, neg)
            return torch.logsumexp(lw, 1) - torch.logsumexp(lz, 1)

        torch.manual_seed(self.seed)
        model = SubsetWeightsModel(S)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        best, bad = (float("inf"), None), 0
        for _ in range(self.epochs):
            opt.zero_grad()
            lp = torch.nn.functional.log_softmax(model(), dim=0)
            lpx = torch.where(none, fbt, log_px(lp, lc, mask))
            loss = -lpx.mean() - (alpha_m1 * lp).sum() / B
            loss.backward(); opt.step()
            with torch.no_grad():
                lpv = torch.nn.functional.log_softmax(model(), dim=0)
                monitor = float((-log_px(lpv, lcv, maskv).mean() - (1.0 - 1.0) * lpv.sum()
                                 / yv.size(0)).item())
            if monitor < best[0] - 1e-6:
                best, bad = (monitor, {k: v.clone() for k, v in model.state_dict().items()}), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best[1] is not None:
            model.load_state_dict(best[1])
        return torch.softmax(model.eta.detach(), dim=0).numpy()       # float32, as SMM

    # ------------------------------------------------------------- mixture scores
    def _tilde(self, c, pi):
        piw = pi[None, :] * c["mask"]
        vm = piw.sum(axis=1)
        tilde = piw / np.where(vm > 0, vm, 1.0)[:, None]
        none = ~(vm > 0)                       # no observed cell with positive weight
        if none.any():
            for k in ("loc", "scale2", "df", "e_sigma2", "var_mu"):
                c[k][none, :] = c["fb"][k][none, None].astype(np.float32)
            tilde[none, :] = 1.0 / tilde.shape[1]
        c["tilde"] = tilde
        return c

    @staticmethod
    def _variance(c):
        mean = (c["tilde"] * c["loc"]).sum(axis=1)
        A = (c["tilde"] * c["e_sigma2"]).sum(axis=1)
        Bv = (c["tilde"] * c["var_mu"]).sum(axis=1)
        Cv = (c["tilde"] * (c["loc"] - mean[:, None]) ** 2).sum(axis=1)
        return mean, A + Bv + Cv

    @staticmethod
    def _mix_logpdf(c, y):
        lp = C.student_t_logpdf_np(y[:, None], c["loc"], c["scale2"], c["df"])
        w = c["tilde"].astype(np.float64)
        logw = np.full(w.shape, -np.inf)
        np.log(w, where=w > 0, out=logw)
        m = np.max(logw + lp, axis=1, keepdims=True)
        return m[:, 0] + np.log(np.exp(logw + lp - m).sum(axis=1))

    def _mix_cdf(self, c, grid):
        z = (grid - c["loc"].astype(np.float64)[:, :, None]) / np.sqrt(
            c["scale2"].astype(np.float64))[:, :, None]
        return (c["tilde"].astype(np.float64)[:, :, None]
                * _t_cdf(z, c["df"].astype(np.float64)[:, :, None], self.gauss_df)).sum(axis=1)

    def _prune(self, c):
        """Smallest prefix of each row's components (by weight) holding >= 1 - prune_eps,
        at most prune_max components; weights renormalized. The weight dropped per row is
        recorded in dropped_ (max and mean are reported by `score`)."""
        if not self.prune_eps and not self.prune_max:
            return c
        t = c["tilde"].astype(np.float64)
        order = np.argsort(-t, axis=1, kind="stable")
        ts = np.take_along_axis(t, order, axis=1)
        keep = np.cumsum(ts, axis=1) - ts < 1.0 - self.prune_eps   # include the crossing one
        if self.prune_max:
            keep[:, self.prune_max:] = False
        Mx = int(keep.sum(1).max())
        idx = order[:, :Mx]
        out = {k: np.take_along_axis(c[k], idx, axis=1)
               for k in ("loc", "scale2", "df", "e_sigma2", "var_mu")}
        w = np.where(keep[:, :Mx], ts[:, :Mx], 0.0)
        kept = w.sum(1)
        out["tilde"] = w / kept[:, None]
        self.max_kept_ = max(getattr(self, "max_kept_", 0), Mx)
        self.dropped_.append(1.0 - kept)
        return out

    def _scores(self, c, y, bins, grid_size=512, span=10.0, ispan=12.0, iters=60):
        mean, total = self._variance(c)
        logf = self._mix_logpdf(c, y)
        cp = self._prune(c)
        chunk = max(1, int(2e7 // (cp["loc"].shape[1] * grid_size)))
        std = np.sqrt(np.maximum(total, 1e-12))
        crps, lo_q, hi_q, pb = (np.empty(len(y)) for _ in range(4))

        def one(sl):
            cs = {k: cp[k][sl] for k in ("loc", "scale2", "df", "tilde")}
            m_, s_, yb = mean[sl], std[sl], y[sl]
            lo = np.minimum(m_ - span * s_, yb - span * s_)
            hi = np.maximum(m_ + span * s_, yb + span * s_)
            grid = lo[:, None] + (hi - lo)[:, None] * np.linspace(0.0, 1.0, grid_size)[None, :]
            F = self._mix_cdf(cs, grid[:, None, :])
            step = (grid[:, -1] - grid[:, 0]) / (grid_size - 1)
            integ = (F - (grid >= yb[:, None]).astype(float)) ** 2
            crps[sl] = step * (integ.sum(axis=1) - 0.5 * (integ[:, 0] + integ[:, -1]))
            for q, dst in ((0.025, lo_q), (0.975, hi_q)):
                a, b = m_ - ispan * s_, m_ + ispan * s_
                for _ in range(iters):
                    mid = 0.5 * (a + b)
                    up = self._mix_cdf(cs, mid[:, None, None])[:, 0] > q
                    b = np.where(up, mid, b); a = np.where(up, a, mid)
                dst[sl] = 0.5 * (a + b)
            if bins is not None:
                bl, bh = bins[0][sl], bins[1][sl]
                loc = cs["loc"].astype(float); sd = np.sqrt(cs["scale2"].astype(float))
                nu = cs["df"].astype(float)
                zl, zh = (bl[:, None] - loc) / sd, (bh[:, None] - loc) / sd
                gdf = self.gauss_df
                pt = interval_prob_std(zl, zh, lambda z: _t_cdf(z, nu, gdf),
                                       lambda z: _t_cdf(-z, nu, gdf))
                pb[sl] = (cs["tilde"].astype(float) * pt).sum(1)

        slices = list(_blocks(len(y), chunk))
        if self.threads and self.threads > 1 and len(slices) > 1:
            from concurrent.futures import ThreadPoolExecutor   # numpy/scipy ufuncs release the GIL
            with ThreadPoolExecutor(int(self.threads)) as ex:
                list(ex.map(one, slices))
        else:
            for sl in slices:
                one(sl)
        return dict(mean=mean, logf=logf, crps=crps, lo=lo_q, hi=hi_q,
                    pb=pb if bins is not None else None)

    # ------------------------------------------------------------- fit
    def fit(self, train, val):
        self._t0 = t0 = time.perf_counter()
        _set_threads(self.threads)
        self.cats_ = {c: pd.Index(train[c].unique()) for c in self.features}
        Xtr = self._codes(train)
        ytr = train[self.target].to_numpy(float)
        n, D = Xtr.shape
        self.lat, self.prior_n_ = Lattice(D), n
        self.subsets_ = [tuple(self.features[d] for d in range(D) if m >> d & 1)
                         for m in self.lat.comb]
        self.shift_ = float(ytr.mean())
        fold = np.empty(n, np.int64)
        for f, idx in enumerate(make_folds(n, self.K, self.seed)):
            fold[idx] = f
        Xv = self._codes(val); yv = val[self.target].to_numpy(float)
        sub = np.random.default_rng([self.seed, 1])
        F_rows = (np.arange(n) if self.fit_rows is None or self.fit_rows >= n
                  else np.sort(sub.choice(n, self.fit_rows, replace=False)))
        V_rows = (np.arange(len(Xv)) if self.val_rows is None or self.val_rows >= len(Xv)
                  else np.sort(sub.choice(len(Xv), self.val_rows, replace=False)))
        self.pairs_ = pairs = Pairs(Xtr, ytr - self.shift_, self.pair_chunk)
        st_F = pairs.stats(Xtr[F_rows], fold_q=fold[F_rows], fold_tr=fold)
        st_V = pairs.stats(Xv[V_rows])
        self._log_t(f"pattern sums for {len(F_rows)} fit rows and {len(V_rows)} validation rows")
        best = (np.inf, None, None)
        self.selection_ = []
        for g in self.gammas:
            cF = self._comp_block(st_F, g)
            cV = self._comp_block(st_V, g)
            pi = self._fit_weights(cF, ytr[F_rows], cV, yv[V_rows])
            v = float(-self._mix_logpdf(self._tilde(cV, pi), yv[V_rows]).mean())
            self.selection_.append(dict(gamma=g, val_nll=v))
            self._log_t(f"gamma {g}: validation NLL {v:.5f}")
            if v < best[0]:
                best = (v, pi, g)
            del cF, cV
        self.val_nll_, self.pi_, self.gamma_ = best
        self.fit_seconds_ = time.perf_counter() - t0
        return self

    def components(self, df):
        """Test-time components (full-training cells) with mixture weights."""
        st = self.pairs_.stats(self._codes(df))
        return self._tilde(self._comp_block(st, self.gamma_), self.pi_)

    def predict(self, df, return_std=False):
        """Predictive mean (and standard deviation of the mixture, A + B + C)."""
        Xq = self._codes(df)
        mean, var = np.empty(len(Xq)), np.empty(len(Xq))
        for sl in _blocks(len(Xq), self._bs()):
            c = self._tilde(self._components(self.pairs_.stats(Xq[sl]), self.gamma_), self.pi_)
            mean[sl], var[sl] = self._variance(c)
        return (mean, np.sqrt(np.maximum(var, 0.0))) if return_std else mean

    def score(self, df, bins=None, zero=None):
        t0 = time.perf_counter()
        Xq = self._codes(df); y = df[self.target].to_numpy(float)
        parts, self.dropped_ = [], []
        for sl in _blocks(len(y), self._bs()):
            st = self.pairs_.stats(Xq[sl])
            c = self._tilde(self._components(st, self.gamma_), self.pi_)
            parts.append(self._scores(c, y[sl], None if bins is None
                                      else (bins[0][sl], bins[1][sl])))
        cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "pb"}
        mean, logf, lo, hi = cat["mean"], cat["logf"], cat["lo"], cat["hi"]
        cov = (y >= lo) & (y <= hi)
        width = hi - lo
        IS = width + (2 / 0.05) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
        metrics = dict(kind="mixture", RMSE=float(np.sqrt(np.mean((mean - y) ** 2))),
                       MAE=float(np.mean(np.abs(mean - y))), NLL=float(-logf.mean()),
                       CRPS=float(cat["crps"].mean()), Cov95=float(cov.mean()),
                       IS95=float(IS.mean()), Width=float(width.mean()))
        rows = dict(nll=-logf, sqerr=(mean - y) ** 2, covered95=cov.astype(int), mean=mean,
                    crps=cat["crps"], lo=lo, hi=hi)
        if bins is not None:
            ls, rows["ls"] = log_score_terms(np.concatenate([p["pb"] for p in parts]), zero)
            metrics.update(ls)
        if self.dropped_:
            d = np.concatenate(self.dropped_)
            self.dropped_max_, self.dropped_mean_ = float(d.max()), float(d.mean())
        self.score_seconds_ = time.perf_counter() - t0
        return metrics, rows
