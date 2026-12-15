"""
Subset mixtures with hierarchical kernel cells (experimental).

Hierarchical SMM gives every cell a parametric (Student-t) predictive distribution.
Here each cell's predictive distribution is nonparametric:

    p_0(y) = (1/n) sum_i phi_h(y - y_i)                        (root: kernel density)
    p_u(y) = (1 - lam_u) (1/n_u) sum_{i in I_u} phi_h(y - y_i)
             + lam_u sum_{p in P(u)} omega_up p_p(y),           lam_u = kappa_|s| / (n_u + kappa_|s|)

with P(u) the cells obtained by dropping one feature (the root for order one) and
omega_up proportional to (n_p + 1) / (V_p + eps), V_p the variance of p_p, as in H-SMM.
The cells are combined with global mixture weights over subsets, fitted by a
cross-fitted log score and renormalized over the cells observed at each input.

Unrolling the recursion, every cell and the whole predictive distribution are
weighted kernel densities of the training responses,

    p(y | x) = sum_i A_i(x) phi_h(y - y_i),   A_i(x) >= 0,  sum_i A_i(x) = 1,

where A(x) are the observation weights of Proposition 1 of the H-SMM paper (the
mean is sum_i A_i(x) y_i). With root="student" the root is instead the conjugate
prior predictive t_{2 a0}, which gives every predictive distribution a heavy-tailed
share; A(x) then sums to one minus that share.

Computation. A training row j belongs to the cell of subset t at x exactly when t
is contained in the set of features that j shares with x (its "pattern"). Sums
over cells are therefore superset sums of sums over patterns, which are
accumulated in one pass over (query, training row) pairs. The cell recursion then
runs on these sums, vectorized over queries, at cost O(D 2^D) per query. Cross-
fitting excludes pairs in the same fold, so every out-of-fold quantity (cells,
parents, parent weights, root) is computed from the other folds.

Hyperparameters: kappa_k = kappa1 exp(gamma (k - 1)); the bandwidth h = c h0 with
h0 = 1.06 sd(y) n^(-1/5). (gamma, c) are selected on the validation split by CRPS,
because with tied responses the validation log score increases without bound as
h -> 0. Three rules are computed from the same fits and kept in `choices_`
(`use(name)` switches): "1se" takes the largest h whose mean validation CRPS is
within one standard error of the minimum; "paired" uses instead the standard error
of the per-row CRPS difference from the minimizing configuration; "min" takes the
minimizer.
"""

import math
import time

import numpy as np
import torch
from scipy.stats import norm, t as student_t

from .scoring import (crps_on_grid, interval_prob_std, kernel_root_tail, log_score_terms,
                      outcome_free_grid, quantile_on_grid)

SQRT2PI = math.sqrt(2.0 * math.pi)


def _popcount(m):
    return bin(m).count("1")


def _superset_sum(a, D):
    """In place: a[..., t] <- sum over masks P containing t of a[..., P]."""
    P2 = 1 << D
    for d in range(D):
        bit = 1 << d
        lo = np.array([m for m in range(P2) if not m & bit])
        a[..., lo] += a[..., lo | bit]
    return a


def _trapz(f, t):
    return np.sum(0.5 * (f[..., 1:] + f[..., :-1]) * np.diff(t), axis=-1)


class KernelSMM:
    def __init__(self, features, target, hierarchical=True, parent_policy="precision",
                 h_mult=(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0), gammas=(0.0, 0.5, 1.0),
                 kappa1=1.0, root="student", a0=2.0, K=5, alpha=1.1, lr=0.05, epochs=400,
                 patience=40, seed=0, n_select=2000, T_select=512, pair_chunk=4_000_000,
                 select="paired"):
        self.features, self.target = list(features), target
        self.hierarchical, self.parent_policy = hierarchical, parent_policy
        self.h_mult, self.gammas = tuple(h_mult), tuple(gammas)
        self.kappa1, self.root, self.a0 = float(kappa1), root, float(a0)
        self.K, self.alpha, self.lr, self.epochs, self.patience = K, alpha, lr, epochs, patience
        self.seed, self.n_select, self.T_select = seed, n_select, T_select
        self.pair_chunk = int(pair_chunk)
        self.select = select

    # ================================================================ encoding
    def _codes(self, df):
        return np.column_stack([self.cats_[c].get_indexer(df[c]) for c in self.features])

    def _pattern_codes(self, Xq):
        """Pattern (bitmask of shared features) of every (query, training row) pair."""
        code = np.zeros((len(Xq), len(self.Xtr_)), np.int64)
        for d in range(self.D_):
            code |= (Xq[:, d, None] == self.Xtr_[None, :, d]).astype(np.int64) << d
        return code

    # ================================================================ pair pass
    def _pattern_stats(self, Xq, yq, hs, fold_q=None):
        """Per query and pattern: count, sum y, sum y^2 of training rows, and for each
        h the kernel sum sum_j phi_h(yq - y_j). Pairs in the same fold are excluded
        when fold_q is given (cross-fitting)."""
        D, P2, y = self.D_, 1 << self.D_, self.ytr_
        m, n = len(Xq), len(y)
        N = np.zeros((m, P2)); SY = np.zeros((m, P2)); SY2 = np.zeros((m, P2))
        H = np.zeros((len(hs), m, P2))
        c = max(1, self.pair_chunk // n)
        for a in range(0, m, c):
            b = min(m, a + c); r = b - a
            code = self._pattern_codes(Xq[a:b])
            idx = np.arange(r)[:, None] * P2 + code
            if fold_q is not None:
                idx = np.where(fold_q[a:b, None] == self.fold_[None, :], r * P2, idx)
            idx = idx.ravel(); L = r * P2 + 1
            N[a:b] = np.bincount(idx, minlength=L)[:-1].reshape(r, P2)
            yy = np.broadcast_to(y, (r, n)).ravel()
            SY[a:b] = np.bincount(idx, weights=yy, minlength=L)[:-1].reshape(r, P2)
            SY2[a:b] = np.bincount(idx, weights=yy * yy, minlength=L)[:-1].reshape(r, P2)
            if len(hs):
                d2 = ((yq[a:b, None] - y[None, :]) ** 2).ravel()
                for k, h in enumerate(hs):
                    w = np.exp(-0.5 * d2 / (h * h)) / (h * SQRT2PI)
                    H[k, a:b] = np.bincount(idx, weights=w, minlength=L)[:-1].reshape(r, P2)
        for arr in (N, SY, SY2):
            _superset_sum(arr, D)
        _superset_sum(H, D)
        return dict(N=N, SY=SY, SY2=SY2, H=H)

    # ================================================================ recursion
    def _root_student(self, n0, sy0, sy20):
        loc = sy0 / n0
        s2 = np.maximum(sy20 / n0 - loc ** 2, 1e-12)
        k1, a0 = self.kappa1, self.a0
        scale2 = (a0 - 1.0) * s2 * (k1 + 1.0) / (a0 * k1)
        nu = 2.0 * a0
        return loc, scale2, nu

    def _recursion(self, st, h, gamma, yq=None, Hk=None):
        """Cell-level recursion for every query. Returns per (query, mask): mean m,
        second moment E2, density at yq (if Hk given), lam, parent weights, observed."""
        D, P2 = self.D_, 1 << self.D_
        N, SY, SY2 = st["N"], st["SY"], st["SY2"]
        mq = N.shape[0]
        M = np.full((mq, P2), np.nan); E2 = np.full((mq, P2), np.nan)
        dens = np.full((mq, P2), np.nan) if Hk is not None else None
        lam = np.zeros((mq, P2)); omega = {}
        obs = N > 0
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
            for tm in sorted(range(1, P2), key=_popcount):
                k = _popcount(tm)
                kappa = self.kappa1 * math.exp(gamma * (k - 1))
                if k == 1 or not self.hierarchical:
                    par = [0]
                else:
                    par = [tm ^ (1 << d) for d in range(D) if tm & (1 << d)]
                if len(par) == 1:
                    w = np.ones((mq, 1))
                else:
                    if self.parent_policy == "equal":
                        raw = np.ones((mq, len(par)))
                    else:
                        V = np.stack([E2[:, p] - M[:, p] ** 2 for p in par], axis=1)
                        npar = np.stack([N[:, p] for p in par], axis=1)
                        raw = (npar + 1.0) / (np.maximum(V, 0.0) + 1e-9)
                    w = raw / raw.sum(axis=1, keepdims=True)
                omega[tm] = (par, w)
                nt = N[:, tm]
                lt = kappa / (nt + kappa)
                lam[:, tm] = lt
                mbar = sum(w[:, j] * M[:, p] for j, p in enumerate(par))
                e2bar = sum(w[:, j] * E2[:, p] for j, p in enumerate(par))
                own = obs[:, tm]
                M[:, tm] = np.where(own, (1 - lt) * SY[:, tm] / nt + lt * mbar, np.nan)
                E2[:, tm] = np.where(own, (1 - lt) * (SY2[:, tm] / nt + h * h) + lt * e2bar,
                                     np.nan)
                if Hk is not None:
                    dbar = sum(w[:, j] * dens[:, p] for j, p in enumerate(par))
                    dens[:, tm] = np.where(own, (1 - lt) * Hk[:, tm] / nt + lt * dbar, np.nan)
        return dict(M=M, E2=E2, dens=dens, lam=lam, omega=omega, obs=obs)

    def _beta(self, st, rec):
        """Per-row weight that each cell's distribution gives to a training row with
        pattern P (columns 0..P2-1), plus its root share (column P2)."""
        D, P2 = self.D_, 1 << self.D_
        N = st["N"]; mq = N.shape[0]
        beta = np.zeros((mq, P2, P2 + 1))
        if self.root == "kde":
            beta[:, 0, :P2] = 1.0 / N[:, [0]]
        else:
            beta[:, 0, P2] = 1.0
        contains = np.array([[(P & tm) == tm for P in range(P2)] for tm in range(P2)], float)
        with np.errstate(invalid="ignore", divide="ignore"):
            for tm in sorted(range(1, P2), key=_popcount):
                par, w = rec["omega"][tm]
                lt = rec["lam"][:, tm]
                own = np.zeros((mq, P2 + 1))
                own[:, :P2] = contains[tm][None, :] / N[:, [tm]]
                pb = sum(w[:, [j]] * beta[:, p, :] for j, p in enumerate(par))
                b = (1 - lt)[:, None] * own + lt[:, None] * pb
                beta[:, tm, :] = np.where(rec["obs"][:, [tm]], b, 0.0)
        return beta

    # ================================================================ mixture
    def _mixture_logpdf(self, logpi, Ld, obs, fallback):
        """Masked, renormalized mixture log density; rows without cells use fallback."""
        neg = torch.finfo(Ld.dtype).min
        lw = (Ld + logpi[None, :]).masked_fill(~obs, neg)
        lz = logpi[None, :].expand_as(Ld).masked_fill(~obs, neg)
        out = torch.logsumexp(lw, 1) - torch.logsumexp(lz, 1)
        return torch.where(obs.any(1), out, fallback)

    def _fit_weights(self, L, obs, fb, Lv, obsv, fbv):
        torch.manual_seed(self.seed)
        S = L.shape[1]
        eta = torch.zeros(S, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([eta], lr=self.lr)
        L, obs, fb = map(torch.as_tensor, (L, obs, fb))
        Lv, obsv, fbv = map(torch.as_tensor, (Lv, obsv, fbv))
        n = L.shape[0]
        best, best_eta, bad = np.inf, eta.detach().clone(), 0
        for _ in range(self.epochs):
            opt.zero_grad()
            lp = torch.log_softmax(eta, 0)
            loss = (-self._mixture_logpdf(lp, L, obs, fb).mean()
                    - (self.alpha - 1.0) * lp.sum() / n)
            loss.backward(); opt.step()
            with torch.no_grad():
                v = float(-self._mixture_logpdf(torch.log_softmax(eta, 0), Lv, obsv, fbv).mean())
            if v < best - 1e-6:
                best, best_eta, bad = v, eta.detach().clone(), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        return torch.softmax(best_eta, 0).numpy(), best

    @staticmethod
    def _log(x):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(np.where(np.isfinite(x) & (x > 0), x, 1e-300))

    # ================================================================ fit
    def fit(self, train, val, cache=None):
        """Fit on `train`, selecting (h, gamma) on `val`. `cache` (another fitted
        model's `cache_` on the same data and seed) reuses the pairwise statistics,
        which do not depend on the pooling rule."""
        t0 = time.perf_counter()
        self.cats_ = {c: __import__("pandas").Index(train[c].unique()) for c in self.features}
        self.Xtr_ = self._codes(train)
        self.ytr_ = train[self.target].to_numpy(float)
        n, self.D_ = self.Xtr_.shape
        D, P2 = self.D_, 1 << self.D_
        rng = np.random.default_rng(self.seed)
        self.fold_ = rng.permutation(n) % self.K
        h0 = 1.06 * self.ytr_.std() * n ** (-0.2)
        hs = [c * h0 for c in self.h_mult]

        Xv = self._codes(val); yv = val[self.target].to_numpy(float)
        sel = rng.choice(len(Xv), min(len(Xv), self.n_select), replace=False)
        if cache is not None:
            assert np.array_equal(cache["fold"], self.fold_) and np.allclose(cache["hs"], hs)
            st_tr, st_v, code_sel = cache["st_tr"], cache["st_v"], cache["code_sel"]
        else:
            st_tr = self._pattern_stats(self.Xtr_, self.ytr_, hs, fold_q=self.fold_)
            st_v = self._pattern_stats(Xv, yv, hs)
            code_sel = self._pattern_codes(Xv[sel])
        self.cache_ = dict(fold=self.fold_, hs=hs, st_tr=st_tr, st_v=st_v, code_sel=code_sel)
        st_sel = {k: (v[sel] if k != "H" else v[:, sel]) for k, v in st_v.items()}
        span = max(6 * max(hs), 3 * self.ytr_.std())
        grid = np.linspace(min(self.ytr_.min(), yv.min()) - span,
                           max(self.ytr_.max(), yv.max()) + span, self.T_select)

        results = []
        for kh, h in enumerate(hs):
            Phi = norm.cdf((grid[None, :] - self.ytr_[:, None]) / h)
            for g in self.gammas:
                rec_tr = self._recursion(st_tr, h, g, self.ytr_, st_tr["H"][kh])
                rec_v = self._recursion(st_v, h, g, yv, st_v["H"][kh])
                L = self._log(rec_tr["dens"][:, 1:]); obs = rec_tr["obs"][:, 1:]
                Lv = self._log(rec_v["dens"][:, 1:]); obsv = rec_v["obs"][:, 1:]
                pi, vnll = self._fit_weights(L, obs, self._log(rec_tr["dens"][:, 0]),
                                             Lv, obsv, self._log(rec_v["dens"][:, 0]))
                rec_s = self._recursion(st_sel, h, g)
                F = self._cdf_from(st_sel, rec_s, code_sel, pi, Phi, grid, h)
                rows = _trapz((F - (grid[None, :] >= yv[sel, None])) ** 2, grid)
                results.append(dict(h_mult=self.h_mult[kh], h=h, gamma=g, pi=pi,
                                    val_nll=vnll, val_crps=float(rows.mean()), rows=rows))
        best = min(results, key=lambda r: r["val_crps"])
        se = float(best["rows"].std(ddof=1) / np.sqrt(len(best["rows"])))
        ok = [r for r in results if r["val_crps"] <= best["val_crps"] + se]
        hmax = max(r["h_mult"] for r in ok)
        one_se = min((r for r in ok if r["h_mult"] == hmax), key=lambda r: r["val_crps"])
        def largest_h(ok):
            hmax = max(r["h_mult"] for r in ok)
            return min((r for r in ok if r["h_mult"] == hmax), key=lambda r: r["val_crps"])
        ok_p = [r for r in results
                if (r["rows"] - best["rows"]).mean()
                <= (r["rows"] - best["rows"]).std(ddof=1) / np.sqrt(len(r["rows"])) + 1e-15]
        self.choices_ = {"min": best, "1se": one_se, "paired": largest_h(ok_p)}
        self.selection_ = [{k: v for k, v in r.items() if k not in ("pi", "rows")}
                           for r in results]
        self.val_crps_se_ = se
        self.use(self.select)
        self.fit_seconds_ = time.perf_counter() - t0
        return self

    def use(self, which):
        """Switch to the hyperparameters chosen by rule `which` ("1se" or "min")."""
        c = self.choices_[which]
        self.h_, self.gamma_, self.pi_, self.h_mult_ = c["h"], c["gamma"], c["pi"], c["h_mult"]
        self.select = which
        return self

    # ================================================================ prediction
    def _mix_weights(self, rec, pi):
        obs = rec["obs"][:, 1:]
        w = np.where(obs, pi[None, :], 0.0)
        z = w.sum(axis=1, keepdims=True)
        return np.where(z > 0, w / np.where(z > 0, z, 1.0), 0.0), (z[:, 0] > 0)

    def _B(self, st, rec, pi):
        """Mixture weight per pattern (and root share) for each query."""
        beta = self._beta(st, rec)
        w, any_obs = self._mix_weights(rec, pi)
        B = np.einsum("qs,qsp->qp", w, beta[:, 1:, :])
        B[~any_obs] = beta[~any_obs, 0, :]
        return B

    def _cdf_from(self, st, rec, code, pi, Phi, grid, h):
        B = self._B(st, rec, pi)
        P2 = 1 << self.D_
        A = np.take_along_axis(B[:, :P2], code, axis=1)
        F = A @ Phi
        if self.root == "student":
            loc, sc2, nu = self._root_student(st["N"][:, 0], st["SY"][:, 0], st["SY2"][:, 0])
            F += B[:, [P2]] * student_t.cdf(grid[None, :], nu, loc[:, None],
                                             np.sqrt(sc2)[:, None])
        return F

    def observation_weights(self, df):
        """A(x) over training rows (n,) per query, and the root share (0 for root='kde')."""
        Xq = self._codes(df)
        st = self._pattern_stats(Xq, None, [])
        rec = self._recursion(st, self.h_, self.gamma_)
        B = self._B(st, rec, self.pi_)
        P2 = 1 << self.D_
        A = np.take_along_axis(B[:, :P2], self._pattern_codes(Xq), axis=1)
        return A, B[:, P2]

    def predict(self, df):
        """Predictive mean: sum_i A_i(x) y_i plus the root share times the root
        location (the training mean)."""
        A, r = self.observation_weights(df)
        mu = A @ self.ytr_
        return mu + r * self.ytr_.mean() if self.root == "student" else mu

    def cdf_at(self, df, t, chunk=256):
        """Predictive distribution function F(t_q | x_q), one point per query row."""
        Xq = self._codes(df); t = np.asarray(t, float)
        st = self._pattern_stats(Xq, None, [])
        rec = self._recursion(st, self.h_, self.gamma_)
        B = self._B(st, rec, self.pi_)
        P2 = 1 << self.D_
        out = np.empty(len(Xq))
        if self.root == "student":
            loc, sc2, nu = self._root_student(st["N"][:, 0], st["SY"][:, 0], st["SY2"][:, 0])
        for a in range(0, len(Xq), chunk):
            b = min(len(Xq), a + chunk)
            A = np.take_along_axis(B[a:b, :P2], self._pattern_codes(Xq[a:b]), axis=1)
            F = (A * norm.cdf((t[a:b, None] - self.ytr_[None, :]) / self.h_)).sum(1)
            if self.root == "student":
                F = F + B[a:b, P2] * student_t.cdf(t[a:b], nu, loc[a:b], np.sqrt(sc2[a:b]))
            out[a:b] = F
        return out

    def score(self, df, T=2048, chunk=256, bins=None, zero=None):
        """Metric dict (RMSE, MAE, NLL, CRPS, Cov95, IS95, Width) and per-row arrays. bins =
        (lo, hi) recorded-outcome intervals adds the log score of the recorded outcome."""
        Xq = self._codes(df); y = df[self.target].to_numpy(float)
        h = self.h_
        st = self._pattern_stats(Xq, y, [h])
        rec = self._recursion(st, h, self.gamma_, y, st["H"][0])
        B = self._B(st, rec, self.pi_)
        P2 = 1 << self.D_
        grid = outcome_free_grid(self.ytr_, h, T)    # never depends on the scored outcomes
        Phi = norm.cdf((grid[None, :] - self.ytr_[:, None]) / h)
        mean, logf, crps, lo, hi, pbin = [], [], [], [], [], []
        if self.root == "student":
            loc, sc2, nu = self._root_student(st["N"][:, 0], st["SY"][:, 0], st["SY2"][:, 0])
        for a in range(0, len(df), chunk):
            b = min(len(df), a + chunk)
            A = np.take_along_axis(B[a:b, :P2], self._pattern_codes(Xq[a:b]), axis=1)
            r = B[a:b, P2]
            mu = A @ self.ytr_
            f = (A * norm.pdf((y[a:b, None] - self.ytr_[None, :]) / h)).sum(1) / h
            F = A @ Phi
            if self.root == "student":
                mu = mu + r * loc[a:b]
                f = f + r * student_t.pdf(y[a:b], nu, loc[a:b], np.sqrt(sc2[a:b]))
                F = F + r[:, None] * student_t.cdf(grid[None, :], nu, loc[a:b, None],
                                                   np.sqrt(sc2[a:b])[:, None])
            if bins is not None:
                bl, bh = bins[0][a:b], bins[1][a:b]
                pk = interval_prob_std((bl[:, None] - self.ytr_[None, :]) / h,
                                       (bh[:, None] - self.ytr_[None, :]) / h, norm.cdf, norm.sf)
                pb = (A * pk).sum(1)
                if self.root == "student":
                    s_ = np.sqrt(sc2[a:b])
                    pb = pb + r * interval_prob_std(
                        (bl - loc[a:b]) / s_, (bh - loc[a:b]) / s_,
                        lambda z: student_t.cdf(z, nu), lambda z: student_t.sf(z, nu))
                pbin.append(pb)
            mean.append(mu); logf.append(np.log(np.maximum(f, 1e-300)))
            if self.root == "student":
                sd = np.sqrt(sc2[a:b])
                tail = kernel_root_tail(A.sum(1), grid, r, loc[a:b], sd, nu)
            else:
                sd, tail = None, kernel_root_tail(A.sum(1), grid)
            crps.append(crps_on_grid(F, grid, y[a:b], tail, sd))
            lo.append(quantile_on_grid(F, grid, 0.025, tail, sd))
            hi.append(quantile_on_grid(F, grid, 0.975, tail, sd))
        mean, logf, crps = map(np.concatenate, (mean, logf, crps))
        lo, hi = np.concatenate(lo), np.concatenate(hi)
        # the component recursion and the observation weights must agree
        w, any_obs = self._mix_weights(rec, self.pi_)
        dens_mix = np.where(any_obs, np.nansum(w * np.nan_to_num(rec["dens"][:, 1:]), 1),
                            rec["dens"][:, 0])
        assert np.allclose(np.log(np.maximum(dens_mix, 1e-300)), logf, atol=1e-6, rtol=1e-6)
        cov = (y >= lo) & (y <= hi)
        width = hi - lo
        IS = width + (2 / 0.05) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
        metrics = dict(kind="mixture", RMSE=float(np.sqrt(np.mean((mean - y) ** 2))),
                       MAE=float(np.mean(np.abs(mean - y))), NLL=float(-logf.mean()),
                       CRPS=float(crps.mean()), Cov95=float(cov.mean()),
                       IS95=float(IS.mean()), Width=float(width.mean()))
        rows = dict(nll=-logf, sqerr=(mean - y) ** 2, covered95=cov.astype(int), mean=mean,
                    crps=crps, grid=grid, lo=lo, hi=hi)
        if bins is not None:
            ls, rows["ls"] = log_score_terms(np.concatenate(pbin), zero)
            metrics.update(ls)
        return metrics, rows
