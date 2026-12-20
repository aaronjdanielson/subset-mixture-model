"""
Categorical kernel regression and conditional density estimation (Li-Racine).

Product kernel over unordered categorical features (Racine & Li 2004; Ouyang, Li &
Racine 2009): l_j(x_j, x_ij) = 1 if x_ij == x_j and lambda_j in [0, 1] otherwise,
K(x, x_i) = prod_j l_j. Expanding the product over features,

    K(x, x_i) = sum_s c_s 1[x_{i,s} = x_s],   c_s = prod_{j in s}(1 - lambda_j) prod_{j not in s} lambda_j,

so the Nadaraya-Watson estimator is a mixture of the cell means of all subsets
(including the empty subset), m(x) = sum_s c_s n_s(x) ybar_s(x) / sum_s c_s n_s(x)
(paper/hsmm_paper.tex, eq. kernel-expansion). All computations below use that
identity, so they cost O(n 2^D) instead of O(n^2).

Predictive distribution: the kernel conditional density of Hall, Racine & Li (2004),
f(y | x) = sum_i K(x, x_i) phi_h(y - y_i) / sum_i K(x, x_i), whose mean is m(x).

Bandwidths (training data only):
  * lambda by leave-one-out least-squares cross-validation of m (the standard choice
    for categorical regression, Ouyang et al. 2009);
  * h by leave-one-out CRPS of f given lambda. The leave-one-out likelihood is not
    usable here: when responses are tied (53-99% of training responses on five of
    the six benchmarks), it increases without bound as h -> 0. select="1se" takes
    the largest h whose mean leave-one-out CRPS is within one standard error of the
    minimum (one-standard-error rule); select="min" takes the minimizer.
"""

import itertools
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.stats import norm

LAM_MIN = 1e-4
H_MULT = np.geomspace(0.05, 3.0, 13)     # multiples of the normal-reference bandwidth


def _trapz(f, t):
    return np.sum(0.5 * (f[..., 1:] + f[..., :-1]) * np.diff(t), axis=-1)


class LiRacine:
    def __init__(self, cat_cols, target, h_mult=H_MULT, T=1024, n_cv=3000, seed=0,
                 select="paired"):
        self.cat_cols, self.target, self.select = list(cat_cols), target, select
        self.h_mult, self.T, self.n_cv, self.seed = np.asarray(h_mult), T, n_cv, seed

    # -------------------------------------------------------------- encoding
    def _codes(self, df):
        """Integer codes per column from the training categories; unseen -> -1."""
        return np.column_stack([self.cats_[c].get_indexer(df[c]) for c in self.cat_cols])

    def _keys(self, X, s):
        """Integer key of each row's cell for subset s (-1 if a code is unseen)."""
        if not s:
            return np.zeros(len(X), np.int64)
        sub = X[:, list(s)]
        bad = (sub < 0).any(axis=1)
        k = np.ravel_multi_index(np.where(bad[:, None], 0, sub).T, self.dims_[list(s)])
        return np.where(bad, -1, k).astype(np.int64)

    def coef(self, lam):
        return np.prod(np.where(self.incl_, 1.0 - lam[None, :], lam[None, :]), axis=1)

    # -------------------------------------------------------------- fitting
    def fit(self, tr):
        t0 = time.perf_counter()
        self.cats_ = {c: pd.Index(pd.unique(tr[c])) for c in self.cat_cols}
        X = self._codes(tr)
        y = tr[self.target].to_numpy(float)
        n, D = X.shape
        self.dims_ = np.array([len(self.cats_[c]) for c in self.cat_cols])
        self.subsets_ = [s for k in range(D + 1) for s in itertools.combinations(range(D), k)]
        self.incl_ = np.array([[j in s for j in range(D)] for s in self.subsets_])
        self.y_, self.X_ = y, X

        S = len(self.subsets_)
        N, Sm = np.empty((n, S)), np.empty((n, S))
        self.cells_ = []                      # per subset: (sorted keys, ids of train rows)
        for si, s in enumerate(self.subsets_):
            keys = self._keys(X, s)
            uk, ids = np.unique(keys, return_inverse=True)
            cnt = np.bincount(ids).astype(float); sm = np.bincount(ids, weights=y)
            N[:, si], Sm[:, si] = cnt[ids], sm[ids]
            self.cells_.append((uk, ids, cnt))

        # lambda: leave-one-out least-squares cross-validation of the NW mean
        def loo_sse(lam):
            c = self.coef(np.clip(lam, LAM_MIN, 1.0))
            m = ((Sm - y[:, None]) @ c) / ((N - 1.0) @ c)
            return float(np.mean((y - m) ** 2))

        rng = np.random.default_rng(self.seed)
        starts = [np.full(D, v) for v in (0.05, 0.3, 0.7)] + [rng.uniform(0.05, 0.95, D)]
        best = min((minimize(loo_sse, x0, method="L-BFGS-B",
                             bounds=[(LAM_MIN, 1.0)] * D) for x0 in starts),
                   key=lambda r: r.fun)
        self.lam_ = np.clip(best.x, LAM_MIN, 1.0)
        self.cv_mse_ = best.fun

        # h: leave-one-out CRPS of the conditional density, on a subsample of rows
        c = self.coef(self.lam_)
        sub = rng.choice(n, min(n, self.n_cv), replace=False)
        h0 = 1.06 * y.std() * n ** (-0.2)
        hs = h0 * self.h_mult
        t = np.linspace(y.min() - 4 * hs.max(), y.max() + 4 * hs.max(), self.T)
        step = (t[None, :] >= y[sub, None]).astype(float)
        den = (N[sub] - 1.0) @ c
        scores, rows_all = [], []
        for h in hs:
            Phi = norm.cdf((t[None, :] - y[:, None]) / h).astype(np.float32)
            acc = np.zeros((len(sub), self.T))
            for si, (uk, ids, cnt) in enumerate(self.cells_):
                if c[si] < 1e-300:
                    continue
                M = sparse.csr_matrix((np.ones(n, np.float32), (ids, np.arange(n))),
                                      shape=(len(uk), n))
                acc += c[si] * np.asarray(M @ Phi, float)[ids[sub]]
            F = (acc - Phi[sub].astype(float) * c.sum()) / den[:, None]
            rows = _trapz((F - step) ** 2, t)
            rows_all.append(rows); scores.append(float(rows.mean()))
        scores = np.asarray(scores)
        i_min = int(np.argmin(scores))
        se = float(rows_all[i_min].std(ddof=1) / np.sqrt(len(rows_all[i_min])))
        i_1se = int(max(np.flatnonzero(scores <= scores[i_min] + se)))   # largest h
        dif = [r - rows_all[i_min] for r in rows_all]
        ok_p = [i for i, d in enumerate(dif) if d.mean() <= d.std(ddof=1) / np.sqrt(len(d)) + 1e-15]
        self.choices_ = {"min": float(hs[i_min]), "1se": float(hs[i_1se]),
                         "paired": float(hs[max(ok_p)])}
        self.h_ = self.choices_[self.select]
        self.h_scores_ = dict(zip(np.round(self.h_mult, 4), scores))
        self.fit_seconds_ = time.perf_counter() - t0
        return self

    # -------------------------------------------------------------- prediction
    def _test_cells(self, Xte):
        out = []
        for s, (uk, ids, cnt) in zip(self.subsets_, self.cells_):
            k = self._keys(Xte, s)
            pos = np.clip(np.searchsorted(uk, k), 0, len(uk) - 1)
            hit = (k >= 0) & (uk[pos] == k)
            out.append((np.where(hit, pos, -1), hit))
        return out

    def predict_mean(self, te):
        Xte = self._codes(te)
        c = self.coef(self.lam_)
        num = np.zeros(len(te)); den = np.zeros(len(te))
        for si, (pos, hit) in enumerate(self._test_cells(Xte)):
            uk, ids, cnt = self.cells_[si]
            sm = np.bincount(ids, weights=self.y_)
            num[hit] += c[si] * sm[pos[hit]]; den[hit] += c[si] * cnt[pos[hit]]
        return num / den

    def kernel_weights(self, Xte):
        """Direct product-kernel weights K(x, x_i), shape (len(Xte), n)."""
        K = np.ones((len(Xte), len(self.y_)))
        for j in range(Xte.shape[1]):
            K *= np.where(Xte[:, [j]] == self.X_[None, :, j], 1.0, self.lam_[j])
        return K

    def cdf_at(self, te, t, chunk=500):
        """Kernel conditional distribution function F(t_q | x_q), one point per row."""
        Xte = self._codes(te); t = np.asarray(t, float)
        out = np.empty(len(Xte))
        for a in range(0, len(Xte), chunk):
            K = self.kernel_weights(Xte[a:a + chunk])
            w = K / K.sum(axis=1, keepdims=True)
            out[a:a + chunk] = (w * norm.cdf((t[a:a + chunk, None] - self.y_[None, :]) / self.h_)).sum(1)
        return out

    def score(self, te, chunk=500, T=2048, bins=None, zero=None):
        """Metric dicts (keys as experiments.metrics.score) on a test frame.

        Returns (density, gaussian): the kernel conditional density, and a diagnostic
        Gaussian with the same mean and variance (sum_i w_i (y_i - m)^2 + h^2), which
        keeps the kernel weights but removes the nonparametric shape.
        """
        Xte = self._codes(te)
        y_te = te[self.target].to_numpy(float)
        y, h = self.y_, self.h_
        mean = self.predict_mean(te)
        lo_t = min(y.min(), y_te.min()) - 6 * h
        hi_t = max(y.max(), y_te.max()) + 6 * h
        t = np.linspace(lo_t, hi_t, T)
        Phi = norm.cdf((t[None, :] - y[:, None]) / h)              # n x T
        logf, crps, lo, hi, mcheck, var, pbin = [], [], [], [], [], [], []
        from experiments.metrics import interval_prob_std, log_score_terms, gaussian_interval_prob
        for a in range(0, len(te), chunk):
            K = self.kernel_weights(Xte[a:a + chunk])
            w = K / K.sum(axis=1, keepdims=True)
            yy = y_te[a:a + chunk]
            mu = w @ y
            var.append((w * (y[None, :] - mu[:, None]) ** 2).sum(axis=1) + h * h)
            logf.append(np.log(np.maximum(
                (w * norm.pdf((yy[:, None] - y[None, :]) / h)).sum(axis=1) / h, 1e-300)))
            if bins is not None:
                bl, bh = bins[0][a:a + chunk], bins[1][a:a + chunk]
                pk = interval_prob_std((bl[:, None] - y[None, :]) / h,
                                       (bh[:, None] - y[None, :]) / h, norm.cdf, norm.sf)
                pbin.append((w * pk).sum(axis=1))
            F = w @ Phi
            crps.append(_trapz((F - (t[None, :] >= yy[:, None])) ** 2, t))
            Fs = F + 1e-12 * np.arange(T)[None, :]                   # strictly increasing
            lo.append([np.interp(0.025, f, t) for f in Fs])
            hi.append([np.interp(0.975, f, t) for f in Fs])
            mcheck.append(w @ y)
        logf, crps = np.concatenate(logf), np.concatenate(crps)
        lo, hi, mcheck = np.concatenate(lo), np.concatenate(hi), np.concatenate(mcheck)
        assert np.allclose(mcheck, mean, rtol=1e-6, atol=1e-8 * max(1.0, np.abs(y).max())), \
            "subset-cell identity and direct kernel disagree"
        def interval_metrics(lo, hi):
            width = hi - lo
            IS = width + (2 / 0.05) * (np.maximum(lo - y_te, 0) + np.maximum(y_te - hi, 0))
            return dict(Cov95=float(((y_te >= lo) & (y_te <= hi)).mean()),
                        IS95=float(IS.mean()), Width=float(width.mean()))

        point = dict(kind="distributional",
                     RMSE=float(np.sqrt(np.mean((mean - y_te) ** 2))),
                     MAE=float(np.mean(np.abs(mean - y_te))))
        dens = dict(point, NLL=float(-logf.mean()), CRPS=float(crps.mean()),
                    **interval_metrics(lo, hi))
        sd = np.sqrt(np.concatenate(var))
        z = (y_te - mean) / sd
        gauss = dict(point, NLL=float(-norm.logpdf(y_te, mean, sd).mean()),
                     CRPS=float(np.mean(sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z)
                                              - 1 / np.sqrt(np.pi)))),
                     **interval_metrics(mean - 1.959964 * sd, mean + 1.959964 * sd))
        if bins is not None:
            dens.update(log_score_terms(np.concatenate(pbin), zero)[0])
            gauss.update(log_score_terms(gaussian_interval_prob(bins[0], bins[1], mean, sd),
                                         zero)[0])
        return dens, gauss


class LiRacineCRPS(LiRacine):
    """The same estimator with the predictor bandwidths lambda and the response
    bandwidth h selected for the predictive distribution: for each h in the grid,
    lambda minimizes the mean validation CRPS (L-BFGS-B from the least-squares
    cross-validated lambda and from the optimum at the previous h), and h is then chosen
    by the paired one-standard-error rule of smm.kernel_smm.KernelSMM, on at most
    `n_select` validation observations. Training and validation access are those of
    H-SMM-K; test scoring is LiRacine.score.

    Computation: a validation input x and a training input x_i agree on a set P of
    features, and K(x, x_i) = prod_{j not in P} lambda_j depends on x_i only through P.
    For each h the kernel CDF sums S_P(t) = sum_{i: pattern P} Phi((t - y_i) / h) are
    computed once per validation input, so every lambda costs O(2^D T) per input.

    The objective must be evaluated in double precision: L-BFGS-B takes its gradient from
    finite differences with steps of about 1e-8, below the resolution of float32. In
    single precision the gradient is rounding error, the search stops short of the
    optimum, and the selected lambda depends on the machine.
    """

    def fit(self, tr, va, n_select=2000):
        super().fit(tr)                                   # cells, LS-CV lambda (a start)
        t0 = time.perf_counter()
        X, y = self.X_, self.y_
        n, D = X.shape
        P2 = 1 << D
        Xv = self._codes(va)
        yv = va[self.target].to_numpy(float)
        rng = np.random.default_rng(self.seed + 1)
        sel = rng.choice(len(Xv), min(len(Xv), n_select), replace=False)
        Xv, yv = Xv[sel], yv[sel]
        m = len(yv)
        uX, inv = np.unique(X, axis=0, return_inverse=True)
        inv = np.ravel(inv)
        U = len(uX)
        code = np.zeros((m, U), np.int64)
        for j in range(D):
            code |= (Xv[:, j, None] == uX[None, :, j]).astype(np.int64) << j
        A = sparse.csr_matrix((np.ones(m * U, np.float64),
                               ((np.arange(m)[:, None] * P2 + code).ravel(),
                                np.tile(np.arange(U), m))), shape=(m * P2, U))
        Bu = sparse.csr_matrix((np.ones(n, np.float64), (inv, np.arange(n))), shape=(U, n))
        Nq = np.asarray(A @ np.bincount(inv, minlength=U).astype(np.float64)).reshape(m, P2)
        bits = np.array([[(P >> j) & 1 for j in range(D)] for P in range(P2)], bool)

        def wP(lam):
            return np.prod(np.where(bits, 1.0, lam[None, :]), axis=1)

        h0 = 1.06 * y.std() * n ** (-0.2)
        hs = h0 * self.h_mult
        t = np.linspace(min(y.min(), yv.min()) - 4 * hs.max(),
                        max(y.max(), yv.max()) + 4 * hs.max(), self.T)
        step = (t[None, :] >= yv[:, None]).astype(np.float64)
        res, lam_prev = [], self.lam_.copy()
        for h in hs:
            Phi = norm.cdf((t[None, :] - y[:, None]) / h).astype(np.float64)
            S = np.asarray(A @ np.asarray(Bu @ Phi)).reshape(m, P2, self.T)

            def rows_for(lam):
                w = wP(np.clip(lam, LAM_MIN, 1.0)).astype(np.float64)
                F = np.einsum("qpt,p->qt", S, w) / (Nq @ w)[:, None]
                return _trapz((F - step) ** 2, t)

            best = min((minimize(lambda l: float(rows_for(l).mean()), x0, method="L-BFGS-B",
                                 bounds=[(LAM_MIN, 1.0)] * D)
                        for x0 in (self.lam_, lam_prev)), key=lambda r: r.fun)
            lam_prev = np.clip(best.x, LAM_MIN, 1.0)
            res.append(dict(h=float(h), lam=lam_prev, rows=rows_for(lam_prev)))
        scores = np.array([r["rows"].mean() for r in res])
        i_min = int(np.argmin(scores))
        dif = [r["rows"] - res[i_min]["rows"] for r in res]
        ok_p = [i for i, d in enumerate(dif) if d.mean() <= d.std(ddof=1) / np.sqrt(len(d)) + 1e-15]
        self.crps_choices_ = {"min": res[i_min], "paired": res[max(ok_p)]}
        self.lam_ls_ = self.lam_.copy()
        self.use_crps(self.select if self.select in self.crps_choices_ else "paired")
        self.val_crps_ = dict(zip(np.round(self.h_mult, 4), scores))
        self.fit_seconds_ += time.perf_counter() - t0
        return self

    def use_crps(self, which):
        c = self.crps_choices_[which]
        self.lam_, self.h_ = c["lam"], c["h"]
        return self


def run_crps(train, val, test, cat_cols, target, bins=None, zero=None):
    """LiRacine-CRPS (paired rule) and LiRacine-CRPS-min: {method: metric dict}."""
    m = LiRacineCRPS(cat_cols, target).fit(train, val)
    h0 = 1.06 * m.y_.std() * len(m.y_) ** (-0.2)
    out = {}
    for which, suffix in (("paired", ""), ("min", "-min")):
        m.use_crps(which)
        dens, _ = m.score(test, bins=bins, zero=zero)
        out["LiRacine-CRPS" + suffix] = {
            **dens, "lr_lambda": " ".join(f"{v:.3f}" for v in m.lam_), "lr_h": m.h_,
            "lr_h_mult": float(m.h_ / h0), "fit_seconds": m.fit_seconds_}
    return out


def run(train, val, test, cat_cols, target, bins=None, zero=None):
    """Fit on the training split. Returns {method: metric dict}: the kernel
    conditional density ("LiRacine") and its moment-matched Gaussian diagnostic
    ("LiRacine-Gauss") at the paired one-standard-error bandwidth, and both at the
    unpaired one-standard-error ("-1se") and CRPS-minimizing ("-min") bandwidths."""
    m = LiRacine(cat_cols, target).fit(train)
    h0 = 1.06 * m.y_.std() * len(m.y_) ** (-0.2)
    out = {}
    for which, suffix in (("paired", ""), ("1se", "-1se"), ("min", "-min")):
        m.h_ = m.choices_[which]
        dens, gauss = m.score(test, bins=bins, zero=zero)
        bw = dict(lr_lambda=" ".join(f"{v:.3f}" for v in m.lam_), lr_h=m.h_,
                  lr_h_mult=float(m.h_ / h0), fit_seconds=m.fit_seconds_)
        out["LiRacine" + suffix] = {**dens, **bw}
        out["LiRacine-Gauss" + suffix] = {**gauss, **bw}
    return out
