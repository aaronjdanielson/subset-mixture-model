"""Scalable SMMBoost: the Extension IV estimator at hundreds of features / rows.

Same estimator as experiments/fast_smmboost.py (stagewise boosting of the mean with
cross-fitted order-k SMM base learners and NIG -> Student-t cells; early stopping on
validation residual RMSE) and the exact residual-cell Student-t head of
experiments/smmboost_check.py, with five implementation changes:

  1. Vectorized cell keys. A subset's cells are identified by a mixed-radix integer key
     per row (np.unique, np.searchsorted), not by Python tuples and dict lookups.
  2. One pass for cross-fitting. Out-of-fold statistics for a held-out row are the
     cell's full-training totals minus its own fold's totals (counts, sums and sums of
     squares per cell x fold via np.bincount), instead of K separate refits.
  3. Component log densities computed once per stage. Within a stage only the mixture
     weights change, so the Student-t log densities of the [rows x subsets] components
     are computed once and each optimizer epoch is a masked logsumexp. The loss is the
     same expression as smm.model.subset_mixture_neg_log_posterior.
  4. (optional) `subsets_per_stage`: each stage uses a random sample of subsets,
     stratified by order, from the order-<=k dictionary (the analogue of column
     subsampling in gradient boosting). None uses the whole dictionary.
  5. (optional) `weight_rows`: the mixture weights of a stage (|S| parameters) are fitted
     on a random sample of training rows. Cell statistics and predictions always use
     every training row. None uses all rows.

`prior="local"` (default) estimates the empirical-Bayes prior of each fold from that
fold's training rows, as smm.crossfit does; `prior="full"` uses the full-training prior
for every fold, as experiments/fast_smmboost.py does (kept for the equivalence check in
experiments/validate_scalable_smmboost.py).
"""
import itertools
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from smm import cells as C
from smm.crossfit import make_folds
from smm.model import SubsetWeightsModel, order_aware_alpha
from smm.predictor import SubsetMixturePredictor

_KEY_LIMIT = 2 ** 62


# --------------------------------------------------------------------------- #
#  encoding, dictionaries, keys
# --------------------------------------------------------------------------- #
def encode(frames, features):
    """Integer codes per feature from the union of the frames' values (NaN is a level).

    Codes identify feature values only; whether a cell exists is decided by which
    training rows fall in it, so coding over all frames uses no outcome information.
    """
    allv = pd.concat([f[features] for f in frames], ignore_index=True)
    cols, cards = [], []
    for c in features:
        codes, uniq = pd.factorize(allv[c], use_na_sentinel=False)
        cols.append(codes.astype(np.int64)); cards.append(max(len(uniq), 1))
    X = np.column_stack(cols)
    out, start = [], 0
    for f in frames:
        out.append(X[start:start + len(f)]); start += len(f)
    return out, cards


def dictionary(n_features, max_order):
    """All subsets (as column-index tuples) of order 1..max_order, by order then lexically."""
    subs = []
    for r in range(1, min(max_order, n_features) + 1):
        subs += list(itertools.combinations(range(n_features), r))
    return subs


def sample_subsets(subsets, m, rng):
    """m subsets, stratified by order: equal shares per order, capped by availability,
    with any shortfall passed to the orders that still have subsets left."""
    by = {}
    for s in subsets:
        by.setdefault(len(s), []).append(s)
    orders = sorted(by)
    if m is None or m >= len(subsets):
        return list(subsets)
    quota = {k: 0 for k in orders}
    left = m
    while left > 0:
        open_ = [k for k in orders if quota[k] < len(by[k])]
        share = max(left // len(open_), 1)
        for k in reversed(open_):
            add = min(share, len(by[k]) - quota[k], left)
            quota[k] += add; left -= add
            if left == 0:
                break
    out = []
    for k in orders:
        idx = np.sort(rng.choice(len(by[k]), quota[k], replace=False))
        out += [by[k][i] for i in idx]
    return out


def subset_keys(X_all, cols, cards):
    """Mixed-radix key per row for the value combination on `cols`; recompresses with
    np.unique whenever the radix product would overflow int64."""
    key = np.zeros(len(X_all), np.int64)
    radix = 1
    for c in cols:
        if radix * cards[c] >= _KEY_LIMIT:
            _, key = np.unique(key, return_inverse=True)
            key = key.astype(np.int64); radix = int(key.max()) + 1
        key = key * cards[c] + X_all[:, c]
        radix *= cards[c]
    return key


# --------------------------------------------------------------------------- #
#  partition of one subset (target independent) + per-stage statistics
# --------------------------------------------------------------------------- #
class _Part:
    """Cells of one subset on the training rows, with fold counts and query positions."""
    __slots__ = ("inv", "ncell", "nf", "qpos", "qok", "nbytes")

    def __init__(self, key_fit, key_queries, fold_of, K):
        uk, inv = np.unique(key_fit, return_inverse=True)
        self.inv = inv.astype(np.int32)                 # int32 halves the cache
        self.ncell = len(uk)
        self.nf = np.bincount(self.inv * np.int64(K) + fold_of,
                              minlength=self.ncell * K).reshape(self.ncell, K).astype(np.int32)
        self.qpos, self.qok = [], []
        for kq in key_queries:
            pos = np.minimum(np.searchsorted(uk, kq), self.ncell - 1)
            self.qpos.append(pos.astype(np.int32)); self.qok.append(uk[pos] == kq)
        self.nbytes = (self.inv.nbytes + self.nf.nbytes + uk.nbytes
                       + sum(p.nbytes + o.nbytes for p, o in zip(self.qpos, self.qok)))

    def sums(self, yc, fold_of, K):
        idx = self.inv * np.int64(K) + fold_of
        sf = np.bincount(idx, weights=yc, minlength=self.ncell * K).reshape(self.ncell, K)
        qf = np.bincount(idx, weights=yc * yc, minlength=self.ncell * K).reshape(self.ncell, K)
        return sf, qf


def _eb_prior(y, kappa0, a0):
    """smm.cells.NIGPrior.empirical_bayes, as arrays (m0, b0)."""
    m0 = float(y.mean()); v = float(y.var())
    if not np.isfinite(v) or v <= 0:
        v = 1.0
    return m0, (a0 - 1.0) * v


class _Fitter:
    """Cross-fitted SMM on a fixed row set whose target changes between calls."""

    def __init__(self, X_fit, X_queries, cards, subsets, K=5, seed=0, kappa0=1.0, a0=2.0,
                 alpha0=0.1, lam=0.0, epochs=120, lr=0.05, patience=40, prior="local",
                 cache_mb=4000):
        self.X_fit, self.X_queries, self.cards = X_fit, X_queries, cards
        self.X_all = np.vstack([X_fit] + list(X_queries))
        self.n = len(X_fit)
        self.qslices, start = [], self.n
        for q in X_queries:
            self.qslices.append(slice(start, start + len(q))); start += len(q)
        self.subsets = subsets
        self.K, self.seed = K, seed
        self.kappa0, self.a0, self.alpha0, self.lam = kappa0, a0, alpha0, lam
        self.epochs, self.lr, self.patience, self.prior = epochs, lr, patience, prior
        self.fold_of = np.empty(self.n, np.int64)
        for f, idx in enumerate(make_folds(self.n, K, seed)):
            self.fold_of[idx] = f
        self.cache, self.cache_bytes, self.cache_limit = {}, 0, cache_mb * 2 ** 20
        self.timing = dict(partition=0.0, stats=0.0, weights=0.0, predict=0.0)

    def part(self, sub):
        p = self.cache.get(sub)
        if p is None:
            key = subset_keys(self.X_all, sub, self.cards)
            p = _Part(key[:self.n], [key[s] for s in self.qslices], self.fold_of, self.K)
            if self.cache_bytes + p.nbytes <= self.cache_limit:
                self.cache[sub] = p; self.cache_bytes += p.nbytes
        return p

    # -- one fit ---------------------------------------------------------- #
    def fit(self, y, subsets, rows=None, full_components=False):
        """Fit mixture weights over `subsets` to target y (on `rows`, default all).

        Returns pi, the mean prediction for the fit rows and for each query set, and,
        with full_components=True, the Student-t components of each query set.
        """
        K, n, kappa0, a0 = self.K, self.n, self.kappa0, self.a0
        rows = np.arange(n) if rows is None else rows
        S = len(subsets)
        shift = float(y.mean()); yc = y - shift
        m_full, b_full = _eb_prior(y, kappa0, a0)
        # fold priors for the out-of-fold components of each row in `rows`
        if self.prior == "local":
            mb = [_eb_prior(y[self.fold_of != f], kappa0, a0) for f in range(K)]
        else:
            mb = [(m_full, b_full)] * K
        m0f = np.array([m for m, _ in mb]); b0f = np.array([b for _, b in mb])
        fr = self.fold_of[rows]
        m0r, b0r = m0f[fr], b0f[fr]
        fb = C.student_t_params_from_arrays(np.zeros(len(rows)), m0r, np.zeros(len(rows)),
                                            m0r, np.full(len(rows), kappa0), a0, b0r)

        loc = np.empty((len(rows), S)); sc2 = np.empty((len(rows), S))
        dff = np.empty((len(rows), S)); mask = np.zeros((len(rows), S), bool)
        full = []
        for j, sub in enumerate(subsets):
            t0 = time.perf_counter()
            p = self.part(sub)
            t1 = time.perf_counter()
            sf, qf = p.sums(yc, self.fold_of, K)
            nt, st, qt = p.nf.sum(1).astype(float), sf.sum(1), qf.sum(1)
            c = p.inv[rows]
            no = nt[c] - p.nf[c, fr]
            so = st[c] - sf[c, fr]
            qo = qt[c] - qf[c, fr]
            seen = no > 0
            nos = np.where(seen, no, 1.0)
            mo = so / nos
            So = np.maximum(qo - so * mo, 0.0)
            pr = C.student_t_params_from_arrays(no, mo + shift, So, m0r,
                                                np.full(len(rows), kappa0), a0, b0r)
            loc[:, j] = np.where(seen, pr["loc"], fb["loc"])
            sc2[:, j] = np.where(seen, pr["scale2"], fb["scale2"])
            dff[:, j] = np.where(seen, pr["df"], fb["df"])
            mask[:, j] = seen
            # full-training cells (prediction)
            mt = st / nt
            Stot = np.maximum(qt - st * mt, 0.0)
            full.append(C.student_t_params(nt, mt + shift, Stot,
                                           C.NIGPrior(m_full, kappa0, a0, b_full)))
            self.timing["partition"] += t1 - t0
            self.timing["stats"] += time.perf_counter() - t1

        t0 = time.perf_counter()
        pi = self._weights(y[rows], loc, sc2, dff, mask, fb, subsets)
        self.timing["weights"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        fit_mean = np.zeros(n)
        for j, sub in enumerate(subsets):
            fit_mean += pi[j] * full[j]["loc"][self.part(sub).inv]
        fit_mean /= pi.sum()
        fb_full = C.student_t_params(np.zeros(1), np.array([m_full]), np.zeros(1),
                                     C.NIGPrior(m_full, kappa0, a0, b_full))
        q_out = []
        for qi, Xq in enumerate(self.X_queries):
            nq = len(Xq)
            if full_components:
                comp = {k: np.empty((nq, S)) for k in ("loc", "scale2", "df", "e_sigma2", "var_mu")}
                qmask = np.zeros((nq, S), bool)
            num, Z = np.zeros(nq), np.zeros(nq)
            for j, sub in enumerate(subsets):
                p = self.part(sub)
                pos, ok = p.qpos[qi], p.qok[qi]
                lj = full[j]["loc"][pos]
                num += pi[j] * np.where(ok, lj, 0.0); Z += pi[j] * ok
                if full_components:
                    for k in comp:
                        comp[k][:, j] = np.where(ok, full[j][k][pos], fb_full[k][0])
                    qmask[:, j] = ok
            none = Z <= 0
            mean = np.where(none, m_full, num / np.where(none, 1.0, Z))
            if full_components:
                piw = pi[None, :] * qmask
                tilde = piw / np.where(none, 1.0, piw.sum(1))[:, None]
                tilde[none, :] = 1.0 / S
                comp.update(tilde=tilde, mask=qmask, none_valid=none)
                q_out.append((mean, comp))
            else:
                q_out.append(mean)
        self.timing["predict"] += time.perf_counter() - t0
        return pi, fit_mean, q_out

    def _weights(self, y, loc, sc2, dff, mask, fb, subsets):
        """Adam on the masked mixture negative log-posterior (reduction="mean"), the
        expression of smm.model.subset_mixture_neg_log_posterior with the component log
        densities, which do not depend on the weights, computed once."""
        yt = torch.tensor(y.astype(np.float32))
        loc_t, sc2_t, df_t = (torch.tensor(a, dtype=torch.float32) for a in (loc, sc2, dff))
        mask_t = torch.tensor(mask)
        log_comp = C.student_t_logpdf(yt.unsqueeze(1), loc_t, sc2_t, df_t)
        fb_lp = C.student_t_logpdf(yt, torch.tensor(fb["loc"], dtype=torch.float32),
                                   torch.tensor(fb["scale2"], dtype=torch.float32),
                                   torch.tensor(fb["df"], dtype=torch.float32))
        none_valid = ~mask_t.any(dim=1)
        neg_inf = torch.finfo(torch.float32).min
        alpha_m1 = order_aware_alpha(subsets, self.alpha0, self.lam) - 1.0
        B = yt.size(0)
        torch.manual_seed(self.seed)
        model = SubsetWeightsModel(len(subsets))
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        best, bad = (float("inf"), None), 0
        for _ in range(self.epochs):
            opt.zero_grad()
            log_pi = F.log_softmax(model(), dim=0)
            log_wpi = (log_comp + log_pi.unsqueeze(0)).masked_fill(~mask_t, neg_inf)
            log_pi_m = log_pi.unsqueeze(0).expand_as(log_wpi).masked_fill(~mask_t, neg_inf)
            log_px = torch.logsumexp(log_wpi, dim=1) - torch.logsumexp(log_pi_m, dim=1)
            log_px = torch.where(none_valid, fb_lp, log_px)
            loss = -log_px.mean() - (alpha_m1 * log_pi).sum() / B
            loss.backward(); opt.step()
            m = float(loss.item())
            if m < best[0] - 1e-6:
                best, bad = (m, {k: v.clone() for k, v in model.state_dict().items()}), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best[1] is not None:
            model.load_state_dict(best[1])
        return torch.softmax(model.eta.detach(), dim=0).numpy().astype(np.float64)


# --------------------------------------------------------------------------- #
#  boosting and the residual head
# --------------------------------------------------------------------------- #
def boost_mean(tr, va, te, features, target, base_k=2, lr=0.2, patience=8, max_stages=200,
               subsets_per_stage=None, weight_rows=None, seed=0, prior="local",
               epochs=120, cache_mb=4000, verbose=False):
    """Stagewise SMM boosting of the mean, early-stopped on validation residual RMSE.

    Returns dict(f_va, f_te, best_stage, stages_run, history, timing, seconds).
    """
    t_start = time.perf_counter()
    (Xtr, Xva, Xte), cards = encode([tr, va, te], features)
    subsets = dictionary(len(features), base_k)
    fit = _Fitter(Xtr, [Xva, Xte], cards, subsets, seed=seed, prior=prior, epochs=epochs,
                  cache_mb=cache_mb)
    y, yva = tr[target].to_numpy(float), va[target].to_numpy(float)
    mu0 = float(y.mean())
    f_tr, f_va, f_te = np.full(len(tr), mu0), np.full(len(va), mu0), np.full(len(te), mu0)
    best = (np.inf, f_va.copy(), f_te.copy(), 0)
    bad, history, stage = 0, [], 0
    for stage in range(1, max_stages + 1):
        rng = np.random.default_rng([seed, stage])
        subs = sample_subsets(subsets, subsets_per_stage, rng)
        rows = (None if weight_rows is None or weight_rows >= len(tr)
                else np.sort(rng.choice(len(tr), weight_rows, replace=False)))
        _, d_tr, (d_va, d_te) = fit.fit(y - f_tr, subs, rows=rows)
        f_tr, f_va, f_te = f_tr + lr * d_tr, f_va + lr * d_va, f_te + lr * d_te
        vr = float(np.sqrt(np.mean((yva - f_va) ** 2)))
        history.append(vr)
        if verbose:
            print(f"  stage {stage}: val RMSE {vr:.5f}", flush=True)
        if vr < best[0] - 1e-6:
            best, bad = (vr, f_va.copy(), f_te.copy(), stage), 0
        else:
            bad += 1
            if bad >= patience:
                break
    return dict(f_va=best[1], f_te=best[2], best_stage=best[3], stages_run=stage,
                history=history, timing=dict(fit.timing),
                cache_mb=fit.cache_bytes / 2 ** 20, seconds=time.perf_counter() - t_start)


class _FixedPredictor(SubsetMixturePredictor):
    """SubsetMixturePredictor over precomputed components (exact mixture NLL, CDF,
    CRPS and intervals from smm.predictor)."""

    def __init__(self, comp):                      # noqa: D401 (no parent init needed)
        self._c = comp

    def _components(self, df):
        return self._c


class ResidualHead:
    """Exact residual-cell Student-t predictive: a cross-fitted SMM over the order-<=k
    dictionary (sampled to at most `max_subsets`, stratified by order) fitted to the
    validation residuals and evaluated on the test rows. Exposes the surface that
    experiments.metrics.score uses for KIND_MIXTURE (predict, nll, crps, interval,
    predictor_._components, _prep)."""

    def __init__(self, va, te, features, e_va, k=2, max_subsets=None, seed=0, epochs=200,
                 prior="local"):
        (Xva, Xte), cards = encode([va, te], features)
        subsets = dictionary(len(features), k)
        subsets = sample_subsets(subsets, max_subsets, np.random.default_rng([seed, 0]))
        fit = _Fitter(Xva, [Xte], cards, subsets, seed=seed, epochs=epochs, prior=prior)
        self.pi_, _, [(self.mean_te_, comp)] = fit.fit(np.asarray(e_va, float), subsets,
                                                      full_components=True)
        self.subsets_ = subsets
        self.predictor_ = _FixedPredictor(comp)

    def _prep(self, df):
        return df

    def predict(self, df):
        return self.predictor_.predict(df)

    def nll(self, df, y):
        return self.predictor_.nll(df, y)

    def crps(self, df, y):
        return self.predictor_.crps(df, y)

    def interval(self, df, level=0.95):
        return self.predictor_.interval(df, level=level)

    def pit(self, df, y):
        return self.predictor_.pit(df, y)
