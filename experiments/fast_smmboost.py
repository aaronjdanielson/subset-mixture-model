"""Cached-partition SMMBoost mean: the same math, without the redundant rebuild.

SMMBoost fits ~60 sequential SMMs to boosting residuals. Across stages the
*features* are fixed -- only the target (the current residual) changes -- so the
powerset, the cross-fit fold assignment, the per-subset cell membership, and the
cell counts n are identical every stage. The stock path rebuilds all of that via a
pandas ``groupby().agg()`` per subset per fold every stage (~82% of each fit, see
``experiments/profile`` notes). This module builds that feature-dependent partition
ONCE and, per stage, recomputes only the target-dependent sufficient statistics
(mean, S) with vectorized ``np.bincount`` (stable two-pass S), reusing ``smm.cells``
for the exact NIG->Student-t map and ``smm.model`` for the exact weight optimizer.

The result is numerically identical to the stock ``SMM(...).fit()`` boosting loop
(components are cast to float32 as in the stock path, so sub-1e-6 differences in the
float64 stats vanish); ``fast_boost_mean`` mirrors the stock ``boost_mean`` outer
loop (order-2 base learners, early-stop on validation residual RMSE) and returns the
same ``(f_va, f_te)``. Only the mean boosting is cached; the exact residual-cell
Student-t head remains a single stock ``SMM`` fit (1 of ~61 fits, not worth caching).

Validated in ``experiments/validate_fast_smmboost`` and used by ``smmboost_hd.py`` /
``smmboost_benchmarks.py`` behind ``--fast``.
"""
import itertools

import numpy as np
import torch

from smm import cells as C
from smm.model import (SubsetWeightsModel, order_aware_alpha,
                       subset_mixture_neg_log_posterior)
from smm.crossfit import make_folds


def _powerset(features, max_order):
    D = len(features)
    top = max_order if max_order is not None else D
    subs = []
    for r in range(1, min(top, D) + 1):
        subs += [tuple(s) for s in itertools.combinations(features, r)]
    return subs


class _SubsetGroups:
    """Target-independent grouping of one row set by one subset's value-combination.

    Stores integer cell codes (via ``np.unique(axis=0)``), cell counts ``n``, and a
    value-tuple -> code dict so held-out / query rows can be mapped to the same cells.
    Per stage, ``stats(y)`` returns (n, mean, S) with a numerically stable two-pass S.
    """

    __slots__ = ("codes", "n", "Ccount", "key2code")

    def __init__(self, arr):
        uniq, inv = np.unique(arr, axis=0, return_inverse=True)
        self.codes = inv.astype(np.int64)
        self.Ccount = len(uniq)
        self.n = np.bincount(self.codes, minlength=self.Ccount).astype(float)
        self.key2code = {tuple(int(v) for v in row): i for i, row in enumerate(uniq)}

    def query_codes(self, arr):
        g = self.key2code.get
        return np.fromiter((g(tuple(int(v) for v in r), -1) for r in arr),
                           dtype=np.int64, count=len(arr))

    def stats(self, y):
        s = np.bincount(self.codes, weights=y, minlength=self.Ccount)
        mean = s / self.n
        dev = y - mean[self.codes]                    # stable two-pass sum of squares
        S = np.bincount(self.codes, weights=dev * dev, minlength=self.Ccount)
        return self.n, mean, S


class CachedPartition:
    """Feature-dependent cross-fit partition, built once and re-statted per stage."""

    def __init__(self, tr, va, te, features, target, max_order, K=5, seed=0,
                 kappa0=1.0, a0=2.0, alpha0=0.1, lam=0.0,
                 epochs=120, lr=0.05, patience=40):
        self.features = list(features)
        self.target = target
        self.subsets = _powerset(self.features, max_order)
        self.kappa0, self.a0, self.alpha0, self.lam = kappa0, a0, alpha0, lam
        self.epochs, self.lr, self.patience, self.seed = epochs, lr, patience, seed
        self.alpha_ = order_aware_alpha(self.subsets, alpha0, lam)
        self.n_train = len(tr)

        Xtr = tr[self.features].to_numpy()
        Xva = va[self.features].to_numpy()
        Xte = te[self.features].to_numpy()

        # cross-fit folds (identical to smm.crossfit.make_folds)
        self.folds = make_folds(self.n_train, K, seed)
        all_idx = np.arange(self.n_train)
        self.train_idx = [np.setdiff1d(all_idx, f) for f in self.folds]

        # per-fold, per-subset: groups on the fold-train rows + held-row codes
        self._fold_groups = []          # [K][S] _SubsetGroups on train_idx[f]
        self._held_codes = []           # [K][S] int array over fold rows
        for f, tri in zip(self.folds, self.train_idx):
            g_s, hc_s = [], []
            for sub in self.subsets:
                cols = [self.features.index(c) for c in sub]
                g = _SubsetGroups(Xtr[np.ix_(tri, cols)])
                g_s.append(g)
                hc_s.append(g.query_codes(Xtr[np.ix_(f, cols)]))
            self._fold_groups.append(g_s)
            self._held_codes.append(hc_s)

        # full-train groups (for prediction cells) + query codes for tr/va/te
        self._full_groups, self._q_tr, self._q_va, self._q_te = [], [], [], []
        for sub in self.subsets:
            cols = [self.features.index(c) for c in sub]
            g = _SubsetGroups(Xtr[:, cols])
            self._full_groups.append(g)
            self._q_tr.append(g.codes)                        # train rows are their own cells
            self._q_va.append(g.query_codes(Xva[:, cols]))
            self._q_te.append(g.query_codes(Xte[:, cols]))

        self.S = len(self.subsets)

    # -- per stage ------------------------------------------------------- #
    def _oof_components(self, y_full, prior):
        """Out-of-fold [N,S] float32 loc/scale2/df/mask for the weight optimizer."""
        N, S = self.n_train, self.S
        loc = np.empty((N, S), np.float64); sc2 = np.empty((N, S), np.float64)
        dff = np.empty((N, S), np.float64); mask = np.zeros((N, S), bool)
        fb = self._fallback(prior)
        for fi, (f, tri) in enumerate(zip(self.folds, self.train_idx)):
            yv = y_full[tri]
            for s in range(S):
                g = self._fold_groups[fi][s]
                n, mean, Ssd = g.stats(yv)
                p = C.student_t_params(n, mean, Ssd, prior)
                hc = self._held_codes[fi][s]
                seen = hc >= 0
                rows = f[seen]; cidx = hc[seen]
                loc[rows, s] = p["loc"][cidx]; sc2[rows, s] = p["scale2"][cidx]
                dff[rows, s] = p["df"][cidx]; mask[rows, s] = True
                unseen = f[~seen]
                loc[unseen, s] = fb[0]; sc2[unseen, s] = fb[1]; dff[unseen, s] = fb[2]
        return (torch.tensor(loc, dtype=torch.float32),
                torch.tensor(sc2, dtype=torch.float32),
                torch.tensor(dff, dtype=torch.float32),
                torch.tensor(mask))

    def _fallback(self, prior):
        p = C.student_t_params(np.array([0.0]), np.array([prior.m0]), np.array([0.0]), prior)
        return float(p["loc"][0]), float(p["scale2"][0]), float(p["df"][0])

    def _fit_weights(self, y_full, prior):
        loc, sc2, dff, mask = self._oof_components(y_full, prior)
        yt = torch.tensor(y_full.astype(np.float32))
        fb = self._fallback(prior)
        torch.manual_seed(self.seed)
        model = SubsetWeightsModel(self.S)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        best, bad = (float("inf"), None), 0
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = subset_mixture_neg_log_posterior(
                model(), yt, loc, sc2, dff, mask=mask, alpha=self.alpha_,
                fallback=fb, reduction="mean")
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
        return torch.softmax(model.eta.detach(), dim=0).numpy()

    def _predict(self, q_codes, pi, full_loc, fb_loc):
        """Mask-renormalized mixture mean over full-train cells (matches predictor)."""
        Bq = len(q_codes[0]); S = self.S
        loc = np.empty((Bq, S)); mask = np.zeros((Bq, S), bool)
        for s in range(S):
            qc = q_codes[s]; seen = qc >= 0
            loc[seen, s] = full_loc[s][qc[seen]]; loc[~seen, s] = fb_loc
            mask[:, s] = seen
        piw = pi[None, :] * mask
        Z = piw.sum(1); tilde = piw / np.where(Z > 0, Z, 1.0)[:, None]
        none_valid = ~mask.any(1)
        if none_valid.any():
            loc[none_valid, :] = fb_loc
            tilde[none_valid, :] = 1.0 / S
        return (tilde * loc).sum(1)

    def fit_stage(self, y_full):
        """One boosting stage: returns mean predictions on (train, val, test)."""
        prior = C.NIGPrior.empirical_bayes(y_full, kappa0=self.kappa0, a0=self.a0)
        pi = self._fit_weights(y_full, prior)
        full_loc = [C.student_t_params(*self._full_groups[s].stats(y_full), prior)["loc"]
                    for s in range(self.S)]
        fb_loc = float(prior.m0)
        return (self._predict(self._q_tr, pi, full_loc, fb_loc),
                self._predict(self._q_va, pi, full_loc, fb_loc),
                self._predict(self._q_te, pi, full_loc, fb_loc))


def fast_boost_mean(tr, va, te, features, target, base_k, n_stages=60, lr=0.2,
                    patience=8, seed=0, **prep_kwargs):
    """Cached-partition equivalent of the stock SMMBoost mean loop.

    Mirrors the stock boost_mean: additive stages of an order-``base_k`` SMM fit to
    residuals, early-stopped on validation residual RMSE. Returns (f_va, f_te) at the
    best stage. ``prep_kwargs`` forwards NIG/optimizer settings to CachedPartition
    (defaults match the stock SMM(..., epochs=120) base learner).
    """
    part = CachedPartition(tr, va, te, features, target, max_order=base_k,
                           seed=seed, **prep_kwargs)
    y = tr[target].to_numpy(float); yva = va[target].to_numpy(float)
    mu0 = float(y.mean())
    f_tr = np.full(len(tr), mu0); f_va = np.full(len(va), mu0); f_te = np.full(len(te), mu0)
    best = (np.inf, f_va.copy(), f_te.copy()); bad = 0
    for _ in range(n_stages):
        d_tr, d_va, d_te = part.fit_stage(y - f_tr)
        f_tr = f_tr + lr * d_tr; f_va = f_va + lr * d_va; f_te = f_te + lr * d_te
        vr = float(np.sqrt(np.mean((yva - f_va) ** 2)))
        if vr < best[0] - 1e-6:
            best = (vr, f_va.copy(), f_te.copy()); bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best[1], best[2]
