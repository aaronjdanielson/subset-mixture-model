"""
High-level Subset Mixture Model estimator (scikit-learn-style):

    model = SMM(features=["region", "season", "tier"], target="y").fit(train, val)
    mean            = model.predict(test)
    mean, std       = model.predict_with_uncertainty(test)
    nll, crps       = model.nll(test, y), model.crps(test, y)
    lo, hi          = model.interval(test, level=0.95)
    model.weight_table(); model.diagnostics(); model.explain(test.iloc[[0]])

Defaults use the principled method: cross-fitted weights + conjugate
NIG/Student-t cells + Laplace weight uncertainty. Raw string/categorical columns
are accepted and their labels preserved for explanations. A `subset_prior`
(SubsetPrior) gives fine-grained control over which subset resolutions are
favored or excluded. Set mode="plugin", cross_fit=False to recover the
first-version plug-in behavior.
"""

import warnings

import numpy as np
import pandas as pd
import torch

from .subset_maker import SubsetMaker
from .crossfit import crossfit_components, fallback_tuple
from .model import (
    SubsetWeightsModel, order_aware_alpha, subset_mixture_neg_log_posterior,
)
from .predictor import SubsetMixturePredictor
from .laplace import (LogitPosterior, compute_posterior_covariance, laplace_logits,
                      predict_with_uncertainty, sample_weights)
from .encoding import CategoryEncoder
from . import cells as _cells
from . import diagnostics as _diag


class SMM:
    def __init__(self, features, target, mode="nig", kappa0=1.0, a0=2.0,
                 alpha0=0.1, lam=0.0, subset_prior=None, cross_fit=True, K=5,
                 max_order=None, epochs=500, lr=0.05, patience=40, laplace=True, seed=0):
        self.features = list(features)
        self.target = [target] if isinstance(target, str) else list(target)
        self.mode = mode
        self.kappa0 = kappa0
        self.a0 = a0
        self.alpha0 = alpha0
        self.lam = lam
        self.subset_prior = subset_prior
        self.cross_fit = cross_fit
        self.K = K
        self.max_order = max_order
        self.epochs = epochs
        self.lr = lr
        self.patience = patience
        self.laplace = laplace
        self.seed = seed

    # ------------------------------------------------------------------ #
    def _prep(self, df):
        return self.encoder_.transform(df)

    def _train_components(self, df):
        sf = self.subset_prior.as_filter() if self.subset_prior is not None else None
        if self.cross_fit:
            return crossfit_components(
                df, self.features, self.target, K=self.K, seed=self.seed,
                mode=self.mode, kappa0=self.kappa0, a0=self.a0,
                max_order=self.max_order, subset_filter=sf,
            )
        maker = SubsetMaker(df, self.features, self.target, mode=self.mode,
                            kappa0=self.kappa0, a0=self.a0,
                            max_order=self.max_order, subset_filter=sf)
        X = torch.tensor(df[self.features].to_numpy())
        c = maker.batch_components(X)
        return dict(loc=c["loc"], scale2=c["scale2"], df=c["df"], mask=c["mask"],
                    y=torch.tensor(df[self.target[0]].to_numpy(dtype=np.float32)),
                    subsets=maker.subsets, full_maker=maker, fallback=fallback_tuple(maker))

    def fit(self, df, val_df=None):
        torch.manual_seed(self.seed)
        self.encoder_ = CategoryEncoder().fit(df, self.features)
        df = self.encoder_.transform(df)
        if val_df is not None:
            val_df = self.encoder_.transform(val_df)

        cf = self._train_components(df)
        self.subsets_ = cf["subsets"]
        self.alpha_ = (self.subset_prior.alpha_vector(self.subsets_)
                       if self.subset_prior is not None
                       else order_aware_alpha(self.subsets_, self.alpha0, self.lam))

        model = SubsetWeightsModel(len(self.subsets_))
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)

        def train_loss():
            return subset_mixture_neg_log_posterior(
                model(), cf["y"], cf["loc"], cf["scale2"], cf["df"],
                mask=cf["mask"], alpha=self.alpha_, fallback=cf["fallback"], reduction="mean")

        val_comp = None
        if val_df is not None:
            vc = cf["full_maker"].batch_components(torch.tensor(val_df[self.features].to_numpy()))
            val_comp = (vc, torch.tensor(val_df[self.target[0]].to_numpy(dtype=np.float32)))

        best, bad = (float("inf"), None), 0
        for _ in range(self.epochs):
            opt.zero_grad(); loss = train_loss(); loss.backward(); opt.step()
            monitor = self._val_nll(model, val_comp) if val_comp else float(loss.item())
            if monitor < best[0] - 1e-6:
                best, bad = (monitor, {k: v.clone() for k, v in model.state_dict().items()}), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best[1] is not None:
            model.load_state_dict(best[1])

        self.model_ = model
        self.weight_vector_ = torch.softmax(model.eta.detach(), dim=0)
        self.predictor_ = SubsetMixturePredictor(cf["full_maker"], self.weight_vector_)
        # Laplace approximation in the softmax basis (smm.laplace), centred at the mode of
        # the logit density: Cov(eta), and the delta-method covariance of pi used for the
        # fitted-mean sensitivity D.
        self.eta_laplace_ = self.sigma_eta_ = self.sigma_pi_ = None
        if self.laplace:
            eta_m, cov = laplace_logits(model.eta, cf, self.alpha_)
            self.eta_laplace_, self.sigma_eta_ = torch.from_numpy(eta_m), torch.from_numpy(cov)
            self.sigma_pi_ = compute_posterior_covariance(self.eta_laplace_, cf, self.alpha_,
                                                          cov_eta=self.sigma_eta_)
        self._cf = cf
        return self

    def weight_draws(self, n_draws=2000, seed=None, importance=False, min_ess=200):
        """Draws of the mixture weights [n_draws, |S|] from their working posterior given
        the cross-fitted component densities (requires laplace=True).

        Default: the Laplace approximation in the softmax basis, centred at the mode of
        the logit density. importance=True uses it as a proposal, reweights by the exact
        posterior density and resamples (`smm.laplace.sample_weights`); this removes the
        Gaussian shape error when the effective sample size (`weight_draws_ess_`) is
        adequate, and warns when it falls below `min_ess`, which is common with many
        subsets (the proposal then misses the posterior's skew)."""
        if getattr(self, "sigma_eta_", None) is None:
            raise ValueError("weight draws need the Laplace approximation (laplace=True).")
        post = LogitPosterior(self._cf, self.alpha_) if importance else None
        oversample = 4
        W, self.weight_draws_ess_ = sample_weights(
            self.eta_laplace_, self.sigma_eta_, n_draws,
            self.seed if seed is None else seed, post=post, oversample=oversample,
            return_ess=True)
        if importance and self.weight_draws_ess_ is not None and self.weight_draws_ess_ < min_ess:
            warnings.warn(f"importance-weighted weight draws: effective sample size "
                          f"{self.weight_draws_ess_:.0f} of {oversample * n_draws} proposals is below "
                          f"{min_ess}; the draws are unreliable (use importance=False or more "
                          f"draws).", RuntimeWarning, stacklevel=2)
        return W

    @staticmethod
    def _val_nll(model, val_comp):
        vc, yv = val_comp
        with torch.no_grad():
            return float(subset_mixture_neg_log_posterior(
                model(), yv, vc["loc"], vc["scale2"], vc["df"],
                mask=vc["mask"], alpha=1.0, reduction="mean").item())

    # --- prediction / scoring ------------------------------------------ #
    def predict(self, df):
        return self.predictor_.predict(self._prep(df))

    def predict_with_uncertainty(self, df, return_components=False):
        return predict_with_uncertainty(self.predictor_, self.sigma_pi_,
                                        self._prep(df), return_components=return_components)

    def nll(self, df, y):
        return self.predictor_.nll(self._prep(df), y)

    def crps(self, df, y, grid_size=512, span=10.0):
        return self.predictor_.crps(self._prep(df), y, grid_size=grid_size, span=span)

    def interval(self, df, level=0.95, include_weight_uncertainty=False):
        return self.predictor_.interval(
            self._prep(df), level=level, sigma_pi=self.sigma_pi_,
            include_weight_uncertainty=include_weight_uncertainty)

    def cdf(self, df, y):
        return self.predictor_.cdf(self._prep(df), y)

    def pit(self, df, y):
        return self.predictor_.pit(self._prep(df), y)

    def calibration_stats(self, df, y, levels=None, include_weight_uncertainty=False):
        return self.predictor_.calibration(self._prep(df), y, levels=levels,
                                           sigma_pi=self.sigma_pi_,
                                           include_weight_uncertainty=include_weight_uncertainty)

    # --- interpretability ---------------------------------------------- #
    def weight_table(self, top_k=None):
        return _diag.weight_table(self.subsets_, self.weight_vector_, top_k=top_k)

    def diagnostics(self):
        return _diag.weight_diagnostics(self.subsets_, self.weight_vector_)

    def explain(self, row_df, centered=True, by_order=False):
        r = self._prep(row_df)
        if by_order:
            return self.predictor_.explain_order(r, centered=centered)
        e = self.predictor_.explain(r, centered=centered)
        e["cell"] = [self.encoder_.label(s, c) for s, c in zip(e["subset"], e["cell"])]
        return e

    def explain_observations(self, row_df, group_by="shared_features", baseline=None):
        """Which training observations one forecast rests on: the forecast mean equals
        sum_i A_i(x) y_i exactly, with A(x) >= 0 summing to 1 (see `smm.provenance`).
        Returns signed contributions A_i (y_i - baseline), grouped by the exact set of
        features each training row shares with the input (group_by=None: per row)."""
        from .provenance import explain_observations
        return explain_observations(self, row_df, group_by=group_by, baseline=baseline)

    def cell_table(self, subset, sort_by="n", top_k=30):
        subset = tuple(subset)
        lookup = self.predictor_.subset_maker.lookup
        entry = lookup.get(subset)
        if entry is None:                       # allow order-insensitive lookup
            for k in lookup:
                if set(k) == set(subset):
                    subset, entry = k, lookup[k]; break
        if entry is None:
            raise KeyError(f"subset {subset} not in the model's dictionary")
        pr = self.predictor_.subset_maker.prior
        rows = []
        for vals, (loc, sc, df, es, vm, n) in entry["cells"].items():
            labels = self.encoder_.decode_cell(subset, vals)
            rows.append({**{f: lab for f, lab in zip(subset, labels)}, "n": int(n),
                         "posterior_mean": loc, "predictive_sd": float(np.sqrt(es + vm)),
                         "within_cell_sd": float(np.sqrt(es)),
                         "shrink_to_prior": pr.kappa0 / (n + pr.kappa0)})
        col = {"uncertainty": "predictive_sd"}.get(sort_by, sort_by)
        out = pd.DataFrame(rows)
        return out.sort_values(col, ascending=(sort_by == "posterior_mean")).head(top_k).reset_index(drop=True)

    def reliability_report(self, df):
        c = self.predictor_._components(self._prep(df))
        n, mask, tilde = c["n"], c["mask"], c["tilde"]
        inv = np.where(mask, tilde / (n + 1.0), 0.0).sum(axis=1)
        n_eff = np.where(inv > 0, 1.0 / inv, np.nan)
        min_n = np.where(mask, n, np.inf).min(axis=1)
        min_n = np.where(np.isfinite(min_n), min_n, 0)
        v = self.predictor_._variance(c, self.sigma_pi_)
        epi = (v["B"] + v["C"]) / np.maximum(v["total"], 1e-12)
        return pd.DataFrame({"valid_subset_mass": c["valid_mass"], "min_cell_n": min_n.astype(int),
                             "n_eff": n_eff, "fallback_used": c["none_valid"],
                             "epistemic_share": epi})

    def _draw_quantiles(self, values, level, n_draws, importance=False):
        """(lo, median, hi) of `values(draws)` over posterior weight draws; the point values
        when the model was fitted without the Laplace approximation."""
        pi = self.weight_vector_.numpy()
        if getattr(self, "sigma_eta_", None) is None:
            v = values(pi[None, :])[0]
            return v, v, v
        v = values(self.weight_draws(n_draws, importance=importance))
        return tuple(np.quantile(v, q, axis=0) for q in ((1 - level) / 2, 0.5, (1 + level) / 2))

    def weight_intervals(self, level=0.95, n_draws=2000, importance=False):
        """Posterior intervals (and medians) of each subset weight, from weight draws
        (`weight_draws`), so they stay in [0, 1]. `weight` is the fitted weight, a
        MAP-type estimate on the simplex; with diffuse weights it can lie outside the
        interval, whose centre is the posterior's."""
        pi = self.weight_vector_.numpy()
        lo, med, hi = self._draw_quantiles(lambda W: W, level, n_draws, importance)
        out = pd.DataFrame({"subset": self.subsets_, "order": [len(s) for s in self.subsets_],
                            "weight": pi, "median": med, "lo": lo, "hi": hi})
        return out.sort_values("weight", ascending=False).reset_index(drop=True)

    def order_mass_intervals(self, level=0.95, n_draws=2000, importance=False):
        """Posterior intervals (and medians) of the weight mass M_k of each interaction
        order; M_k is the fitted value (see `weight_intervals`)."""
        pi = self.weight_vector_.numpy()
        orders = np.array([len(s) for s in self.subsets_])
        ks = sorted(set(orders.tolist()))
        E = np.stack([(orders == k).astype(float) for k in ks], axis=1)    # [|S|, K]
        lo, med, hi = self._draw_quantiles(lambda W: W @ E, level, n_draws, importance)
        M = pi @ E
        return pd.DataFrame([{"order": int(k), "M_k": float(M[j]), "median": float(med[j]),
                              "lo": float(lo[j]), "hi": float(hi[j])}
                             for j, k in enumerate(ks)])


# ---------------------------------------------------------------------- #
_VARIANT_KW = {
    "plugin": dict(mode="plugin", cross_fit=False),
    "nig": dict(mode="nig", cross_fit=False),
    "nig_crossfit": dict(mode="nig", cross_fit=True),
    "nig_crossfit_order_prior": dict(mode="nig", cross_fit=True, lam=0.5),
}


def _score_pred(encoder, predictor, test_df, y, level=0.95):
    te = encoder.transform(test_df)
    y = np.asarray(y, float)
    mean = predictor.predict(te)
    lo, hi = predictor.interval(te, level=level)
    a = 1 - level
    return dict(
        RMSE=float(np.sqrt(np.mean((mean - y) ** 2))),
        NLL=predictor.nll(te, y), CRPS=predictor.crps(te, y),
        Cov95=float(np.mean((y >= lo) & (y <= hi))),
        IS95=float(np.mean((hi - lo) + (2 / a) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0)))),
        Width=float(np.mean(hi - lo)))


def _best_subset_weights(base, ref_df, target):
    c = base.predictor_._components(base.encoder_.transform(ref_df))
    yv = ref_df[target].to_numpy(float) if not isinstance(target, list) else ref_df[target[0]].to_numpy(float)
    loc, s2, df, mask = c["loc"], c["scale2"], c["df"], c["mask"]
    best, best_nll = 0, np.inf
    for s in range(loc.shape[1]):
        m = mask[:, s]
        if m.sum() < 5:
            continue
        nll = -_cells.student_t_logpdf_np(yv[m], loc[m, s], s2[m, s], df[m, s]).mean()
        if nll < best_nll:
            best_nll, best = nll, s
    w = torch.zeros(loc.shape[1]); w[best] = 1.0
    return w


def compare_smm_variants(train_df, test_df, features, target, variants=None,
                         val_df=None, **smm_kwargs):
    """
    Fit and score several SMM variants over the same subset dictionary, returning
    a tidy comparison table (RMSE/MAE-free, NLL/CRPS/Cov95/IS95/Width + N_eff).
    Variants: plugin, nig, nig_crossfit, nig_crossfit_order_prior,
    uniform_mixture, best_single_subset.
    """
    tgt = target[0] if isinstance(target, list) else target
    variants = variants or ["plugin", "nig_crossfit", "nig_crossfit_order_prior",
                            "uniform_mixture", "best_single_subset"]
    y = test_df[tgt].to_numpy(float)
    base, rows = None, []
    for v in variants:
        if v in _VARIANT_KW:
            m = SMM(features, target, **{**_VARIANT_KW[v], **smm_kwargs}).fit(train_df, val_df)
            rows.append(dict(variant=v, N_eff=m.diagnostics()["N_eff"],
                             **_score_pred(m.encoder_, m.predictor_, test_df, y)))
        elif v in ("uniform_mixture", "best_single_subset"):
            if base is None:
                base = SMM(features, target, mode="nig", cross_fit=True, **smm_kwargs).fit(train_df, val_df)
            if v == "uniform_mixture":
                w = torch.ones(len(base.subsets_)) / len(base.subsets_)
            else:
                w = _best_subset_weights(base, val_df if val_df is not None else train_df, target)
            pred = SubsetMixturePredictor(base.predictor_.subset_maker, w)
            rows.append(dict(variant=v, N_eff=_diag.weight_diagnostics(base.subsets_, w)["N_eff"],
                             **_score_pred(base.encoder_, pred, test_df, y)))
        else:
            raise ValueError(f"unknown variant {v}")
    return pd.DataFrame(rows)
