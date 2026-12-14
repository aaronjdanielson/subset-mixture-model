"""
Baselines for the hierarchical SMM benchmarks with hyperparameters selected on the
validation split by CRPS, the same split and criterion family used to select gamma and
the kernel bandwidth of the SMM variants (paper/hsmm_paper.tex, Sec. 5.2).

Predictive distributions are as in experiments/baselines.py: LightGBM and CatBoost use
a Gaussian with the training residual standard deviation of the selected model, NGBoost
its Normal output, and the conformal variants wrap the selected LightGBM and CatBoost
point predictors in split-conformal intervals calibrated on the validation split.
Global mean, linear regression and Bayesian ridge regression have no tuned
hyperparameters and are taken from experiments/baselines.py.

Search spaces (full grids):
  LightGBM  num_leaves {7, 31, 127} x n_estimators {100, 300, 1000}
            x learning_rate {0.03, 0.1} x min_child_samples {5, 20}       (36 configurations)
  CatBoost  depth {4, 6, 8} x iterations {300, 1000} x learning_rate {0.03, 0.1}
                                                                         (12 configurations)
  NGBoost   n_estimators {300, 1000} x learning_rate {0.01, 0.05}
            x base-tree max_depth {3, 5}                                  (8 configurations)
"""

import itertools

import numpy as np
from scipy.stats import norm

from experiments import baselines as B
from experiments.metrics import (Predictive, KIND_RESIDUAL, KIND_DISTRIBUTIONAL,
                                 KIND_CONFORMAL, crps_gaussian)

GRIDS = {
    "LightGBM": dict(num_leaves=[7, 31, 127], n_estimators=[100, 300, 1000],
                     learning_rate=[0.03, 0.1], min_child_samples=[5, 20]),
    "CatBoost": dict(depth=[4, 6, 8], iterations=[300, 1000], learning_rate=[0.03, 0.1]),
    "NGBoost": dict(n_estimators=[300, 1000], learning_rate=[0.01, 0.05], max_depth=[3, 5]),
}


def _configs(grid):
    keys = list(grid)
    return [dict(zip(keys, v)) for v in itertools.product(*(grid[k] for k in keys))]


def _fit_lgbm(x_tr, y_tr, p):
    import lightgbm as lgb
    return lgb.LGBMRegressor(random_state=42, verbose=-1, **p).fit(x_tr, y_tr)


def _fit_catboost(tr, cat, tgt, p):
    from catboost import CatBoostRegressor
    m = CatBoostRegressor(random_seed=42, verbose=0, **p)
    m.fit(tr[cat].values, tr[tgt].values, cat_features=list(range(len(cat))))
    return m


def _fit_ngboost(x_tr, y_tr, p):
    from ngboost import NGBRegressor
    from ngboost.distns import Normal
    from sklearn.tree import DecisionTreeRegressor
    base = DecisionTreeRegressor(criterion="friedman_mse", max_depth=p["max_depth"])
    return NGBRegressor(Dist=Normal, Base=base, n_estimators=p["n_estimators"],
                        learning_rate=p["learning_rate"], verbose=False,
                        random_state=42).fit(x_tr, y_tr)


def run_all(tr, va, te, cat, tgt):
    """Return {method: (Predictive, selected hyperparameters or None)}."""
    y_tr, y_va = tr[tgt].to_numpy(float), va[tgt].to_numpy(float)
    x_tr, x_va, x_te = B._onehot(tr, te, cat, val=va)
    out = {}
    for meth in ("GlobalMean", "Linear", "BayesianRidge"):
        out[meth] = (B.REGISTRY[meth](tr, va, te, cat, tgt), None)

    def select(meth, fit, predict_va):
        best = (np.inf, None, None)
        for p in _configs(GRIDS[meth]):
            m = fit(p)
            v = predict_va(m)
            if v < best[0]:
                best = (v, p, m)
        return best

    # LightGBM (residual Gaussian), selected by validation CRPS
    def va_crps_resid(m, xtr, xva):
        sd = float(np.std(y_tr - m.predict(xtr)))
        return crps_gaussian(y_va, m.predict(xva), np.full(len(y_va), sd))
    _, p, m = select("LightGBM", lambda p: _fit_lgbm(x_tr, y_tr, p),
                     lambda m: va_crps_resid(m, x_tr, x_va))
    sd = float(np.std(y_tr - m.predict(x_tr)))
    out["LightGBM"] = (Predictive(mean=m.predict(x_te), std=np.full(len(te), sd),
                                  kind=KIND_RESIDUAL), p)
    yhat, lo, hi = B._split_conformal(m.predict(x_va), y_va, m.predict(x_te))
    out["MAPIE-LightGBM"] = (Predictive(mean=yhat, lo=lo, hi=hi, kind=KIND_CONFORMAL), p)

    # CatBoost (native categoricals, residual Gaussian)
    xc_tr, xc_va, xc_te = tr[cat].values, va[cat].values, te[cat].values
    _, p, m = select("CatBoost", lambda p: _fit_catboost(tr, cat, tgt, p),
                     lambda m: va_crps_resid(m, xc_tr, xc_va))
    sd = float(np.std(y_tr - m.predict(xc_tr)))
    out["CatBoost"] = (Predictive(mean=m.predict(xc_te), std=np.full(len(te), sd),
                                  kind=KIND_RESIDUAL), p)
    yhat, lo, hi = B._split_conformal(m.predict(xc_va), y_va, m.predict(xc_te))
    out["MAPIE-CatBoost"] = (Predictive(mean=yhat, lo=lo, hi=hi, kind=KIND_CONFORMAL), p)

    # NGBoost (Normal output)
    def va_crps_ngb(m):
        d = m.pred_dist(x_va)
        return crps_gaussian(y_va, np.asarray(d.loc), np.asarray(d.scale))
    _, p, m = select("NGBoost", lambda p: _fit_ngboost(x_tr, y_tr, p), va_crps_ngb)
    d = m.pred_dist(x_te)
    out["NGBoost"] = (Predictive(mean=np.asarray(d.loc), std=np.asarray(d.scale),
                                 kind=KIND_DISTRIBUTIONAL), p)
    return out


def gaussian_cdf(pred, t):
    """CDF of a Gaussian or conformal (inferred-sigma) Predictive at points t."""
    mean = np.asarray(pred.mean, float)
    if pred.std is not None:
        sd = np.maximum(np.asarray(pred.std, float), 1e-12)
    else:
        sd = np.maximum((np.asarray(pred.hi) - np.asarray(pred.lo)) / (2 * norm.ppf(0.975)), 1e-12)
    return norm.cdf((np.asarray(t, float) - mean) / sd)
