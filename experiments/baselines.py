"""
Centralized baselines. Each returns a `metrics.Predictive` so scoring goes
through the single `metrics.score` path, and every method is tagged
distributional / residual / conformal (the reviewer asked NLL comparisons to
separate native-probabilistic models from heuristic residual-std baselines).

Uniform signature: run_fn(train, val, test, cat_cols, target) -> Predictive.
`val` is used only by the conformal (MAPIE) methods; others ignore it.
Model configurations are preserved verbatim from the original run_experiments.py.
"""

import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression, BayesianRidge

from experiments.metrics import (
    Predictive, KIND_DISTRIBUTIONAL, KIND_RESIDUAL, KIND_CONFORMAL,
)


def _onehot(train, test, cat_cols, val=None):
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    x_tr = enc.fit_transform(train[cat_cols].astype(str))
    x_te = enc.transform(test[cat_cols].astype(str))
    if val is not None:
        return x_tr, enc.transform(val[cat_cols].astype(str)), x_te
    return x_tr, x_te


# --- individual baselines ---------------------------------------------------
def global_mean(train, val, test, cat_cols, target):
    mu, sd = float(train[target].mean()), float(train[target].std())
    n = len(test)
    return Predictive(mean=np.full(n, mu), std=np.full(n, sd), kind=KIND_RESIDUAL)


def linear(train, val, test, cat_cols, target):
    x_tr, x_te = _onehot(train, test, cat_cols)
    y_tr = train[target].values
    m = LinearRegression().fit(x_tr, y_tr)
    yhat = m.predict(x_te)
    resid = float(np.std(y_tr - m.predict(x_tr)))
    return Predictive(mean=yhat, std=np.full(len(yhat), resid), kind=KIND_RESIDUAL)


def bayesian_ridge(train, val, test, cat_cols, target):
    x_tr, x_te = _onehot(train, test, cat_cols)
    m = BayesianRidge().fit(x_tr, train[target].values)
    yhat, ystd = m.predict(x_te, return_std=True)
    return Predictive(mean=yhat, std=ystd, kind=KIND_DISTRIBUTIONAL)


def ngboost(train, val, test, cat_cols, target):
    from ngboost import NGBRegressor
    from ngboost.distns import Normal
    x_tr, x_te = _onehot(train, test, cat_cols)
    m = NGBRegressor(Dist=Normal, n_estimators=500, verbose=False,
                     random_state=42).fit(x_tr, train[target].values)
    d = m.pred_dist(x_te)
    return Predictive(mean=np.asarray(d.loc), std=np.asarray(d.scale),
                      kind=KIND_DISTRIBUTIONAL)


def lgbm(train, val, test, cat_cols, target):
    import lightgbm as lgb
    x_tr, x_te = _onehot(train, test, cat_cols)
    y_tr = train[target].values
    m = lgb.LGBMRegressor(n_estimators=300, num_leaves=31, random_state=42,
                          verbose=-1).fit(x_tr, y_tr)
    yhat = m.predict(x_te)
    resid = float(np.std(y_tr - m.predict(x_tr)))
    return Predictive(mean=yhat, std=np.full(len(yhat), resid), kind=KIND_RESIDUAL)


def catboost(train, val, test, cat_cols, target):
    from catboost import CatBoostRegressor
    x_tr, x_te = train[cat_cols].values, test[cat_cols].values
    y_tr = train[target].values
    idx = list(range(len(cat_cols)))
    m = CatBoostRegressor(iterations=300, random_seed=42, verbose=0)
    m.fit(x_tr, y_tr, cat_features=idx)
    yhat = m.predict(x_te)
    resid = float(np.std(y_tr - m.predict(x_tr)))
    return Predictive(mean=yhat, std=np.full(len(yhat), resid), kind=KIND_RESIDUAL)


def _split_conformal(pred_val, y_val, pred_test, level=0.95):
    """
    Symmetric split-conformal intervals (the method MAPIE implements): calibrate
    on the validation set with absolute-residual conformity scores and apply the
    finite-sample-corrected quantile to the test predictions. Robust to any base
    regressor (MAPIE 1.3's fitted-check is incompatible with CatBoost cat_features).
    """
    scores = np.abs(np.asarray(y_val, float) - np.asarray(pred_val, float))
    n = len(scores)
    q_level = min(1.0, np.ceil((n + 1) * level) / max(n, 1))
    q = float(np.quantile(scores, q_level, method="higher"))
    pred_test = np.asarray(pred_test, float)
    return pred_test, pred_test - q, pred_test + q


def mapie_lgbm(train, val, test, cat_cols, target):
    import lightgbm as lgb
    x_tr, x_va, x_te = _onehot(train, test, cat_cols, val=val)
    base = lgb.LGBMRegressor(n_estimators=300, num_leaves=31, random_state=42,
                             verbose=-1).fit(x_tr, train[target].values)
    yhat, lo, hi = _split_conformal(base.predict(x_va), val[target].values, base.predict(x_te))
    return Predictive(mean=yhat, lo=lo, hi=hi, kind=KIND_CONFORMAL)


def mapie_catboost(train, val, test, cat_cols, target):
    from catboost import CatBoostRegressor
    idx = list(range(len(cat_cols)))
    base = CatBoostRegressor(iterations=300, random_seed=42, verbose=0)
    base.fit(train[cat_cols].values, train[target].values, cat_features=idx)
    yhat, lo, hi = _split_conformal(base.predict(val[cat_cols].values), val[target].values,
                                    base.predict(test[cat_cols].values))
    return Predictive(mean=yhat, lo=lo, hi=hi, kind=KIND_CONFORMAL)


# --- registry + safe dispatch ----------------------------------------------
# Order defines the canonical method ordering in tables.
REGISTRY = {
    "GlobalMean": global_mean,
    "Linear": linear,
    "BayesianRidge": bayesian_ridge,
    "NGBoost": ngboost,
    "LightGBM": lgbm,
    "CatBoost": catboost,
    "MAPIE-LightGBM": mapie_lgbm,
    "MAPIE-CatBoost": mapie_catboost,
}

# Which methods model a full predictive distribution (for the paper's split).
DISTRIBUTIONAL = {"BayesianRidge", "NGBoost", "SMM"}


def run(name, train, val, test, cat_cols, target):
    """Run a baseline by name; returns a Predictive, or None if it errors/missing."""
    try:
        return REGISTRY[name](train, val, test, cat_cols, target)
    except Exception as e:  # missing package, fit failure, etc.
        print(f"  [skip {name}: {type(e).__name__}: {e}]")
        return None
