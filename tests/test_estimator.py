"""SubsetMixtureRegressor: the scikit-learn-style facade.

It must reproduce the package estimators it wraps, follow scikit-learn's
conventions (clone, Pipeline, GridSearchCV, pickling, feature names, errors), and
pass scikit-learn's own estimator checks.
"""
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from smm import HRSMM, HierarchicalCellConfig, SubsetMixtureRegressor, predictive_scorer
from smm.kernel_smm import KernelSMM

FAST = dict(epochs=60, order_gamma=(0.0, 1.0))


def _data(n, seed, labels=True):
    rng = np.random.default_rng(seed)
    x1 = rng.integers(0, 4, n); x2 = rng.integers(0, 3, n); x3 = rng.integers(0, 3, n)
    y = 10 + 2.0 * (x1 == 0) + 1.5 * ((x2 == 1) & (x3 == 2)) + rng.normal(0, 1.0, n)
    X = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})
    if labels:
        X["x1"] = X["x1"].map({0: "a", 1: "b", 2: "c", 3: "d"})
    return X, y


@pytest.fixture(scope="module")
def data():
    (X, y), (Xv, yv), (Xt, yt) = _data(400, 0), _data(150, 1), _data(120, 2)
    return X, y, Xv, yv, Xt, yt


@pytest.fixture(scope="module")
def fitted(data):
    X, y, Xv, yv, _, _ = data
    return SubsetMixtureRegressor(**FAST).fit(X, y, X_val=Xv, y_val=yv)


def _frame(X, y=None):
    df = X.copy()
    df["x1"] = df["x1"].map({"a": 0, "b": 1, "c": 2, "d": 3})
    if y is not None:
        df["y"] = y
    return df


def test_reproduces_hrsmm_over_the_gamma_grid(data, fitted):
    X, y, Xv, yv, Xt, yt = data
    tr, va = _frame(X, y), _frame(Xv, yv)
    best = None
    for g in FAST["order_gamma"]:
        m = HRSMM(["x1", "x2", "x3"], "y", hierarchy=HierarchicalCellConfig(order_gamma=g),
                  alpha0=0.1, epochs=60, laplace=False, seed=0).fit(tr, va)
        v = m.nll(va, yv)
        if best is None or v < best[0]:
            best = (v, g, m)
    assert fitted.gamma_ == best[1]
    assert np.allclose(fitted.predict(Xt), best[2].predict(_frame(Xt)), atol=1e-6)
    assert fitted.score(Xt, yt) == pytest.approx(-best[2].nll(_frame(Xt), yt), abs=1e-6)
    lo, hi = best[2].interval(_frame(Xt))
    assert np.allclose(fitted.predict_interval(Xt), np.column_stack([lo, hi]), atol=1e-4)


def test_pattern_engine_matches_lattice(data, fitted):
    X, y, Xv, yv, Xt, yt = data
    p = SubsetMixtureRegressor(engine="pattern", **FAST).fit(X, y, X_val=Xv, y_val=yv)
    assert (fitted.engine_, p.engine_) == ("lattice", "pattern")
    assert np.allclose(p.predict(Xt), fitted.predict(Xt), atol=1e-5)
    assert p.score(Xt, yt) == pytest.approx(fitted.score(Xt, yt), abs=1e-5)
    assert p.crps(Xt, yt) == pytest.approx(fitted.crps(Xt, yt), rel=1e-5)


def test_kernel_cells_reproduce_kernel_smm(data):
    X, y, Xv, yv, Xt, yt = data
    kw = dict(h_mult=(0.1, 0.5), gammas=(0.0, 1.0), epochs=60, seed=0)
    k = KernelSMM(["x1", "x2", "x3"], "y", **kw).fit(_frame(X, y), _frame(Xv, yv))
    f = SubsetMixtureRegressor(cells="kernel", bandwidths=(0.1, 0.5), **FAST).fit(
        X, y, X_val=Xv, y_val=yv)
    assert f.bandwidth_ == pytest.approx(k.h_) and f.gamma_ == k.gamma_
    assert np.allclose(f.predict(Xt), k.predict(_frame(Xt)), atol=1e-9)
    metrics, _ = k.score(_frame(Xt, yt))
    assert -f.score(Xt, yt) == pytest.approx(metrics["NLL"], abs=1e-9)
    assert f.crps(Xt, yt) == pytest.approx(metrics["CRPS"], rel=1e-9)


@pytest.mark.parametrize("cells", ["student", "kernel"])
def test_distribution_methods_agree(data, cells):
    X, y, Xv, yv, Xt, yt = data
    m = SubsetMixtureRegressor(cells=cells, bandwidths=(0.5,), **FAST).fit(X, y)
    q = m.predict_quantiles(Xt, (0.1, 0.5, 0.9))
    assert np.all(np.diff(q, axis=1) > 0)
    for j, p in enumerate((0.1, 0.5, 0.9)):
        assert np.allclose(m.predict_cdf(Xt, q[:, j]), p, atol=1e-6)
    mean, std = m.predict(Xt, return_std=True)
    assert np.all(std > 0) and mean.shape == (len(Xt),)
    assert np.allclose(m.predict_interval(Xt, 0.8), q[:, [0, 2]])
    assert m.score(Xt, yt) == pytest.approx(np.mean(m.predict_logpdf(Xt, yt)))
    e = m.explain(Xt.iloc[[0]])
    assert e.contribution.sum() + e.attrs["baseline"] == pytest.approx(mean[0], abs=1e-6)
    w = m.subset_weights_
    assert len(w) == 7 and w.sum() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("cells", ["student", "kernel"])
def test_sample_draws_from_the_predictive_distribution(data, cells):
    X, y, _, _, Xt, _ = data
    m = SubsetMixtureRegressor(cells=cells, bandwidths=(0.5,), **FAST).fit(X, y)
    rows = Xt.head(4).copy()
    rows.loc[rows.index[3], "x1"] = "never seen"                 # unseen level
    D = m.sample(rows, 20000, random_state=0)
    assert D.shape == (4, 20000) and np.isfinite(D).all()
    assert np.array_equal(D, m.sample(rows, 20000, random_state=0))
    q = m.predict_quantiles(rows, (0.1, 0.5, 0.9))
    for j, p in enumerate((0.1, 0.5, 0.9)):                       # SE of a share: 0.002
        assert np.allclose((D <= q[:, [j]]).mean(1), p, atol=0.012)
    assert np.allclose(D.mean(1), m.predict(rows), atol=0.06)
    with pytest.raises(ValueError, match="n_draws"):
        m.sample(rows, 0)


def test_scikit_learn_interop(data):
    sklearn = pytest.importorskip("sklearn")
    from sklearn.base import clone
    from sklearn.model_selection import GridSearchCV, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer
    X, y, _, _, Xt, yt = data
    est = SubsetMixtureRegressor(**FAST)
    assert clone(est).get_params() == est.get_params()
    assert repr(est) == "SubsetMixtureRegressor(order_gamma=(0.0, 1.0), epochs=60)"
    search = GridSearchCV(est, {"pooling": ["parents", "global"]}, cv=2,
                          scoring=predictive_scorer("crps")).fit(X, y)
    assert search.best_params_["pooling"] in ("parents", "global")
    assert np.isfinite(cross_val_score(est, X, y, cv=2)).all()
    pipe = make_pipeline(FunctionTransformer(lambda d: d.astype(str)), clone(est)).fit(X, y)
    assert np.isfinite(pipe.predict(Xt)).all()
    m = clone(est).fit(X, y)
    assert np.array_equal(pickle.loads(pickle.dumps(m)).predict(Xt), m.predict(Xt))
    assert sklearn.utils.validation.check_is_fitted(m) is None


def test_inputs_and_errors(data, fitted):
    X, y, _, _, Xt, _ = data
    new = Xt.head(3).copy(); new.loc[new.index[0], "x1"] = "never seen"
    assert np.isfinite(fitted.predict(new)).all()
    with pytest.warns(UserWarning, match="does not have valid feature names"):
        fitted.predict(Xt.to_numpy())
    with pytest.raises(ValueError, match="feature names should match"):
        fitted.predict(Xt.rename(columns={"x1": "z"}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(ValueError, match="expecting 3 features"):
            fitted.predict(Xt[["x1", "x2"]].to_numpy())
    with pytest.raises(ValueError, match="NaN"):
        fitted.predict(Xt.assign(x2=np.nan))
    with pytest.raises(ValueError, match="Reshape your data"):
        SubsetMixtureRegressor().fit(np.arange(10), np.arange(10.0))
    with pytest.raises(ValueError, match="pooling must be one of"):
        SubsetMixtureRegressor(pooling="nope").fit(X, y)
    with pytest.raises(AttributeError, match="not fitted"):
        SubsetMixtureRegressor().predict(Xt)
    with pytest.raises(ValueError, match="max_order needs engine='lattice'"):
        SubsetMixtureRegressor(engine="pattern", max_order=2).fit(X, y)


def test_continuous_feature_warns():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.integers(0, 3, 200), "b": rng.normal(size=200)})
    with pytest.warns(UserWarning, match="treated as categorical"):
        SubsetMixtureRegressor(epochs=10, order_gamma=0.0).fit(X, rng.normal(size=200))


try:
    import re
    import sklearn
    from sklearn.utils.estimator_checks import parametrize_with_checks
    _SKLEARN_VERSION = tuple(int(v) for v in re.match(
        r"(\d+)\.(\d+)(?:\.(\d+))?", sklearn.__version__).groups(default="0"))
    _HAVE_CHECKS = _SKLEARN_VERSION >= (1, 6, 0)
except ImportError:          # pragma: no cover
    _HAVE_CHECKS = False

# scikit-learn 1.6.0-1.7.0 cannot run this check on an estimator with categorical
# input: it casts its data to int32 and then subtracts the float mean in place, which
# raises before the estimator is called. Fixed in 1.7.1; 1.6.1 is the last release for
# Python 3.9.
_UNRUNNABLE_CHECKS = ({"check_positive_only_tag_during_fit"}
                      if _HAVE_CHECKS and _SKLEARN_VERSION < (1, 7, 1) else set())


def _check_name(check):
    while hasattr(check, "func"):          # unwrap functools.partial
        check = check.func
    return check.__name__


if _HAVE_CHECKS:
    @parametrize_with_checks([
        SubsetMixtureRegressor(order_gamma=(0.0,), max_order=2, n_folds=2, epochs=20,
                               patience=5),
        SubsetMixtureRegressor(cells="kernel", order_gamma=(0.0,), bandwidths=(0.5, 1.0),
                               n_folds=2, epochs=20, patience=5),
    ])
    def test_scikit_learn_estimator_checks(estimator, check):
        if _check_name(check) in _UNRUNNABLE_CHECKS:
            pytest.skip("scikit-learn < 1.7.1 cannot run this check on categorical input")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            check(estimator)
