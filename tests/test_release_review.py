"""Regression tests for the findings of the 2.0.0 release review."""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import beta

from smm import (HRSMM, SMM, HierarchicalCellConfig, SubsetMixtureRegressor,
                 compare_smm_variants, predictive_scorer)
from smm.scalable import KernelHSMM


def _flat(a0, n=400):
    """Two identical predictors and singleton subsets: the likelihood is flat in the
    weights, so the posterior of pi_1 is the Beta(1 + a0, 1 + a0) prior."""
    rng = np.random.default_rng(0)
    a = rng.integers(0, 3, n)
    df = pd.DataFrame({"a": a, "b": a, "y": rng.normal(size=n) + a})
    return SMM(["a", "b"], "y", alpha0=a0, max_order=1, epochs=200).fit(df)


@pytest.mark.parametrize("a0", [0.1, 0.0])
def test_laplace_weight_uncertainty_is_bounded_and_not_degenerate(a0):
    m = _flat(a0)
    exact = beta.var(1 + a0, 1 + a0)
    W = m.weight_draws(20000)
    assert 0.6 * exact < W[:, 0].var() < 1.2 * exact      # was 1.25 (a0=0.1) and 0 (a0=0)
    wi = m.weight_intervals()
    assert ((wi.lo >= 0) & (wi.hi <= 1) & (wi.lo < 0.2) & (wi.hi > 0.8)).all()
    assert m.sigma_pi_.numpy()[0, 0] < 0.25                # a variance of a [0, 1] quantity


def test_numeric_categories_stay_distinct():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"f": rng.choice([0.1, 0.9], 400)})
    df["y"] = np.where(df.f == 0.9, 5.0, 0.0) + 0.1 * rng.normal(size=400)
    p = SMM(["f"], "y", epochs=50).fit(df).predict(pd.DataFrame({"f": [0.1, 0.9, 0.5]}))
    assert p[0] < 1.0 and p[1] > 4.0                       # were both 2.148
    assert 1.0 < p[2] < 4.0                                # unseen value: the prior predictive


def test_hrsmm_top_level_shrinkage_is_used():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"a": rng.integers(0, 3, 300), "b": rng.integers(0, 3, 300)})
    df["y"] = df.a + rng.normal(size=300)
    p = [HRSMM(["a", "b"], "y", kappa0=k, epochs=50, laplace=False).fit(df).predict(df[:5])
         for k in (1.0, 50.0)]
    assert not np.allclose(p[0], p[1])
    with pytest.raises(ValueError, match="conflicts with hierarchy.kappa0"):
        HRSMM(["a", "b"], "y", kappa0=5.0, hierarchy=HierarchicalCellConfig(kappa0=1.0))


def test_single_subset_benchmark_unseen_cell_uses_the_prior_predictive():
    rng = np.random.default_rng(3)
    tr = pd.DataFrame({"a": rng.integers(0, 3, 300), "b": rng.integers(0, 3, 300)})
    tr["y"] = tr.a + rng.normal(size=300)
    te = pd.DataFrame({"a": [0, 7], "b": [1, 1], "y": [0.0, 0.0]})
    out = compare_smm_variants(tr, te, ["a", "b"], "y", variants=["best_single_subset"],
                               epochs=50).iloc[0]
    assert np.isfinite(out.NLL) and out.Width > 0


def test_kernel_scores_do_not_depend_on_other_outcomes():
    rng = np.random.default_rng(4)
    X = pd.DataFrame({"x1": rng.integers(0, 3, 300), "x2": rng.integers(0, 3, 300)})
    X["y"] = X.x1 + rng.normal(size=300)
    tr, va, te = X[:200], X[200:250], X[250:].reset_index(drop=True)
    k = KernelHSMM(["x1", "x2"], "y", h_mult=(0.5,), gammas=(0.0,), epochs=50).fit(tr, va)
    _, r1 = k.score(te)
    te2 = te.copy(); te2.loc[5, "y"] = 50.0                 # far outside the training range
    _, r2 = k.score(te2)
    keep = np.arange(len(te)) != 5
    for key in ("lo", "hi", "crps", "nll"):
        assert np.array_equal(r1[key][keep], r2[key][keep]), key
    assert r2["crps"][5] > 40                               # the outlier itself is still scored


def test_probabilistic_scorers_work_inside_a_pipeline():
    pytest.importorskip("sklearn")
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer
    rng = np.random.default_rng(5)
    X = pd.DataFrame({"a": rng.integers(0, 3, 300), "b": rng.integers(0, 3, 300)})
    y = X.a.to_numpy() + rng.normal(size=300)
    est = SubsetMixtureRegressor(epochs=30, order_gamma=0.0).fit(X, y)
    pipe = make_pipeline(FunctionTransformer(lambda d: d), SubsetMixtureRegressor(
        epochs=30, order_gamma=0.0)).fit(X, y)
    for metric in ("crps", "log_score", "interval_score", "rmse", "mae"):
        s = predictive_scorer(metric)
        assert s(pipe, X, y) == pytest.approx(s(est, X, y)), metric
