"""
Regression tests for the code-review findings of 2026-11-27:

  1. the plug-in Gaussian (stored as Student-t with df=1e8) must score the exact
     Gaussian NLL -- float32 lgamma cancellation used to add ~8.86 nats;
  2. cross-fitting: a held-out row's own outcome must not influence its
     out-of-fold components (fold-local empirical-Bayes prior and fallback);
  3. the predictive variance is the variance of the fitted mixture; the
     weight-uncertainty sensitivity D is reported separately;
  4. explain() works for an input whose cells are all unseen.
"""

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm, t as student_t

from smm import SMM, HRSMM
from smm import cells
from smm.crossfit import crossfit_components
from smm.hierarchy import HierarchicalSubsetMaker
from smm.subset_maker import SubsetMaker


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.integers(0, 4, n); x2 = rng.integers(0, 3, n); x3 = rng.integers(0, 3, n)
    y = 2.0 * (x1 == 0) + 1.5 * ((x2 == 1) & (x3 == 2)) + rng.normal(0, 1.0, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


FEAT = ["x1", "x2", "x3"]


# 1. Gaussian scoring ---------------------------------------------------------- #
def test_plugin_gaussian_nll_exact():
    # one cell, mean 0, unbiased sd 1  ->  NLL at y=0 is 0.5*log(2*pi) = 0.918939
    df = pd.DataFrame({"f": [0, 0, 0], "y": [-1.0, 0.0, 1.0]})
    m = SMM(["f"], "y", mode="plugin", cross_fit=False, laplace=False, epochs=5).fit(df)
    q = pd.DataFrame({"f": [0]})
    assert abs(m.nll(q, [0.0]) - norm.logpdf(0.0) * -1) < 1e-6
    assert abs(float(m.cdf(q, [0.0])[0]) - 0.5) < 1e-9


def test_student_t_logpdf_float32_inputs_match_float64():
    for d in (5.0, 104.0, 1e4, 4e4, 1e8):
        y, loc, s2 = 0.3, 0.1, 2.0
        ref = norm.logpdf(y, loc, np.sqrt(s2)) if d >= cells.GAUSSIAN_DF \
            else student_t.logpdf(y, d, loc, np.sqrt(s2))
        np32 = cells.student_t_logpdf_np(np.float32(y), np.float32(loc), np.float32(s2), np.float32(d))
        th = cells.student_t_logpdf(torch.tensor(y), torch.tensor(loc), torch.tensor(s2),
                                    torch.tensor(d)).item()
        assert abs(np32 - ref) < 1e-5, (d, np32, ref)
        assert abs(th - ref) < 1e-4, (d, th, ref)


# 2. No within-training self-influence in cross-fitting ------------------------ #
def _oof(df, maker_class, mk=None):
    return crossfit_components(df, FEAT, ["y"], K=5, seed=0,
                               maker_class=maker_class, maker_kwargs=mk)


def test_crossfit_no_self_influence():
    df = _data()
    for maker_class in (SubsetMaker, HierarchicalSubsetMaker):
        a = _oof(df, maker_class)
        df2 = df.copy()
        df2.loc[17, "y"] += 50.0                      # perturb ONE row's outcome
        b = _oof(df2, maker_class)
        for k in ("loc", "scale2", "df"):
            assert torch.equal(a[k][17], b[k][17]), (maker_class.__name__, k)
        for i in range(3):
            assert a["fallback"][i][17] == b["fallback"][i][17], maker_class.__name__
        # ... while other folds, which do train on row 17, do change
        assert not torch.equal(a["loc"], b["loc"])


# 3. Predictive variance = fitted-mixture variance ----------------------------- #
def test_predictive_variance_is_mixture_variance():
    df = _data(); te = _data(200, seed=5)
    m = SMM(FEAT, "y", epochs=150).fit(df)
    c = m.predictor_._components(m._prep(te))
    w, loc = c["tilde"].astype(float), c["loc"].astype(float)
    s2, nu = c["scale2"].astype(float), c["df"].astype(float)
    comp_var = s2 * nu / (nu - 2.0)                    # Student-t component variance
    mean = (w * loc).sum(1)
    mix_var = (w * (comp_var + loc ** 2)).sum(1) - mean ** 2
    v = m.predictor_.predictive_variance(m._prep(te), sigma_pi=m.sigma_pi_, return_components=True)
    assert np.allclose(v["total"], mix_var, rtol=1e-4)
    assert (v["D"] >= 0).all() and v["D"].max() > 0      # reported, but separate
    _, std = m.predict_with_uncertainty(te)
    assert np.allclose(std ** 2, mix_var, rtol=1e-4)


# 4. explain() on an all-unseen input ------------------------------------------ #
def test_explain_all_unseen_input():
    df = _data()
    for m in (SMM(FEAT, "y", epochs=50).fit(df), HRSMM(FEAT, "y", epochs=50).fit(df)):
        unseen = pd.DataFrame({"x1": [99], "x2": [99], "x3": [99]})
        e = m.explain(unseen)
        assert len(e) == 1 and e["order"].iloc[0] == 0
        assert abs(e.attrs["predicted_mean"] - float(m.predict(unseen)[0])) < 1e-4
        assert abs(e["contribution"].sum() - (e.attrs["predicted_mean"] - e.attrs["baseline"])) < 1e-6
