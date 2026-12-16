"""Regression tests for the findings of the post-2.0.0 package review.

  1. CRPS of the Student-t mixture: accurate numerical integration (it was a plain
     trapezoid rule across the jump at y, with errors up to ~2% for a single outcome).
  2. Importance-resampled weight draws with a single subset return n_draws rows
     (they returned oversample * n_draws).
  3. In label-coded columns a missing value is its own level, so a category unseen in
     fit cannot match the training rows whose value was missing.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import beta as beta_fn
from scipy.stats import norm, t as student_t

from smm import SMM
from smm.encoding import CategoryEncoder
from smm.predictor import SubsetMixturePredictor


def _predictor(w, loc, scale, df):
    """A predictor whose every row is the mixture sum_s w_s t_df_s(loc_s, scale_s)."""
    w, loc, scale, df = (np.atleast_1d(np.asarray(a, float)) for a in (w, loc, scale, df))
    var = np.where(df > 2, scale ** 2 * df / np.maximum(df - 2, 1e-9), scale ** 2)

    def comps(n):
        rep = lambda a: np.repeat(a[None, :], n, axis=0)
        return dict(tilde=rep(w), loc=rep(loc), scale2=rep(scale ** 2), df=rep(df),
                    e_sigma2=rep(var), var_mu=np.zeros((n, len(w))),
                    mask=np.ones((n, len(w)), bool))

    p = SubsetMixturePredictor.__new__(SubsetMixturePredictor)
    p._components = lambda y_len: comps(y_len)
    return p


def _crps(p, y0):
    return p.crps(1, np.array([float(y0)]))


def _crps_quad(cdf, y0):
    below = quad(lambda t: cdf(t) ** 2, -np.inf, y0, limit=400)[0]
    above = quad(lambda t: (1.0 - cdf(t)) ** 2, y0, np.inf, limit=400)[0]
    return below + above


def _crps_student(z, nu):
    """Closed-form CRPS of the standard Student-t (nu > 1) at z."""
    return (z * (2 * student_t.cdf(z, nu) - 1)
            + 2 * student_t.pdf(z, nu) * (nu + z ** 2) / (nu - 1)
            - 2 * np.sqrt(nu) * beta_fn(0.5, nu - 0.5) / ((nu - 1) * beta_fn(0.5, nu / 2) ** 2))


OUTCOMES = [-14.0, -3.0, -1.3, -0.69, -0.02, 0.0, 0.37, 1.0, 1.96, 4.5, 25.0]


@pytest.mark.parametrize("y0", OUTCOMES)
def test_crps_matches_the_gaussian_closed_form(y0):
    p = _predictor([1.0], [0.0], [1.0], [1e8])
    exact = y0 * (2 * norm.cdf(y0) - 1) + 2 * norm.pdf(y0) - 1 / np.sqrt(np.pi)
    assert abs(_crps(p, y0) - exact) < 1e-4 * exact


@pytest.mark.parametrize("nu", [2.5, 4.0, 30.0])
@pytest.mark.parametrize("y0", OUTCOMES)
def test_crps_matches_the_student_t_closed_form(nu, y0):
    loc, scale = 3.0, 2.0
    p = _predictor([1.0], [loc], [scale], [nu])
    exact = scale * _crps_student((y0 - loc) / scale, nu)
    assert abs(_crps(p, y0) - exact) < 1e-4 * exact


def test_student_t_closed_form_is_right():
    cdf = lambda t: student_t.cdf(t, 3.0)
    for z in (-2.0, 0.0, 0.7):
        assert abs(_crps_student(z, 3.0) - _crps_quad(cdf, z)) < 1e-7


@pytest.mark.parametrize("y0", [-6.0, -1.0, 0.5, 2.0, 7.9, 40.0])
def test_crps_of_a_bimodal_mixture_matches_quadrature(y0):
    w, loc, scale, nu = [0.7, 0.3], [0.0, 8.0], [1.0, 0.5], [6.0, 3.0]
    p = _predictor(w, loc, scale, nu)
    cdf = lambda t: sum(wi * student_t.cdf((t - m) / s, v) for wi, m, s, v in zip(w, loc, scale, nu))
    exact = _crps_quad(cdf, y0)
    assert abs(_crps(p, y0) - exact) < 2e-4 * exact


def test_mean_crps_over_many_outcomes():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(2000)
    p = _predictor([1.0], [0.0], [1.0], [1e8])
    exact = (y * (2 * norm.cdf(y) - 1) + 2 * norm.pdf(y) - 1 / np.sqrt(np.pi)).mean()
    assert abs(p.crps(len(y), y) - exact) < 1e-5 * exact


def test_importance_draws_with_a_single_subset_have_the_requested_size():
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"a": rng.integers(0, 3, 300)})
    d["y"] = d.a + rng.normal(0, 1, len(d))
    m = SMM(["a"], "y").fit(d[:200], d[200:])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for importance in (False, True):
            W = m.weight_draws(50, importance=importance)
            assert W.shape == (50, 1)
            assert np.allclose(W, 1.0)


def test_missing_and_unseen_values_get_different_codes():
    tr = pd.DataFrame({"a": ["x", None, "y", np.nan, "x"]})
    enc = CategoryEncoder().fit(tr, ["a"])
    coded = enc.transform(pd.DataFrame({"a": ["x", "y", None, np.nan, pd.NA, "never seen"]}))["a"]
    assert coded.tolist() == [0, 1, 2, 2, 2, -1]
    assert enc.decode("a", 2) == "<missing>" and enc.decode("a", -1) == "<unseen>"
    assert set(enc.transform(tr)["a"]) == {0, 1, 2}           # -1 is no training code


def test_unseen_category_does_not_match_the_missing_value_cell():
    rng = np.random.default_rng(2)
    n = 400
    a = rng.choice(np.array(["x", "y", None], dtype=object), n, p=[0.45, 0.45, 0.10])
    level = np.where(a == "x", 0.0, np.where(a == "y", 1.0, 50.0))   # missing: far away
    d = pd.DataFrame({"a": a, "b": rng.integers(0, 2, n), "y": level + rng.normal(0, 0.5, n)})
    m = SMM(["a", "b"], "y").fit(d[:300], d[300:])
    q = pd.DataFrame({"a": ["never seen", None], "b": [0, 0], "y": [0.0, 0.0]})
    unseen, missing = m.predict(q)
    assert missing > 40.0                       # the missing level is a level of its own
    assert unseen < 15.0                        # unseen: only the subset {b} matches
    assert "<missing>" in set(m.cell_table(("a",))["a"])
