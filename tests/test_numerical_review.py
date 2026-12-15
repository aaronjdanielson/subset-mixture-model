"""Regression tests for the numerical findings of the second (SMMBoost) review:
Laplace centring, kernel-score tail truncation, and large integer IDs."""
import warnings

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.stats import t as student_t

from smm import SMM, SubsetMixtureRegressor
from smm.encoding import CategoryEncoder
from smm.estimator import _TARGET
from smm.laplace import LogitPosterior
from smm.model import subset_mixture_neg_log_posterior
from smm.scoring import crps_on_grid, quantile_on_grid


def _two_subsets(seed=0):
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, 3, (2, 100))
    df = pd.DataFrame({"a": a, "b": b, "y": 3 * a + rng.normal(size=100)})
    return SMM(["a", "b"], "y", max_order=1).fit(df)


def _exact_quantile(model, q):
    """Quantile of pi_1 under the working posterior, by quadrature on the simplex."""
    cf = model._cf
    ll = student_t.logpdf(cf["y"].numpy()[:, None].astype(float), cf["df"].numpy().astype(float),
                          loc=cf["loc"].numpy().astype(float),
                          scale=np.sqrt(cf["scale2"].numpy().astype(float)))
    alpha = model.alpha_.numpy().astype(float)

    def logd(p):
        lw = np.log([p, 1 - p])
        return logsumexp(ll + lw, axis=1).sum() + (alpha - 1) @ lw
    top = max(logd(p) for p in np.linspace(1e-4, 1 - 1e-4, 999))
    cum = lambda u: quad(lambda p: np.exp(logd(p) - top), 0, u, epsabs=1e-13, limit=200)[0]
    z = cum(1.0)
    return brentq(lambda u: cum(u) / z - q, 1e-9, 1 - 1e-9)


def test_logit_posterior_gradient_and_hessian_match_autograd():
    rng = np.random.default_rng(5)
    tr = pd.DataFrame({c: rng.integers(0, 3, 300) for c in "abc"})
    tr["y"] = tr.a + tr.b * tr.c + rng.normal(size=300)
    m = SMM(list("abc"), "y", epochs=40).fit(tr)
    cf = m._cf
    post = LogitPosterior(cf, m.alpha_)
    e0 = torch.tensor(rng.normal(size=len(m.subsets_)), dtype=torch.float64)

    def fn(e):        # the package objective with the logit-density exponents (alpha + 1)
        return subset_mixture_neg_log_posterior(
            e, cf["y"].double(), cf["loc"].double(), cf["scale2"].double(), cf["df"].double(),
            mask=cf["mask"], alpha=m.alpha_.double() + 1.0, fallback=cf["fallback"],
            reduction="sum")
    ea = e0.clone().requires_grad_(True)
    g_auto, = torch.autograd.grad(fn(ea), ea)
    _, g, H = post.value_grad_hess(e0.numpy())
    assert np.allclose(g, g_auto.numpy(), atol=1e-9)
    assert np.allclose(H, torch.autograd.functional.hessian(fn, e0).numpy(), atol=1e-9)


def test_laplace_is_centred_at_the_logit_mode_and_importance_draws_are_exact():
    m = _two_subsets()
    exact = _exact_quantile(m, 0.025)                        # 0.929
    laplace = np.quantile(m.weight_draws(100000, seed=0)[:, 0], 0.025)
    assert laplace > 0.85                                    # was 0.681 (centred at fitted logits)
    imp = np.quantile(m.weight_draws(20000, seed=0, importance=True)[:, 0], 0.025)
    assert m.weight_draws_ess_ > 2000
    assert abs(imp - exact) < 0.005
    wi = m.weight_intervals()
    assert {"median", "lo", "hi"} <= set(wi.columns) and (wi.lo <= wi["median"]).all()


def test_importance_draws_warn_when_the_effective_sample_size_is_small():
    m = _two_subsets()
    with pytest.warns(RuntimeWarning, match="effective sample size"):
        m.weight_draws(500, importance=True, min_ess=10 ** 9)


def test_grid_crps_and_quantiles_cover_heavy_tails():
    root = student_t(3, loc=0.5, scale=2.0)
    grid = np.linspace(-3.0, 3.0, 801)                       # far narrower than the law
    y = np.array([0.37, -2.0, 2.9, 40.0, -250.0])
    F = np.tile(root.cdf(grid), (len(y), 1))
    tail = lambda tt, rows: root.cdf(tt)
    got = crps_on_grid(F, grid, y, tail, np.full(len(y), 2.0))
    exact = [quad(lambda x: root.cdf(x) ** 2, -np.inf, v, limit=500)[0]
             + quad(lambda x: root.sf(x) ** 2, v, np.inf, limit=500)[0] for v in y]
    assert np.allclose(got, exact, rtol=2e-6, atol=1e-6)
    for q in (0.025, 0.5, 0.975):
        assert np.allclose(quantile_on_grid(F, grid, q, tail, 2.0), root.ppf(q), atol=1e-6)
    clipped = quantile_on_grid(F, grid, 0.975)               # without a tail: clipped
    assert np.allclose(clipped, grid[-1])


@pytest.mark.parametrize("kappa0", [0.1, 1.0])
def test_kernel_scores_do_not_truncate_the_student_root(kappa0):
    X = pd.DataFrame({"a": np.tile([0, 0, 1, 1], 50)})
    y = np.tile([-1.0, 1.0], 100)
    xt = pd.DataFrame({"a": [5]})                            # unseen: all mass on the root
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = SubsetMixtureRegressor(cells="kernel", kappa0=kappa0, bandwidths=(0.5,),
                                   order_gamma=0.0, epochs=5)
        m.fit(X, y, X_val=X.iloc[:40], y_val=y[:40])
    root = student_t(4, loc=0, scale=np.sqrt(0.5 * (1 + 1 / kappa0)))
    for v in (50.0, 0.3, -7.0):
        exact = (quad(lambda x: root.cdf(x) ** 2, -np.inf, v, limit=500)[0]
                 + quad(lambda x: root.sf(x) ** 2, v, np.inf, limit=500)[0])
        assert m.crps(xt, [v]) == pytest.approx(exact, rel=1e-5)   # 41.43 vs 48.27 before
    coded = m._validated(xt)
    coded[_TARGET] = 0.0
    rows = m.model_.score(coded)[1]
    assert rows["lo"][0] == pytest.approx(root.ppf(0.025), abs=1e-4)   # was clipped at -4
    assert rows["hi"][0] == pytest.approx(root.ppf(0.975), abs=1e-4)


def test_large_integer_ids_stay_distinct():
    ids = pd.DataFrame({"id": [2 ** 53, 2 ** 53 + 1]})
    enc = CategoryEncoder().fit(ids, ["id"])
    codes = enc.transform(ids)["id"].tolist()
    assert codes[0] != codes[1]                              # both were 2**53
    assert [enc.decode("id", c) for c in codes] == [2 ** 53, 2 ** 53 + 1]
    small = pd.DataFrame({"id": [0, 3, 7]})                  # pre-coded data: unchanged
    assert CategoryEncoder().fit(small, ["id"]).transform(small)["id"].tolist() == [0, 3, 7]
