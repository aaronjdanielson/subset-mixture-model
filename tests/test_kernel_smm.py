"""Hierarchical kernel cells: the pattern-sum recursion equals the definition."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from smm.kernel_smm import KernelSMM, _popcount

FEAT = ["x1", "x2", "x3"]


def _data(n, seed):
    rng = np.random.default_rng(seed)
    x1 = rng.integers(0, 4, n); x2 = rng.integers(0, 3, n); x3 = rng.integers(0, 3, n)
    y = 10 + 2.0 * (x1 == 0) + 1.5 * ((x2 == 1) & (x3 == 2)) + rng.normal(0, 1.0, n)
    y = np.where(rng.random(n) < 0.2, 10.0, np.round(y, 1))           # ties and a point mass
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


def _brute(Xr, yr, xq, h, gamma, kappa1=1.0, hierarchical=True, policy="precision",
           root="kde", a0=2.0):
    """Weight vector over reference rows (plus a root share, last entry) of every
    observed cell at xq, by definition."""
    D = Xr.shape[1]; n = len(yr)
    loc = yr.mean(); s2 = yr.var()
    sc2 = (a0 - 1) * s2 * (kappa1 + 1) / (a0 * kappa1); nu = 2 * a0
    yy = np.append(yr ** 2 + h * h, sc2 * nu / (nu - 2) + loc ** 2)      # second moments
    y1 = np.append(yr, loc)
    a = {0: np.append(np.full(n, 1.0 / n), 0.0) if root == "kde" else np.append(np.zeros(n), 1.0)}
    cnt = {0: n}
    for tm in sorted(range(1, 1 << D), key=_popcount):
        rows = np.all([Xr[:, d] == xq[d] for d in range(D) if tm & (1 << d)], axis=0)
        nt = int(rows.sum())
        if nt == 0:
            continue
        k = _popcount(tm)
        par = [0] if (k == 1 or not hierarchical) else [tm ^ (1 << d) for d in range(D) if tm & (1 << d)]
        if policy == "equal":
            raw = np.ones(len(par))
        else:
            raw = np.array([(cnt[p] + 1) / (a[p] @ yy - (a[p] @ y1) ** 2 + 1e-9) for p in par])
        w = raw / raw.sum()
        kap = kappa1 * math.exp(gamma * (k - 1))
        lam = kap / (nt + kap)
        own = np.append(rows / nt, 0.0)
        a[tm] = (1 - lam) * own + lam * sum(wi * a[p] for wi, p in zip(w, par))
        cnt[tm] = nt
    return a


def _fitted(**kw):
    tr, va = _data(300, 0), _data(80, 1)
    return KernelSMM(FEAT, "y", h_mult=(0.1, 0.5), gammas=(0.0, 1.0), epochs=80, **kw).fit(tr, va), tr


def _root_pdf(m, yr, y):
    from scipy.stats import t as student_t
    loc = yr.mean(); sc2 = (m.a0 - 1) * yr.var() * (m.kappa1 + 1) / (m.a0 * m.kappa1)
    return student_t.pdf(y, 2 * m.a0, loc, np.sqrt(sc2))


def test_out_of_fold_component_densities_match_definition():
    for kw in (dict(root="kde"), dict(root="kde", hierarchical=False),
               dict(root="kde", parent_policy="equal"), dict(root="student"),
               dict(root="student", hierarchical=False)):
        m, tr = _fitted(**kw)
        h, g = m.h_, 0.5
        st = m._pattern_stats(m.Xtr_, m.ytr_, [h], fold_q=m.fold_)
        rec = m._recursion(st, h, g, m.ytr_, st["H"][0])
        for i in range(0, len(tr), 37):
            ref = m.fold_ != m.fold_[i]
            a = _brute(m.Xtr_[ref], m.ytr_[ref], m.Xtr_[i], h, g,
                       hierarchical=m.hierarchical, policy=m.parent_policy, root=m.root)
            phi = np.append(norm.pdf((m.ytr_[i] - m.ytr_[ref]) / h) / h,
                            _root_pdf(m, m.ytr_[ref], m.ytr_[i]))
            for tm, av in a.items():
                assert abs(av @ phi - rec["dens"][i, tm]) < 1e-10 * max(1.0, av @ phi)


def test_observation_weights_reproduce_the_predictive_distribution():
    m, tr = _fitted(root="kde")
    te = _data(40, 2)
    A, root = m.observation_weights(te)
    assert (A >= 0).all() and np.allclose(A.sum(1) + root, 1.0)
    metrics, rows = m.score(te)                    # asserts density(A) == mixture density
    assert np.allclose(A @ m.ytr_, rows["mean"])
    # the weights over rows are the mixture of the per-cell definitions
    w = m.pi_
    for q in range(0, len(te), 9):
        xq = m._codes(te.iloc[[q]])[0]
        a = _brute(m.Xtr_, m.ytr_, xq, m.h_, m.gamma_)
        a = {k: v[:-1] for k, v in a.items()}
        obs = [tm for tm in a if tm != 0]
        if not obs:
            continue
        mix = sum(w[tm - 1] * a[tm] for tm in obs) / sum(w[tm - 1] for tm in obs)
        assert np.allclose(mix, A[q], atol=1e-12)


def test_student_root_keeps_heavy_tailed_share():
    m, tr = _fitted(root="student")
    te = _data(30, 3)
    A, root = m.observation_weights(te)
    assert (root > 0).all() and np.allclose(A.sum(1) + root, 1.0)
    metrics, rows = m.score(te)
    assert np.isfinite(metrics["NLL"]) and 0 <= metrics["Cov95"] <= 1


def test_root_share_distribution_cdf_crps_and_log_score_match_definition():
    """Sparse cells and strong pooling give the Student-t root appreciable weight; the
    predictive CDF, CRPS, density and recorded-outcome probability of the fitted model
    must equal those of the root-plus-kernels expansion built from the definition."""
    from scipy.stats import t as student_t
    from smm.scoring import interval_prob_std
    tr, va, te = _data(120, 5), _data(60, 6), _data(30, 7)
    m = KernelSMM(FEAT, "y", h_mult=(0.3,), gammas=(1.0,), kappa1=4.0, root="student",
                  epochs=60).fit(tr, va)
    A, r = m.observation_weights(te)
    assert r.max() > 0.05                                  # the root matters here
    y = te["y"].to_numpy(float)
    lo, hi = np.round(y, 1) - 0.05, np.round(y, 1) + 0.05  # responses recorded to 0.1
    metrics, rows = m.score(te, bins=(lo, hi))
    grid, h = rows["grid"], m.h_
    loc = m.ytr_.mean(); sd = np.sqrt((m.a0 - 1) * m.ytr_.var() * (m.kappa1 + 1) / (m.a0 * m.kappa1))
    nu = 2 * m.a0
    for q in range(len(te)):
        a = _brute(m.Xtr_, m.ytr_, m._codes(te.iloc[[q]])[0], h, m.gamma_, kappa1=4.0, root="student")
        obs = [tm for tm in a if tm != 0]
        mix = (sum(m.pi_[tm - 1] * a[tm] for tm in obs) / sum(m.pi_[tm - 1] for tm in obs)
               if obs else a[0])
        aq, rq = mix[:-1], mix[-1]
        assert np.allclose(aq, A[q], atol=1e-12) and abs(rq - r[q]) < 1e-12
        Fx = lambda x: aq @ norm.cdf((x - m.ytr_) / h) + rq * student_t.cdf(x, nu, loc, sd)
        crps = (quad(lambda x: Fx(x) ** 2, -np.inf, y[q], limit=400)[0]
                + quad(lambda x: (1.0 - Fx(x)) ** 2, y[q], np.inf, limit=400)[0])
        assert abs(crps - rows["crps"][q]) < 1e-5 * max(1.0, crps)   # exact, root tails included
        f = aq @ (norm.pdf((y[q] - m.ytr_) / h) / h) + rq * student_t.pdf(y[q], nu, loc, sd)
        assert abs(np.log(f) + rows["nll"][q]) < 1e-10
        pb = aq @ (norm.cdf((hi[q] - m.ytr_) / h) - norm.cdf((lo[q] - m.ytr_) / h)) + \
            rq * (student_t.cdf(hi[q], nu, loc, sd) - student_t.cdf(lo[q], nu, loc, sd))
        assert abs(np.log(pb) + rows["ls"][q]) < 1e-8
        assert abs(aq @ m.ytr_ + rq * loc - rows["mean"][q]) < 1e-10


def test_recorded_outcome_probability_for_smm_mixture():
    from smm import HRSMM
    smm_interval_prob = pytest.importorskip("experiments.metrics").smm_interval_prob  # repo only
    tr, te = _data(250, 8), _data(40, 9)
    m = HRSMM(FEAT, "y", epochs=60).fit(tr)
    y = te["y"].to_numpy(float)
    lo, hi = y - 0.5, y + 0.5
    p = smm_interval_prob(m, te, lo, hi)
    assert np.allclose(p, m.cdf(te, hi) - m.cdf(te, lo), atol=1e-6)


def test_cdf_at_matches_recorded_outcome_probability():
    LiRacine = pytest.importorskip("experiments.kernel_baseline").LiRacine  # repo only
    tr, va, te = _data(150, 10), _data(60, 11), _data(25, 12)
    y = te["y"].to_numpy(float)
    lo, hi = y - 0.05, y + 0.05
    m = KernelSMM(FEAT, "y", h_mult=(0.3,), gammas=(0.5,), epochs=40).fit(tr, va)
    _, rows = m.score(te, bins=(lo, hi))
    assert np.allclose(m.cdf_at(te, hi) - m.cdf_at(te, lo), np.exp(-rows["ls"]), atol=1e-10)
    lr = LiRacine(FEAT, "y").fit(tr)
    dens, _ = lr.score(te, bins=(lo, hi))
    p = lr.cdf_at(te, hi) - lr.cdf_at(te, lo)
    assert abs(-np.log(p).mean() - dens["LS"]) < 1e-8
