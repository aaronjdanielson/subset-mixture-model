"""smm.scalable: the pattern-space estimators reproduce the package estimators.

StudentHSMM (exact settings) must give the same fit as smm.HRSMM over the same gamma
grid, and KernelHSMM the same fit as smm.kernel_smm.KernelSMM: same selection, same
mixture weights, same test scores. The large-data approximations must stay close.
"""
import numpy as np
import pandas as pd
import pytest

from smm import HRSMM, HierarchicalCellConfig
from smm.kernel_smm import KernelSMM
from smm.scalable import KernelHSMM, StudentHSMM, subset_sum, superset_sum

FEAT = ["x1", "x2", "x3"]
GAMMAS = (0.0, 1.0)
EPOCHS = 60


def _data(n, seed):
    rng = np.random.default_rng(seed)
    x1 = rng.integers(0, 4, n); x2 = rng.integers(0, 3, n); x3 = rng.integers(0, 3, n)
    y = 10 + 2.0 * (x1 == 0) + 1.5 * ((x2 == 1) & (x3 == 2)) + rng.normal(0, 1.0, n)
    y = np.where(rng.random(n) < 0.2, 10.0, np.round(y, 1))           # ties and a point mass
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


@pytest.fixture(scope="module")
def splits():
    return _data(400, 0), _data(150, 1), _data(150, 2)


def _bins(df):
    y = df["y"].to_numpy(float)
    return (y - 0.05, y + 0.05), y == 10.0


def test_transforms_match_brute_force():
    D = 4
    rng = np.random.default_rng(0)
    a = rng.normal(size=(3, 1 << D))
    sup, sub = superset_sum(a.copy(), D), subset_sum(a.copy(), D)
    for t in range(1 << D):
        assert np.allclose(sup[:, t], sum(a[:, P] for P in range(1 << D) if P & t == t))
        assert np.allclose(sub[:, t], sum(a[:, s] for s in range(1 << D) if s & t == s))


@pytest.fixture(scope="module")
def student_pair(splits):
    tr, va, _ = splits
    yva = va["y"].to_numpy(float)
    stock = []
    for g in GAMMAS:
        m = HRSMM(FEAT, "y", hierarchy=HierarchicalCellConfig(order_gamma=g), kappa0=1.0,
                  a0=2.0, alpha0=0.1, lam=0.0, cross_fit=True, K=5, epochs=EPOCHS, lr=0.05,
                  patience=40, laplace=False, seed=0).fit(tr, va)
        stock.append((m.nll(va, yva), g, m))
    s = StudentHSMM(FEAT, "y", gammas=GAMMAS, epochs=EPOCHS, seed=0).fit(tr, va)
    return stock, s


def test_student_hsmm_matches_hrsmm(splits, student_pair):
    _, _, te = splits
    stock, s = student_pair
    # same validation log score for every gamma, hence the same choice
    for (v, g, _), r in zip(stock, s.selection_):
        assert r["gamma"] == g
        assert abs(v - r["val_nll"]) < 1e-5
    v0, g0, m = min(stock, key=lambda t: t[0])
    assert s.gamma_ == g0
    # same mixture weights (subsets matched by name)
    pos = {tuple(sub): j for j, sub in enumerate(m.subsets_)}
    pi0 = m.weight_vector_.numpy()[[pos[sub] for sub in s.subsets_]]
    assert np.max(np.abs(pi0 - s.pi_)) < 1e-5
    # same test predictions and scores
    y = te["y"].to_numpy(float)
    met, rows = s.score(te)
    assert np.allclose(rows["mean"], m.predict(te), rtol=1e-5, atol=1e-4)
    assert abs(met["NLL"] - m.nll(te, y)) < 1e-4
    assert abs(met["CRPS"] - float(np.mean(m.crps(te, y)))) < 1e-3 * met["CRPS"]
    lo, hi = m.interval(te)
    assert np.allclose(rows["lo"], lo, atol=1e-3) and np.allclose(rows["hi"], hi, atol=1e-3)


def test_kernel_hsmm_matches_kernel_smm(splits):
    tr, va, te = splits
    kw = dict(h_mult=(0.1, 0.5), gammas=GAMMAS, epochs=80, seed=0)
    k0 = KernelSMM(FEAT, "y", hierarchical=True, **kw).fit(tr, va)
    k1 = KernelHSMM(FEAT, "y", hierarchical=True, **kw).fit(tr, va)
    for r0, r1 in zip(k0.selection_, k1.selection_):
        assert (r0["h_mult"], r0["gamma"]) == (r1["h_mult"], r1["gamma"])
        assert abs(r0["val_crps"] - r1["val_crps"]) < 1e-8
        assert abs(r0["val_nll"] - r1["val_nll"]) < 1e-6
    for rule in ("paired", "1se", "min"):
        c0, c1 = k0.choices_[rule], k1.choices_[rule]
        assert (c0["h_mult"], c0["gamma"]) == (c1["h_mult"], c1["gamma"])
    assert np.max(np.abs(k0.pi_ - k1.pi_)) < 1e-8
    bins, zero = _bins(te)
    a, _ = k0.score(te, bins=bins, zero=zero)
    b, _ = k1.score(te, bins=bins, zero=zero)
    for key in ("RMSE", "NLL", "CRPS", "LS", "Cov95", "Width"):
        assert abs(a[key] - b[key]) < 1e-8 * max(1.0, abs(a[key])), key
    assert k1.density_check_ < 1e-6


def test_approximations_stay_close(splits, student_pair):
    tr, va, te = splits
    _, s = student_pair
    exact, _ = s.score(te)
    pruned = StudentHSMM(FEAT, "y", gammas=GAMMAS, epochs=EPOCHS, seed=0,
                         prune_eps=1e-3).fit(tr, va)
    approx, _ = pruned.score(te)
    assert pruned.dropped_max_ <= 1e-3 + 1e-12
    assert abs(approx["CRPS"] / exact["CRPS"] - 1) < 2e-3
    assert approx["NLL"] == pytest.approx(exact["NLL"], abs=1e-12)     # densities stay exact

    kw = dict(h_mult=(0.1, 0.5), gammas=GAMMAS, epochs=80, seed=0)
    ke, _ = KernelHSMM(FEAT, "y", **kw).fit(tr, va).score(te)
    kb, _ = KernelHSMM(FEAT, "y", exact=False, G=1024, **kw).fit(tr, va).score(te)
    assert abs(kb["CRPS"] / ke["CRPS"] - 1) < 1e-2
    assert kb["NLL"] == pytest.approx(ke["NLL"], abs=1e-9)


def test_subsampled_weight_fit_keeps_full_prior(splits):
    tr, va, te = splits
    s = StudentHSMM(FEAT, "y", gammas=(0.0,), epochs=EPOCHS, seed=0,
                    fit_rows=200, val_rows=80).fit(tr, va)
    assert s.prior_n_ == len(tr)
    assert abs(float(s.pi_.sum()) - 1.0) < 1e-5
    met, rows = s.score(te)
    assert np.isfinite(met["NLL"]) and len(rows["mean"]) == len(te)


def test_labels_and_unseen_levels(splits, student_pair):
    tr, va, te = splits
    _, s = student_pair

    def relabel(df):
        out = df.copy()
        for c in FEAT:
            out[c] = c + "_" + out[c].astype(str)
        return out
    s2 = StudentHSMM(FEAT, "y", gammas=GAMMAS, epochs=EPOCHS, seed=0).fit(relabel(tr),
                                                                          relabel(va))
    assert np.allclose(s2.pi_, s.pi_, atol=1e-7)
    # a test row with a level never seen in training falls back to the observed cells
    new = relabel(te.head(5)); new.loc[new.index[0], "x1"] = "x1_new"
    met, rows = s2.score(new)
    assert np.all(np.isfinite(rows["mean"])) and np.isfinite(met["NLL"])
