"""The historical-observation representation reproduces every forecast exactly."""

import numpy as np
import pandas as pd

from smm import SMM, HRSMM, HierarchicalCellConfig
from smm.provenance import observation_weights


def _data(n, seed):
    rng = np.random.default_rng(seed)
    x1 = rng.integers(0, 4, n); x2 = rng.integers(0, 3, n); x3 = rng.integers(0, 3, n)
    y = 10 + 2.0 * (x1 == 0) + 1.5 * ((x2 == 1) & (x3 == 2)) + rng.normal(0, 1.0, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


FEAT = ["x1", "x2", "x3"]


def _models():
    tr = _data(250, 0)
    return [SMM(FEAT, "y", epochs=60).fit(tr),
            SMM(FEAT, "y", mode="plugin", cross_fit=False, epochs=60).fit(tr),
            HRSMM(FEAT, "y", epochs=60).fit(tr),
            HRSMM(FEAT, "y", hierarchy=HierarchicalCellConfig(order_gamma=0.5), epochs=60).fit(tr),
            HRSMM(FEAT, "y", max_order=2, epochs=60).fit(tr),
            HRSMM(FEAT, "y", hierarchy=HierarchicalCellConfig(parent_policy="equal"),
                  epochs=60).fit(tr)]


def test_equal_parent_policy_changes_centers_only_above_order_one():
    tr = _data(250, 0)
    a = HRSMM(FEAT, "y", epochs=60, cross_fit=False).fit(tr).predictor_.subset_maker
    b = HRSMM(FEAT, "y", epochs=60, cross_fit=False,
              hierarchy=HierarchicalCellConfig(parent_policy="equal")).fit(tr).predictor_.subset_maker
    for s in a.lookup:
        la = np.array([v[0] for v in a.lookup[s]["cells"].values()])
        lb = np.array([b.lookup[s]["cells"][k][0] for k in a.lookup[s]["cells"]])
        if len(s) == 1:
            assert np.allclose(la, lb)                 # order one pools toward the root
        elif len(s) == 3:
            assert not np.allclose(la, lb)             # three parents, unequal precisions


def test_weights_reproduce_forecast():
    te = _data(25, 1)
    for m in _models():
        pred = np.asarray(m.predict(te), float)
        for i in range(len(te)):
            A, info = observation_weights(m, te.iloc[[i]])
            assert A.min() >= 0 and abs(A.sum() - 1) < 1e-5
            assert abs(A @ info["y"] - pred[i]) < 1e-4 * max(1.0, abs(pred[i]))


def test_grouped_contributions_reconcile():
    te = _data(5, 2)
    for m in _models():
        for i in range(len(te)):
            g = m.explain_observations(te.iloc[[i]])
            assert abs(g.weight.sum() - 1) < 1e-5
            assert abs(g.attrs["baseline"] + g.contribution.sum() - g.attrs["predicted_mean"]) < 1e-4
            assert g.shared_features.is_unique                   # a partition of training rows


def test_hierarchy_routes_mass_away_from_root():
    te = _data(40, 3)
    smm, hier = _models()[0], _models()[2]
    root = lambda m: np.mean([observation_weights(m, te.iloc[[i]])[1]["root_mass"] for i in range(len(te))])
    assert root(hier) < root(smm)


def test_pooling_flags():
    tr, te = _data(250, 0), _data(30, 4)
    X = __import__("torch").tensor(te[FEAT].to_numpy())
    base = SMM(FEAT, "y", epochs=60).fit(tr)
    glob = HRSMM(FEAT, "y", epochs=60, hierarchy=HierarchicalCellConfig(
        order_gamma=0.0, pool_location=False, pool_scale=False)).fit(tr)
    cb = base.predictor_.subset_maker.batch_components(X)
    cg = glob.predictor_.subset_maker.batch_components(X)
    for k in ("loc", "scale2", "df", "mask"):                 # = ordinary global SMM cells
        assert (cb[k] == cg[k]).all() if k == "mask" else __import__("torch").allclose(cb[k], cg[k], rtol=1e-6)
    for loc, scale in ((True, False), (False, True)):          # provenance follows the flags
        m = HRSMM(FEAT, "y", epochs=60, hierarchy=HierarchicalCellConfig(
            pool_location=loc, pool_scale=scale)).fit(tr)
        pred = np.asarray(m.predict(te), float)
        for i in range(5):
            A, info = observation_weights(m, te.iloc[[i]])
            assert abs(A @ info["y"] - pred[i]) < 1e-4 * max(1.0, abs(pred[i]))


def test_unseen_input_uses_grand_mean():
    m = _models()[2]
    A, info = observation_weights(m, pd.DataFrame({"x1": [99], "x2": [99], "x3": [99]}))
    assert info["root_mass"] == 1.0 and np.allclose(A, 1.0 / len(A))
